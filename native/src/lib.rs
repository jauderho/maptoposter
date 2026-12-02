//! Optional native kernels for maptoposter.
//!
//! maptoposter uses a kernel when this module is importable, else its pure
//! Python code path. See the README, "Native extension (optional)".

mod blend;

use mtp_render::idat;

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

/// ValueError for a bad argument, RuntimeError for a failure in the encoder.
fn idat_error(error: idat::IdatError) -> PyErr {
    if error.is_invalid_input() {
        PyValueError::new_err(error.to_string())
    } else {
        PyRuntimeError::new_err(error.to_string())
    }
}

impl From<blend::BlendError> for PyErr {
    fn from(error: blend::BlendError) -> Self {
        if error.is_invalid_input() {
            PyValueError::new_err(error.to_string())
        } else {
            PyRuntimeError::new_err(error.to_string())
        }
    }
}

/// The pixel rows of `region`, a writable (rows, columns, 4) uint8 buffer.
///
/// The 4 bytes of a pixel and the pixels of a row must be contiguous; the
/// rows can be apart (a view of a part of a larger canvas), but must not overlap.
fn region_rows(region: &mut PyBuffer<u8>) -> PyResult<Vec<&mut [u8]>> {
    if region.readonly() {
        return Err(PyValueError::new_err("region must be writable"));
    }
    let (shape, strides) = (region.shape(), region.strides());
    let &[count, columns, 4] = shape else {
        return Err(PyValueError::new_err(format!(
            "region must have the shape (rows, columns, 4), got {shape:?}"
        )));
    };
    if count == 0 || columns == 0 {
        return Ok((0..count).map(|_| <&mut [u8]>::default()).collect());
    }
    let row_bytes = columns * 4;
    let row_stride = strides[0];
    let rows_apart = count == 1 || usize::try_from(row_stride).is_ok_and(|s| s >= row_bytes);
    if region.suboffsets().is_some()
        || strides[2] != 1
        || (columns > 1 && strides[1] != 4)
        || !rows_apart
    {
        return Err(PyValueError::new_err(format!(
            "region pixels must be contiguous in each row and rows must not overlap, got strides {strides:?}"
        )));
    }
    let base = region.buf_ptr().cast::<u8>();
    Ok((0..count)
        .map(|row| {
            // SAFETY: the buffer protocol gives `count` rows of `row_bytes`
            // bytes at `base + row * row_stride`, and `region` keeps the
            // buffer alive while the slices are borrowed from it. The rows do
            // not overlap (checked above), so the slices are disjoint. The
            // caller must not use the buffer from other threads during the
            // call (documented on the functions).
            unsafe {
                std::slice::from_raw_parts_mut(base.offset(row as isize * row_stride), row_bytes)
            }
        })
        .collect())
}

#[pymodule]
mod maptoposter_native {
    use super::{blend, idat, idat_error, region_rows};
    use pyo3::buffer::PyBuffer;
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use pyo3::types::{PyBytes, PyList};

    /// encode_idat(rgba, width, height, level, threads)
    /// --
    ///
    /// The data of the PNG IDAT chunks, one bytes object per chunk: the zlib
    /// stream of the 8-bit RGB scanlines (filter type 0) of rgba, a C-contiguous buffer of height rows
    /// of width RGBA pixels (alpha is dropped). level is the zlib level (0-9);
    /// up to threads row chunks are compressed at the same time. The GIL is
    /// released while it works; do not change rgba during the call.
    /// Raises ValueError for a bad argument.
    #[pyfunction]
    fn encode_idat<'py>(
        py: Python<'py>,
        rgba: PyBuffer<u8>,
        width: u32,
        height: u32,
        level: u32,
        threads: usize,
    ) -> PyResult<Bound<'py, PyList>> {
        let pixels = rgba
            .as_slice_ptr()
            .ok_or_else(|| PyValueError::new_err("rgba must be a C-contiguous buffer"))?;
        // SAFETY: the pointer and length come from the buffer protocol and
        // `rgba` keeps the buffer alive until this function returns. The
        // caller must not write to the buffer during the call (documented
        // above); maptoposter passes a view of a finished Agg canvas.
        let pixels: &[u8] = unsafe { pixels.as_ref() };
        let parts = py
            .detach(|| idat::encode(pixels, width, height, level, threads))
            .map_err(idat_error)?;
        // Each part is dropped once its bytes object exists, so the compressed
        // data is held about once, not twice.
        let list = PyList::empty(py);
        for part in parts {
            list.append(PyBytes::new(py, &part))?;
        }
        Ok(list)
    }

    /// blend_hillshade(region, grid, u, v, rgb, band_rows, threads)
    /// --
    ///
    /// Blend the hillshade color rgb into region, in place: the bilinear
    /// upsample of the float32 alpha grid (shape (rows, columns), values 0 to 1)
    /// at the float64 grid columns u and rows v of the pixel centres, then for
    /// each of R, G and B p + (((c - p) * trunc(alpha * 256 + 0.5)) >> 8), as
    /// render.terrain's numpy blend. region is a writable (len(v), len(u), 4)
    /// uint8 buffer, for example a view of the Agg canvas; its rows can be
    /// apart, its pixels must be contiguous in each row. Bands of band_rows
    /// rows run on up to threads threads. The GIL is released while it works;
    /// do not use region during the call. Raises ValueError for a bad argument.
    #[pyfunction]
    fn blend_hillshade(
        region: &Bound<'_, PyAny>,
        grid: PyBuffer<f32>,
        u: PyBuffer<f64>,
        v: PyBuffer<f64>,
        rgb: (u8, u8, u8),
        band_rows: usize,
        threads: usize,
    ) -> PyResult<()> {
        let py = region.py();
        let &[_, grid_width] = grid.shape() else {
            return Err(PyValueError::new_err("grid must have two dimensions"));
        };
        // Copies: the grid is at most a few MB, u and v are one value per column and row.
        let (grid, u, v) = (grid.to_vec(py)?, u.to_vec(py)?, v.to_vec(py)?);
        let mut buffer = PyBuffer::<u8>::get(region)?;
        let mut rows = region_rows(&mut buffer)?;
        let shade = blend::Hillshade {
            grid: &grid,
            grid_width,
            u: &u,
            v: &v,
            rgb: [rgb.0, rgb.1, rgb.2],
        };
        py.detach(|| blend::hillshade(&mut rows, &shade, band_rows, threads))?;
        Ok(())
    }

    /// blend_fade(region, tables, starts, band_rows, threads)
    /// --
    ///
    /// Apply one lookup table per run of rows to the R, G and B bytes of
    /// region, in place, as render.fades's numpy blend. Run i is the rows
    /// starts[i] to starts[i + 1] (int64, from 0, increasing); tables is a
    /// uint8 buffer of shape (len(starts), 256, 3): the new (R, G, B) of each
    /// 8-bit value. region is a writable (rows, columns, 4) uint8 buffer, for
    /// example a view of the Agg canvas; its rows can be apart, its pixels must
    /// be contiguous in each row. Bands of band_rows rows run on up to threads
    /// threads. The GIL is released while it works; do not use region during
    /// the call. Raises ValueError for a bad argument.
    #[pyfunction]
    fn blend_fade(
        region: &Bound<'_, PyAny>,
        tables: PyBuffer<u8>,
        starts: PyBuffer<i64>,
        band_rows: usize,
        threads: usize,
    ) -> PyResult<()> {
        let py = region.py();
        let (tables, starts) = (tables.to_vec(py)?, starts.to_vec(py)?);
        let mut buffer = PyBuffer::<u8>::get(region)?;
        let width = buffer.shape().get(1).copied().unwrap_or(0);
        let mut rows = region_rows(&mut buffer)?;
        py.detach(|| blend::fade(&mut rows, width, &tables, &starts, band_rows, threads))?;
        Ok(())
    }
}
