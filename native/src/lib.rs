//! Optional native kernels for maptoposter.
//!
//! maptoposter uses a kernel when this module is importable, else its pure
//! Python code path. See the README, "Native extension (optional)".

mod blend;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;

use mtp_render::bundle::BundleError;
use mtp_render::idat;
use mtp_render::png::PngError;
use mtp_render::poster::{self, PosterError, PosterOptions};

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyOSError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;

/// Bands per render thread of `render_poster_png`: more bands than threads
/// spread the uneven rows (text and fades at the bottom) over the threads.
const BANDS_PER_THREAD: u32 = 4;

/// ValueError for a bad argument, RuntimeError for a failure in the encoder.
fn idat_error(error: idat::IdatError) -> PyErr {
    if error.is_invalid_input() {
        PyValueError::new_err(error.to_string())
    } else {
        PyRuntimeError::new_err(error.to_string())
    }
}

/// How `render_poster_png` fails: a bad input, a file that cannot be read or
/// written, a failure in the renderer, or a panic (caught, never unwound into Python).
#[derive(Debug)]
enum RenderFailure {
    Poster(PosterError),
    Panic(String),
}

impl From<RenderFailure> for PyErr {
    fn from(failure: RenderFailure) -> Self {
        match failure {
            RenderFailure::Poster(
                ref
                e @ (PosterError::Bundle(BundleError::Io(_)) | PosterError::Png(PngError::Io(_))),
            ) => PyOSError::new_err(e.to_string()),
            RenderFailure::Poster(e) if e.is_invalid_input() => {
                PyValueError::new_err(e.to_string())
            }
            RenderFailure::Poster(e) => PyRuntimeError::new_err(e.to_string()),
            RenderFailure::Panic(message) => {
                PyRuntimeError::new_err(format!("the native renderer panicked: {message}"))
            }
        }
    }
}

/// The render bands for `threads` render threads.
fn band_count(threads: usize) -> u32 {
    if threads <= 1 {
        1
    } else {
        u32::try_from(threads)
            .unwrap_or(u32::MAX)
            .saturating_mul(BANDS_PER_THREAD)
    }
}

/// `poster::render_png_file` with the options of `render_poster_png`; a panic becomes an error.
fn render_poster_file(
    bundle_path: &Path,
    layout_json: &str,
    extras: &[u8],
    out_path: &Path,
    software: Option<&[u8]>,
    threads: usize,
    png_threads: usize,
) -> Result<(), RenderFailure> {
    let options = PosterOptions {
        software,
        threads,
        png_threads,
        bands: band_count(threads),
    };
    unwind_guard(|| poster::render_png_file(bundle_path, layout_json, extras, &options, out_path))
}

/// Run `run`; a panic in it becomes `RenderFailure::Panic`.
fn unwind_guard(run: impl FnOnce() -> Result<(), PosterError>) -> Result<(), RenderFailure> {
    match catch_unwind(AssertUnwindSafe(run)) {
        Ok(result) => result.map_err(RenderFailure::Poster),
        Err(payload) => Err(RenderFailure::Panic(
            payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown panic".to_owned()),
        )),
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
    use std::path::PathBuf;

    use super::{blend, idat, idat_error, region_rows, render_poster_file};
    use pyo3::buffer::PyBuffer;
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use pyo3::types::{PyBytes, PyList};

    /// render_poster_png(bundle_path, layout_json, extras, out_path, software, threads, png_threads)
    /// --
    ///
    /// Render a poster and write it as an RGB PNG to out_path: the map
    /// layers of layout_json (maptoposter-rs/LAYOUT.md) built from the
    /// prepared bundle file bundle_path (memory-mapped) and the records of
    /// extras (bytes of a maptoposter-rs/FORMAT.md scene for the same canvas:
    /// the --topo hillshade, fades, glyph bitmaps, other paths) at their
    /// places between the map layers (the layout's extras_at; after the map
    /// without it), drawn as matplotlib's Agg draws them. The PNG has the chunks of maptoposter.render.png: IHDR, a tEXt
    /// "Software" chunk with the Latin-1 bytes software (None: no chunk),
    /// pHYs at the layout dpi, IDAT, IEND. The map is rendered on threads
    /// threads and the PNG compressed on png_threads threads; the bytes do
    /// not depend on either. The GIL is released while it works. Raises
    /// ValueError for an invalid layout, bundle, extras or thread count,
    /// OSError when a file cannot be read or written, RuntimeError for a
    /// failure in the renderer (a panic included).
    #[pyfunction]
    #[expect(
        clippy::too_many_arguments,
        reason = "one keyword per input of the render"
    )]
    fn render_poster_png(
        py: Python<'_>,
        bundle_path: PathBuf,
        layout_json: &str,
        extras: &[u8],
        out_path: PathBuf,
        software: Option<&[u8]>,
        threads: usize,
        png_threads: usize,
    ) -> PyResult<()> {
        py.detach(|| {
            render_poster_file(
                &bundle_path,
                layout_json,
                extras,
                &out_path,
                software,
                threads,
                png_threads,
            )
        })?;
        Ok(())
    }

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

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn fixture() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../test/fixtures/bundle/small.mtpb")
    }

    #[test]
    fn bands_grow_with_the_threads() {
        assert_eq!(band_count(0), 1);
        assert_eq!(band_count(1), 1);
        assert_eq!(band_count(2), 2 * BANDS_PER_THREAD);
        assert_eq!(band_count(8), 8 * BANDS_PER_THREAD);
        assert_eq!(band_count(usize::MAX), u32::MAX);
    }

    #[test]
    fn a_panic_is_an_error() {
        let failure = unwind_guard(|| panic!("boom")).unwrap_err();
        assert!(
            matches!(&failure, RenderFailure::Panic(m) if m == "boom"),
            "{failure:?}"
        );
        let failure = unwind_guard(|| panic!("{}", String::from("formatted"))).unwrap_err();
        assert!(
            matches!(&failure, RenderFailure::Panic(m) if m == "formatted"),
            "{failure:?}"
        );
        assert!(unwind_guard(|| Ok(())).is_ok());
    }

    #[test]
    fn invalid_arguments_are_poster_errors() {
        let out = std::env::temp_dir().join(format!("mtp-native-test-{}.png", std::process::id()));
        let run =
            |bundle: &Path, layout: &str, extras: &[u8], threads: usize, png_threads: usize| {
                render_poster_file(bundle, layout, extras, &out, None, threads, png_threads)
            };
        let invalid = |failure: RenderFailure| matches!(failure, RenderFailure::Poster(ref e) if e.is_invalid_input());
        assert!(invalid(run(&fixture(), "{", b"", 1, 1).unwrap_err()));
        assert!(invalid(run(&fixture(), "{}", b"", 1, 1).unwrap_err()));
        assert!(invalid(run(&fixture(), "{", b"", 0, 1).unwrap_err()));
        assert!(invalid(run(&fixture(), "{", b"", 1, 0).unwrap_err()));
        let layout = r#"{"format": "maptoposter-layout", "version": 1, "width": 4, "height": 4, "dpi": 72, "layers": []}"#;
        assert!(invalid(
            run(&fixture(), layout, b"MTPSCENE", 1, 1).unwrap_err()
        ));
        let missing = run(Path::new("/nonexistent/x.mtpb"), layout, b"", 1, 1).unwrap_err();
        assert!(
            matches!(
                missing,
                RenderFailure::Poster(PosterError::Bundle(BundleError::Io(_)))
            ),
            "{missing:?}"
        );
        assert!(!out.exists(), "nothing written on an error");
    }
}
