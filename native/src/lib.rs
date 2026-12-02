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

/// A C-contiguous buffer as a slice.
fn input_slice<'a, T: pyo3::buffer::Element>(
    buffer: &'a PyBuffer<T>,
    name: &str,
) -> PyResult<&'a [T]> {
    let pointer = buffer
        .as_slice_ptr()
        .ok_or_else(|| PyValueError::new_err(format!("{name} must be a C-contiguous buffer")))?;
    // SAFETY: the pointer and length come from the buffer protocol and
    // `buffer` keeps the buffer alive while the slice is borrowed from it. The
    // caller must not change the buffer during the call (documented on the
    // functions).
    Ok(unsafe { pointer.as_ref() })
}

/// The addresses of a slice's bytes.
fn address_range<T>(slice: &[T]) -> std::ops::Range<usize> {
    let range = slice.as_ptr_range();
    range.start as usize..range.end as usize
}

/// A writable C-contiguous buffer as a slice. It must not overlap the
/// address ranges `inputs` (see `address_range`).
fn output_slice<'a, T: pyo3::buffer::Element>(
    buffer: &'a mut PyBuffer<T>,
    name: &str,
    inputs: &[std::ops::Range<usize>],
) -> PyResult<&'a mut [T]> {
    if buffer.readonly() {
        return Err(PyValueError::new_err(format!("{name} must be writable")));
    }
    let mut pointer = buffer
        .as_slice_ptr()
        .ok_or_else(|| PyValueError::new_err(format!("{name} must be a C-contiguous buffer")))?;
    let start = pointer.as_ptr().cast::<u8>() as usize;
    let range = start..start + pointer.len() * std::mem::size_of::<T>();
    if inputs
        .iter()
        .any(|other| range.start < other.end && other.start < range.end)
    {
        return Err(PyValueError::new_err(format!(
            "{name} must not overlap the inputs"
        )));
    }
    // SAFETY: as in `input_slice`; the buffer is writable and does not
    // overlap the input slices (checked above). The caller must not use it
    // during the call.
    Ok(unsafe { pointer.as_mut() })
}

/// Run `work` on a rayon pool of `threads` threads; a panic becomes a RuntimeError.
fn on_pool<T: Send>(threads: usize, work: impl FnOnce() -> PyResult<T> + Send) -> PyResult<T> {
    if threads == 0 {
        return Err(PyValueError::new_err("threads must be at least 1"));
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    match catch_unwind(AssertUnwindSafe(|| pool.install(work))) {
        Ok(result) => result,
        Err(payload) => Err(PyRuntimeError::new_err(format!(
            "the native kernel panicked: {}",
            payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown panic".to_owned())
        ))),
    }
}

#[pymodule]
mod maptoposter_native {
    use std::path::PathBuf;

    use super::{
        address_range, blend, idat, idat_error, input_slice, on_pool, output_slice, region_rows,
        render_poster_file,
    };
    use mtp_render::twins;
    #[cfg(all(target_vendor = "apple", target_arch = "aarch64"))]
    use mtp_render::utm;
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

    // utm_forward is verified bit-identical to pyproj's PROJ build on macOS
    // arm64 only (Apple's libm, clang's FMA contraction); other targets use pyproj.
    /// utm_forward(lon, lat, x, y, zone, south, threads)
    /// --
    ///
    /// Project the points (lon[i], lat[i]) (float64 degrees) to WGS 84 / UTM
    /// zone zone (1 to 60; south for a southern zone), writing the easting to
    /// x[i] and the northing to y[i] (writable float64 buffers of the same
    /// length, not overlapping lon or lat). macOS arm64 only. The arithmetic follows PROJ 9.8.1's
    /// Poder/Engsager transverse Mercator as compiled for macOS arm64, so the
    /// result is bit-identical to pyproj's Transformer.from_crs("epsg:4326",
    /// <UTM CRS>, always_xy=True) there; another PROJ build can differ in the
    /// last bits, so compare a sample with PROJ. NaN in gives NaN, a point
    /// PROJ cannot project gives inf. All buffers must be C-contiguous. Runs on
    /// threads threads; the result does not depend on them. The GIL is
    /// released while it works; do not use the buffers during the call.
    /// Raises ValueError for a bad argument.
    #[cfg(all(target_vendor = "apple", target_arch = "aarch64"))]
    #[pyfunction]
    #[expect(
        clippy::too_many_arguments,
        reason = "one keyword per input of the projection"
    )]
    fn utm_forward(
        py: Python<'_>,
        lon: PyBuffer<f64>,
        lat: PyBuffer<f64>,
        mut x: PyBuffer<f64>,
        mut y: PyBuffer<f64>,
        zone: u8,
        south: bool,
        threads: usize,
    ) -> PyResult<()> {
        let projection =
            utm::Utm::new(zone, south).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let (lon_s, lat_s) = (input_slice(&lon, "lon")?, input_slice(&lat, "lat")?);
        let inputs = [address_range(lon_s), address_range(lat_s)];
        let x_s = output_slice(&mut x, "x", &inputs)?;
        let y_s = output_slice(
            &mut y,
            "y",
            &[inputs[0].clone(), inputs[1].clone(), address_range(x_s)],
        )?;
        py.detach(|| {
            on_pool(threads, || {
                utm::project(&projection, lon_s, lat_s, x_s, y_s)
                    .map_err(|e| PyValueError::new_err(e.to_string()))
            })
        })
    }

    /// road_twin_flags(coords, offsets, classes, out, threads)
    /// --
    ///
    /// Write the reverse twin flag (0 or 1) of each road edge to out, as
    /// maptoposter.prepare._road_twin_flags: coords is the (V, 2) float64
    /// vertex array, edge i the vertices offsets[i] to offsets[i + 1] (int64,
    /// from 0 to V, not decreasing), classes its uint8 road class; out is a
    /// writable uint8 buffer of one byte per edge (a bool array's view). All
    /// buffers must be C-contiguous. Runs on threads threads; the result does
    /// not depend on them. The GIL is released while it works; do not use the
    /// buffers during the call. Raises ValueError for a bad argument.
    #[pyfunction]
    fn road_twin_flags(
        py: Python<'_>,
        coords: PyBuffer<f64>,
        offsets: PyBuffer<i64>,
        classes: PyBuffer<u8>,
        mut out: PyBuffer<u8>,
        threads: usize,
    ) -> PyResult<()> {
        let coords_s = input_slice(&coords, "coords")?;
        let (offsets_s, classes_s) = (
            input_slice(&offsets, "offsets")?,
            input_slice(&classes, "classes")?,
        );
        let inputs = [
            address_range(coords_s),
            address_range(offsets_s),
            address_range(classes_s),
        ];
        let out_s = output_slice(&mut out, "out", &inputs)?;
        if out_s.len() != classes_s.len() {
            return Err(PyValueError::new_err(format!(
                "out must have one byte per edge: {} bytes, {} classes",
                out_s.len(),
                classes_s.len()
            )));
        }
        py.detach(|| {
            on_pool(threads, || {
                let flags = twins::road_twin_flags(coords_s, offsets_s, classes_s)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                for (o, flag) in out_s.iter_mut().zip(flags) {
                    *o = u8::from(flag);
                }
                Ok(())
            })
        })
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
    fn pool_errors_and_panics_are_errors() {
        assert!(on_pool(0, || Ok(())).is_err());
        assert!(on_pool(2, || -> PyResult<()> { panic!("boom") }).is_err());
        assert_eq!(on_pool(3, || Ok(rayon::current_num_threads())).unwrap(), 3);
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
