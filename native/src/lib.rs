//! Optional native kernels for maptoposter.
//!
//! maptoposter uses a kernel when this module is importable, else its pure
//! Python code path. See the README, "Native extension (optional)".

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;

use mtp_render::bundle::BundleError;
use mtp_render::idat;
use mtp_render::png::PngError;
use mtp_render::poster::{self, PosterError, PosterOptions, SharedMap};

use pyo3::exceptions::{PyOSError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;

/// Bands per render thread of `render_poster_png` at least: more bands than
/// threads spread the uneven rows (text and fades at the bottom) over the
/// threads.
const BANDS_PER_THREAD: u32 = 4;
/// Bands of `render_poster_png` at least, also on one thread: a band holds
/// the Agg cells of one path at a time, for its rows only. The canvas is
/// rendered and compressed in the PNG encoder's row chunks of 2 MiB of RGBA
/// (mtp_render::render::chunks), one band per chunk at least; these counts
/// matter for a canvas of fewer chunks (a low dpi), whose chunks are cut
/// into more bands. A 12x16 in poster at 300 dpi has 34 chunks.
const MIN_BANDS: u32 = 16;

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
    u32::try_from(threads)
        .unwrap_or(u32::MAX)
        .saturating_mul(BANDS_PER_THREAD)
        .max(MIN_BANDS)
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

/// `SharedMap::build` with the bands of `render_poster_png` on `threads`
/// threads; a panic becomes an error.
fn build_shared_map(
    bundle_path: &Path,
    layout_json: &str,
    threads: usize,
) -> Result<SharedMap, RenderFailure> {
    unwind_guard(|| SharedMap::build(bundle_path, layout_json, threads, band_count(threads)))
}

/// `SharedMap::render_png_file` with the options of `render_poster_png`; a panic becomes an error.
fn render_shared_file(
    map: &SharedMap,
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
    unwind_guard(|| map.render_png_file(layout_json, extras, &options, out_path))
}

/// Run `run`; a panic in it becomes `RenderFailure::Panic`.
fn unwind_guard<T>(run: impl FnOnce() -> Result<T, PosterError>) -> Result<T, RenderFailure> {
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

#[pymodule]
mod maptoposter_native {
    use std::path::PathBuf;

    use super::{
        SharedMap, build_shared_map, idat, idat_error, render_poster_file, render_shared_file,
    };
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
    /// pHYs at the layout dpi, IDAT, IEND. The poster is rendered and
    /// compressed in row chunks of about 2 MiB of RGBA (never the whole
    /// canvas at once) on one pool of max(threads, png_threads) threads; the
    /// bytes do not depend on either. out_path is not created when the render
    /// fails. The GIL is released while it works. Raises ValueError for an
    /// invalid layout, bundle, extras or thread count, OSError when a file
    /// cannot be read or written, RuntimeError for a failure in the renderer
    /// (a panic included).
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

    /// MapCoverage(bundle_path, layout_json, threads)
    /// --
    ///
    /// The map of layout_json from the prepared bundle file bundle_path,
    /// computed once on threads threads for several posters that differ in
    /// colors only (--all-themes): the map paths, strokes and Agg coverage
    /// (maptoposter-rs/src/coverage.rs). Its render_poster_png renders each
    /// poster with the bytes of maptoposter_native.render_poster_png. The
    /// GIL is released while it works. Raises as render_poster_png.
    #[pyclass(frozen)]
    struct MapCoverage {
        map: SharedMap,
    }

    #[pymethods]
    impl MapCoverage {
        #[new]
        fn new(
            py: Python<'_>,
            bundle_path: PathBuf,
            layout_json: &str,
            threads: usize,
        ) -> PyResult<Self> {
            let map = py.detach(|| build_shared_map(&bundle_path, layout_json, threads))?;
            Ok(Self { map })
        }

        /// render_poster_png(layout_json, extras, out_path, software, threads, png_threads)
        /// --
        ///
        /// maptoposter_native.render_poster_png of this bundle file: the
        /// same arguments but the bundle path, the same PNG bytes and errors.
        /// A layout with other map geometry than this one (not only other
        /// colors) is rendered from the bundle file. Safe to call from
        /// several threads at the same time.
        #[expect(
            clippy::too_many_arguments,
            reason = "one keyword per input of the render"
        )]
        fn render_poster_png(
            &self,
            py: Python<'_>,
            layout_json: &str,
            extras: &[u8],
            out_path: PathBuf,
            software: Option<&[u8]>,
            threads: usize,
            png_threads: usize,
        ) -> PyResult<()> {
            py.detach(|| {
                render_shared_file(
                    &self.map,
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
        // One thread (--all-themes) gets MIN_BANDS bands too: one band holds
        // the Agg cells of a whole path at a time.
        assert_eq!(band_count(1), MIN_BANDS);
        assert_eq!(band_count(2), MIN_BANDS);
        assert_eq!(band_count(4), 4 * BANDS_PER_THREAD);
        assert_eq!(band_count(8), 8 * BANDS_PER_THREAD);
        assert_eq!(band_count(usize::MAX), u32::MAX);
    }

    #[test]
    fn a_panic_is_an_error() {
        let failure = unwind_guard::<()>(|| panic!("boom")).unwrap_err();
        assert!(
            matches!(&failure, RenderFailure::Panic(m) if m == "boom"),
            "{failure:?}"
        );
        let failure = unwind_guard::<()>(|| panic!("{}", String::from("formatted"))).unwrap_err();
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

    #[test]
    fn shared_map_failures_are_poster_errors() {
        let invalid = |failure: RenderFailure| matches!(failure, RenderFailure::Poster(ref e) if e.is_invalid_input());
        assert!(invalid(build_shared_map(&fixture(), "{", 1).unwrap_err()));
        let layout = r#"{"format": "maptoposter-layout", "version": 1, "width": 4, "height": 4, "dpi": 72, "layers": []}"#;
        assert!(invalid(
            build_shared_map(&fixture(), layout, 0).unwrap_err()
        ));
        let missing = build_shared_map(Path::new("/nonexistent/x.mtpb"), layout, 1).unwrap_err();
        assert!(
            matches!(
                missing,
                RenderFailure::Poster(PosterError::Bundle(BundleError::Io(_)))
            ),
            "{missing:?}"
        );
        let map = build_shared_map(&fixture(), layout, 2).expect("shared map");
        let out =
            std::env::temp_dir().join(format!("mtp-native-shared-{}.png", std::process::id()));
        let run = |extras: &[u8], threads: usize| {
            render_shared_file(&map, layout, extras, &out, None, threads, 1)
        };
        assert!(invalid(run(b"MTPSCENE", 1).unwrap_err()));
        assert!(invalid(run(b"", 0).unwrap_err()));
        assert!(!out.exists(), "nothing written on an error");
    }
}
