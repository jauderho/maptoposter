//! A whole poster PNG: the map paths built from a prepared bundle and a
//! layout (LAYOUT.md, map.rs), then the records drawn after the map (fades,
//! text and other paths, a scene in the FORMAT.md layout), rendered with Agg
//! in bands and written with the chunks of maptoposter/render/png.py. The
//! Python extension in native/ calls `render_png` for maptoposter's PNG posters.

use std::io::{BufWriter, Write};
use std::path::Path;

use thiserror::Error;

use crate::bundle::{Bundle, BundleError};
use crate::geom::Raster;
use crate::layout::{Layout, LayoutError};
use crate::map::{self, MapError};
use crate::png::{self, PngError};
use crate::prepare::{self, Fonts, TextMode};
use crate::render::{self, RenderError};
use crate::scene::{self, Record};

/// How to render and encode a poster.
#[derive(Clone, Copy, Debug)]
pub struct PosterOptions<'a> {
    /// The text of the PNG tEXt "Software" chunk (Latin-1 bytes), or None for no chunk.
    pub software: Option<&'a [u8]>,
    /// Threads that build, prepare and render the map.
    pub threads: usize,
    /// Threads of the PNG encoder (the output does not depend on it).
    pub png_threads: usize,
    /// Horizontal bands rendered in parallel (the pixels do not depend on it).
    pub bands: u32,
}

#[derive(Debug, Error)]
pub enum PosterError {
    #[error("invalid layout: {0}")]
    Layout(#[from] LayoutError),
    #[error("invalid bundle: {0}")]
    Bundle(#[from] BundleError),
    #[error("cannot build the map from the bundle: {0}")]
    Map(#[from] MapError),
    #[error("invalid extra records: {0:#}")]
    Extras(anyhow::Error),
    #[error("the extra records are for a {0}x{1} canvas, the layout for {2}x{3}")]
    Canvas(u32, u32, u32, u32),
    #[error("threads, PNG threads and bands must be at least 1")]
    Threads,
    #[error("cannot prepare the drawing: {0:#}")]
    Prepare(anyhow::Error),
    #[error("cannot start the thread pool: {0}")]
    ThreadPool(#[from] rayon::ThreadPoolBuildError),
    #[error(transparent)]
    Render(#[from] RenderError),
    #[error(transparent)]
    Png(#[from] PngError),
}

impl PosterError {
    /// True for a bad input (layout, bundle, extra records, options), false
    /// for a failure while rendering or writing.
    #[must_use]
    pub fn is_invalid_input(&self) -> bool {
        match self {
            Self::Bundle(BundleError::Io(_)) | Self::Map(MapError::Bundle(BundleError::Io(_))) => {
                false
            }
            Self::Layout(_)
            | Self::Bundle(_)
            | Self::Map(_)
            | Self::Extras(_)
            | Self::Canvas(..)
            | Self::Threads => true,
            Self::Prepare(_) | Self::ThreadPool(_) | Self::Render(_) | Self::Png(_) => false,
        }
    }
}

/// The straight-alpha RGBA pixels of the poster: map, then extra records.
fn render_rgba(
    bundle: &Bundle,
    layout: &Layout,
    extras: &[u8],
    bands: u32,
) -> Result<Vec<u8>, PosterError> {
    let scene = scene::parse(extras).map_err(PosterError::Extras)?;
    if (scene.width, scene.height) != (layout.width, layout.height) {
        return Err(PosterError::Canvas(
            scene.width,
            scene.height,
            layout.width,
            layout.height,
        ));
    }
    let fonts = Fonts::load(&scene, TextMode::Bitmaps).map_err(PosterError::Prepare)?;
    let paths = map::build(bundle, layout)?;
    let records: Vec<Record<'_>> = paths
        .iter()
        .map(|p| Record::Path(p.record()))
        .chain(scene.records)
        .collect();
    let ops = prepare::prepare_records(
        &records,
        layout.width,
        layout.height,
        &fonts,
        TextMode::Bitmaps,
        Raster::Agg,
    )
    .map_err(PosterError::Prepare)?;
    let (rgba, _) = render::render(&ops, layout.width, layout.height, bands, Raster::Agg)?;
    Ok(rgba)
}

/// Render the poster of `bundle_path` (a prepared bundle file), `layout_json`
/// (LAYOUT.md) and `extras` (a FORMAT.md scene of the records after the map,
/// for the same canvas) and write it to `out` as a PNG.
pub fn render_png(
    bundle_path: &Path,
    layout_json: &str,
    extras: &[u8],
    options: &PosterOptions<'_>,
    out: &mut impl Write,
) -> Result<(), PosterError> {
    if options.threads == 0 || options.png_threads == 0 || options.bands == 0 {
        return Err(PosterError::Threads);
    }
    let layout = Layout::parse(layout_json)?;
    let bundle = Bundle::open(bundle_path)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(options.threads)
        .build()?;
    let rgba = pool.install(|| render_rgba(&bundle, &layout, extras, options.bands))?;
    drop(bundle);
    let parts = png::encode(&rgba, layout.width, layout.height, options.png_threads)?;
    drop(rgba);
    png::write(
        out,
        &parts,
        layout.width,
        layout.height,
        layout.dpi,
        options.software,
    )?;
    Ok(())
}

/// `render_png` into the file `out_path` (created or truncated).
pub fn render_png_file(
    bundle_path: &Path,
    layout_json: &str,
    extras: &[u8],
    options: &PosterOptions<'_>,
    out_path: &Path,
) -> Result<(), PosterError> {
    let mut out = Vec::new();
    render_png(bundle_path, layout_json, extras, options, &mut out)?;
    let file = std::fs::File::create(out_path).map_err(PngError::Io)?;
    let mut writer = BufWriter::new(file);
    writer.write_all(&out).map_err(PngError::Io)?;
    writer.flush().map_err(PngError::Io)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::tests::{PathSpec, SceneWriter};
    use crate::scene::{CLOSEPOLY, LINETO, MOVETO};
    use std::path::PathBuf;

    fn fixture() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../test/fixtures/bundle/small.mtpb")
    }

    /// A 100x100 layout: an opaque background, then the fixture's rail lines
    /// and road class 5.
    fn layout_json() -> String {
        r#"{"format": "maptoposter-layout", "version": 1, "width": 100, "height": 100, "dpi": 300.0,
            "layers": [
            {"label": "figure", "geometry": {"kind": "path", "vertices": [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]],
             "codes": [1, 2, 2, 2, 79]}, "source": "draw_path", "affine": [100, 0, 0, -100, 0, 100],
             "fill": [0.1, 0.2, 0.3, 1], "stroke": null, "stroke_width": 0, "cap": "butt", "join": "miter",
             "antialiased": false, "clip_rect": null, "snap": null, "simplify": false},
            {"label": "rail", "geometry": {"kind": "lines", "layer": "rail"}, "source": "draw_path_collection",
             "affine": [10, 0, 0, 10, 5, 5], "fill": null, "stroke": [1, 1, 1, 1], "stroke_width": 1.5,
             "cap": "projecting", "join": "round", "antialiased": true, "clip_rect": [0, 0, 100, 100],
             "snap": null, "simplify": false},
            {"label": "roads", "geometry": {"kind": "roads", "road_class": 5, "twins": "keep"},
             "source": "draw_path_collection", "affine": [10, 0, 0, 10, 0, 0], "fill": null,
             "stroke": [0.9, 0.5, 0.1, 1], "stroke_width": 2.5, "cap": "projecting", "join": "round",
             "antialiased": true, "clip_rect": [0, 0, 100, 100], "snap": null, "simplify": false}]}"#
            .to_owned()
    }

    /// Extra records: a stroked path, a fade and one glyph.
    fn extras(width: u32, height: u32) -> Vec<u8> {
        let mut w = SceneWriter::new(width, height, true);
        w.path(&PathSpec {
            fill: None,
            stroke: Some([1.0, 1.0, 1.0, 1.0]),
            width: 2.0,
            cap: 2,
            join: 1,
            antialiased: true,
            clip: None,
            xy: &[[10.0, 80.5], [90.0, 80.5], [0.0, 0.0]],
            codes: &[MOVETO, LINETO, CLOSEPOLY],
        });
        let rows: Vec<[u8; 4]> = (0..20).map(|i| [0, 0, 0, (i * 12) as u8]).collect();
        w.fade([0, 0, width as i32, 20], &rows, 2, [0, 0, 0, 128]);
        w.text(
            "A",
            "font.ttf",
            12.0,
            [40.0, 60.0],
            [1.0, 1.0, 1.0, 0.7],
            &[(40, 50, 2, 2, vec![255, 128, 64, 0])],
        );
        w.finish()
    }

    fn options(threads: usize, bands: u32) -> PosterOptions<'static> {
        PosterOptions {
            software: Some(b"test"),
            threads,
            png_threads: threads,
            bands,
        }
    }

    fn render(threads: usize, bands: u32) -> Result<Vec<u8>, PosterError> {
        let mut out = Vec::new();
        render_png(
            &fixture(),
            &layout_json(),
            &extras(100, 100),
            &options(threads, bands),
            &mut out,
        )?;
        Ok(out)
    }

    #[test]
    fn writes_a_png_with_the_software_chunk() {
        let bytes = render(1, 1).expect("render");
        let decoder = ::png::Decoder::new(std::io::Cursor::new(bytes.as_slice()));
        let mut reader = decoder.read_info().expect("png");
        let info = reader.info();
        assert_eq!((info.width, info.height), (100, 100));
        assert_eq!(info.color_type, ::png::ColorType::Rgb);
        assert_eq!(info.uncompressed_latin1_text[0].keyword, "Software");
        assert_eq!(info.uncompressed_latin1_text[0].text, "test");
        let mut rgb = vec![0; reader.output_buffer_size().expect("size")];
        reader.next_frame(&mut rgb).expect("frame");
        // Background (row 99 is under no record), the fade over it (row 19)
        // and the divider stroke (row 80) are drawn.
        let px = |x: usize, y: usize| &rgb[(y * 100 + x) * 3..][..3];
        assert_eq!(px(50, 99), [26, 51, 77]);
        assert_ne!(px(50, 19), px(50, 99));
        assert_eq!(px(50, 80), [255, 255, 255]);
        // The chunks: IHDR, tEXt, pHYs, then IDAT.
        assert_eq!(&bytes[12..16], b"IHDR");
        assert_eq!(&bytes[37..41], b"tEXt");
    }

    #[test]
    fn same_bytes_for_any_thread_and_band_count() {
        let one = render(1, 1).expect("one thread");
        for (threads, bands) in [(2, 2), (4, 16), (3, 7)] {
            assert!(
                render(threads, bands).expect("threads") == one,
                "{threads} threads, {bands} bands"
            );
        }
    }

    #[test]
    fn bad_inputs_are_invalid_input_errors() {
        let mut out = Vec::new();
        let run = |bundle: &Path, layout: &str, extras: &[u8], options: &PosterOptions<'_>| {
            render_png(bundle, layout, extras, options, &mut Vec::new()).unwrap_err()
        };
        let good = (fixture(), layout_json(), extras(100, 100));
        for (error, reason) in [
            (run(&good.0, "{", &good.2, &options(1, 1)), "layout JSON"),
            (
                run(
                    &good.0,
                    &good.1.replace("\"version\": 1", "\"version\": 9"),
                    &good.2,
                    &options(1, 1),
                ),
                "layout version",
            ),
            (
                run(&good.0, &good.1, b"not a scene", &options(1, 1)),
                "extras",
            ),
            (
                run(&good.0, &good.1, &extras(100, 99), &options(1, 1)),
                "canvas",
            ),
            (run(&good.0, &good.1, &good.2, &options(0, 1)), "threads"),
            (run(&good.0, &good.1, &good.2, &options(1, 0)), "bands"),
            (
                run(
                    &good.0,
                    &good.1.replace("\"layer\": \"rail\"", "\"layer\": \"tram\""),
                    &good.2,
                    &options(1, 1),
                ),
                "missing array",
            ),
            (
                run(&PathBuf::from(file!()), &good.1, &good.2, &options(1, 1)),
                "not a bundle",
            ),
        ] {
            assert!(error.is_invalid_input(), "{reason}: {error}");
        }
        let missing = run(
            Path::new("/nonexistent/x.mtpb"),
            &good.1,
            &good.2,
            &options(1, 1),
        );
        assert!(!missing.is_invalid_input(), "{missing}");
        assert!(matches!(missing, PosterError::Bundle(BundleError::Io(_))));
        // Nothing is written on an error.
        assert!(render_png(&good.0, "{", &good.2, &options(1, 1), &mut out).is_err());
        assert!(out.is_empty());
    }

    #[test]
    fn writes_the_file() {
        let dir = std::env::temp_dir().join(format!("mtp-poster-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("p.png");
        render_png_file(
            &fixture(),
            &layout_json(),
            &extras(100, 100),
            &options(2, 2),
            &path,
        )
        .expect("file");
        assert_eq!(
            std::fs::read(&path).expect("read"),
            render(1, 1).expect("bytes")
        );
        let error = render_png_file(
            &fixture(),
            &layout_json(),
            &extras(100, 100),
            &options(1, 1),
            &dir.join("missing-dir/p.png"),
        )
        .unwrap_err();
        assert!(matches!(error, PosterError::Png(PngError::Io(_))));
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }
}
