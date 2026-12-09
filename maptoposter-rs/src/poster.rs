//! A whole poster PNG: the map paths built from a prepared bundle and a
//! layout (LAYOUT.md, map.rs) and the extra records (the --topo hillshade
//! and contours, fades, text and other paths, a scene in the FORMAT.md
//! layout) at their places between the map layers, rendered with Agg and
//! compressed chunk by chunk (render.rs: no full RGBA canvas is held) and
//! written with the chunks of maptoposter/render/png.py. The Python
//! extension in native/ calls `render_png_file` for maptoposter's PNG posters.

use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use thiserror::Error;

use crate::bundle::{Bundle, BundleError};
use crate::coverage::MapCoverage;
use crate::geom::Raster;
use crate::idat::{self, CHUNK_BYTES};
use crate::layout::{Layout, LayoutError};
use crate::map::{self, MapError};
use crate::png::{self, PngError};
use crate::prepare::{self, Op};
use crate::render::{self, RenderError};
use crate::scene::{self, Scene};

/// How to render and encode a poster.
#[derive(Clone, Copy, Debug)]
pub struct PosterOptions<'a> {
    /// The text of the PNG tEXt "Software" chunk (Latin-1 bytes), or None for no chunk.
    pub software: Option<&'a [u8]>,
    /// Threads that build, prepare, render and compress the poster: one pool
    /// of the larger of `threads` and `png_threads` (at most one PNG thread
    /// per PNG row chunk); the bytes do not depend on either.
    pub threads: usize,
    /// See `threads`.
    pub png_threads: usize,
    /// Horizontal bands rendered in parallel at least (`render::chunks`; the
    /// pixels do not depend on it).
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
    #[error("the layout places {0} extra records, the extras have {1}")]
    ExtrasCount(usize, usize),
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
            | Self::ExtrasCount(..)
            | Self::Threads => true,
            Self::Prepare(_) | Self::ThreadPool(_) | Self::Render(_) | Self::Png(_) => false,
        }
    }
}

/// For each of `count` extra records, the map layers drawn before it
/// (`extras_at`; all of them without it).
fn extras_at(layout: &Layout, count: usize) -> Result<Vec<usize>, PosterError> {
    match &layout.extras_at {
        Some(at) if at.len() != count => Err(PosterError::ExtrasCount(at.len(), count)),
        Some(at) => Ok(at.clone()),
        None => Ok(vec![layout.layers.len(); count]),
    }
}

/// The operations of the map paths (layer, operations of one path, in draw
/// order) and of the extra records in draw order: each extra record after
/// the paths of the first `at[i]` layers.
fn draw_order<'a>(
    paths: Vec<(usize, Vec<Op<'a>>)>,
    extras: Vec<Vec<Op<'a>>>,
    at: Vec<usize>,
) -> Vec<Op<'a>> {
    let mut ops = Vec::with_capacity(paths.len() + extras.len());
    let mut extras = extras.into_iter().zip(at).peekable();
    for (layer, path) in paths {
        while let Some((record, _)) = extras.next_if(|&(_, at)| at <= layer) {
            ops.extend(record);
        }
        ops.extend(path);
    }
    ops.extend(extras.flat_map(|(record, _)| record));
    ops
}

/// The extra records of a poster for `layout`, checked against it.
fn parse_extras<'a>(layout: &Layout, extras: &'a [u8]) -> Result<Scene<'a>, PosterError> {
    let scene = scene::parse(extras).map_err(PosterError::Extras)?;
    if (scene.width, scene.height) != (layout.width, layout.height) {
        return Err(PosterError::Canvas(
            scene.width,
            scene.height,
            layout.width,
            layout.height,
        ));
    }
    Ok(scene)
}

/// The IDAT parts of the poster (map and extra records) from the bundle
/// file, in at least `bands` bands and chunks of `chunk_bytes`, on the
/// current thread pool.
fn render_parts(
    bundle_path: &Path,
    layout: &Layout,
    extras: &[u8],
    bands: u32,
    chunk_bytes: usize,
) -> Result<Vec<Vec<u8>>, PosterError> {
    let bundle = Bundle::open(bundle_path)?;
    let scene = parse_extras(layout, extras)?;
    let at = extras_at(layout, scene.records.len())?;
    let (width, height) = (layout.width, layout.height);
    // Each map path is prepared in the job that cleans it: the cleaned paths
    // (one per road edge with --road-render separate) are not all kept.
    let paths = map::build_each(&bundle, layout, |path| {
        (
            path.layer,
            prepare::path_ops(&path.record(), width, height, Raster::Agg),
        )
    })?;
    let extra_ops = prepare::prepare_each(&scene.records, width, height, Raster::Agg)
        .map_err(PosterError::Prepare)?;
    let ops = draw_order(paths, extra_ops, at);
    let chunks = render::chunks(width, height, chunk_bytes, bands);
    Ok(render::render_encoded(
        &ops,
        width,
        &chunks,
        png::COMPRESS_LEVEL,
        Raster::Agg,
    )?)
}

fn check_options(options: &PosterOptions<'_>) -> Result<(), PosterError> {
    if options.threads == 0 || options.png_threads == 0 || options.bands == 0 {
        return Err(PosterError::Threads);
    }
    Ok(())
}

/// The pool that renders and compresses a poster of `options` on `layout`'s
/// canvas in chunks of `chunk_bytes`: `threads`, or `png_threads` if more,
/// but no more PNG threads than chunks (as `idat::encode`).
fn poster_pool(
    options: &PosterOptions<'_>,
    layout: &Layout,
    chunk_bytes: usize,
) -> Result<rayon::ThreadPool, PosterError> {
    let chunks = idat::chunk_rows(layout.width, layout.height, chunk_bytes).len();
    thread_pool(options.threads.max(options.png_threads.min(chunks)))
}

fn thread_pool(threads: usize) -> Result<rayon::ThreadPool, PosterError> {
    Ok(rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?)
}

/// Write the PNG of the IDAT parts of the poster of `layout` to `out`.
fn write_parts(
    parts: &[Vec<u8>],
    layout: &Layout,
    options: &PosterOptions<'_>,
    out: &mut impl Write,
) -> Result<(), PosterError> {
    png::write(
        out,
        parts,
        layout.width,
        layout.height,
        layout.dpi,
        options.software,
    )?;
    Ok(())
}

/// Create (or truncate) `out_path` and write the PNG of the parts to it.
fn write_parts_file(
    parts: &[Vec<u8>],
    layout: &Layout,
    options: &PosterOptions<'_>,
    out_path: &Path,
) -> Result<(), PosterError> {
    let file = std::fs::File::create(out_path).map_err(PngError::Io)?;
    let mut writer = BufWriter::new(file);
    write_parts(parts, layout, options, &mut writer)?;
    writer.flush().map_err(PngError::Io)?;
    Ok(())
}

/// The layout and the IDAT parts of the poster of `render_png`, in chunks of `chunk_bytes`.
fn poster_parts(
    bundle_path: &Path,
    layout_json: &str,
    extras: &[u8],
    options: &PosterOptions<'_>,
    chunk_bytes: usize,
) -> Result<(Layout, Vec<Vec<u8>>), PosterError> {
    check_options(options)?;
    let layout = Layout::parse(layout_json)?;
    let parts = poster_pool(options, &layout, chunk_bytes)?
        .install(|| render_parts(bundle_path, &layout, extras, options.bands, chunk_bytes))?;
    Ok((layout, parts))
}

/// Render the poster of `bundle_path` (a prepared bundle file), `layout_json`
/// (LAYOUT.md) and `extras` (a FORMAT.md scene of the records after the map,
/// for the same canvas) and write it to `out` as a PNG. Nothing is written
/// on an error before the PNG is complete in memory (only its compressed data).
pub fn render_png(
    bundle_path: &Path,
    layout_json: &str,
    extras: &[u8],
    options: &PosterOptions<'_>,
    out: &mut impl Write,
) -> Result<(), PosterError> {
    let (layout, parts) = poster_parts(bundle_path, layout_json, extras, options, CHUNK_BYTES)?;
    write_parts(&parts, &layout, options, out)
}

/// `render_png` into the file `out_path` (created or truncated). The file is
/// not created on a render error.
pub fn render_png_file(
    bundle_path: &Path,
    layout_json: &str,
    extras: &[u8],
    options: &PosterOptions<'_>,
    out_path: &Path,
) -> Result<(), PosterError> {
    let (layout, parts) = poster_parts(bundle_path, layout_json, extras, options, CHUNK_BYTES)?;
    write_parts_file(&parts, &layout, options, out_path)
}

/// The map of a bundle and layout prepared once for several posters that
/// differ in colors only (`--all-themes`): `render_png` of each poster
/// gives the bytes of `poster::render_png`, with the map paths, strokes and
/// coverage computed once (coverage.rs). A poster whose layout has other
/// map geometry is rendered from the bundle file.
#[derive(Debug)]
pub struct SharedMap {
    bundle_path: PathBuf,
    coverage: MapCoverage,
    /// The bands of the coverage (and of a poster rendered from the bundle file).
    bands: u32,
    chunk_bytes: usize,
}

impl SharedMap {
    /// The coverage of the map of `layout_json` from the bundle file, on
    /// `threads` threads, in at least `bands` bands.
    pub fn build(
        bundle_path: &Path,
        layout_json: &str,
        threads: usize,
        bands: u32,
    ) -> Result<Self, PosterError> {
        Self::build_in(bundle_path, layout_json, threads, bands, CHUNK_BYTES)
    }

    /// `build` with chunks of `chunk_bytes`.
    fn build_in(
        bundle_path: &Path,
        layout_json: &str,
        threads: usize,
        bands: u32,
        chunk_bytes: usize,
    ) -> Result<Self, PosterError> {
        if threads == 0 || bands == 0 {
            return Err(PosterError::Threads);
        }
        let layout = Layout::parse(layout_json)?;
        let bundle = Bundle::open(bundle_path)?;
        let coverage = thread_pool(threads)?
            .install(|| MapCoverage::build(&bundle, &layout, chunk_bytes, bands))?;
        Ok(Self {
            bundle_path: bundle_path.to_owned(),
            coverage,
            bands,
            chunk_bytes,
        })
    }

    /// `poster::render_png` of a poster of this map (`options.bands` is not
    /// used: the bands of the coverage are).
    pub fn render_png(
        &self,
        layout_json: &str,
        extras: &[u8],
        options: &PosterOptions<'_>,
        out: &mut impl Write,
    ) -> Result<(), PosterError> {
        let (layout, parts) = self.poster_parts(layout_json, extras, options)?;
        write_parts(&parts, &layout, options, out)
    }

    /// `render_png` into the file `out_path` (created or truncated). The
    /// file is not created on a render error.
    pub fn render_png_file(
        &self,
        layout_json: &str,
        extras: &[u8],
        options: &PosterOptions<'_>,
        out_path: &Path,
    ) -> Result<(), PosterError> {
        let (layout, parts) = self.poster_parts(layout_json, extras, options)?;
        write_parts_file(&parts, &layout, options, out_path)
    }

    fn poster_parts(
        &self,
        layout_json: &str,
        extras: &[u8],
        options: &PosterOptions<'_>,
    ) -> Result<(Layout, Vec<Vec<u8>>), PosterError> {
        check_options(options)?;
        let layout = Layout::parse(layout_json)?;
        let parts = poster_pool(options, &layout, self.chunk_bytes)?
            .install(|| self.render_parts(&layout, extras))?;
        Ok((layout, parts))
    }

    /// The IDAT parts of a poster of this map; from the bundle file if the
    /// layout has other map geometry.
    fn render_parts(&self, layout: &Layout, extras: &[u8]) -> Result<Vec<Vec<u8>>, PosterError> {
        let from_bundle = || {
            render_parts(
                &self.bundle_path,
                layout,
                extras,
                self.bands,
                self.chunk_bytes,
            )
        };
        if !self.coverage.matches(layout) {
            return from_bundle();
        }
        let scene = parse_extras(layout, extras)?;
        let at = extras_at(layout, scene.records.len())?;
        let records =
            prepare::prepare_each(&scene.records, layout.width, layout.height, Raster::Agg)
                .map_err(PosterError::Prepare)?;
        let ops: Vec<(usize, Op<'_>)> = records
            .into_iter()
            .zip(at)
            .flat_map(|(ops, at)| ops.into_iter().map(move |op| (at, op)))
            .collect();
        match self
            .coverage
            .render_encoded(layout, &ops, png::COMPRESS_LEVEL)
        {
            Some(parts) => Ok(parts?),
            None => from_bundle(),
        }
    }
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
        for (threads, bands) in [(1, 16), (2, 2), (4, 16), (3, 7)] {
            assert!(
                render(threads, bands).expect("threads") == one,
                "{threads} threads, {bands} bands"
            );
        }
    }

    /// The layout as version 3, its roads drawn as `roads_separate` (one path per edge).
    fn separate_layout_json() -> String {
        layout_json()
            .replacen("\"version\": 1", "\"version\": 3", 1)
            .replacen(
                r#"{"kind": "roads", "road_class": 5, "twins": "keep"}"#,
                r#"{"kind": "roads_separate", "twins": "keep", "strokes": [[0.9, 0.5, 0.1, 1],
                [0.2, 0.8, 0.3, 0.5], null, null, null, [0.9, 0.5, 0.1, 1]],
                "stroke_widths": [2.5, 4, 0, 0, 0, 2.5]}"#,
                1,
            )
    }

    #[test]
    fn separate_roads_render_the_same_bytes_for_any_thread_and_band_count() {
        let layout = separate_layout_json();
        let extras = extras(100, 100);
        let one = render_with(&layout, &extras, 1, 1).expect("one thread");
        // The class 0 and 1 edges are drawn too: not the combined class 5 path alone.
        assert!(one != render(1, 1).expect("combined"));
        for (threads, bands) in [(2, 2), (4, 16), (3, 7), (8, 5)] {
            assert!(
                render_with(&layout, &extras, threads, bands).expect("threads") == one,
                "{threads} threads, {bands} bands"
            );
        }
        // A version 2 layout cannot have roads_separate: an invalid input.
        let v2 = layout.replacen("\"version\": 3", "\"version\": 2", 1);
        let error = render_with(&v2, &extras, 1, 1).unwrap_err();
        assert!(
            error.is_invalid_input() && error.to_string().contains("version 3"),
            "{error}"
        );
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

    /// The layout as version 2 with `extras_at`.
    fn layout_at(extras_at: &str) -> String {
        layout_json().replacen(
            "\"version\": 1",
            &format!("\"version\": 2, \"extras_at\": {extras_at}"),
            1,
        )
    }

    /// Extra records: one hillshade of alpha 0.5 in `rgb` over the whole 100x100 canvas.
    fn hillshade_extras(rgb: [u8; 3]) -> Vec<u8> {
        let mut w = SceneWriter::new(100, 100, true);
        let edge: Vec<f64> = (0..100).map(|i| f64::from(i) / 99.0).collect();
        w.hillshade([0, 0, 100, 100], rgb, 2, &[0.5; 4], &edge, &edge);
        w.finish()
    }

    fn render_with(
        layout: &str,
        extras: &[u8],
        threads: usize,
        bands: u32,
    ) -> Result<Vec<u8>, PosterError> {
        let mut out = Vec::new();
        render_png(
            &fixture(),
            layout,
            extras,
            &options(threads, bands),
            &mut out,
        )?;
        Ok(out)
    }

    fn rgb_pixels(png_bytes: &[u8]) -> Vec<u8> {
        let decoder = ::png::Decoder::new(std::io::Cursor::new(png_bytes));
        let mut reader = decoder.read_info().expect("png");
        let mut rgb = vec![0; reader.output_buffer_size().expect("size")];
        reader.next_frame(&mut rgb).expect("frame");
        rgb
    }

    #[test]
    fn extra_records_are_drawn_between_the_map_layers() {
        // After the background (layer 0), before rail and roads.
        let bytes = render_with(&layout_at("[1]"), &hillshade_extras([255, 255, 255]), 1, 1)
            .expect("render");
        let rgb = rgb_pixels(&bytes);
        let px = |x: usize, y: usize| &rgb[(y * 100 + x) * 3..][..3];
        // Background (26, 51, 77) with alpha trunc(0.5 * 256 + 0.5) = 128:
        // p + (((255 - p) * 128) >> 8).
        let blend = |p: u8| p + ((((255 - i32::from(p)) * 128) >> 8) as u8);
        assert_eq!(px(50, 99), [blend(26), blend(51), blend(77)]);
        // Rail and roads are drawn over the hillshade: the pixels they cover
        // fully are the same as without the hillshade.
        let without = rgb_pixels(
            &render_with(
                &layout_json(),
                &SceneWriter::new(100, 100, true).finish(),
                1,
                1,
            )
            .expect("plain"),
        );
        let road_pixels = (0..rgb.len() / 3)
            .filter(|&i| without[i * 3..][..3] != [26, 51, 77])
            .collect::<Vec<_>>();
        assert!(!road_pixels.is_empty());
        let fully_covered = road_pixels
            .iter()
            .filter(|&&i| rgb[i * 3..][..3] == without[i * 3..][..3])
            .count();
        assert!(fully_covered > 0, "map layers drawn under the hillshade");
        // After every layer instead: every rail and road pixel changes (white ones stay white).
        let last = rgb_pixels(
            &render_with(&layout_at("[3]"), &hillshade_extras([255, 255, 255]), 1, 1)
                .expect("last"),
        );
        assert!(
            road_pixels
                .iter()
                .all(|&i| last[i * 3..][..3] != without[i * 3..][..3]
                    || without[i * 3..][..3] == [255, 255, 255])
        );
        // The same bytes on any thread and band count.
        for (threads, bands) in [(2, 2), (4, 16), (3, 7)] {
            assert!(
                render_with(
                    &layout_at("[1]"),
                    &hillshade_extras([255, 255, 255]),
                    threads,
                    bands
                )
                .expect("threads")
                    == bytes,
                "{threads} threads, {bands} bands"
            );
        }
    }

    #[test]
    fn extras_at_must_match_the_extra_records() {
        let extras = hillshade_extras([1, 2, 3]);
        for (layout, reason) in [
            (layout_at("[1, 2]"), "more positions than records"),
            (layout_at("[]"), "fewer positions than records"),
            (layout_at("[4]"), "past the last layer"),
            (
                layout_json().replacen("\"version\": 1", "\"version\": 1, \"extras_at\": [1]", 1),
                "version 1",
            ),
        ] {
            let error = render_with(&layout, &extras, 1, 1).unwrap_err();
            assert!(error.is_invalid_input(), "{reason}: {error}");
        }
    }

    #[test]
    fn a_hillshade_over_transparent_pixels_is_an_error() {
        // Before the background: the canvas is transparent.
        let error = render_with(&layout_at("[0]"), &hillshade_extras([1, 2, 3]), 2, 4).unwrap_err();
        assert!(
            matches!(
                error,
                PosterError::Render(RenderError::HillshadeNotOpaque(_))
            ),
            "{error}"
        );
        assert!(!error.is_invalid_input());
    }

    /// The layout in other colors (another theme): background, rail and road stroke.
    fn recolored(layout: &str) -> String {
        layout
            .replace("[0.1, 0.2, 0.3, 1]", "[0.7, 0.1, 0.4, 1]")
            .replace("[1, 1, 1, 1]", "[0.5, 0.5, 0, 0.8]")
            .replace("[0.9, 0.5, 0.1, 1]", "[0.2, 0.3, 0.9, 0.6]")
    }

    fn shared(layout: &str, threads: usize, bands: u32) -> SharedMap {
        SharedMap::build(&fixture(), layout, threads, bands).expect("shared map")
    }

    fn render_shared(
        map: &SharedMap,
        layout: &str,
        extras: &[u8],
        threads: usize,
    ) -> Result<Vec<u8>, PosterError> {
        let mut out = Vec::new();
        map.render_png(layout, extras, &options(threads, 1), &mut out)?;
        Ok(out)
    }

    #[test]
    fn a_shared_map_renders_each_theme_as_render_png() {
        let extras = extras(100, 100);
        // Extra records after the map, and between its layers.
        for base in [
            layout_json(),
            layout_at("[1, 2, 2]"),
            separate_layout_json(),
        ] {
            let themes = [base.clone(), recolored(&base)];
            assert!(themes[0] != themes[1], "the colors change");
            for (threads, bands) in [(1, 1), (1, 16), (3, 7), (8, 5)] {
                let map = shared(&themes[0], threads, bands);
                for theme in &themes {
                    let want = render_with(theme, &extras, 1, 1).expect("render_png");
                    for render_threads in [1, 4] {
                        assert!(
                            render_shared(&map, theme, &extras, render_threads).expect("shared")
                                == want,
                            "{threads} threads, {bands} bands, render on {render_threads}"
                        );
                    }
                }
            }
        }
        // A hillshade between the layers, its own extras.
        let hillshade = hillshade_extras([200, 10, 30]);
        let map = shared(&layout_at("[1]"), 2, 4);
        let theme = recolored(&layout_at("[1]"));
        assert!(
            render_shared(&map, &theme, &hillshade, 2).expect("shared")
                == render_with(&theme, &hillshade, 1, 1).expect("render_png")
        );
    }

    #[test]
    fn a_layout_with_other_geometry_is_rendered_from_the_bundle() {
        let map = shared(&layout_json(), 2, 4);
        let extras = extras(100, 100);
        for (other, reason) in [
            (
                layout_json().replace("\"stroke_width\": 1.5", "\"stroke_width\": 3"),
                "rail width",
            ),
            (
                layout_json().replace("\"road_class\": 5", "\"road_class\": 0"),
                "road class",
            ),
            (
                layout_json().replace("\"stroke\": [1, 1, 1, 1]", "\"stroke\": null"),
                "no rail stroke",
            ),
            (
                layout_json().replace(
                    "\"width\": 100, \"height\": 100",
                    "\"width\": 100, \"height\": 90",
                ),
                "canvas",
            ),
        ] {
            assert!(
                !map.coverage
                    .matches(&Layout::parse(&other).expect("layout")),
                "{reason}"
            );
            let extras = if reason == "canvas" {
                SceneWriter::new(100, 90, true).finish()
            } else {
                extras.clone()
            };
            assert!(
                render_shared(&map, &other, &extras, 1).expect(reason)
                    == render_with(&other, &extras, 1, 1).expect(reason),
                "{reason}"
            );
        }
    }

    #[test]
    fn a_failed_poster_does_not_change_the_others() {
        let map = shared(&layout_at("[1]"), 2, 4);
        let good_extras = extras(100, 100);
        let good = render_shared(&map, &layout_json(), &good_extras, 1).expect("good");
        for (error, reason) in [
            (
                render_shared(&map, "{", &good_extras, 1).unwrap_err(),
                "layout JSON",
            ),
            (
                render_shared(&map, &layout_json(), b"not a scene", 1).unwrap_err(),
                "extras",
            ),
            (
                render_shared(&map, &layout_json(), &extras(100, 99), 1).unwrap_err(),
                "canvas",
            ),
            (
                render_shared(&map, &layout_at("[1, 2]"), &good_extras, 1).unwrap_err(),
                "extras_at",
            ),
            (
                render_shared(&map, &layout_json(), &good_extras, 0).unwrap_err(),
                "threads",
            ),
        ] {
            assert!(error.is_invalid_input(), "{reason}: {error}");
        }
        // A hillshade before the background: a render error.
        let error =
            render_shared(&map, &layout_at("[0]"), &hillshade_extras([1, 2, 3]), 2).unwrap_err();
        assert!(
            matches!(
                error,
                PosterError::Render(RenderError::HillshadeNotOpaque(_))
            ),
            "{error}"
        );
        // Nothing is written on an error, and the next poster is the same as before.
        let mut out = Vec::new();
        assert!(
            map.render_png("{", &good_extras, &options(1, 1), &mut out)
                .is_err()
        );
        assert!(out.is_empty());
        assert!(render_shared(&map, &layout_json(), &good_extras, 1).expect("again") == good);
        // The map is shared: the version 1 layout matches the version 2 one.
        assert!(
            map.coverage
                .matches(&Layout::parse(&layout_json()).expect("layout"))
        );
    }

    #[test]
    fn a_shared_map_of_bad_inputs_is_an_error() {
        for (error, reason) in [
            (SharedMap::build(&fixture(), "{", 1, 1).err(), "layout JSON"),
            (
                SharedMap::build(&fixture(), &layout_json(), 0, 1).err(),
                "threads",
            ),
            (
                SharedMap::build(&fixture(), &layout_json(), 1, 0).err(),
                "bands",
            ),
            (
                SharedMap::build(
                    &fixture(),
                    &layout_json().replace("\"layer\": \"rail\"", "\"layer\": \"tram\""),
                    1,
                    1,
                )
                .err(),
                "missing array",
            ),
        ] {
            let error = error.expect(reason);
            assert!(error.is_invalid_input(), "{reason}: {error}");
        }
        let missing = SharedMap::build(Path::new("/nonexistent/x.mtpb"), &layout_json(), 1, 1)
            .expect_err("missing bundle");
        assert!(
            matches!(missing, PosterError::Bundle(BundleError::Io(_))),
            "{missing}"
        );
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

    /// The whole RGBA canvas of the poster of `layout` and `extras` (the
    /// tests' reference): map paths and extra records in draw order, one band.
    fn whole_canvas(layout: &str, extras: &[u8]) -> (Vec<u8>, u32, u32) {
        let layout = Layout::parse(layout).expect("layout");
        let bundle = Bundle::open(&fixture()).expect("bundle");
        let scene = parse_extras(&layout, extras).expect("extras");
        let at = extras_at(&layout, scene.records.len()).expect("at");
        let (width, height) = (layout.width, layout.height);
        let paths = map::build_each(&bundle, &layout, |path| {
            (
                path.layer,
                prepare::path_ops(&path.record(), width, height, Raster::Agg),
            )
        })
        .expect("paths");
        let extra_ops =
            prepare::prepare_each(&scene.records, width, height, Raster::Agg).expect("ops");
        let ops = draw_order(paths, extra_ops, at);
        let rgba = render::render(&ops, width, height, 1, Raster::Agg).expect("render");
        (rgba, width, height)
    }

    #[test]
    fn parts_are_the_encoded_whole_canvas_for_any_chunks_and_bands() {
        let extras = extras(100, 100);
        // 100 px rows of 400 bytes: chunks of 7, 13 and 100 rows.
        for layout in [
            layout_json(),
            layout_at("[1, 2, 2]"),
            separate_layout_json(),
        ] {
            let (rgba, width, height) = whole_canvas(&layout, &extras);
            for chunk_bytes in [400 * 7, 400 * 13 + 5, CHUNK_BYTES] {
                let want = crate::idat::encode_in_chunks(
                    &rgba,
                    width,
                    height,
                    png::COMPRESS_LEVEL,
                    1,
                    chunk_bytes,
                )
                .expect("encode");
                for (threads, bands) in [(1, 1), (2, 3), (4, 16), (3, 64)] {
                    let options = options(threads, bands);
                    let (_, parts) =
                        poster_parts(&fixture(), &layout, &extras, &options, chunk_bytes)
                            .expect("parts");
                    assert!(parts == want, "chunk {chunk_bytes} B, {bands} bands");
                    let map = SharedMap::build_in(&fixture(), &layout, threads, bands, chunk_bytes)
                        .expect("shared map");
                    let (_, shared) = map
                        .poster_parts(&layout, &extras, &options)
                        .expect("shared");
                    assert!(
                        shared == want,
                        "shared, chunk {chunk_bytes} B, {bands} bands"
                    );
                }
            }
        }
    }

    #[test]
    fn nothing_is_written_on_an_error() {
        let dir = std::env::temp_dir().join(format!("mtp-poster-error-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("p.png");
        // A hillshade before the background (a render error), and a bad layout.
        let hillshade = hillshade_extras([1, 2, 3]);
        for (layout, extras) in [(layout_at("[0]"), &hillshade), ("{".to_owned(), &hillshade)] {
            assert!(render_png_file(&fixture(), &layout, extras, &options(2, 4), &path).is_err());
            assert!(!path.exists());
            let map = shared(&layout_at("[1]"), 2, 4);
            assert!(
                map.render_png_file(&layout, extras, &options(2, 4), &path)
                    .is_err()
            );
            assert!(!path.exists());
        }
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }
}
