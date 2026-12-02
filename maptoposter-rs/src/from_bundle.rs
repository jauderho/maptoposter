//! The `check-bundle` and `from-bundle` commands: the map part of the
//! display list built from a prepared bundle and a layout (map.rs), checked
//! against a recorded scene or rendered with the rest of a recorded scene.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};

use mtp_render::bundle::Bundle;
use mtp_render::geom::Raster;
use mtp_render::layout::Layout;
use mtp_render::map::{self, MapPath};
use mtp_render::prepare::{self, Fonts, TextMode};
use mtp_render::scene::{self, Record};
use mtp_render::{png, render};

/// Largest vertex deviation (px) that `check-bundle` accepts.
pub const MAX_VERTEX_DEVIATION: f64 = 1e-9;

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

fn open(bundle: &Path, layout: &Path) -> Result<(Bundle, Layout)> {
    let b = Bundle::open(bundle).with_context(|| format!("invalid bundle {}", bundle.display()))?;
    let l = Layout::open(layout).with_context(|| format!("invalid layout {}", layout.display()))?;
    Ok((b, l))
}

/// |a - b|: 0 for the same bits or two NaNs, infinite for one NaN.
fn deviation(a: f64, b: f64) -> f64 {
    if a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()) {
        0.0
    } else if a.is_nan() || b.is_nan() {
        f64::INFINITY
    } else {
        (a - b).abs()
    }
}

/// Per-layer result of the comparison.
#[derive(Default)]
struct LayerCheck {
    records: usize,
    vertices: usize,
    exact: usize,
    max_dev: f64,
    errors: Vec<String>,
}

/// `mtp-render check-bundle BUNDLE LAYOUT SCENE_DIR`: the built map records
/// must equal the first records of the recorded scene. Returns false on a mismatch.
pub fn check(bundle_path: &Path, layout_path: &Path, scene_dir: &Path) -> Result<bool> {
    let (bundle, layout) = open(bundle_path, layout_path)?;
    let paths = map::build(&bundle, &layout)?;
    let data = std::fs::read(scene_dir.join("scene.bin")).context("cannot read scene.bin")?;
    let scene = scene::parse(&data).context("cannot parse scene.bin")?;
    ensure!(
        (scene.width, scene.height) == (layout.width, layout.height),
        "canvas {}x{} in the scene, {}x{} in the layout",
        scene.width,
        scene.height,
        layout.width,
        layout.height
    );
    ensure!(
        scene.records.len() >= paths.len(),
        "{} built records, the scene has {}",
        paths.len(),
        scene.records.len()
    );
    let mut layers: Vec<LayerCheck> = layout
        .layers
        .iter()
        .map(|_| LayerCheck::default())
        .collect();
    for (i, (built, recorded)) in paths.iter().zip(&scene.records).enumerate() {
        let c = &mut layers[built.layer];
        c.records += 1;
        let Record::Path(r) = recorded else {
            c.errors
                .push(format!("record {i}: the scene has no PATH here"));
            continue;
        };
        let style = (
            r.fill,
            r.stroke,
            r.stroke_width,
            r.cap,
            r.join,
            r.antialiased,
            r.clip,
        );
        let want = (
            built.fill,
            built.stroke,
            built.stroke_width,
            built.cap,
            built.join,
            built.antialiased,
            built.clip,
        );
        if style != want {
            c.errors
                .push(format!("record {i}: style {want:?}, recorded {style:?}"));
        }
        if built.codes != r.codes {
            c.errors.push(format!(
                "record {i}: {} codes, recorded {} (first difference at {:?})",
                built.codes.len(),
                r.codes.len(),
                built.codes.iter().zip(r.codes).position(|(a, b)| a != b)
            ));
            continue;
        }
        c.vertices += built.codes.len();
        for j in 0..built.codes.len() {
            let (dx, dy) = (
                deviation(built.xy[2 * j], r.xy.get(2 * j)),
                deviation(built.xy[2 * j + 1], r.xy.get(2 * j + 1)),
            );
            c.exact += usize::from(dx == 0.0 && dy == 0.0);
            c.max_dev = c.max_dev.max(dx).max(dy);
        }
    }
    let mut ok = true;
    println!(
        "{:<20} {:>8} {:>10} {:>10} {:>12}  result",
        "layer", "records", "vertices", "exact", "max dev px"
    );
    for (layer, c) in layout.layers.iter().zip(&layers) {
        let good = c.errors.is_empty() && c.max_dev <= MAX_VERTEX_DEVIATION;
        ok &= good;
        println!(
            "{:<20} {:>8} {:>10} {:>10} {:>12.3e}  {}",
            layer.label,
            c.records,
            c.vertices,
            c.exact,
            c.max_dev,
            if good { "ok" } else { "MISMATCH" }
        );
        for e in c.errors.iter().take(5) {
            println!("    {e}");
        }
    }
    let total: usize = layers.iter().map(|c| c.vertices).sum();
    let exact: usize = layers.iter().map(|c| c.exact).sum();
    let max_dev = layers.iter().map(|c| c.max_dev).fold(0.0, f64::max);
    println!(
        "map records {} of {} scene records; vertices {total}, bit-identical {exact}; max deviation {max_dev:.3e} px: {}",
        paths.len(),
        scene.records.len(),
        if ok { "OK" } else { "MISMATCH" }
    );
    Ok(ok)
}

/// Options of `from-bundle`.
pub struct RenderArgs {
    pub bundle: PathBuf,
    pub layout: PathBuf,
    pub scene_dir: PathBuf,
    pub out: PathBuf,
    pub threads: usize,
    pub bands: u32,
    pub verbose: bool,
}

/// `mtp-render from-bundle`: the map from the bundle, then the scene's
/// records after its map part (fades, text), with Agg and glyph bitmaps.
pub fn render_png(args: &RenderArgs) -> Result<()> {
    let start = Instant::now();
    let t = Instant::now();
    let (bundle, layout) = open(&args.bundle, &args.layout)?;
    let open_ms = ms(t);

    let t = Instant::now();
    let paths: Vec<MapPath> = map::build(&bundle, &layout)?;
    let build_ms = ms(t);

    let t = Instant::now();
    let data = std::fs::read(args.scene_dir.join("scene.bin")).context("cannot read scene.bin")?;
    let mut scene = scene::parse(&data).context("cannot parse scene.bin")?;
    if scene.records.len() < paths.len()
        || scene.records[..paths.len()]
            .iter()
            .any(|r| !matches!(r, Record::Path(_)))
    {
        bail!(
            "the scene does not start with {} map PATH records",
            paths.len()
        );
    }
    let rest = scene.records.split_off(paths.len());
    let records: Vec<Record<'_>> = paths
        .iter()
        .map(|p| Record::Path(p.record()))
        .chain(rest)
        .collect();
    let scene_ms = ms(t);

    let t = Instant::now();
    let fonts = Fonts::load(&scene, TextMode::Bitmaps)?;
    let ops = prepare::prepare_records(
        &records,
        layout.width,
        layout.height,
        &fonts,
        TextMode::Bitmaps,
        Raster::Agg,
    )?;
    let prepare_ms = ms(t);

    let t = Instant::now();
    let (rgba, _) = render::render(&ops, layout.width, layout.height, args.bands, Raster::Agg)?;
    let raster_ms = ms(t);

    let t = Instant::now();
    let parts = png::encode(&rgba, layout.width, layout.height, args.threads)?;
    let bytes = png::file_bytes(&parts, layout.width, layout.height, layout.dpi as f32)?;
    let encode_ms = ms(t);
    std::fs::write(&args.out, &bytes)
        .with_context(|| format!("cannot write {}", args.out.display()))?;

    if args.verbose {
        let vertices: usize = paths.iter().map(|p| p.codes.len()).sum();
        eprintln!(
            "{}x{} @ {} dpi: {} layers, {} map records ({vertices} vertices) + {} scene records, {} threads, {} bands",
            layout.width,
            layout.height,
            layout.dpi,
            layout.layers.len(),
            paths.len(),
            records.len() - paths.len(),
            args.threads,
            args.bands
        );
        eprintln!("open      {open_ms:8.2} ms  (bundle map, layout)");
        eprintln!("build     {build_ms:8.2} ms  (map paths from the bundle)");
        eprintln!("scene     {scene_ms:8.2} ms  (read the scene for fades and text)");
        eprintln!("prepare   {prepare_ms:8.2} ms  (strokes, polygons)");
        eprintln!("raster    {raster_ms:8.2} ms");
        eprintln!("encode    {encode_ms:8.2} ms");
        eprintln!("total     {:8.2} ms", ms(start));
    }
    Ok(())
}
