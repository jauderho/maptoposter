//! mtp-render: render a recorded maptoposter scene (FORMAT.md) to PNG with
//! tiny-skia or vello_cpu (Phase 0 spikes of PORT.md).
//!
//! Usage:
//!   mtp-render SCENE_DIR OUT.png [--raster skia|vello] [--vello-paths native|prepared]
//!              [--vello-parts N]
//!              [--threads N] [--bands N] [--text shaped|bitmaps] [--verbose]
//!
//!   SCENE_DIR          directory with scene.bin (export_scene.py output)
//!   OUT.png            output file (8-bit RGB, pHYs at the scene dpi)
//!   --raster R         skia (default): tiny-skia in parallel bands;
//!                      vello: vello_cpu with its own threads
//!   --vello-paths M    native (default): vello fills and strokes the recorded
//!                      paths; prepared: vello fills the outlines that the skia
//!                      backend prepares (tiny-skia stroker)
//!   --vello-parts N    native: submit opaque stroke-only paths in parts of
//!                      whole subpaths of about N vertices, so that vello's
//!                      threads share a large path (default 16384; 0: whole
//!                      paths, closest to Agg where parts overlap)
//!   --threads N        worker threads for preparation, bands, vello and PNG
//!                      encode (default: available CPUs); the pixels are the
//!                      same for every thread count
//!   --bands N          skia: horizontal bands rendered in parallel (default:
//!                      threads); the pixels are the same for every band count
//!   --text MODE        shaped (default): rustybuzz shaping, glyph outlines filled
//!                      by tiny-skia; bitmaps: blit the glyph bitmaps recorded
//!                      from matplotlib
//!   --verbose, -v      print stage timings and the operations drawn per band
//!                      to stderr
//!
//! Relative font paths in the scene are read from the working directory, else
//! from the repository root.

mod geom;
#[path = "../../native/src/idat.rs"]
mod idat;
mod png;
mod prepare;
mod render;
mod scene;
mod vello;

use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};

use crate::prepare::TextMode;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Raster {
    Skia,
    Vello,
}

struct Args {
    scene_dir: PathBuf,
    out: PathBuf,
    raster: Raster,
    vello_paths: vello::PathMode,
    vello_parts: usize,
    threads: usize,
    bands: u32,
    text: TextMode,
    verbose: bool,
}

const USAGE: &str = "usage: mtp-render SCENE_DIR OUT.png [--raster skia|vello] [--vello-paths native|prepared] [--vello-parts N] [--threads N] [--bands N] [--text shaped|bitmaps] [--verbose]";

fn parse_args() -> Result<Args> {
    let mut positional = Vec::new();
    let mut threads = None;
    let mut bands = None;
    let mut text = TextMode::Shaped;
    let mut raster = Raster::Skia;
    let mut vello_paths = vello::PathMode::Native;
    let mut vello_parts = vello::STROKE_PART_VERTICES;
    let mut verbose = false;
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut value = |name: &str| {
            it.next()
                .with_context(|| format!("{name} needs a value\n{USAGE}"))
        };
        match arg.as_str() {
            "--threads" => {
                threads = Some(value("--threads")?.parse::<usize>().context("--threads")?)
            }
            "--bands" => bands = Some(value("--bands")?.parse::<u32>().context("--bands")?),
            "--text" => {
                text = match value("--text")?.as_str() {
                    "shaped" => TextMode::Shaped,
                    "bitmaps" => TextMode::Bitmaps,
                    other => bail!("--text must be shaped or bitmaps, not {other}"),
                }
            }
            "--raster" => {
                raster = match value("--raster")?.as_str() {
                    "skia" => Raster::Skia,
                    "vello" => Raster::Vello,
                    other => bail!("--raster must be skia or vello, not {other}"),
                }
            }
            "--vello-paths" => {
                vello_paths = match value("--vello-paths")?.as_str() {
                    "native" => vello::PathMode::Native,
                    "prepared" => vello::PathMode::Prepared,
                    other => bail!("--vello-paths must be native or prepared, not {other}"),
                }
            }
            "--vello-parts" => {
                vello_parts = value("--vello-parts")?
                    .parse::<usize>()
                    .context("--vello-parts")?
            }
            "--verbose" | "-v" => verbose = true,
            "--help" | "-h" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            s if s.starts_with('-') => bail!("unknown option {s}\n{USAGE}"),
            _ => positional.push(PathBuf::from(arg)),
        }
    }
    let [scene_dir, out]: [PathBuf; 2] = positional
        .try_into()
        .map_err(|_| anyhow::anyhow!("expected SCENE_DIR and OUT.png\n{USAGE}"))?;
    let threads =
        threads.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from));
    if threads == 0 {
        bail!("--threads must be at least 1");
    }
    let bands = bands.unwrap_or(threads as u32);
    if bands == 0 {
        bail!("--bands must be at least 1");
    }
    Ok(Args {
        scene_dir,
        out,
        raster,
        vello_paths,
        vello_parts,
        threads,
        bands,
        text,
        verbose,
    })
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

fn main() -> Result<()> {
    let start = Instant::now();
    let args = parse_args()?;
    rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads)
        .build_global()
        .context("cannot start the thread pool")?;

    let t = Instant::now();
    let path = args.scene_dir.join("scene.bin");
    // One read; the parsed scene borrows these bytes (no copy of the arrays).
    let data = std::fs::read(&path).with_context(|| format!("cannot read {}", path.display()))?;
    let scene = scene::parse(&data).with_context(|| format!("cannot parse {}", path.display()))?;
    let parse_time = t.elapsed();

    if args.raster == Raster::Vello {
        return run_vello(&args, &scene, start, parse_time);
    }

    let t = Instant::now();
    let fonts = prepare::Fonts::load(&scene, args.text)?;
    let ops = prepare::prepare(&scene, &fonts, args.text)?;
    let prepare_time = t.elapsed();

    let t = Instant::now();
    let (rgba, bands) = render::render(&ops, scene.width, scene.height, args.bands)?;
    let raster_time = t.elapsed();

    let t = Instant::now();
    let parts = png::encode(&rgba, scene.width, scene.height, args.threads)?;
    let bytes = png::file_bytes(&parts, scene.width, scene.height, scene.dpi)?;
    let encode_time = t.elapsed();

    let t = Instant::now();
    std::fs::write(&args.out, &bytes)
        .with_context(|| format!("cannot write {}", args.out.display()))?;
    let write_time = t.elapsed();

    if args.verbose {
        let sum = |f: fn(&render::BandStats) -> Duration| bands.iter().map(f).sum::<Duration>();
        let points: usize = ops
            .iter()
            .map(|op| match &op.kind {
                prepare::OpKind::Fill(s) => s.points.len(),
                _ => 0,
            })
            .sum();
        eprintln!(
            "scene {}x{} @ {} dpi, {}-byte coordinates, {} layers, {} records -> {} ops ({} prepared points), {} threads, {} bands",
            scene.width,
            scene.height,
            scene.dpi,
            scene.coord_bytes,
            scene.layers.len(),
            scene.records.len(),
            ops.len(),
            points,
            args.threads,
            bands.len()
        );
        eprintln!("parse     {:8.2} ms", ms(parse_time));
        eprintln!(
            "prepare   {:8.2} ms  (strokes, polygons, text shaping)",
            ms(prepare_time)
        );
        eprintln!("raster    {:8.2} ms  (bands, wall)", ms(raster_time));
        eprintln!(
            "  paths   {:8.2} ms  (summed over bands)",
            ms(sum(|b| b.paths))
        );
        eprintln!(
            "  fades   {:8.2} ms  (summed over bands)",
            ms(sum(|b| b.fades))
        );
        eprintln!(
            "  text    {:8.2} ms  (summed over bands)",
            ms(sum(|b| b.text))
        );
        eprintln!(
            "render    {:8.2} ms  (prepare + raster)",
            ms(prepare_time + raster_time)
        );
        eprintln!("encode    {:8.2} ms", ms(encode_time));
        eprintln!("write     {:8.2} ms", ms(write_time));
        eprintln!("total     {:8.2} ms", ms(start.elapsed()));
        for b in &bands {
            eprintln!(
                "band rows {:5}..{:5}: {:5} ops, paths {:7.2} ms, fades {:6.2} ms, text {:6.2} ms",
                b.top,
                b.top + b.rows,
                b.ops,
                ms(b.paths),
                ms(b.fades),
                ms(b.text)
            );
        }
    }
    Ok(())
}

fn run_vello(
    args: &Args,
    scene: &scene::Scene<'_>,
    start: Instant,
    parse_time: Duration,
) -> Result<()> {
    let t = Instant::now();
    let fonts = prepare::Fonts::load(scene, args.text)?;
    let items = vello::prepare(scene, &fonts, args.text, args.vello_paths, args.vello_parts)?;
    let prepare_time = t.elapsed();

    let t = Instant::now();
    let (rgba, stats) = vello::render(&items, scene.width, scene.height, args.threads)?;
    let raster_time = t.elapsed();

    let t = Instant::now();
    let parts = png::encode(&rgba, scene.width, scene.height, args.threads)?;
    let bytes = png::file_bytes(&parts, scene.width, scene.height, scene.dpi)?;
    let encode_time = t.elapsed();

    let t = Instant::now();
    std::fs::write(&args.out, &bytes)
        .with_context(|| format!("cannot write {}", args.out.display()))?;
    let write_time = t.elapsed();

    if args.verbose {
        eprintln!(
            "scene {}x{} @ {} dpi, {}-byte coordinates, {} records -> {} items, vello_cpu {:?} paths, {} threads, SIMD {}, {} batches",
            scene.width,
            scene.height,
            scene.dpi,
            scene.coord_bytes,
            scene.records.len(),
            items.len(),
            args.vello_paths,
            args.threads,
            stats.level,
            stats.batches
        );
        eprintln!("parse     {:8.2} ms", ms(parse_time));
        eprintln!(
            "prepare   {:8.2} ms  (paths, text shaping)",
            ms(prepare_time)
        );
        eprintln!("raster    {:8.2} ms  (vello, fades, text)", ms(raster_time));
        eprintln!("  paths   {:8.2} ms  (drawing calls)", ms(stats.paths));
        eprintln!(
            "  flush   {:8.2} ms  (wait for the path workers)",
            ms(stats.flush)
        );
        eprintln!(
            "  fine    {:8.2} ms  (coarse and fine rasterization)",
            ms(stats.fine)
        );
        eprintln!("  fades   {:8.2} ms", ms(stats.fades));
        eprintln!("  text    {:8.2} ms", ms(stats.text));
        eprintln!(
            "  unprem  {:8.2} ms  (to straight alpha)",
            ms(stats.unpremultiply)
        );
        eprintln!(
            "render    {:8.2} ms  (prepare + raster)",
            ms(prepare_time + raster_time)
        );
        eprintln!("encode    {:8.2} ms", ms(encode_time));
        eprintln!("write     {:8.2} ms", ms(write_time));
        eprintln!("total     {:8.2} ms", ms(start.elapsed()));
    }
    Ok(())
}
