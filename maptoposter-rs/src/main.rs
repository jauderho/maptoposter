//! mtp-render: render a recorded maptoposter scene (FORMAT.md) to PNG with
//! tiny-skia or a Rust port of Agg's rasterizer (Phase 0 spikes of PORT.md).
//!
//! Usage:
//!   mtp-render SCENE_DIR OUT.png [--threads N] [--bands N] [--text shaped|bitmaps]
//!              [--raster skia|agg] [--verbose]
//!   mtp-render bundle-info BUNDLE.mtpb
//!   mtp-render check-bundle BUNDLE.mtpb LAYOUT.json SCENE_DIR [--threads N]
//!   mtp-render from-bundle BUNDLE.mtpb LAYOUT.json EXTRAS.bin OUT.png [--threads N]
//!              [--bands N] [--verbose]
//!
//!   SCENE_DIR          directory with scene.bin (export_scene.py output)
//!   OUT.png            output file (8-bit RGB, pHYs at the scene dpi)
//!   --threads N        worker threads for preparation, bands and PNG encode
//!                      (default: available CPUs)
//!   --bands N          horizontal bands rendered in parallel (default: threads);
//!                      the pixels are the same for every band count
//!   --text MODE        shaped (default): rustybuzz shaping, glyph outlines filled
//!                      by the rasterizer; bitmaps: blit the glyph bitmaps recorded
//!                      from matplotlib
//!   --raster NAME      skia (default): tiny-skia 0.12; agg: Agg's exact-area
//!                      cell rasterizer and straight-alpha blender (agg.rs)
//!   --verbose, -v      print stage timings and the operations drawn per band
//!                      to stderr
//!   bundle-info        validate a prepared render bundle (maptoposter/BUNDLE_FORMAT.md)
//!                      and print its array table and metadata
//!   check-bundle       build the map records from the bundle and the layout
//!                      (LAYOUT.md, export_layout.py) and compare them with the
//!                      first records of the recorded scene: same count, codes and
//!                      styles, vertices within 1e-9 px; exit 1 on a difference
//!   from-bundle        render the poster as maptoposter's native extension does
//!                      (poster.rs): the map records built from the bundle, then
//!                      the extra records (fades, glyph bitmaps, other paths) of
//!                      EXTRAS.bin, a scene file; export_layout.py writes LAYOUT.json
//!                      and EXTRAS.bin
//!
//! Relative font paths in the scene are read from the working directory, else
//! from the repository root.

mod from_bundle;

use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};

use mtp_render::geom::Raster;
use mtp_render::prepare::TextMode;
use mtp_render::{bundle, png, prepare, render, scene};

struct Args {
    scene_dir: PathBuf,
    out: PathBuf,
    threads: usize,
    bands: u32,
    text: TextMode,
    raster: Raster,
    verbose: bool,
}

const USAGE: &str = "usage: mtp-render SCENE_DIR OUT.png [--threads N] [--bands N] [--text shaped|bitmaps] [--raster skia|agg] [--verbose]\n       mtp-render bundle-info BUNDLE.mtpb\n       mtp-render check-bundle BUNDLE.mtpb LAYOUT.json SCENE_DIR [--threads N]\n       mtp-render from-bundle BUNDLE.mtpb LAYOUT.json EXTRAS.bin OUT.png [--threads N] [--bands N] [--verbose]";

fn parse_args() -> Result<Args> {
    let mut positional = Vec::new();
    let mut threads = None;
    let mut bands = None;
    let mut text = TextMode::Shaped;
    let mut raster = Raster::Skia;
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
                    "agg" => Raster::Agg,
                    other => bail!("--raster must be skia or agg, not {other}"),
                }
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
        threads,
        bands,
        text,
        raster,
        verbose,
    })
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

/// `mtp-render bundle-info BUNDLE.mtpb`: validate a bundle and print its array table.
fn bundle_info(mut args: impl Iterator<Item = String>) -> Result<()> {
    let (Some(path), None) = (args.next(), args.next()) else {
        bail!("expected one BUNDLE.mtpb\n{USAGE}");
    };
    let bundle = bundle::Bundle::open(std::path::Path::new(&path))
        .with_context(|| format!("invalid bundle {path}"))?;
    print!(
        "{}",
        bundle
            .table_text()
            .with_context(|| format!("invalid bundle {path}"))?
    );
    Ok(())
}

/// Positional arguments and `--threads N`, `--bands N`, `--verbose` of the bundle commands.
fn bundle_command_args(
    args: impl Iterator<Item = String>,
) -> Result<(Vec<PathBuf>, usize, u32, bool)> {
    let mut it = args;
    let (mut positional, mut threads, mut bands, mut verbose) = (Vec::new(), None, None, false);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--threads" => {
                threads = Some(
                    it.next()
                        .context("--threads needs a value")?
                        .parse::<usize>()
                        .context("--threads")?,
                );
            }
            "--bands" => {
                bands = Some(
                    it.next()
                        .context("--bands needs a value")?
                        .parse::<u32>()
                        .context("--bands")?,
                );
            }
            "--verbose" | "-v" => verbose = true,
            s if s.starts_with('-') => bail!("unknown option {s}\n{USAGE}"),
            _ => positional.push(PathBuf::from(arg)),
        }
    }
    let threads =
        threads.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from));
    let bands = bands.unwrap_or(threads as u32);
    if threads == 0 || bands == 0 {
        bail!("--threads and --bands must be at least 1");
    }
    Ok((positional, threads, bands, verbose))
}

/// `check-bundle` and `from-bundle` (from_bundle.rs).
fn bundle_command(command: &str, args: impl Iterator<Item = String>) -> Result<()> {
    let (positional, threads, bands, verbose) = bundle_command_args(args)?;
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .context("cannot start the thread pool")?;
    if command == "check-bundle" {
        let [bundle, layout, scene_dir]: [PathBuf; 3] = positional
            .try_into()
            .map_err(|_| anyhow::anyhow!("expected BUNDLE LAYOUT SCENE_DIR\n{USAGE}"))?;
        if !from_bundle::check(&bundle, &layout, &scene_dir)? {
            bail!("the map records differ from the scene");
        }
        return Ok(());
    }
    let [bundle, layout, extras, out]: [PathBuf; 4] = positional
        .try_into()
        .map_err(|_| anyhow::anyhow!("expected BUNDLE LAYOUT EXTRAS OUT.png\n{USAGE}"))?;
    from_bundle::render_png(&from_bundle::RenderArgs {
        bundle,
        layout,
        extras,
        out,
        threads,
        bands,
        verbose,
    })
}

fn main() -> Result<()> {
    let start = Instant::now();
    match std::env::args().nth(1).as_deref() {
        Some("bundle-info") => return bundle_info(std::env::args().skip(2)),
        Some(command @ ("check-bundle" | "from-bundle")) => {
            return bundle_command(command, std::env::args().skip(2));
        }
        _ => {}
    }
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

    let t = Instant::now();
    let fonts = prepare::Fonts::load(&scene, args.text)?;
    let ops = prepare::prepare(&scene, &fonts, args.text, args.raster)?;
    let prepare_time = t.elapsed();

    let t = Instant::now();
    let (rgba, bands) = render::render(&ops, scene.width, scene.height, args.bands, args.raster)?;
    let raster_time = t.elapsed();

    let t = Instant::now();
    let parts = png::encode(&rgba, scene.width, scene.height, args.threads)?;
    let bytes = png::file_bytes(&parts, scene.width, scene.height, f64::from(scene.dpi))?;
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
            "scene {}x{} @ {} dpi, {}-byte coordinates, {} layers, {} records -> {} ops ({} prepared points), {} threads, {} bands, {:?} raster",
            scene.width,
            scene.height,
            scene.dpi,
            scene.coord_bytes,
            scene.layers.len(),
            scene.records.len(),
            ops.len(),
            points,
            args.threads,
            bands.len(),
            args.raster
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
