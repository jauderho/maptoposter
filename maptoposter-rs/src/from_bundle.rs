//! The `from-bundle` command: the whole poster rendered from a prepared
//! bundle, a layout and the extra records (poster.rs).

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};

use mtp_render::poster::{self, PosterOptions};

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

/// Options of `from-bundle`.
pub struct RenderArgs {
    pub bundle: PathBuf,
    pub layout: PathBuf,
    pub extras: PathBuf,
    pub out: PathBuf,
    pub threads: usize,
    pub bands: u32,
    pub verbose: bool,
}

/// The text of the tEXt "Software" chunk: the layout's `png_software` (export_layout.py), Latin-1.
fn png_software(layout_json: &str) -> Result<Option<Vec<u8>>> {
    let value: serde_json::Value =
        serde_json::from_str(layout_json).context("invalid layout JSON")?;
    let Some(text) = value
        .get("png_software")
        .and_then(serde_json::Value::as_str)
    else {
        return Ok(None);
    };
    text.chars()
        .map(|c| u8::try_from(u32::from(c)).ok())
        .collect::<Option<Vec<u8>>>()
        .map(Some)
        .context("png_software is not Latin-1")
}

/// `mtp-render from-bundle`: the poster PNG as maptoposter's native extension
/// renders it (poster.rs): the map from the bundle, then the extra records.
pub fn render_png(args: &RenderArgs) -> Result<()> {
    let start = Instant::now();
    let layout = std::fs::read_to_string(&args.layout)
        .with_context(|| format!("cannot read {}", args.layout.display()))?;
    let extras = std::fs::read(&args.extras)
        .with_context(|| format!("cannot read {}", args.extras.display()))?;
    let software = png_software(&layout)?;
    let options = PosterOptions {
        software: software.as_deref(),
        threads: args.threads,
        png_threads: args.threads,
        bands: args.bands,
    };
    poster::render_png_file(&args.bundle, &layout, &extras, &options, &args.out)?;
    if args.verbose {
        eprintln!(
            "{}: {} threads, {} bands, {:.2} ms",
            args.out.display(),
            args.threads,
            args.bands,
            ms(start)
        );
    }
    Ok(())
}
