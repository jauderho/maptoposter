//! mtp-render: validate a prepared bundle, or render a poster from a bundle as
//! maptoposter's native extension does.
//!
//! Usage:
//!   mtp-render bundle-info BUNDLE.mtpb
//!   mtp-render from-bundle BUNDLE.mtpb LAYOUT.json EXTRAS.bin OUT.png [--threads N]
//!              [--bands N] [--verbose]
//!
//!   bundle-info        validate a prepared render bundle (maptoposter/BUNDLE_FORMAT.md)
//!                      and print its array table and metadata
//!   from-bundle        render the poster as maptoposter's native extension does
//!                      (poster.rs): the map records built from the bundle, then
//!                      the extra records (fades, glyph bitmaps, other paths) of
//!                      EXTRAS.bin, a scene file; export_layout.py writes LAYOUT.json
//!                      and EXTRAS.bin. OUT.png is 8-bit RGB, pHYs at the layout dpi
//!   --threads N        worker threads for preparation, bands and PNG encode
//!                      (default: available CPUs)
//!   --bands N          horizontal bands rendered in parallel at least (default:
//!                      threads; each 2 MiB PNG row chunk is one band or more);
//!                      the pixels are the same for every band count
//!   --verbose, -v      print the render time to stderr

mod from_bundle;

use std::path::PathBuf;

use anyhow::{Context, Result, bail};

use mtp_render::bundle;

const USAGE: &str = "usage: mtp-render bundle-info BUNDLE.mtpb\n       mtp-render from-bundle BUNDLE.mtpb LAYOUT.json EXTRAS.bin OUT.png [--threads N] [--bands N] [--verbose]";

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

/// Positional arguments and `--threads N`, `--bands N`, `--verbose` of `from-bundle`.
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

/// `mtp-render from-bundle` (from_bundle.rs).
fn from_bundle_command(args: impl Iterator<Item = String>) -> Result<()> {
    let (positional, threads, bands, verbose) = bundle_command_args(args)?;
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .context("cannot start the thread pool")?;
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
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        Some("bundle-info") => bundle_info(args),
        Some("from-bundle") => from_bundle_command(args),
        Some("--help" | "-h") => {
            println!("{USAGE}");
            Ok(())
        }
        _ => bail!("{USAGE}"),
    }
}
