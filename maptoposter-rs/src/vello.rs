//! Second rasterizer: vello_cpu (sparse strips, exact area coverage).
//!
//! The paths go to one `RenderContext`. Fades and glyph bitmaps are not
//! vello drawings: at each one the drawings so far are rendered into the
//! buffer (`TargetInit::SrcOver`), the fade or glyphs are blended into the
//! buffer, and a new batch of drawings starts. The poster has a few such
//! breaks (the fades and the text are the last records).
//!
//! Two path modes:
//!
//! - `Native`: vello fills and strokes the recorded paths itself (its own
//!   flattening and stroker, round join, butt or square cap), clipped by a
//!   vello clip rectangle at Agg's geometry box (`ClipKind::Geometry`) when
//!   the path reaches past the box.
//! - `Prepared`: vello fills the outlines that the tiny-skia backend uses
//!   (prepare.rs: tiny-skia stroker, clipped polygons).
//!
//! The buffer is premultiplied RGBA. Fades and glyph bitmaps are blended over
//! opaque pixels, where premultiplied and straight alpha are the same bytes
//! (as in render.rs).
//!
//! Threads: vello's own multithreading (`RenderSettings::num_threads`). Each
//! path is rasterized to strips by one worker and recorded in submission
//! order, and each output region is drawn by one thread, so the pixels do not
//! depend on the thread count (tested below). One path is one worker's job, so
//! a very large opaque stroke-only path (Tokyo: 262k of the 517k vertices)
//! is cut into parts of whole subpaths (`STROKE_PART_VERTICES`), drawn one
//! after the other. The parts depend only on the path, not on the threads.
//! Where two parts overlap inside an edge pixel the coverage is a + b - ab
//! instead of Agg's min(a + b, 1); interiors are the same.

use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use rayon::prelude::*;
use vello_cpu::color::{AlphaColor, Srgb};
use vello_cpu::kurbo::{BezPath, Cap, Join, Rect, Stroke};
use vello_cpu::peniko::Fill;
use vello_cpu::{
    Level, PixmapMut, RasterizerSettings, RenderContext, RenderSettings, Resources, TargetInit,
};

use crate::geom::{ClipKind, Shape, clip_box, color8};
use crate::prepare::{self, Fonts, Op, OpKind, TextMode};
use crate::render::{blit_glyphs, fade_rows, unpremultiply};
use crate::scene::{CLOSEPOLY, FadeRecord, MOVETO, PathRecord, Record, Scene};

/// Non-antialiased paths (Agg `gamma_threshold(0.5)`): a pixel is set if its coverage is above this.
const ALIAS_THRESHOLD: u8 = 127;

/// How the paths reach vello.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathMode {
    /// vello fills and strokes the recorded paths.
    Native,
    /// vello fills the prepared outlines of the tiny-skia backend.
    Prepared,
}

/// Default for `prepare`'s `part_vertices`: opaque stroke-only paths are
/// submitted in parts of whole subpaths of about this many vertices, so that
/// vello's workers share a large path (Tokyo: one road path has 262k vertices).
pub const STROKE_PART_VERTICES: usize = 16_384;

/// One recorded path for vello: the path and how to paint it.
#[derive(Debug)]
pub struct VelloPath {
    /// The path; an opaque stroke-only path may be cut into parts of whole subpaths.
    parts: Vec<BezPath>,
    fill: Option<AlphaColor<Srgb>>,
    stroke: Option<(Stroke, AlphaColor<Srgb>)>,
    /// The clip rectangle, only if the path reaches past it.
    clip: Option<Rect>,
    antialiased: bool,
}

/// One drawing operation for the vello backend.
#[derive(Debug)]
pub enum Item<'a> {
    Path(VelloPath),
    Op(Op<'a>),
}

/// What the vello backend did.
#[derive(Clone, Debug, Default)]
pub struct VelloStats {
    /// SIMD level that vello_cpu selected.
    pub level: String,
    /// Batches of drawings rendered (a fade or glyph run after drawings ends a batch).
    pub batches: usize,
    /// Drawing calls (single-threaded: flattening, stroking, strips; multithreaded: hand-off to the workers).
    pub paths: Duration,
    /// `flush`: waiting for the workers and recording their strips (multithreaded).
    pub flush: Duration,
    /// `render_with`: coarse binning and fine rasterization into the buffer.
    pub fine: Duration,
    pub fades: Duration,
    pub text: Duration,
    /// Premultiplied to straight alpha.
    pub unpremultiply: Duration,
}

fn rgba(c: [u8; 4]) -> AlphaColor<Srgb> {
    AlphaColor::from_rgba8(c[0], c[1], c[2], c[3])
}

/// The operations for the vello backend, in draw order.
///
/// `part_vertices`: cut opaque stroke-only paths into parts of whole subpaths
/// with about this many vertices (0: never). The parts do not depend on the
/// thread count.
pub fn prepare<'a>(
    scene: &'a Scene<'a>,
    fonts: &Fonts,
    text: TextMode,
    mode: PathMode,
    part_vertices: usize,
) -> Result<Vec<Item<'a>>> {
    if mode == PathMode::Prepared {
        let ops = prepare::prepare(scene, fonts, text)?;
        return Ok(ops.into_iter().map(Item::Op).collect());
    }
    let items: Vec<Vec<Item<'a>>> = scene
        .records
        .par_iter()
        .enumerate()
        .map(|(i, record)| -> Result<Vec<Item<'a>>> {
            Ok(match record {
                Record::Path(p) => native_path(p, scene.width, scene.height, part_vertices)
                    .map(Item::Path)
                    .into_iter()
                    .collect(),
                _ => prepare::record_ops(scene, record, fonts, text)
                    .with_context(|| format!("record {i}"))?
                    .into_iter()
                    .map(Item::Op)
                    .collect(),
            })
        })
        .collect::<Result<_>>()?;
    Ok(items.into_iter().flatten().collect())
}

/// The recorded path as a kurbo path (MOVETO starts a subpath, CLOSEPOLY closes it, every other code is a line).
fn native_path(
    p: &PathRecord<'_>,
    width: u32,
    height: u32,
    part_vertices: usize,
) -> Option<VelloPath> {
    let fill = p.fill.map(|c| rgba(color8(c)));
    let stroke = p.stroke.filter(|_| p.stroke_width > 0.0).map(|c| {
        let cap = [Cap::Butt, Cap::Round, Cap::Square][usize::from(p.cap.min(2))];
        let join = [Join::Miter, Join::Round, Join::Bevel][usize::from(p.join.min(2))];
        let style = Stroke::new(p.stroke_width)
            .with_caps(cap)
            .with_join(join)
            .with_miter_limit(4.0); // Agg's default; no poster stroke uses miter joins.
        (style, rgba(color8(c)))
    });
    if fill.is_none() && stroke.is_none() {
        return None;
    }
    // Separate draws of an opaque color give the same interior pixels as one
    // draw; only edge pixels where two parts overlap can differ (coverage
    // a + b - ab instead of min(a + b, 1)).
    let split = part_vertices > 0
        && fill.is_none()
        && stroke.as_ref().is_some_and(|(_, c)| c.components[3] == 1.0);
    let mut parts = Vec::new();
    let mut path = BezPath::new();
    let mut part_start = 0;
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    // Start of the current subpath; a line after CLOSEPOLY starts there (as in Agg and tiny-skia).
    let mut start: Option<(f64, f64)> = None;
    let mut open = false;
    for (i, &code) in p.codes.iter().enumerate() {
        if code == CLOSEPOLY {
            if open {
                path.close_path();
                open = false;
            }
            continue;
        }
        let (x, y) = (p.xy.get(2 * i), p.xy.get(2 * i + 1));
        lo = [lo[0].min(x), lo[1].min(y)];
        hi = [hi[0].max(x), hi[1].max(y)];
        if code == MOVETO || start.is_none() {
            if split && i - part_start >= part_vertices {
                parts.push(std::mem::take(&mut path));
                part_start = i;
            }
            path.move_to((x, y));
            start = Some((x, y));
        } else {
            if !open && let Some(s) = start {
                path.move_to(s);
            }
            path.line_to((x, y));
        }
        open = true;
    }
    if !path.elements().is_empty() {
        parts.push(path);
    }
    if parts.is_empty() {
        return None;
    }
    // A stroke reaches at most width / 2 * sqrt(2) (square cap) past the vertices.
    let pad = stroke.as_ref().map_or(0.0, |(s, _)| s.width);
    let [cx0, cy0, cx1, cy1] = clip_box(p.clip, width, height, ClipKind::Geometry);
    let inside =
        lo[0] - pad >= cx0 && lo[1] - pad >= cy0 && hi[0] + pad <= cx1 && hi[1] + pad <= cy1;
    let clip = (p.clip.is_some() && !inside).then(|| Rect::new(cx0, cy0, cx1, cy1));
    Some(VelloPath {
        parts,
        fill,
        stroke,
        clip,
        antialiased: p.antialiased,
    })
}

/// The prepared shape as a kurbo path.
fn shape_path(shape: &Shape, path: &mut BezPath) {
    path.truncate(0);
    for c in &shape.contours {
        let pts = &shape.points[c.start as usize..c.end as usize];
        path.move_to((f64::from(pts[0][0]), f64::from(pts[0][1])));
        for p in &pts[1..] {
            path.line_to((f64::from(p[0]), f64::from(p[1])));
        }
        path.close_path();
    }
}

/// Drawing state of the render context, set only on change.
struct Painter {
    ctx: RenderContext,
    resources: Resources,
    clip: Option<Rect>,
    antialiased: bool,
    pending: bool,
}

impl Painter {
    fn set_clip(&mut self, clip: Option<Rect>) {
        if self.clip != clip {
            if self.clip.is_some() {
                self.ctx.pop_clip();
            }
            if let Some(rect) = &clip {
                self.ctx.push_clip_rect(rect);
            }
            self.clip = clip;
        }
    }

    fn set_antialiased(&mut self, antialiased: bool) {
        if self.antialiased != antialiased {
            self.ctx
                .set_aliasing_threshold((!antialiased).then_some(ALIAS_THRESHOLD));
            self.antialiased = antialiased;
        }
    }

    /// Render the drawings so far over the buffer and start a new batch.
    fn render_into(
        &mut self,
        buf: &mut [u8],
        width: u16,
        height: u16,
        stats: &mut VelloStats,
    ) -> Result<()> {
        if !self.pending {
            return Ok(());
        }
        let t = Instant::now();
        self.set_clip(None);
        self.ctx.flush();
        stats.flush += t.elapsed();
        let t = Instant::now();
        let target = PixmapMut::new(width, height, buf).context("buffer has the wrong size")?;
        self.ctx.render_with(
            target,
            &mut self.resources,
            RasterizerSettings {
                target_init: TargetInit::SrcOver,
                ..RasterizerSettings::default()
            },
        );
        self.ctx.reset();
        stats.fine += t.elapsed();
        stats.batches += 1;
        self.antialiased = true;
        self.pending = false;
        Ok(())
    }
}

/// Rows per chunk for the parallel pixel passes (fades, unpremultiply).
const PASS_ROWS: u32 = 64;

/// Apply the fade to the whole canvas, in row chunks on the thread pool.
fn fade_canvas(buf: &mut [u8], width: u32, fade: &FadeRecord<'_>) {
    let row_bytes = width as usize * 4;
    buf.par_chunks_mut(PASS_ROWS as usize * row_bytes)
        .enumerate()
        .for_each(|(i, chunk)| {
            let rows = (chunk.len() / row_bytes) as u32;
            fade_rows(chunk, width, i as u32 * PASS_ROWS, rows, fade);
        });
}

/// The SIMD level vello_cpu uses on this machine (runtime detection, portable build).
#[must_use]
pub fn simd_level() -> Level {
    Level::try_detect().unwrap_or(Level::baseline())
}

/// Render the items into a new RGBA buffer with vello_cpu; `threads` 1 is single-threaded.
pub fn render(
    items: &[Item<'_>],
    width: u32,
    height: u32,
    threads: usize,
) -> Result<(Vec<u8>, VelloStats)> {
    let (w16, h16) = (
        u16::try_from(width).context("canvas too wide for vello_cpu")?,
        u16::try_from(height).context("canvas too high for vello_cpu")?,
    );
    let level = simd_level();
    let num_threads = if threads <= 1 {
        0
    } else {
        u16::try_from(threads).context("too many threads")?
    };
    let name = format!("{level:?}");
    let mut stats = VelloStats {
        level: name.split('(').next().unwrap_or_default().to_owned(),
        ..VelloStats::default()
    };
    let mut painter = Painter {
        ctx: RenderContext::new_with(w16, h16, RenderSettings { level, num_threads }),
        resources: Resources::new(),
        clip: None,
        antialiased: true,
        pending: false,
    };
    let mut buf = vec![0_u8; width as usize * height as usize * 4];
    let mut scratch = BezPath::new();
    for item in items {
        let start = Instant::now();
        let text = match item {
            Item::Path(p) => {
                painter.set_clip(p.clip);
                painter.set_antialiased(p.antialiased);
                if let Some(color) = p.fill {
                    painter.ctx.set_paint(color);
                    painter.ctx.set_fill_rule(Fill::NonZero);
                    for part in &p.parts {
                        painter.ctx.fill_path(part);
                    }
                }
                if let Some((style, color)) = &p.stroke {
                    painter.ctx.set_paint(*color);
                    painter.ctx.set_stroke(style.clone());
                    for part in &p.parts {
                        painter.ctx.stroke_path(part);
                    }
                }
                painter.pending = true;
                false
            }
            Item::Op(op) => match &op.kind {
                OpKind::Fill(shape) => {
                    painter.set_clip(None);
                    painter.set_antialiased(shape.antialiased);
                    shape_path(shape, &mut scratch);
                    painter.ctx.set_paint(rgba(shape.color));
                    painter.ctx.set_fill_rule(Fill::NonZero);
                    painter.ctx.fill_path(&scratch);
                    painter.pending = true;
                    op.text
                }
                OpKind::Fade(fade) => {
                    painter.render_into(&mut buf, w16, h16, &mut stats)?;
                    let t = Instant::now();
                    fade_canvas(&mut buf, width, fade);
                    stats.fades += t.elapsed();
                    continue;
                }
                OpKind::Glyphs(run) => {
                    painter.render_into(&mut buf, w16, h16, &mut stats)?;
                    let t = Instant::now();
                    blit_glyphs(&mut buf, width, 0, height, run);
                    stats.text += t.elapsed();
                    continue;
                }
            },
        };
        if text {
            stats.text += start.elapsed();
        } else {
            stats.paths += start.elapsed();
        }
    }
    painter.render_into(&mut buf, w16, h16, &mut stats)?;
    let t = Instant::now();
    buf.par_chunks_mut(PASS_ROWS as usize * width as usize * 4)
        .for_each(unpremultiply);
    stats.unpremultiply = t.elapsed();
    Ok((buf, stats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::tests::scene_bytes;
    use crate::scene::tests::{PathSpec, SceneWriter};
    use crate::scene::{LINETO, parse};

    /// Path modes and part sizes under test: 64 vertices cuts the opaque
    /// stroke of the synthetic scene into parts.
    const MODES: [(PathMode, usize); 3] = [
        (PathMode::Native, 0),
        (PathMode::Native, 64),
        (PathMode::Prepared, 0),
    ];

    fn render_vello(
        data: &[u8],
        text: TextMode,
        (mode, parts): (PathMode, usize),
        threads: usize,
    ) -> Vec<u8> {
        let scene = parse(data).unwrap();
        let fonts = Fonts::load(&scene, text).unwrap();
        let items = prepare(&scene, &fonts, text, mode, parts).unwrap();
        render(&items, scene.width, scene.height, threads)
            .unwrap()
            .0
    }

    fn render_skia(data: &[u8], text: TextMode) -> Vec<u8> {
        let scene = parse(data).unwrap();
        let fonts = Fonts::load(&scene, text).unwrap();
        let ops = prepare::prepare(&scene, &fonts, text).unwrap();
        crate::render::render(&ops, scene.width, scene.height, 1)
            .unwrap()
            .0
    }

    #[test]
    fn same_pixels_for_every_thread_count() {
        let data = scene_bytes();
        for mode in MODES {
            for text in [TextMode::Shaped, TextMode::Bitmaps] {
                let one = render_vello(&data, text, mode, 1);
                for threads in [2, 3, 8] {
                    assert!(
                        render_vello(&data, text, mode, threads) == one,
                        "{mode:?} {text:?}: {threads} threads differ from 1 thread"
                    );
                }
            }
        }
    }

    /// Channel differences between two RGBA buffers: mean, share above 16 levels, largest.
    fn diff_stats(a: &[u8], b: &[u8]) -> (f64, f64, u8) {
        assert_eq!(a.len(), b.len());
        let diffs: Vec<u8> = a.iter().zip(b).map(|(x, y)| x.abs_diff(*y)).collect();
        let n = diffs.len() as f64;
        let mean = diffs.iter().map(|&d| f64::from(d)).sum::<f64>() / n;
        let over16 = diffs.iter().filter(|&&d| d > 16).count() as f64 / n;
        (mean, over16, diffs.iter().copied().max().unwrap_or(0))
    }

    /// One convex polygon at fractional coordinates: the backends differ only
    /// in edge anti-aliasing (vello: exact area coverage; tiny-skia: 4x4
    /// supersampling, coverage in steps of 1/16, so up to 16 levels).
    #[test]
    fn one_polygon_matches_the_skia_backend() {
        let mut w = SceneWriter::new(64, 48, false);
        let full = [
            [0.0, 0.0],
            [64.0, 0.0],
            [64.0, 48.0],
            [0.0, 48.0],
            [0.0, 0.0],
        ];
        w.path(&PathSpec {
            fill: Some([0.1, 0.1, 0.1, 1.0]),
            stroke: None,
            width: 0.0,
            cap: 0,
            join: 1,
            antialiased: false,
            clip: None,
            xy: &full,
            codes: &[MOVETO, LINETO, LINETO, LINETO, CLOSEPOLY],
        });
        let tri = [[5.3, 4.7], [58.9, 12.2], [21.6, 44.1], [0.0, 0.0]];
        w.path(&PathSpec {
            fill: Some([0.9, 0.5, 0.2, 0.7]),
            stroke: None,
            width: 0.0,
            cap: 0,
            join: 1,
            antialiased: true,
            clip: Some([10.0, 0.0, 50.0, 48.0]),
            xy: &tri,
            codes: &[MOVETO, LINETO, LINETO, CLOSEPOLY],
        });
        let data = w.finish();
        let a = render_skia(&data, TextMode::Bitmaps);
        for mode in MODES {
            let b = render_vello(&data, TextMode::Bitmaps, mode, 1);
            let (mean, _, max) = diff_stats(&a, &b);
            assert!(max <= 16, "{mode:?}: largest difference {max}");
            assert!(mean < 0.5, "{mode:?}: mean difference {mean}");
        }
    }

    /// The synthetic scene (self-intersecting star, overlapping strokes, fade,
    /// text). Where a stroke outline overlaps itself inside an edge pixel,
    /// vello (like Agg) clamps the accumulated signed area to 1, while
    /// tiny-skia counts covered subsamples: there a pixel can differ by up to
    /// the full stroke color (measured 69 levels). Those are about 1% of the
    /// channels here; the mean stays under 1 level and interiors are equal.
    #[test]
    fn close_to_the_skia_backend() {
        let data = scene_bytes();
        for text in [TextMode::Shaped, TextMode::Bitmaps] {
            let a = render_skia(&data, text);
            for mode in MODES {
                let b = render_vello(&data, text, mode, 1);
                let (mean, over16, _) = diff_stats(&a, &b);
                assert!(mean < 1.0, "{mode:?} {text:?}: mean difference {mean}");
                assert!(
                    over16 < 0.02,
                    "{mode:?} {text:?}: {over16} of channels > 16 off"
                );
                // Interior of the star (no edge within 3 px): equal.
                let i = (128 * 200 + 100) * 4;
                assert_eq!(a[i..i + 4], b[i..i + 4], "{mode:?} {text:?}");
                assert!(b.as_chunks::<4>().0.iter().all(|p| p[3] == 255));
            }
        }
    }
}
