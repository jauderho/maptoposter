//! Turn scene records into drawing operations: fill shapes (paths, strokes,
//! shaped text), fades and glyph bitmaps.
//!
//! Strokes are outlined in global coordinates, so the outline does not
//! depend on the bands: with tiny-skia's stroker for the skia backend, with
//! Agg's (stroke.rs) for the agg backend. Paths with many subpaths are
//! stroked in chunks of subpaths on the thread pool (the stroker handles each
//! subpath on its own, so chunking does not change the outline).

use std::collections::HashMap;
#[cfg(feature = "shaped-text")]
use std::path::{Path as FsPath, PathBuf};

use anyhow::{Context, Result};
use rayon::prelude::*;
#[cfg(feature = "skia")]
use tiny_skia::{LineCap, LineJoin, PathBuilder, PathSegment, Stroke};

use crate::geom::{ClipKind, Raster, Shape, ShapeBuilder, clip_box, color8};
use crate::hillshade::Blender;
#[cfg(feature = "shaped-text")]
use crate::scene::TextRecord;
use crate::scene::{CLOSEPOLY, FadeRecord, Glyph, MOVETO, PathRecord, Record, Scene};
use crate::stroke::Stroker;

/// Subpaths are stroked in chunks of about this many vertices.
const STROKE_CHUNK_VERTICES: usize = 8192;

/// How text is drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextMode {
    /// Shape with rustybuzz and fill the glyph outlines.
    #[cfg(feature = "shaped-text")]
    Shaped,
    /// Blit the glyph bitmaps recorded from matplotlib.
    Bitmaps,
}

/// Glyph bitmaps of one text record.
#[derive(Debug)]
pub struct GlyphRun<'a> {
    pub glyphs: &'a [Glyph<'a>],
    pub color: [u8; 4],
    /// Clip box as pixel edges.
    pub clip: [f64; 4],
}

#[derive(Debug)]
pub enum OpKind<'a> {
    Fill(Shape),
    Fade(&'a FadeRecord<'a>),
    /// The --topo hillshade over its region (scene HILLSHADE record).
    Hillshade(HillshadeOp<'a>),
    Glyphs(GlyphRun<'a>),
}

/// A hillshade blend and its region, y down.
#[derive(Debug)]
pub struct HillshadeOp<'a> {
    pub blender: Blender<'a>,
    pub x0: u32,
    pub y0: u32,
}

/// One drawing operation; `text` marks the operations of TEXT records (timing).
#[derive(Debug)]
pub struct Op<'a> {
    pub kind: OpKind<'a>,
    pub text: bool,
}

/// Fonts by path, read once (none without the `shaped-text` feature).
pub struct Fonts {
    #[cfg_attr(not(feature = "shaped-text"), allow(dead_code))]
    data: HashMap<String, Vec<u8>>,
}

impl Fonts {
    /// No fonts: text is drawn from the recorded glyph bitmaps only.
    #[cfg(not(feature = "shaped-text"))]
    pub fn load(_scene: &Scene<'_>, _mode: TextMode) -> Result<Self> {
        Ok(Self {
            data: HashMap::new(),
        })
    }

    /// Read every font the text records use. A relative path is tried from the
    /// working directory, then from the repository root (the parent of this crate).
    #[cfg(feature = "shaped-text")]
    pub fn load(scene: &Scene<'_>, mode: TextMode) -> Result<Self> {
        let mut data = HashMap::new();
        if mode == TextMode::Shaped {
            for record in &scene.records {
                if let Record::Text(t) = record
                    && !data.contains_key(t.font_path)
                {
                    let path = resolve_font(t.font_path);
                    let bytes = std::fs::read(&path)
                        .with_context(|| format!("cannot read font {}", path.display()))?;
                    data.insert(t.font_path.to_owned(), bytes);
                }
            }
        }
        Ok(Self { data })
    }
}

#[cfg(feature = "shaped-text")]
fn resolve_font(path: &str) -> PathBuf {
    let direct = PathBuf::from(path);
    if direct.is_absolute() || direct.exists() {
        return direct;
    }
    FsPath::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join(path)
}

/// The operations of all records, in draw order, with geometry for `raster`.
pub fn prepare<'a>(
    scene: &'a Scene<'a>,
    fonts: &Fonts,
    mode: TextMode,
    raster: Raster,
) -> Result<Vec<Op<'a>>> {
    prepare_records(
        &scene.records,
        scene.width,
        scene.height,
        fonts,
        mode,
        raster,
    )
}

/// The operations of `records` on a `width` x `height` canvas, in draw order.
pub fn prepare_records<'a>(
    records: &'a [Record<'a>],
    width: u32,
    height: u32,
    fonts: &Fonts,
    mode: TextMode,
    raster: Raster,
) -> Result<Vec<Op<'a>>> {
    let ops = prepare_each(records, width, height, fonts, mode, raster)?;
    Ok(ops.into_iter().flatten().collect())
}

/// The operations of each of `records`, in order (as `prepare_records`, not joined).
pub fn prepare_each<'a>(
    records: &'a [Record<'a>],
    width: u32,
    height: u32,
    fonts: &Fonts,
    mode: TextMode,
    raster: Raster,
) -> Result<Vec<Vec<Op<'a>>>> {
    records
        .par_iter()
        .enumerate()
        .map(|(i, record)| {
            record_ops([width, height], record, fonts, mode, raster)
                .with_context(|| format!("record {i}"))
        })
        .collect()
}

/// The fill and stroke operations of a PATH record on a `width` x `height`
/// canvas. They do not borrow the record.
pub fn path_ops<'b>(p: &PathRecord<'_>, width: u32, height: u32, raster: Raster) -> Vec<Op<'b>> {
    let mut ops = Vec::new();
    let clip = clip_box(p.clip, width, height, ClipKind::Geometry);
    if let Some(fill) = p.fill {
        let mut b = ShapeBuilder::new(color8(fill), p.antialiased, clip, raster);
        fill_polygons(p, &mut b);
        if let Some(shape) = b.finish() {
            ops.push(Op {
                kind: OpKind::Fill(shape),
                text: false,
            });
        }
    }
    if let Some(stroke) = p.stroke
        && p.stroke_width > 0.0
        && let Some(shape) = stroke_shape(p, color8(stroke), clip, raster)
    {
        ops.push(Op {
            kind: OpKind::Fill(shape),
            text: false,
        });
    }
    ops
}

fn record_ops<'a>(
    [w, h]: [u32; 2],
    record: &'a Record<'a>,
    #[cfg_attr(not(feature = "shaped-text"), allow(unused_variables))] fonts: &Fonts,
    mode: TextMode,
    raster: Raster,
) -> Result<Vec<Op<'a>>> {
    let mut ops = Vec::new();
    match record {
        Record::Path(p) => ops = path_ops(p, w, h, raster),
        Record::Fade(f) => ops.push(Op {
            kind: OpKind::Fade(f),
            text: false,
        }),
        Record::Hillshade(hs) => ops.push(Op {
            kind: OpKind::Hillshade(HillshadeOp {
                blender: Blender::new(&hs.shade())?,
                x0: u32::try_from(hs.x0).context("hillshade x0")?,
                y0: u32::try_from(hs.y0).context("hillshade y0")?,
            }),
            text: false,
        }),
        Record::Text(t) => {
            let color = color8(t.color);
            let clip = clip_box(t.clip, w, h, ClipKind::Pixels);
            match mode {
                TextMode::Bitmaps => ops.push(Op {
                    kind: OpKind::Glyphs(GlyphRun {
                        glyphs: &t.glyphs,
                        color,
                        clip,
                    }),
                    text: true,
                }),
                #[cfg(feature = "shaped-text")]
                TextMode::Shaped => {
                    if let Some(shape) = text_shape(t, fonts, color, clip, raster)? {
                        ops.push(Op {
                            kind: OpKind::Fill(shape),
                            text: true,
                        });
                    }
                }
            }
        }
    }
    Ok(ops)
}

/// Feed the path's polygons to the builder (MOVETO starts one; CLOSEPOLY's vertex is ignored).
fn fill_polygons(p: &PathRecord<'_>, b: &mut ShapeBuilder) {
    for (i, &code) in p.codes.iter().enumerate() {
        let (x, y) = (p.xy.get(2 * i), p.xy.get(2 * i + 1));
        match code {
            MOVETO => b.move_to(x, y),
            CLOSEPOLY => b.close(),
            _ => b.line_to(x, y),
        }
    }
}

/// Index ranges of whole subpaths with about `STROKE_CHUNK_VERTICES` vertices each.
fn subpath_chunks(codes: &[u8]) -> Vec<(usize, usize)> {
    let mut chunks = Vec::new();
    let mut start = 0;
    for (i, &code) in codes.iter().enumerate() {
        if code == MOVETO && i - start >= STROKE_CHUNK_VERTICES {
            chunks.push((start, i));
            start = i;
        }
    }
    if start < codes.len() {
        chunks.push((start, codes.len()));
    }
    chunks
}

fn stroke_shape(
    p: &PathRecord<'_>,
    color: [u8; 4],
    clip: [f64; 4],
    raster: Raster,
) -> Option<Shape> {
    #[cfg(feature = "skia")]
    let stroke = Stroke {
        width: p.stroke_width as f32,
        miter_limit: 4.0, // Agg's default; no poster stroke uses miter joins.
        line_cap: [LineCap::Butt, LineCap::Round, LineCap::Square][usize::from(p.cap)],
        line_join: [LineJoin::Miter, LineJoin::Round, LineJoin::Bevel][usize::from(p.join)],
        dash: None,
    };
    // Each chunk is outlined and prepared on its own; the polygons of a
    // ShapeBuilder do not depend on each other, so the joined parts are the
    // shape that one builder would make.
    let parts: Vec<Option<Shape>> = subpath_chunks(p.codes)
        .into_par_iter()
        .map(|(start, end)| {
            #[cfg(feature = "skia")]
            if raster == Raster::Skia {
                return skia_stroke_part(p, &stroke, start..end, color, clip);
            }
            let mut b = ShapeBuilder::new(color, p.antialiased, clip, raster);
            Stroker::new(p.stroke_width, p.cap, p.join).stroke(
                |i| (p.xy.get(2 * i), p.xy.get(2 * i + 1)),
                p.codes,
                start..end,
                &mut b,
            );
            b.finish()
        })
        .collect();
    parts.into_iter().flatten().reduce(|mut shape, part| {
        shape.append(part);
        shape
    })
}

/// The tiny-skia stroke outline of the subpaths in `range`, as a shape.
#[cfg(feature = "skia")]
fn skia_stroke_part(
    p: &PathRecord<'_>,
    stroke: &Stroke,
    range: std::ops::Range<usize>,
    color: [u8; 4],
    clip: [f64; 4],
) -> Option<Shape> {
    let mut pb = PathBuilder::with_capacity(range.len(), range.len());
    for i in range {
        let (x, y) = (p.xy.get(2 * i) as f32, p.xy.get(2 * i + 1) as f32);
        match p.codes[i] {
            MOVETO => pb.move_to(x, y),
            CLOSEPOLY => pb.close(),
            _ => pb.line_to(x, y),
        }
    }
    let outline = pb.finish().and_then(|path| path.stroke(stroke, 1.0))?;
    let mut b = ShapeBuilder::new(color, p.antialiased, clip, Raster::Skia);
    add_tiny_skia_path(&outline, &mut b);
    b.finish()
}

#[cfg(feature = "skia")]
fn add_tiny_skia_path(path: &tiny_skia::Path, b: &mut ShapeBuilder) {
    let f = f64::from;
    for segment in path.segments() {
        match segment {
            PathSegment::MoveTo(p) => b.move_to(f(p.x), f(p.y)),
            PathSegment::LineTo(p) => b.line_to(f(p.x), f(p.y)),
            PathSegment::QuadTo(p1, p) => b.quad_to(f(p1.x), f(p1.y), f(p.x), f(p.y)),
            PathSegment::CubicTo(p1, p2, p) => {
                b.cubic_to(f(p1.x), f(p1.y), f(p2.x), f(p2.y), f(p.x), f(p.y))
            }
            PathSegment::Close => b.close(),
        }
    }
}

/// Glyph outlines into a shape builder: font units to pixels, y flipped, at the pen position.
#[cfg(feature = "shaped-text")]
struct OutlineSink<'b> {
    b: &'b mut ShapeBuilder,
    scale: f64,
    x: f64,
    y: f64,
}

#[cfg(feature = "shaped-text")]
impl OutlineSink<'_> {
    fn pt(&self, x: f32, y: f32) -> (f64, f64) {
        (
            self.x + f64::from(x) * self.scale,
            self.y - f64::from(y) * self.scale,
        )
    }
}

#[cfg(feature = "shaped-text")]
impl ttf_parser::OutlineBuilder for OutlineSink<'_> {
    fn move_to(&mut self, x: f32, y: f32) {
        let (x, y) = self.pt(x, y);
        self.b.move_to(x, y);
    }

    fn line_to(&mut self, x: f32, y: f32) {
        let (x, y) = self.pt(x, y);
        self.b.line_to(x, y);
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        let (x1, y1) = self.pt(x1, y1);
        let (x, y) = self.pt(x, y);
        self.b.quad_to(x1, y1, x, y);
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        let (x1, y1) = self.pt(x1, y1);
        let (x2, y2) = self.pt(x2, y2);
        let (x, y) = self.pt(x, y);
        self.b.cubic_to(x1, y1, x2, y2, x, y);
    }

    fn close(&mut self) {
        self.b.close();
    }
}

/// Shape the text with rustybuzz and collect its glyph outlines, starting at the anchor (left, baseline).
#[cfg(feature = "shaped-text")]
fn text_shape(
    t: &TextRecord<'_>,
    fonts: &Fonts,
    color: [u8; 4],
    clip: [f64; 4],
    raster: Raster,
) -> Result<Option<Shape>> {
    let data = fonts
        .data
        .get(t.font_path)
        .with_context(|| format!("font {} not loaded", t.font_path))?;
    let face = rustybuzz::Face::from_slice(data, 0)
        .with_context(|| format!("cannot parse font {}", t.font_path))?;
    let scale = t.size_px / f64::from(face.units_per_em());
    let mut buffer = rustybuzz::UnicodeBuffer::new();
    buffer.push_str(t.text);
    let shaped = rustybuzz::shape(&face, &[], buffer);
    let mut b = ShapeBuilder::new(color, true, clip, raster);
    let mut pen = 0.0;
    for (info, pos) in shaped.glyph_infos().iter().zip(shaped.glyph_positions()) {
        let gid = u16::try_from(info.glyph_id).context("glyph id out of range")?;
        let mut sink = OutlineSink {
            b: &mut b,
            scale,
            x: t.x + (pen + f64::from(pos.x_offset)) * scale,
            y: t.y - f64::from(pos.y_offset) * scale,
        };
        face.outline_glyph(ttf_parser::GlyphId(gid), &mut sink);
        b.close();
        pen += f64::from(pos.x_advance);
    }
    Ok(b.finish())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_hold_whole_subpaths() {
        let mut codes = Vec::new();
        for _ in 0..5000 {
            codes.extend_from_slice(&[MOVETO, 2, 2]);
        }
        let chunks = subpath_chunks(&codes);
        assert!(chunks.len() > 1);
        assert_eq!(chunks[0].0, 0);
        assert_eq!(chunks.last().unwrap().1, codes.len());
        for w in chunks.windows(2) {
            assert_eq!(w[0].1, w[1].0);
        }
        for &(s, _) in &chunks {
            assert_eq!(codes[s], MOVETO);
        }
    }
}
