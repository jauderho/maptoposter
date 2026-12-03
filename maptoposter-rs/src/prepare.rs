//! Turn scene records into drawing operations: fill shapes (paths, strokes),
//! fades, the hillshade and glyph bitmaps.
//!
//! Strokes are outlined in global coordinates with Agg's stroker (stroke.rs),
//! so the outline does not depend on the bands. Paths with many subpaths are
//! stroked in chunks of subpaths on the thread pool (the stroker handles each
//! subpath on its own, so chunking does not change the outline).

use anyhow::{Context, Result};
use rayon::prelude::*;

use crate::geom::{ClipKind, Raster, Shape, ShapeBuilder, clip_box, color8};
use crate::hillshade::Blender;
use crate::scene::{CLOSEPOLY, FadeRecord, Glyph, MOVETO, PathRecord, Record, Scene};
use crate::stroke::Stroker;

/// Subpaths are stroked in chunks of about this many vertices.
const STROKE_CHUNK_VERTICES: usize = 8192;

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

/// The operations of all records, in draw order, with geometry for `raster`.
pub fn prepare<'a>(scene: &'a Scene<'a>, raster: Raster) -> Result<Vec<Op<'a>>> {
    prepare_records(&scene.records, scene.width, scene.height, raster)
}

/// The operations of `records` on a `width` x `height` canvas, in draw order.
pub fn prepare_records<'a>(
    records: &'a [Record<'a>],
    width: u32,
    height: u32,
    raster: Raster,
) -> Result<Vec<Op<'a>>> {
    let ops = prepare_each(records, width, height, raster)?;
    Ok(ops.into_iter().flatten().collect())
}

/// The operations of each of `records`, in order (as `prepare_records`, not joined).
pub fn prepare_each<'a>(
    records: &'a [Record<'a>],
    width: u32,
    height: u32,
    raster: Raster,
) -> Result<Vec<Vec<Op<'a>>>> {
    records
        .par_iter()
        .enumerate()
        .map(|(i, record)| {
            record_ops([width, height], record, raster).with_context(|| format!("record {i}"))
        })
        .collect()
}

/// The fill and stroke operations of a PATH record on a `width` x `height`
/// canvas. They do not borrow the record.
pub fn path_ops<'b>(p: &PathRecord<'_>, width: u32, height: u32, raster: Raster) -> Vec<Op<'b>> {
    path_shapes(p, width, height, raster)
        .into_iter()
        .flatten()
        .map(|shape| Op {
            kind: OpKind::Fill(shape),
            text: false,
        })
        .collect()
}

/// The fill and the stroke shape of a PATH record (`path_ops`): None for a
/// part the path does not draw. The geometry depends on the colors only
/// through whether `fill` and `stroke` are set.
pub fn path_shapes(
    p: &PathRecord<'_>,
    width: u32,
    height: u32,
    raster: Raster,
) -> [Option<Shape>; 2] {
    let clip = clip_box(p.clip, width, height, ClipKind::Geometry);
    let fill = p.fill.and_then(|fill| {
        let mut b = ShapeBuilder::new(color8(fill), p.antialiased, clip, raster);
        fill_polygons(p, &mut b);
        b.finish()
    });
    let stroke = match p.stroke {
        Some(stroke) if p.stroke_width > 0.0 => stroke_shape(p, color8(stroke), clip, raster),
        _ => None,
    };
    [fill, stroke]
}

fn record_ops<'a>([w, h]: [u32; 2], record: &'a Record<'a>, raster: Raster) -> Result<Vec<Op<'a>>> {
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
        Record::Text(t) => ops.push(Op {
            kind: OpKind::Glyphs(GlyphRun {
                glyphs: &t.glyphs,
                color: color8(t.color),
                clip: clip_box(t.clip, w, h, ClipKind::Pixels),
            }),
            text: true,
        }),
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
    // Each chunk is outlined and prepared on its own; the polygons of a
    // ShapeBuilder do not depend on each other, so the joined parts are the
    // shape that one builder would make.
    let parts: Vec<Option<Shape>> = subpath_chunks(p.codes)
        .into_par_iter()
        .map(|(start, end)| {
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
