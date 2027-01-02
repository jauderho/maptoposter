//! Banded rendering and encoding: the canvas is cut into the row chunks of
//! the PNG encoder (`idat::chunk_rows`), and each chunk into horizontal
//! bands. The chunks render in parallel, each into its own RGBA buffer, its
//! bands in parallel into their rows of that buffer; each chunk is then
//! compressed into its IDAT segment and its buffer dropped. The full canvas
//! is never held: at most one chunk buffer per chunk in work.
//!
//! A band draws, in record order, only the operations whose rows meet it,
//! moved up by the band's top row. The Agg rasterizer computes each band's
//! cells from the whole edges (agg.rs), and fades, hillshade and glyph
//! bitmaps work row by row, so the pixels do not depend on the bands; the
//! IDAT parts are those of `idat::encode` of the whole canvas.
//!
//! The buffer is straight RGBA throughout, as matplotlib's Agg (agg.rs). Fades
//! and glyph bitmaps are blended over opaque pixels (the poster canvas is
//! opaque from the first record on).

use std::ops::Range;

use rayon::prelude::*;
use thiserror::Error;

use crate::agg::{Rasterizer, blend_span};
use crate::geom::{Raster, STRIP, Shape};
use crate::idat::{self, IdatError};
use crate::prepare::{GlyphRun, HillshadeOp, Op, OpKind};
use crate::scene::FadeRecord;

#[derive(Debug, Error)]
pub enum RenderError {
    #[error("band buffer has the wrong size")]
    BandBuffer,
    /// matplotlib blends the hillshade only over opaque pixels (else it draws an image).
    #[error("hillshade over a pixel that is not opaque (row {0})")]
    HillshadeNotOpaque(u32),
    #[error("cannot encode the image: {0}")]
    Encode(#[from] IdatError),
}

/// Top row and row count of each band: `bands` bands of equal height, rounded up to a multiple of STRIP.
#[must_use]
pub fn band_rows(height: u32, bands: u32) -> Vec<(u32, u32)> {
    let per = height.div_ceil(bands.max(1)).div_ceil(STRIP) * STRIP;
    (0..height)
        .step_by(per as usize)
        .map(|top| (top, per.min(height - top)))
        .collect()
}

/// One row chunk of the PNG encoder and the bands that cut it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chunk {
    pub top: u32,
    pub rows: u32,
    /// Top row (canvas) and row count of each band, in order; together the chunk's rows.
    pub bands: Vec<(u32, u32)>,
}

/// The chunks of a `width` x `height` canvas (`idat::chunk_rows` of
/// `chunk_bytes`), each cut into enough bands that there are at least
/// `bands` bands in all (one band per chunk when there are that many
/// chunks): a small canvas of few chunks keeps its bands in parallel.
#[must_use]
pub fn chunks(width: u32, height: u32, chunk_bytes: usize, bands: u32) -> Vec<Chunk> {
    let rows = idat::chunk_rows(width, height, chunk_bytes);
    let count = u32::try_from(rows.len()).unwrap_or(u32::MAX).max(1);
    let per_chunk = bands.div_ceil(count).max(1);
    rows.into_iter()
        .map(|(top, rows)| Chunk {
            top,
            rows,
            bands: band_rows(rows, per_chunk)
                .into_iter()
                .map(|(t, r)| (top + t, r))
                .collect(),
        })
        .collect()
}

/// The IDAT parts (as `idat::encode` of the whole canvas) of the chunks:
/// each chunk's RGBA rows drawn by `draw(chunk index, band index, band
/// pixels, (band top row, row count))` into a buffer of its own, its bands
/// in parallel, then compressed at `level`. On the current thread pool.
pub(crate) fn encode_chunks(
    chunks: &[Chunk],
    width: u32,
    level: u32,
    draw: impl Fn(usize, usize, &mut [u8], (u32, u32)) -> Result<(), RenderError> + Sync,
) -> Result<Vec<Vec<u8>>, RenderError> {
    let last = chunks.len().saturating_sub(1);
    let segments = chunks
        .par_iter()
        .enumerate()
        .map(|(index, chunk)| {
            let mut pixels = vec![0_u8; width as usize * 4 * chunk.rows as usize];
            band_slices(&mut pixels, width, &chunk.bands)
                .into_par_iter()
                .enumerate()
                .try_for_each(|(band, (rows, at))| draw(index, band, rows, at))?;
            Ok(idat::compress_rows(&pixels, width, level, index == last)?)
        })
        .collect::<Result<Vec<_>, RenderError>>()?;
    Ok(idat::assemble(segments, level)?)
}

/// The IDAT parts of the operations (prepared for `raster`) drawn on a
/// canvas `width` pixels wide cut into `chunks` (`chunks`), compressed at
/// `level`, on the current thread pool: the parts of `idat::encode` of the
/// whole canvas, with no whole canvas held.
pub fn render_encoded(
    ops: &[Op<'_>],
    width: u32,
    chunks: &[Chunk],
    level: u32,
    raster: Raster,
) -> Result<Vec<Vec<u8>>, RenderError> {
    encode_chunks(chunks, width, level, |_, _, band, (top, rows)| {
        render_band(ops, band, width, top, rows, raster)
    })
}

/// The whole straight-alpha RGBA canvas of the operations, in `bands` bands
/// (the tests' reference: the PNG of `render_encoded` is that of these pixels).
#[cfg(test)]
pub(crate) fn render(
    ops: &[Op<'_>],
    width: u32,
    height: u32,
    bands: u32,
    raster: Raster,
) -> Result<Vec<u8>, RenderError> {
    let mut buf = vec![0_u8; width as usize * 4 * height as usize];
    band_slices(&mut buf, width, &band_rows(height, bands))
        .into_par_iter()
        .try_for_each(|(band, (top, rows))| render_band(ops, band, width, top, rows, raster))?;
    Ok(buf)
}

/// The rows of each band (top row, row count; in order, adjacent) in an RGBA
/// buffer of `width` pixels per row that starts at the first band's top row.
pub(crate) fn band_slices<'a>(
    buf: &'a mut [u8],
    width: u32,
    bands: &[(u32, u32)],
) -> Vec<(&'a mut [u8], (u32, u32))> {
    let row_bytes = width as usize * 4;
    let mut slices = Vec::with_capacity(bands.len());
    let mut rest = buf;
    for &(top, rows) in bands {
        let (band, tail) = rest.split_at_mut(rows as usize * row_bytes);
        slices.push((band, (top, rows)));
        rest = tail;
    }
    slices
}

fn render_band(
    ops: &[Op<'_>],
    band: &mut [u8],
    width: u32,
    top: u32,
    rows: u32,
    raster: Raster,
) -> Result<(), RenderError> {
    if band.len() != width as usize * 4 * rows as usize {
        return Err(RenderError::BandBuffer);
    }
    let mut cells = Rasterizer::default();
    for op in ops {
        draw_op(&mut cells, band, width, top, rows, op, raster)?;
    }
    Ok(())
}

/// Draw one operation into the band (rows [top, top + rows) of the canvas).
/// True if it meets the band.
pub(crate) fn draw_op(
    cells: &mut Rasterizer,
    band: &mut [u8],
    width: u32,
    top: u32,
    rows: u32,
    op: &Op<'_>,
    raster: Raster,
) -> Result<bool, RenderError> {
    Ok(match &op.kind {
        OpKind::Fill(shape) => match raster {
            Raster::Agg => {
                let row_bytes = width as usize * 4;
                shape_spans(cells, width, shape, top, rows, |y, x0, x1, cover| {
                    let row = &mut band[(y - top) as usize * row_bytes..][..row_bytes];
                    blend_span(row, x0, x1, shape.color, cover);
                })
            }
        },
        OpKind::Fade(fade) => fade_rows(band, width, top, rows, fade),
        OpKind::Hillshade(hs) => hillshade_rows(band, width, top, rows, hs)?,
        OpKind::Glyphs(run) => blit_glyphs(band, width, top, rows, run),
    })
}

/// The spans of `shape` in rows [top, top + rows) with Agg's rasterizer, as
/// Agg blends them: `span(y, x0, x1, cover)` for pixels [x0, x1) of canvas
/// row y, clipped to the canvas width, with the coverage of anti-aliased
/// shapes (else 255). False if the shape's rows do not meet the band.
pub(crate) fn shape_spans(
    cells: &mut Rasterizer,
    width: u32,
    shape: &Shape,
    top: u32,
    rows: u32,
    mut span: impl FnMut(u32, usize, usize, u32),
) -> bool {
    let (top_f, bottom_f) = (top as f32, (top + rows) as f32);
    if shape.y1 <= top_f || shape.y0 >= bottom_f {
        return false;
    }
    cells.reset(top as i32, (top + rows) as i32);
    for c in &shape.contours {
        if c.y1 > top_f && c.y0 < bottom_f {
            cells.add_polygon(&shape.points[c.start as usize..c.end as usize]);
        }
    }
    let w = width as i32;
    let aa = shape.antialiased;
    cells.sweep(|y, x0, x1, alpha| {
        // renderer_base clips to the buffer; renderer_scanline_bin_solid draws
        // every span at full coverage.
        let (x0, x1) = (x0.max(0), x1.min(w));
        if x0 < x1 {
            span(
                y as u32,
                x0 as usize,
                x1 as usize,
                if aa { alpha } else { 255 },
            );
        }
    });
    true
}

/// Agg's straight-alpha blend of color `c` with alpha `a` (0..255) over an opaque channel `p` (FORMAT.md, FADE).
#[must_use]
pub fn blend_opaque(p: u8, c: u8, a: u8) -> u8 {
    if a == 255 {
        return c;
    }
    let (p, c, a) = (u32::from(p), u32::from(c), u32::from(a));
    // ((c * 256 - p * 255) * a + p * 65280) / (65280 + a), with the numerator
    // reordered so that no term is negative (a <= 255).
    ((c * 256 * a + p * (65280 - 255 * a)) / (65280 + a)) as u8
}

/// Apply the fade to the band's rows of its region. True if any row is in the band.
fn fade_rows(buf: &mut [u8], width: u32, top: u32, rows: u32, f: &FadeRecord<'_>) -> bool {
    let (y0, y1) = (f.y0.max(top as i32), f.y1.min((top + rows) as i32));
    if y0 >= y1 {
        return false;
    }
    let row_bytes = width as usize * 4;
    let plain = plain_columns(f);
    let mut table = [[0_u8; 3]; 256];
    for y in y0..y1 {
        let i = (y - f.y0) as usize;
        let row = &mut buf[(y as u32 - top) as usize * row_bytes..][..row_bytes];
        let pixels = row.as_chunks_mut::<4>().0;
        let src: [u8; 4] = f.rows[i * 4..i * 4 + 4].try_into().unwrap_or_default();
        // One lookup table per row: the result for each 8-bit channel value.
        for (p, entry) in table.iter_mut().enumerate() {
            for k in 0..3 {
                entry[k] = blend_opaque(p as u8, src[k], src[3]);
            }
        }
        for columns in &plain {
            apply_table(&mut pixels[columns.clone()], &table);
        }
        for x in edge_columns(f.left_x, f.left_w) {
            blend_edge(
                &mut pixels[x],
                f.left,
                i * f.left_w as usize + x - f.left_x as usize,
            );
        }
        for x in edge_columns(f.right_x, f.right_w) {
            // The left block wins where the blocks overlap.
            if !edge_columns(f.left_x, f.left_w).contains(&x) {
                blend_edge(
                    &mut pixels[x],
                    f.right,
                    i * f.right_w as usize + x - f.right_x as usize,
                );
            }
        }
    }
    true
}

/// Replace each pixel by its opaque color in `table`. Most blocks of pixels have one color: it is looked up once.
fn apply_table(pixels: &mut [[u8; 4]], table: &[[u8; 3]; 256]) {
    let look_up = |p: [u8; 4]| {
        [0, 1, 2, 3].map(|k| {
            if k < 3 {
                table[usize::from(p[k])][k]
            } else {
                255
            }
        })
    };
    let (blocks, rest) = pixels.as_chunks_mut::<16>();
    let (mut before, mut after) = ([0; 4], look_up([0; 4]));
    for block in blocks {
        let first = u32::from_ne_bytes(block[0]);
        if block
            .iter()
            .fold(0, |d, &p| d | (u32::from_ne_bytes(p) ^ first))
            == 0
        {
            if block[0] != before {
                before = block[0];
                after = look_up(before);
            }
            *block = [after; 16];
        } else {
            for px in block {
                *px = look_up(*px);
            }
        }
    }
    for px in rest {
        *px = look_up(*px);
    }
}

/// The canvas columns of an edge block.
fn edge_columns(x: i32, width: u32) -> Range<usize> {
    x as usize..x as usize + width as usize
}

/// The columns of the fade's region that are in no edge block, in order.
fn plain_columns(f: &FadeRecord<'_>) -> [Range<usize>; 3] {
    let mut edges = [(f.left_x, f.left_w), (f.right_x, f.right_w)].map(|(x, w)| {
        // An empty block may have any x (scene.rs).
        if w == 0 {
            f.x0 as usize..f.x0 as usize
        } else {
            edge_columns(x, w)
        }
    });
    edges.sort_unstable_by_key(|e| e.start);
    let [a, b] = edges;
    [
        f.x0 as usize..a.start,
        a.end..b.start.max(a.end),
        a.end.max(b.end)..f.x1 as usize,
    ]
}

/// Blend pixel `at` of an edge block over `px`.
fn blend_edge(px: &mut [u8; 4], block: &[u8], at: usize) {
    let src = block.as_chunks::<4>().0[at];
    for k in 0..3 {
        px[k] = blend_opaque(px[k], src[k], src[3]);
    }
    px[3] = 255;
}

/// Blend the hillshade into the band's rows of its region. True if any row is in the band.
fn hillshade_rows(
    buf: &mut [u8],
    width: u32,
    top: u32,
    rows: u32,
    hs: &HillshadeOp<'_>,
) -> Result<bool, RenderError> {
    let region_rows = u32::try_from(hs.blender.rows()).unwrap_or(u32::MAX);
    let (y0, y1) = (hs.y0.max(top), (hs.y0 + region_rows).min(top + rows));
    let columns = hs.blender.width();
    if y0 >= y1 || columns == 0 {
        return Ok(false);
    }
    let row_bytes = width as usize * 4;
    let start = |y: u32| (y - top) as usize * row_bytes + hs.x0 as usize * 4;
    let span = columns * 4;
    // As matplotlib: the whole region opaque before any pixel changes.
    for y in y0..y1 {
        let pixels = &buf[start(y)..][..span];
        if pixels.as_chunks::<4>().0.iter().any(|p| p[3] != 255) {
            return Err(RenderError::HillshadeNotOpaque(y));
        }
    }
    let mut line = hs.blender.line();
    for y in y0..y1 {
        let pixels = &mut buf[start(y)..][..span];
        hs.blender
            .blend_row((y - hs.y0) as usize, &mut line, pixels);
    }
    Ok(true)
}

/// Blend the glyph bitmaps' rows that are in the band (Agg blend_solid_hspan over opaque pixels).
fn blit_glyphs(buf: &mut [u8], width: u32, top: u32, rows: u32, run: &GlyphRun<'_>) -> bool {
    let row_bytes = width as usize * 4;
    let [cx0, cy0, cx1, cy1] = run.clip.map(|v| v as i64);
    let (band0, band1) = (i64::from(top).max(cy0), i64::from(top + rows).min(cy1));
    let mut any = false;
    for g in run.glyphs {
        let (gx, gy) = (i64::from(g.x), i64::from(g.y));
        let (ya, yb) = (gy.max(band0), (gy + i64::from(g.h)).min(band1));
        let (xa, xb) = (gx.max(cx0), (gx + i64::from(g.w)).min(cx1));
        if ya >= yb || xa >= xb {
            continue;
        }
        any = true;
        for y in ya..yb {
            let src = &g.coverage[((y - gy) * i64::from(g.w)) as usize..][..g.w as usize];
            let row = &mut buf[(y - i64::from(top)) as usize * row_bytes..][..row_bytes];
            for x in xa..xb {
                let cover = u32::from(src[(x - gx) as usize]);
                if cover == 0 {
                    continue;
                }
                let alpha = crate::agg::multiply(u32::from(run.color[3]), cover) as u8;
                let px = &mut row[x as usize * 4..x as usize * 4 + 4];
                for k in 0..3 {
                    px[k] = blend_opaque(px[k], run.color[k], alpha);
                }
                px[3] = 255;
            }
        }
    }
    any
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prepare::prepare;
    use crate::scene::tests::{PathSpec, SceneWriter};
    use crate::scene::{CLOSEPOLY, LINETO, MOVETO, parse};

    /// A scene with fills, strokes and text across many band borders, and a fade.
    fn scene_bytes() -> Vec<u8> {
        let mut w = SceneWriter::new(200, 256, false);
        let full = [
            [0.0, 0.0],
            [200.0, 0.0],
            [200.0, 256.0],
            [0.0, 256.0],
            [0.0, 0.0],
        ];
        w.path(&PathSpec {
            fill: Some([0.0, 0.0, 0.0, 1.0]),
            stroke: None,
            width: 0.0,
            cap: 0,
            join: 1,
            antialiased: false,
            clip: None,
            xy: &full,
            codes: &[MOVETO, LINETO, LINETO, LINETO, CLOSEPOLY],
        });
        // A self-intersecting star (non-zero winding) over most of the canvas height.
        let star: Vec<[f64; 2]> = (0..5)
            .map(|i| {
                let a = f64::from(i) * 4.0 * std::f64::consts::PI / 5.0;
                [100.3 + 90.7 * a.sin(), 128.1 - 120.3 * a.cos()]
            })
            .collect();
        w.path(&PathSpec {
            fill: Some([0.2, 0.6, 0.9, 0.8]),
            stroke: None,
            width: 0.0,
            cap: 0,
            join: 1,
            antialiased: true,
            clip: Some([10.0, 10.0, 190.0, 246.0]),
            xy: &star,
            codes: &[MOVETO, LINETO, LINETO, LINETO, LINETO],
        });
        // Stroked polylines with short and long segments, partly outside the canvas.
        let mut xy = Vec::new();
        let mut codes = Vec::new();
        let mut state: u32 = 12_345;
        let mut rnd = |scale: f64| {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            f64::from(state >> 8) / f64::from(1_u32 << 24) * scale
        };
        for line in 0..40 {
            for k in 0..6 {
                xy.push([rnd(220.0) - 10.0, rnd(280.0) - 12.0]);
                codes.push(if k == 0 { MOVETO } else { LINETO });
            }
            if line % 7 == 0 {
                xy.push([0.0, 0.0]);
                codes.push(CLOSEPOLY);
            }
        }
        for (cap, width, color) in [
            (0, 2.13, [0.9, 0.9, 0.9, 1.0]),
            (2, 4.7, [1.0, 0.5, 0.25, 0.6]),
        ] {
            w.path(&PathSpec {
                fill: None,
                stroke: Some(color),
                width,
                cap,
                join: 1,
                antialiased: true,
                clip: Some([15.0, 15.0, 185.0, 241.0]),
                xy: &xy,
                codes: &codes,
            });
        }
        let rows: Vec<[u8; 4]> = (0..100)
            .map(|i| [30, 40, 50, (i * 255 / 99) as u8])
            .collect();
        w.fade([5, 150, 195, 250], &rows, 2, [60, 70, 80, 90]);
        let glyph = (20, 30, 3, 2, vec![0, 128, 255, 255, 64, 1]);
        w.text(
            "Tg  A",
            "fonts/Roboto-Regular.ttf",
            60.0,
            [20.0, 120.0],
            [1.0, 1.0, 1.0, 0.7],
            &[glyph],
        );
        w.finish()
    }

    fn render_bytes(data: &[u8], bands: u32) -> Vec<u8> {
        let scene = parse(data).unwrap();
        let ops = prepare(&scene, Raster::Agg).unwrap();
        render(&ops, scene.width, scene.height, bands, Raster::Agg).unwrap()
    }

    #[test]
    fn band_rows_are_strip_multiples() {
        assert_eq!(band_rows(256, 1), vec![(0, 256)]);
        assert_eq!(band_rows(256, 3), vec![(0, 96), (96, 96), (192, 64)]);
        assert_eq!(band_rows(4830, 8).len(), 8);
        for (top, _) in band_rows(4830, 16) {
            assert_eq!(top % STRIP, 0);
        }
        // More bands than strips: one band per strip.
        assert_eq!(band_rows(40, 100), vec![(0, 16), (16, 16), (32, 8)]);
    }

    #[test]
    fn same_pixels_for_every_band_count() {
        let data = scene_bytes();
        let one = render_bytes(&data, 1);
        // Something is drawn in every band: rows with a non-black pixel.
        let lit_rows = one
            .as_chunks::<{ 200 * 4 }>()
            .0
            .iter()
            .filter(|row| row.as_chunks::<4>().0.iter().any(|p| p[..3] != [0, 0, 0]))
            .count();
        assert!(lit_rows > 200, "{lit_rows} rows drawn");
        for bands in [2, 3, 5, 7, 16, 64] {
            assert!(
                render_bytes(&data, bands) == one,
                "{bands} bands differ from 1 band"
            );
        }
    }

    #[test]
    fn blend_matches_the_integer_formula() {
        // ((c * 256 - p * 255) * a + p * 65280) / (65280 + a), worked by hand.
        assert_eq!(blend_opaque(100, 200, 128), 150); // 9_817_600 / 65_408 = 150.1
        assert_eq!(blend_opaque(255, 0, 1), 254); // 16_581_375 / 65_281 = 254.0003
        assert_eq!(blend_opaque(0, 255, 254), 253); // 16_581_120 / 65_534 = 253.02
        assert_eq!(blend_opaque(37, 9, 0), 37);
        assert_eq!(blend_opaque(37, 9, 255), 9);
    }

    /// The rule of a fade: each pixel of the region is blended with its own source, no other pixel changes.
    #[test]
    fn a_fade_blends_each_pixel_with_its_own_source() {
        let mut state = 1_u64;
        let mut random = |below: usize| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as usize % below
        };
        for case in 0..3000 {
            let (width, rows) = (1 + random(90), 1 + random(4));
            let x0 = random(width + 1);
            let x1 = x0 + random(width - x0 + 1);
            // Runs of colors that differ in one channel or more.
            let mut before: Vec<[u8; 4]> = Vec::new();
            while before.len() < width * rows {
                let color = [0; 3].map(|_| [0, 1, 128, 255][random(4)]);
                let run = 1 + random(40);
                before.extend(vec![[color[0], color[1], color[2], 255]; run]);
            }
            before.truncate(width * rows);
            let mut source = || [0; 4].map(|_: u8| [0, 1, 77, 254, 255][random(5)]);
            let colors: Vec<[u8; 4]> = (0..rows).map(|_| source()).collect();
            let pixels: Vec<[u8; 4]> = (0..2 * rows * width).map(|_| source()).collect();
            let (left, right) = pixels.split_at(rows * width);
            // Edge blocks in the region: empty, overlapping or in reverse order too.
            let mut edge = || {
                let x = x0 + random(x1 - x0 + 1);
                (x, random(x1 - x + 1))
            };
            let ((lx, lw), (rx, rw)) = (edge(), edge());
            let fade = FadeRecord {
                x0: x0 as i32,
                y0: 0,
                x1: x1 as i32,
                y1: rows as i32,
                rows: colors.as_flattened(),
                left_x: lx as i32,
                left_w: lw as u32,
                left: left[..rows * lw].as_flattened(),
                right_x: rx as i32,
                right_w: rw as u32,
                right: right[..rows * rw].as_flattened(),
            };
            let mut got = before.clone();
            fade_rows(got.as_flattened_mut(), width as u32, 0, rows as u32, &fade);
            for (i, (&px, &old)) in got.iter().zip(&before).enumerate() {
                let (x, y) = (i % width, i / width);
                let src = if !(x0..x1).contains(&x) {
                    assert_eq!(
                        px, old,
                        "case {case}: pixel ({x}, {y}) is outside the region"
                    );
                    continue;
                } else if (lx..lx + lw).contains(&x) {
                    left[y * lw + x - lx]
                } else if (rx..rx + rw).contains(&x) {
                    right[y * rw + x - rx]
                } else {
                    colors[y]
                };
                let [r, g, b] = [0, 1, 2].map(|k| blend_opaque(old[k], src[k], src[3]));
                assert_eq!(px, [r, g, b, 255], "case {case}: pixel ({x}, {y})");
            }
        }
    }

    #[test]
    fn fade_rows_use_row_and_edge_sources() {
        let width = 8_u32;
        let mut buf = [100_u8; 8 * 3 * 4];
        let rows = [10, 20, 30, 0, 10, 20, 30, 128, 10, 20, 30, 255];
        let edge = [200_u8, 200, 200, 128].repeat(3 * 2);
        let fade = FadeRecord {
            x0: 1,
            y0: 0,
            x1: 7,
            y1: 3,
            rows: &rows,
            left_x: 1,
            left_w: 2,
            left: &edge,
            right_x: 5,
            right_w: 2,
            right: &edge,
        };
        // A band of rows 1..3: row 0 does not change.
        assert!(fade_rows(&mut buf[8 * 4..], width, 1, 2, &fade));
        let px = |x: usize, y: usize| buf[(y * 8 + x) * 4..][..4].to_vec();
        assert_eq!(px(3, 0), [100, 100, 100, 100]);
        // Row 1, a = 128 over 100: ((10 * 256 - 25_500) * 128 + 6_528_000) / 65_408 = 54.9.
        assert_eq!(px(3, 1), [54, 59, 64, 255]);
        // Row 2: a = 255 gives the color.
        assert_eq!(px(4, 2), [10, 20, 30, 255]);
        // Edge columns: 200 at a = 128 over 100 gives 150.
        assert_eq!(px(1, 1), [150, 150, 150, 255]);
        assert_eq!(px(6, 2), [150, 150, 150, 255]);
        // Outside the region.
        assert_eq!(px(0, 1), [100, 100, 100, 100]);
        assert_eq!(px(7, 2), [100, 100, 100, 100]);
    }

    #[test]
    fn glyph_coverage_blends_the_color() {
        let mut buf = [0_u8, 0, 0, 255].repeat(4 * 2);
        let glyphs = [crate::scene::Glyph {
            x: 1,
            y: 0,
            w: 2,
            h: 1,
            coverage: &[255, 0],
        }];
        let run = GlyphRun {
            glyphs: &glyphs,
            color: [200, 100, 50, 255],
            clip: [0.0, 0.0, 4.0, 2.0],
        };
        assert!(blit_glyphs(&mut buf, 4, 0, 2, &run));
        assert_eq!(buf[4..8], [200, 100, 50, 255]);
        assert_eq!(buf[8..12], [0, 0, 0, 255]);
        // The band of row 1 has no glyph rows.
        assert!(!blit_glyphs(&mut buf[16..], 4, 1, 1, &run));
    }

    #[test]
    fn chunks_cut_into_bands_cover_the_canvas() {
        // 200 px rows of 800 bytes: chunks of 7 rows (border rows not multiples of 16).
        for (height, chunk_bytes, bands) in [
            (256, 800 * 7, 1),
            (256, 800 * 7, 100),
            (256, 800 * 100, 16),
            (256, CHUNK, 16),
            (5, CHUNK, 64),
            (1, CHUNK, 1),
        ] {
            let chunks = chunks(200, height, chunk_bytes, bands);
            let grid = idat::chunk_rows(200, height, chunk_bytes);
            assert_eq!(
                chunks.iter().map(|c| (c.top, c.rows)).collect::<Vec<_>>(),
                grid
            );
            let mut next = 0;
            for chunk in &chunks {
                assert_eq!(chunk.bands[0].0, chunk.top);
                for &(top, rows) in &chunk.bands {
                    assert_eq!(top, next);
                    assert!(rows > 0);
                    next += rows;
                }
                assert_eq!(next, chunk.top + chunk.rows);
            }
            assert_eq!(next, height);
            // Band borders in a chunk are STRIP rows apart from the chunk's top.
            for chunk in &chunks {
                for &(top, _) in &chunk.bands {
                    assert_eq!((top - chunk.top) % STRIP, 0);
                }
            }
        }
        // A canvas of few chunks keeps its bands: 2 chunks, 16 bands.
        let few = chunks(200, 256, 800 * 128, 16);
        assert_eq!(few.len(), 2);
        assert_eq!(few.iter().map(|c| c.bands.len()).sum::<usize>(), 16);
        assert!(chunks(200, 0, CHUNK, 16).is_empty());
    }

    const CHUNK: usize = idat::CHUNK_BYTES;

    #[test]
    fn encoded_chunks_are_the_png_of_the_whole_render() {
        let data = scene_bytes();
        let scene = parse(&data).unwrap();
        let ops = prepare(&scene, Raster::Agg).unwrap();
        let (width, height) = (scene.width, scene.height);
        let whole = render(&ops, width, height, 1, Raster::Agg).unwrap();
        // Chunks of 7, 16, 37 and 100 rows and one chunk; borders of chunks
        // and of bands in them on rows that are not multiples of 16.
        for chunk_bytes in [800 * 7, 800 * 16, 800 * 37, 800 * 100, CHUNK] {
            let want = idat::encode_in_chunks(&whole, width, height, 1, 1, chunk_bytes).unwrap();
            for bands in [1, 2, 3, 5, 16, 64] {
                let chunks = chunks(width, height, chunk_bytes, bands);
                let parts = render_encoded(&ops, width, &chunks, 1, Raster::Agg).unwrap();
                assert!(parts == want, "chunk {chunk_bytes} B, {bands} bands");
            }
        }
        // No chunk (no rows): an error, no panic.
        assert!(matches!(
            render_encoded(&ops, width, &[], 1, Raster::Agg),
            Err(RenderError::Encode(IdatError::Empty { .. }))
        ));
    }
}
