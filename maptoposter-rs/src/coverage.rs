//! The map's Agg coverage, computed once for all the themes of a run.
//!
//! The posters of one bundle, canvas and set of layers differ in their
//! colors only (`--all-themes`). The map paths, their cleanup, stroking and
//! the rasterizer's cells do not depend on the colors: only on whether a
//! layer has a fill and a stroke. `MapCoverage` keeps, for each band of the
//! canvas's chunks (`render::chunks`), the spans that Agg blends for each
//! map shape (row, columns, coverage, as `render::shape_spans` gives them).
//! A poster then blends each span with its own color, in the same order as
//! `render::render_encoded` draws the map paths, so the pixels are the same,
//! and is encoded chunk by chunk as `render::render_encoded` does. The extra
//! records of each poster are drawn between the shapes at their places (the
//! layout's `extras_at`).

use rayon::prelude::*;

use crate::agg::{Rasterizer, blend_span};
use crate::bundle::Bundle;
use crate::geom::{Raster, color8};
use crate::layout::{Geometry, Layout};
use crate::map::{self, MapError};
use crate::prepare::{self, Op};
use crate::render::{self, Chunk, RenderError};

/// One span of pixels: [x0, x1) of canvas row y at coverage `cover`
/// (1..=255). Canvas sides are at most `scene::MAX_SIDE` (16384), so the
/// coordinates fit in 16 bits.
#[derive(Clone, Copy, Debug)]
struct Span {
    y: u16,
    x0: u16,
    x1: u16,
    cover: u8,
}

/// Where a shape's color comes from in a poster's layout.
#[derive(Clone, Copy, Debug)]
enum Paint {
    Fill,
    Stroke,
    /// The stroke of a road class (`roads_separate`).
    RoadClass(u8),
}

/// A map shape: its layer and paint.
#[derive(Clone, Copy, Debug)]
struct Shape {
    layer: usize,
    paint: Paint,
}

/// The spans of one band: for each shape that has spans in it (shape index,
/// end of its spans), in draw order.
#[derive(Debug)]
struct Band {
    top: u32,
    rows: u32,
    shapes: Vec<(u32, u32)>,
    spans: Vec<Span>,
}

/// The theme-independent part of a poster's map: its shapes' spans.
#[derive(Debug)]
pub struct MapCoverage {
    /// The layout it was built from, with every color set to one value (`colorless`).
    key: Layout,
    shapes: Vec<Shape>,
    /// The chunks of the canvas and their bands.
    chunks: Vec<Chunk>,
    /// The bands of all chunks, in row order.
    bands: Vec<Band>,
    /// Index in `bands` of each chunk's first band.
    first_band: Vec<usize>,
}

/// The layout with the same value for every set color: equal for two
/// layouts whose map geometry is the same. The version, `extras_at` and
/// the dpi do not change the map paths.
fn colorless(layout: &Layout) -> Layout {
    let mut key = layout.clone();
    key.version = 0;
    key.dpi = 1.0;
    key.extras_at = None;
    let blank = |color: &mut Option<[f64; 4]>| {
        if color.is_some() {
            *color = Some([0.0; 4]);
        }
    };
    for layer in &mut key.layers {
        blank(&mut layer.fill);
        blank(&mut layer.stroke);
        if let Geometry::RoadsSeparate { strokes, .. } = &mut layer.geometry {
            strokes.iter_mut().for_each(blank);
        }
    }
    key
}

impl MapCoverage {
    /// The coverage of the map of `layout` (LAYOUT.md) from `bundle`, in the
    /// bands of `render::chunks(width, height, chunk_bytes, bands)` of the
    /// layout's canvas, on the current thread pool.
    pub fn build(
        bundle: &Bundle,
        layout: &Layout,
        chunk_bytes: usize,
        bands: u32,
    ) -> Result<Self, MapError> {
        let (width, height) = (layout.width, layout.height);
        let chunks = render::chunks(width, height, chunk_bytes, bands);
        let paths = map::build_each(bundle, layout, |path| {
            let [fill, stroke] = prepare::path_shapes(&path.record(), width, height, Raster::Agg);
            let stroke_paint = path.road_class.map_or(Paint::Stroke, Paint::RoadClass);
            [(Paint::Fill, fill), (stroke_paint, stroke)].map(|(paint, geometry)| {
                geometry.map(|g| {
                    (
                        Shape {
                            layer: path.layer,
                            paint,
                        },
                        g,
                    )
                })
            })
        })?;
        let (shapes, geometry): (Vec<Shape>, Vec<crate::geom::Shape>) =
            paths.into_iter().flatten().flatten().unzip();
        let mut first_band = Vec::with_capacity(chunks.len());
        let mut rows = Vec::new();
        for chunk in &chunks {
            first_band.push(rows.len());
            rows.extend_from_slice(&chunk.bands);
        }
        let bands = rows
            .into_par_iter()
            .map(|(top, rows)| {
                let mut cells = Rasterizer::default();
                let mut band = Band {
                    top,
                    rows,
                    shapes: Vec::new(),
                    spans: Vec::new(),
                };
                for (index, shape) in geometry.iter().enumerate() {
                    render::shape_spans(&mut cells, width, shape, top, rows, |y, x0, x1, cover| {
                        // y < height, x1 <= width, cover <= 255: all fit (MAX_SIDE).
                        band.spans.push(Span {
                            y: y as u16,
                            x0: x0 as u16,
                            x1: x1 as u16,
                            cover: cover as u8,
                        });
                    });
                    let end = band.spans.len() as u32;
                    if band.shapes.last().map_or(0, |&(_, e)| e) != end {
                        band.shapes.push((index as u32, end));
                    }
                }
                band.spans.shrink_to_fit();
                band.shapes.shrink_to_fit();
                band
            })
            .collect();
        Ok(Self {
            key: colorless(layout),
            shapes,
            chunks,
            bands,
            first_band,
        })
    }

    /// True if `layout` has the map geometry of this coverage (it may differ in colors).
    #[must_use]
    pub fn matches(&self, layout: &Layout) -> bool {
        colorless(layout) == self.key
    }

    /// The 8-bit color of each shape in `layout`; None if a color is missing
    /// (the layout does not match).
    fn colors(&self, layout: &Layout) -> Option<Vec<[u8; 4]>> {
        self.shapes
            .iter()
            .map(|shape| {
                let layer = layout.layers.get(shape.layer)?;
                let color = match shape.paint {
                    Paint::Fill => layer.fill,
                    Paint::Stroke => layer.stroke,
                    Paint::RoadClass(class) => match &layer.geometry {
                        Geometry::RoadsSeparate { strokes, .. } => {
                            *strokes.get(usize::from(class))?
                        }
                        _ => None,
                    },
                };
                color.map(color8)
            })
            .collect()
    }

    /// The IDAT parts of the poster of `layout` (which must `match`) with the
    /// extra operations `extras` (each after the map layers before its `at`,
    /// as `poster::draw_order`), compressed at `level` (as
    /// `render::render_encoded`), on the current thread pool. None if the
    /// layout does not match.
    pub fn render_encoded(
        &self,
        layout: &Layout,
        extras: &[(usize, Op<'_>)],
        level: u32,
    ) -> Option<Result<Vec<Vec<u8>>, RenderError>> {
        if !self.matches(layout) {
            return None;
        }
        let colors = self.colors(layout)?;
        let width = layout.width;
        Some(render::encode_chunks(
            &self.chunks,
            width,
            level,
            |chunk, band, pixels, _| {
                let band = &self.bands[self.first_band[chunk] + band];
                self.render_band(band, pixels, width, &colors, extras)
            },
        ))
    }

    fn render_band(
        &self,
        band: &Band,
        pixels: &mut [u8],
        width: u32,
        colors: &[[u8; 4]],
        extras: &[(usize, Op<'_>)],
    ) -> Result<(), RenderError> {
        let row_bytes = width as usize * 4;
        let mut cells = Rasterizer::default();
        let mut extra = extras.iter().peekable();
        let mut start = 0;
        for &(index, end) in &band.shapes {
            let shape = self.shapes[index as usize];
            while let Some((_, op)) = extra.next_if(|&&(at, _)| at <= shape.layer) {
                render::draw_op(
                    &mut cells,
                    pixels,
                    width,
                    band.top,
                    band.rows,
                    op,
                    Raster::Agg,
                )?;
            }
            let color = colors[index as usize];
            for s in &band.spans[start..end as usize] {
                let row =
                    &mut pixels[(u32::from(s.y) - band.top) as usize * row_bytes..][..row_bytes];
                blend_span(
                    row,
                    usize::from(s.x0),
                    usize::from(s.x1),
                    color,
                    u32::from(s.cover),
                );
            }
            start = end as usize;
        }
        for (_, op) in extra {
            render::draw_op(
                &mut cells,
                pixels,
                width,
                band.top,
                band.rows,
                op,
                Raster::Agg,
            )?;
        }
        Ok(())
    }
}
