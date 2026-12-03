//! Fill geometry prepared once for all bands.
//!
//! Every drawing becomes a `Shape`: closed polygons (non-zero fill) in canvas
//! pixels. The preparation makes the output the same for any band count:
//!
//! - Polygons are clipped to the clip rectangle (and the canvas) here, in
//!   global coordinates.
//! - Coordinates are rounded to the rasterizer's grid (`Raster::grid`). On
//!   that grid an f32 value minus a whole number of rows is exact, so a band
//!   sees exactly the global geometry moved up by its top row.
//! - The Agg rasterizer (agg.rs) computes the cells of a band's rows from the
//!   whole edge, in integers, so edges are not cut at band borders.

/// The rasterizer that draws the prepared shapes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Raster {
    /// Agg's exact-area cell rasterizer (agg.rs).
    Agg,
}

impl Raster {
    /// Coordinate grid, steps per pixel: Agg's own 1/256 px subpixel (`iround(v * 256)`).
    #[must_use]
    pub fn grid(self) -> f64 {
        match self {
            Self::Agg => 256.0,
        }
    }
}

/// Band borders are multiples of this many rows.
pub const STRIP: u32 = 16;

/// A run of points: one closed polygon; y range for culling.
#[derive(Clone, Copy, Debug)]
pub struct Contour {
    pub start: u32,
    pub end: u32,
    pub y0: f32,
    pub y1: f32,
}

/// Closed polygons filled with one color (non-zero winding).
#[derive(Debug)]
pub struct Shape {
    pub points: Vec<[f32; 2]>,
    pub contours: Vec<Contour>,
    pub y0: f32,
    pub y1: f32,
    /// Straight-alpha RGBA, 8 bits per channel (Agg's rounding of the float color).
    pub color: [u8; 4],
    pub antialiased: bool,
}

impl Shape {
    /// Add the polygons of `other` after this shape's (same color and anti-aliasing).
    pub fn append(&mut self, other: Shape) {
        let offset = self.points.len() as u32;
        self.points.extend_from_slice(&other.points);
        self.contours.extend(other.contours.iter().map(|c| Contour {
            start: c.start + offset,
            end: c.end + offset,
            ..*c
        }));
        self.y0 = self.y0.min(other.y0);
        self.y1 = self.y1.max(other.y1);
    }
}

/// Agg's conversion of a float color channel to 8 bits: `(int)(v * 255 + 0.5)`.
#[must_use]
pub fn color8(rgba: [f64; 4]) -> [u8; 4] {
    rgba.map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8)
}

/// Round to the grid (half away from zero, as Agg's `iround`).
fn quantize(v: f64, grid: f64) -> f64 {
    (v * grid).round() / grid
}

/// Collects polygons into a `Shape`, clipping and rounding them.
pub struct ShapeBuilder {
    shape: Shape,
    /// Clip box in pixels: x0, y0, x1, y1 (pixel edges).
    clip: [f64; 4],
    raster: Raster,
    current: Vec<[f64; 2]>,
    scratch: Vec<[f64; 2]>,
}

impl ShapeBuilder {
    /// `clip`: the clip box as pixel edges, already limited to the canvas.
    #[must_use]
    pub fn new(color: [u8; 4], antialiased: bool, clip: [f64; 4], raster: Raster) -> Self {
        Self {
            shape: Shape {
                points: Vec::new(),
                contours: Vec::new(),
                y0: f32::INFINITY,
                y1: f32::NEG_INFINITY,
                color,
                antialiased,
            },
            clip,
            raster,
            current: Vec::new(),
            scratch: Vec::new(),
        }
    }

    pub fn move_to(&mut self, x: f64, y: f64) {
        self.close();
        self.current.push([x, y]);
    }

    pub fn line_to(&mut self, x: f64, y: f64) {
        self.current.push([x, y]);
    }

    /// End the current polygon (fills close it implicitly).
    pub fn close(&mut self) {
        if self.current.len() >= 3 {
            self.finish_contour();
        }
        self.current.clear();
    }

    /// The shape; None if nothing is left after clipping.
    #[must_use]
    pub fn finish(mut self) -> Option<Shape> {
        self.close();
        (!self.shape.contours.is_empty()).then_some(self.shape)
    }

    fn finish_contour(&mut self) {
        let [cx0, cy0, cx1, cy1] = self.clip;
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for p in &self.current {
            for k in 0..2 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        if !(lo[0] < cx1 && hi[0] > cx0 && lo[1] < cy1 && hi[1] > cy0) {
            return; // Outside the clip box (or NaN).
        }
        if lo[0] < cx0 || hi[0] > cx1 || lo[1] < cy0 || hi[1] > cy1 {
            for (axis, value, keep_above) in [
                (0, cx0, true),
                (0, cx1, false),
                (1, cy0, true),
                (1, cy1, false),
            ] {
                clip_half(&self.current, &mut self.scratch, axis, value, keep_above);
                std::mem::swap(&mut self.current, &mut self.scratch);
                if self.current.len() < 3 {
                    return;
                }
            }
        }
        let grid = self.raster.grid();
        for p in &mut self.current {
            *p = [quantize(p[0], grid), quantize(p[1], grid)];
        }

        let start = self.shape.points.len();
        let (mut y0, mut y1) = (f32::INFINITY, f32::NEG_INFINITY);
        for &[x, y] in &self.current {
            push_point(&mut self.shape.points, &mut y0, &mut y1, x, y);
        }
        let end = self.shape.points.len();
        self.shape.contours.push(Contour {
            start: start as u32,
            end: end as u32,
            y0,
            y1,
        });
        self.shape.y0 = self.shape.y0.min(y0);
        self.shape.y1 = self.shape.y1.max(y1);
    }
}

fn push_point(points: &mut Vec<[f32; 2]>, y0: &mut f32, y1: &mut f32, x: f64, y: f64) {
    // Exact: x and y are on the grid and below MAX_SIDE.
    let (x, y) = (x as f32, y as f32);
    *y0 = y0.min(y);
    *y1 = y1.max(y);
    points.push([x, y]);
}

/// Sutherland-Hodgman: the part of the closed polygon `src` on one side of `p[axis] = value`.
///
/// Inside the half plane the winding number of every point is unchanged.
fn clip_half(src: &[[f64; 2]], dst: &mut Vec<[f64; 2]>, axis: usize, value: f64, keep_above: bool) {
    dst.clear();
    let inside = |p: &[f64; 2]| {
        if keep_above {
            p[axis] >= value
        } else {
            p[axis] <= value
        }
    };
    let n = src.len();
    for i in 0..n {
        let a = src[i];
        let b = src[(i + 1) % n];
        let (ia, ib) = (inside(&a), inside(&b));
        if ia {
            dst.push(a);
        }
        if ia != ib {
            let t = (value - a[axis]) / (b[axis] - a[axis]);
            let other = 1 - axis;
            let mut p = [0.0; 2];
            p[axis] = value;
            p[other] = a[other] + t * (b[other] - a[other]);
            dst.push(p);
        }
    }
}

/// What a clip box limits in Agg.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClipKind {
    /// Paths: the rasterizer clips the geometry at the rounded box edges
    /// `floor(v + 0.5)`, so column `floor(x1 + 0.5)` gets no coverage.
    Geometry,
    /// Glyph images: the pixel clip box includes both ends (columns
    /// `floor(x0 + 0.5) ..= floor(x1 + 0.5)`).
    Pixels,
}

/// The clip box of a record as pixel edges x0, y0, x1, y1, limited to the canvas.
///
/// Measured on the Tokyo poster: with the inclusive box for paths, column
/// 3615 and row 4815 (the axes box edge) differ by up to 255 levels from
/// the reference; with the geometric box they match.
#[must_use]
pub fn clip_box(clip: Option<[f64; 4]>, width: u32, height: u32, kind: ClipKind) -> [f64; 4] {
    let (w, h) = (f64::from(width), f64::from(height));
    let end = if kind == ClipKind::Pixels { 1.0 } else { 0.0 };
    match clip {
        None => [0.0, 0.0, w, h],
        Some([x0, y0, x1, y1]) => [
            (x0 + 0.5).floor().clamp(0.0, w),
            (y0 + 0.5).floor().clamp(0.0, h),
            ((x1 + 0.5).floor() + end).clamp(0.0, w),
            ((y1 + 0.5).floor() + end).clamp(0.0, h),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agg_clip_box_rounding() {
        let axes = Some([15.0, 15.0, 3615.0, 4815.0]);
        assert_eq!(
            clip_box(axes, 3630, 4830, ClipKind::Pixels),
            [15.0, 15.0, 3616.0, 4816.0]
        );
        assert_eq!(
            clip_box(axes, 3630, 4830, ClipKind::Geometry),
            [15.0, 15.0, 3615.0, 4815.0]
        );
        assert_eq!(
            clip_box(Some([-3.0, 0.4, 9999.0, 0.6]), 100, 50, ClipKind::Pixels),
            [0.0, 0.0, 100.0, 2.0]
        );
        assert_eq!(
            clip_box(None, 7, 9, ClipKind::Geometry),
            [0.0, 0.0, 7.0, 9.0]
        );
    }

    #[test]
    fn colors_round_like_agg() {
        assert_eq!(color8([0.7, 0.0, 1.0, 0.5]), [179, 0, 255, 128]);
    }
}
