//! Agg's anti-aliased scanline rasterizer and solid span blender, in Rust.
//!
//! The rasterizer is `rasterizer_cells_aa` plus `rasterizer_scanline_aa`
//! (Agg 2.4, as matplotlib's `_backend_agg.h` uses it):
//!
//! - Coordinates are 24.8 fixed point (`poly_subpixel_shift = 8`). The
//!   prepared points are on the 1/256 px grid already (geom.rs), so the
//!   conversion is exact and equals Agg's `iround(v * 256)`.
//! - Every edge adds `cover` (signed height, 1/256 px) and `area` (twice the
//!   signed area left of the edge, 1/256^2 px) to the cells (pixels) it
//!   crosses. `line` and `hline` are Agg's `render_line` and `render_hline`
//!   with the same integer arithmetic (floor division, DDA remainders).
//! - A scanline is swept from left to right with the running sum of `cover`;
//!   coverage is `|cover << 9 - area| >> 9` clamped to 255 (non-zero rule,
//!   `aa_shift = 8`, no gamma: `calculate_alpha`).
//!
//! Bands: a rasterizer covers rows `[r0, r1)`. `line` emits only the cells of
//! those rows but computes them from the whole edge (the x where the edge
//! crosses a row border is a closed form of the edge's end points, exactly
//! the value Agg's DDA reaches). A band's cells are therefore the cells a
//! full-canvas pass has in its rows, and the pixels do not depend on the
//! band count.
//!
//! Not reproduced: Agg splits edges with `|dx| >= 16384 px` in two; prepared
//! edges are clipped to the canvas (at most `MAX_SIDE` px wide).
//!
//! Blending is Agg's `pixfmt_rgba32_plain` with matplotlib's
//! `fixed_blender_rgba_plain` (straight alpha); see `blend_span`.

/// Subpixel steps per pixel (`poly_subpixel_scale`).
const SUBPIXEL: i32 = 256;
const SHIFT: i32 = 8;
const MASK: i32 = SUBPIXEL - 1;

/// One cell: a pixel's accumulated cover and area from the edges that cross it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Cell {
    x: i32,
    y: i32,
    cover: i32,
    area: i32,
}

/// Agg's `calculate_alpha` for the non-zero rule, `aa_shift = 8`, no gamma.
#[inline]
#[must_use]
fn alpha(area: i32) -> u32 {
    (area >> (SHIFT * 2 + 1 - 8)).unsigned_abs().min(255)
}

/// Floor division and its non-negative remainder (`d > 0`), as Agg corrects `/` and `%`.
#[inline]
fn floor_divmod(n: i64, d: i64) -> (i64, i64) {
    (n.div_euclid(d), n.rem_euclid(d))
}

/// Cells of one path in the rows of one band; reused from path to path.
#[derive(Debug, Default)]
pub struct Rasterizer {
    /// Rows [r0, r1) (pixels).
    r0: i32,
    r1: i32,
    cells: Vec<Cell>,
    /// Cells ordered by row (counting sort); `sweep` puts each row in x order.
    sorted: Vec<Cell>,
    /// Start of each row's cells in `sorted`, rows `min_row..=max_row + 1`.
    row_start: Vec<u32>,
    /// Scatter positions of the counting sort.
    next: Vec<u32>,
    /// The columns of a row with many cells.
    columns: Columns,
    cur: Cell,
    min_row: i32,
    max_row: i32,
}

impl Rasterizer {
    /// Start a new path for rows [r0, r1).
    pub fn reset(&mut self, r0: i32, r1: i32) {
        self.r0 = r0;
        self.r1 = r1;
        self.cells.clear();
        self.cur = Cell {
            x: i32::MIN,
            ..Cell::default()
        };
        self.min_row = i32::MAX;
        self.max_row = i32::MIN;
    }

    /// Add a closed polygon (pixel coordinates on the 1/256 px grid).
    pub fn add_polygon(&mut self, points: &[[f32; 2]]) {
        let sub = |p: [f32; 2]| {
            // Exact: p is on the 1/256 grid and far below 2^23 / 256.
            (
                (p[0] * SUBPIXEL as f32) as i32,
                (p[1] * SUBPIXEL as f32) as i32,
            )
        };
        let Some(&last) = points.last() else {
            return;
        };
        let (mut x0, mut y0) = sub(last);
        for &p in points {
            let (x1, y1) = sub(p);
            self.line(x0, y0, x1, y1);
            (x0, y0) = (x1, y1);
        }
    }

    #[inline]
    fn add(&mut self, x: i32, y: i32, cover: i32, area: i32) {
        if x == self.cur.x && y == self.cur.y {
            self.cur.cover += cover;
            self.cur.area += area;
        } else {
            self.flush();
            self.cur = Cell { x, y, cover, area };
        }
    }

    #[inline]
    fn flush(&mut self) {
        let c = self.cur;
        if c.cover | c.area != 0 {
            self.min_row = self.min_row.min(c.y);
            self.max_row = self.max_row.max(c.y);
            self.cells.push(c);
        }
    }

    /// Agg's `render_line` from (x1, y1) to (x2, y2) (24.8 fixed point), rows of the band only.
    fn line(&mut self, x1: i32, y1: i32, x2: i32, y2: i32) {
        let (ey1, ey2) = (y1 >> SHIFT, y2 >> SHIFT);
        if ey1.max(ey2) < self.r0 || ey1.min(ey2) >= self.r1 {
            return;
        }
        let (fy1, fy2) = (y1 & MASK, y2 & MASK);
        if ey1 == ey2 {
            self.hline(ey1, x1, fy1, x2, fy2);
            return;
        }
        // Row j = 0..=n is ey1 + incr * j. X(k), the x where the edge leaves
        // row j = k, is x1 + floor((p + k * 256 * dx) / dy): Agg's DDA.
        let dx = i64::from(x2 - x1);
        let (p, first, incr, dy) = if y2 > y1 {
            (
                i64::from(SUBPIXEL - fy1) * dx,
                SUBPIXEL,
                1,
                i64::from(y2 - y1),
            )
        } else {
            (i64::from(fy1) * dx, 0, -1, i64::from(y1 - y2))
        };
        let n = (ey2 - ey1).abs();
        let (j0, j1) = if incr > 0 {
            ((self.r0 - ey1).max(0), (self.r1 - 1 - ey1).min(n))
        } else {
            ((ey1 - (self.r1 - 1)).max(0), (ey1 - self.r0).min(n))
        };
        if j0 > j1 {
            return;
        }
        let step = i64::from(SUBPIXEL) * dx;
        let (lift, rem) = floor_divmod(step, dy);
        // q, m: X(j0 - 1) - x1 and its remainder (row j0's entry).
        let (mut q, mut m) = if j0 == 0 {
            (0, 0)
        } else {
            floor_divmod(p + i64::from(j0 - 1) * step, dy)
        };
        let x1l = i64::from(x1);
        for j in j0..=j1 {
            let ey = ey1 + incr * j;
            let (from_x, from_y) = if j == 0 {
                (x1, fy1)
            } else {
                ((x1l + q) as i32, SUBPIXEL - first)
            };
            if j == n {
                self.hline(ey, from_x, from_y, x2, fy2);
                break;
            }
            if j == 0 {
                (q, m) = floor_divmod(p, dy);
            } else {
                q += lift;
                m += rem;
                if m >= dy {
                    m -= dy;
                    q += 1;
                }
            }
            self.hline(ey, from_x, from_y, (x1l + q) as i32, first);
        }
    }

    /// Agg's `render_hline`: the part of an edge inside row `ey`, from (x1, y1) to (x2, y2), y in 0..=256.
    #[inline]
    fn hline(&mut self, ey: i32, x1: i32, y1: i32, x2: i32, y2: i32) {
        if y1 == y2 {
            return;
        }
        let (ex1, ex2) = (x1 >> SHIFT, x2 >> SHIFT);
        let (fx1, fx2) = (x1 & MASK, x2 & MASK);
        if ex1 == ex2 {
            let d = y2 - y1;
            self.add(ex1, ey, d, (fx1 + fx2) * d);
            return;
        }
        let (p, first, incr, dx) = if x2 > x1 {
            ((SUBPIXEL - fx1) * (y2 - y1), SUBPIXEL, 1, x2 - x1)
        } else {
            (fx1 * (y2 - y1), 0, -1, x1 - x2)
        };
        let (mut delta, mut m) = (p.div_euclid(dx), p.rem_euclid(dx));
        self.add(ex1, ey, delta, (fx1 + first) * delta);
        let mut ex = ex1 + incr;
        let mut y = y1 + delta;
        if ex != ex2 {
            let p = SUBPIXEL * (y2 - y1);
            let (lift, rem) = (p.div_euclid(dx), p.rem_euclid(dx));
            m -= dx;
            while ex != ex2 {
                delta = lift;
                m += rem;
                if m >= 0 {
                    m -= dx;
                    delta += 1;
                }
                self.add(ex, ey, delta, SUBPIXEL * delta);
                y += delta;
                ex += incr;
            }
        }
        let d = y2 - y;
        self.add(ex2, ey, d, (fx2 + SUBPIXEL - first) * d);
    }

    /// Order the cells and call `span(y, x0, x1, alpha)` for every run of pixels
    /// with the same nonzero coverage, row by row, left to right (Agg's
    /// `sweep_scanline`). Clears the cells.
    pub fn sweep(&mut self, mut span: impl FnMut(i32, i32, i32, u32)) {
        self.flush();
        self.cur.x = i32::MIN;
        if self.cells.is_empty() {
            return;
        }
        let (lo, hi) = (self.min_row, self.max_row);
        let rows = (hi - lo + 1) as usize;
        // Counting sort by row.
        self.row_start.clear();
        self.row_start.resize(rows + 1, 0);
        for c in &self.cells {
            self.row_start[(c.y - lo) as usize + 1] += 1;
        }
        for i in 0..rows {
            self.row_start[i + 1] += self.row_start[i];
        }
        self.sorted.clear();
        self.sorted.resize(self.cells.len(), Cell::default());
        self.next.clear();
        self.next.extend_from_slice(&self.row_start[..rows]);
        for c in &self.cells {
            let r = (c.y - lo) as usize;
            self.sorted[self.next[r] as usize] = *c;
            self.next[r] += 1;
        }
        for r in 0..rows {
            let row = &mut self.sorted[self.row_start[r] as usize..self.row_start[r + 1] as usize];
            if row.is_empty() {
                continue;
            }
            let mut runs = Runs {
                y: lo + r as i32,
                next: i32::MAX,
                cover: 0,
                span: &mut span,
            };
            if row.len() >= DENSE_ROW_CELLS && self.columns.sweep(row, &mut runs) {
                continue;
            }
            row.sort_unstable_by_key(|c| c.x);
            for cells in row.chunk_by(|a, b| a.x == b.x) {
                let (cover, area) = cells
                    .iter()
                    .fold((0, 0), |(c, a), cell| (c + cell.cover, a + cell.area));
                runs.cell(cells[0].x, cover, area);
            }
        }
        self.cells.clear();
    }
}

/// Rows with fewer cells are sorted by x; the others go through `Columns`.
const DENSE_ROW_CELLS: usize = 24;

/// The runs of equal coverage of one row, from its cells in x order.
struct Runs<'a, F> {
    y: i32,
    /// The first pixel after the last cell (`i32::MAX` before the first).
    next: i32,
    /// Sum of the covers so far.
    cover: i32,
    span: &'a mut F,
}

impl<F: FnMut(i32, i32, i32, u32)> Runs<'_, F> {
    /// The pixels between the last cell and column `x`, then column `x`
    /// itself, whose cells sum to `cover` and `area`.
    #[inline(always)]
    fn cell(&mut self, x: i32, cover: i32, area: i32) {
        if self.next < x {
            let a = alpha(self.cover << (SHIFT + 1));
            if a != 0 {
                (self.span)(self.y, self.next, x, a);
            }
        }
        self.cover += cover;
        self.next = x;
        if area != 0 {
            let a = alpha((self.cover << (SHIFT + 1)) - area);
            if a != 0 {
                (self.span)(self.y, x, x + 1, a);
            }
            self.next += 1;
        }
    }
}

/// The cells of one row summed per pixel column: they come out in x order with no sort.
#[derive(Debug, Default)]
struct Columns {
    /// Summed (cover, area) of each column; all 0 between rows.
    sums: Vec<(i32, i32)>,
    /// One bit per column: it has a cell. All 0 between rows.
    used: Vec<u64>,
}

impl Columns {
    /// Columns of a row at most (canvas sides are at most `scene::MAX_SIDE`, 16384).
    const MAX_WIDTH: usize = 1 << 15;

    /// The runs of the cells of `row`. False, with nothing done, if they are too far apart.
    fn sweep(&mut self, row: &[Cell], runs: &mut Runs<'_, impl FnMut(i32, i32, i32, u32)>) -> bool {
        let (lo, hi) = row.iter().fold((i32::MAX, i32::MIN), |(lo, hi), c| {
            (lo.min(c.x), hi.max(c.x))
        });
        let width = hi.abs_diff(lo) as usize + 1;
        if width > Self::MAX_WIDTH {
            return false;
        }
        if self.sums.len() < width {
            self.sums.resize(width, (0, 0));
            self.used.resize(width.div_ceil(64), 0);
        }
        for c in row {
            let at = (c.x - lo) as usize;
            let sum = &mut self.sums[at];
            sum.0 += c.cover;
            sum.1 += c.area;
            self.used[at / 64] |= 1 << (at % 64);
        }
        for (word, bits) in self.used[..width.div_ceil(64)].iter_mut().enumerate() {
            let mut left = std::mem::take(bits);
            while left != 0 {
                let at = word * 64 + left.trailing_zeros() as usize;
                left &= left - 1;
                let (cover, area) = std::mem::take(&mut self.sums[at]);
                runs.cell(lo + at as i32, cover, area);
            }
        }
        true
    }
}

/// Agg's `rgba8::multiply`: a * b / 255, rounded (`mult_cover`).
#[inline]
#[must_use]
pub fn multiply(a: u32, b: u32) -> u32 {
    let t = a * b + 128;
    ((t >> 8) + t) >> 8
}

/// matplotlib's `fixed_blender_rgba_plain::blend_pix`: straight-alpha color
/// (r, g, b) at `alpha` (1..=255) over the straight-alpha pixel.
#[inline]
fn blend_pix(px: &mut [u8; 4], c: [u8; 4], alpha: u32) {
    let da = u32::from(px[3]);
    let a = ((alpha + da) << 8) - alpha * da;
    px[3] = (a >> 8) as u8;
    for k in 0..3 {
        // ((c << 8) - r) * alpha + (r << 8), r = p * da, with no negative term.
        let r = u32::from(px[k]) * da;
        px[k] = ((u32::from(c[k]) * 256 * alpha + r * (256 - alpha)) / a) as u8;
    }
}

/// Blend color `c` at coverage `cover` over pixels [x0, x1) of a straight-alpha
/// RGBA row (Agg `blend_hline` / `blend_solid_hspan` via `copy_or_blend_pix`).
pub fn blend_span(row: &mut [u8], x0: usize, x1: usize, c: [u8; 4], cover: u32) {
    let pixels = &mut row.as_chunks_mut::<4>().0[x0..x1];
    if c[3] == 255 && cover == 255 {
        pixels.fill(c);
        return;
    }
    let alpha = multiply(u32::from(c[3]), cover);
    if alpha == 0 {
        return;
    }
    for px in pixels {
        if px[3] == 255 {
            blend_opaque_pix(px, c, alpha);
        } else {
            blend_pix(px, c, alpha);
        }
    }
}

/// `blend_pix` over an opaque pixel: the divisor is 65280 + alpha.
#[inline]
fn blend_opaque_pix(px: &mut [u8; 4], c: [u8; 4], alpha: u32) {
    let d = 65280 + alpha;
    let k = 65280 - 255 * alpha;
    for i in 0..3 {
        px[i] = ((u32::from(c[i]) * 256 * alpha + u32::from(px[i]) * k) / d) as u8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Coverage (0..=255) per pixel of a w x h canvas, rows [r0, r1) rasterized.
    fn coverage(polys: &[Vec<[f32; 2]>], w: usize, h: usize, r0: i32, r1: i32) -> Vec<u32> {
        let mut ras = Rasterizer::default();
        ras.reset(r0, r1);
        for p in polys {
            ras.add_polygon(p);
        }
        let mut out = vec![0_u32; w * h];
        let mut last = (i32::MIN, i32::MIN);
        ras.sweep(|y, x0, x1, a| {
            assert!((y, x0) > last, "spans out of order");
            last = (y, x1 - 1);
            assert!((r0..r1).contains(&y), "row {y} outside the band");
            for x in x0..x1 {
                out[y as usize * w + x as usize] = a;
            }
        });
        out
    }

    /// The integral of the winding number over pixel (px, py), exact in f64.
    ///
    /// w(x, y) is the sum over edges crossing height y of +-1 for edges right of x,
    /// so the integral is the sum over edges of +-the integral of clamp(x_e(y) - px, 0, 1).
    fn winding_integral(polys: &[Vec<[f32; 2]>], px: f64, py: f64) -> f64 {
        let mut total = 0.0;
        for poly in polys {
            for i in 0..poly.len() {
                let a = poly[i].map(f64::from);
                let b = poly[(i + 1) % poly.len()].map(f64::from);
                if a[1] == b[1] {
                    continue;
                }
                let sign = if b[1] > a[1] { 1.0 } else { -1.0 };
                let (lo, hi) = if a[1] < b[1] { (a, b) } else { (b, a) };
                let (y0, y1) = (lo[1].max(py), hi[1].min(py + 1.0));
                if y0 >= y1 {
                    continue;
                }
                let xe = |y: f64| lo[0] + (y - lo[1]) * (hi[0] - lo[0]) / (hi[1] - lo[1]);
                let f = |y: f64| (xe(y) - px).clamp(0.0, 1.0);
                // Split at the y where x_e(y) - px crosses 0 or 1: f is linear between.
                let mut ys = vec![y0, y1];
                if hi[0] != lo[0] {
                    for t in [px, px + 1.0] {
                        let y = lo[1] + (t - lo[0]) * (hi[1] - lo[1]) / (hi[0] - lo[0]);
                        if y > y0 && y < y1 {
                            ys.push(y);
                        }
                    }
                }
                ys.sort_by(f64::total_cmp);
                for s in ys.windows(2) {
                    total += sign * (s[1] - s[0]) * (f(s[0]) + f(s[1])) / 2.0;
                }
            }
        }
        total
    }

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0 >> 33
        }

        /// A coordinate in [0, max] on the 1/256 grid; sometimes a whole or half pixel.
        fn coord(&mut self, max: u64) -> f32 {
            let v = self.next() % (max * 256 + 1);
            let v = match self.next() % 5 {
                0 => v & !255,
                1 => v & !127,
                _ => v,
            };
            v as f32 / 256.0
        }
    }

    fn check_against_reference(polys: &[Vec<[f32; 2]>], w: usize, h: usize, tolerance: u32) {
        let got = coverage(polys, w, h, 0, h as i32);
        for py in 0..h {
            for px in 0..w {
                let exact = winding_integral(polys, px as f64, py as f64).abs();
                let want = ((exact * 256.0).floor() as u32).min(255);
                let g = got[py * w + px];
                assert!(
                    g.abs_diff(want) <= tolerance,
                    "pixel ({px}, {py}): {g} vs exact {want} ({exact}); polygons {polys:?}"
                );
            }
        }
    }

    #[test]
    fn whole_and_half_pixels_are_exact() {
        // A rectangle on pixel borders, one on half pixels, a 1/256 px sliver.
        let rect =
            |x0: f32, y0: f32, x1: f32, y1: f32| vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
        check_against_reference(&[rect(1.0, 1.0, 5.0, 4.0)], 8, 6, 0);
        check_against_reference(&[rect(0.5, 1.5, 4.5, 3.5)], 8, 6, 0);
        check_against_reference(&[rect(2.0, 0.0, 2.0 + 1.0 / 256.0, 6.0)], 8, 6, 0);
        let got = coverage(&[rect(0.5, 1.5, 4.5, 3.5)], 8, 6, 0, 6);
        assert_eq!(got[8 + 1], 128); // 0.5 coverage: area 0.5 * 256.
        assert_eq!(got[8 * 2], 128);
        assert_eq!(got[8 + 4], 64); // Corner: a quarter.
        assert_eq!(got[8 * 2 + 2], 255);
    }

    #[test]
    fn windings_overlap_and_cancel() {
        let cw = vec![[1.0, 1.0], [5.0, 1.0], [5.0, 5.0], [1.0, 5.0]];
        let ccw: Vec<[f32; 2]> = cw.iter().rev().copied().collect();
        // Same winding twice: still full (clamped). Opposite windings: a hole.
        assert_eq!(
            coverage(&[cw.clone(), cw.clone()], 6, 6, 0, 6)[6 * 2 + 2],
            255
        );
        assert_eq!(
            coverage(&[cw.clone(), ccw.clone()], 6, 6, 0, 6)[6 * 2 + 2],
            0
        );
        assert_eq!(coverage(&[ccw], 6, 6, 0, 6)[6 * 2 + 2], 255);
    }

    #[test]
    fn random_polygons_match_the_exact_area() {
        let mut rng = Lcg(7);
        let (w, h) = (12_usize, 10_usize);
        for _ in 0..400 {
            let n_polys = 1 + rng.next() % 3;
            let polys: Vec<Vec<[f32; 2]>> = (0..n_polys)
                .map(|_| {
                    let n = 3 + rng.next() % 6;
                    (0..n)
                        .map(|_| [rng.coord(w as u64), rng.coord(h as u64)])
                        .collect()
                })
                .collect();
            // Agg rounds each row crossing down to the 1/256 grid: a pixel can
            // be off by about 1/256 px of width per edge through it.
            check_against_reference(&polys, w, h, 3);
        }
    }

    /// The spans of `Rasterizer::sweep`, computed from the cells summed in ordered maps.
    fn reference_spans(cells: &[Cell]) -> Vec<(i32, i32, i32, u32)> {
        let mut rows = std::collections::BTreeMap::<i32, std::collections::BTreeMap<_, _>>::new();
        for c in cells {
            let sum = rows
                .entry(c.y)
                .or_default()
                .entry(c.x)
                .or_insert((0_i32, 0_i32));
            sum.0 += c.cover;
            sum.1 += c.area;
        }
        let mut spans = Vec::new();
        for (y, row) in rows {
            let cells: Vec<_> = row.into_iter().collect();
            let mut cover = 0;
            for (i, &(x, (c, area))) in cells.iter().enumerate() {
                cover += c;
                let mut start = x;
                if area != 0 {
                    spans.push((y, x, x + 1, alpha((cover << (SHIFT + 1)) - area)));
                    start += 1;
                }
                if let Some(&(next, _)) = cells.get(i + 1)
                    && next > start
                {
                    spans.push((y, start, next, alpha(cover << (SHIFT + 1))));
                }
            }
        }
        spans.retain(|s| s.3 != 0);
        spans
    }

    #[test]
    fn sorted_and_column_rows_give_the_same_spans() {
        let mut rng = Lcg(11);
        let mut cells = Rasterizer::default();
        // Few and many cells per row, columns left of 0, and rows too wide
        // for `Columns`; the same rasterizer for all, as in a render.
        for (polygons, width, shift) in [
            (1, 40, 0.0),
            (30, 60, -20.0),
            (300, 700, 0.0),
            (30, 40_000, 0.0),
            (60, 50, 0.0),
        ] {
            for _ in 0..20 {
                cells.reset(2, 18);
                for _ in 0..polygons {
                    let n = 3 + rng.next() % 4;
                    let polygon: Vec<[f32; 2]> = (0..n)
                        .map(|_| [rng.coord(width) + shift, rng.coord(20)])
                        .collect();
                    cells.add_polygon(&polygon);
                }
                cells.flush();
                cells.cur = Cell::default();
                let want = reference_spans(&cells.cells);
                let mut got = Vec::new();
                cells.sweep(|y, x0, x1, a| got.push((y, x0, x1, a)));
                assert_eq!(got, want, "{polygons} polygons, {width} px");
            }
        }
    }

    #[test]
    fn slivers_and_steep_edges() {
        let mut rng = Lcg(99);
        for _ in 0..200 {
            let x = rng.coord(8);
            let y = rng.coord(8);
            let d = (1 + rng.next() % 4) as f32 / 256.0;
            // A thin, long, slanted quad and a near-vertical triangle.
            let polys = vec![
                vec![
                    [x, 0.0],
                    [x + d, 0.0],
                    [10.0 - x + d, 10.0],
                    [10.0 - x, 10.0],
                ],
                vec![[y, 0.5], [y + d, 9.5], [y, 9.75]],
            ];
            check_against_reference(&polys, 12, 10, 3);
        }
    }

    #[test]
    fn bands_see_the_cells_of_their_rows() {
        let mut rng = Lcg(3);
        let (w, h) = (16_usize, 24_usize);
        for _ in 0..100 {
            let polys: Vec<Vec<[f32; 2]>> = (0..2)
                .map(|_| {
                    (0..5)
                        .map(|_| [rng.coord(w as u64), rng.coord(h as u64)])
                        .collect()
                })
                .collect();
            let whole = coverage(&polys, w, h, 0, h as i32);
            let mut banded = vec![0_u32; w * h];
            for (r0, r1) in [(0, 5), (5, 6), (6, 13), (13, 24)] {
                let part = coverage(&polys, w, h, r0, r1);
                let rows = r0 as usize * w..r1 as usize * w;
                banded[rows.clone()].copy_from_slice(&part[rows]);
            }
            assert_eq!(whole, banded);
        }
    }

    #[test]
    fn multiply_rounds_like_agg() {
        assert_eq!(multiply(255, 255), 255);
        assert_eq!(multiply(255, 7), 7);
        assert_eq!(multiply(128, 128), 64); // 16384 / 255 = 64.25
        assert_eq!(multiply(204, 128), 102); // 26112 / 255 = 102.4
        for a in 0..=255 {
            assert_eq!(multiply(a, 255), a);
            assert_eq!(multiply(a, 0), 0);
        }
    }

    #[test]
    fn blend_over_opaque_matches_the_general_formula() {
        for alpha in 1..255 {
            for p in [0_u8, 1, 77, 200, 255] {
                let c = [3, 140, 255, 0];
                let mut a = [p, p, p, 255];
                let mut b = a;
                blend_pix(&mut a, c, alpha);
                blend_opaque_pix(&mut b, c, alpha);
                assert_eq!(a, b);
                assert_eq!(a[0], crate::render::blend_opaque(p, 3, alpha as u8));
            }
        }
        // Over a transparent pixel the color comes through unchanged.
        let mut px = [0, 0, 0, 0];
        blend_pix(&mut px, [10, 20, 30, 0], 100);
        assert_eq!(px, [10, 20, 30, 100]);
    }
}
