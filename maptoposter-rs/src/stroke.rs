//! Agg's stroker (`conv_stroke`: `vcgen_stroke` and `math_stroke`), in f64,
//! for straight segments. matplotlib sets width, cap, join and
//! `miter_limit = width` (pixels), and maps "miter" to `miter_join_revert`;
//! inner joins are Agg's default `inner_miter` with `inner_miter_limit = 1.01`; `approximation_scale = 1`.
//!
//! The arithmetic is that of matplotlib's build for the target (`arith`):
//! where its compiler fuses multiply-adds, `a * b - c * d` is
//! `fma(a, b, -(c * d))` (GCC: `fma(-c, d, a * b)` in the numerator of
//! `calc_intersection`), `sqrt(dx * dx + dy * dy)` is
//! `sqrt(fma(dx, dx, dy * dy))` and `p + r * d` is `fma(r, d, p)`. The miter
//! point of a nearly straight join is ill-conditioned, so one rounding can
//! move it to the next 1/256 px.
//!
//! Not reproduced: curves (CURVE3/CURVE4 are fed as their end points; no
//! poster stroke has curves), dashes and `shorten`.

use crate::arith::{BUILD, Build, distance, mul_add, mul_sub_mul, mul_sub_mul_second};
use crate::geom::ShapeBuilder;
use crate::scene::{CLOSEPOLY, MOVETO};

/// Agg's `vertex_dist_epsilon`.
const VERTEX_DIST_EPSILON: f64 = 1e-14;
/// Agg's `intersection_epsilon`.
const INTERSECTION_EPSILON: f64 = 1e-30;
const INNER_MITER_LIMIT: f64 = 1.01;
const APPROX_SCALE: f64 = 1.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Join {
    Round,
    Bevel,
    /// `miter_join_revert`: a bevel past the miter limit (matplotlib's "miter", and inner joins).
    MiterRevert,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cap {
    Butt,
    Square,
    Round,
}

/// A vertex and its distance to the next vertex of the subpath.
#[derive(Clone, Copy, Debug)]
struct VertexDist {
    x: f64,
    y: f64,
    dist: f64,
}

impl VertexDist {
    /// Agg's `vertex_dist::operator()`: set the distance to `next`; false if they coincide.
    fn measure(&mut self, next: &Self) -> bool {
        self.dist = distance(next.x - self.x, next.y - self.y);
        let far = self.dist > VERTEX_DIST_EPSILON;
        if !far {
            self.dist = 1.0 / VERTEX_DIST_EPSILON;
        }
        far
    }
}

/// Stroke style in pixels (FORMAT.md cap and join codes).
pub struct Stroker {
    /// Half the width (`m_width`), `width_abs` and `width_eps`.
    w: f64,
    w_abs: f64,
    w_eps: f64,
    w_sign: f64,
    cap: Cap,
    join: Join,
    miter_limit: f64,
    src: Vec<VertexDist>,
    out: Vec<[f64; 2]>,
}

/// Agg's `cross_product`.
fn cross(x1: f64, y1: f64, x2: f64, y2: f64, x: f64, y: f64) -> f64 {
    mul_sub_mul(x - x2, y2 - y1, x2 - x1, y - y2)
}

/// Agg's `calc_intersection` of lines a-b and c-d.
fn intersection(
    [ax, ay]: [f64; 2],
    [bx, by]: [f64; 2],
    [cx, cy]: [f64; 2],
    [dx, dy]: [f64; 2],
) -> Option<(f64, f64)> {
    // GCC fuses the second product of the numerator, clang the first.
    let num = if BUILD == Build::Gcc {
        mul_sub_mul_second(ay - cy, dx - cx, ax - cx, dy - cy)
    } else {
        mul_sub_mul(ay - cy, dx - cx, ax - cx, dy - cy)
    };
    let den = mul_sub_mul(bx - ax, dy - cy, dx - cx, by - ay);
    if den.abs() < INTERSECTION_EPSILON {
        return None;
    }
    let r = num / den;
    Some((mul_add(r, bx - ax, ax), mul_add(r, by - ay, ay)))
}

impl Stroker {
    /// `width` in pixels, `cap` 0 butt / 1 round / 2 square, `join` 0 miter / 1 round / 2 bevel.
    #[must_use]
    pub fn new(width: f64, cap: u8, join: u8) -> Self {
        let w = width * 0.5;
        Self {
            w,
            w_abs: w.abs(),
            w_eps: w / 1024.0,
            w_sign: if w < 0.0 { -1.0 } else { 1.0 },
            cap: match cap {
                1 => Cap::Round,
                2 => Cap::Square,
                _ => Cap::Butt,
            },
            // matplotlib's converter maps "miter" to Agg's miter_join_revert.
            join: match join {
                0 => Join::MiterRevert,
                2 => Join::Bevel,
                _ => Join::Round,
            },
            miter_limit: width,
            src: Vec::new(),
            out: Vec::new(),
        }
    }

    /// Stroke vertices `range` of a path (`xy(i)`, `codes`) into `b`, as Agg's `conv_stroke` does.
    pub fn stroke(
        &mut self,
        xy: impl Fn(usize) -> (f64, f64),
        codes: &[u8],
        range: std::ops::Range<usize>,
        b: &mut ShapeBuilder,
    ) {
        // conv_adaptor_vcgen: a subpath starts at a MOVETO, or at the last
        // MOVETO's point after a CLOSEPOLY.
        let mut start: Option<(f64, f64)> = None;
        let mut closed = false;
        self.src.clear();
        for i in range {
            let code = codes[i];
            if code == MOVETO {
                self.emit(closed, b);
                closed = false;
                start = Some(xy(i));
                self.src.clear();
                self.add(xy(i));
            } else if code == CLOSEPOLY {
                closed = true;
                self.emit(closed, b);
                closed = false;
                self.src.clear();
                if let Some(p) = start {
                    self.add(p);
                }
            } else {
                if self.src.is_empty()
                    && let Some(p) = start
                {
                    self.add(p);
                }
                self.add(xy(i));
            }
        }
        self.emit(closed, b);
        self.src.clear();
    }

    /// Agg's `vertex_sequence::add`.
    fn add(&mut self, (x, y): (f64, f64)) {
        let n = self.src.len();
        if n > 1 {
            let last = self.src[n - 1];
            if !self.src[n - 2].measure(&last) {
                self.src.pop();
            }
        }
        self.src.push(VertexDist { x, y, dist: 0.0 });
    }

    /// Agg's `vertex_sequence::close`.
    fn close_sequence(&mut self, closed: bool) {
        while self.src.len() > 1 {
            let n = self.src.len();
            let last = self.src[n - 1];
            if self.src[n - 2].measure(&last) {
                break;
            }
            self.src.pop();
            if let Some(l) = self.src.last_mut() {
                *l = last;
            }
        }
        if closed {
            while self.src.len() > 1 {
                let first = self.src[0];
                let n = self.src.len();
                if self.src[n - 1].measure(&first) {
                    break;
                }
                self.src.pop();
            }
        }
    }

    /// Generate the outline of the collected subpath (vcgen_stroke).
    fn emit(&mut self, closed: bool, b: &mut ShapeBuilder) {
        if self.src.is_empty() {
            return;
        }
        self.close_sequence(closed);
        let closed = closed && self.src.len() >= 3;
        let n = self.src.len();
        if n < 2 + usize::from(closed) {
            return;
        }
        let src = std::mem::take(&mut self.src);
        let curr = |i: usize| src[i];
        let prev = |i: usize| src[(i + n - 1) % n];
        let next = |i: usize| src[(i + 1) % n];
        let mut first = true;
        let push = |out: &[[f64; 2]], b: &mut ShapeBuilder, first: &mut bool| {
            for p in out {
                if *first {
                    b.move_to(p[0], p[1]);
                    *first = false;
                } else {
                    b.line_to(p[0], p[1]);
                }
            }
        };
        if closed {
            for i in 0..n {
                self.calc_join(prev(i), curr(i), next(i), prev(i).dist, curr(i).dist);
                push(&self.out, b, &mut first);
            }
            b.close();
            first = true;
            for i in (0..n).rev() {
                self.calc_join(next(i), curr(i), prev(i), curr(i).dist, prev(i).dist);
                push(&self.out, b, &mut first);
            }
            b.close();
        } else {
            self.calc_cap(src[0], src[1], src[0].dist);
            push(&self.out, b, &mut first);
            for i in 1..n - 1 {
                self.calc_join(prev(i), curr(i), next(i), prev(i).dist, curr(i).dist);
                push(&self.out, b, &mut first);
            }
            self.calc_cap(src[n - 1], src[n - 2], src[n - 2].dist);
            push(&self.out, b, &mut first);
            for i in (1..n - 1).rev() {
                self.calc_join(next(i), curr(i), prev(i), curr(i).dist, prev(i).dist);
                push(&self.out, b, &mut first);
            }
            b.close();
        }
        self.src = src;
    }

    fn calc_cap(&mut self, v0: VertexDist, v1: VertexDist, len: f64) {
        self.out.clear();
        let dx1 = (v1.y - v0.y) / len * self.w;
        let dy1 = (v1.x - v0.x) / len * self.w;
        if self.cap == Cap::Round {
            let mut da = (self.w_abs / (self.w_abs + 0.125 / APPROX_SCALE)).acos() * 2.0;
            let n = (std::f64::consts::PI / da) as i32;
            da = std::f64::consts::PI / f64::from(n + 1);
            self.out.push([v0.x - dx1, v0.y + dy1]);
            if self.w_sign > 0.0 {
                let mut a1 = dy1.atan2(-dx1) + da;
                for _ in 0..n {
                    self.out.push([
                        mul_add(a1.cos(), self.w, v0.x),
                        mul_add(a1.sin(), self.w, v0.y),
                    ]);
                    a1 += da;
                }
            } else {
                let mut a1 = (-dy1).atan2(dx1) - da;
                for _ in 0..n {
                    self.out.push([
                        mul_add(a1.cos(), self.w, v0.x),
                        mul_add(a1.sin(), self.w, v0.y),
                    ]);
                    a1 -= da;
                }
            }
            self.out.push([v0.x + dx1, v0.y - dy1]);
        } else {
            let (dx2, dy2) = if self.cap == Cap::Square {
                (dy1 * self.w_sign, dx1 * self.w_sign)
            } else {
                (0.0, 0.0)
            };
            self.out.push([v0.x - dx1 - dx2, v0.y + dy1 - dy2]);
            self.out.push([v0.x + dx1 - dx2, v0.y - dy1 - dy2]);
        }
    }

    fn calc_arc(&mut self, x: f64, y: f64, dx1: f64, dy1: f64, dx2: f64, dy2: f64) {
        let mut a1 = (dy1 * self.w_sign).atan2(dx1 * self.w_sign);
        let mut a2 = (dy2 * self.w_sign).atan2(dx2 * self.w_sign);
        let mut da = (self.w_abs / (self.w_abs + 0.125 / APPROX_SCALE)).acos() * 2.0;
        self.out.push([x + dx1, y + dy1]);
        if self.w_sign > 0.0 {
            if a1 > a2 {
                a2 += 2.0 * std::f64::consts::PI;
            }
            let n = ((a2 - a1) / da) as i32;
            da = (a2 - a1) / f64::from(n + 1);
            a1 += da;
            for _ in 0..n {
                self.out
                    .push([mul_add(a1.cos(), self.w, x), mul_add(a1.sin(), self.w, y)]);
                a1 += da;
            }
        } else {
            if a1 < a2 {
                a2 -= 2.0 * std::f64::consts::PI;
            }
            let n = ((a1 - a2) / da) as i32;
            da = (a1 - a2) / f64::from(n + 1);
            a1 -= da;
            for _ in 0..n {
                self.out
                    .push([mul_add(a1.cos(), self.w, x), mul_add(a1.sin(), self.w, y)]);
                a1 -= da;
            }
        }
        self.out.push([x + dx2, y + dy2]);
    }

    /// Agg's `calc_miter` with `miter_join_revert` at v1 of [v0, v1, v2],
    /// offsets [dx1, dy1, dx2, dy2]: the miter point, or a bevel past the limit.
    fn calc_miter(
        &mut self,
        [v0, v1, v2]: [VertexDist; 3],
        [dx1, dy1, dx2, dy2]: [f64; 4],
        mlimit: f64,
    ) {
        let lim = self.w_abs * mlimit;
        if let Some((xi, yi)) = intersection(
            [v0.x + dx1, v0.y - dy1],
            [v1.x + dx1, v1.y - dy1],
            [v1.x + dx2, v1.y - dy2],
            [v2.x + dx2, v2.y - dy2],
        ) {
            if distance(xi - v1.x, yi - v1.y) <= lim {
                self.out.push([xi, yi]);
                return;
            }
        } else {
            // The three points are on one line: if the segments continue each other, one point.
            let (x2, y2) = (v1.x + dx1, v1.y - dy1);
            if (cross(v0.x, v0.y, v1.x, v1.y, x2, y2) < 0.0)
                == (cross(v1.x, v1.y, v2.x, v2.y, x2, y2) < 0.0)
            {
                self.out.push([x2, y2]);
                return;
            }
        }
        self.out.push([v1.x + dx1, v1.y - dy1]);
        self.out.push([v1.x + dx2, v1.y - dy2]);
    }

    fn calc_join(&mut self, v0: VertexDist, v1: VertexDist, v2: VertexDist, len1: f64, len2: f64) {
        let dx1 = self.w * (v1.y - v0.y) / len1;
        let dy1 = self.w * (v1.x - v0.x) / len1;
        let dx2 = self.w * (v2.y - v1.y) / len2;
        let dy2 = self.w * (v2.x - v1.x) / len2;
        self.out.clear();
        let cp = cross(v0.x, v0.y, v1.x, v1.y, v2.x, v2.y);
        if (cp > VERTEX_DIST_EPSILON && self.w > 0.0) || (cp < -VERTEX_DIST_EPSILON && self.w < 0.0)
        {
            // Inner join: inner_miter.
            let limit = (len1.min(len2) / self.w_abs).max(INNER_MITER_LIMIT);
            self.calc_miter([v0, v1, v2], [dx1, dy1, dx2, dy2], limit);
            return;
        }
        // Outer join.
        let (dx, dy) = ((dx1 + dx2) / 2.0, (dy1 + dy2) / 2.0);
        let dbevel = distance(dx, dy);
        if matches!(self.join, Join::Round | Join::Bevel)
            && APPROX_SCALE * (self.w_abs - dbevel) < self.w_eps
        {
            if let Some((x, y)) = intersection(
                [v0.x + dx1, v0.y - dy1],
                [v1.x + dx1, v1.y - dy1],
                [v1.x + dx2, v1.y - dy2],
                [v2.x + dx2, v2.y - dy2],
            ) {
                self.out.push([x, y]);
            } else {
                self.out.push([v1.x + dx1, v1.y - dy1]);
            }
            return;
        }
        match self.join {
            Join::MiterRevert => {
                self.calc_miter([v0, v1, v2], [dx1, dy1, dx2, dy2], self.miter_limit);
            }
            Join::Round => self.calc_arc(v1.x, v1.y, dx1, -dy1, dx2, -dy2),
            Join::Bevel => {
                self.out.push([v1.x + dx1, v1.y - dy1]);
                self.out.push([v1.x + dx2, v1.y - dy2]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::{Raster, Shape};
    use crate::scene::LINETO;

    fn stroke(pts: &[(f64, f64)], codes: &[u8], width: f64, cap: u8, join: u8) -> Option<Shape> {
        let mut b = ShapeBuilder::new([0; 4], true, [-100.0, -100.0, 100.0, 100.0], Raster::Agg);
        Stroker::new(width, cap, join).stroke(|i| pts[i], codes, 0..codes.len(), &mut b);
        b.finish()
    }

    fn contour(s: &Shape, i: usize) -> Vec<[f32; 2]> {
        let c = s.contours[i];
        s.points[c.start as usize..c.end as usize].to_vec()
    }

    #[test]
    fn butt_and_square_caps() {
        let line = [(0.0, 0.0), (10.0, 0.0)];
        let s = stroke(&line, &[MOVETO, LINETO], 2.0, 0, 1).unwrap();
        assert_eq!(s.contours.len(), 1);
        assert_eq!(
            contour(&s, 0),
            vec![[0.0, 1.0], [0.0, -1.0], [10.0, -1.0], [10.0, 1.0]]
        );
        let s = stroke(&line, &[MOVETO, LINETO], 2.0, 2, 1).unwrap();
        assert_eq!(
            contour(&s, 0),
            vec![[-1.0, 1.0], [-1.0, -1.0], [11.0, -1.0], [11.0, 1.0]]
        );
    }

    #[test]
    fn round_join_points_lie_on_the_circle() {
        let pts = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)];
        let s = stroke(&pts, &[MOVETO, LINETO, LINETO], 8.0, 0, 1).unwrap();
        let pts = contour(&s, 0);
        // Outer join of the turn at (10, 0): an arc of radius 4 around it.
        let on_arc = pts
            .iter()
            .filter(|p| {
                let d = (f64::from(p[0]) - 10.0).hypot(f64::from(p[1]));
                (d - 4.0).abs() < 0.01 && p[0] > 10.0 && p[1] < 0.0
            })
            .count();
        assert!(on_arc >= 2, "{pts:?}");
    }

    #[test]
    fn miter_reverts_to_bevel_past_the_limit() {
        // A hairpin: the miter point is far away, so miter_join_revert bevels.
        let pts = [(0.0, 0.0), (10.0, 0.0), (0.0, 0.5)];
        let s = stroke(&pts, &[MOVETO, LINETO, LINETO], 2.0, 0, 0).unwrap();
        let max_x = s.points.iter().map(|p| p[0]).fold(f32::MIN, f32::max);
        assert!(max_x < 11.5, "{max_x}");
    }

    /// The subpath `pts` with Agg's distances to the next vertex.
    fn measured(pts: &[(f64, f64)]) -> Vec<VertexDist> {
        let mut v: Vec<VertexDist> = pts
            .iter()
            .map(|&(x, y)| VertexDist { x, y, dist: 0.0 })
            .collect();
        for i in 0..v.len() - 1 {
            let next = v[i + 1];
            assert!(v[i].measure(&next));
        }
        v
    }

    // Expected vertices: Agg's math_stroke as matplotlib's build for the
    // target computes it (`arith::BUILD`, from the disassembly of each wheel).

    /// The expected value for matplotlib's build on this target.
    fn agg<T>(clang: T, gcc: T, unfused: T) -> T {
        match crate::arith::BUILD {
            crate::arith::Build::Clang => clang,
            crate::arith::Build::Gcc => gcc,
            crate::arith::Build::Unfused => unfused,
        }
    }

    #[test]
    fn near_straight_joins_are_agg_bit_for_bit() {
        // A Mumbai road vertex. The inner join is a miter point; the outer
        // round or bevel join is the near-collinear shortcut (one point).
        let v = measured(&[
            (544.6875, 1147.2342427587137),
            (542.1877233514388, 1144.6875),
            (535.3125, 1137.6831041094847),
        ]);
        let inner = agg(
            [541.8125880934019, 1145.0488377954835],
            [541.8125849023473, 1145.0488345444749],
            [541.8125771426247, 1145.0488266389616],
        );
        let outer = agg(
            [542.5628793119596, 1144.3261832959613],
            [542.5628395238737, 1144.326142760332],
            [542.5628491947402, 1144.326152612896],
        );
        for join in 0..3 {
            let mut s = Stroker::new(1.0416666666666667, 0, join);
            s.calc_join(v[0], v[1], v[2], v[0].dist, v[1].dist);
            assert_eq!(s.out, vec![inner], "join {join}");
            s.calc_join(v[2], v[1], v[0], v[1].dist, v[0].dist);
            assert_eq!(s.out, vec![outer], "join {join}");
        }
    }

    #[test]
    fn round_join_and_round_cap_are_agg_bit_for_bit() {
        let v = measured(&[(0.3, 0.7), (10.123, 1.9), (13.37, 9.81)]);
        let mut s = Stroker::new(3.3, 1, 1);
        s.calc_join(v[0], v[1], v[2], v[0].dist, v[1].dist);
        assert_eq!(
            s.out,
            vec![
                [10.323080316694858, 0.2621758742553326],
                [
                    11.123419838621077,
                    agg(0.5878795228739945, 0.5878795228739945, 0.5878795228739944)
                ],
                [11.649401351510734, 1.2734228586149987],
            ]
        );
        s.calc_cap(v[0], v[1], v[0].dist);
        assert_eq!(
            s.out,
            vec![
                [0.0999196833051409, 2.3378241257446675],
                [
                    agg(
                        -0.8245572434075915,
                        -0.8245572434075915,
                        -0.8245572434075914
                    ),
                    1.9074232920974807
                ],
                [-1.3194915254335122, 1.0158277996773488],
                [
                    -1.195835089236246,
                    agg(
                        0.0035968223725627068,
                        0.0035968223725627068,
                        0.003596822372562758
                    )
                ],
                [-0.5008204905154658, -0.7426318109519727],
                [0.5000803166948591, -0.9378241257446673],
            ]
        );
    }

    #[test]
    fn closed_subpaths_give_two_contours_and_degenerate_ones_none() {
        let sq = [
            (0.0, 0.0),
            (10.0, 0.0),
            (10.0, 10.0),
            (0.0, 10.0),
            (0.0, 0.0),
        ];
        let s = stroke(&sq, &[MOVETO, LINETO, LINETO, LINETO, CLOSEPOLY], 2.0, 0, 2).unwrap();
        assert_eq!(s.contours.len(), 2);
        // A single point, and two equal points: no outline.
        assert!(stroke(&[(1.0, 1.0)], &[MOVETO], 2.0, 1, 1).is_none());
        assert!(stroke(&[(1.0, 1.0), (1.0, 1.0)], &[MOVETO, LINETO], 2.0, 1, 1).is_none());
    }
}
