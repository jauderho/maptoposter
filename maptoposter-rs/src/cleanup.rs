//! matplotlib's path cleanup before Agg rasterizes a path (`_path.h`
//! `cleanup_path`, `path_converters.h`), for paths of MOVETO, LINETO and
//! CLOSEPOLY codes. The stages, in matplotlib's order:
//!
//! 1. Transform (Agg `trans_affine`): `x' = x a + y c + e`,
//!    `y' = x b + y d + f`, with `x a + y c` fused to `fma(x, a, y c)` where
//!    matplotlib's build fuses (`arith`; the macOS arm64 wheel: of the three
//!    evaluation orders only this one matches `Path.cleaned` bit for bit on
//!    sheared transforms there). Without shear (`b = c = 0`, every poster)
//!    all orders give the same bits.
//!    CLOSEPOLY vertices are not transformed (Agg's `conv_transform`
//!    transforms vertex commands only).
//! 2. NaN removal (`PathNanRemover`), with the codes algorithm for a path that
//!    has codes and the fast algorithm for one without (a Path whose codes
//!    are None, as a LineCollection makes).
//! 3. Clip to the canvas grown by 1 px (`PathClipper`, Liang-Barsky
//!    `agg::clip_line_segment`), for paths drawn without a fill.
//! 4. Snap (`PathSnapper`): auto snaps a path of at most 1024 source
//!    vertices whose LINETO segments are all horizontal or vertical (within
//!    1e-4 px); a snapped vertex becomes `floor(v + 0.5) + s`, with `s` 0.5
//!    for an odd rounded stroke width, else 0.
//!
//! No simplification (matplotlib does not simplify `draw_path_collection`).
//! The rules were checked against `Path.cleaned` with random paths
//! (`tests/fixtures/cleanup_cases.json`: macOS arm64 results, the same on
//! Linux aarch64, plus the Linux x86_64 results of the sheared cases where
//! these differ) and against recorded poster scenes.

use thiserror::Error;

use crate::arith::mul_add;
use crate::scene::{CLOSEPOLY, LINETO, MOVETO};

/// Snapping of a path (matplotlib `gc.get_snap()`: None, True, False).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Snap {
    Auto,
    On,
    Off,
}

/// The largest source path that auto snapping considers (vertices).
pub const SNAP_AUTO_MAX_VERTICES: usize = 1024;

/// How a path is cleaned.
#[derive(Clone, Copy, Debug)]
pub struct Cleanup {
    /// matplotlib affine `[a, b, c, d, e, f]` to canvas pixels (y down).
    pub affine: [f64; 6],
    /// The path has codes (NaN removal algorithm).
    pub has_codes: bool,
    /// Canvas width and height for the clip; None: no clip.
    pub clip: Option<[f64; 2]>,
    pub snap: Snap,
    /// Stroke width in pixels (only its rounded parity matters, for snapping).
    pub stroke_width: f64,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum CleanupError {
    #[error("path code {0} is not supported (MOVETO, LINETO, CLOSEPOLY only)")]
    Code(u8),
    #[error("{vertices} vertices but {codes} codes")]
    Length { vertices: usize, codes: usize },
    #[error("{0} coordinates: not x, y pairs")]
    OddCoordinates(usize),
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct V {
    code: u8,
    x: f64,
    y: f64,
}

fn finite(x: f64, y: f64) -> bool {
    x.is_finite() && y.is_finite()
}

impl Cleanup {
    /// Clean the path `xy` (x0, y0, x1, y1, ...) with `codes` (None: MOVETO
    /// then LINETOs) and append the result to `out_xy` and `out_codes`.
    pub fn run(
        &self,
        xy: &[f64],
        codes: Option<&[u8]>,
        out_xy: &mut Vec<f64>,
        out_codes: &mut Vec<u8>,
    ) -> Result<(), CleanupError> {
        if !xy.len().is_multiple_of(2) {
            return Err(CleanupError::OddCoordinates(xy.len()));
        }
        let n = xy.len() / 2;
        if let Some(c) = codes {
            if c.len() != n {
                return Err(CleanupError::Length {
                    vertices: n,
                    codes: c.len(),
                });
            }
            if let Some(&bad) = c
                .iter()
                .find(|&&c| !matches!(c, MOVETO | LINETO | CLOSEPOLY))
            {
                return Err(CleanupError::Code(bad));
            }
        }
        let [a, b, c, d, e, f] = self.affine;
        let source = (0..n).map(|i| {
            let code = codes.map_or(if i == 0 { MOVETO } else { LINETO }, |cs| cs[i]);
            let (x, y) = (xy[2 * i], xy[2 * i + 1]);
            if code == CLOSEPOLY {
                V { code, x, y }
            } else {
                V {
                    code,
                    x: mul_add(x, a, y * c) + e,
                    y: mul_add(x, b, y * d) + f,
                }
            }
        });
        let mut path = Vec::with_capacity(n + n / 8);
        if self.has_codes {
            remove_nans_codes(source, &mut path);
        } else {
            remove_nans_fast(source, &mut path);
        }
        if let Some([w, h]) = self.clip {
            let mut clipped = Vec::with_capacity(path.len());
            clip(&path, [-1.0, -1.0, w + 1.0, h + 1.0], &mut clipped);
            path = clipped;
        }
        let snap = match self.snap {
            Snap::On => true,
            Snap::Off => false,
            Snap::Auto => n <= SNAP_AUTO_MAX_VERTICES && only_axis_lines(&path),
        };
        // mpl_round_to_int: (int)(v + 0.5) for v >= 0.
        let odd = (self.stroke_width + 0.5) as i64 % 2 == 1;
        let offset = if odd { 0.5 } else { 0.0 };
        out_xy.reserve(path.len() * 2);
        out_codes.reserve(path.len());
        for v in path {
            let (x, y) = if snap && v.code != CLOSEPOLY {
                ((v.x + 0.5).floor() + offset, (v.y + 0.5).floor() + offset)
            } else {
                (v.x, v.y)
            };
            out_xy.extend_from_slice(&[x, y]);
            out_codes.push(v.code);
        }
        Ok(())
    }
}

/// `PathNanRemover` for a path with codes: a segment with a NaN vertex is
/// dropped and the next one starts with a MOVETO; CLOSEPOLY after a break
/// becomes a LINETO to the subpath start (if the last segment is valid).
fn remove_nans_codes(mut src: impl Iterator<Item = V>, out: &mut Vec<V>) {
    let mut valid_segment_exists = false;
    let mut last_valid = false;
    let mut was_broken = false;
    let (mut init_x, mut init_y) = (f64::NAN, f64::NAN);
    // At most two vertices are queued (MOVETO and the vertex) for lines.
    let mut queue: Vec<V> = Vec::with_capacity(2);
    'calls: loop {
        let mut needs_move_to = false;
        queue.clear();
        loop {
            let Some(v) = src.next() else {
                break 'calls;
            };
            if v.code == CLOSEPOLY && valid_segment_exists {
                if was_broken {
                    if last_valid && finite(init_x, init_y) {
                        queue.push(V {
                            code: LINETO,
                            x: init_x,
                            y: init_y,
                        });
                        break;
                    }
                    continue;
                }
                out.push(v);
                continue 'calls;
            } else if v.code == MOVETO {
                (init_x, init_y) = (v.x, v.y);
                was_broken = false;
            }
            if needs_move_to {
                queue.push(V { code: MOVETO, ..v });
            }
            last_valid = finite(v.x, v.y);
            queue.push(v);
            if last_valid {
                valid_segment_exists = true;
                break;
            }
            was_broken = true;
            queue.clear();
            // The segment is one vertex (no curves), so its last point is the NaN one.
            needs_move_to = true;
        }
        out.extend_from_slice(&queue);
    }
}

/// `PathNanRemover` for a path without codes: NaN vertices are skipped and
/// the next finite vertex becomes a MOVETO.
fn remove_nans_fast(mut src: impl Iterator<Item = V>, out: &mut Vec<V>) {
    let mut valid_segment_exists = false;
    while let Some(v) = src.next() {
        if v.code == CLOSEPOLY && valid_segment_exists {
            out.push(v);
            continue;
        }
        if finite(v.x, v.y) {
            valid_segment_exists = true;
            out.push(v);
            continue;
        }
        for w in src.by_ref() {
            if w.code == CLOSEPOLY && valid_segment_exists {
                out.push(w);
                break;
            }
            if finite(w.x, w.y) {
                out.push(V { code: MOVETO, ..w });
                break;
            }
        }
    }
}

const X2_CLIPPED: u32 = 1;
const Y2_CLIPPED: u32 = 2;
const X1_CLIPPED: u32 = 4;
const Y1_CLIPPED: u32 = 8;
const X_CLIPPED: u32 = X1_CLIPPED | X2_CLIPPED;
const Y_CLIPPED: u32 = Y1_CLIPPED | Y2_CLIPPED;

/// Agg `clipping_flags` of a point against the box x1, y1, x2, y2.
fn clipping_flags(x: f64, y: f64, b: [f64; 4]) -> u32 {
    u32::from(x > b[2])
        | (u32::from(y > b[3]) << 1)
        | (u32::from(x < b[0]) << 2)
        | (u32::from(y < b[1]) << 3)
}

/// Agg `clip_move_point`: move (x, y) of segment (x1, y1)-(x2, y2) onto the box.
fn clip_move_point(s: [f64; 4], b: [f64; 4], p: &mut (f64, f64), flags: u32) -> bool {
    let [x1, y1, x2, y2] = s;
    if flags & X_CLIPPED != 0 {
        if x1 == x2 {
            return false;
        }
        let bound = if flags & X1_CLIPPED != 0 { b[0] } else { b[2] };
        p.1 = (bound - x1) * (y2 - y1) / (x2 - x1) + y1;
        p.0 = bound;
    }
    let flags = (u32::from(p.1 > b[3]) << 1) | (u32::from(p.1 < b[1]) << 3);
    if flags & Y_CLIPPED != 0 {
        if y1 == y2 {
            return false;
        }
        let bound = if flags & Y1_CLIPPED != 0 { b[1] } else { b[3] };
        p.0 = (bound - y1) * (x2 - x1) / (y2 - y1) + x1;
        p.1 = bound;
    }
    true
}

/// Agg `clip_line_segment`: 0 visible, bit 0 first point moved, bit 1
/// second point moved, >= 4 not visible.
fn clip_line_segment(p0: &mut (f64, f64), p1: &mut (f64, f64), b: [f64; 4]) -> u32 {
    let f1 = clipping_flags(p0.0, p0.1, b);
    let f2 = clipping_flags(p1.0, p1.1, b);
    if f1 | f2 == 0 {
        return 0;
    }
    if (f1 & X_CLIPPED) != 0 && (f1 & X_CLIPPED) == (f2 & X_CLIPPED) {
        return 4;
    }
    if (f1 & Y_CLIPPED) != 0 && (f1 & Y_CLIPPED) == (f2 & Y_CLIPPED) {
        return 4;
    }
    let s = [p0.0, p0.1, p1.0, p1.1];
    let mut ret = 0;
    if f1 != 0 {
        if !clip_move_point(s, b, p0, f1) || *p0 == *p1 {
            return 4;
        }
        ret |= 1;
    }
    if f2 != 0 {
        if !clip_move_point(s, b, p1, f2) || *p0 == *p1 {
            return 4;
        }
        ret |= 2;
    }
    ret
}

/// `PathClipper`: the segments of `src` inside the box `b` (x1, y1, x2, y2).
fn clip(src: &[V], b: [f64; 4], out: &mut Vec<V>) {
    let inside = |x: f64, y: f64| x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3];
    let (mut last_x, mut last_y) = (f64::NAN, f64::NAN);
    let (mut init_x, mut init_y) = (f64::NAN, f64::NAN);
    let mut moveto = true;
    let mut has_init = false;
    let mut was_clipped = false;
    // draw_clipped_line; true if any part is visible.
    let line = |out: &mut Vec<V>,
                moveto: &mut bool,
                was_clipped: &mut bool,
                from: (f64, f64),
                to: (f64, f64),
                closed: bool| {
        let (mut p0, mut p1) = (from, to);
        let moved = clip_line_segment(&mut p0, &mut p1, b);
        *was_clipped = *was_clipped || moved != 0;
        if moved >= 4 {
            return false;
        }
        if moved & 1 != 0 || *moveto {
            out.push(V {
                code: MOVETO,
                x: p0.0,
                y: p0.1,
            });
        }
        out.push(V {
            code: LINETO,
            x: p1.0,
            y: p1.1,
        });
        if closed && !*was_clipped {
            out.push(V {
                code: CLOSEPOLY,
                x: p1.0,
                y: p1.1,
            });
        }
        *moveto = false;
        true
    };
    for v in src {
        match v.code {
            CLOSEPOLY => {
                if has_init {
                    line(
                        out,
                        &mut moveto,
                        &mut was_clipped,
                        (last_x, last_y),
                        (init_x, init_y),
                        true,
                    );
                } else {
                    out.push(V {
                        code: CLOSEPOLY,
                        x: last_x,
                        y: last_y,
                    });
                }
            }
            MOVETO => {
                if moveto && has_init && inside(last_x, last_y) {
                    out.push(V {
                        code: MOVETO,
                        x: last_x,
                        y: last_y,
                    });
                }
                (init_x, init_y) = (v.x, v.y);
                (last_x, last_y) = (v.x, v.y);
                has_init = true;
                moveto = true;
                was_clipped = false;
            }
            _ => {
                line(
                    out,
                    &mut moveto,
                    &mut was_clipped,
                    (last_x, last_y),
                    (v.x, v.y),
                    false,
                );
                (last_x, last_y) = (v.x, v.y);
            }
        }
    }
    if moveto && has_init && inside(last_x, last_y) {
        out.push(V {
            code: MOVETO,
            x: last_x,
            y: last_y,
        });
    }
}

/// `PathSnapper::should_snap` for auto: every LINETO segment horizontal or vertical (1e-4 px).
fn only_axis_lines(path: &[V]) -> bool {
    let Some(first) = path.first() else {
        return false;
    };
    let (mut x0, mut y0) = (first.x, first.y);
    for v in &path[1..] {
        if v.code == LINETO && (x0 - v.x).abs() >= 1e-4 && (y0 - v.y).abs() >= 1e-4 {
            return false;
        }
        (x0, y0) = (v.x, v.y);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Deserialize)]
    struct Fixture {
        cases: Vec<Case>,
    }

    #[derive(Deserialize)]
    struct Case {
        name: String,
        width: f64,
        height: f64,
        affine: [f64; 6],
        has_codes: bool,
        clip: bool,
        snap: Option<bool>,
        stroke_width: f64,
        xy: Vec<[Option<f64>; 2]>,
        codes: Option<Vec<u8>>,
        expect_xy: Vec<[Option<f64>; 2]>,
        expect_codes: Vec<u8>,
        /// The result where matplotlib does not fuse multiply-adds, if it differs.
        expect_xy_unfused: Option<Vec<[Option<f64>; 2]>>,
        expect_codes_unfused: Option<Vec<u8>>,
    }

    fn flat(xy: &[[Option<f64>; 2]]) -> Vec<f64> {
        xy.iter()
            .flat_map(|p| p.map(|v| v.unwrap_or(f64::NAN)))
            .collect()
    }

    /// Bit-equal, NaN equal to NaN.
    fn same(a: f64, b: f64) -> bool {
        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
    }

    #[test]
    fn matches_matplotlib_cleanup_bit_for_bit() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/cleanup_cases.json"
        );
        let text = std::fs::read_to_string(path).expect("fixture");
        let fixture: Fixture = serde_json::from_str(&text).expect("json");
        assert!(fixture.cases.len() >= 200);
        for case in &fixture.cases {
            let cleanup = Cleanup {
                affine: case.affine,
                has_codes: case.has_codes,
                clip: case.clip.then_some([case.width, case.height]),
                snap: match case.snap {
                    None => Snap::Auto,
                    Some(true) => Snap::On,
                    Some(false) => Snap::Off,
                },
                stroke_width: case.stroke_width,
            };
            let (mut xy, mut codes) = (Vec::new(), Vec::new());
            cleanup
                .run(&flat(&case.xy), case.codes.as_deref(), &mut xy, &mut codes)
                .expect("cleanup");
            let (expect_xy, expect_codes) = if crate::arith::FUSED {
                (&case.expect_xy, &case.expect_codes)
            } else {
                (
                    case.expect_xy_unfused.as_ref().unwrap_or(&case.expect_xy),
                    case.expect_codes_unfused
                        .as_ref()
                        .unwrap_or(&case.expect_codes),
                )
            };
            assert_eq!(&codes, expect_codes, "{}: codes", case.name);
            let want = flat(expect_xy);
            assert_eq!(xy.len(), want.len(), "{}: length", case.name);
            for (i, (&got, &want)) in xy.iter().zip(&want).enumerate() {
                assert!(same(got, want), "{}: value {i}: {got} != {want}", case.name);
            }
        }
    }

    fn run(c: &Cleanup, xy: &[f64], codes: Option<&[u8]>) -> (Vec<f64>, Vec<u8>) {
        let (mut out, mut out_codes) = (Vec::new(), Vec::new());
        c.run(xy, codes, &mut out, &mut out_codes).expect("cleanup");
        (out, out_codes)
    }

    #[test]
    fn auto_snap_stops_above_1024_source_vertices() {
        let c = Cleanup {
            affine: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            has_codes: false,
            clip: None,
            snap: Snap::Auto,
            stroke_width: 1.0,
        };
        // A staircase of horizontal and vertical steps.
        let stairs = |n: usize| -> Vec<f64> {
            (0..n)
                .flat_map(|i| [0.3 + (i / 2) as f64, 0.2 + i.div_ceil(2) as f64])
                .collect()
        };
        let (xy, _) = run(&c, &stairs(SNAP_AUTO_MAX_VERTICES), None);
        assert_eq!(&xy[..4], &[0.5, 0.5, 0.5, 1.5]); // Snapped, odd width: +0.5.
        let (xy, _) = run(&c, &stairs(SNAP_AUTO_MAX_VERTICES + 1), None);
        assert_eq!(&xy[..4], &[0.3, 0.2, 0.3, 1.2]);
    }

    #[test]
    fn rejects_curves_and_bad_lengths() {
        let c = Cleanup {
            affine: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            has_codes: true,
            clip: None,
            snap: Snap::Off,
            stroke_width: 0.0,
        };
        let (mut a, mut b) = (Vec::new(), Vec::new());
        assert_eq!(
            c.run(&[0.0; 6], Some(&[MOVETO, 3, 3]), &mut a, &mut b),
            Err(CleanupError::Code(3))
        );
        assert_eq!(
            c.run(&[0.0; 6], Some(&[MOVETO, LINETO]), &mut a, &mut b),
            Err(CleanupError::Length {
                vertices: 3,
                codes: 2
            })
        );
    }
}
