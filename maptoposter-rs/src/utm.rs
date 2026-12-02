//! WGS 84 / UTM forward projection, bit for bit as pyproj's
//! `Transformer.from_crs("epsg:4326", <UTM CRS>, always_xy=True)` computes it
//! with PROJ 9.8.1 (the pyproj 3.8.0 wheel for macOS arm64).
//!
//! That transformer is the PROJ pipeline `unitconvert xy_in=deg xy_out=rad`,
//! then `utm zone=Z [south] ellps=WGS84`, whose transverse Mercator is the
//! Poder/Engsager algorithm (PROJ's `exact_e_fwd`, not the Evenden/Snyder
//! series). The code below follows the operations of PROJ's compiled
//! functions one by one: `fwd_prepare`, `adjlon`, `exact_e_fwd` and
//! `fwd_finalize`. Each fused multiply-add of that build (clang contracts
//! `a * b + c` in one expression on arm64) is an `f64::mul_add` here, every
//! other operation is a plain IEEE operation in the same order, and the
//! transcendental functions are the C library's (the same `libm` that PROJ
//! calls), not Rust's own `asinh`.
//!
//! The constants are those of PROJ's set-up for WGS 84 and k0 = 0.9996, read
//! from a PROJ 9.8.1 `PJ` object; `lam0` is computed as PROJ's UTM set-up does.
//!
//! Another PROJ build (another compiler, CPU or libm) can round differently,
//! so the caller must compare a sample of the results with PROJ and use PROJ
//! when they differ (maptoposter.prepare does).

use std::f64::consts::{FRAC_PI_2, PI};

use rayon::prelude::*;
use thiserror::Error;

/// Degrees to radians, the factor of PROJ's `unitconvert` (`0x3f91df46a2529d39`).
const DEG_TO_RAD: f64 = f64::from_bits(0x3f91_df46_a252_9d39);
/// WGS 84 semi-major axis in metres.
const A: f64 = 6_378_137.0;
/// UTM false easting.
const X0: f64 = 500_000.0;
/// UTM false northing of a southern zone.
const Y0_SOUTH: f64 = 10_000_000.0;
/// Scaled meridian quadrant `Qn` of PROJ's etmerc set-up (k0 = 0.9996).
const QN: f64 = f64::from_bits(0x3fef_ef00_580f_56d3);
/// `Zb` of that set-up: -Qn * 0 (UTM's origin latitude is 0).
const ZB: f64 = -0.0;
/// Coefficients `cbg` (geodetic to Gaussian latitude) of that set-up.
const CBG: [f64; 6] = [
    f64::from_bits(0xbf6b_7f34_8a37_70d1),
    f64::from_bits(0x3ed3_b0c2_685f_2c13),
    f64::from_bits(0xbe41_98f9_00cd_09dd),
    f64::from_bits(0x3db1_215e_ecc3_9034),
    f64::from_bits(0xbd21_7850_c15c_1bc4),
    f64::from_bits(0x3c92_6a5b_d729_ac65),
];
/// Coefficients `gtu` (Gaussian to ellipsoidal northing and easting) of that set-up.
const GTU: [f64; 6] = [
    f64::from_bits(0x3f4b_7367_62de_0626),
    f64::from_bits(0x3ea9_87ac_f392_dfe3),
    f64::from_bits(0x3e14_934c_f5eb_ca32),
    f64::from_bits(0x3d85_5e01_8404_f555),
    f64::from_bits(0x3cf9_b935_5042_7709),
    f64::from_bits(0x3c71_3100_b410_8681),
];
/// `exact_e_fwd`'s limit on the ellipsoidal easting (2.623395162778).
const CE_LIMIT: f64 = f64::from_bits(0x4004_fcb6_9a64_edc9);
/// `fwd_prepare`'s tolerance on |latitude| beyond pi/2 (1e-12).
const EPS_LAT: f64 = f64::from_bits(0x3d71_9799_812d_ea11);
/// `fwd_prepare`'s limit on |longitude| in radians.
const LAM_LIMIT: f64 = 10.0;
/// `adjlon`'s threshold: pi + 1e-12.
const ADJLON_LIMIT: f64 = f64::from_bits(0x4009_21fb_5444_35e4);
const TWO_PI: f64 = 2.0 * PI;

/// The result of a point PROJ cannot project (PROJ's `HUGE_VAL`).
const FAILED: (f64, f64) = (f64::INFINITY, f64::INFINITY);

/// Points per parallel job of [`project`].
const CHUNK: usize = 16_384;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum UtmError {
    #[error("UTM zone must be 1 to 60, got {0}")]
    Zone(u8),
    #[error("x and y must have the same length, got {0} and {1}")]
    Length(usize, usize),
}

// The C library's functions, which PROJ calls. Rust's f64::asinh has its own
// implementation, and the others must not be replaced by Rust code either.
unsafe extern "C" {
    safe fn asinh(x: f64) -> f64;
    safe fn atan2(y: f64, x: f64) -> f64;
    safe fn hypot(x: f64, y: f64) -> f64;
}

#[cfg(target_vendor = "apple")]
#[repr(C)]
struct SinCos {
    sin: f64,
    cos: f64,
}

#[cfg(target_vendor = "apple")]
unsafe extern "C" {
    /// Apple's sine and cosine in one call, which clang uses for PROJ's
    /// `sin(x)` and `cos(x)` of the same `x`.
    safe fn __sincos_stret(x: f64) -> SinCos;
}

/// (sin x, cos x) as PROJ's build computes them.
#[cfg(target_vendor = "apple")]
#[inline]
fn sin_cos(x: f64) -> (f64, f64) {
    let r = __sincos_stret(x);
    (r.sin, r.cos)
}

/// (sin x, cos x) as PROJ's build computes them.
#[cfg(not(target_vendor = "apple"))]
#[inline]
fn sin_cos(x: f64) -> (f64, f64) {
    (x.sin(), x.cos())
}

/// PROJ's `adjlon`: the longitude in -pi..pi.
#[inline]
fn adjlon(lam: f64) -> f64 {
    if lam.abs() < ADJLON_LIMIT {
        return lam;
    }
    let shifted = lam + PI;
    (shifted / TWO_PI).floor().mul_add(-TWO_PI, shifted) + -PI
}

/// One UTM zone of WGS 84.
#[derive(Clone, Copy, Debug)]
pub struct Utm {
    /// Central meridian in radians.
    lam0: f64,
    /// False northing.
    y0: f64,
}

impl Utm {
    /// The projection of UTM zone `zone` (1 to 60), north or south.
    pub fn new(zone: u8, south: bool) -> Result<Self, UtmError> {
        if !(1..=60).contains(&zone) {
            return Err(UtmError::Zone(zone));
        }
        // As PROJ's UTM set-up: lam0 = (zone - 1 + .5) * pi / 30 - pi.
        let lam0 = (f64::from(zone - 1) + 0.5) * PI / 30.0 + -PI;
        Ok(Self {
            lam0,
            y0: if south { Y0_SOUTH } else { 0.0 },
        })
    }

    /// Central meridian in radians.
    #[must_use]
    pub fn lam0(&self) -> f64 {
        self.lam0
    }

    /// (easting, northing) in metres of the point (lon, lat) in degrees:
    /// (NaN, NaN) if lon or lat is NaN (PROJ passes NaN through), (inf, inf)
    /// where PROJ fails (an infinite input, a latitude beyond the poles, a
    /// longitude beyond 10 radians, an easting out of the projection's domain).
    #[must_use]
    pub fn forward(&self, lon: f64, lat: f64) -> (f64, f64) {
        if lon.is_nan() || lat.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        // unitconvert
        let lam = lon * DEG_TO_RAD;
        let phi = lat * DEG_TO_RAD;
        // fwd_prepare (radians in, no grids, not geocentric, no +over)
        if lam == f64::INFINITY || phi == f64::INFINITY {
            return FAILED;
        }
        let abs_phi = if phi < 0.0 { -phi } else { phi };
        if abs_phi + -FRAC_PI_2 > EPS_LAT {
            return FAILED;
        }
        if lam > LAM_LIMIT || lam < -LAM_LIMIT {
            return FAILED;
        }
        // phi is finite here (NaN and infinities returned above).
        let phi = phi.clamp(-FRAC_PI_2, FRAC_PI_2);
        let lam = adjlon(lam);
        if lam == f64::INFINITY {
            return FAILED;
        }
        // from_greenwich is 0.
        let lam = adjlon((lam - 0.0) - self.lam0);
        let Some((x, y)) = exact_e_fwd(lam, phi) else {
            return FAILED;
        };
        // fwd_finalize (classic units, fr_meter = 1)
        let (x, y) = (A * x, A * y);
        (1.0 * (x + X0), 1.0 * (y + self.y0))
    }
}

/// PROJ's `exact_e_fwd` with the WGS 84 constants: normalized (easting,
/// northing) of (lam, phi) in radians, None out of the domain.
#[inline]
fn exact_e_fwd(lam: f64, phi: f64) -> Option<(f64, f64)> {
    // Geodetic to Gaussian latitude: gatg(cbg, phi), Clenshaw in cos(2 phi).
    let (sin_phi, cos_phi) = sin_cos(phi);
    let two_cos_2b = (sin_phi + cos_phi) * ((cos_phi - sin_phi) + (cos_phi - sin_phi));
    let h1 = two_cos_2b * 0.0 + CBG[5];
    let h0 = two_cos_2b * h1 + CBG[4];
    let h1 = two_cos_2b.mul_add(h0, -h1) + CBG[3];
    let h0 = two_cos_2b.mul_add(h1, -h0) + CBG[2];
    let h1 = two_cos_2b.mul_add(h0, -h1) + CBG[1];
    let h = two_cos_2b.mul_add(h1, -h0) + CBG[0];
    let sin_2b = cos_phi * (sin_phi + sin_phi);
    let cn = phi + sin_2b * h;

    // Gaussian latitude and longitude to complex spherical coordinates.
    let (sin_cn, cos_cn) = sin_cos(cn);
    let (sin_ce, cos_ce) = sin_cos(lam);
    let cos_cn_cos_ce = cos_ce * cos_cn;
    let inv_denom = 1.0 / hypot(sin_cn, cos_cn_cos_ce);
    let tan_ce = (sin_ce * cos_cn) * inv_denom;
    let ce = asinh(tan_ce);

    let two_inv_denom = inv_denom + inv_denom;
    let two_inv_denom_square = inv_denom * two_inv_denom;
    let tmp_r = cos_cn_cos_ce * two_inv_denom_square;
    let sin_arg_r = sin_cn * tmp_r;
    let cos_arg_r = cos_cn_cos_ce.mul_add(tmp_r, -1.0);
    let sinh_arg_i = tan_ce * two_inv_denom;
    let cosh_arg_i = two_inv_denom_square + -1.0;

    // clenS(gtu): complex Clenshaw summation, unrolled as compiled.
    let r = cosh_arg_i * (cos_arg_r + cos_arg_r);
    let i = sinh_arg_i * (sin_arg_r * -2.0);
    // Step 1 (hr1 = gtu[5], hi1 = 0, hr2 = hi2 = 0).
    let hr_a = GTU[4] + (-i).mul_add(0.0, GTU[5] * r);
    let hi_a = r.mul_add(0.0, GTU[5] * i);
    // Step 2 (hi2 = 0).
    let hr_b = GTU[3] + (-i).mul_add(hi_a, r.mul_add(hr_a, -GTU[5]));
    let hi_b = r.mul_add(hi_a, i * hr_a);
    // Steps 3 to 5.
    let hr_c = GTU[2] + (-i).mul_add(hi_b, r.mul_add(hr_b, -hr_a));
    let hi_c = r.mul_add(hi_b, i.mul_add(hr_b, -hi_a));
    let hr_d = GTU[1] + (-i).mul_add(hi_c, r.mul_add(hr_c, -hr_b));
    let hi_d = r.mul_add(hi_c, i.mul_add(hr_c, -hi_b));
    let hr = GTU[0] + (-i).mul_add(hi_d, r.mul_add(hr_d, -hr_c));
    let hi = r.mul_add(hi_d, i.mul_add(hr_d, -hi_c));
    let r = cosh_arg_i * sin_arg_r;
    let i = sinh_arg_i * cos_arg_r;
    let d_ce = r.mul_add(hi, i * hr);

    let ce = ce + d_ce;
    // NaN fails too, as PROJ's `fabs(Ce) <= limit` test.
    if !ce
        .abs()
        .partial_cmp(&CE_LIMIT)
        .is_some_and(std::cmp::Ordering::is_le)
    {
        return None;
    }
    let d_cn = r.mul_add(hr, hi * -i);
    let cn = d_cn + atan2(sin_cn, cos_cn_cos_ce);
    Some((ce * QN, QN.mul_add(cn, ZB)))
}

/// Project the points (lon[i], lat[i]) in degrees into `x` and `y`, in
/// chunks of points on the current rayon pool (the result does not depend on
/// the threads).
pub fn project(
    utm: &Utm,
    lon: &[f64],
    lat: &[f64],
    x: &mut [f64],
    y: &mut [f64],
) -> Result<(), UtmError> {
    if lon.len() != lat.len() {
        return Err(UtmError::Length(lon.len(), lat.len()));
    }
    if x.len() != lon.len() || y.len() != lon.len() {
        return Err(UtmError::Length(x.len(), y.len()));
    }
    x.par_chunks_mut(CHUNK)
        .zip(y.par_chunks_mut(CHUNK))
        .zip(lon.par_chunks(CHUNK).zip(lat.par_chunks(CHUNK)))
        .for_each(|((xs, ys), (lons, lats))| {
            for (((x, y), &lon), &lat) in xs.iter_mut().zip(ys).zip(lons).zip(lats) {
                (*x, *y) = utm.forward(lon, lat);
            }
        });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn central_meridians_are_those_of_proj() {
        // lam0 of PROJ 9.8.1's UTM set-up, read from its PJ objects.
        for (zone, bits) in [
            (1, 0xc008_b6bf_ac76_3d69_u64),
            (19, 0xbff3_44b8_2701_1181),
            (33, 0x3fd0_c152_382d_7360),
            (54, 0x4003_aff3_cecf_0130),
            (60, 0x4008_b6bf_ac76_3d68),
        ] {
            assert_eq!(
                Utm::new(zone, false).unwrap().lam0().to_bits(),
                bits,
                "zone {zone}"
            );
        }
    }

    #[test]
    fn zones_out_of_range_are_errors() {
        assert_eq!(Utm::new(0, false).unwrap_err(), UtmError::Zone(0));
        assert_eq!(Utm::new(61, true).unwrap_err(), UtmError::Zone(61));
    }

    #[test]
    fn origin_of_a_zone() {
        // Zone 31's central meridian is 3 degrees east (to rounding).
        let (x, y) = Utm::new(31, false).unwrap().forward(3.0, 0.0);
        assert!((x - X0).abs() < 1e-6 && y == 0.0, "({x}, {y})");
        let (x, y) = Utm::new(31, true).unwrap().forward(3.0, 0.0);
        assert!((x - X0).abs() < 1e-6 && y == Y0_SOUTH, "({x}, {y})");
    }

    #[test]
    fn known_points_to_the_millimetre() {
        // Boston, Tokyo and Sydney (south): references from PROJ.
        let cases = [
            (
                19,
                false,
                -71.0578303,
                42.3588336,
                330_532.796_092,
                4_691_669.301_854,
            ),
            (
                54,
                false,
                139.7638947,
                35.6768601,
                388_137.250_627,
                3_948_812.290_747,
            ),
            (
                56,
                true,
                151.2093,
                -33.8688,
                334_368.633_648,
                6_250_948.345_385,
            ),
        ];
        for (zone, south, lon, lat, x_ref, y_ref) in cases {
            let (x, y) = Utm::new(zone, south).unwrap().forward(lon, lat);
            assert!((x - x_ref).abs() < 1e-3, "zone {zone}: x {x}");
            assert!((y - y_ref).abs() < 1e-3, "zone {zone}: y {y}");
        }
    }

    #[test]
    fn failures_are_infinite() {
        let utm = Utm::new(19, false).unwrap();
        for (lon, lat) in [
            (f64::INFINITY, 0.0),
            (0.0, f64::INFINITY),
            (f64::NEG_INFINITY, 0.0),
            (-71.0, f64::NEG_INFINITY),
            (-71.0, 90.1),
            (-71.0, -90.1),
            (600.0, 0.0),
            (-600.0, 0.0),
            // 90 degrees from the central meridian on the equator.
            (-69.0 + 90.0, 0.0),
        ] {
            assert_eq!(utm.forward(lon, lat), FAILED, "({lon}, {lat})");
        }
        for (lon, lat) in [
            (f64::NAN, 42.0),
            (-71.0, f64::NAN),
            (f64::NAN, f64::INFINITY),
        ] {
            let (x, y) = utm.forward(lon, lat);
            assert!(x.is_nan() && y.is_nan(), "({lon}, {lat})");
        }
    }

    #[test]
    fn longitudes_wrap_across_the_antimeridian() {
        let utm = Utm::new(60, false).unwrap();
        let (x_west, y_west) = utm.forward(-179.5, 10.0);
        let (x_east, y_east) = utm.forward(180.5, 10.0);
        assert!((x_west - x_east).abs() < 1e-6 && (y_west - y_east).abs() < 1e-6);
        assert!(x_west > X0, "east of the central meridian");
    }

    #[test]
    fn project_matches_forward_for_any_chunking() {
        let utm = Utm::new(54, false).unwrap();
        let n = CHUNK * 2 + 17;
        let lon: Vec<f64> = (0..n).map(|i| 139.0 + (i as f64) * 1e-5).collect();
        let lat: Vec<f64> = (0..n).map(|i| 35.0 + (i as f64) * 7e-6).collect();
        let (mut x, mut y) = (vec![0.0; n], vec![0.0; n]);
        project(&utm, &lon, &lat, &mut x, &mut y).unwrap();
        for i in 0..n {
            let (xi, yi) = utm.forward(lon[i], lat[i]);
            assert_eq!(
                (x[i].to_bits(), y[i].to_bits()),
                (xi.to_bits(), yi.to_bits())
            );
        }
        assert_eq!(
            project(&utm, &lon[1..], &lat, &mut x, &mut y).unwrap_err(),
            UtmError::Length(n - 1, n)
        );
        assert!(project(&utm, &lon, &lat, &mut x[1..], &mut y).is_err());
        project(&utm, &[], &[], &mut [], &mut []).unwrap();
    }
}
