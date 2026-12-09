//! The floating-point arithmetic of matplotlib's compiled Agg on this target.
//!
//! Three builds, read from the disassembly of each wheel's `_backend_agg` and
//! `_path`:
//!
//! - macOS arm64 (clang): `a * b + c` is `fma(a, b, c)`; of `a * b - c * d`
//!   the first product is fused.
//! - Linux aarch64 (manylinux, GCC): the same, except in Agg's
//!   `calc_intersection` numerator, where the second product is fused.
//! - Linux x86_64 (manylinux) and other targets: no FMA instructions
//!   (baseline x86-64), so every product is rounded.

/// The compiler of matplotlib's build for a target, by how it fuses multiply-adds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Build {
    /// clang, macOS arm64.
    Clang,
    /// GCC, Linux aarch64.
    Gcc,
    /// No fused multiply-adds (Linux x86_64 and other targets).
    Unfused,
}

/// matplotlib's build for this target.
pub const BUILD: Build = if cfg!(all(target_vendor = "apple", target_arch = "aarch64")) {
    Build::Clang
} else if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
    Build::Gcc
} else {
    Build::Unfused
};

/// Whether matplotlib's Agg on this target fuses `a * b + c`.
pub const FUSED: bool = !matches!(BUILD, Build::Unfused);

/// `a * b + c` as matplotlib's Agg computes it.
#[must_use]
pub fn mul_add(a: f64, b: f64, c: f64) -> f64 {
    if FUSED { a.mul_add(b, c) } else { a * b + c }
}

/// `a * b - c * d` as matplotlib's Agg computes it (the first product fused).
#[must_use]
pub fn mul_sub_mul(a: f64, b: f64, c: f64, d: f64) -> f64 {
    mul_add(a, b, -(c * d))
}

/// `a * b - c * d` with the second product fused where the build fuses.
#[must_use]
pub fn mul_sub_mul_second(a: f64, b: f64, c: f64, d: f64) -> f64 {
    if FUSED {
        (-c).mul_add(d, a * b)
    } else {
        a * b - c * d
    }
}

/// Agg's `calc_distance` of a vector: `sqrt(dx * dx + dy * dy)`.
#[must_use]
pub fn distance(dx: f64, dy: f64) -> f64 {
    mul_add(dx, dx, dy * dy).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mul_add_fuses_only_where_matplotlib_does() {
        // 0.1 * 10 rounds to 1 exactly; fused, the error of the product remains.
        let r = mul_add(0.1, 10.0, -1.0);
        if FUSED {
            assert_eq!(r, 0.1f64.mul_add(10.0, -1.0));
            assert_ne!(r, 0.0);
        } else {
            assert_eq!(r, 0.0);
        }
    }

    #[test]
    fn mul_sub_mul_fuses_the_named_product() {
        // Fused, the error of the fused product (0.1 * 10 - 1) remains, with its sign.
        let err = 0.1f64.mul_add(10.0, -1.0);
        let (first, second) = (
            mul_sub_mul(0.1, 10.0, 0.1, 10.0),
            mul_sub_mul_second(0.1, 10.0, 0.1, 10.0),
        );
        if FUSED {
            assert_eq!((first, second), (err, -err));
        } else {
            assert_eq!((first, second), (0.0, 0.0));
        }
    }
}
