//! The floating-point arithmetic of matplotlib's compiled Agg on this target.
//!
//! The compiler of matplotlib's macOS arm64 wheel (clang) fuses a multiply and
//! an add within one expression (read from the disassembly of
//! `_backend_agg`): `a * b + c` is `fma(a, b, c)`. The Linux x86_64
//! (manylinux) wheel has no FMA instructions (baseline x86-64; checked with
//! objdump), so it rounds the product first. Linux aarch64 (GCC) wheels are
//! not checked: they get the unfused arithmetic.

/// Whether matplotlib's Agg on this target fuses `a * b + c`.
pub const FUSED: bool = cfg!(all(target_vendor = "apple", target_arch = "aarch64"));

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
}
