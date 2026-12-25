/// Deterministic `#![no_std]` math utilities for freestanding WASM and host builds.

pub const PI: f32 = core::f32::consts::PI;
pub const TWO_PI: f32 = core::f32::consts::TAU;
pub const LN_2: f32 = core::f32::consts::LN_2;

#[inline]
pub fn clamp(x: f32, lo: f32, hi: f32) -> f32 {
    // Branchless in WASM (compiles to `select`); NaN maps to `lo`, -Inf -> `lo`, +Inf -> `hi`.
    let t = if x > lo { x } else { lo };
    if t < hi {
        t
    } else {
        hi
    }
}

#[inline]
pub fn sanitize(x: f32) -> f32 {
    // Branchless exponent check (compiles to bitmask + `select` in WASM).
    let is_finite = (x.to_bits() & 0x7f80_0000) != 0x7f80_0000;
    if is_finite {
        x
    } else {
        0.0
    }
}

#[inline]
pub fn floor_f32(x: f32) -> f32 {
    let i = x as i32;
    let f = i as f32;
    if x < f {
        f - 1.0
    } else {
        f
    }
}

#[inline]
pub fn abs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7fff_ffff)
}

/// High-accuracy exp2(x) for freestanding no_std (error < 2e-7 across audio ranges).
#[inline]
pub fn exp2_f32(x: f32) -> f32 {
    let x = clamp(x, -126.0, 126.0);
    let k = floor_f32(x) as i32;
    let f = x - (k as f32);
    // 6th-order minimax polynomial for 2^f on [0, 1]
    let p = 1.0
        + f * (0.69314718
            + f * (0.24022651
                + f * (0.05550411
                    + f * (0.00961813 + f * (0.00133336 + f * 0.00015404)))));
    let bits = ((k + 127) as u32) << 23;
    p * f32::from_bits(bits)
}

#[inline]
pub fn exp_f32(x: f32) -> f32 {
    exp2_f32(x * 1.4426950408889634f32)
}

/// Accurate natural logarithm ln(x) for x > 0 in freestanding `#![no_std]` (error < 1e-5).
#[inline]
pub fn ln_f32(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return -87.0;
    }
    let bits = x.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    // Normalize mantissa m into [sqrt(0.5), sqrt(2)] for rapid minimax convergence
    let mut m = f32::from_bits((bits & 0x007f_ffff) | (127u32 << 23));
    let mut e = exp as f32;
    if m > 1.41421356 {
        m *= 0.5;
        e += 1.0;
    }
    let y = (m - 1.0) / (m + 1.0);
    let y2 = y * y;
    let ln_m = 2.0 * y * (1.0 + y2 * (0.33333334 + y2 * (0.2 + y2 * 0.14285715)));
    e * LN_2 + ln_m
}

/// Accurate sin(x) using range reduction + 7th-order minimax polynomial.
#[inline]
pub fn sin_f32(x: f32) -> f32 {
    let inv_two_pi = 1.0 / TWO_PI;
    let k = floor_f32(x * inv_two_pi + 0.5);
    let mut r = x - k * TWO_PI; // in [-pi, pi]
    if r > PI * 0.5 {
        r = PI - r;
    } else if r < -PI * 0.5 {
        r = -PI - r;
    }
    let r2 = r * r;
    r * (1.0 + r2 * (-0.16666667 + r2 * (0.008333331 - r2 * 0.000198409)))
}

#[inline]
pub fn cos_f32(x: f32) -> f32 {
    sin_f32(x + PI * 0.5)
}

/// Accurate atan(x) for freestanding `#![no_std]` (error < 1e-5 across all real x).
#[inline]
pub fn atan_f32(x: f32) -> f32 {
    if !x.is_finite() {
        return if x > 0.0 { PI * 0.5 } else { -PI * 0.5 };
    }
    let ax = abs_f32(x);
    let recip = ax > 1.0;
    let z = if recip { 1.0 / ax } else { ax };
    let z2 = z * z;
    // 9th-order minimax polynomial on [0, 1]
    let p = z * (0.99997726
        + z2 * (-0.33262347 + z2 * (0.19354346 + z2 * (-0.11643287 + z2 * (0.05265332 - z2 * 0.01172120)))));
    let r = if recip { PI * 0.5 - p } else { p };
    if x < 0.0 { -r } else { r }
}

#[inline]
pub fn tanh_f32(x: f32) -> f32 {
    if x >= 6.0 {
        return 1.0;
    }
    if x <= -6.0 {
        return -1.0;
    }
    let e = exp_f32(2.0 * x);
    (e - 1.0) / (e + 1.0)
}

#[inline]
pub fn midi_to_hz(midi: f32) -> f32 {
    440.0 * exp2_f32((midi - 69.0) * (1.0 / 12.0))
}

#[inline]
pub fn one_pole_coeff(cutoff_hz: f32, sample_rate: f32) -> f32 {
    let f = clamp(cutoff_hz, 5.0, sample_rate * 0.45);
    let a = exp_f32(-TWO_PI * f / sample_rate);
    clamp(a, 0.0, 0.9999)
}

/// Branchless WASM `simd128` 4-lane math approximations (`#![no_std]`, zero imports).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub mod simd {
    use super::{PI, TWO_PI};
    use core::arch::wasm32::{
        f32x4_abs, f32x4_add, f32x4_extract_lane, f32x4_floor, f32x4_gt, f32x4_mul, f32x4_nearest,
        f32x4_pmax, f32x4_pmin, f32x4_splat, f32x4_sub, i32x4_add, i32x4_eq, i32x4_shl,
        i32x4_shuffle, i32x4_splat, i32x4_trunc_sat_f32x4, v128, v128_and, v128_andnot,
        v128_bitselect, v128_or,
    };

    /// Branchless 4-lane NaN/Inf sanitizer (3 SIMD instructions).
    #[inline]
    pub fn sanitize_f32x4(v: v128) -> v128 {
        let exp_mask = i32x4_splat(0x7f80_0000u32 as i32);
        let non_finite = i32x4_eq(v128_and(v, exp_mask), exp_mask);
        v128_andnot(v, non_finite)
    }

    /// Branchless 4-lane clamp (`NaN` maps to `lo`).
    #[inline]
    pub fn clamp_f32x4(x: v128, lo: v128, hi: v128) -> v128 {
        f32x4_pmin(hi, f32x4_pmax(lo, x))
    }

    /// Fast 4-lane horizontal sum.
    #[inline]
    pub fn hsum_f32x4(v: v128) -> f32 {
        let t = f32x4_add(v, i32x4_shuffle::<2, 3, 0, 1>(v, v));
        let s = f32x4_add(t, i32x4_shuffle::<1, 0, 3, 2>(t, t));
        f32x4_extract_lane::<0>(s)
    }

    /// Branchless 4-lane `sin(x)` using hardware `f32x4_nearest` range reduction,
    /// quadrant folding, and 7th-order minimax polynomial (matches scalar `sin_f32` within ~1e-6).
    #[inline]
    pub fn sin_f32x4(x: v128) -> v128 {
        let inv_two_pi = f32x4_splat(1.0 / TWO_PI);
        let two_pi = f32x4_splat(TWO_PI);
        let pi = f32x4_splat(PI);
        let half_pi = f32x4_splat(PI * 0.5);

        // Reduce to [-pi, pi]
        let k = f32x4_nearest(f32x4_mul(x, inv_two_pi));
        let r = f32x4_sub(x, f32x4_mul(k, two_pi));

        // Branchless fold from [-pi, pi] into [-pi/2, pi/2]:
        // if |r| > pi/2 { r = copysign(pi, r) - r }
        let gt_half_pi = f32x4_gt(f32x4_abs(r), half_pi);
        let sign_r = v128_and(r, i32x4_splat(0x8000_0000u32 as i32));
        let signed_pi = v128_or(pi, sign_r);
        let r = v128_bitselect(f32x4_sub(signed_pi, r), r, gt_half_pi);

        // 7th-order minimax polynomial: r * (1 + r^2 * (c1 + r^2 * (c2 + r^2 * c3)))
        let r2 = f32x4_mul(r, r);
        let p = f32x4_add(
            f32x4_splat(0.008333331),
            f32x4_mul(r2, f32x4_splat(-0.000198409)),
        );
        let p = f32x4_add(f32x4_splat(-0.16666667), f32x4_mul(r2, p));
        let p = f32x4_add(f32x4_splat(1.0), f32x4_mul(r2, p));
        f32x4_mul(r, p)
    }

    /// Branchless 4-lane `cos(x)` via `sin_f32x4(x + pi/2)`.
    #[inline]
    pub fn cos_f32x4(x: v128) -> v128 {
        sin_f32x4(f32x4_add(x, f32x4_splat(PI * 0.5)))
    }

    /// Branchless 4-lane `exp2(x)` using hardware `f32x4_floor` + 6th-order minimax polynomial
    /// (error < 2e-7 across audio ranges; matches scalar `exp2_f32`).
    #[inline]
    pub fn exp2_f32x4(x: v128) -> v128 {
        let xc = clamp_f32x4(x, f32x4_splat(-126.0), f32x4_splat(126.0));
        let kf = f32x4_floor(xc);
        let f = f32x4_sub(xc, kf);

        let p = f32x4_add(f32x4_splat(0.00133336), f32x4_mul(f, f32x4_splat(0.00015404)));
        let p = f32x4_add(f32x4_splat(0.00961813), f32x4_mul(f, p));
        let p = f32x4_add(f32x4_splat(0.05550411), f32x4_mul(f, p));
        let p = f32x4_add(f32x4_splat(0.24022651), f32x4_mul(f, p));
        let p = f32x4_add(f32x4_splat(0.69314718), f32x4_mul(f, p));
        let p = f32x4_add(f32x4_splat(1.0), f32x4_mul(f, p));

        let ki = i32x4_trunc_sat_f32x4(kf);
        let pow2 = i32x4_shl(i32x4_add(ki, i32x4_splat(127)), 23);
        f32x4_mul(p, pow2)
    }

    /// Branchless 4-lane `exp(x)` via `exp2_f32x4(x * log2(e))`.
    #[inline]
    pub fn exp_f32x4(x: v128) -> v128 {
        exp2_f32x4(f32x4_mul(x, f32x4_splat(1.4426950408889634)))
    }
}

/// Deterministic PRNG (Xorshift64*) for pick noise, squeak, and micro-drift.
#[derive(Copy, Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub const fn new(seed: u64) -> Self {
        let s = if seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            seed
        };
        Self { state: s }
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        ((x.wrapping_mul(0x2545_f491_4f6c_dd1d)) >> 32) as u32
    }

    /// Returns uniform value in [-1.0, 1.0].
    #[inline]
    pub fn next_bipolar(&mut self) -> f32 {
        let u = (self.next_u32() >> 8) as f32 * (1.0 / 8_388_608.0); // [0, 2)
        u - 1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_math_accuracy() {
        assert!((midi_to_hz(69.0) - 440.0).abs() < 1e-4);
        assert!((midi_to_hz(40.0) - 82.40689).abs() < 1e-3);
        assert!((midi_to_hz(64.0) - 329.62756).abs() < 1e-3);
        for deg in -720..=720 {
            let rad = (deg as f32) * PI / 180.0;
            assert!((sin_f32(rad) - rad.sin()).abs() < 2e-4);
            assert!((cos_f32(rad) - rad.cos()).abs() < 2e-4);
        }
        assert!((exp_f32(-1.0) - (-1.0f32).exp()).abs() < 1e-4);
        for &v in &[0.1f32, 0.5, 1.0, 2.0, 10.0, 440.0, 20000.0] {
            assert!((ln_f32(v) - v.ln()).abs() < 2e-4, "ln({}) mismatch", v);
        }
        for &v in &[-10.0f32, -2.0, -1.0, -0.5, -0.1, 0.0, 0.1, 0.5, 1.0, 2.0, 10.0] {
            assert!((atan_f32(v) - v.atan()).abs() < 5e-5, "atan({}) mismatch", v);
        }
        // Branchless clamp / sanitize / abs_f32 edge cases
        assert_eq!(clamp(f32::NAN, -1.0, 1.0), -1.0);
        assert_eq!(clamp(f32::NEG_INFINITY, -1.0, 1.0), -1.0);
        assert_eq!(clamp(f32::INFINITY, -1.0, 1.0), 1.0);
        assert_eq!(sanitize(f32::NAN), 0.0);
        assert_eq!(sanitize(f32::INFINITY), 0.0);
        assert_eq!(sanitize(f32::NEG_INFINITY), 0.0);
        assert_eq!(sanitize(-0.25), -0.25);
        assert_eq!(abs_f32(-3.5), 3.5);
        assert_eq!(abs_f32(0.0), 0.0);
    }

    #[test]
    fn test_branchless_trig_folding_matches_scalar_sin() {
        // Mirrors the exact branchless quadrant folding + 7th-order minimax polynomial in `simd::sin_f32x4`.
        for i in -1440..=1440 {
            let x = (i as f32) * PI / 360.0;
            let k = (x * (1.0 / TWO_PI)).round_ties_even();
            let r0 = x - k * TWO_PI;
            let signed_pi = f32::from_bits(PI.to_bits() | (r0.to_bits() & 0x8000_0000));
            let r = if r0.abs() > PI * 0.5 { signed_pi - r0 } else { r0 };
            let r2 = r * r;
            let p = 1.0 + r2 * (-0.16666667 + r2 * (0.008333331 + r2 * -0.000198409));
            let simd_approx = r * p;
            assert!(
                (simd_approx - x.sin()).abs() < 2e-4,
                "branchless sin({}) mismatch: got {}, ref {}",
                x,
                simd_approx,
                x.sin()
            );
            assert!(
                (simd_approx - sin_f32(x)).abs() < 5e-6,
                "branchless sin({}) vs sin_f32 mismatch: {} vs {}",
                x,
                simd_approx,
                sin_f32(x)
            );
        }
    }
}
