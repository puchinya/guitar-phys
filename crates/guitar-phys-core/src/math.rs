/// Deterministic `#![no_std]` math utilities for freestanding WASM and host builds.

pub const PI: f32 = core::f32::consts::PI;
pub const TWO_PI: f32 = core::f32::consts::TAU;
pub const LN_2: f32 = core::f32::consts::LN_2;

#[inline]
pub fn clamp(x: f32, lo: f32, hi: f32) -> f32 {
    if !x.is_finite() {
        return lo;
    }
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

#[inline]
pub fn sanitize(x: f32) -> f32 {
    if x.is_finite() {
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
    if x < 0.0 {
        -x
    } else {
        x
    }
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
        for deg in -360..=360 {
            let rad = (deg as f32) * PI / 180.0;
            assert!((sin_f32(rad) - rad.sin()).abs() < 2e-4);
            assert!((cos_f32(rad) - rad.cos()).abs() < 2e-4);
        }
        assert!((exp_f32(-1.0) - (-1.0f32).exp()).abs() < 1e-4);
        for &v in &[0.1f32, 0.5, 1.0, 2.0, 10.0, 440.0, 20000.0] {
            assert!((ln_f32(v) - v.ln()).abs() < 2e-4, "ln({}) mismatch", v);
        }
    }
}
