use crate::math::{clamp, cos_f32, exp_f32, one_pole_coeff, sanitize, PI, TWO_PI};
use crate::profile::{BodyProfile, BridgeProfile, BODY_MODE_COUNT, BODY_SIMD_GROUPS};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::{f32x4, f32x4_add, f32x4_extract_lane, f32x4_mul, f32x4_splat, f32x4_sub};

const ITD_BUF_LEN: usize = 64;
const ITD_BUF_MASK: usize = ITD_BUF_LEN - 1;
const AP1_LEN: usize = 32;
const AP1_MASK: usize = AP1_LEN - 1;
const AP2_LEN: usize = 64;
const AP2_MASK: usize = AP2_LEN - 1;
const ER_BUF_LEN: usize = 1024;
const ER_BUF_MASK: usize = ER_BUF_LEN - 1;

/// Physical modal nodal-line polarities:
/// Helmholtz air cavity A0 (mode 0) radiates out of phase with main top monopole T(1,1) (mode 1),
/// and higher spruce plate modes alternate polarity across nodal lines to avoid artificial comb notches.
const MODE_POLARITY: [f32; BODY_MODE_COUNT] = [
    -1.0,  1.0, -1.0,  1.0,
    -1.0,  1.0, -1.0,  1.0,
    -1.0,  1.0, -1.0,  1.0,
     1.0, -1.0,  1.0, -1.0,
     1.0, -1.0,  1.0, -1.0,
     1.0, -1.0,  1.0, -1.0,
];

/// 24-mode parallel acoustic guitar body resonator bank (SIMD128 on wasm32, identical scalar fallback)
/// with wood-plate allpass diffuser, dual virtual microphone (soundhole + 12th fret) stereo radiation,
/// and subtle close-mic acoustic room early reflections.
#[derive(Clone)]
pub struct ModalBody {
    sample_rate: f32,
    // 6 groups of 4 modes each
    b0: [[f32; 4]; BODY_SIMD_GROUPS],
    a1: [[f32; 4]; BODY_SIMD_GROUPS],
    a2: [[f32; 4]; BODY_SIMD_GROUPS],
    gain_l: [[f32; 4]; BODY_SIMD_GROUPS],
    gain_r: [[f32; 4]; BODY_SIMD_GROUPS],
    y1: [[f32; 4]; BODY_SIMD_GROUPS],
    y2: [[f32; 4]; BODY_SIMD_GROUPS],
    x1: f32,
    x2: f32,
    // Shaped wooden body-tap lowpass
    tap_lpf_state: f32,
    tap_lpf_a: f32,
    // Wood high-frequency diffuse residual + 2-stage short Schroeder allpass plate diffuser
    res_lpf_state: f32,
    res_lpf_a: f32,
    res_hp_state: f32,
    res_hp_a: f32,
    ap1_buf: [f32; AP1_LEN],
    ap1_write: usize,
    ap1_delay: usize,
    ap2_buf: [f32; AP2_LEN],
    ap2_write: usize,
    ap2_delay: usize,
    // Short stereo ITD delay line for the 12th-fret virtual mic
    itd_buf: [f32; ITD_BUF_LEN],
    itd_write: usize,
    itd_delay_samples: usize,
    // Deterministic FIR close-mic studio early reflections (no feedback -> clean damping)
    er_buf_l: [f32; ER_BUF_LEN],
    er_buf_r: [f32; ER_BUF_LEN],
    er_write: usize,
    er_lpf_l: f32,
    er_lpf_r: f32,
    er_lpf_a: f32,
    er_taps: [usize; 4],
    // Cached config parameters
    body_size: f32,
    air_resonance: f32,
    body_brightness: f32,
    stereo_width: f32,
    mic_blend: f32,
    // Direct + residual gains from bridge profile
    direct_feed_gain: f32,
    body_drive_gain: f32,
    residual_gain: f32,
    body_mix: f32,
    // Output DC blockers (L/R)
    dc_x1_l: f32,
    dc_y1_l: f32,
    dc_x1_r: f32,
    dc_y1_r: f32,
}

impl ModalBody {
    pub const fn new() -> Self {
        Self {
            sample_rate: 48_000.0,
            b0: [[0.0; 4]; BODY_SIMD_GROUPS],
            a1: [[0.0; 4]; BODY_SIMD_GROUPS],
            a2: [[0.0; 4]; BODY_SIMD_GROUPS],
            gain_l: [[0.0; 4]; BODY_SIMD_GROUPS],
            gain_r: [[0.0; 4]; BODY_SIMD_GROUPS],
            y1: [[0.0; 4]; BODY_SIMD_GROUPS],
            y2: [[0.0; 4]; BODY_SIMD_GROUPS],
            x1: 0.0,
            x2: 0.0,
            tap_lpf_state: 0.0,
            tap_lpf_a: 0.92,
            res_lpf_state: 0.0,
            res_lpf_a: 0.5,
            res_hp_state: 0.0,
            res_hp_a: 0.96,
            ap1_buf: [0.0; AP1_LEN],
            ap1_write: 0,
            ap1_delay: 17,
            ap2_buf: [0.0; AP2_LEN],
            ap2_write: 0,
            ap2_delay: 31,
            itd_buf: [0.0; ITD_BUF_LEN],
            itd_write: 0,
            itd_delay_samples: 10,
            er_buf_l: [0.0; ER_BUF_LEN],
            er_buf_r: [0.0; ER_BUF_LEN],
            er_write: 0,
            er_lpf_l: 0.0,
            er_lpf_r: 0.0,
            er_lpf_a: 0.55,
            er_taps: [197, 379, 607, 859],
            body_size: 0.58,
            air_resonance: 0.64,
            body_brightness: 0.52,
            stereo_width: 0.56,
            mic_blend: 0.48,
            direct_feed_gain: 0.34,
            body_drive_gain: 0.92,
            residual_gain: 0.26,
            body_mix: 0.78,
            dc_x1_l: 0.0,
            dc_y1_l: 0.0,
            dc_x1_r: 0.0,
            dc_y1_r: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.y1 = [[0.0; 4]; BODY_SIMD_GROUPS];
        self.y2 = [[0.0; 4]; BODY_SIMD_GROUPS];
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.tap_lpf_state = 0.0;
        self.res_lpf_state = 0.0;
        self.res_hp_state = 0.0;
        self.ap1_buf = [0.0; AP1_LEN];
        self.ap1_write = 0;
        self.ap2_buf = [0.0; AP2_LEN];
        self.ap2_write = 0;
        self.itd_buf = [0.0; ITD_BUF_LEN];
        self.itd_write = 0;
        self.er_buf_l = [0.0; ER_BUF_LEN];
        self.er_buf_r = [0.0; ER_BUF_LEN];
        self.er_write = 0;
        self.er_lpf_l = 0.0;
        self.er_lpf_r = 0.0;
        self.dc_x1_l = 0.0;
        self.dc_y1_l = 0.0;
        self.dc_x1_r = 0.0;
        self.dc_y1_r = 0.0;
    }

    pub fn configure(
        &mut self,
        sample_rate: f32,
        body: &BodyProfile,
        bridge: &BridgeProfile,
        body_size: f32,
        body_mix: f32,
        air_resonance: f32,
        body_brightness: f32,
        stereo_width: f32,
        mic_blend: f32,
    ) {
        self.sample_rate = clamp(sample_rate, 8_000.0, 192_000.0);
        self.body_size = clamp(body_size, 0.0, 1.0);
        self.body_mix = clamp(body_mix, 0.0, 1.0);
        self.air_resonance = clamp(air_resonance, 0.0, 1.0);
        self.body_brightness = clamp(body_brightness, 0.0, 1.0);
        self.stereo_width = clamp(stereo_width, 0.0, 1.0);
        self.mic_blend = clamp(mic_blend, 0.0, 1.0);
        self.direct_feed_gain = bridge.direct_feed_gain;
        self.body_drive_gain = bridge.body_drive_gain;
        self.residual_gain = bridge.residual_gain;

        // Body size scales modal frequencies inversely around 0.55 (+/- 12%)
        let size_freq_scale = 1.0 + (0.55 - self.body_size) * 0.24;

        // Wooden tap shaping (~520 Hz lowpass for warm palm/body thump)
        self.tap_lpf_a = one_pole_coeff(520.0, self.sample_rate);

        // Residual wood LPF (upper shimmer) + gentle highpass (~260 Hz) so residual adds wood air without sub mud
        let res_hz = bridge.residual_lpf_hz * (0.68 + 0.82 * self.body_brightness);
        self.res_lpf_a = one_pole_coeff(res_hz, self.sample_rate);
        self.res_hp_a = one_pole_coeff(260.0, self.sample_rate);

        // Wood-plate short allpass delays (~0.35 ms and ~0.65 ms)
        self.ap1_delay = ((self.sample_rate * 0.00035) as usize).clamp(3, AP1_LEN - 2);
        self.ap2_delay = ((self.sample_rate * 0.00065) as usize).clamp(5, AP2_LEN - 2);

        // Micro ITD between hole mic and 12F mic (~0.24 ms)
        self.itd_delay_samples = ((self.sample_rate * 0.00024) as usize).clamp(1, ITD_BUF_LEN - 2);

        // Subtle close-mic studio early reflections (4.1, 7.9, 12.7, 17.9 ms)
        self.er_taps = [
            ((self.sample_rate * 0.0041) as usize).clamp(8, ER_BUF_LEN - 4),
            ((self.sample_rate * 0.0079) as usize).clamp(16, ER_BUF_LEN - 4),
            ((self.sample_rate * 0.0127) as usize).clamp(24, ER_BUF_LEN - 4),
            ((self.sample_rate * 0.0179) as usize).clamp(32, ER_BUF_LEN - 4),
        ];
        self.er_lpf_a = one_pole_coeff(4200.0, self.sample_rate);

        let nyquist_limit = self.sample_rate * 0.44;
        for m in 0..BODY_MODE_COUNT {
            let g = m / 4;
            let lane = m % 4;
            let freq = clamp(body.mode_freq_hz[m] * size_freq_scale, 40.0, nyquist_limit);
            let q = clamp(body.mode_q[m], 2.0, 45.0);
            let r = clamp(exp_f32(-PI * freq / (q * self.sample_rate)), 0.0, 0.9994);
            let omega = TWO_PI * freq / self.sample_rate;
            let a1 = -2.0 * r * cos_f32(omega);
            let a2 = r * r;

            // Air resonance boost on Helmholtz A0 (mode 0) and subtle coupling on T1,1 (mode 1)
            let air_scale = if m == 0 {
                0.35 + 1.20 * self.air_resonance
            } else if m == 1 {
                0.80 + 0.35 * self.air_resonance
            } else {
                1.0
            };

            // Spectral tilt from body_brightness (pivot near 900 Hz)
            let norm_idx = (m as f32) / ((BODY_MODE_COUNT - 1) as f32);
            let bright_scale = 0.55 + (self.body_brightness * 1.20 - 0.55) * norm_idx + 0.45 * (1.0 - norm_idx);

            // Virtual dual-mic weighting (hole mic vs 12th fret mic)
            let mic_w = body.hole_mic_weight[m] * (1.0 - self.mic_blend)
                + body.neck_mic_weight[m] * self.mic_blend;

            let mode_gain = body.mode_gain[m] * air_scale * bright_scale * mic_w;
            // Normalized bandpass peak gain with physical nodal-line polarity
            let b0 = MODE_POLARITY[m] * (1.0 - r) * mode_gain * 0.46;

            let pan = clamp(body.mode_pan[m] * self.stereo_width, -0.85, 0.85);
            let gl = 0.7071 * (1.0 - pan * 0.65);
            let gr = 0.7071 * (1.0 + pan * 0.65);

            self.b0[g][lane] = b0;
            self.a1[g][lane] = a1;
            self.a2[g][lane] = a2;
            self.gain_l[g][lane] = gl;
            self.gain_r[g][lane] = gr;
        }
    }

    #[inline]
    pub fn process_sample(&mut self, bridge_force: f32, body_tap: f32) -> (f32, f32) {
        let bf = sanitize(bridge_force);
        // Smooth wooden palm/body thump rather than raw digital spike
        self.tap_lpf_state = (1.0 - self.tap_lpf_a) * sanitize(body_tap) + self.tap_lpf_a * self.tap_lpf_state;
        let shaped_tap = self.tap_lpf_state * 1.85;

        let drive = bf * self.body_drive_gain + shaped_tap;
        let x_diff = drive - self.x2;
        self.x2 = self.x1;
        self.x1 = drive;

        let (modal_l, modal_r) = self.eval_modes(x_diff);

        // High-frequency diffuse spruce top-plate residual:
        // Band-limited (260 Hz .. res_hz) + 2-stage short Schroeder allpass to eliminate dry piezo hardness
        self.res_lpf_state = (1.0 - self.res_lpf_a) * bf + self.res_lpf_a * self.res_lpf_state;
        self.res_hp_state = (1.0 - self.res_hp_a) * self.res_lpf_state + self.res_hp_a * self.res_hp_state;
        let res_band = self.res_lpf_state - self.res_hp_state;

        // Stage 1 short allpass (g = 0.46)
        let ap1_rd = self.ap1_buf[self.ap1_write.wrapping_sub(self.ap1_delay) & AP1_MASK];
        let ap1_v = res_band - 0.46 * ap1_rd;
        self.ap1_buf[self.ap1_write] = ap1_v;
        self.ap1_write = (self.ap1_write + 1) & AP1_MASK;
        let ap1_out = ap1_rd + 0.46 * ap1_v;

        // Stage 2 short allpass (g = 0.40)
        let ap2_rd = self.ap2_buf[self.ap2_write.wrapping_sub(self.ap2_delay) & AP2_MASK];
        let ap2_v = ap1_out - 0.40 * ap2_rd;
        self.ap2_buf[self.ap2_write] = ap2_v;
        self.ap2_write = (self.ap2_write + 1) & AP2_MASK;
        let diffused_wood = ap2_rd + 0.40 * ap2_v;

        let residual = diffused_wood * self.residual_gain;

        // Subtle ITD on right channel (12th fret mic perspective)
        let raw_r = modal_r + residual;
        self.itd_buf[self.itd_write] = raw_r;
        let read_idx = self.itd_write.wrapping_sub(self.itd_delay_samples) & ITD_BUF_MASK;
        let delayed_r = self.itd_buf[read_idx];
        self.itd_write = (self.itd_write + 1) & ITD_BUF_MASK;

        let body_l = modal_l + residual;
        let body_r = raw_r * (1.0 - 0.38 * self.stereo_width) + delayed_r * (0.38 * self.stereo_width);

        // Blend gentle diffused direct saddle attack with resonant acoustic body
        let dry_wood = (bf * 0.42 + diffused_wood * 0.58) * self.direct_feed_gain;
        let mix = self.body_mix;
        let base_l = dry_wood * (1.0 - mix * 0.50) + body_l * mix;
        let base_r = dry_wood * (1.0 - mix * 0.50) + body_r * mix;

        // Subtle close-mic studio room early reflections (pure FIR, zero feedback)
        self.er_buf_l[self.er_write] = base_l;
        self.er_buf_r[self.er_write] = base_r;
        let t0 = self.er_taps[0];
        let t1 = self.er_taps[1];
        let t2 = self.er_taps[2];
        let t3 = self.er_taps[3];
        let er_raw_l = 0.36 * self.er_buf_r[self.er_write.wrapping_sub(t0) & ER_BUF_MASK]
            - 0.28 * self.er_buf_l[self.er_write.wrapping_sub(t1) & ER_BUF_MASK]
            + 0.22 * self.er_buf_r[self.er_write.wrapping_sub(t2) & ER_BUF_MASK]
            - 0.16 * self.er_buf_l[self.er_write.wrapping_sub(t3) & ER_BUF_MASK];
        let er_raw_r = -0.34 * self.er_buf_l[self.er_write.wrapping_sub(t0 + 19) & ER_BUF_MASK]
            + 0.27 * self.er_buf_r[self.er_write.wrapping_sub(t1 + 29) & ER_BUF_MASK]
            - 0.21 * self.er_buf_l[self.er_write.wrapping_sub(t2 + 37) & ER_BUF_MASK]
            + 0.15 * self.er_buf_r[self.er_write.wrapping_sub(t3 + 43) & ER_BUF_MASK];
        self.er_write = (self.er_write + 1) & ER_BUF_MASK;

        self.er_lpf_l = (1.0 - self.er_lpf_a) * er_raw_l + self.er_lpf_a * self.er_lpf_l;
        self.er_lpf_r = (1.0 - self.er_lpf_a) * er_raw_r + self.er_lpf_a * self.er_lpf_r;
        let er_wet = 0.13 * (0.45 + 0.55 * self.stereo_width);

        let out_l = base_l + self.er_lpf_l * er_wet;
        let out_r = base_r + self.er_lpf_r * er_wet;

        // First-order DC blocker (~18 Hz @ 48 kHz)
        let dc_r = 0.9975;
        let yl = out_l - self.dc_x1_l + dc_r * self.dc_y1_l;
        self.dc_x1_l = out_l;
        self.dc_y1_l = sanitize(yl);

        let yr = out_r - self.dc_x1_r + dc_r * self.dc_y1_r;
        self.dc_x1_r = out_r;
        self.dc_y1_r = sanitize(yr);

        (self.dc_y1_l, self.dc_y1_r)
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[inline]
    fn eval_modes(&mut self, x_diff: f32) -> (f32, f32) {
        let vx = f32x4_splat(x_diff);
        let mut acc_l = f32x4_splat(0.0);
        let mut acc_r = f32x4_splat(0.0);
        for g in 0..BODY_SIMD_GROUPS {
            let b0 = f32x4(self.b0[g][0], self.b0[g][1], self.b0[g][2], self.b0[g][3]);
            let a1 = f32x4(self.a1[g][0], self.a1[g][1], self.a1[g][2], self.a1[g][3]);
            let a2 = f32x4(self.a2[g][0], self.a2[g][1], self.a2[g][2], self.a2[g][3]);
            let y1 = f32x4(self.y1[g][0], self.y1[g][1], self.y1[g][2], self.y1[g][3]);
            let y2 = f32x4(self.y2[g][0], self.y2[g][1], self.y2[g][2], self.y2[g][3]);

            // y = b0 * x_diff - a1 * y1 - a2 * y2
            let y = f32x4_sub(f32x4_sub(f32x4_mul(b0, vx), f32x4_mul(a1, y1)), f32x4_mul(a2, y2));

            let gl = f32x4(
                self.gain_l[g][0],
                self.gain_l[g][1],
                self.gain_l[g][2],
                self.gain_l[g][3],
            );
            let gr = f32x4(
                self.gain_r[g][0],
                self.gain_r[g][1],
                self.gain_r[g][2],
                self.gain_r[g][3],
            );
            acc_l = f32x4_add(acc_l, f32x4_mul(y, gl));
            acc_r = f32x4_add(acc_r, f32x4_mul(y, gr));

            self.y2[g] = self.y1[g];
            self.y1[g] = [
                f32x4_extract_lane::<0>(y),
                f32x4_extract_lane::<1>(y),
                f32x4_extract_lane::<2>(y),
                f32x4_extract_lane::<3>(y),
            ];
        }
        let sum_l = f32x4_extract_lane::<0>(acc_l)
            + f32x4_extract_lane::<1>(acc_l)
            + f32x4_extract_lane::<2>(acc_l)
            + f32x4_extract_lane::<3>(acc_l);
        let sum_r = f32x4_extract_lane::<0>(acc_r)
            + f32x4_extract_lane::<1>(acc_r)
            + f32x4_extract_lane::<2>(acc_r)
            + f32x4_extract_lane::<3>(acc_r);
        (sum_l, sum_r)
    }

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    #[inline]
    fn eval_modes(&mut self, x_diff: f32) -> (f32, f32) {
        let mut sum_l = 0.0f32;
        let mut sum_r = 0.0f32;
        for g in 0..BODY_SIMD_GROUPS {
            for lane in 0..4 {
                let y = self.b0[g][lane] * x_diff
                    - self.a1[g][lane] * self.y1[g][lane]
                    - self.a2[g][lane] * self.y2[g][lane];
                self.y2[g][lane] = self.y1[g][lane];
                self.y1[g][lane] = y;
                sum_l += y * self.gain_l[g][lane];
                sum_r += y * self.gain_r[g][lane];
            }
        }
        (sum_l, sum_r)
    }

    pub fn energy(&self) -> f32 {
        let mut e = self.res_lpf_state * self.res_lpf_state;
        for g in 0..BODY_SIMD_GROUPS {
            for lane in 0..4 {
                let v = self.y1[g][lane];
                e += v * v;
            }
        }
        e
    }
}
