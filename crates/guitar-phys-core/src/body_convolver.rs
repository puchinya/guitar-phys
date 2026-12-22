use crate::generated_body_irs::{BodyIrData, BODY_IR_LEN};
use crate::math::{clamp, cos_f32, exp_f32, one_pole_coeff, sanitize, sin_f32, TWO_PI};
use crate::profile::BridgeProfile;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::{f32x4, f32x4_add, f32x4_extract_lane, f32x4_mul, f32x4_splat};

const PART_LEN: usize = 128;
const FFT_LEN: usize = 256;
const FREQ_BINS: usize = FFT_LEN / 2 + 1; // 129 Hermitian bins
const TAIL_PARTS: usize = (BODY_IR_LEN / PART_LEN) - 1; // 31 tail partitions for 4096-tap (85.3ms) IR
const FDN_BUF_LEN: usize = 3584; // holds up to 74 ms @ 48 kHz (37 ms @ 96 kHz) per Hadamard FDN room line
const DIFF1_LEN: usize = 384; // ~3.1 ms input diffuser allpass stage 1
const DIFF2_LEN: usize = 640; // ~5.4 ms input diffuser allpass stage 2
const DIFF3_LEN: usize = 896; // ~7.9 ms input diffuser allpass stage 3
const ER_BUF_LEN: usize = 2048; // ~42 ms stereo early-reflection tapped delay line (power of 2)
const ER_BUF_MASK: usize = ER_BUF_LEN - 1;

/// Zero-latency, block-size-invariant 2048-sample (42.7 ms @ 48 kHz) stereo acoustic guitar Body IR
/// convolver with real-time parametric body tone controls (`air_resonance`, `body_size`,
/// `body_brightness`, `mic_blend`, `stereo_width`, `body_mix`).
///
/// Architecture:
/// - Partition 0 (taps 0..128): direct time-domain dot product over a doubled contiguous ring
///   buffer using WASM `simd128` `f32x4` (32 SIMD FMAs per sample per channel) -> 0 samples latency.
/// - Partitions 1..16 (taps 128..2048): 256-point radix-2 FFT overlap-save partitioned convolution
///   triggered once every 128 input samples -> bit-identical output for ANY host block size.
#[derive(Clone)]
pub struct BodyConvolver {
    sample_rate: f32,
    loaded_profile_id: u32,
    loaded_sr: f32,
    loaded_body_size: f32,

    // Precomputed 256-point FFT half-length twiddle factors
    tw_cos: [f32; PART_LEN],
    tw_sin: [f32; PART_LEN],
    twiddles_ready: bool,

    // Partition 0 time-reversed taps for contiguous SIMD dot product
    h0_rev_l: [f32; PART_LEN],
    h0_rev_r: [f32; PART_LEN],

    // Tail partitions (1..16) frequency-domain IR spectra (15 x 129 complex bins)
    ir_re_l: [[f32; FREQ_BINS]; TAIL_PARTS],
    ir_im_l: [[f32; FREQ_BINS]; TAIL_PARTS],
    ir_re_r: [[f32; FREQ_BINS]; TAIL_PARTS],
    ir_im_r: [[f32; FREQ_BINS]; TAIL_PARTS],

    // Doubled 128-sample input ring buffer for zero-wrap Partition 0 dot product
    hist: [f32; FFT_LEN],
    hist_w: usize,

    // Overlap-save input staging & frequency delay line (15 x 129 complex bins)
    prev_in: [f32; PART_LEN],
    curr_in: [f32; PART_LEN],
    block_pos: usize,
    fdl_re: [[f32; FREQ_BINS]; TAIL_PARTS],
    fdl_im: [[f32; FREQ_BINS]; TAIL_PARTS],
    fdl_head: usize,

    // Precomputed tail output for the current 128-sample span
    tail_l: [f32; PART_LEN],
    tail_r: [f32; PART_LEN],

    // 2-stage smooth wooden body-tap lowpass shaper (~380 Hz, C1-smooth rise -> zero 1-sample tap kink!)
    tap_lpf_state: f32,
    tap_lpf_state2: f32,
    tap_lpf_a: f32,

    // Real-time parametric Helmholtz A0 peaking trim biquad (L/R)
    air_b0: f32,
    air_b1: f32,
    air_b2: f32,
    air_a1: f32,
    air_a2: f32,
    air_x1_l: f32,
    air_x2_l: f32,
    air_y1_l: f32,
    air_y2_l: f32,
    air_x1_r: f32,
    air_x2_r: f32,
    air_y1_r: f32,
    air_y2_r: f32,

    // Real-time high-shelf brightness tilt state (L/R)
    shelf_a: f32,
    shelf_gain: f32,
    shelf_lp_l: f32,
    shelf_lp_r: f32,

    // Cached & per-sample smoothed gains/blend parameters (zipper-free real-time automation)
    body_drive_gain: f32,
    direct_feed_gain: f32,
    body_mix_target: f32,
    body_mix: f32,
    stereo_width_target: f32,
    stereo_width: f32,
    mic_blend_target: f32,
    mic_blend: f32,
    room_mix_target: f32,
    room_mix: f32,
    room_size: f32,
    shelf_gain_target: f32,
    param_slew: f32,
    params_initialized: bool,

    // Output DC blockers (L/R) — sample-rate-calibrated ~18 Hz
    dc_r: f32,
    dc_x1_l: f32,
    dc_y1_l: f32,
    dc_x1_r: f32,
    dc_y1_r: f32,

    // 3-stage Schroeder allpass diffuser + modulated 4-channel Hadamard FDN warm wooden studio room
    // (smears static comb spikes completely; RT60 ~0.40s, silky 1.45 kHz warm wood absorption)
    diff1_l: [f32; DIFF1_LEN],
    diff1_r: [f32; DIFF1_LEN],
    diff1_idx: usize,
    diff1_len: usize,
    diff2_l: [f32; DIFF2_LEN],
    diff2_r: [f32; DIFF2_LEN],
    diff2_idx: usize,
    diff2_len: usize,
    diff3_l: [f32; DIFF3_LEN],
    diff3_r: [f32; DIFF3_LEN],
    diff3_idx: usize,
    diff3_len: usize,
    fdn_buf: [[f32; FDN_BUF_LEN]; 4],
    fdn_idx: [usize; 4],
    fdn_len: [usize; 4],
    fdn_gain: [f32; 4],
    fdn_lp: [f32; 4],
    fdn_mod_phase: [f32; 4],
    fdn_mod_inc: [f32; 4],
    fdn_lp_a: f32,
    fdn_in_lp_l: f32,
    fdn_in_lp_r: f32,
    fdn_in_lp_a: f32,
    fdn_hp_l: f32,
    fdn_hp_r: f32,
    fdn_hp_a: f32,

    // 6-tap asymmetric wooden-studio Early Reflections (3.7..14.7 ms condenser-mic 3D depth)
    er_buf_l: [f32; ER_BUF_LEN],
    er_buf_r: [f32; ER_BUF_LEN],
    er_idx: usize,
    er_taps_l: [usize; 3],
    er_taps_r: [usize; 3],
    er_lp_l: f32,
    er_lp_r: f32,
    er_lp_a: f32,

    // Running acoustic energy estimate for auto-sleep / metrics (sample-rate calibrated)
    energy_a: f32,
    out_energy: f32,
}

impl BodyConvolver {
    pub const fn new() -> Self {
        Self {
            sample_rate: 48_000.0,
            loaded_profile_id: 0,
            loaded_sr: 0.0,
            loaded_body_size: -1.0,
            tw_cos: [0.0; PART_LEN],
            tw_sin: [0.0; PART_LEN],
            twiddles_ready: false,
            h0_rev_l: [0.0; PART_LEN],
            h0_rev_r: [0.0; PART_LEN],
            ir_re_l: [[0.0; FREQ_BINS]; TAIL_PARTS],
            ir_im_l: [[0.0; FREQ_BINS]; TAIL_PARTS],
            ir_re_r: [[0.0; FREQ_BINS]; TAIL_PARTS],
            ir_im_r: [[0.0; FREQ_BINS]; TAIL_PARTS],
            hist: [0.0; FFT_LEN],
            hist_w: 0,
            prev_in: [0.0; PART_LEN],
            curr_in: [0.0; PART_LEN],
            block_pos: 0,
            fdl_re: [[0.0; FREQ_BINS]; TAIL_PARTS],
            fdl_im: [[0.0; FREQ_BINS]; TAIL_PARTS],
            fdl_head: 0,
            tail_l: [0.0; PART_LEN],
            tail_r: [0.0; PART_LEN],
            tap_lpf_state: 0.0,
            tap_lpf_state2: 0.0,
            tap_lpf_a: 0.94,
            air_b0: 1.0,
            air_b1: 0.0,
            air_b2: 0.0,
            air_a1: 0.0,
            air_a2: 0.0,
            air_x1_l: 0.0,
            air_x2_l: 0.0,
            air_y1_l: 0.0,
            air_y2_l: 0.0,
            air_x1_r: 0.0,
            air_x2_r: 0.0,
            air_y1_r: 0.0,
            air_y2_r: 0.0,
            shelf_a: 0.72,
            shelf_gain: 0.0,
            shelf_lp_l: 0.0,
            shelf_lp_r: 0.0,
            body_drive_gain: 0.90,
            direct_feed_gain: 0.22,
            body_mix_target: 0.84,
            body_mix: 0.84,
            stereo_width_target: 0.62,
            stereo_width: 0.62,
            mic_blend_target: 0.54,
            mic_blend: 0.54,
            room_mix_target: 0.35,
            room_mix: 0.35,
            room_size: 0.45,
            shelf_gain_target: 0.0,
            param_slew: 0.008,
            params_initialized: false,
            dc_r: 0.9975,
            dc_x1_l: 0.0,
            dc_y1_l: 0.0,
            dc_x1_r: 0.0,
            dc_y1_r: 0.0,
            diff1_l: [0.0; DIFF1_LEN],
            diff1_r: [0.0; DIFF1_LEN],
            diff1_idx: 0,
            diff1_len: 149,
            diff2_l: [0.0; DIFF2_LEN],
            diff2_r: [0.0; DIFF2_LEN],
            diff2_idx: 0,
            diff2_len: 257,
            diff3_l: [0.0; DIFF3_LEN],
            diff3_r: [0.0; DIFF3_LEN],
            diff3_idx: 0,
            diff3_len: 379,
            fdn_buf: [[0.0; FDN_BUF_LEN]; 4],
            fdn_idx: [0; 4],
            fdn_len: [887, 1223, 1607, 2081],
            fdn_gain: [0.70, 0.63, 0.54, 0.45],
            fdn_lp: [0.0; 4],
            fdn_mod_phase: [0.0, 1.5707964, 3.1415927, 4.712389],
            fdn_mod_inc: [0.000030, 0.000040, 0.000048, 0.000056],
            fdn_lp_a: 0.82,
            fdn_in_lp_l: 0.0,
            fdn_in_lp_r: 0.0,
            fdn_in_lp_a: 0.80,
            fdn_hp_l: 0.0,
            fdn_hp_r: 0.0,
            fdn_hp_a: 0.98,
            er_buf_l: [0.0; ER_BUF_LEN],
            er_buf_r: [0.0; ER_BUF_LEN],
            er_idx: 0,
            er_taps_l: [179, 353, 581],
            er_taps_r: [233, 439, 709],
            er_lp_l: 0.0,
            er_lp_r: 0.0,
            er_lp_a: 0.46,
            energy_a: 0.992,
            out_energy: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.hist = [0.0; FFT_LEN];
        self.hist_w = 0;
        self.prev_in = [0.0; PART_LEN];
        self.curr_in = [0.0; PART_LEN];
        self.block_pos = 0;
        self.fdl_re = [[0.0; FREQ_BINS]; TAIL_PARTS];
        self.fdl_im = [[0.0; FREQ_BINS]; TAIL_PARTS];
        self.fdl_head = 0;
        self.tail_l = [0.0; PART_LEN];
        self.tail_r = [0.0; PART_LEN];
        self.tap_lpf_state = 0.0;
        self.tap_lpf_state2 = 0.0;
        self.air_x1_l = 0.0;
        self.air_x2_l = 0.0;
        self.air_y1_l = 0.0;
        self.air_y2_l = 0.0;
        self.air_x1_r = 0.0;
        self.air_x2_r = 0.0;
        self.air_y1_r = 0.0;
        self.air_y2_r = 0.0;
        self.shelf_lp_l = 0.0;
        self.shelf_lp_r = 0.0;
        self.dc_x1_l = 0.0;
        self.dc_y1_l = 0.0;
        self.dc_x1_r = 0.0;
        self.dc_y1_r = 0.0;
        self.diff1_l = [0.0; DIFF1_LEN];
        self.diff1_r = [0.0; DIFF1_LEN];
        self.diff1_idx = 0;
        self.diff2_l = [0.0; DIFF2_LEN];
        self.diff2_r = [0.0; DIFF2_LEN];
        self.diff2_idx = 0;
        self.diff3_l = [0.0; DIFF3_LEN];
        self.diff3_r = [0.0; DIFF3_LEN];
        self.diff3_idx = 0;
        self.fdn_buf = [[0.0; FDN_BUF_LEN]; 4];
        self.fdn_idx = [0; 4];
        self.fdn_lp = [0.0; 4];
        self.fdn_mod_phase = [0.0, 1.5707964, 3.1415927, 4.712389];
        self.fdn_in_lp_l = 0.0;
        self.fdn_in_lp_r = 0.0;
        self.fdn_hp_l = 0.0;
        self.fdn_hp_r = 0.0;
        self.er_buf_l = [0.0; ER_BUF_LEN];
        self.er_buf_r = [0.0; ER_BUF_LEN];
        self.er_idx = 0;
        self.er_lp_l = 0.0;
        self.er_lp_r = 0.0;
        self.out_energy = 0.0;
    }

    fn ensure_twiddles(&mut self) {
        if self.twiddles_ready {
            return;
        }
        for k in 0..PART_LEN {
            let angle = -TWO_PI * (k as f32) / (FFT_LEN as f32);
            self.tw_cos[k] = cos_f32(angle);
            self.tw_sin[k] = sin_f32(angle);
        }
        self.twiddles_ready = true;
    }

    /// In-place 256-point radix-2 Cooley-Tukey FFT using precomputed twiddle factors.
    #[inline]
    fn fft256(&self, re: &mut [f32; FFT_LEN], im: &mut [f32; FFT_LEN], inverse: bool) {
        // Bit-reversal permutation
        let mut j = 0usize;
        for i in 1..FFT_LEN {
            let mut bit = FFT_LEN >> 1;
            while (j & bit) != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }

        let mut len = 2usize;
        let mut step = PART_LEN; // FFT_LEN / 2
        while len <= FFT_LEN {
            let half = len >> 1;
            let mut i = 0usize;
            while i < FFT_LEN {
                let mut tw_idx = 0usize;
                for k in 0..half {
                    let wr = self.tw_cos[tw_idx];
                    let wi = if inverse {
                        -self.tw_sin[tw_idx]
                    } else {
                        self.tw_sin[tw_idx]
                    };
                    let idx1 = i + k;
                    let idx2 = idx1 + half;
                    let vr = re[idx2] * wr - im[idx2] * wi;
                    let vi = re[idx2] * wi + im[idx2] * wr;
                    re[idx2] = re[idx1] - vr;
                    im[idx2] = im[idx1] - vi;
                    re[idx1] += vr;
                    im[idx1] += vi;
                    tw_idx += step;
                }
                i += len;
            }
            len <<= 1;
            step >>= 1;
        }

        if inverse {
            let inv_n = 1.0f32 / (FFT_LEN as f32);
            for i in 0..FFT_LEN {
                re[i] *= inv_n;
                im[i] *= inv_n;
            }
        }
    }

    /// Load & partition a 48 kHz `BodyIrData` with band-limited Hann-windowed sinc resampling
    /// (supports arbitrary sample rates AND `body_size` physical mode-frequency scaling!).
    pub fn load_ir(&mut self, profile_id: u32, ir: &BodyIrData, sample_rate: f32) {
        self.load_ir_sized(profile_id, ir, sample_rate, 0.56);
    }

    pub fn load_ir_sized(
        &mut self,
        profile_id: u32,
        ir: &BodyIrData,
        sample_rate: f32,
        body_size: f32,
    ) {
        let sr = clamp(sample_rate, 8_000.0, 192_000.0);
        let bs = clamp(body_size, 0.0, 1.0);
        if self.loaded_profile_id == profile_id
            && (self.loaded_sr - sr).abs() < 1.0
            && (self.loaded_body_size - bs).abs() < 0.002
            && self.twiddles_ready
        {
            return;
        }
        self.ensure_twiddles();
        self.loaded_profile_id = profile_id;
        self.loaded_sr = sr;
        self.loaded_body_size = bs;

        // Body size warps the entire ~375-mode body IR time scale around 0.56 neutral:
        // smaller parlor body (0.0) -> +9% higher modes; larger jumbo body (1.0) -> -7% deeper modes.
        let size_warp = 1.0 + (0.56 - bs) * 0.16;
        let ratio = (48_000.0 / sr) * size_warp;
        let gain_corr = clamp(ratio, 0.5, 1.5); // preserve passband energy across SR & size warp
        let scale = ir.scale * gain_corr;
        let exact_unity = (ratio - 1.0).abs() < 1e-4;
        // Band-limited sinc cutoff when downsampling (ratio > 1.0) prevents HF aliasing at 44.1 kHz
        let fc = if ratio > 1.0 { 0.96 / ratio } else { 1.0 };

        let sample_at = |src: &[i16; BODY_IR_LEN], n: usize| -> f32 {
            if exact_unity {
                return if n < BODY_IR_LEN {
                    (src[n] as f32) * scale
                } else {
                    0.0
                };
            }
            let pos = (n as f32) * ratio;
            let center = pos as i32;
            if center < -4 || center >= (BODY_IR_LEN as i32) + 4 {
                return 0.0;
            }
            // 8-tap Hann-windowed sinc interpolation (radius R = 4 -> clean stopband, zero aliasing)
            const RADIUS: i32 = 4;
            let mut acc = 0.0f32;
            let mut w_sum = 0.0f32;
            for k in (center - RADIUS + 1)..=(center + RADIUS) {
                if k < 0 || k >= BODY_IR_LEN as i32 {
                    continue;
                }
                let d = pos - (k as f32);
                let ad = if d < 0.0 { -d } else { d };
                if ad >= RADIUS as f32 {
                    continue;
                }
                let win = 0.5 * (1.0 + cos_f32(core::f32::consts::PI * d / (RADIUS as f32)));
                let sinc = if ad < 1e-5 {
                    fc
                } else {
                    let arg = core::f32::consts::PI * fc * d;
                    sin_f32(arg) / (core::f32::consts::PI * d)
                };
                let w = sinc * win;
                acc += (src[k as usize] as f32) * w;
                w_sum += w;
            }
            if w_sum.abs() > 1e-6 {
                (acc / w_sum) * scale
            } else {
                0.0
            }
        };

        // Partition 0 (time-reversed for contiguous dot product)
        for k in 0..PART_LEN {
            self.h0_rev_l[PART_LEN - 1 - k] = sample_at(&ir.left, k);
            self.h0_rev_r[PART_LEN - 1 - k] = sample_at(&ir.right, k);
        }

        // Tail partitions 1..16 -> zero-padded 256-point FFT
        let mut re = [0.0f32; FFT_LEN];
        let mut im = [0.0f32; FFT_LEN];
        for p in 0..TAIL_PARTS {
            let base = (p + 1) * PART_LEN;
            // Left channel partition
            for k in 0..PART_LEN {
                re[k] = sample_at(&ir.left, base + k);
                im[k] = 0.0;
            }
            for k in PART_LEN..FFT_LEN {
                re[k] = 0.0;
                im[k] = 0.0;
            }
            self.fft256(&mut re, &mut im, false);
            for b in 0..FREQ_BINS {
                self.ir_re_l[p][b] = re[b];
                self.ir_im_l[p][b] = im[b];
            }

            // Right channel partition
            for k in 0..PART_LEN {
                re[k] = sample_at(&ir.right, base + k);
                im[k] = 0.0;
            }
            for k in PART_LEN..FFT_LEN {
                re[k] = 0.0;
                im[k] = 0.0;
            }
            self.fft256(&mut re, &mut im, false);
            for b in 0..FREQ_BINS {
                self.ir_re_r[p][b] = re[b];
                self.ir_im_r[p][b] = im[b];
            }
        }
    }

    /// Lightweight update for fast sample-accurate automated parameters (zero FFT/biquad/FDN rebuild!).
    pub fn set_fast_params(
        &mut self,
        body_mix: f32,
        body_brightness: f32,
        stereo_width: f32,
        mic_blend: f32,
        room_mix: f32,
    ) {
        self.body_mix_target = clamp(body_mix, 0.0, 1.0);
        self.stereo_width_target = clamp(stereo_width, 0.0, 1.0);
        self.mic_blend_target = clamp(mic_blend, 0.0, 1.0);
        self.room_mix_target = clamp(room_mix, 0.0, 1.0);
        self.shelf_gain_target = (clamp(body_brightness, 0.0, 1.0) - 0.60) * 0.72;
        if !self.params_initialized {
            self.body_mix = self.body_mix_target;
            self.stereo_width = self.stereo_width_target;
            self.mic_blend = self.mic_blend_target;
            self.room_mix = self.room_mix_target;
            self.shelf_gain = self.shelf_gain_target;
            self.params_initialized = true;
        }
    }

    /// Update only the Helmholtz A0 air-resonance trim biquad without touching IR or FDN delays.
    pub fn update_air_filter(&mut self, body_size: f32, air_resonance: f32) {
        let air_freq = clamp(100.0 * (1.0 + (0.55 - clamp(body_size, 0.0, 1.0)) * 0.28), 65.0, 160.0);
        let air_db = (clamp(air_resonance, 0.0, 1.0) - 0.52) * 8.4;
        let a_lin = exp_f32(air_db * 0.057564627); // 10^(dB/40)
        let w0 = TWO_PI * air_freq / self.sample_rate;
        let cos_w0 = cos_f32(w0);
        let alpha = sin_f32(w0) / (2.0 * 3.2);
        let b0 = 1.0 + alpha * a_lin;
        let b1 = -2.0 * cos_w0;
        let b2 = 1.0 - alpha * a_lin;
        let a0 = 1.0 + alpha / a_lin;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha / a_lin;
        let inv_a0 = 1.0 / a0;
        self.air_b0 = b0 * inv_a0;
        self.air_b1 = b1 * inv_a0;
        self.air_b2 = b2 * inv_a0;
        self.air_a1 = a1 * inv_a0;
        self.air_a2 = a2 * inv_a0;
    }

    pub fn configure(
        &mut self,
        sample_rate: f32,
        profile_id: u32,
        ir: &BodyIrData,
        bridge: &BridgeProfile,
        body_size: f32,
        body_mix: f32,
        air_resonance: f32,
        body_brightness: f32,
        stereo_width: f32,
        mic_blend: f32,
        room_mix: f32,
        room_size: f32,
    ) {
        self.sample_rate = clamp(sample_rate, 8_000.0, 192_000.0);
        self.load_ir_sized(profile_id, ir, self.sample_rate, body_size);

        self.body_drive_gain = bridge.body_drive_gain;
        self.direct_feed_gain = bridge.direct_feed_gain * 0.55; // Subtle tactile saddle attack only; IR carries main wood body
        self.room_size = clamp(room_size, 0.0, 1.0);
        self.param_slew = 1.0 - one_pole_coeff(45.0, self.sample_rate); // ~3.5 ms zipper-free smoothing
        self.dc_r = clamp(exp_f32(-TWO_PI * 18.0 / self.sample_rate), 0.985, 0.9996);
        self.energy_a = one_pole_coeff(61.0, self.sample_rate);

        self.set_fast_params(body_mix, body_brightness, stereo_width, mic_blend, room_mix);
        // Snap immediately on full configure (profile/prepare) so initial note has exact tone
        self.body_mix = self.body_mix_target;
        self.stereo_width = self.stereo_width_target;
        self.mic_blend = self.mic_blend_target;
        self.room_mix = self.room_mix_target;
        self.shelf_gain = self.shelf_gain_target;
        self.params_initialized = true;

        // Warm wooden palm/body thump shaper (~390 Hz)
        self.tap_lpf_a = one_pole_coeff(390.0, self.sample_rate);

        // Parametric Helmholtz A0 air-cavity trim biquad
        self.update_air_filter(body_size, air_resonance);

        // Smooth high-shelf tilt around 2.1 kHz driven by body_brightness (0.60 neutral)
        self.shelf_a = one_pole_coeff(2100.0, self.sample_rate);

        // 3-stage input diffuser + modulated 4-channel Hadamard FDN warm wooden studio room
        // Scaled smoothly by `room_size` (0.0 = tight booth 0.20s, 0.45 = warm studio 0.36s, 1.0 = concert hall 0.95s)
        let rsz = self.room_size;
        let delay_scale = 0.70 + 0.62 * rsz;
        let rt60_sec = 0.19 + 0.24 * rsz + 0.52 * rsz * rsz;
        let fdn_damp_hz = 1150.0 + 1150.0 * rsz;

        self.diff1_len = ((0.00311 * delay_scale * self.sample_rate) as usize).clamp(16, DIFF1_LEN - 2);
        self.diff2_len = ((0.00537 * delay_scale * self.sample_rate) as usize).clamp(24, DIFF2_LEN - 2);
        self.diff3_len = ((0.00789 * delay_scale * self.sample_rate) as usize).clamp(32, DIFF3_LEN - 2);
        if self.diff1_idx >= self.diff1_len { self.diff1_idx = 0; }
        if self.diff2_idx >= self.diff2_len { self.diff2_idx = 0; }
        if self.diff3_idx >= self.diff3_len { self.diff3_idx = 0; }
        let base_delays: [f32; 4] = [0.01848, 0.02548, 0.03348, 0.04335];
        let mod_rates_hz: [f32; 4] = [0.23, 0.31, 0.37, 0.43];
        for k in 0..4 {
            let d = ((base_delays[k] * delay_scale * self.sample_rate) as usize).clamp(64, FDN_BUF_LEN - 16);
            self.fdn_len[k] = d;
            if self.fdn_idx[k] >= d {
                self.fdn_idx[k] = 0;
            }
            self.fdn_gain[k] = clamp(exp_f32(-6.907755 * (d as f32) / (rt60_sec * self.sample_rate)), 0.15, 0.90);
            self.fdn_mod_inc[k] = TWO_PI * mod_rates_hz[k] / self.sample_rate;
        }
        self.fdn_lp_a = one_pole_coeff(fdn_damp_hz, self.sample_rate);
        self.fdn_in_lp_a = one_pole_coeff(fdn_damp_hz + 350.0, self.sample_rate);
        self.fdn_hp_a = one_pole_coeff(130.0, self.sample_rate);

        // Calibrate asymmetric condenser-mic stereo Early Reflections (3.7..14.7 ms scaled by room_size)
        let er_scale = 0.76 + 0.52 * rsz;
        let er_sec_l: [f32; 3] = [0.00371, 0.00733, 0.01211];
        let er_sec_r: [f32; 3] = [0.00487, 0.00913, 0.01477];
        for k in 0..3 {
            self.er_taps_l[k] = ((er_sec_l[k] * er_scale * self.sample_rate) as usize).clamp(16, ER_BUF_LEN - 4);
            self.er_taps_r[k] = ((er_sec_r[k] * er_scale * self.sample_rate) as usize).clamp(16, ER_BUF_LEN - 4);
        }
        self.er_lp_a = one_pole_coeff(5800.0, self.sample_rate);
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[inline]
    fn dot128_stereo(&self, start: usize) -> (f32, f32) {
        let mut acc_l = f32x4_splat(0.0);
        let mut acc_r = f32x4_splat(0.0);
        let mut i = 0usize;
        while i < PART_LEN {
            let s = start + i;
            let vx = f32x4(self.hist[s], self.hist[s + 1], self.hist[s + 2], self.hist[s + 3]);
            let vl = f32x4(
                self.h0_rev_l[i],
                self.h0_rev_l[i + 1],
                self.h0_rev_l[i + 2],
                self.h0_rev_l[i + 3],
            );
            let vr = f32x4(
                self.h0_rev_r[i],
                self.h0_rev_r[i + 1],
                self.h0_rev_r[i + 2],
                self.h0_rev_r[i + 3],
            );
            acc_l = f32x4_add(acc_l, f32x4_mul(vx, vl));
            acc_r = f32x4_add(acc_r, f32x4_mul(vx, vr));
            i += 4;
        }
        let sl = f32x4_extract_lane::<0>(acc_l)
            + f32x4_extract_lane::<1>(acc_l)
            + f32x4_extract_lane::<2>(acc_l)
            + f32x4_extract_lane::<3>(acc_l);
        let sr = f32x4_extract_lane::<0>(acc_r)
            + f32x4_extract_lane::<1>(acc_r)
            + f32x4_extract_lane::<2>(acc_r)
            + f32x4_extract_lane::<3>(acc_r);
        (sl, sr)
    }

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    #[inline]
    fn dot128_stereo(&self, start: usize) -> (f32, f32) {
        let mut sl = 0.0f32;
        let mut sr = 0.0f32;
        for i in 0..PART_LEN {
            let x = self.hist[start + i];
            sl += x * self.h0_rev_l[i];
            sr += x * self.h0_rev_r[i];
        }
        (sl, sr)
    }

    /// Compute the next 128 samples of tail convolution (taps 128..2048) via 256-pt overlap-save FFT.
    fn compute_tail_block(&mut self) {
        let mut re = [0.0f32; FFT_LEN];
        let mut im = [0.0f32; FFT_LEN];
        for i in 0..PART_LEN {
            re[i] = self.prev_in[i];
            re[PART_LEN + i] = self.curr_in[i];
        }
        self.fft256(&mut re, &mut im, false);

        // Push current block spectrum into frequency delay line
        let head = self.fdl_head;
        for b in 0..FREQ_BINS {
            self.fdl_re[head][b] = re[b];
            self.fdl_im[head][b] = im[b];
        }

        // Complex MAC across all 15 tail partitions (p = 0..15 corresponds to taps (p+1)*128 .. (p+2)*128)
        let mut acc_re_l = [0.0f32; FREQ_BINS];
        let mut acc_im_l = [0.0f32; FREQ_BINS];
        let mut acc_re_r = [0.0f32; FREQ_BINS];
        let mut acc_im_r = [0.0f32; FREQ_BINS];

        for p in 0..TAIL_PARTS {
            let fdl_idx = if head >= p {
                head - p
            } else {
                head + TAIL_PARTS - p
            };
            let x_re = &self.fdl_re[fdl_idx];
            let x_im = &self.fdl_im[fdl_idx];
            let hl_re = &self.ir_re_l[p];
            let hl_im = &self.ir_im_l[p];
            let hr_re = &self.ir_re_r[p];
            let hr_im = &self.ir_im_r[p];

            for b in 0..FREQ_BINS {
                let xr = x_re[b];
                let xi = x_im[b];
                acc_re_l[b] += xr * hl_re[b] - xi * hl_im[b];
                acc_im_l[b] += xr * hl_im[b] + xi * hl_re[b];
                acc_re_r[b] += xr * hr_re[b] - xi * hr_im[b];
                acc_im_r[b] += xr * hr_im[b] + xi * hr_re[b];
            }
        }

        // Reconstruct Hermitian symmetry and IFFT Left tail
        re[0] = acc_re_l[0];
        im[0] = 0.0;
        re[PART_LEN] = acc_re_l[PART_LEN];
        im[PART_LEN] = 0.0;
        for b in 1..PART_LEN {
            re[b] = acc_re_l[b];
            im[b] = acc_im_l[b];
            re[FFT_LEN - b] = acc_re_l[b];
            im[FFT_LEN - b] = -acc_im_l[b];
        }
        self.fft256(&mut re, &mut im, true);
        for i in 0..PART_LEN {
            self.tail_l[i] = sanitize(re[PART_LEN + i]);
        }

        // Reconstruct Hermitian symmetry and IFFT Right tail
        re[0] = acc_re_r[0];
        im[0] = 0.0;
        re[PART_LEN] = acc_re_r[PART_LEN];
        im[PART_LEN] = 0.0;
        for b in 1..PART_LEN {
            re[b] = acc_re_r[b];
            im[b] = acc_im_r[b];
            re[FFT_LEN - b] = acc_re_r[b];
            im[FFT_LEN - b] = -acc_im_r[b];
        }
        self.fft256(&mut re, &mut im, true);
        for i in 0..PART_LEN {
            self.tail_r[i] = sanitize(re[PART_LEN + i]);
        }

        // Advance overlap-save window & FDL head
        self.prev_in = self.curr_in;
        self.fdl_head = if head + 1 >= TAIL_PARTS { 0 } else { head + 1 };
    }

    /// Raw stereo 2048-sample convolution of a single input sample (used internally and in unit tests).
    #[inline]
    pub(crate) fn convolve_raw(&mut self, x: f32) -> (f32, f32) {
        let x_clean = sanitize(x);
        // Write into doubled ring buffer so `&hist[w+1 .. w+129]` holds x[n-127 ..= n] contiguously
        let w = self.hist_w;
        self.hist[w] = x_clean;
        self.hist[w + PART_LEN] = x_clean;

        let (p0_l, p0_r) = self.dot128_stereo(w + 1);
        let y_l = p0_l + self.tail_l[self.block_pos];
        let y_r = p0_r + self.tail_r[self.block_pos];

        self.hist_w = (w + 1) & (PART_LEN - 1);
        self.curr_in[self.block_pos] = x_clean;
        self.block_pos += 1;
        if self.block_pos == PART_LEN {
            self.compute_tail_block();
            self.block_pos = 0;
        }
        (y_l, y_r)
    }

    #[inline]
    pub fn process_sample(&mut self, bridge_force: f32, body_tap: f32) -> (f32, f32) {
        self.process_sample_stereo(bridge_force, 0.0, body_tap)
    }

    /// Process one sample with per-string spatial bridge tilt (`bridge_tilt` > 0 biases treble/12F-mic R,
    /// `< 0` biases bass/soundhole-mic L) for natural 6-string acoustic stereo separation.
    #[inline]
    pub fn process_sample_stereo(
        &mut self,
        bridge_force: f32,
        bridge_tilt: f32,
        body_tap: f32,
    ) -> (f32, f32) {
        let bf = sanitize(bridge_force);
        let tilt = sanitize(bridge_tilt);
        // Zipper-free per-sample parameter smoothing (~3.5 ms)
        let ps = self.param_slew;
        self.body_mix += (self.body_mix_target - self.body_mix) * ps;
        self.stereo_width += (self.stereo_width_target - self.stereo_width) * ps;
        self.mic_blend += (self.mic_blend_target - self.mic_blend) * ps;
        self.room_mix += (self.room_mix_target - self.room_mix) * ps;
        self.shelf_gain += (self.shelf_gain_target - self.shelf_gain) * ps;

        self.tap_lpf_state =
            sanitize((1.0 - self.tap_lpf_a) * sanitize(body_tap) + self.tap_lpf_a * self.tap_lpf_state);
        self.tap_lpf_state2 =
            sanitize((1.0 - self.tap_lpf_a) * self.tap_lpf_state + self.tap_lpf_a * self.tap_lpf_state2);
        let drive = bf * self.body_drive_gain + self.tap_lpf_state2 * 1.90;

        let (ir_l, ir_r) = self.convolve_raw(drive);

        // Dual-mic blend (L = warmer lower-bout/soundhole mic, R = crisper 12th-fret mic)
        // At mic_blend = 0.5 -> balanced stereo pair; 0.0 -> warmer soundhole focus; 1.0 -> crisper 12F focus
        let mb = self.mic_blend;
        let hole_w = 1.15 - 0.35 * mb;
        let neck_w = 0.80 + 0.35 * mb;
        let mic_l = ir_l * hole_w;
        let mic_r = ir_r * neck_w;

        // Stereo width via M/S processing + subtle per-string saddle-to-mic stereo separation
        let mid = 0.5 * (mic_l + mic_r);
        let side = 0.5 * (mic_l - mic_r) * (0.20 + 1.25 * self.stereo_width);
        let str_pan_body = tilt * 0.085 * self.stereo_width;
        let body_l = mid + side - str_pan_body;
        let body_r = mid - side + str_pan_body;

        // Blend subtle tactile direct saddle feed with full acoustic body IR (per-string micro-pan on saddle cues)
        let direct_l = (bf - tilt * 0.14 * self.stereo_width) * self.direct_feed_gain;
        let direct_r = (bf + tilt * 0.14 * self.stereo_width) * self.direct_feed_gain;
        let mix = self.body_mix;
        let mut out_l = direct_l * (1.0 - mix * 0.65) + body_l * mix;
        let mut out_r = direct_r * (1.0 - mix * 0.65) + body_r * mix;

        // Parametric Helmholtz A0 peaking trim (L/R)
        let al = self.air_b0 * out_l + self.air_b1 * self.air_x1_l + self.air_b2 * self.air_x2_l
            - self.air_a1 * self.air_y1_l
            - self.air_a2 * self.air_y2_l;
        self.air_x2_l = self.air_x1_l;
        self.air_x1_l = out_l;
        self.air_y2_l = self.air_y1_l;
        self.air_y1_l = sanitize(al);
        out_l = self.air_y1_l;

        let ar = self.air_b0 * out_r + self.air_b1 * self.air_x1_r + self.air_b2 * self.air_x2_r
            - self.air_a1 * self.air_y1_r
            - self.air_a2 * self.air_y2_r;
        self.air_x2_r = self.air_x1_r;
        self.air_x1_r = out_r;
        self.air_y2_r = self.air_y1_r;
        self.air_y1_r = sanitize(ar);
        out_r = self.air_y1_r;

        // Smooth high-shelf brightness trim
        self.shelf_lp_l = (1.0 - self.shelf_a) * out_l + self.shelf_a * self.shelf_lp_l;
        self.shelf_lp_r = (1.0 - self.shelf_a) * out_r + self.shelf_a * self.shelf_lp_r;
        out_l += (out_l - self.shelf_lp_l) * self.shelf_gain;
        out_r += (out_r - self.shelf_lp_r) * self.shelf_gain;

        // 2-stage Schroeder allpass diffuser + 4-channel Hadamard FDN warm wooden studio room
        self.fdn_hp_l = (1.0 - self.fdn_hp_a) * out_l + self.fdn_hp_a * self.fdn_hp_l;
        self.fdn_hp_r = (1.0 - self.fdn_hp_a) * out_r + self.fdn_hp_a * self.fdn_hp_r;
        let hp_l = out_l - self.fdn_hp_l;
        let hp_r = out_r - self.fdn_hp_r;
        self.fdn_in_lp_l = (1.0 - self.fdn_in_lp_a) * hp_l + self.fdn_in_lp_a * self.fdn_in_lp_l;
        self.fdn_in_lp_r = (1.0 - self.fdn_in_lp_a) * hp_r + self.fdn_in_lp_a * self.fdn_in_lp_r;

        // Diffuser stage 1 (3.1 ms, g = 0.56)
        let d1i = self.diff1_idx;
        let d1l_rd = self.diff1_l[d1i];
        let d1l_v = self.fdn_in_lp_l - 0.56 * d1l_rd;
        self.diff1_l[d1i] = sanitize(d1l_v);
        let d1l_out = d1l_rd + 0.56 * d1l_v;

        let d1r_rd = self.diff1_r[d1i];
        let d1r_v = self.fdn_in_lp_r - 0.56 * d1r_rd;
        self.diff1_r[d1i] = sanitize(d1r_v);
        let d1r_out = d1r_rd + 0.56 * d1r_v;
        self.diff1_idx = if d1i + 1 >= self.diff1_len { 0 } else { d1i + 1 };

        // Diffuser stage 2 (5.4 ms, g = 0.52)
        let d2i = self.diff2_idx;
        let d2l_rd = self.diff2_l[d2i];
        let d2l_v = d1l_out - 0.52 * d2l_rd;
        self.diff2_l[d2i] = sanitize(d2l_v);
        let d2l_out = d2l_rd + 0.52 * d2l_v;

        let d2r_rd = self.diff2_r[d2i];
        let d2r_v = d1r_out - 0.52 * d2r_rd;
        self.diff2_r[d2i] = sanitize(d2r_v);
        let d2r_out = d2r_rd + 0.52 * d2r_v;
        self.diff2_idx = if d2i + 1 >= self.diff2_len { 0 } else { d2i + 1 };

        // Diffuser stage 3 (7.9 ms, g = 0.48)
        let d3i = self.diff3_idx;
        let d3l_rd = self.diff3_l[d3i];
        let d3l_v = d2l_out - 0.48 * d3l_rd;
        self.diff3_l[d3i] = sanitize(d3l_v);
        let in_l = d3l_rd + 0.48 * d3l_v;

        let d3r_rd = self.diff3_r[d3i];
        let d3r_v = d2r_out - 0.48 * d3r_rd;
        self.diff3_r[d3i] = sanitize(d3r_v);
        let in_r = d3r_rd + 0.48 * d3r_v;
        self.diff3_idx = if d3i + 1 >= self.diff3_len { 0 } else { d3i + 1 };

        // Modulated 4-channel Hadamard FDN read:
        // Note: `fdn_buf[k][w_idx]` holds the sample written `len` samples ago; `w_idx + m` (mod len)
        // holds the sample written `len - m` samples ago (`18..43 ms` delay — NEVER `1..9` samples!).
        let mut y = [0.0f32; 4];
        for k in 0..4 {
            let len = self.fdn_len[k];
            let w_idx = self.fdn_idx[k];
            self.fdn_mod_phase[k] += self.fdn_mod_inc[k];
            if self.fdn_mod_phase[k] >= TWO_PI {
                self.fdn_mod_phase[k] -= TWO_PI;
            }
            let mod_off = 5.0 + 4.0 * sin_f32(self.fdn_mod_phase[k]); // in [1.0, 9.0] -> delay = len - mod_off
            let m_int = mod_off as usize;
            let m_frac = mod_off - (m_int as f32);
            let r0 = (w_idx + m_int) % len;
            let r1 = if r0 + 1 >= len { 0 } else { r0 + 1 };
            let raw = self.fdn_buf[k][r0] * (1.0 - m_frac) + self.fdn_buf[k][r1] * m_frac;
            self.fdn_lp[k] = sanitize((1.0 - self.fdn_lp_a) * raw + self.fdn_lp_a * self.fdn_lp[k]);
            y[k] = self.fdn_lp[k] * self.fdn_gain[k];
        }
        // Orthogonal 4x4 Hadamard feedback mix
        let m0 = 0.5 * (y[0] + y[1] + y[2] + y[3]);
        let m1 = 0.5 * (y[0] - y[1] + y[2] - y[3]);
        let m2 = 0.5 * (y[0] + y[1] - y[2] - y[3]);
        let m3 = 0.5 * (y[0] - y[1] - y[2] + y[3]);
        let feeds = [
            m0 + in_l * 0.52,
            m1 + in_r * 0.52,
            m2 - in_l * 0.48,
            m3 + in_r * 0.48,
        ];
        for k in 0..4 {
            let idx = self.fdn_idx[k];
            self.fdn_buf[k][idx] = sanitize(feeds[k]);
            self.fdn_idx[k] = if idx + 1 >= self.fdn_len[k] { 0 } else { idx + 1 };
        }
        let room_l = 0.5 * (y[0] - y[1] + y[2] - y[3]);
        let room_r = 0.5 * (y[0] + y[1] - y[2] - y[3]);

        // 6-tap asymmetric wooden-studio Early Reflections (feedforward only -> zero comb buzz, 3D mic air!)
        self.er_lp_l = sanitize((1.0 - self.er_lp_a) * hp_l + self.er_lp_a * self.er_lp_l);
        self.er_lp_r = sanitize((1.0 - self.er_lp_a) * hp_r + self.er_lp_a * self.er_lp_r);
        let ei = self.er_idx;
        self.er_buf_l[ei] = self.er_lp_l;
        self.er_buf_r[ei] = self.er_lp_r;
        let el0 = self.er_buf_l[ei.wrapping_sub(self.er_taps_l[0]) & ER_BUF_MASK];
        let el1 = self.er_buf_l[ei.wrapping_sub(self.er_taps_l[1]) & ER_BUF_MASK];
        let el2 = self.er_buf_l[ei.wrapping_sub(self.er_taps_l[2]) & ER_BUF_MASK];
        let er0 = self.er_buf_r[ei.wrapping_sub(self.er_taps_r[0]) & ER_BUF_MASK];
        let er1 = self.er_buf_r[ei.wrapping_sub(self.er_taps_r[1]) & ER_BUF_MASK];
        let er2 = self.er_buf_r[ei.wrapping_sub(self.er_taps_r[2]) & ER_BUF_MASK];
        self.er_idx = (ei + 1) & ER_BUF_MASK;
        let er_l = 0.50 * el0 - 0.34 * er1 + 0.24 * el2;
        let er_r = 0.50 * er0 - 0.34 * el1 + 0.24 * er2;

        // Independent studio room ambience wet gain (room_mix = 0.0 -> 100% dry)
        let width_scale = 0.45 + 0.55 * self.stereo_width;
        let er_wet = 0.14 * self.room_mix * width_scale;
        let room_wet = 0.24 * self.room_mix * width_scale;
        out_l += er_l * er_wet + room_l * room_wet;
        out_r += er_r * er_wet + room_r * room_wet;

        // First-order DC blocker (sample-rate-calibrated ~18 Hz)
        let dc_r = self.dc_r;
        let yl = out_l - self.dc_x1_l + dc_r * self.dc_y1_l;
        self.dc_x1_l = out_l;
        self.dc_y1_l = sanitize(yl);

        let yr = out_r - self.dc_x1_r + dc_r * self.dc_y1_r;
        self.dc_x1_r = out_r;
        self.dc_y1_r = sanitize(yr);

        let ea = self.energy_a;
        self.out_energy =
            self.out_energy * ea + (1.0 - ea) * (self.dc_y1_l * self.dc_y1_l + self.dc_y1_r * self.dc_y1_r);

        (self.dc_y1_l, self.dc_y1_r)
    }

    pub fn energy(&self) -> f32 {
        self.out_energy
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generated_body_irs::BODY_IR_STEEL_DREADNOUGHT;
    use crate::math::abs_f32;

    #[test]
    fn test_convolver_exact_impulse_response_match() {
        let mut conv = BodyConvolver::new();
        conv.load_ir(1, &BODY_IR_STEEL_DREADNOUGHT, 48_000.0);

        let mut max_err = 0.0f32;
        for n in 0..(BODY_IR_LEN + 256) {
            let x = if n == 0 { 1.0 } else { 0.0 };
            let (yl, yr) = conv.convolve_raw(x);
            let exp_l = if n < BODY_IR_LEN {
                BODY_IR_STEEL_DREADNOUGHT.left[n] as f32 * BODY_IR_STEEL_DREADNOUGHT.scale
            } else {
                0.0
            };
            let exp_r = if n < BODY_IR_LEN {
                BODY_IR_STEEL_DREADNOUGHT.right[n] as f32 * BODY_IR_STEEL_DREADNOUGHT.scale
            } else {
                0.0
            };
            max_err = max_err.max(abs_f32(yl - exp_l)).max(abs_f32(yr - exp_r));
        }
        assert!(
            max_err < 1e-4,
            "partitioned FFT convolver impulse mismatch: max_err={}",
            max_err
        );
    }

    #[test]
    fn test_convolver_matches_direct_convolution_on_arbitrary_signal() {
        let mut conv = BodyConvolver::new();
        conv.load_ir(1, &BODY_IR_STEEL_DREADNOUGHT, 48_000.0);

        let mut signal = [0.0f32; 600];
        for i in 0..signal.len() {
            signal[i] = sin_f32(i as f32 * 0.13) * 0.5 + cos_f32(i as f32 * 0.41) * 0.3;
        }

        let mut max_err = 0.0f32;
        for n in 0..signal.len() {
            let (yl, yr) = conv.convolve_raw(signal[n]);
            let mut ref_l = 0.0f32;
            let mut ref_r = 0.0f32;
            let taps = (n + 1).min(BODY_IR_LEN);
            for k in 0..taps {
                ref_l += signal[n - k]
                    * (BODY_IR_STEEL_DREADNOUGHT.left[k] as f32 * BODY_IR_STEEL_DREADNOUGHT.scale);
                ref_r += signal[n - k]
                    * (BODY_IR_STEEL_DREADNOUGHT.right[k] as f32 * BODY_IR_STEEL_DREADNOUGHT.scale);
            }
            max_err = max_err.max(abs_f32(yl - ref_l)).max(abs_f32(yr - ref_r));
        }
        assert!(
            max_err < 1e-3,
            "partitioned FFT convolver signal mismatch: max_err={}",
            max_err
        );
    }

    #[test]
    fn test_fdn_room_has_no_short_feedback_comb_buzz() {
        let mut conv = BodyConvolver::new();
        let bridge = BridgeProfile {
            sympathetic_return: 0.004,
            direct_feed_gain: 0.36,
            body_drive_gain: 0.90,
            residual_lpf_hz: 6800.0,
            residual_gain: 0.42,
        };
        conv.configure(
            48_000.0,
            1,
            &BODY_IR_STEEL_DREADNOUGHT,
            &bridge,
            0.58,
            0.84,
            0.64,
            0.55,
            0.60,
            0.50,
            0.35,
            0.45,
        );
        // Feed a 1-sample impulse and verify tail beyond 90 ms decays smoothly with ZERO HF buzz
        let mut tail_d2_sq = 0.0f32;
        let mut tail_sq = 0.0f32;
        let mut prev1 = 0.0f32;
        let mut prev2 = 0.0f32;
        for n in 0..24_000 {
            let (yl, yr) = conv.process_sample(if n == 0 { 1.0 } else { 0.0 }, 0.0);
            let m = 0.5 * (yl + yr);
            if n >= 4800 && n < 19_200 {
                let d2 = m - 2.0 * prev1 + prev2;
                tail_d2_sq += d2 * d2;
                tail_sq += m * m;
            }
            prev2 = prev1;
            prev1 = m;
        }
        // Warm wooden room tail (>100ms) must have very low HF ratio (sqrt(d2^2/sig^2) < 0.08)
        let hf_ratio = (tail_d2_sq / (tail_sq + 1e-12)).sqrt();
        assert!(
            hf_ratio < 0.08,
            "FDN room tail has excessive HF buzz/comb energy: hf_ratio={}",
            hf_ratio
        );
    }
}
