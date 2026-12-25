use crate::generated_body_irs::{BodyIrData, BODY_IR_LEN};
use crate::math::{clamp, cos_f32, exp_f32, one_pole_coeff, sanitize, sin_f32, TWO_PI};
use crate::profile::{BodyWood, BridgeProfile};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use crate::math::simd::{hsum_f32x4, sanitize_f32x4, sin_f32x4};
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::{
    f32x4, f32x4_add, f32x4_convert_i32x4, f32x4_extract_lane, f32x4_ge, f32x4_mul, f32x4_splat,
    f32x4_sub, i32x4_extract_lane, i32x4_shuffle, i32x4_trunc_sat_f32x4, v128, v128_and, v128_load,
    v128_store,
};

const PART_LEN: usize = 128;
const FFT_LEN: usize = 256;
const FREQ_BINS: usize = FFT_LEN / 2 + 1; // 129 Hermitian bins
const TAIL_PARTS: usize = (BODY_IR_LEN / PART_LEN) - 1; // 47 tail partitions for 6144-tap (128.0ms) IR
const FDN_CH: usize = 8;
const FDN_BUF_LEN: usize = 2560; // holds up to 53 ms @ 48 kHz (26.6 ms @ 96 kHz) per Hadamard FDN room line
const ITD_BUF_LEN: usize = 64; // holds up to 1.33 ms @ 48 kHz for frequency-dependent dual-mic ITD
const ER_BUF_LEN: usize = 2048; // holds up to 42.6 ms @ 48 kHz (21.3 ms @ 96 kHz) for diffused wooden booth ER
const DIFF1_LEN: usize = 384; // ~3.1 ms input diffuser allpass stage 1
const DIFF2_LEN: usize = 640; // ~5.4 ms input diffuser allpass stage 2
const DIFF3_LEN: usize = 896; // ~7.9 ms input diffuser allpass stage 3

/// Zero-latency, block-size-invariant 6144-sample (128.0 ms @ 48 kHz) stereo acoustic guitar Body IR
/// convolver with real-time parametric body tone controls (`air_resonance`, `body_size`,
/// `body_brightness`, `mic_blend`, `stereo_width`, `body_mix`).
///
/// Architecture:
/// - Partition 0 (taps 0..128): direct time-domain dot product over a doubled contiguous ring
///   buffer using WASM `simd128` `f32x4` (32 SIMD FMAs per sample per channel) -> 0 samples latency.
/// - Partitions 1..47 (taps 128..6144): 256-point radix-2 FFT overlap-save partitioned convolution
///   triggered once every 128 input samples -> bit-identical output for ANY host block size.
#[derive(Clone)]
pub struct BodyConvolver {
    sample_rate: f32,
    loaded_profile_id: u32,
    loaded_body_wood: BodyWood,
    loaded_sr: f32,
    loaded_body_size: f32,

    // Precomputed 256-point FFT half-length twiddle factors + contiguous stage tables for SIMD FFT
    tw_cos: [f32; PART_LEN],
    tw_sin: [f32; PART_LEN],
    tw_stage_cos: [f32; FFT_LEN],
    tw_stage_sin: [f32; FFT_LEN],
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

    // Active back & side tonewood material (selects dedicated Rosewood vs Mahogany 6144-tap Body IR)
    body_wood: BodyWood,
    base_a0_hz: f32,
    base_t1_hz: f32,
    base_dip_hz: f32,

    // Horizontal (x-polarization) bridge-rocking dipole resonator (T(2,1)/T(1,2) wood radiation)
    rock_g: f32,
    rock_a1: f32,
    rock_a2: f32,
    rock_x1: f32,
    rock_x2: f32,
    rock_y1: f32,
    rock_y2: f32,

    // Wooden spectral shaper for per-string bridge_tilt (240 Hz HPF .. 3.4 kHz LPF -> zero raw piezo grit)
    tilt_hp_a: f32,
    tilt_lp_a: f32,
    tilt_hp_st: f32,
    tilt_lp_st: f32,

    // Dedicated soundboard direct-tap / golpe modal path (A0 air thump + top-plate knock)
    golpe_g: [f32; 2],
    golpe_a1: [f32; 2],
    golpe_a2: [f32; 2],
    golpe_x1: [f32; 2],
    golpe_x2: [f32; 2],
    golpe_y1: [f32; 2],
    golpe_y2: [f32; 2],

    // High-SR (>= 96 kHz) low-end body tail extender (zero work & zero coloration at <= 48 kHz)
    sr_ext_gain: f32,
    sr_ext_g: [f32; 2],
    sr_ext_a1: [f32; 2],
    sr_ext_a2: [f32; 2],
    sr_ext_x1: [f32; 2],
    sr_ext_x2: [f32; 2],
    sr_ext_y1: [f32; 2],
    sr_ext_y2: [f32; 2],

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

    // Frequency-dependent dual-mic capture model (soundhole proximity shelf + >260 Hz inter-mic ITD)
    prox_lp_a: f32,
    prox_lp_l: f32,
    itd_xover_a: f32,
    itd_lp_l: f32,
    itd_lp_r: f32,
    itd_buf_l: [f32; ITD_BUF_LEN],
    itd_buf_r: [f32; ITD_BUF_LEN],
    itd_write: usize,

    // Output DC blockers (L/R) — sample-rate-calibrated ~18 Hz
    dc_r: f32,
    dc_x1_l: f32,
    dc_y1_l: f32,
    dc_x1_r: f32,
    dc_y1_r: f32,

    // 3-stage Schroeder allpass diffuser + comb-free diffused booth ER + modulated 8-channel Hadamard FDN
    // (smears static comb spikes completely; dense wooden studio reflections + silky 8ch FDN tail)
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
    er_lp_a: f32,
    er_lp_l: f32,
    er_lp_r: f32,
    er_buf_l: [f32; ER_BUF_LEN],
    er_buf_r: [f32; ER_BUF_LEN],
    er_write: usize,
    er_taps_l: [usize; 4],
    er_taps_r: [usize; 4],
    fdn_buf: [[f32; FDN_BUF_LEN]; FDN_CH],
    fdn_idx: [usize; FDN_CH],
    fdn_len: [usize; FDN_CH],
    fdn_gain: [f32; FDN_CH],
    fdn_lp: [f32; FDN_CH],
    fdn_mod_phase: [f32; FDN_CH],
    fdn_mod_inc: [f32; FDN_CH],
    // Jot delay-proportional per-channel 2-band absorption filter poles (aligned 8-ch for SIMD loads)
    fdn_lp_a: [f32; FDN_CH],
    fdn_in_lp_l: f32,
    fdn_in_lp_r: f32,
    fdn_in_lp_a: f32,
    fdn_hp_l: f32,
    fdn_hp_r: f32,
    fdn_hp_a: f32,

    // Running acoustic energy estimate for auto-sleep / metrics (sample-rate calibrated)
    energy_a: f32,
    out_energy: f32,
}

impl BodyConvolver {
    pub const fn new() -> Self {
        Self {
            sample_rate: 48_000.0,
            loaded_profile_id: 0,
            loaded_body_wood: BodyWood::Rosewood,
            loaded_sr: 0.0,
            loaded_body_size: -1.0,
            tw_cos: [0.0; PART_LEN],
            tw_sin: [0.0; PART_LEN],
            tw_stage_cos: [0.0; FFT_LEN],
            tw_stage_sin: [0.0; FFT_LEN],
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
            body_wood: BodyWood::Rosewood,
            base_a0_hz: 98.0,
            base_t1_hz: 192.0,
            base_dip_hz: 356.0,
            rock_g: 0.005,
            rock_a1: -1.98,
            rock_a2: 0.99,
            rock_x1: 0.0,
            rock_x2: 0.0,
            rock_y1: 0.0,
            rock_y2: 0.0,
            tilt_hp_a: 0.969,
            tilt_lp_a: 0.641,
            tilt_hp_st: 0.0,
            tilt_lp_st: 0.0,
            golpe_g: [0.001, 0.003],
            golpe_a1: [-1.997, -1.991],
            golpe_a2: [0.998, 0.994],
            golpe_x1: [0.0; 2],
            golpe_x2: [0.0; 2],
            golpe_y1: [0.0; 2],
            golpe_y2: [0.0; 2],
            sr_ext_gain: 0.0,
            sr_ext_g: [0.0002, 0.0004],
            sr_ext_a1: [-1.999, -1.998],
            sr_ext_a2: [0.9996, 0.9992],
            sr_ext_x1: [0.0; 2],
            sr_ext_x2: [0.0; 2],
            sr_ext_y1: [0.0; 2],
            sr_ext_y2: [0.0; 2],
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
            prox_lp_a: 0.976,
            prox_lp_l: 0.0,
            itd_xover_a: 0.966,
            itd_lp_l: 0.0,
            itd_lp_r: 0.0,
            itd_buf_l: [0.0; ITD_BUF_LEN],
            itd_buf_r: [0.0; ITD_BUF_LEN],
            itd_write: 0,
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
            er_lp_a: 0.75,
            er_lp_l: 0.0,
            er_lp_r: 0.0,
            er_buf_l: [0.0; ER_BUF_LEN],
            er_buf_r: [0.0; ER_BUF_LEN],
            er_write: 0,
            er_taps_l: [319, 529, 739, 1009],
            er_taps_r: [373, 593, 811, 1087],
            fdn_buf: [[0.0; FDN_BUF_LEN]; FDN_CH],
            fdn_idx: [0; FDN_CH],
            fdn_len: [769, 953, 1153, 1367, 1597, 1847, 2111, 2383],
            fdn_gain: [0.72, 0.68, 0.63, 0.58, 0.53, 0.48, 0.44, 0.39],
            fdn_lp: [0.0; FDN_CH],
            fdn_mod_phase: [
                0.0,
                0.7853982,
                1.5707964,
                2.3561945,
                3.1415927,
                3.9269908,
                4.712389,
                5.497787,
            ],
            fdn_mod_inc: [
                0.000025, 0.000030, 0.000036, 0.000042, 0.000048, 0.000054, 0.000060, 0.000068,
            ],
            fdn_lp_a: [0.76, 0.78, 0.80, 0.82, 0.83, 0.85, 0.86, 0.88],
            fdn_in_lp_l: 0.0,
            fdn_in_lp_r: 0.0,
            fdn_in_lp_a: 0.80,
            fdn_hp_l: 0.0,
            fdn_hp_r: 0.0,
            fdn_hp_a: 0.98,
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
        self.rock_x1 = 0.0;
        self.rock_x2 = 0.0;
        self.rock_y1 = 0.0;
        self.rock_y2 = 0.0;
        self.tilt_hp_st = 0.0;
        self.tilt_lp_st = 0.0;
        self.golpe_x1 = [0.0; 2];
        self.golpe_x2 = [0.0; 2];
        self.golpe_y1 = [0.0; 2];
        self.golpe_y2 = [0.0; 2];
        self.sr_ext_x1 = [0.0; 2];
        self.sr_ext_x2 = [0.0; 2];
        self.sr_ext_y1 = [0.0; 2];
        self.sr_ext_y2 = [0.0; 2];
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
        self.prox_lp_l = 0.0;
        self.itd_lp_l = 0.0;
        self.itd_lp_r = 0.0;
        self.itd_buf_l = [0.0; ITD_BUF_LEN];
        self.itd_buf_r = [0.0; ITD_BUF_LEN];
        self.itd_write = 0;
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
        self.er_lp_l = 0.0;
        self.er_lp_r = 0.0;
        self.er_buf_l = [0.0; ER_BUF_LEN];
        self.er_buf_r = [0.0; ER_BUF_LEN];
        self.er_write = 0;
        self.fdn_buf = [[0.0; FDN_BUF_LEN]; FDN_CH];
        self.fdn_idx = [0; FDN_CH];
        self.fdn_lp = [0.0; FDN_CH];
        self.fdn_mod_phase = [
            0.0,
            0.7853982,
            1.5707964,
            2.3561945,
            3.1415927,
            3.9269908,
            4.712389,
            5.497787,
        ];
        self.fdn_in_lp_l = 0.0;
        self.fdn_in_lp_r = 0.0;
        self.fdn_hp_l = 0.0;
        self.fdn_hp_r = 0.0;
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
        // Populate contiguous per-stage twiddle slices for SIMD butterflies (offset = half)
        let mut half = 4usize;
        let mut step = PART_LEN >> 2;
        while half <= PART_LEN {
            let mut tw_idx = 0usize;
            for k in 0..half {
                self.tw_stage_cos[half + k] = self.tw_cos[tw_idx];
                self.tw_stage_sin[half + k] = self.tw_sin[tw_idx];
                tw_idx += step;
            }
            half <<= 1;
            step >>= 1;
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

        // Stage 1: len = 2, half = 1 (w = 1 + 0i)
        {
            let mut i = 0usize;
            while i < FFT_LEN {
                let r0 = re[i];
                let i0 = im[i];
                let r1 = re[i + 1];
                let i1 = im[i + 1];
                re[i] = r0 + r1;
                im[i] = i0 + i1;
                re[i + 1] = r0 - r1;
                im[i + 1] = i0 - i1;
                i += 2;
            }
        }
        // Stage 2: len = 4, half = 2 (k=0: w=1, k=1: w=±i)
        {
            let sign = if inverse { 1.0f32 } else { -1.0f32 };
            let mut i = 0usize;
            while i < FFT_LEN {
                // k = 0: w = (1, 0)
                let r0 = re[i];
                let i0 = im[i];
                let r2 = re[i + 2];
                let i2 = im[i + 2];
                re[i] = r0 + r2;
                im[i] = i0 + i2;
                re[i + 2] = r0 - r2;
                im[i + 2] = i0 - i2;
                // k = 1: w = (0, sign) => v = (-im*sign, re*sign)
                let r1 = re[i + 1];
                let i1 = im[i + 1];
                let r3 = re[i + 3];
                let i3 = im[i + 3];
                let vr = -i3 * sign;
                let vi = r3 * sign;
                re[i + 1] = r1 + vr;
                im[i + 1] = i1 + vi;
                re[i + 3] = r1 - vr;
                im[i + 3] = i1 - vi;
                i += 4;
            }
        }

        // Stages 3..8: len = 8..=256 (half = 4..=128)
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let wi_sign = f32x4_splat(if inverse { -1.0 } else { 1.0 });
            let re_ptr = re.as_mut_ptr();
            let im_ptr = im.as_mut_ptr();
            let tw_c_ptr = self.tw_stage_cos.as_ptr();
            let tw_s_ptr = self.tw_stage_sin.as_ptr();
            let mut len = 8usize;
            while len <= FFT_LEN {
                let half = len >> 1;
                let mut i = 0usize;
                while i < FFT_LEN {
                    let mut k = 0usize;
                    while k < half {
                        let idx1 = i + k;
                        let idx2 = idx1 + half;
                        let tw_off = half + k;
                        // SAFETY: idx1+3 < idx2+3 < FFT_LEN and tw_off+3 < FFT_LEN
                        unsafe {
                            let wr = v128_load(tw_c_ptr.add(tw_off) as *const v128);
                            let wi = f32x4_mul(v128_load(tw_s_ptr.add(tw_off) as *const v128), wi_sign);
                            let r1 = v128_load(re_ptr.add(idx1) as *const v128);
                            let i1 = v128_load(im_ptr.add(idx1) as *const v128);
                            let r2 = v128_load(re_ptr.add(idx2) as *const v128);
                            let i2 = v128_load(im_ptr.add(idx2) as *const v128);

                            let vr = f32x4_sub(f32x4_mul(r2, wr), f32x4_mul(i2, wi));
                            let vi = f32x4_add(f32x4_mul(r2, wi), f32x4_mul(i2, wr));

                            v128_store(re_ptr.add(idx1) as *mut v128, f32x4_add(r1, vr));
                            v128_store(im_ptr.add(idx1) as *mut v128, f32x4_add(i1, vi));
                            v128_store(re_ptr.add(idx2) as *mut v128, f32x4_sub(r1, vr));
                            v128_store(im_ptr.add(idx2) as *mut v128, f32x4_sub(i1, vi));
                        }
                        k += 4;
                    }
                    i += len;
                }
                len <<= 1;
            }
        }

        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            let mut len = 8usize;
            while len <= FFT_LEN {
                let half = len >> 1;
                let mut i = 0usize;
                while i < FFT_LEN {
                    for k in 0..half {
                        let tw_off = half + k;
                        let wr = self.tw_stage_cos[tw_off];
                        let wi = if inverse {
                            -self.tw_stage_sin[tw_off]
                        } else {
                            self.tw_stage_sin[tw_off]
                        };
                        let idx1 = i + k;
                        let idx2 = idx1 + half;
                        let vr = re[idx2] * wr - im[idx2] * wi;
                        let vi = re[idx2] * wi + im[idx2] * wr;
                        re[idx2] = re[idx1] - vr;
                        im[idx2] = im[idx1] - vi;
                        re[idx1] += vr;
                        im[idx1] += vi;
                    }
                    i += len;
                }
                len <<= 1;
            }
        }

        if inverse {
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                let v_inv = f32x4_splat(1.0f32 / (FFT_LEN as f32));
                let re_ptr = re.as_mut_ptr();
                let im_ptr = im.as_mut_ptr();
                let mut i = 0usize;
                while i < FFT_LEN {
                    unsafe {
                        let vr = v128_load(re_ptr.add(i) as *const v128);
                        let vi = v128_load(im_ptr.add(i) as *const v128);
                        v128_store(re_ptr.add(i) as *mut v128, f32x4_mul(vr, v_inv));
                        v128_store(im_ptr.add(i) as *mut v128, f32x4_mul(vi, v_inv));
                    }
                    i += 4;
                }
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            {
                let inv_n = 1.0f32 / (FFT_LEN as f32);
                for i in 0..FFT_LEN {
                    re[i] *= inv_n;
                    im[i] *= inv_n;
                }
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
            && self.loaded_body_wood == self.body_wood
            && (self.loaded_sr - sr).abs() < 1.0
            && (self.loaded_body_size - bs).abs() < 0.002
            && self.twiddles_ready
        {
            return;
        }
        self.ensure_twiddles();
        self.loaded_profile_id = profile_id;
        self.loaded_body_wood = self.body_wood;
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

    /// Select active back & side tonewood material (call before `configure` to load dedicated Rosewood/Mahogany IR).
    pub fn set_body_wood(&mut self, wood: BodyWood) {
        self.body_wood = wood;
    }

    /// Set exact model base modes `[A0, T(1,1), T(2,1)]` in Hz (unified single source of truth with Body IR).
    pub fn set_base_modes(&mut self, a0_hz: f32, t1_hz: f32, dip_hz: f32) {
        self.base_a0_hz = clamp(a0_hz, 60.0, 160.0);
        self.base_t1_hz = clamp(t1_hz, 120.0, 320.0);
        self.base_dip_hz = clamp(dip_hz, 240.0, 620.0);
    }

    /// Update the Helmholtz A0 air-resonance trim biquad without touching IR or FDN delays.
    /// Uses the exact unified `size_warp` scale `(0.56 - body_size) * 0.16` and per-model A0 frequency!
    pub fn update_air_filter(&mut self, body_size: f32, air_resonance: f32) {
        let wood_freq_mul = if self.body_wood == BodyWood::Mahogany { 1.032 } else { 1.0 };
        let size_warp = 1.0 + (0.56 - clamp(body_size, 0.0, 1.0)) * 0.16;
        let air_freq = clamp(self.base_a0_hz * wood_freq_mul * size_warp, 60.0, 170.0);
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

        // Warm wooden palm/body thump shaper (~390 Hz) + dedicated soundboard golpe & x-rocking dipole
        self.tap_lpf_a = one_pole_coeff(390.0, self.sample_rate);
        self.tilt_hp_a = one_pole_coeff(240.0, self.sample_rate);
        self.tilt_lp_a = one_pole_coeff(3400.0, self.sample_rate);

        let is_mh = self.body_wood == BodyWood::Mahogany;
        let size_warp = 1.0 + (0.56 - clamp(body_size, 0.0, 1.0)) * 0.16;
        let eff_a0 = clamp(self.base_a0_hz * size_warp * if is_mh { 1.032 } else { 1.0 }, 58.0, 180.0);
        let eff_t1 = clamp(self.base_t1_hz * size_warp * if is_mh { 1.020 } else { 1.0 }, 115.0, 340.0);
        let eff_dip = clamp(self.base_dip_hz * size_warp * if is_mh { 1.025 } else { 1.0 }, 220.0, 680.0);

        // Bridge-rocking horizontal (x-polarization) cross-dipole resonator (T(2,1) band, Q = 4.2)
        {
            let r = clamp(exp_f32(-core::f32::consts::PI * eff_dip / (4.2 * self.sample_rate)), 0.0, 0.998);
            self.rock_g = 0.5 * (1.0 - r * r);
            self.rock_a1 = -2.0 * r * cos_f32(TWO_PI * eff_dip / self.sample_rate);
            self.rock_a2 = r * r;
        }

        // Dedicated soundboard direct-tap / golpe modal path (A0 cavity thump + top-plate wood knock)
        {
            let g_freqs = [eff_a0, clamp(eff_t1 * 1.18, 150.0, 420.0)];
            let g_qs = [5.2f32, 4.0f32];
            for m in 0..2 {
                let r = clamp(
                    exp_f32(-core::f32::consts::PI * g_freqs[m] / (g_qs[m] * self.sample_rate)),
                    0.0,
                    0.9985,
                );
                self.golpe_g[m] = 0.5 * (1.0 - r * r);
                self.golpe_a1[m] = -2.0 * r * cos_f32(TWO_PI * g_freqs[m] / self.sample_rate);
                self.golpe_a2[m] = r * r;
            }
        }

        // High-SR (>= 96 kHz) low-end body tail extender: compensates 64ms IR truncation above 52 kHz
        // (strictly 0.0 at 44.1 / 48 kHz -> zero cost & zero coloration at standard SRs!)
        if self.sample_rate > 52_000.0 {
            self.sr_ext_gain = clamp((self.sample_rate - 48_000.0) / 48_000.0, 0.0, 1.0) * 0.14;
            let e_freqs = [eff_a0, eff_t1];
            let e_qs = if is_mh { [11.5f32, 14.5f32] } else { [14.5f32, 17.5f32] };
            for m in 0..2 {
                let r = clamp(
                    exp_f32(-core::f32::consts::PI * e_freqs[m] / (e_qs[m] * self.sample_rate)),
                    0.0,
                    0.9996,
                );
                self.sr_ext_g[m] = 0.5 * (1.0 - r * r);
                self.sr_ext_a1[m] = -2.0 * r * cos_f32(TWO_PI * e_freqs[m] / self.sample_rate);
                self.sr_ext_a2[m] = r * r;
            }
        } else {
            self.sr_ext_gain = 0.0;
        }

        // Parametric Helmholtz A0 air-cavity trim biquad
        self.update_air_filter(body_size, air_resonance);

        // Dual-mic proximity effect (185 Hz soundhole warmth) & >260 Hz ITD crossover
        self.prox_lp_a = one_pole_coeff(185.0, self.sample_rate);
        self.itd_xover_a = one_pole_coeff(260.0, self.sample_rate);

        // Smooth high-shelf tilt around 2.1 kHz driven by body_brightness (0.60 neutral)
        self.shelf_a = one_pole_coeff(2100.0, self.sample_rate);

        // 3-stage input diffuser + comb-free diffused wooden booth ER + modulated 8-channel Hadamard FDN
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

        // Post-diffuser asymmetric wooden booth Early Reflections (6.8..22.8 ms, softened via ~2.2 kHz LPF)
        self.er_lp_a = one_pole_coeff(2200.0, self.sample_rate);
        let er_l_sec: [f32; 4] = [0.00681, 0.01129, 0.01573, 0.02141];
        let er_r_sec: [f32; 4] = [0.00793, 0.01261, 0.01723, 0.02297];
        for t in 0..4 {
            self.er_taps_l[t] = ((er_l_sec[t] * delay_scale * self.sample_rate) as usize).clamp(8, ER_BUF_LEN - 4);
            self.er_taps_r[t] = ((er_r_sec[t] * delay_scale * self.sample_rate) as usize).clamp(8, ER_BUF_LEN - 4);
        }

        let base_delays: [f32; FDN_CH] = [
            0.01553, 0.01877, 0.02237, 0.02617, 0.03019, 0.03457, 0.03917, 0.04421,
        ];
        let mod_rates_hz: [f32; FDN_CH] = [0.19, 0.23, 0.29, 0.31, 0.37, 0.41, 0.47, 0.53];
        // Jot delay-proportional 2-band absorption: each delay line d_k gets exact g_dc(d_k, RT60_low)
        // and 1-pole high-frequency absorption pole b_k matching RT60_high(d_k) = (0.28 + 0.14*rsz) * RT60_low!
        let rt60_high = rt60_sec * (0.28 + 0.14 * rsz);
        for k in 0..FDN_CH {
            let d = ((base_delays[k] * delay_scale * self.sample_rate) as usize).clamp(64, FDN_BUF_LEN - 16);
            self.fdn_len[k] = d;
            if self.fdn_idx[k] >= d {
                self.fdn_idx[k] = 0;
            }
            let g_dc = clamp(exp_f32(-6.907755 * (d as f32) / (rt60_sec * self.sample_rate)), 0.15, 0.90);
            let g_nyq = clamp(
                exp_f32(-6.907755 * (d as f32) / (rt60_high * self.sample_rate)),
                0.015,
                g_dc * 0.85,
            );
            let ratio = clamp(g_nyq / g_dc.max(1e-4), 0.03, 0.86);
            self.fdn_gain[k] = g_dc;
            self.fdn_lp_a[k] = clamp((1.0 - ratio) / (1.0 + ratio), 0.18, 0.93);
            self.fdn_mod_inc[k] = TWO_PI * mod_rates_hz[k] / self.sample_rate;
        }
        self.fdn_in_lp_a = one_pole_coeff(fdn_damp_hz + 350.0, self.sample_rate);
        self.fdn_hp_a = one_pole_coeff(130.0, self.sample_rate);
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[inline]
    fn dot128_stereo(&self, start: usize) -> (f32, f32) {
        debug_assert!(start + PART_LEN <= FFT_LEN);
        let mut acc_l0 = f32x4_splat(0.0);
        let mut acc_l1 = f32x4_splat(0.0);
        let mut acc_r0 = f32x4_splat(0.0);
        let mut acc_r1 = f32x4_splat(0.0);
        let hist_ptr = unsafe { self.hist.as_ptr().add(start) };
        let hl_ptr = self.h0_rev_l.as_ptr();
        let hr_ptr = self.h0_rev_r.as_ptr();
        let mut i = 0usize;
        while i < PART_LEN {
            // SAFETY: start <= PART_LEN, PART_LEN == 128 (multiple of 8), FFT_LEN == 256
            unsafe {
                let vx0 = v128_load(hist_ptr.add(i) as *const v128);
                let vx1 = v128_load(hist_ptr.add(i + 4) as *const v128);
                let vl0 = v128_load(hl_ptr.add(i) as *const v128);
                let vl1 = v128_load(hl_ptr.add(i + 4) as *const v128);
                let vr0 = v128_load(hr_ptr.add(i) as *const v128);
                let vr1 = v128_load(hr_ptr.add(i + 4) as *const v128);
                acc_l0 = f32x4_add(acc_l0, f32x4_mul(vx0, vl0));
                acc_l1 = f32x4_add(acc_l1, f32x4_mul(vx1, vl1));
                acc_r0 = f32x4_add(acc_r0, f32x4_mul(vx0, vr0));
                acc_r1 = f32x4_add(acc_r1, f32x4_mul(vx1, vr1));
            }
            i += 8;
        }
        (
            hsum_f32x4(f32x4_add(acc_l0, acc_l1)),
            hsum_f32x4(f32x4_add(acc_r0, acc_r1)),
        )
    }

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    #[inline]
    fn dot128_stereo(&self, start: usize) -> (f32, f32) {
        let hist = &self.hist[start..start + PART_LEN];
        let mut sl = 0.0f32;
        let mut sr = 0.0f32;
        for i in 0..PART_LEN {
            let x = hist[i];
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

        // Complex MAC across all 31 tail partitions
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

            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                let mut b = 0usize;
                let x_re_p = x_re.as_ptr();
                let x_im_p = x_im.as_ptr();
                let hl_re_p = hl_re.as_ptr();
                let hl_im_p = hl_im.as_ptr();
                let hr_re_p = hr_re.as_ptr();
                let hr_im_p = hr_im.as_ptr();
                let acc_rl_p = acc_re_l.as_mut_ptr();
                let acc_il_p = acc_im_l.as_mut_ptr();
                let acc_rr_p = acc_re_r.as_mut_ptr();
                let acc_ir_p = acc_im_r.as_mut_ptr();
                while b < PART_LEN {
                    unsafe {
                        let xr = v128_load(x_re_p.add(b) as *const v128);
                        let xi = v128_load(x_im_p.add(b) as *const v128);
                        let hlr = v128_load(hl_re_p.add(b) as *const v128);
                        let hli = v128_load(hl_im_p.add(b) as *const v128);
                        let hrr = v128_load(hr_re_p.add(b) as *const v128);
                        let hri = v128_load(hr_im_p.add(b) as *const v128);

                        let arl = v128_load(acc_rl_p.add(b) as *const v128);
                        let ail = v128_load(acc_il_p.add(b) as *const v128);
                        let arr = v128_load(acc_rr_p.add(b) as *const v128);
                        let air = v128_load(acc_ir_p.add(b) as *const v128);

                        let d_rl = f32x4_sub(f32x4_mul(xr, hlr), f32x4_mul(xi, hli));
                        let d_il = f32x4_add(f32x4_mul(xr, hli), f32x4_mul(xi, hlr));
                        let d_rr = f32x4_sub(f32x4_mul(xr, hrr), f32x4_mul(xi, hri));
                        let d_ir = f32x4_add(f32x4_mul(xr, hri), f32x4_mul(xi, hrr));

                        v128_store(acc_rl_p.add(b) as *mut v128, f32x4_add(arl, d_rl));
                        v128_store(acc_il_p.add(b) as *mut v128, f32x4_add(ail, d_il));
                        v128_store(acc_rr_p.add(b) as *mut v128, f32x4_add(arr, d_rr));
                        v128_store(acc_ir_p.add(b) as *mut v128, f32x4_add(air, d_ir));
                    }
                    b += 4;
                }
                let xr = x_re[PART_LEN];
                let xi = x_im[PART_LEN];
                acc_re_l[PART_LEN] += xr * hl_re[PART_LEN] - xi * hl_im[PART_LEN];
                acc_im_l[PART_LEN] += xr * hl_im[PART_LEN] + xi * hl_re[PART_LEN];
                acc_re_r[PART_LEN] += xr * hr_re[PART_LEN] - xi * hr_im[PART_LEN];
                acc_im_r[PART_LEN] += xr * hr_im[PART_LEN] + xi * hr_re[PART_LEN];
            }

            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            {
                for b in 0..FREQ_BINS {
                    let xr = x_re[b];
                    let xi = x_im[b];
                    acc_re_l[b] += xr * hl_re[b] - xi * hl_im[b];
                    acc_im_l[b] += xr * hl_im[b] + xi * hl_re[b];
                    acc_re_r[b] += xr * hr_re[b] - xi * hr_im[b];
                    acc_im_r[b] += xr * hr_im[b] + xi * hr_re[b];
                }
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
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let src = unsafe { re.as_ptr().add(PART_LEN) };
            let dst = self.tail_l.as_mut_ptr();
            let mut i = 0usize;
            while i < PART_LEN {
                unsafe {
                    let v = sanitize_f32x4(v128_load(src.add(i) as *const v128));
                    v128_store(dst.add(i) as *mut v128, v);
                }
                i += 4;
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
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
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let src = unsafe { re.as_ptr().add(PART_LEN) };
            let dst = self.tail_r.as_mut_ptr();
            let mut i = 0usize;
            while i < PART_LEN {
                unsafe {
                    let v = sanitize_f32x4(v128_load(src.add(i) as *const v128));
                    v128_store(dst.add(i) as *mut v128, v);
                }
                i += 4;
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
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
        self.process_sample_full(bridge_force, 0.0, 0.0, body_tap)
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
        self.process_sample_full(bridge_force, 0.0, bridge_tilt, body_tap)
    }

    /// Full physical body processing with separated horizontal (`bridge_x`) bridge-rocking dipole radiation,
    /// wooden-shaped per-string tilt, dedicated soundboard golpe path, and high-SR low-end tail extension.
    #[inline]
    pub fn process_sample_full(
        &mut self,
        bridge_force: f32,
        bridge_x: f32,
        bridge_tilt: f32,
        body_tap: f32,
    ) -> (f32, f32) {
        let bf = sanitize(bridge_force);
        let bx = sanitize(bridge_x);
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
        let tap_in = self.tap_lpf_state2;
        let drive = bf * self.body_drive_gain + tap_in * 1.15;

        let (mut ir_l, mut ir_r) = self.convolve_raw(drive);

        // High-SR (>= 96 kHz) low-end A0/T(1,1) modal tail extender (preserves full 128ms wooden bloom!)
        if self.sr_ext_gain > 1e-4 {
            let mut ext = 0.0f32;
            for m in 0..2 {
                let y = sanitize(
                    self.sr_ext_g[m] * (drive - self.sr_ext_x2[m])
                        - self.sr_ext_a1[m] * self.sr_ext_y1[m]
                        - self.sr_ext_a2[m] * self.sr_ext_y2[m],
                );
                self.sr_ext_x2[m] = self.sr_ext_x1[m];
                self.sr_ext_x1[m] = drive;
                self.sr_ext_y2[m] = self.sr_ext_y1[m];
                self.sr_ext_y1[m] = y;
                ext += y * if m == 0 { 0.55 } else { 0.45 };
            }
            let e_add = ext * self.sr_ext_gain;
            ir_l += e_add;
            ir_r += e_add * 0.94;
        }

        // Dedicated soundboard direct-tap / golpe modal path (hollow A0 air thump + top-plate wood knock)
        let mut golpe_out = 0.0f32;
        if tap_in.abs() > 1e-6 || self.golpe_y1[0].abs() > 1e-6 || self.golpe_y1[1].abs() > 1e-6 {
            let y0 = sanitize(
                self.golpe_g[0] * (tap_in - self.golpe_x2[0])
                    - self.golpe_a1[0] * self.golpe_y1[0]
                    - self.golpe_a2[0] * self.golpe_y2[0],
            );
            self.golpe_x2[0] = self.golpe_x1[0];
            self.golpe_x1[0] = tap_in;
            self.golpe_y2[0] = self.golpe_y1[0];
            self.golpe_y1[0] = y0;

            let y1 = sanitize(
                self.golpe_g[1] * (tap_in - self.golpe_x2[1])
                    - self.golpe_a1[1] * self.golpe_y1[1]
                    - self.golpe_a2[1] * self.golpe_y2[1],
            );
            self.golpe_x2[1] = self.golpe_x1[1];
            self.golpe_x1[1] = tap_in;
            self.golpe_y2[1] = self.golpe_y1[1];
            self.golpe_y1[1] = y1;

            golpe_out = (y0 * 1.35 + y1 * 0.85) * 0.65;
        }
        ir_l += golpe_out * 1.04;
        ir_r += golpe_out * 0.92;

        // Horizontal (x-polarization) bridge-rocking cross-dipole radiation:
        // Parallel string motion rocks the bridge and radiates asymmetrically into T(2,1)/upper-mid wood bloom.
        let y_rock = sanitize(
            self.rock_g * (bx - self.rock_x2)
                - self.rock_a1 * self.rock_y1
                - self.rock_a2 * self.rock_y2,
        );
        self.rock_x2 = self.rock_x1;
        self.rock_x1 = bx;
        self.rock_y2 = self.rock_y1;
        self.rock_y1 = y_rock;

        // Frequency-dependent dual-mic capture model:
        // L = warmer lower-bout/soundhole cardioid condenser (with distance-coupled 185 Hz proximity warmth)
        // R = crisper 12th-fret small-diaphragm condenser (with >260 Hz micro-ITD for studio depth & mono bass lock)
        let mb = self.mic_blend;
        let hole_w = 1.15 - 0.35 * mb;
        let neck_w = 0.80 + 0.35 * mb;
        let raw_mic_l = ir_l * hole_w;
        let raw_mic_r = ir_r * neck_w;

        self.prox_lp_l = sanitize((1.0 - self.prox_lp_a) * raw_mic_l + self.prox_lp_a * self.prox_lp_l);
        let mic_l_prox = raw_mic_l + self.prox_lp_l * ((1.0 - mb) * 0.22);

        self.itd_lp_l = sanitize((1.0 - self.itd_xover_a) * mic_l_prox + self.itd_xover_a * self.itd_lp_l);
        self.itd_lp_r = sanitize((1.0 - self.itd_xover_a) * raw_mic_r + self.itd_xover_a * self.itd_lp_r);
        let hf_l = mic_l_prox - self.itd_lp_l;
        let hf_r = raw_mic_r - self.itd_lp_r;
        let iw = self.itd_write;
        self.itd_buf_l[iw] = hf_l;
        self.itd_buf_r[iw] = hf_r;
        self.itd_write = (iw + 1) & (ITD_BUF_LEN - 1);

        let itd_span = (0.00012 + 0.00022 * self.stereo_width) * self.sample_rate;
        let delay_l = clamp(itd_span * mb * 0.65, 0.0, (ITD_BUF_LEN - 3) as f32);
        let delay_r = clamp(itd_span * (1.0 - mb * 0.45), 0.0, (ITD_BUF_LEN - 3) as f32);

        let dli = delay_l as usize;
        let dlf = delay_l - (dli as f32);
        let dl0 = iw.wrapping_sub(dli) & (ITD_BUF_LEN - 1);
        let dl1 = iw.wrapping_sub(dli + 1) & (ITD_BUF_LEN - 1);
        let hf_l_del = self.itd_buf_l[dl0] * (1.0 - dlf) + self.itd_buf_l[dl1] * dlf;

        let dri = delay_r as usize;
        let drf = delay_r - (dri as f32);
        let dr0 = iw.wrapping_sub(dri) & (ITD_BUF_LEN - 1);
        let dr1 = iw.wrapping_sub(dri + 1) & (ITD_BUF_LEN - 1);
        let hf_r_del = self.itd_buf_r[dr0] * (1.0 - drf) + self.itd_buf_r[dr1] * drf;

        let mic_l = self.itd_lp_l + hf_l_del;
        let mic_r = self.itd_lp_r + hf_r_del;

        // Wooden-shaped per-string spatial tilt (240 Hz HPF .. 3.4 kHz LPF -> zero raw piezo grit & zero low-end side cancel)
        self.tilt_hp_st = sanitize((1.0 - self.tilt_hp_a) * tilt + self.tilt_hp_a * self.tilt_hp_st);
        let tilt_hp = tilt - self.tilt_hp_st;
        self.tilt_lp_st = sanitize((1.0 - self.tilt_lp_a) * tilt_hp + self.tilt_lp_a * self.tilt_lp_st);
        let wood_tilt = self.tilt_lp_st;

        // Stereo width via M/S processing + wooden-shaped per-string separation + x-rocking dipole bloom
        let mid = 0.5 * (mic_l + mic_r);
        let side = 0.5 * (mic_l - mic_r) * (0.20 + 1.25 * self.stereo_width);
        let str_pan_body = wood_tilt * 0.085 * self.stereo_width;
        let rock_dip = y_rock * 0.065 * self.stereo_width;
        let body_l = mid + side - str_pan_body + rock_dip;
        let body_r = mid - side + str_pan_body - rock_dip * 0.82;

        // Blend subtle tactile direct saddle feed with full acoustic body IR (per-string micro-pan on saddle cues)
        let direct_l = (bf - tilt * 0.14 * self.stereo_width) * self.direct_feed_gain;
        let direct_r = (bf + tilt * 0.14 * self.stereo_width) * self.direct_feed_gain;
        let mix = self.body_mix;
        let out_l = direct_l * (1.0 - mix * 0.65) + body_l * mix;
        let out_r = direct_r * (1.0 - mix * 0.65) + body_r * mix;

        // Parametric Helmholtz A0 peaking trim + high-shelf + FDN input HP/LP + 3-stage diffuser (L/R paired SIMD on WASM)
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let (mut out_l, mut out_r, in_l, in_r) = {
            let v_in = f32x4(out_l, out_r, 0.0, 0.0);
            let v_x1 = f32x4(self.air_x1_l, self.air_x1_r, 0.0, 0.0);
            let v_x2 = f32x4(self.air_x2_l, self.air_x2_r, 0.0, 0.0);
            let v_y1 = f32x4(self.air_y1_l, self.air_y1_r, 0.0, 0.0);
            let v_y2 = f32x4(self.air_y2_l, self.air_y2_r, 0.0, 0.0);

            let v_air = sanitize_f32x4(f32x4_sub(
                f32x4_sub(
                    f32x4_add(
                        f32x4_add(
                            f32x4_mul(f32x4_splat(self.air_b0), v_in),
                            f32x4_mul(f32x4_splat(self.air_b1), v_x1),
                        ),
                        f32x4_mul(f32x4_splat(self.air_b2), v_x2),
                    ),
                    f32x4_mul(f32x4_splat(self.air_a1), v_y1),
                ),
                f32x4_mul(f32x4_splat(self.air_a2), v_y2),
            ));
            self.air_x2_l = self.air_x1_l;
            self.air_x2_r = self.air_x1_r;
            self.air_x1_l = out_l;
            self.air_x1_r = out_r;
            self.air_y2_l = self.air_y1_l;
            self.air_y2_r = self.air_y1_r;
            self.air_y1_l = f32x4_extract_lane::<0>(v_air);
            self.air_y1_r = f32x4_extract_lane::<1>(v_air);

            // Smooth high-shelf brightness trim (L/R SIMD)
            let v_sh_a = f32x4_splat(self.shelf_a);
            let v_sh_b = f32x4_splat(1.0 - self.shelf_a);
            let v_sh_lp = f32x4_add(
                f32x4_mul(v_sh_b, v_air),
                f32x4_mul(v_sh_a, f32x4(self.shelf_lp_l, self.shelf_lp_r, 0.0, 0.0)),
            );
            self.shelf_lp_l = f32x4_extract_lane::<0>(v_sh_lp);
            self.shelf_lp_r = f32x4_extract_lane::<1>(v_sh_lp);
            let v_out = f32x4_add(
                v_air,
                f32x4_mul(f32x4_sub(v_air, v_sh_lp), f32x4_splat(self.shelf_gain)),
            );

            // FDN input HPF + LPF (L/R SIMD)
            let v_hp_a = f32x4_splat(self.fdn_hp_a);
            let v_hp_st = f32x4_add(
                f32x4_mul(f32x4_splat(1.0 - self.fdn_hp_a), v_out),
                f32x4_mul(v_hp_a, f32x4(self.fdn_hp_l, self.fdn_hp_r, 0.0, 0.0)),
            );
            self.fdn_hp_l = f32x4_extract_lane::<0>(v_hp_st);
            self.fdn_hp_r = f32x4_extract_lane::<1>(v_hp_st);
            let v_hp = f32x4_sub(v_out, v_hp_st);

            let v_ilp_a = f32x4_splat(self.fdn_in_lp_a);
            let v_ilp = f32x4_add(
                f32x4_mul(f32x4_splat(1.0 - self.fdn_in_lp_a), v_hp),
                f32x4_mul(v_ilp_a, f32x4(self.fdn_in_lp_l, self.fdn_in_lp_r, 0.0, 0.0)),
            );
            self.fdn_in_lp_l = f32x4_extract_lane::<0>(v_ilp);
            self.fdn_in_lp_r = f32x4_extract_lane::<1>(v_ilp);

            // 3-stage Schroeder allpass diffuser (L/R paired SIMD)
            let d1i = self.diff1_idx;
            let d1_rd = f32x4(self.diff1_l[d1i], self.diff1_r[d1i], 0.0, 0.0);
            let g1 = f32x4_splat(0.56);
            let d1_v = sanitize_f32x4(f32x4_sub(v_ilp, f32x4_mul(g1, d1_rd)));
            self.diff1_l[d1i] = f32x4_extract_lane::<0>(d1_v);
            self.diff1_r[d1i] = f32x4_extract_lane::<1>(d1_v);
            let d1_out = f32x4_add(d1_rd, f32x4_mul(g1, d1_v));
            self.diff1_idx = if d1i + 1 >= self.diff1_len { 0 } else { d1i + 1 };

            let d2i = self.diff2_idx;
            let d2_rd = f32x4(self.diff2_l[d2i], self.diff2_r[d2i], 0.0, 0.0);
            let g2 = f32x4_splat(0.52);
            let d2_v = sanitize_f32x4(f32x4_sub(d1_out, f32x4_mul(g2, d2_rd)));
            self.diff2_l[d2i] = f32x4_extract_lane::<0>(d2_v);
            self.diff2_r[d2i] = f32x4_extract_lane::<1>(d2_v);
            let d2_out = f32x4_add(d2_rd, f32x4_mul(g2, d2_v));
            self.diff2_idx = if d2i + 1 >= self.diff2_len { 0 } else { d2i + 1 };

            let d3i = self.diff3_idx;
            let d3_rd = f32x4(self.diff3_l[d3i], self.diff3_r[d3i], 0.0, 0.0);
            let g3 = f32x4_splat(0.48);
            let d3_v = sanitize_f32x4(f32x4_sub(d2_out, f32x4_mul(g3, d3_rd)));
            self.diff3_l[d3i] = f32x4_extract_lane::<0>(d3_v);
            self.diff3_r[d3i] = f32x4_extract_lane::<1>(d3_v);
            let d3_out = f32x4_add(d3_rd, f32x4_mul(g3, d3_v));
            self.diff3_idx = if d3i + 1 >= self.diff3_len { 0 } else { d3i + 1 };

            (
                f32x4_extract_lane::<0>(v_out),
                f32x4_extract_lane::<1>(v_out),
                f32x4_extract_lane::<0>(d3_out),
                f32x4_extract_lane::<1>(d3_out),
            )
        };

        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        let (mut out_l, mut out_r, in_l, in_r) = {
            let mut out_l = out_l;
            let mut out_r = out_r;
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

            // 3-stage Schroeder allpass diffuser input conditioning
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
            let il = d3l_rd + 0.48 * d3l_v;

            let d3r_rd = self.diff3_r[d3i];
            let d3r_v = d2r_out - 0.48 * d3r_rd;
            self.diff3_r[d3i] = sanitize(d3r_v);
            let ir = d3r_rd + 0.48 * d3r_v;
            self.diff3_idx = if d3i + 1 >= self.diff3_len { 0 } else { d3i + 1 };

            (out_l, out_r, il, ir)
        };

        // Hybrid Early Reflections: 28% pre-diffuser crisp wooden booth first bounce + 72% diffused ER
        let er_src_l = 0.28 * self.fdn_in_lp_l + 0.72 * in_l;
        let er_src_r = 0.28 * self.fdn_in_lp_r + 0.72 * in_r;
        self.er_lp_l = sanitize((1.0 - self.er_lp_a) * er_src_l + self.er_lp_a * self.er_lp_l);
        self.er_lp_r = sanitize((1.0 - self.er_lp_a) * er_src_r + self.er_lp_a * self.er_lp_r);
        let erw = self.er_write;
        self.er_buf_l[erw] = self.er_lp_l;
        self.er_buf_r[erw] = self.er_lp_r;
        self.er_write = (erw + 1) & (ER_BUF_LEN - 1);
        let er_mask = ER_BUF_LEN - 1;
        let er_l = 0.42 * self.er_buf_l[erw.wrapping_sub(self.er_taps_l[0]) & er_mask]
            - 0.32 * self.er_buf_r[erw.wrapping_sub(self.er_taps_l[1]) & er_mask]
            + 0.25 * self.er_buf_l[erw.wrapping_sub(self.er_taps_l[2]) & er_mask]
            - 0.18 * self.er_buf_r[erw.wrapping_sub(self.er_taps_l[3]) & er_mask];
        let er_r = 0.40 * self.er_buf_r[erw.wrapping_sub(self.er_taps_r[0]) & er_mask]
            + 0.31 * self.er_buf_l[erw.wrapping_sub(self.er_taps_r[1]) & er_mask]
            - 0.24 * self.er_buf_r[erw.wrapping_sub(self.er_taps_r[2]) & er_mask]
            + 0.19 * self.er_buf_l[erw.wrapping_sub(self.er_taps_r[3]) & er_mask];

        // Modulated 8-channel unitary Hadamard FDN with Jot delay-proportional 2-band absorption & full 8ch output:
        let (room_l, room_r) = {
            const INV_SQRT8: f32 = 0.35355339;
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                let two_pi = f32x4_splat(TWO_PI);
                let five = f32x4_splat(5.0);
                let four = f32x4_splat(4.0);
                let one = f32x4_splat(1.0);

                #[inline]
                fn fdn_read_pair(buf: &[f32; FDN_BUF_LEN], w_idx: usize, len: usize, m: usize) -> (f32, f32) {
                    let sum = w_idx + m;
                    let r0 = if sum >= len { sum - len } else { sum };
                    let r1 = if r0 + 1 >= len { 0 } else { r0 + 1 };
                    (buf[r0], buf[r1])
                }

                #[inline]
                fn hadamard4_unnorm(v: v128) -> v128 {
                    let p_even = i32x4_shuffle::<0, 0, 2, 2>(v, v);
                    let p_odd = i32x4_shuffle::<1, 1, 3, 3>(v, v);
                    let s1 = f32x4_add(p_even, f32x4_mul(p_odd, f32x4(1.0, -1.0, 1.0, -1.0)));
                    let q_lo = i32x4_shuffle::<0, 1, 0, 1>(s1, s1);
                    let q_hi = i32x4_shuffle::<2, 3, 2, 3>(s1, s1);
                    f32x4_add(q_lo, f32x4_mul(q_hi, f32x4(1.0, 1.0, -1.0, -1.0)))
                }

                // Group 0 (channels 0..4)
                let ph0_raw = unsafe {
                    f32x4_add(
                        v128_load(self.fdn_mod_phase.as_ptr() as *const v128),
                        v128_load(self.fdn_mod_inc.as_ptr() as *const v128),
                    )
                };
                let ph0 = f32x4_sub(ph0_raw, v128_and(two_pi, f32x4_ge(ph0_raw, two_pi)));
                unsafe { v128_store(self.fdn_mod_phase.as_mut_ptr() as *mut v128, ph0); }
                let mod0 = f32x4_add(five, f32x4_mul(four, sin_f32x4(ph0)));
                let mi0 = i32x4_trunc_sat_f32x4(mod0);
                let mf0 = f32x4_sub(mod0, f32x4_convert_i32x4(mi0));

                let (a0, b0) = fdn_read_pair(&self.fdn_buf[0], self.fdn_idx[0], self.fdn_len[0], i32x4_extract_lane::<0>(mi0) as usize);
                let (a1, b1) = fdn_read_pair(&self.fdn_buf[1], self.fdn_idx[1], self.fdn_len[1], i32x4_extract_lane::<1>(mi0) as usize);
                let (a2, b2) = fdn_read_pair(&self.fdn_buf[2], self.fdn_idx[2], self.fdn_len[2], i32x4_extract_lane::<2>(mi0) as usize);
                let (a3, b3) = fdn_read_pair(&self.fdn_buf[3], self.fdn_idx[3], self.fdn_len[3], i32x4_extract_lane::<3>(mi0) as usize);
                let vs0 = f32x4(a0, a1, a2, a3);
                let raw0 = f32x4_add(vs0, f32x4_mul(f32x4_sub(f32x4(b0, b1, b2, b3), vs0), mf0));
                let lp_a0 = unsafe { v128_load(self.fdn_lp_a.as_ptr() as *const v128) };
                let lp_b0 = f32x4_sub(one, lp_a0);
                let prev_lp0 = unsafe { v128_load(self.fdn_lp.as_ptr() as *const v128) };
                let lp0 = sanitize_f32x4(f32x4_add(f32x4_mul(lp_b0, raw0), f32x4_mul(lp_a0, prev_lp0)));
                unsafe { v128_store(self.fdn_lp.as_mut_ptr() as *mut v128, lp0); }
                let vy0 = f32x4_mul(lp0, unsafe { v128_load(self.fdn_gain.as_ptr() as *const v128) });

                // Group 1 (channels 4..8)
                let ph1_raw = unsafe {
                    f32x4_add(
                        v128_load(self.fdn_mod_phase.as_ptr().add(4) as *const v128),
                        v128_load(self.fdn_mod_inc.as_ptr().add(4) as *const v128),
                    )
                };
                let ph1 = f32x4_sub(ph1_raw, v128_and(two_pi, f32x4_ge(ph1_raw, two_pi)));
                unsafe { v128_store(self.fdn_mod_phase.as_mut_ptr().add(4) as *mut v128, ph1); }
                let mod1 = f32x4_add(five, f32x4_mul(four, sin_f32x4(ph1)));
                let mi1 = i32x4_trunc_sat_f32x4(mod1);
                let mf1 = f32x4_sub(mod1, f32x4_convert_i32x4(mi1));

                let (a4, b4) = fdn_read_pair(&self.fdn_buf[4], self.fdn_idx[4], self.fdn_len[4], i32x4_extract_lane::<0>(mi1) as usize);
                let (a5, b5) = fdn_read_pair(&self.fdn_buf[5], self.fdn_idx[5], self.fdn_len[5], i32x4_extract_lane::<1>(mi1) as usize);
                let (a6, b6) = fdn_read_pair(&self.fdn_buf[6], self.fdn_idx[6], self.fdn_len[6], i32x4_extract_lane::<2>(mi1) as usize);
                let (a7, b7) = fdn_read_pair(&self.fdn_buf[7], self.fdn_idx[7], self.fdn_len[7], i32x4_extract_lane::<3>(mi1) as usize);
                let vs1 = f32x4(a4, a5, a6, a7);
                let raw1 = f32x4_add(vs1, f32x4_mul(f32x4_sub(f32x4(b4, b5, b6, b7), vs1), mf1));
                let lp_a1 = unsafe { v128_load(self.fdn_lp_a.as_ptr().add(4) as *const v128) };
                let lp_b1 = f32x4_sub(one, lp_a1);
                let prev_lp1 = unsafe { v128_load(self.fdn_lp.as_ptr().add(4) as *const v128) };
                let lp1 = sanitize_f32x4(f32x4_add(f32x4_mul(lp_b1, raw1), f32x4_mul(lp_a1, prev_lp1)));
                unsafe { v128_store(self.fdn_lp.as_mut_ptr().add(4) as *mut v128, lp1); }
                let vy1 = f32x4_mul(lp1, unsafe { v128_load(self.fdn_gain.as_ptr().add(4) as *const v128) });

                // Exact unitary 8x8 Walsh-Hadamard transform via 2x 4x4 + final butterfly
                let h0 = hadamard4_unnorm(vy0);
                let h1 = hadamard4_unnorm(vy1);
                let sc = f32x4_splat(INV_SQRT8);
                let vm0 = f32x4_mul(f32x4_add(h0, h1), sc);
                let vm1 = f32x4_mul(f32x4_sub(h0, h1), sc);

                let v_inj0 = f32x4(in_l * 0.36, in_r * 0.36, -in_l * 0.34, in_r * 0.34);
                let v_inj1 = f32x4(in_l * 0.34, -in_r * 0.36, -in_l * 0.36, -in_r * 0.34);
                let vf0 = sanitize_f32x4(f32x4_add(vm0, v_inj0));
                let vf1 = sanitize_f32x4(f32x4_add(vm1, v_inj1));

                let feeds = [
                    f32x4_extract_lane::<0>(vf0),
                    f32x4_extract_lane::<1>(vf0),
                    f32x4_extract_lane::<2>(vf0),
                    f32x4_extract_lane::<3>(vf0),
                    f32x4_extract_lane::<0>(vf1),
                    f32x4_extract_lane::<1>(vf1),
                    f32x4_extract_lane::<2>(vf1),
                    f32x4_extract_lane::<3>(vf1),
                ];
                for k in 0..FDN_CH {
                    let idx = self.fdn_idx[k];
                    self.fdn_buf[k][idx] = feeds[k];
                    self.fdn_idx[k] = if idx + 1 >= self.fdn_len[k] { 0 } else { idx + 1 };
                }

                // Orthogonal full-8ch stereo output tap: pulls equally from all 8 delay lines (2x echo density!)
                let m1 = f32x4_extract_lane::<1>(vm0);
                let m2 = f32x4_extract_lane::<2>(vm0);
                let m5 = f32x4_extract_lane::<1>(vm1);
                let m6 = f32x4_extract_lane::<2>(vm1);
                let rl = 0.5 * (m1 + m2 + m5 - m6);
                let rr = 0.5 * (m1 - m2 - m5 - m6);
                (rl, rr)
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            {
                let mut y = [0.0f32; FDN_CH];
                for k in 0..FDN_CH {
                    let len = self.fdn_len[k];
                    let w_idx = self.fdn_idx[k];
                    self.fdn_mod_phase[k] += self.fdn_mod_inc[k];
                    if self.fdn_mod_phase[k] >= TWO_PI {
                        self.fdn_mod_phase[k] -= TWO_PI;
                    }
                    let mod_off = 5.0 + 4.0 * sin_f32(self.fdn_mod_phase[k]); // in [1.0, 9.0]
                    let m_int = mod_off as usize;
                    let m_frac = mod_off - (m_int as f32);
                    let sum = w_idx + m_int;
                    let r0 = if sum >= len { sum - len } else { sum };
                    let r1 = if r0 + 1 >= len { 0 } else { r0 + 1 };
                    let raw = self.fdn_buf[k][r0] * (1.0 - m_frac) + self.fdn_buf[k][r1] * m_frac;
                    let a_k = self.fdn_lp_a[k];
                    self.fdn_lp[k] = sanitize((1.0 - a_k) * raw + a_k * self.fdn_lp[k]);
                    y[k] = self.fdn_lp[k] * self.fdn_gain[k];
                }
                // Exact unitary 8x8 Walsh-Hadamard feedback mix
                let a0 = y[0] + y[1] + y[2] + y[3];
                let a1 = y[0] - y[1] + y[2] - y[3];
                let a2 = y[0] + y[1] - y[2] - y[3];
                let a3 = y[0] - y[1] - y[2] + y[3];
                let b0 = y[4] + y[5] + y[6] + y[7];
                let b1 = y[4] - y[5] + y[6] - y[7];
                let b2 = y[4] + y[5] - y[6] - y[7];
                let b3 = y[4] - y[5] - y[6] + y[7];
                let m = [
                    (a0 + b0) * INV_SQRT8,
                    (a1 + b1) * INV_SQRT8,
                    (a2 + b2) * INV_SQRT8,
                    (a3 + b3) * INV_SQRT8,
                    (a0 - b0) * INV_SQRT8,
                    (a1 - b1) * INV_SQRT8,
                    (a2 - b2) * INV_SQRT8,
                    (a3 - b3) * INV_SQRT8,
                ];
                let feeds = [
                    m[0] + in_l * 0.36,
                    m[1] + in_r * 0.36,
                    m[2] - in_l * 0.34,
                    m[3] + in_r * 0.34,
                    m[4] + in_l * 0.34,
                    m[5] - in_r * 0.36,
                    m[6] - in_l * 0.36,
                    m[7] - in_r * 0.34,
                ];
                for k in 0..FDN_CH {
                    let idx = self.fdn_idx[k];
                    self.fdn_buf[k][idx] = sanitize(feeds[k]);
                    self.fdn_idx[k] = if idx + 1 >= self.fdn_len[k] { 0 } else { idx + 1 };
                }
                // Orthogonal full-8ch stereo output tap: pulls equally from all 8 delay lines (2x echo density!)
                (0.5 * (m[1] + m[2] + m[5] - m[6]), 0.5 * (m[1] - m[2] - m[5] - m[6]))
            }
        };
        // Independent studio room ambience wet gain (diffused booth ER + 8ch Hadamard FDN)
        let room_wet = 0.24 * self.room_mix * (0.45 + 0.55 * self.stereo_width);
        out_l += (room_l * 0.88 + er_l * 0.26) * room_wet;
        out_r += (room_r * 0.88 + er_r * 0.26) * room_wet;

        // First-order DC blocker (sample-rate-calibrated ~18 Hz)
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let v_out = f32x4(out_l, out_r, 0.0, 0.0);
            let v_x1 = f32x4(self.dc_x1_l, self.dc_x1_r, 0.0, 0.0);
            let v_y1 = f32x4(self.dc_y1_l, self.dc_y1_r, 0.0, 0.0);
            let v_dc = sanitize_f32x4(f32x4_add(
                f32x4_sub(v_out, v_x1),
                f32x4_mul(f32x4_splat(self.dc_r), v_y1),
            ));
            self.dc_x1_l = out_l;
            self.dc_x1_r = out_r;
            self.dc_y1_l = f32x4_extract_lane::<0>(v_dc);
            self.dc_y1_r = f32x4_extract_lane::<1>(v_dc);
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            let dc_r = self.dc_r;
            let yl = out_l - self.dc_x1_l + dc_r * self.dc_y1_l;
            self.dc_x1_l = out_l;
            self.dc_y1_l = sanitize(yl);

            let yr = out_r - self.dc_x1_r + dc_r * self.dc_y1_r;
            self.dc_x1_r = out_r;
            self.dc_y1_r = sanitize(yr);
        }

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
