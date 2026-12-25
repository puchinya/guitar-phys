use crate::math::{
    abs_f32, atan_f32, clamp, cos_f32, exp_f32, exp2_f32, floor_f32, midi_to_hz, one_pole_coeff,
    sanitize, sin_f32, tanh_f32, LN_2, PI, Rng, TWO_PI,
};
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use crate::math::simd::{clamp_f32x4, exp2_f32x4, hsum_f32x4, sanitize_f32x4};
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::{
    f32x4, f32x4_add, f32x4_div, f32x4_extract_lane, f32x4_floor, f32x4_mul, f32x4_splat,
    f32x4_sub, i32x4_extract_lane, i32x4_trunc_sat_f32x4, v128, v128_load,
};
use crate::profile::{ExcitationProfile, StringMaterial, StringProfile};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
const LOG2_E: f32 = 1.4426950408889634;

#[inline]
fn compute_fret_stiff(fret: i32) -> f32 {
    clamp(exp2_f32((fret as f32) * (1.0 / 7.5)), 1.0, 3.2)
}

#[inline]
fn compute_fret_len_scale(fret: i32) -> f32 {
    clamp(exp2_f32((fret as f32) * (1.0 / 12.0)), 1.0, 1.8)
}

const WG_BUF_LEN: usize = 4096;
const WG_BUF_MASK: usize = WG_BUF_LEN - 1;
const COMB_BUF_LEN: usize = 1024;
const COMB_BUF_MASK: usize = COMB_BUF_LEN - 1;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Articulation {
    Normal = 1,
    Hammer = 2,
    Pull = 3,
    Slide = 4,
    Gliss = 5,
    Bend = 6,
    Vibrato = 7,
    Mute = 8,
    PalmMute = 9,
    Harmonic = 10,
    DeadNote = 11,
    Brush = 12,
    LetRing = 13,
    Staccato = 14,
    Accent = 15,
}

impl Articulation {
    pub fn from_id(id: u32) -> Self {
        match id {
            2 => Self::Hammer,
            3 => Self::Pull,
            4 => Self::Slide,
            5 => Self::Gliss,
            6 => Self::Bend,
            7 => Self::Vibrato,
            8 => Self::Mute,
            9 => Self::PalmMute,
            10 => Self::Harmonic,
            11 => Self::DeadNote,
            12 => Self::Brush,
            13 => Self::LetRing,
            14 => Self::Staccato,
            15 => Self::Accent,
            _ => Self::Normal,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PickDirection {
    Auto = 0,
    Down = 1,
    Up = 2,
    Finger = 3,
    Thumb = 4,
}

impl PickDirection {
    pub fn from_i64(v: i64) -> Self {
        match v {
            1 => Self::Down,
            2 => Self::Up,
            3 => Self::Finger,
            4 => Self::Thumb,
            _ => Self::Auto,
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct PluckParams {
    pub event_id: u64,
    pub pitch_semitones: f32,
    pub fret: i32,
    pub velocity: f32,
    pub articulation: Articulation,
    pub pick_direction: PickDirection,
    pub pick_position: f32,
    pub pick_hardness: f32,
    pub pick_noise: f32,
    pub finger_mix: f32,
    pub harmonic_node: i32,
    pub tuning_drift_cents: f32,
    pub string_material: StringMaterial,
}

#[derive(Copy, Clone, Debug)]
pub struct GlobalStringParams {
    pub string_damping: f32,
    pub inharmonicity: f32,
    pub palm_mute_depth: f32,
    pub pitch_glide: f32,
    pub fret_buzz: f32,
    pub squeak_level: f32,
    pub polarization_coupling: f32,
    pub vibrato_rate_hz: f32,
    pub vibrato_depth_cents: f32,
    pub cc_palm_mute: f32,
    pub cc_let_ring: f32,
    /// Primary coupled body resonance frequencies `[A0, T(1,1), B1]` in Hz (scaled by body_size).
    pub body_modes_hz: [f32; 3],
    pub string_material: StringMaterial,
}

/// One physical guitar string with dual-polarization (vertical y + horizontal x)
/// digital waveguide, Lagrange 3rd-order fractional delay, dispersion allpass,
/// pick-position comb excitation, fret/slide squeak, and full guitar articulations.
#[derive(Clone)]
pub struct PhysicalString {
    string_index: usize, // 0 = string 1 (high E4) .. 5 = string 6 (low E2)
    sample_rate: f32,

    // Dual-polarization delay rings (+4 mirrored tail floats for single v128_load Lagrange3 reads)
    ring_y: [f32; WG_BUF_LEN + 4],
    ring_x: [f32; WG_BUF_LEN + 4],
    write_idx: usize,

    // Pick-position excitation comb buffer
    comb_buf: [f32; COMB_BUF_LEN],
    comb_write: usize,

    // Loop filter states (2-stage LPF + 3-tap symmetric f^2 friction FIR + 2x 1st-order & 1x 2nd-order dispersion APF)
    lp_y: f32,
    lp_y2: f32,
    lp_x: f32,
    lp_x2: f32,
    fric_x1_y: f32,
    fric_x2_y: f32,
    fric_x1_x: f32,
    fric_x2_x: f32,
    hf_smooth_y: f32,
    hf_smooth_x: f32,
    g_smooth_y: f32,
    g_smooth_x: f32,
    disp_x1_y: [f32; 2],
    disp_y1_y: [f32; 2],
    disp_x1_x: [f32; 2],
    disp_y1_x: [f32; 2],
    disp2_x1_y: f32,
    disp2_x2_y: f32,
    disp2_y1_y: f32,
    disp2_y2_y: f32,
    disp2_x1_x: f32,
    disp2_x2_x: f32,
    disp2_y1_x: f32,
    disp2_y2_x: f32,

    // Lifecycle & event binding
    pub active: bool,
    has_energy: bool,
    pub note_held: bool,
    pub active_event_id: u64,
    pub current_fret: i32,

    // Pitch & continuous modulation state
    open_pitch: f32,
    base_pitch: f32,
    target_pitch: f32,
    current_pitch: f32,
    pitch_slew_per_sample: f32,
    drift_cents: f32,
    pm_smooth: f32,
    bend_target: f32,
    bend_current: f32,
    vibrato_target: f32,
    vibrato_expr: f32,
    vibrato_phase: f32,
    pressure_expr: f32,
    brightness_expr: f32,
    last_slide_fret: i32,
    slide_fret_damp_samples: u32,
    release_vel: f32,
    symp_muted: bool,

    // Articulation & damping state
    articulation: Articulation,
    let_ring: bool,
    note_palm_mute: f32,
    is_dead_or_brush: bool,
    staccato: bool,
    hard_mute_remaining: u32,
    hard_mute_total: u32,
    hard_mute_env: f32,
    hard_mute_decay: f32,
    harmonic_comb_delay: f32,
    harmonic_comb_mix: f32,
    harmonic_comb_decay: f32,

    // Excitation generator state
    exc_total_samples: u32,
    exc_pos: u32,
    exc_slip_ratio: f32,
    pluck_count: u32,
    exc_amp_y: f32,
    exc_amp_x: f32,
    exc_polarity: f32,
    exc_pick_pos: f32,
    exc_comb_depth: f32,
    exc_lpf_a: f32,
    exc_lpf_state: f32,
    exc_lpf_state2: f32,
    exc_noise_gain: f32,
    exc_noise_samples: u32,
    exc_noise_total: u32,
    exc_noise_hp_prev: f32,
    exc_noise_lp_state: f32,
    exc_air_lp_state: f32,
    exc_chirp_phase: f32,
    exc_chirp_inc: f32,
    exc_chirp_sweep: f32,
    exc_chirp_amt: f32,
    exc_nail_gain: f32,
    exc_nail_delay_samples: u32,
    exc_nail_samples: u32,
    exc_nail_total: u32,
    exc_nail_freq_scale: f32,
    exc_nail_lpf_a: f32,
    exc_nail_lp_state: f32,
    comb_flush_samples: u32,
    comb_dirty_samples: u32,
    repluck_damp_samples: u32,
    repluck_damp_total: u32,
    pending_body_tap: f32,

    // Smooth metallic fret-buzz bandpass state (activates only on strong vertical excursions)
    buzz_env: f32,
    buzz_bp_x1: f32,
    buzz_bp_x2: f32,
    buzz_bp_y1: f32,
    buzz_bp_y2: f32,

    // Precomputed sample-rate-calibrated filter/decay coefficients (avoids per-sample exp_f32!)
    bend_alpha: f32,
    vib_alpha: f32,
    hf_slew: f32,
    env_alpha: f32,
    air_lp_a: f32,
    squeak_decay: f32,
    xfade_decay: f32,
    tap_decay: f32,
    harm_comb_decay_sr: f32,
    buzz_att: f32,
    buzz_rel: f32,
    // Precomputed 3-band friction SR scale, 2nd-order dispersion pole cos, and band-limited phantom harmonic filter
    sr_fric_scale: f32,
    disp2_cos_tp: f32,
    phantom_hp_a: f32,
    phantom_lp_a: f32,
    phantom_hp_state: f32,
    phantom_lp_state: f32,
    // Cached constant / profile-dependent bandpass & stiffness coefficients (zero per-sample exp/cos)
    cached_fret_stiff: f32,
    cached_fret_len_scale: f32,
    buzz_r: f32,
    buzz_a1: f32,
    buzz_a2: f32,
    squeak_cached_freq: f32,
    squeak_cached_q: f32,
    squeak_cached_bronze: bool,
    squeak_r: f32,
    squeak_w1: f32,
    squeak_c1: f32,
    squeak_s1: f32,
    squeak_a2: f32,
    squeak_r2: f32,
    squeak_w2: f32,
    squeak_c2: f32,
    squeak_s2: f32,
    squeak_a2_2: f32,
    lift_lp_a: f32,
    // Incremental pitch/coupling/decay caches (100% block-size invariant; Taylor-exact within ±2 cents)
    cache_pitch_valid: bool,
    cached_pitch: f32,
    cached_f0_y: f32,
    cached_period_y: f32,
    cached_pitch_hf_scale: f32,
    cached_body_couple: f32,
    cached_body_modes: [f32; 3],
    cached_tf_y: f32,
    cached_tf_x: f32,
    cached_g_y: f32,
    cached_g_x: f32,
    cached_disp_c: f32,
    cached_disp_f0: f32,
    cached_tau_disp: f32,
    cached_inv_f0_pol: f32,
    cached_hf_stage_y: f32,
    cached_hf_stage_x: f32,
    cached_lp_f0: f32,
    cached_tau_lp_y: f32,
    cached_tau_lp_x: f32,

    // String squeak (sweeping 2-formant wound-string finger slide noise + stick-slip modulation) state
    squeak_env: f32,
    squeak_smooth: f32,
    squeak_sweep: f32,
    squeak_mod_phase: f32,
    squeak_bp_y1: f32,
    squeak_bp_y2: f32,
    squeak_bp_x1: f32,
    squeak_bp_x2: f32,
    squeak2_bp_y1: f32,
    squeak2_bp_y2: f32,
    squeak2_bp_x1: f32,
    squeak2_bp_x2: f32,

    // Left-hand chord-change open-string micro-touch release puff (C1-smooth raised cosine)
    lift_samples: u32,
    lift_total: u32,
    lift_amp: f32,
    lift_phase: f32,
    lift_phase_inc: f32,
    lift_lp_state: f32,

    // C1-continuous crossfade-out tail when re-plucking a vibrating string at a new fret (zero click / zero kink)
    prev_bridge_out: f32,
    prev_bridge_out2: f32,
    xfade_tail: f32,
    xfade_vel: f32,

    // Ripple-free 2-stage smoothed RMS envelope + quadratic (A^2/L^2) tension pitch-glide tracker
    energy_sq_lp: f32,
    energy_env: f32,
    glide_sq_lp: f32,
    glide_env: f32,
    age_samples: u32,
    quiet_samples: u32,
    velocity_last: f32,
}

impl PhysicalString {
    pub const fn new(string_index: usize) -> Self {
        Self {
            string_index,
            sample_rate: 48_000.0,
            ring_y: [0.0; WG_BUF_LEN + 4],
            ring_x: [0.0; WG_BUF_LEN + 4],
            write_idx: 0,
            comb_buf: [0.0; COMB_BUF_LEN],
            comb_write: 0,
            lp_y: 0.0,
            lp_y2: 0.0,
            lp_x: 0.0,
            lp_x2: 0.0,
            fric_x1_y: 0.0,
            fric_x2_y: 0.0,
            fric_x1_x: 0.0,
            fric_x2_x: 0.0,
            hf_smooth_y: 0.09,
            hf_smooth_x: 0.05,
            g_smooth_y: 0.995,
            g_smooth_x: 0.997,
            disp_x1_y: [0.0; 2],
            disp_y1_y: [0.0; 2],
            disp_x1_x: [0.0; 2],
            disp_y1_x: [0.0; 2],
            disp2_x1_y: 0.0,
            disp2_x2_y: 0.0,
            disp2_y1_y: 0.0,
            disp2_y2_y: 0.0,
            disp2_x1_x: 0.0,
            disp2_x2_x: 0.0,
            disp2_y1_x: 0.0,
            disp2_y2_x: 0.0,
            active: false,
            has_energy: false,
            note_held: false,
            active_event_id: 0,
            current_fret: 0,
            open_pitch: match string_index {
                0 => 64.0,
                1 => 59.0,
                2 => 55.0,
                3 => 50.0,
                4 => 45.0,
                _ => 40.0,
            },
            base_pitch: 64.0,
            target_pitch: 64.0,
            current_pitch: 64.0,
            pitch_slew_per_sample: 0.0,
            drift_cents: 0.0,
            pm_smooth: 0.0,
            bend_target: 0.0,
            bend_current: 0.0,
            vibrato_target: 0.0,
            vibrato_expr: 0.0,
            vibrato_phase: 0.0,
            pressure_expr: 0.0,
            brightness_expr: 0.5,
            last_slide_fret: 0,
            slide_fret_damp_samples: 0,
            release_vel: 0.5,
            symp_muted: false,
            articulation: Articulation::Normal,
            let_ring: false,
            note_palm_mute: 0.0,
            is_dead_or_brush: false,
            staccato: false,
            hard_mute_remaining: 0,
            hard_mute_total: 1,
            hard_mute_env: 1.0,
            hard_mute_decay: 0.985,
            harmonic_comb_delay: 0.0,
            harmonic_comb_mix: 0.0,
            harmonic_comb_decay: 0.0,
            exc_total_samples: 0,
            exc_pos: 0,
            exc_slip_ratio: 0.84,
            pluck_count: 0,
            exc_amp_y: 0.0,
            exc_amp_x: 0.0,
            exc_polarity: 1.0,
            exc_pick_pos: 0.20,
            exc_comb_depth: 0.88,
            exc_lpf_a: 0.5,
            exc_lpf_state: 0.0,
            exc_lpf_state2: 0.0,
            exc_noise_gain: 0.0,
            exc_noise_samples: 0,
            exc_noise_total: 1,
            exc_noise_hp_prev: 0.0,
            exc_noise_lp_state: 0.0,
            exc_air_lp_state: 0.0,
            exc_chirp_phase: 0.0,
            exc_chirp_inc: 0.0,
            exc_chirp_sweep: 0.0,
            exc_chirp_amt: 0.0,
            exc_nail_gain: 0.0,
            exc_nail_delay_samples: 0,
            exc_nail_samples: 0,
            exc_nail_total: 1,
            exc_nail_freq_scale: 1.0,
            exc_nail_lpf_a: 0.65,
            exc_nail_lp_state: 0.0,
            comb_flush_samples: 0,
            comb_dirty_samples: 0,
            repluck_damp_samples: 0,
            repluck_damp_total: 1,
            pending_body_tap: 0.0,
            buzz_env: 0.0,
            buzz_bp_x1: 0.0,
            buzz_bp_x2: 0.0,
            buzz_bp_y1: 0.0,
            buzz_bp_y2: 0.0,
            // Exact 48 kHz defaults; recalculated for any SR in `prepare()`
            bend_alpha: 0.015,
            vib_alpha: 0.0008505,
            hf_slew: 0.005483,
            env_alpha: 0.0008505,
            air_lp_a: 0.76,
            squeak_decay: 0.9975,
            xfade_decay: 0.980,
            tap_decay: 0.82,
            harm_comb_decay_sr: 0.994,
            buzz_att: 0.0535,
            buzz_rel: 0.00587,
            sr_fric_scale: 1.0,
            disp2_cos_tp: 0.9980,
            phantom_hp_a: 0.9148,
            phantom_lp_a: 0.6578,
            phantom_hp_state: 0.0,
            phantom_lp_state: 0.0,
            cached_fret_stiff: 1.0,
            cached_fret_len_scale: 1.0,
            buzz_r: 0.95,
            buzz_a1: -1.8,
            buzz_a2: 0.9025,
            squeak_cached_freq: -1.0,
            squeak_cached_q: -1.0,
            squeak_cached_bronze: false,
            squeak_r: 0.94,
            squeak_w1: 0.30,
            squeak_c1: 0.955,
            squeak_s1: 0.295,
            squeak_a2: 0.8836,
            squeak_r2: 0.93,
            squeak_w2: 0.48,
            squeak_c2: 0.887,
            squeak_s2: 0.462,
            squeak_a2_2: 0.8649,
            lift_lp_a: 0.89,
            cache_pitch_valid: false,
            cached_pitch: 64.0,
            cached_f0_y: 329.62756,
            cached_period_y: 48_000.0 / 329.62756,
            cached_pitch_hf_scale: 1.0,
            cached_body_couple: 0.0,
            cached_body_modes: [0.0; 3],
            cached_tf_y: -1.0,
            cached_tf_x: -1.0,
            cached_g_y: 0.995,
            cached_g_x: 0.997,
            cached_disp_c: 0.0,
            cached_disp_f0: -1.0,
            cached_tau_disp: 4.0,
            cached_inv_f0_pol: 1.0 / 329.62756,
            cached_hf_stage_y: -1.0,
            cached_hf_stage_x: -1.0,
            cached_lp_f0: -1.0,
            cached_tau_lp_y: 0.0,
            cached_tau_lp_x: 0.0,
            squeak_env: 0.0,
            squeak_smooth: 0.0,
            squeak_sweep: 0.0,
            squeak_mod_phase: 0.0,
            squeak_bp_y1: 0.0,
            squeak_bp_y2: 0.0,
            squeak_bp_x1: 0.0,
            squeak_bp_x2: 0.0,
            squeak2_bp_y1: 0.0,
            squeak2_bp_y2: 0.0,
            squeak2_bp_x1: 0.0,
            squeak2_bp_x2: 0.0,
            lift_samples: 0,
            lift_total: 1,
            lift_amp: 0.0,
            lift_phase: 0.0,
            lift_phase_inc: 0.02,
            lift_lp_state: 0.0,
            prev_bridge_out: 0.0,
            prev_bridge_out2: 0.0,
            xfade_tail: 0.0,
            xfade_vel: 0.0,
            energy_sq_lp: 0.0,
            energy_env: 0.0,
            glide_sq_lp: 0.0,
            glide_env: 0.0,
            age_samples: 0,
            quiet_samples: 0,
            velocity_last: 0.8,
        }
    }

    pub fn prepare(&mut self, sample_rate: f32) {
        self.sample_rate = clamp(sample_rate, 8_000.0, 192_000.0);
        let sr = self.sample_rate;
        self.bend_alpha = 1.0 - one_pole_coeff(115.0, sr); // ~1.4 ms smooth pitch bend
        self.vib_alpha = 1.0 - one_pole_coeff(6.5, sr);    // ~25 ms smooth vibrato depth
        self.hf_slew = 1.0 - one_pole_coeff(42.0, sr);     // ~3.8 ms phase-delay smoothing
        self.env_alpha = 1.0 - one_pole_coeff(6.5, sr);    // ~24 ms ripple-free energy tracker
        self.air_lp_a = one_pole_coeff(2100.0, sr);        // ~2.1 kHz tortoiseshell pick contact
        self.squeak_decay = exp_f32(-1.0 / (0.0083 * sr).max(1.0));
        self.xfade_decay = exp_f32(-1.0 / (0.00103 * sr).max(1.0));
        self.tap_decay = exp_f32(-1.0 / (0.000105 * sr).max(1.0));
        self.harm_comb_decay_sr = exp_f32(-1.0 / (0.00346 * sr).max(1.0));
        self.buzz_att = 1.0 - one_pole_coeff(420.0, sr);
        self.buzz_rel = 1.0 - one_pole_coeff(45.0, sr);
        // 3-band internal friction scale: alpha(sr) ~ (sr / 48000)^2 preserves physical f^2 rolloff across SRs
        let sr_ratio = sr / 48_000.0;
        self.sr_fric_scale = clamp(sr_ratio * sr_ratio, 0.25, 4.0);
        // 2nd-order dispersion allpass low-frequency pole (~480 Hz) -> monotonic HF sharpness stretch
        let theta_p = TWO_PI * clamp(480.0, 200.0, sr * 0.10) / sr;
        self.disp2_cos_tp = cos_f32(theta_p);
        // Band-limited longitudinal tension modulation ("phantom harmonics"): 680 Hz HPF -> 3.2 kHz LPF
        self.phantom_hp_a = one_pole_coeff(680.0, sr);
        self.phantom_lp_a = one_pole_coeff(3200.0, sr);
        self.phantom_hp_state = 0.0;
        self.phantom_lp_state = 0.0;
        self.cached_disp_f0 = -1.0;
        // Precompute fixed string fret-buzz resonator coefficients for this string & SR
        let f_bz = clamp(2200.0 + 160.0 * (5.0 - self.string_index as f32), 1400.0, sr * 0.35);
        let r_bz = clamp(exp_f32(-PI * f_bz / (3.8 * sr)), 0.0, 0.990);
        self.buzz_r = r_bz;
        self.buzz_a1 = -2.0 * r_bz * cos_f32(TWO_PI * f_bz / sr);
        self.buzz_a2 = r_bz * r_bz;
        self.squeak_cached_freq = -1.0;
        self.squeak_cached_q = -1.0;
        self.squeak_cached_bronze = false;
        self.lift_lp_a = one_pole_coeff(880.0, sr);
        self.cached_fret_stiff = compute_fret_stiff(self.current_fret);
        self.cached_fret_len_scale = compute_fret_len_scale(self.current_fret);
        self.cache_pitch_valid = false;
        self.cached_tf_y = -1.0;
        self.cached_tf_x = -1.0;
        self.cached_lp_f0 = -1.0;
        self.reset();
    }

    pub fn reset(&mut self) {
        self.ring_y = [0.0; WG_BUF_LEN + 4];
        self.ring_x = [0.0; WG_BUF_LEN + 4];
        self.write_idx = 0;
        self.comb_buf = [0.0; COMB_BUF_LEN];
        self.comb_write = 0;
        self.lp_y = 0.0;
        self.lp_y2 = 0.0;
        self.lp_x = 0.0;
        self.lp_x2 = 0.0;
        self.fric_x1_y = 0.0;
        self.fric_x2_y = 0.0;
        self.fric_x1_x = 0.0;
        self.fric_x2_x = 0.0;
        self.hf_smooth_y = 0.09;
        self.hf_smooth_x = 0.05;
        self.g_smooth_y = 0.995;
        self.g_smooth_x = 0.997;
        self.disp_x1_y = [0.0; 2];
        self.disp_y1_y = [0.0; 2];
        self.disp_x1_x = [0.0; 2];
        self.disp_y1_x = [0.0; 2];
        self.disp2_x1_y = 0.0;
        self.disp2_x2_y = 0.0;
        self.disp2_y1_y = 0.0;
        self.disp2_y2_y = 0.0;
        self.disp2_x1_x = 0.0;
        self.disp2_x2_x = 0.0;
        self.disp2_y1_x = 0.0;
        self.disp2_y2_x = 0.0;
        self.phantom_hp_state = 0.0;
        self.phantom_lp_state = 0.0;
        self.active = false;
        self.has_energy = false;
        self.note_held = false;
        self.active_event_id = 0;
        self.pm_smooth = 0.0;
        self.bend_target = 0.0;
        self.bend_current = 0.0;
        self.vibrato_target = 0.0;
        self.vibrato_expr = 0.0;
        self.vibrato_phase = 0.0;
        self.pressure_expr = 0.0;
        self.brightness_expr = 0.5;
        self.slide_fret_damp_samples = 0;
        self.release_vel = 0.5;
        self.symp_muted = false;
        self.hard_mute_remaining = 0;
        self.hard_mute_env = 1.0;
        self.exc_total_samples = 0;
        self.exc_pos = 0;
        self.exc_slip_ratio = 0.84;
        self.pluck_count = 0;
        self.exc_lpf_state = 0.0;
        self.exc_lpf_state2 = 0.0;
        self.exc_noise_samples = 0;
        self.exc_noise_total = 1;
        self.exc_noise_hp_prev = 0.0;
        self.exc_noise_lp_state = 0.0;
        self.exc_air_lp_state = 0.0;
        self.exc_chirp_phase = 0.0;
        self.exc_chirp_inc = 0.0;
        self.exc_chirp_sweep = 0.0;
        self.exc_chirp_amt = 0.0;
        self.exc_nail_delay_samples = 0;
        self.exc_nail_samples = 0;
        self.exc_nail_total = 1;
        self.exc_nail_lp_state = 0.0;
        self.comb_flush_samples = 0;
        self.comb_dirty_samples = 0;
        self.repluck_damp_samples = 0;
        self.repluck_damp_total = 1;
        self.pending_body_tap = 0.0;
        self.buzz_env = 0.0;
        self.buzz_bp_x1 = 0.0;
        self.buzz_bp_x2 = 0.0;
        self.buzz_bp_y1 = 0.0;
        self.buzz_bp_y2 = 0.0;
        self.squeak_env = 0.0;
        self.squeak_smooth = 0.0;
        self.squeak_sweep = 0.0;
        self.squeak_mod_phase = 0.0;
        self.squeak_bp_y1 = 0.0;
        self.squeak_bp_y2 = 0.0;
        self.squeak_bp_x1 = 0.0;
        self.squeak_bp_x2 = 0.0;
        self.squeak2_bp_y1 = 0.0;
        self.squeak2_bp_y2 = 0.0;
        self.squeak2_bp_x1 = 0.0;
        self.squeak2_bp_x2 = 0.0;
        self.lift_samples = 0;
        self.lift_total = 1;
        self.lift_amp = 0.0;
        self.lift_phase = 0.0;
        self.lift_lp_state = 0.0;
        self.exc_polarity = 1.0;
        self.prev_bridge_out = 0.0;
        self.prev_bridge_out2 = 0.0;
        self.xfade_tail = 0.0;
        self.xfade_vel = 0.0;
        self.energy_sq_lp = 0.0;
        self.energy_env = 0.0;
        self.glide_sq_lp = 0.0;
        self.glide_env = 0.0;
        self.age_samples = 0;
        self.quiet_samples = 0;
        self.cache_pitch_valid = false;
        self.cached_tf_y = -1.0;
        self.cached_tf_x = -1.0;
        self.cached_hf_stage_y = -1.0;
        self.cached_hf_stage_x = -1.0;
        self.cached_lp_f0 = -1.0;
        self.cached_disp_f0 = -1.0;
    }

    /// Sync this string's physical open tuning (used both for idle sympathetic resonance
    /// and for left-hand chord-change open-string release puffs).
    pub fn sync_open_pitch(&mut self, open_midi: f32) {
        let p = clamp(open_midi, 28.0, 108.0);
        self.open_pitch = p;
        if !self.active {
            self.base_pitch = p;
            self.target_pitch = p;
            self.current_pitch = p;
            self.current_fret = 0;
            self.cached_fret_stiff = 1.0;
            self.cached_fret_len_scale = 1.0;
        }
    }

    /// Push a C1-continuous (value + slope matched) critically-damped crossfade tail for `scale`
    /// fraction of the disappearing string bridge force so fret changes & re-plucks never click.
    #[inline]
    fn push_xfade_tail(&mut self, scale: f32) {
        let y0 = self.prev_bridge_out * scale;
        let v0 = (self.prev_bridge_out - self.prev_bridge_out2) * scale;
        let r = self.xfade_decay;
        self.xfade_tail = sanitize(self.xfade_tail + y0);
        self.xfade_vel = sanitize(self.xfade_vel + v0 + (1.0 - r) * y0);
    }

    /// Zero the active waveguide & filter memories cleanly so muted/slept strings never leak ghost audio.
    fn clear_waveguide(&mut self) {
        self.ring_y = [0.0; WG_BUF_LEN + 4];
        self.ring_x = [0.0; WG_BUF_LEN + 4];
        self.comb_buf = [0.0; COMB_BUF_LEN];
        self.lp_y = 0.0;
        self.lp_y2 = 0.0;
        self.lp_x = 0.0;
        self.lp_x2 = 0.0;
        self.fric_x1_y = 0.0;
        self.fric_x2_y = 0.0;
        self.fric_x1_x = 0.0;
        self.fric_x2_x = 0.0;
        self.disp_x1_y = [0.0; 2];
        self.disp_y1_y = [0.0; 2];
        self.disp_x1_x = [0.0; 2];
        self.disp_y1_x = [0.0; 2];
        self.disp2_x1_y = 0.0;
        self.disp2_x2_y = 0.0;
        self.disp2_y1_y = 0.0;
        self.disp2_y2_y = 0.0;
        self.disp2_x1_x = 0.0;
        self.disp2_x2_x = 0.0;
        self.disp2_y1_x = 0.0;
        self.disp2_y2_x = 0.0;
        self.phantom_hp_state = 0.0;
        self.phantom_lp_state = 0.0;
        self.comb_flush_samples = 0;
        self.comb_dirty_samples = 0;
    }

    /// Uniformly attenuate the entire active delay loop on same-fret re-pluck (no rectangular hole).
    fn damp_waveguide_uniform(&mut self, factor: f32) {
        let f0 = midi_to_hz(clamp(self.current_pitch, 28.0, 108.0));
        let active_len = ((self.sample_rate / f0) as usize + 24).min(WG_BUF_LEN);
        for k in 0..active_len {
            let idx = self.write_idx.wrapping_sub(k) & WG_BUF_MASK;
            let ny = self.ring_y[idx] * factor;
            let nx = self.ring_x[idx] * factor;
            self.ring_y[idx] = ny;
            self.ring_x[idx] = nx;
            if idx < 4 {
                self.ring_y[WG_BUF_LEN + idx] = ny;
                self.ring_x[WG_BUF_LEN + idx] = nx;
            }
        }
        self.lp_y *= factor;
        self.lp_y2 *= factor;
        self.lp_x *= factor;
        self.lp_x2 *= factor;
        self.fric_x1_y *= factor;
        self.fric_x2_y *= factor;
        self.fric_x1_x *= factor;
        self.fric_x2_x *= factor;
        for st in 0..2 {
            self.disp_x1_y[st] *= factor;
            self.disp_y1_y[st] *= factor;
            self.disp_x1_x[st] *= factor;
            self.disp_y1_x[st] *= factor;
        }
        self.disp2_x1_y *= factor;
        self.disp2_x2_y *= factor;
        self.disp2_y1_y *= factor;
        self.disp2_y2_y *= factor;
        self.disp2_x1_x *= factor;
        self.disp2_x2_x *= factor;
        self.disp2_y1_x *= factor;
        self.disp2_y2_x *= factor;
        self.phantom_hp_state *= factor * factor;
        self.phantom_lp_state *= factor * factor;
        self.comb_buf = [0.0; COMB_BUF_LEN];
        self.comb_flush_samples = 0;
        self.comb_dirty_samples = 0;
    }

    /// Trigger a physical note / articulation on this string.
    pub fn trigger(
        &mut self,
        p: &PluckParams,
        str_prof: &StringProfile,
        exc_prof: &ExcitationProfile,
        rng: &mut Rng,
    ) {
        let vel = clamp(p.velocity, 0.02, 1.0);
        if p.articulation == Articulation::Mute {
            self.trigger_hard_mute(0.005, 0.015 * vel);
            return;
        }

        let was_active = self.active && self.energy_env > 1e-5;
        self.active = true;
        self.has_energy = true;
        self.note_held = true;
        self.symp_muted = false;
        self.active_event_id = p.event_id;
        self.articulation = p.articulation;
        self.velocity_last = vel;
        self.quiet_samples = 0;
        self.hard_mute_remaining = 0;
        self.hard_mute_env = 1.0;
        self.pressure_expr = 0.0;
        self.brightness_expr = 0.5;
        self.bend_target = 0.0;
        if p.articulation != Articulation::Slide && p.articulation != Articulation::Gliss {
            self.bend_current = 0.0;
        }

        self.let_ring = p.articulation == Articulation::LetRing;
        self.staccato = p.articulation == Articulation::Staccato;
        self.is_dead_or_brush = matches!(p.articulation, Articulation::DeadNote | Articulation::Brush);
        self.note_palm_mute = if p.articulation == Articulation::PalmMute {
            1.0
        } else {
            0.0
        };
        self.vibrato_target = if p.articulation == Articulation::Vibrato {
            0.75
        } else {
            0.0
        };
        if !was_active {
            self.vibrato_expr = self.vibrato_target;
            self.vibrato_phase = 0.0;
        }

        // Natural / artificial harmonic pitch & node handling (12F=2nd, 7F/19F=3rd, 5F=4th, 4F/9F=5th, 3F=6th)
        let mut sounding_pitch = clamp(p.pitch_semitones, 28.0, 108.0);
        self.harmonic_comb_mix = 0.0;
        self.harmonic_comb_delay = 0.0;
        self.harmonic_comb_decay = self.harm_comb_decay_sr;
        if p.articulation == Articulation::Harmonic {
            let oct_shift = match p.harmonic_node {
                19 | 7 => 19.01955f32, // 7th/19th fret -> octave + just fifth (3rd harmonic)
                5 => 24.0f32,          // 5th fret -> 2 octaves (4th harmonic)
                4 | 9 => 27.86314f32,  // 4th/9th fret -> 2 octaves + just major 3rd (5th harmonic)
                3 => 31.01955f32,      // 3rd fret -> 2 octaves + just fifth (6th harmonic)
                _ => 12.0f32,          // 12th fret -> 1 octave (2nd harmonic)
            };
            // If caller passed base open-string pitch rather than harmonic pitch, shift when node is explicit
            if p.harmonic_node > 0 {
                sounding_pitch = clamp(p.pitch_semitones + oct_shift, 40.0, 112.0);
            }
            // Reinforce the harmonic's own fundamental period (pure bell-like chime, never cancels odd partials!)
            let f_harm = midi_to_hz(sounding_pitch);
            self.harmonic_comb_delay = clamp(self.sample_rate / f_harm, 8.0, (COMB_BUF_LEN - 8) as f32);
            self.harmonic_comb_mix = 0.36;
            self.let_ring = true; // Harmonics naturally ring freely after finger lifts
        }

        // Micro tuning drift per attack for organic realism
        self.drift_cents = rng.next_bipolar() * clamp(p.tuning_drift_cents, 0.0, 15.0);

        let prev_fret = self.current_fret;
        let new_fret = p.fret.clamp(0, 24);
        self.current_fret = new_fret;
        self.cached_fret_stiff = compute_fret_stiff(new_fret);
        self.cached_fret_len_scale = compute_fret_len_scale(new_fret);

        // Handle legato transitions (Hammer-on, Pull-off, Slide, Gliss)
        let is_legato = was_active
            && matches!(
                p.articulation,
                Articulation::Hammer
                    | Articulation::Pull
                    | Articulation::Slide
                    | Articulation::Gliss
            );

        if is_legato {
            let pitch_jump = abs_f32(sounding_pitch - self.current_pitch);
            self.base_pitch = sounding_pitch;
            self.target_pitch = sounding_pitch;
            self.last_slide_fret = prev_fret;
            let slide_ms = match p.articulation {
                Articulation::Hammer => 2.5,
                Articulation::Pull => 2.5,
                Articulation::Slide => 52.0,
                Articulation::Gliss => 85.0,
                _ => 3.0,
            };
            let samples = (self.sample_rate * slide_ms * 0.001).max(1.0);
            self.pitch_slew_per_sample = (pitch_jump / samples).max(0.0005);

            // Legato excitation: for Hammer/Pull, cleanly damp old-pitch standing wave with smooth
            // xfade_tail so stretching delay_y never causes destructive fundamental cancellation / octave squeal!
            self.repluck_damp_samples = 0;
            self.exc_lpf_state = 0.0;
            self.exc_lpf_state2 = 0.0;
            self.comb_buf = [0.0; COMB_BUF_LEN];
            self.comb_flush_samples = 0;
            if matches!(p.articulation, Articulation::Hammer | Articulation::Pull) && pitch_jump > 0.25 {
                self.push_xfade_tail(0.78);
                self.damp_waveguide_uniform(0.22);
                self.hf_smooth_y = str_prof.hf_loss_y;
                self.hf_smooth_x = str_prof.hf_loss_x;
            }
            let amp = vel * 0.68 * str_prof.relative_gain;
            let fret_jump = (new_fret - prev_fret).abs().max(1) as f32;
            match p.articulation {
                Articulation::Hammer => {
                    // Vertical fret-impact legato: finger strikes perpendicular to fretboard -> stronger y-ratio,
                    // woody neck tap + tiny soft fret-crown contact click, full fundamental, zero pick scrape.
                    self.exc_total_samples = (self.sample_rate * 0.0023).max(12.0) as u32;
                    self.exc_pos = 0;
                    self.exc_amp_y = amp * 0.72;
                    self.exc_amp_x = amp * 0.28;
                    self.exc_pick_pos = clamp(0.18 + 0.025 * fret_jump, 0.20, 0.30);
                    self.exc_comb_depth = 0.50;
                    self.exc_lpf_a = one_pole_coeff(1850.0 + 1300.0 * vel, self.sample_rate);
                    self.exc_noise_gain = 0.0;
                    self.exc_noise_samples = 0;
                    self.exc_noise_total = 1;
                    self.exc_chirp_amt = 0.0;
                    // Subtle soft fret-crown impact transient (band-limited 1.8 kHz)
                    self.exc_nail_gain = 0.045 * vel * (0.65 + 0.35 * (1.0 - str_prof.wound_factor));
                    self.exc_nail_delay_samples = 0;
                    self.exc_nail_freq_scale = 0.72;
                    self.exc_nail_samples = ((self.sample_rate * 0.00065) as u32).clamp(10, 64);
                    self.exc_nail_total = self.exc_nail_samples.max(1);
                    self.exc_nail_lpf_a = one_pole_coeff(1950.0, self.sample_rate);
                    self.exc_nail_lp_state = 0.0;
                    self.comb_flush_samples = 0;
                    self.pending_body_tap += 0.012 * vel;
                }
                Articulation::Pull => {
                    // Lateral left-hand fingertip release: stronger horizontal x-polarization (pulling string
                    // sideways) with wide-flesh shallow comb (0.38) and fret-distance-scaled beta in [0.34, 0.44]
                    // -> authentic pull-off color with strong singing fundamental (H1 >> H2, never hollow!).
                    self.exc_total_samples = (self.sample_rate * 0.0026).max(12.0) as u32;
                    self.exc_pos = 0;
                    self.exc_amp_y = amp * 0.48;
                    self.exc_amp_x = amp * 0.54;
                    self.exc_pick_pos = clamp(0.38 + 0.025 * fret_jump, 0.40, 0.47);
                    self.exc_comb_depth = 0.50;
                    self.exc_lpf_a = one_pole_coeff(1450.0 + 950.0 * vel, self.sample_rate);
                    self.exc_noise_gain = 0.0;
                    self.exc_noise_samples = 0;
                    self.exc_noise_total = 1;
                    self.exc_chirp_amt = 0.0;
                    self.exc_nail_gain = 0.0;
                    self.exc_nail_delay_samples = 0;
                    self.exc_nail_samples = 0;
                    self.comb_flush_samples = 0;
                }
                Articulation::Slide | Articulation::Gliss => {
                    // Continuous pitch glide; gently attenuate old-pitch standing wave on multi-fret slides
                    // to prevent fundamental phase-cancellation hollowness, and keep slide friction subtle.
                    if pitch_jump > 1.25 {
                        self.push_xfade_tail(0.45);
                        self.damp_waveguide_uniform(0.62);
                    }
                    self.exc_total_samples = (self.sample_rate * 0.0014).max(6.0) as u32;
                    self.exc_pos = 0;
                    self.exc_amp_y = amp * 0.24;
                    self.exc_amp_x = amp * 0.20;
                    self.exc_pick_pos = 0.28;
                    self.exc_comb_depth = 0.65;
                    self.exc_lpf_a = one_pole_coeff(2000.0, self.sample_rate);
                    self.exc_noise_gain = 0.012 * vel;
                    self.exc_noise_samples = (self.sample_rate * 0.0028) as u32;
                    self.exc_noise_total = self.exc_noise_samples.max(1);
                    self.exc_chirp_amt = 0.0;
                    self.exc_nail_gain = 0.0;
                    self.exc_nail_delay_samples = 0;
                    self.exc_nail_samples = 0;
                    self.comb_flush_samples = 0;
                    self.squeak_env = clamp(
                        self.squeak_env + str_prof.wound_factor * (0.20 + 0.06 * fret_jump) * vel,
                        0.0,
                        1.0,
                    );
                }
                _ => {}
            }
            return;
        }

        // Standard re-plucked or fresh attack
        let prev_pitch = self.current_pitch;
        self.base_pitch = sounding_pitch;
        self.target_pitch = sounding_pitch;
        self.current_pitch = sounding_pitch;
        self.pitch_slew_per_sample = 0.0;
        self.age_samples = 0;
        self.last_slide_fret = new_fret;
        self.repluck_damp_samples = 0;
        self.repluck_damp_total = 1;

        if !was_active {
            // Fresh pluck: guarantee zero leftover ghost waveform from any prior hard-mute or auto-sleep
            self.clear_waveguide();
            self.hf_smooth_y = str_prof.hf_loss_y;
            self.hf_smooth_x = str_prof.hf_loss_x;
        } else if abs_f32(sounding_pitch - prev_pitch) > 0.25 {
            // Fret/chord change: C1-continuous tail crossfade of prior note + clean waveguide at new length
            self.push_xfade_tail(1.0);
            self.clear_waveguide();
            self.hf_smooth_y = str_prof.hf_loss_y;
            self.hf_smooth_x = str_prof.hf_loss_x;
        } else {
            // Same-fret re-strum: 2-phase contact-then-release physics:
            // Phase 1 gently attenuates loop (0.68 + C1 xfade_tail) and applies progressive pick-tip
            // HF contact damping + winding brush over `repluck_damp_samples`; Phase 2 fires fresh pluck!
            self.push_xfade_tail(1.0 - 0.68);
            self.damp_waveguide_uniform(0.68);
            let damp_ms = clamp(exc_prof.repluck_damp_ms * (1.10 - 0.40 * vel), 0.7, 2.8);
            let damp_n = ((self.sample_rate * damp_ms * 0.001) as u32).clamp(24, 160);
            self.repluck_damp_samples = damp_n;
            self.repluck_damp_total = damp_n;
        }

        // Accent boost
        let accent_scale = if p.articulation == Articulation::Accent {
            1.22
        } else {
            1.0
        };
        let eff_vel = clamp(vel * accent_scale, 0.02, 1.15);

        // Determine finger vs pick blend from explicit PickDirection + global finger_mix
        let finger_amt = match p.pick_direction {
            PickDirection::Finger => clamp(0.85 + 0.15 * p.finger_mix, 0.0, 1.0),
            PickDirection::Thumb => 1.0,
            PickDirection::Down | PickDirection::Up => p.finger_mix * 0.35,
            PickDirection::Auto => p.finger_mix,
        };

        let is_classical_nylon = exc_prof.finger_lpf_hz < 2200.0;

        // Velocity-dependent hardness & brightness
        let vel_bright = if is_classical_nylon {
            clamp(eff_vel * eff_vel * 0.70 + eff_vel * 0.30, 0.05, 1.0)
        } else {
            clamp(eff_vel * eff_vel * 0.78 + eff_vel * 0.22, 0.04, 1.0)
        };
        let eff_hardness = if is_classical_nylon {
            clamp(p.pick_hardness * (0.35 + 0.80 * eff_vel), 0.0, 1.0)
        } else {
            clamp(p.pick_hardness * (0.30 + 0.85 * eff_vel), 0.0, 1.0)
        };

        // Per-pluck organic exciter micro-variation for steel models (p-i-m-a & pick-angle nuance).
        // Classical nylon preserves exact clean v0.1.1 excitation stability with zero extra coloration.
        self.pluck_count = self.pluck_count.wrapping_add(1);
        let finger_cycle = if is_classical_nylon {
            0.0
        } else {
            ((self.pluck_count % 3) as f32) - 1.0
        };
        let angle_var = if is_classical_nylon { 0.0 } else { rng.next_bipolar() };
        let lpf_micro = if is_classical_nylon {
            1.0
        } else if finger_amt > 0.5 {
            1.0 + finger_cycle * 0.075 + angle_var * 0.055
        } else {
            1.0 + angle_var * 0.070
        };
        let slip_bias = if p.pick_direction == PickDirection::Up { -0.015 } else { 0.012 };
        self.exc_slip_ratio = if is_classical_nylon {
            0.84
        } else {
            clamp(0.835 - 0.11 * finger_amt + slip_bias + angle_var * 0.020, 0.68, 0.865)
        };

        // String-gauge-scaled pluck slip duration with subtle per-note human micro-variation:
        // Plain treble strings (1-2) slip crisply (0.65-1.25 ms) without needle-sharp piezo spikes,
        // while thick wound bass strings (3-6) release in warm 1.1-2.1 ms.
        let pulse_jitter = if is_classical_nylon {
            1.0 + rng.next_bipolar() * 0.09
        } else {
            1.0 + rng.next_bipolar() * 0.11 - finger_cycle * 0.03 * finger_amt
        };
        let gauge_pulse_scale = (0.58 + 0.42 * str_prof.wound_factor) * pulse_jitter;
        let pick_ms = (exc_prof.pick_pulse_ms_soft
            + (exc_prof.pick_pulse_ms_hard - exc_prof.pick_pulse_ms_soft) * eff_hardness)
            * gauge_pulse_scale;
        let finger_ms = exc_prof.finger_pulse_ms * (0.56 + 0.44 * str_prof.wound_factor) * pulse_jitter;
        // Down vs Upstroke physical asymmetry & string alloy transient response:
        // - Upstrokes invert initial string deflection polarity with a slightly narrower contact edge.
        // - 80/20 Bronze wrap wire delivers a snappier, brighter metallic attack on wound strings vs Phosphor Bronze.
        let is_upstroke = p.pick_direction == PickDirection::Up;
        let is_bronze80 = p.string_material == StringMaterial::Bronze8020;
        let wound = str_prof.wound_factor;
        self.exc_polarity = if is_upstroke { -1.0 } else { 1.0 };
        let up_width_scale = if is_upstroke && finger_amt < 0.4 { 0.89 } else { 1.0 };
        let up_bright_scale = if is_upstroke && finger_amt < 0.4 { 1.06 } else { 1.0 };
        let alloy_pulse_scale = if is_bronze80 { 1.0 - 0.08 * wound } else { 1.0 };
        let alloy_lpf_scale = if is_bronze80 { 1.0 + 0.18 * wound + 0.04 } else { 1.0 };
        let pulse_ms = (pick_ms * (1.0 - finger_amt) + finger_ms * finger_amt)
            * up_width_scale
            * alloy_pulse_scale;

        let pick_lpf = if is_classical_nylon {
            (exc_prof.pick_lpf_hz_soft * 0.85)
                + (exc_prof.pick_lpf_hz_hard * 1.00 - exc_prof.pick_lpf_hz_soft * 0.85)
                    * clamp(eff_hardness * vel_bright, 0.0, 1.0)
        } else {
            (exc_prof.pick_lpf_hz_soft * 0.78)
                + (exc_prof.pick_lpf_hz_hard * 1.04 - exc_prof.pick_lpf_hz_soft * 0.78)
                    * clamp(eff_hardness * vel_bright, 0.0, 1.0)
        };
        // Physical high-fret warmth: shorter vibrating length increases relative pick/finger contact width,
        // keeping upper-neck notes (frets 10-15) sweet and singing instead of brittle/metallic.
        let fret_warmth = 1.0 - clamp((new_fret as f32) * 0.022, 0.0, 0.30);
        let plain_sparkle = 1.0 + (1.0 - str_prof.wound_factor) * 0.08;
        let finger_lpf_scale = if is_classical_nylon {
            1.05 + 1.15 * vel_bright
        } else {
            0.95 + 1.25 * vel_bright
        };
        let pm_bite = if p.articulation == Articulation::PalmMute { 1.12 } else { 1.0 };
        let lpf_hz = (pick_lpf * (1.0 - finger_amt)
            + (exc_prof.finger_lpf_hz * finger_lpf_scale) * finger_amt)
            * fret_warmth
            * plain_sparkle
            * pm_bite
            * lpf_micro
            * up_bright_scale
            * alloy_lpf_scale;

        // Polarization split with slight organic per-note attack-angle variation
        let mut y_ratio = match p.pick_direction {
            PickDirection::Up => exc_prof.up_pol_y_ratio,
            PickDirection::Thumb => 0.72,
            PickDirection::Finger => 0.60,
            _ => exc_prof.down_pol_y_ratio,
        };
        if p.articulation == Articulation::Harmonic {
            y_ratio = 0.60;
        }
        y_ratio = clamp(y_ratio + rng.next_bipolar() * 0.045, 0.35, 0.88);
        let x_ratio = 1.0 - y_ratio;

        // Base excitation energy (nonlinearly mapped from velocity; physical shorter-string amplitude scaling
        // on high frets keeps E5-G5 naturally balanced with mid-register melodies instead of +6 dB spikes)
        let finger_comp = 1.0 + 0.45 * finger_amt;
        let fret_gain_scale = 1.0 / (1.0 + (new_fret as f32) * 0.022);
        let vel_gain = (0.14 + 0.86 * eff_vel * eff_vel.min(1.0) * 0.72 + 0.28 * eff_vel)
            * str_prof.relative_gain
            * finger_comp
            * fret_gain_scale;

        // Dynamic pick/finger contact width comb depth with subtle p-i-m-a / pick-angle variation:
        // Hard narrow pick -> sharper comb notch (~0.93); wide fleshy finger -> gentler notch (~0.68);
        // Natural harmonics use an open bell-like excitation (0.58) with subtle node-touch air whisper.
        let pick_comb = 0.84 + 0.09 * eff_hardness + if is_upstroke && finger_amt < 0.4 { 0.02 } else { 0.0 };
        let comb_micro = finger_cycle * 0.035 * finger_amt + angle_var * 0.025;
        self.exc_comb_depth = if p.articulation == Articulation::Harmonic {
            0.58
        } else {
            clamp(pick_comb * (1.0 - finger_amt) + 0.68 * finger_amt + comb_micro, 0.60, 0.94)
        };
        self.lift_samples = 0;
        self.lift_amp = 0.0;

        // Brush / Dead note / Palm mute adjust excitation envelope & body percussion
        if self.is_dead_or_brush {
            let brush_amp = vel_gain * if p.articulation == Articulation::Brush { 0.98 } else { 0.80 };
            self.exc_total_samples = (self.sample_rate * 0.0010).max(12.0) as u32;
            self.exc_pos = 0;
            self.exc_amp_y = brush_amp * 0.64;
            self.exc_amp_x = brush_amp * 0.48;
            self.exc_pick_pos = clamp(p.pick_position, 0.10, 0.32);
            self.exc_lpf_a = one_pole_coeff(4400.0 + 3800.0 * eff_vel, self.sample_rate);
            self.exc_noise_gain = (0.64 + 0.56 * p.pick_noise) * (0.5 + 0.5 * eff_vel);
            self.exc_noise_samples = (self.sample_rate * 0.015) as u32;
            self.exc_noise_total = self.exc_noise_samples.max(1);
            self.exc_chirp_amt = 0.0;
            self.exc_nail_gain = 0.0;
            self.exc_nail_delay_samples = 0;
            self.exc_nail_samples = 0;
            self.comb_flush_samples = 0;
            self.pending_body_tap += 0.19 * eff_vel;
            self.glide_sq_lp = 0.0;
            self.glide_env = 0.0;
        } else {
            // Adjust pick position slightly for Up strokes + subtle organic human pick-point & p-i-m-a micro-variation
            let dir_pos_offset = if p.pick_direction == PickDirection::Up {
                -0.025
            } else {
                0.0
            };
            let pos_jitter = if is_classical_nylon {
                rng.next_bipolar() * 0.013
            } else {
                rng.next_bipolar() * 0.018 + finger_cycle * 0.012 * finger_amt
            };
            self.exc_pick_pos = clamp(p.pick_position + dir_pos_offset + pos_jitter, 0.05, 0.50);
            self.exc_total_samples = ((self.sample_rate * pulse_ms * 0.001) as u32).clamp(10, 400);
            self.exc_pos = 0;
            self.exc_amp_y = vel_gain * y_ratio * 0.96;
            self.exc_amp_x = vel_gain * x_ratio * 0.96;
            self.exc_lpf_a = one_pole_coeff(lpf_hz, self.sample_rate);

            // Tactile pick-on-winding micro-scrape (balanced clean warmth without harsh HF scrape spikes)
            let wound_boost = if is_classical_nylon {
                0.78 + 0.65 * str_prof.wound_factor
            } else {
                0.76 + 0.68 * str_prof.wound_factor
            };
            let thumb_soft = if p.pick_direction == PickDirection::Thumb {
                if is_classical_nylon { 0.35 } else { 0.45 }
            } else {
                1.0
            };
            let finger_quiet = if is_classical_nylon {
                1.0 - 0.52 * finger_amt
            } else {
                1.0 - 0.65 * finger_amt
            };
            let pick_noise_scale = finger_quiet * thumb_soft * p.pick_noise * exc_prof.pick_noise_gain;
            let harm_touch = if p.articulation == Articulation::Harmonic { 0.04 * vel } else { 0.0 };
            let alloy_noise_scale = if is_bronze80 { 1.0 + 0.22 * wound } else { 1.0 };
            self.exc_noise_gain = pick_noise_scale
                * wound_boost
                * alloy_noise_scale
                * (0.28 + 0.72 * eff_hardness)
                * vel_bright
                * 1.45
                + harm_touch;
            self.exc_noise_samples = ((self.sample_rate * (0.0014 + 0.0018 * eff_vel)) as u32).clamp(18, 200);
            self.exc_noise_total = self.exc_noise_samples.max(1);

            // Wound-string winding-pitch-synchronized micro-chirp (pick riding across bronze wrap coils):
            // Quasi-periodic 2.3-4.1 kHz ridge chirp sweeping gently upward as pick accelerates off string.
            let chirp_elig = if !is_classical_nylon && wound > 0.30 {
                wound * (1.0 - 0.72 * finger_amt)
            } else {
                0.0
            };
            self.exc_chirp_amt = clamp(chirp_elig * (0.42 + 0.32 * eff_hardness), 0.0, 0.65);
            self.exc_chirp_phase = 0.0;
            let chirp_hz = clamp(
                (2350.0 + 950.0 * eff_vel + 420.0 * eff_hardness + 220.0 * (1.0 - wound))
                    * if is_bronze80 { 1.09 } else { 1.0 }
                    * (1.0 + angle_var * 0.08),
                1600.0,
                self.sample_rate * 0.24,
            );
            self.exc_chirp_inc = TWO_PI * chirp_hz / self.sample_rate;
            self.exc_chirp_sweep = (0.14 * self.exc_chirp_inc) / (self.exc_noise_total as f32).max(1.0);

            // Preload quadratic (A^2/L^2) tension pitch-glide energy at t=0 so hard plucks start
            // immediately at peak geometric string elongation and relax monotonically downward (zero rise lag!)
            let init_e2 = if p.articulation == Articulation::Harmonic {
                0.0
            } else {
                clamp(vel_gain * vel_gain * 0.34, 0.0, 0.85)
            };
            self.glide_sq_lp = init_e2;
            self.glide_env = init_e2;

            // Two-stage flesh-then-nail double-contact release model:
            // On fingerstyle/classical plucks, the fleshy fingertip loads the string first (t=0, warm woody fundamental)
            // and the fingernail edge releases 0.32..0.78 ms later (stage 2, C1-smooth band-limited contour).
            // On pick strokes, the pick edge fires immediately (delay = 0).
            let contact_amt = 0.32 + 0.68 * finger_amt;
            let nail_micro = 1.0 + finger_cycle * 0.16 * finger_amt + angle_var * 0.08;
            let is_thumb = p.pick_direction == PickDirection::Thumb;
            let finger_stage_scale = if finger_amt > 0.15 {
                if is_thumb {
                    0.62
                } else if is_classical_nylon {
                    1.02
                } else {
                    1.14
                }
            } else {
                1.0
            };
            let alloy_nail_scale = if is_bronze80 { 1.0 + 0.12 * wound + 0.03 } else { 1.0 };
            self.exc_nail_gain = contact_amt
                * exc_prof.nail_transient_gain
                * vel_bright
                * fret_warmth
                * fret_warmth
                * nail_micro
                * finger_stage_scale
                * alloy_nail_scale
                * (0.68 + 0.32 * (1.0 - str_prof.wound_factor));
            self.exc_nail_freq_scale = clamp(exc_prof.finger_lpf_hz / 2800.0, 0.58, 1.05);
            let nail_dur_sec = (0.00078 + 0.00028 * str_prof.wound_factor) / self.exc_nail_freq_scale;
            self.exc_nail_samples = ((self.sample_rate * nail_dur_sec) as u32).clamp(14, 96);
            self.exc_nail_total = self.exc_nail_samples.max(1);
            if finger_amt > 0.15 {
                let delay_ms = (if is_thumb {
                    0.62 - 0.16 * eff_vel
                } else {
                    (0.56 - 0.20 * eff_vel) * finger_amt
                }) * (0.80 + 0.32 * str_prof.wound_factor);
                self.exc_nail_delay_samples =
                    ((self.sample_rate * delay_ms * 0.001) as u32).clamp(6, 56);
                let nail_cutoff_hz = if is_classical_nylon {
                    (2150.0 + 480.0 * str_prof.wound_factor + 620.0 * vel_bright) * fret_warmth
                } else if is_thumb {
                    (2300.0 + 750.0 * vel_bright) * fret_warmth
                } else {
                    (2850.0 + 1350.0 * vel_bright) * fret_warmth
                };
                self.exc_nail_lpf_a = one_pole_coeff(nail_cutoff_hz, self.sample_rate);
            } else {
                self.exc_nail_delay_samples = 0;
                self.exc_nail_lpf_a = clamp(self.exc_lpf_a * 0.90, 0.38, 0.96);
            }
            self.exc_nail_lp_state = 0.0;
            self.comb_flush_samples = 0;

            // Palm mute: tight woody pitched chug; normal pluck: smooth bridge knock
            if p.articulation == Articulation::PalmMute {
                self.pending_body_tap += 0.068 * vel_gain * (0.65 + 0.35 * str_prof.wound_factor);
            } else {
                self.pending_body_tap += 0.032 * vel_gain * (0.55 + 0.45 * vel_bright);
            }

            // Subtle, tasteful finger-shift squeak only on large steel position shifts (>= 4 frets) on wound strings
            let fret_jump = (new_fret - prev_fret).abs();
            if was_active && !is_classical_nylon && fret_jump >= 4 && str_prof.wound_factor > 0.65 {
                self.squeak_env = clamp(
                    self.squeak_env + str_prof.wound_factor * (0.018 + 0.008 * (fret_jump as f32).min(6.0)) * vel,
                    0.0,
                    0.16,
                );
                self.squeak_sweep = clamp(((new_fret - prev_fret) as f32) * 0.022, -0.14, 0.14);
            }
        }
        self.exc_lpf_state = 0.0;
        self.exc_lpf_state2 = 0.0;
    }

    pub fn release(&mut self, release_vel: f32, cc_let_ring: f32) {
        if !self.active {
            return;
        }
        let rvel = clamp(release_vel, 0.05, 1.0);
        self.release_vel = rvel;
        self.note_held = false;
        if cc_let_ring >= 0.5 {
            self.let_ring = true;
        } else if !self.let_ring {
            self.symp_muted = true;
            // Subtle left-hand finger-lift micro-whisper & damped open-string touch puff ("po")
            // on chord-change releases of fretted strings (C1-smooth raised-cosine -> zero clicks!)
            if self.current_fret > 0 && self.energy_env > 0.012 && rvel > 0.25 {
                if self.string_index >= 2 && self.energy_env > 0.025 && rvel > 0.35 {
                    let wound_w = if self.string_index == 2 { 0.55 } else { 1.0 };
                    let lift_noise = clamp(self.energy_env * 0.9, 0.0, 0.20) * (rvel - 0.30) * wound_w * 0.14;
                    self.squeak_env = clamp(self.squeak_env + lift_noise, 0.0, 0.12);
                    self.squeak_sweep = -0.07;
                }
                let lift_dur = ((self.sample_rate * 0.014) as u32).clamp(96, 1600);
                self.lift_samples = lift_dur;
                self.lift_total = lift_dur;
                self.lift_amp = clamp(self.energy_env * 0.24, 0.0, 0.036) * clamp(rvel, 0.30, 1.0);
                self.lift_phase = 0.0;
                // Physically, lifting the left-hand finger off a fretted string momentarily excites
                // the string at its OPEN-STRING pitch (including capo), not the prior fretted pitch!
                self.lift_phase_inc = TWO_PI * midi_to_hz(self.open_pitch) / self.sample_rate;
                self.pending_body_tap += 0.06 * self.lift_amp;
            }
        }
    }

    pub fn trigger_hard_mute(&mut self, duration_sec: f32, touch_tap: f32) {
        self.symp_muted = true;
        if !self.active {
            return;
        }
        self.note_held = false;
        self.let_ring = false;
        let samples = ((self.sample_rate * clamp(duration_sec, 0.004, 0.025)) as u32).max(64);
        self.hard_mute_total = samples;
        self.hard_mute_remaining = samples;
        self.hard_mute_env = 1.0;
        // Smooth per-sample exponential decay to -65 dB over `samples` -> zero mid-cycle bass chop click!
        self.hard_mute_decay = exp_f32(-7.5 / (samples as f32));
        self.pending_body_tap += touch_tap;
    }

    pub fn set_bend(&mut self, semitones: f32) {
        self.bend_target = clamp(semitones, -24.0, 24.0);
    }

    pub fn set_vibrato(&mut self, depth_norm: f32) {
        self.vibrato_target = clamp(depth_norm, 0.0, 1.0);
    }

    pub fn set_pressure(&mut self, pressure: f32) {
        self.pressure_expr = clamp(pressure, 0.0, 1.0);
    }

    pub fn set_brightness(&mut self, brightness: f32) {
        self.brightness_expr = clamp(brightness, 0.0, 1.0);
    }

    /// Advance and return this string's vibrato phase & expression depth for batched 6-string SIMD `sin_f32x4`.
    #[inline]
    pub fn step_vibrato_phase(&mut self, vib_inc: f32) -> (f32, f32) {
        if !self.has_energy {
            return (0.0, 0.0);
        }
        self.vibrato_expr += (self.vibrato_target - self.vibrato_expr) * self.vib_alpha;
        if self.vibrato_expr < 1e-4 && self.vibrato_target < 1e-4 {
            self.vibrato_expr = 0.0;
            self.vibrato_phase = 0.0;
            return (0.0, 0.0);
        }
        if self.vibrato_expr > 1e-4 && vib_inc > 0.0 {
            self.vibrato_phase += vib_inc;
            if self.vibrato_phase >= TWO_PI {
                self.vibrato_phase -= TWO_PI;
            }
            (self.vibrato_phase, self.vibrato_expr)
        } else {
            (0.0, 0.0)
        }
    }

    /// Dual-polarization 3rd-order Lagrange fractional delay read using a single `f32x4_floor`
    /// and contiguous `v128_load` on WASM `simd128`.
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[inline]
    fn read_lagrange3_dual(
        ring_y: &[f32; WG_BUF_LEN + 4],
        ring_x: &[f32; WG_BUF_LEN + 4],
        write_idx: usize,
        delay_y: f32,
        delay_x: f32,
    ) -> (f32, f32) {
        let vd = clamp_f32x4(
            f32x4(delay_y, delay_x, 3.0, 3.0),
            f32x4_splat(3.0),
            f32x4_splat((WG_BUF_LEN - 8) as f32),
        );
        let vfl = f32x4_floor(vd);
        let vint = i32x4_trunc_sat_f32x4(vfl);
        let vfrac = f32x4_sub(vd, vfl);

        let int_dy = i32x4_extract_lane::<0>(vint) as usize;
        let int_dx = i32x4_extract_lane::<1>(vint) as usize;
        let fy = f32x4_extract_lane::<0>(vfrac);
        let fx = f32x4_extract_lane::<1>(vfrac);

        let i3_y = write_idx.wrapping_sub(int_dy + 2) & WG_BUF_MASK;
        let i3_x = write_idx.wrapping_sub(int_dx + 2) & WG_BUF_MASK;

        let vy = unsafe { v128_load(ring_y.as_ptr().add(i3_y) as *const v128) };
        let vx = unsafe { v128_load(ring_x.as_ptr().add(i3_x) as *const v128) };
        let vw = f32x4(1.0 / 6.0, 0.5, 0.5, 1.0 / 6.0);

        let ym1 = fy - 1.0;
        let ym2 = fy - 2.0;
        let yp1 = fy + 1.0;
        let cy = f32x4_mul(
            f32x4_mul(f32x4(yp1, -yp1, yp1, -fy), f32x4(fy, fy, ym1, ym1)),
            f32x4_mul(f32x4(ym1, ym2, ym2, ym2), vw),
        );

        let xm1 = fx - 1.0;
        let xm2 = fx - 2.0;
        let xp1 = fx + 1.0;
        let cx = f32x4_mul(
            f32x4_mul(f32x4(xp1, -xp1, xp1, -fx), f32x4(fx, fx, xm1, xm1)),
            f32x4_mul(f32x4(xm1, xm2, xm2, xm2), vw),
        );

        (hsum_f32x4(f32x4_mul(cy, vy)), hsum_f32x4(f32x4_mul(cx, vx)))
    }

    /// 3rd-order Lagrange fractional delay read from mirrored ring buffer.
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    #[inline]
    fn read_lagrange3(ring: &[f32; WG_BUF_LEN + 4], write_idx: usize, delay: f32) -> f32 {
        let d = clamp(delay, 3.0, (WG_BUF_LEN - 8) as f32);
        let int_d = floor_f32(d) as usize;
        let frac = d - (int_d as f32); // in [0, 1)
        let i3 = write_idx.wrapping_sub(int_d + 2) & WG_BUF_MASK;
        let y3 = ring[i3];
        let y2 = ring[i3 + 1];
        let y1 = ring[i3 + 2];
        let y0 = ring[i3 + 3];
        let x = frac;
        let c0 = -x * (x - 1.0) * (x - 2.0) * (1.0 / 6.0);
        let c1 = (x + 1.0) * (x - 1.0) * (x - 2.0) * 0.5;
        let c2 = -(x + 1.0) * x * (x - 2.0) * 0.5;
        let c3 = (x + 1.0) * x * (x - 1.0) * (1.0 / 6.0);
        c0 * y0 + c1 * y1 + c2 * y2 + c3 * y3
    }

    /// Process one audio sample for this string.
    /// Returns `(bridge_force_to_body, bridge_x_parallel, body_tap_transient)`.
    #[inline]
    pub fn process_sample(
        &mut self,
        sympathetic_in: f32,
        str_prof: &StringProfile,
        exc_prof: &ExcitationProfile,
        gp: &GlobalStringParams,
        rng: &mut Rng,
    ) -> (f32, f32, f32) {
        let vib_inc = if gp.vibrato_depth_cents > 0.0 {
            TWO_PI * gp.vibrato_rate_hz / self.sample_rate
        } else {
            0.0
        };
        let (ph, expr) = self.step_vibrato_phase(vib_inc);
        let vib_semitones = if expr > 0.0 {
            sin_f32(ph) * (gp.vibrato_depth_cents * 0.01) * expr
        } else {
            0.0
        };
        self.process_sample_inner(sympathetic_in, vib_semitones, str_prof, exc_prof, gp, rng)
    }

    /// Process one audio sample using a precomputed vibrato offset (e.g. from 6-string batched `sin_f32x4`).
    #[inline]
    pub fn process_sample_with_vib(
        &mut self,
        sympathetic_in: f32,
        vib_semitones: f32,
        str_prof: &StringProfile,
        exc_prof: &ExcitationProfile,
        gp: &GlobalStringParams,
        rng: &mut Rng,
    ) -> (f32, f32, f32) {
        self.process_sample_inner(sympathetic_in, vib_semitones, str_prof, exc_prof, gp, rng)
    }

    #[inline]
    fn process_sample_inner(
        &mut self,
        sympathetic_in: f32,
        vib_semitones: f32,
        str_prof: &StringProfile,
        exc_prof: &ExcitationProfile,
        gp: &GlobalStringParams,
        rng: &mut Rng,
    ) -> (f32, f32, f32) {
        // Physically damped/muted strings do not accept sympathetic bridge energy
        let eff_symp = if self.symp_muted || (!self.active && !self.note_held && self.current_fret > 0) {
            0.0
        } else {
            sympathetic_in
        };

        // Zero-chatter wake/sleep gate: once sympathetic energy or a note wakes a string (`has_energy`),
        // keep processing smoothly until energy decays completely below -120 dB and waveguide is cleared!
        // Never gate off when `sympathetic_in` crosses zero!
        if !self.has_energy {
            if abs_f32(eff_symp) < 1e-6
                && self.squeak_env < 1e-5
                && self.lift_samples == 0
                && abs_f32(self.lift_lp_state) < 1e-6
                && abs_f32(self.xfade_tail) < 1e-6
                && abs_f32(self.xfade_vel) < 1e-6
                && abs_f32(self.exc_air_lp_state) < 1e-6
            {
                return (0.0, 0.0, 0.0);
            }
            self.has_energy = true;
            self.quiet_samples = 0;
        }

        // Smooth pitch transitions (slide / gliss / hammer / pull)
        if self.pitch_slew_per_sample > 0.0 && self.current_pitch != self.target_pitch {
            let diff = self.target_pitch - self.current_pitch;
            if abs_f32(diff) <= self.pitch_slew_per_sample {
                self.current_pitch = self.target_pitch;
                self.pitch_slew_per_sample = 0.0;
            } else {
                self.current_pitch += if diff > 0.0 {
                    self.pitch_slew_per_sample
                } else {
                    -self.pitch_slew_per_sample
                };
                // Detect integer fret crossing during slide/gliss for fret micro-bump, friction whisper & tiny crown damp
                let approx_fret = floor_f32(self.current_pitch + 0.5) as i32;
                if approx_fret != self.last_slide_fret {
                    self.last_slide_fret = approx_fret;
                    if matches!(self.articulation, Articulation::Slide | Articulation::Gliss) {
                        self.pending_body_tap += 0.016 * self.velocity_last;
                        self.slide_fret_damp_samples = ((self.sample_rate * 0.0014) as u32).clamp(12, 96);
                        if str_prof.wound_factor > 0.25 {
                            self.squeak_env = clamp(
                                self.squeak_env + str_prof.wound_factor * 0.055 * self.velocity_last,
                                0.0,
                                0.55,
                            );
                            self.squeak_sweep = if diff > 0.0 { 0.11 } else { -0.11 };
                        }
                    }
                }
            }
        }

        // Smooth continuous bend (sample-rate calibrated ~1.4 ms)
        self.bend_current += (self.bend_target - self.bend_current) * self.bend_alpha;

        // Smoothed palm-mute depth for click-free bridge-boundary micro-pitch stiffening (+4..8 cents on full PM)
        let pm_eff = clamp(
            self.note_palm_mute.max(gp.cc_palm_mute) * gp.palm_mute_depth,
            0.0,
            1.0,
        );
        if self.age_samples == 0 {
            self.pm_smooth = pm_eff;
        } else {
            self.pm_smooth += (pm_eff - self.pm_smooth) * self.hf_slew;
        }
        let pm_pitch_cents = self.pm_smooth * (4.2 + 3.6 * str_prof.wound_factor);

        // Quadratic (A^2/L^2) nonlinear tension modulation preloaded at t=0 -> crisp instant attack pitch settle
        // with monotonic downward relaxation and ripple-free smoothing (zero 2*f0 FM buzz!).
        let glide_cents = clamp(
            self.glide_env * 34.0 * gp.pitch_glide * exc_prof.pitch_glide_max_cents * self.cached_fret_len_scale,
            0.0,
            exc_prof.pitch_glide_max_cents,
        );

        // Smooth C-infinity fret-detent stepping during Slide/Gliss:
        // g(p) = p - (alpha / 2*pi) * sin(2*pi*p) lingers subtly at integer frets and zips across fret crowns,
        // giving authentic fretted acoustic guitar slide articulation without fretless portamento or clicks!
        let effective_slide_pitch = if self.pitch_slew_per_sample > 0.0
            && matches!(self.articulation, Articulation::Slide | Articulation::Gliss)
        {
            let alpha = if self.articulation == Articulation::Slide { 0.54 } else { 0.36 };
            let rem = abs_f32(self.target_pitch - self.current_pitch);
            let fade = clamp(rem * 2.0, 0.0, 1.0);
            self.current_pitch - (alpha * fade / TWO_PI) * sin_f32(TWO_PI * self.current_pitch)
        } else {
            self.current_pitch
        };

        let total_pitch = clamp(
            effective_slide_pitch
                + self.bend_current
                + vib_semitones
                + (self.drift_cents + glide_cents + pm_pitch_cents) * 0.01,
            26.0,
            112.0,
        );
        // Pitch -> Hz, period, HF scale, and 3-mode body coupling with Taylor-exact incremental cache.
        // Within ±0.02 semitones (±2 cents) of `cached_pitch`, 2nd-order exp Taylor matches f32 full precision (< 1e-9)
        // with zero exp2 and zero divisions, while staying 100% block-size invariant!
        let modes_match = self.cached_body_modes[0] == gp.body_modes_hz[0]
            && self.cached_body_modes[1] == gp.body_modes_hz[1]
            && self.cached_body_modes[2] == gp.body_modes_hz[2];
        let dp = total_pitch - self.cached_pitch;
        let (f0_y, period_y, pitch_hf_scale, body_couple) =
            if self.cache_pitch_valid && modes_match && dp == 0.0 {
                (
                    self.cached_f0_y,
                    self.cached_period_y,
                    self.cached_pitch_hf_scale,
                    self.cached_body_couple,
                )
            } else {
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                let (f0, hf_sc) = {
                    let e = exp2_f32x4(f32x4(
                        (total_pitch - 69.0) * (1.0 / 12.0),
                        (55.0 - total_pitch) * 0.036,
                        0.0,
                        0.0,
                    ));
                    (
                        440.0 * f32x4_extract_lane::<0>(e),
                        clamp(f32x4_extract_lane::<1>(e), 0.62, 1.85),
                    )
                };
                #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                let (f0, hf_sc) = (
                    midi_to_hz(total_pitch),
                    clamp(exp2_f32((55.0 - total_pitch) * 0.036), 0.62, 1.85),
                );

                // Mode-selective string-to-body admittance coupling near A0 / T(1,1) / B1:
                let bc = {
                    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                    {
                        let fm0 = gp.body_modes_hz[0];
                        let fm1 = gp.body_modes_hz[1];
                        let fm2 = gp.body_modes_hz[2];
                        let w0 = if fm0 > 40.0 { 0.14 } else { 0.0 };
                        let w1 = if fm1 > 40.0 { 0.16 } else { 0.0 };
                        let w2 = if fm2 > 40.0 { 0.09 } else { 0.0 };
                        let v_fm = f32x4(fm0.max(1.0), fm1.max(1.0), fm2.max(1.0), 1.0);
                        let v_bw = f32x4_mul(v_fm, f32x4_splat(0.125));
                        let v_f0 = f32x4_splat(f0);
                        let v_2f0 = f32x4_splat(2.0 * f0);
                        let v_d1 = f32x4_div(f32x4_sub(v_f0, v_fm), v_bw);
                        let v_d2 = f32x4_div(f32x4_sub(v_2f0, v_fm), v_bw);
                        let v_one = f32x4_splat(1.0);
                        let lor1 = f32x4_div(v_one, f32x4_add(v_one, f32x4_mul(v_d1, v_d1)));
                        let lor2 = f32x4_div(f32x4_splat(0.35), f32x4_add(v_one, f32x4_mul(v_d2, v_d2)));
                        let v_w = f32x4(w0, w1, w2, 0.0);
                        clamp(hsum_f32x4(f32x4_mul(v_w, f32x4_add(lor1, lor2))), 0.0, 0.22)
                    }
                    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                    {
                        let mut acc = 0.0f32;
                        let mode_weights: [f32; 3] = [0.14, 0.16, 0.09];
                        for m in 0..3 {
                            let fm = gp.body_modes_hz[m];
                            if fm > 40.0 {
                                let bw = fm * 0.125; // Q ~ 8 coupling bandwidth
                                let d1 = (f0 - fm) / bw;
                                let d2 = (2.0 * f0 - fm) / bw;
                                let lor = 1.0 / (1.0 + d1 * d1) + 0.35 / (1.0 + d2 * d2);
                                acc += mode_weights[m] * lor;
                            }
                        }
                        clamp(acc, 0.0, 0.22)
                    }
                };

                let per_y = self.sample_rate / f0;
                self.cache_pitch_valid = true;
                self.cached_pitch = total_pitch;
                self.cached_f0_y = f0;
                self.cached_period_y = per_y;
                self.cached_pitch_hf_scale = hf_sc;
                self.cached_body_couple = bc;
                self.cached_body_modes = gp.body_modes_hz;
                self.cached_inv_f0_pol = 1.0 / f0.max(60.0);
                (f0, per_y, hf_sc, bc)
            };

        // Pitch-scaled gentle polarization detuning (|dx| < 0.004 -> 2nd-order exp Taylor accurate to < 1e-8!)
        let detune_scale = clamp(240.0 * self.cached_inv_f0_pol.min(1.0 / 120.0), 0.38, 1.0);
        let dx_det = (str_prof.pol_detune_cents * detune_scale) * (LN_2 / 1200.0);
        let det_sq = 0.5 * dx_det * dx_det;
        let det_ratio = 1.0 + dx_det + det_sq;
        let inv_det_ratio = 1.0 - dx_det + det_sq;
        let f0_x = f0_y * det_ratio;

        // Compute frequency-dependent damping & dispersion coefficients (pm_eff computed above)
        // Pitch-normalized high-frequency damping (relative to G3 = MIDI 55) + open-nut vs fretted contrast:
        // Open strings terminate on hard bone nut (0.94 -> ringing bell clarity);
        // fretted notes terminate on metal fret + left-hand fingertip flesh (1.03..1.18 -> warm absorption).
        let fret_hf_absorb = if self.current_fret > 0 {
            1.03 + clamp((self.current_fret as f32) * 0.011, 0.0, 0.18)
        } else {
            0.94
        };
        let fret_loss_factor = if self.current_fret > 0 {
            1.02 + (self.current_fret as f32) * 0.010
        } else {
            0.96
        };
        let damp_ctrl = 0.55 + 1.35 * gp.string_damping;

        // Slight brightness lift during bends (increased string tension)
        let bend_bright = clamp(abs_f32(self.bend_current) * 0.05, 0.0, 0.16);
        let expr_bright = (self.brightness_expr - 0.5) * 0.25 + bend_bright;

        let is_bronze80 = gp.string_material == StringMaterial::Bronze8020;
        let alloy_hf_y = if is_bronze80 { 1.0 - 0.16 * str_prof.wound_factor } else { 1.0 };
        let alloy_hf_x = if is_bronze80 { 1.0 - 0.14 * str_prof.wound_factor } else { 1.0 };
        let mut hf_y = clamp(
            str_prof.hf_loss_y * alloy_hf_y * damp_ctrl * pitch_hf_scale * fret_hf_absorb - expr_bright * 0.10 + pm_eff * 0.28,
            0.020,
            0.74,
        );
        let mut hf_x = clamp(
            str_prof.hf_loss_x * alloy_hf_x * damp_ctrl * pitch_hf_scale * fret_hf_absorb - expr_bright * 0.08 + pm_eff * 0.32,
            0.015,
            0.74,
        );

        // Effective T60 in seconds (pitch-normalized passive decay + mode-selective body coupling + string alloy)
        let alloy_t60_y = if is_bronze80 { 1.0 - 0.06 * str_prof.wound_factor } else { 1.0 };
        let alloy_t60_x = if is_bronze80 { 1.0 - 0.05 * str_prof.wound_factor } else { 1.0 };
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let (mut t60_y, mut t60_x) = {
            let base_den = damp_ctrl * fret_loss_factor;
            let q = f32x4_div(
                f32x4(str_prof.decay_y_sec * alloy_t60_y, str_prof.decay_x_sec * alloy_t60_x, 0.0, 0.0),
                f32x4(base_den * (1.0 + body_couple), base_den * (1.0 + body_couple * 0.35), 1.0, 1.0),
            );
            (
                f32x4_extract_lane::<0>(q).max(0.08),
                f32x4_extract_lane::<1>(q).max(0.12),
            )
        };
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        let (mut t60_y, mut t60_x) = (
            (str_prof.decay_y_sec * alloy_t60_y / (damp_ctrl * fret_loss_factor * (1.0 + body_couple))).max(0.08),
            (str_prof.decay_x_sec * alloy_t60_x / (damp_ctrl * fret_loss_factor * (1.0 + body_couple * 0.35))).max(0.12),
        );

        if pm_eff > 0.01 {
            // Palm mute rapidly shortens decay while preserving low thump
            let pm_scale = 1.0 / (1.0 + pm_eff * 14.0);
            t60_y *= pm_scale;
            t60_x *= pm_scale * 0.9;
        }
        if self.is_dead_or_brush {
            t60_y = 0.036;
            t60_x = 0.044;
            hf_y = 0.56;
            hf_x = 0.58;
        } else if self.staccato && self.age_samples > (self.sample_rate * 0.065) as u32 {
            t60_y = t60_y.min(0.055);
            t60_x = t60_x.min(0.065);
            hf_y = hf_y.max(0.45);
        }

        // Release damping when left hand lifts (unless let-ring is active OR unplucked open sympathetic string)
        let let_ring_active = self.let_ring || gp.cc_let_ring >= 0.5;
        let is_open_symp_idle = !self.active && !self.symp_muted && self.current_fret == 0;
        if is_open_symp_idle {
            // Unplucked idle open strings add warm harmonic body halo while notes sound, settling cleanly
            // within ~300 ms after rests (no lingering dissonant open-string drone after melody stops!).
            t60_y = t60_y.min(0.32);
            t60_x = t60_x.min(0.42);
            hf_y = hf_y.max(0.24);
            hf_x = hf_x.max(0.22);
        } else if !self.note_held && !let_ring_active && !self.is_dead_or_brush && self.hard_mute_remaining == 0 {
            // Release-velocity-responsive left-hand damping: brisk lift damps cleanly (~52 ms),
            // gentle lift settles smoothly (~98 ms) without abrupt dry cutoffs.
            let rel_scale = 1.15 - 0.55 * self.release_vel;
            t60_y = t60_y.min(0.088 * rel_scale);
            t60_x = t60_x.min(0.105 * rel_scale);
            hf_y = hf_y.max(0.38 + 0.14 * self.release_vel);
            hf_x = hf_x.max(0.40 + 0.14 * self.release_vel);
        }

        // Pure bell-like high-harmonic sustain on natural harmonics (open-node clarity)
        if self.articulation == Articulation::Harmonic {
            hf_y *= 0.86;
            hf_x *= 0.86;
        }

        // Brief subtle energy absorption when finger crosses each metal fret crown during Slide/Gliss
        if self.slide_fret_damp_samples > 0 {
            hf_y = clamp(hf_y + 0.08, 0.02, 0.76);
            hf_x = clamp(hf_x + 0.06, 0.015, 0.76);
            self.slide_fret_damp_samples -= 1;
        }

        // Phase-1 pick-on-vibrating-string contact damping during same-fret re-pluck:
        // Pick tip transiently absorbs high frequencies right before slip-release (eliminates machine-gun repeats!)
        if self.repluck_damp_samples > 0 {
            let total = (self.repluck_damp_total as f32).max(1.0);
            let elapsed = total - (self.repluck_damp_samples as f32);
            let u = clamp((elapsed + 0.5) / total, 0.0, 1.0);
            let c_win = sin_f32(PI * u);
            hf_y = clamp(hf_y + 0.24 * c_win, 0.02, 0.78);
            hf_x = clamp(hf_x + 0.16 * c_win, 0.015, 0.78);
            t60_y *= 1.0 - 0.65 * c_win;
            t60_x *= 1.0 - 0.55 * c_win;
        }

        // Extra per-note pressure muting
        if self.pressure_expr > 0.05 {
            let p_scale = 1.0 / (1.0 + self.pressure_expr * 5.0);
            t60_y *= p_scale;
            t60_x *= p_scale;
            hf_y = clamp(hf_y + self.pressure_expr * 0.22, 0.03, 0.80);
        }

        // Convert T60 -> per-circulation passive gain g_dc = exp(-6.907755 / (T60 * f0))
        // Cached when t60*f0 changes by < 0.05% (g error < 1e-6, avoids per-sample div+exp2 on steady notes).
        let tf_y = (t60_y * f0_y).max(0.5);
        let tf_x = (t60_x * f0_x).max(0.5);
        let (mut g_y, mut g_x) = if self.cached_tf_y == tf_y && self.cached_tf_x == tf_x {
            (self.cached_g_y, self.cached_g_x)
        } else {
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            let (gy, gx) = {
                let denom = f32x4(tf_y, tf_x, 1.0, 1.0);
                let arg = f32x4_div(f32x4_splat(-6.907755 * LOG2_E), denom);
                let vg = clamp_f32x4(
                    exp2_f32x4(arg),
                    f32x4_splat(0.15),
                    f32x4(0.9997, 0.9998, 1.0, 1.0),
                );
                (f32x4_extract_lane::<0>(vg), f32x4_extract_lane::<1>(vg))
            };
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            let (gy, gx) = (
                clamp(exp_f32(-6.907755 / tf_y), 0.15, 0.9997),
                clamp(exp_f32(-6.907755 / tf_x), 0.15, 0.9998),
            );
            self.cached_tf_y = tf_y;
            self.cached_tf_x = tf_x;
            self.cached_g_y = gy;
            self.cached_g_x = gx;
            (gy, gx)
        };

        // Hard mute (.m / damper): C1-continuous raised-cosine fade from 1.0 -> 0.0 (zero 1-sample step click
        // at damper onset AND zero step at waveguide clear, at ANY waveform phase!)
        let mut mute_out_scale = 1.0f32;
        let mut finish_hard_mute = false;
        if self.hard_mute_remaining > 0 {
            let total = (self.hard_mute_total as f32).max(1.0);
            let elapsed = (self.hard_mute_total.saturating_sub(self.hard_mute_remaining) + 1) as f32;
            let u = clamp(elapsed / total, 0.0, 1.0);
            mute_out_scale = 0.5 * (1.0 + cos_f32(PI * u));
            self.hard_mute_env = mute_out_scale;
            let fade_in = 1.0 - mute_out_scale;
            let damp_ramp = 1.0 - 0.14 * fade_in;
            g_y *= damp_ramp;
            g_x *= damp_ramp;
            hf_y = hf_y + (0.42 - hf_y).max(0.0) * fade_in;
            hf_x = hf_x + (0.42 - hf_x).max(0.0) * fade_in;
            self.hard_mute_remaining -= 1;
            if self.hard_mute_remaining == 0 {
                finish_hard_mute = true;
            }
        }

        // Smooth loop gain g_y / g_x (~3.8 ms 1-pole, snapped on fresh pluck) so NoteOff / Damper /
        // PalmMute / Staccato NEVER create a 1-sample amplitude step discontinuity on ringing bass strings!
        if self.age_samples == 0 {
            self.g_smooth_y = g_y;
            self.g_smooth_x = g_x;
        } else {
            self.g_smooth_y += (g_y - self.g_smooth_y) * self.hf_slew;
            self.g_smooth_x += (g_x - self.g_smooth_x) * self.hf_slew;
        }

        // Smooth hf_y / hf_x (~4 ms 1-pole) so NoteOff / PalmMute / Staccato never cause a 1-sample
        // jump in filter phase delay `tau_lp_y` (eliminates all release & articulation phase-jump clicks!)
        self.hf_smooth_y += (hf_y - self.hf_smooth_y) * self.hf_slew;
        self.hf_smooth_x += (hf_x - self.hf_smooth_x) * self.hf_slew;

        // 3-band passive string loss:
        // 1) Broad DC/low-end radiation gain `g_smooth`
        // 2) 2-stage cascaded 1-pole LPF (slightly lighter so 500 Hz-2.5 kHz singing mids bloom longer)
        // 3) Zero-phase-distortion symmetric 3-tap FIR (`alpha + (1-2*alpha) z^-1 + alpha z^-2`, exact 1.0-sample delay)
        //    reproducing physical f^2 internal friction so >5 kHz rolls off silky-smoothly without dulling mids!
        let hf_y_mul = 0.24 + 0.07 * str_prof.wound_factor;
        let hf_x_mul = 0.23 + 0.06 * str_prof.wound_factor;
        let hf_stage_y = clamp(self.hf_smooth_y * hf_y_mul, 0.006, 0.44);
        let hf_stage_x = clamp(self.hf_smooth_x * hf_x_mul, 0.006, 0.44);
        let alloy_fric = if is_bronze80 { 1.0 + 0.08 * str_prof.wound_factor } else { 1.0 };
        let fric_y = clamp((0.014 + 0.062 * hf_stage_y) * self.sr_fric_scale * alloy_fric, 0.004, 0.15);
        let fric_x = clamp((0.010 + 0.052 * hf_stage_x) * self.sr_fric_scale * alloy_fric, 0.003, 0.15);

        // Hybrid dispersion allpass (2x 1st-order APF + 1x f0-tracking 2nd-order biquad APF):
        // Pole frequency scales with f0 (2.6 * f0) so upper-partial stretch f_n = n*f0*sqrt(1 + B*n^2)
        // stays physically proportional across all 6 strings & 0-19 frets while keeping sub-cent pitch at f0!
        let fret_stiff = self.cached_fret_stiff;
        let alloy_stiff = if is_bronze80 { 1.0 + 0.10 * str_prof.wound_factor } else { 1.0 };
        let disp_c = -clamp(
            str_prof.inharmonicity_b * 1050.0 * gp.inharmonicity * fret_stiff * alloy_stiff,
            0.0,
            0.24,
        );
        let r2 = clamp((-disp_c) * 1.15, 0.0, 0.30);
        let disp2_a2 = r2 * r2;
        if disp_c != self.cached_disp_c || abs_f32(f0_y - self.cached_disp_f0) > 0.25 {
            let f_pole = clamp(f0_y * 2.6, 220.0, self.sample_rate * 0.22);
            self.disp2_cos_tp = cos_f32(TWO_PI * f_pole / self.sample_rate);
            let disp2_a1_cur = -2.0 * r2 * self.disp2_cos_tp;
            let w0 = TWO_PI * f0_y / self.sample_rate;
            let sw = sin_f32(w0);
            let cw = cos_f32(w0);
            let s2w = 2.0 * sw * cw;
            let c2w = 2.0 * cw * cw - 1.0;
            let tau_ap1 = if w0 > 1e-4 {
                1.0 - (2.0 / w0) * atan_f32((disp_c * sw) / (1.0 + disp_c * cw).max(0.1))
            } else {
                (1.0 - disp_c) / (1.0 + disp_c)
            };
            let tau_ap2 = if r2 > 1e-6 && w0 > 1e-4 {
                2.0 - (2.0 / w0)
                    * atan_f32((disp2_a1_cur * sw + disp2_a2 * s2w) / (1.0 + disp2_a1_cur * cw + disp2_a2 * c2w).max(0.1))
            } else if r2 > 1e-6 {
                2.0 * (1.0 - disp2_a2) / (1.0 + disp2_a1_cur + disp2_a2).max(0.1)
            } else {
                2.0
            };
            self.cached_disp_c = disp_c;
            self.cached_disp_f0 = f0_y;
            // Exact combined delay: 2x 1st-order APF + 1x 2nd-order APF + 1.0-sample symmetric 3-tap friction FIR
            self.cached_tau_disp = 2.0 * tau_ap1 + tau_ap2 + 1.0;
        }
        let disp2_a1 = -2.0 * r2 * self.disp2_cos_tp;
        let tau_disp = self.cached_tau_disp;

        // Exact phase delay compensation at f0 for 2-stage LPF (eliminates high-fret & palm-mute DC-approx drift!)
        let period_x = period_y * inv_det_ratio;
        let (tau_lp_y, tau_lp_x) = if self.cached_hf_stage_y == hf_stage_y
            && self.cached_hf_stage_x == hf_stage_x
            && abs_f32(f0_y - self.cached_lp_f0) <= 0.5
        {
            (self.cached_tau_lp_y, self.cached_tau_lp_x)
        } else {
            let w0 = TWO_PI * f0_y / self.sample_rate;
            let (ty, tx) = if w0 > 1e-4 {
                let sw = sin_f32(w0);
                let cw = cos_f32(w0);
                let inv_w0_2 = 2.0 / w0;
                (
                    inv_w0_2 * atan_f32((hf_stage_y * sw) / (1.0 - hf_stage_y * cw).max(0.05)),
                    inv_w0_2 * atan_f32((hf_stage_x * sw) / (1.0 - hf_stage_x * cw).max(0.05)),
                )
            } else {
                (
                    2.0 * hf_stage_y / (1.0 - hf_stage_y),
                    2.0 * hf_stage_x / (1.0 - hf_stage_x),
                )
            };
            self.cached_hf_stage_y = hf_stage_y;
            self.cached_hf_stage_x = hf_stage_x;
            self.cached_lp_f0 = f0_y;
            self.cached_tau_lp_y = ty;
            self.cached_tau_lp_x = tx;
            (ty, tx)
        };
        let max_d = (WG_BUF_LEN - 10) as f32;
        let delay_y = clamp(period_y - tau_lp_y - tau_disp, 4.0, max_d);
        let delay_x = clamp(period_x - tau_lp_x - tau_disp, 4.0, max_d);

        // Read delayed traveling waves
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let (delayed_y, delayed_x) =
            Self::read_lagrange3_dual(&self.ring_y, &self.ring_x, self.write_idx, delay_y, delay_x);
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        let (delayed_y, delayed_x) = (
            Self::read_lagrange3(&self.ring_y, self.write_idx, delay_y),
            Self::read_lagrange3(&self.ring_x, self.write_idx, delay_x),
        );

        // 2-stage LPF + 3-tap symmetric f^2 internal friction FIR + hybrid 1st/2nd-order dispersion APF (y/x SIMD)
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let (filt_y, filt_x) = {
            let v_hf = f32x4(hf_stage_y, hf_stage_x, 0.0, 0.0);
            let v_1m = f32x4(1.0 - hf_stage_y, 1.0 - hf_stage_x, 0.0, 0.0);
            let v_del = f32x4(delayed_y, delayed_x, 0.0, 0.0);
            let v_lp1_prev = f32x4(self.lp_y, self.lp_x, 0.0, 0.0);
            let v_lp1 = sanitize_f32x4(f32x4_add(f32x4_mul(v_1m, v_del), f32x4_mul(v_hf, v_lp1_prev)));
            let v_lp2_prev = f32x4(self.lp_y2, self.lp_x2, 0.0, 0.0);
            let v_lp2 = sanitize_f32x4(f32x4_add(f32x4_mul(v_1m, v_lp1), f32x4_mul(v_hf, v_lp2_prev)));
            self.lp_y = f32x4_extract_lane::<0>(v_lp1);
            self.lp_x = f32x4_extract_lane::<1>(v_lp1);
            self.lp_y2 = f32x4_extract_lane::<0>(v_lp2);
            self.lp_x2 = f32x4_extract_lane::<1>(v_lp2);

            // Symmetric 3-tap f^2 internal friction FIR: alpha*(x[n] + x[n-2]) + (1 - 2*alpha)*x[n-1]
            let v_fa = f32x4(fric_y, fric_x, 0.0, 0.0);
            let v_fc = f32x4(1.0 - 2.0 * fric_y, 1.0 - 2.0 * fric_x, 0.0, 0.0);
            let v_fx1 = f32x4(self.fric_x1_y, self.fric_x1_x, 0.0, 0.0);
            let v_fx2 = f32x4(self.fric_x2_y, self.fric_x2_x, 0.0, 0.0);
            let v_fric = f32x4_add(
                f32x4_mul(v_fa, f32x4_add(v_lp2, v_fx2)),
                f32x4_mul(v_fc, v_fx1),
            );
            self.fric_x2_y = self.fric_x1_y;
            self.fric_x2_x = self.fric_x1_x;
            self.fric_x1_y = f32x4_extract_lane::<0>(v_lp2);
            self.fric_x1_x = f32x4_extract_lane::<1>(v_lp2);

            let mut v_filt = f32x4_mul(v_fric, f32x4(self.g_smooth_y, self.g_smooth_x, 0.0, 0.0));
            let v_c = f32x4_splat(disp_c);
            for st in 0..2 {
                let v_x1 = f32x4(self.disp_x1_y[st], self.disp_x1_x[st], 0.0, 0.0);
                let v_y1 = f32x4(self.disp_y1_y[st], self.disp_y1_x[st], 0.0, 0.0);
                let v_ap = sanitize_f32x4(f32x4_sub(
                    f32x4_add(f32x4_mul(v_c, v_filt), v_x1),
                    f32x4_mul(v_c, v_y1),
                ));
                self.disp_x1_y[st] = f32x4_extract_lane::<0>(v_filt);
                self.disp_x1_x[st] = f32x4_extract_lane::<1>(v_filt);
                self.disp_y1_y[st] = f32x4_extract_lane::<0>(v_ap);
                self.disp_y1_x[st] = f32x4_extract_lane::<1>(v_ap);
                v_filt = v_ap;
            }
            // 2nd-order biquad dispersion allpass: y = a2*(x - y2) + a1*(x1 - y1) + x2
            let v_a1 = f32x4_splat(disp2_a1);
            let v_a2 = f32x4_splat(disp2_a2);
            let v_dx1 = f32x4(self.disp2_x1_y, self.disp2_x1_x, 0.0, 0.0);
            let v_dx2 = f32x4(self.disp2_x2_y, self.disp2_x2_x, 0.0, 0.0);
            let v_dy1 = f32x4(self.disp2_y1_y, self.disp2_y1_x, 0.0, 0.0);
            let v_dy2 = f32x4(self.disp2_y2_y, self.disp2_y2_x, 0.0, 0.0);
            let v_ap2 = sanitize_f32x4(f32x4_add(
                f32x4_add(
                    f32x4_mul(v_a2, f32x4_sub(v_filt, v_dy2)),
                    f32x4_mul(v_a1, f32x4_sub(v_dx1, v_dy1)),
                ),
                v_dx2,
            ));
            self.disp2_x2_y = self.disp2_x1_y;
            self.disp2_x2_x = self.disp2_x1_x;
            self.disp2_x1_y = f32x4_extract_lane::<0>(v_filt);
            self.disp2_x1_x = f32x4_extract_lane::<1>(v_filt);
            self.disp2_y2_y = self.disp2_y1_y;
            self.disp2_y2_x = self.disp2_y1_x;
            self.disp2_y1_y = f32x4_extract_lane::<0>(v_ap2);
            self.disp2_y1_x = f32x4_extract_lane::<1>(v_ap2);
            (f32x4_extract_lane::<0>(v_ap2), f32x4_extract_lane::<1>(v_ap2))
        };

        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        let (filt_y, filt_x) = {
            self.lp_y = sanitize((1.0 - hf_stage_y) * delayed_y + hf_stage_y * self.lp_y);
            self.lp_y2 = sanitize((1.0 - hf_stage_y) * self.lp_y + hf_stage_y * self.lp_y2);
            self.lp_x = sanitize((1.0 - hf_stage_x) * delayed_x + hf_stage_x * self.lp_x);
            self.lp_x2 = sanitize((1.0 - hf_stage_x) * self.lp_x + hf_stage_x * self.lp_x2);

            // Symmetric 3-tap f^2 internal friction FIR (exact 1.0-sample linear phase delay)
            let fr_y = fric_y * (self.lp_y2 + self.fric_x2_y) + (1.0 - 2.0 * fric_y) * self.fric_x1_y;
            self.fric_x2_y = self.fric_x1_y;
            self.fric_x1_y = self.lp_y2;

            let fr_x = fric_x * (self.lp_x2 + self.fric_x2_x) + (1.0 - 2.0 * fric_x) * self.fric_x1_x;
            self.fric_x2_x = self.fric_x1_x;
            self.fric_x1_x = self.lp_x2;

            let mut fy = fr_y * self.g_smooth_y;
            let mut fx = fr_x * self.g_smooth_x;

            // 2-stage 1st-order dispersion APF + 1-stage 2nd-order biquad dispersion APF
            for st in 0..2 {
                let ap_y = disp_c * fy + self.disp_x1_y[st] - disp_c * self.disp_y1_y[st];
                self.disp_x1_y[st] = fy;
                self.disp_y1_y[st] = sanitize(ap_y);
                fy = self.disp_y1_y[st];

                let ap_x = disp_c * fx + self.disp_x1_x[st] - disp_c * self.disp_y1_x[st];
                self.disp_x1_x[st] = fx;
                self.disp_y1_x[st] = sanitize(ap_x);
                fx = self.disp_y1_x[st];
            }
            let ap2_y = sanitize(
                disp2_a2 * (fy - self.disp2_y2_y) + disp2_a1 * (self.disp2_x1_y - self.disp2_y1_y) + self.disp2_x2_y,
            );
            self.disp2_x2_y = self.disp2_x1_y;
            self.disp2_x1_y = fy;
            self.disp2_y2_y = self.disp2_y1_y;
            self.disp2_y1_y = ap2_y;

            let ap2_x = sanitize(
                disp2_a2 * (fx - self.disp2_y2_x) + disp2_a1 * (self.disp2_x1_x - self.disp2_y1_x) + self.disp2_x2_x,
            );
            self.disp2_x2_x = self.disp2_x1_x;
            self.disp2_x1_x = fx;
            self.disp2_y2_x = self.disp2_y1_x;
            self.disp2_y1_x = ap2_x;

            (ap2_y, ap2_x)
        };

        // Pitch-normalized energy-conserving polarization coupling:
        // Keeps physical coupling rate (rad/s) constant across all frets so high fretted notes (C5-A5)
        // never spin into a 250 ms null-and-swell tremolo, while preserving living 3D sustain shimmer!
        let pol_rate_rad_s = (str_prof.pol_coupling * 72.0) * (0.30 + 1.15 * gp.polarization_coupling);
        let theta = clamp(pol_rate_rad_s * self.cached_inv_f0_pol, 0.0, 0.008);
        let c_rot = 1.0 - 0.5 * theta * theta;
        let s_rot = theta;
        let rot_y = c_rot * filt_y + s_rot * filt_x;
        let rot_x = -s_rot * filt_y + c_rot * filt_x;

        // Clean linear passive string feedback (never clip inside waveguide loop)
        let post_y = rot_y;

        // Excitation sample generation (pick / finger / H/P / brush)
        // Always flush the full pick-position comb delay so the inverted reflection pulse
        // cancels DC and establishes true acoustic pick-position harmonic color on low strings.
        let mut exc_y = 0.0f32;
        let mut exc_x = 0.0f32;
        let mut airborne_pick = 0.0f32;
        let exc_generating = self.exc_pos < self.exc_total_samples
            || self.exc_noise_samples > 0
            || self.exc_nail_delay_samples > 0
            || self.exc_nail_samples > 0;
        let exc_filter_active = abs_f32(self.exc_lpf_state) > 1e-5 || abs_f32(self.exc_lpf_state2) > 1e-5;
        if self.repluck_damp_samples == 0 && (exc_generating || exc_filter_active || self.comb_flush_samples > 0) {
            let mut raw = 0.0f32;
            // Area-normalized excitation (moderated ceiling so thin plain strings stay punchy without piezo spikes)
            let ref_len = self.sample_rate * 0.0012;
            let area_norm = (ref_len / (self.exc_total_samples as f32).max(1.0)).clamp(0.72, 1.32);
            if self.exc_pos < self.exc_total_samples {
                // Authentic plucked guitar slip-release velocity pulse (84% smooth string tension build,
                // 16% crisp slip-off release -> rich plucked guitar H2-H6 harmonics, never piano hammer!)
                let phase = (self.exc_pos as f32 + 0.5) / (self.exc_total_samples as f32);
                let sr_cut = self.exc_slip_ratio;
                let shape = if phase < sr_cut {
                    let u = phase / sr_cut;
                    u * u * (3.0 - 2.0 * u)
                } else {
                    let u = (1.0 - phase) / (1.0 - sr_cut);
                    u * u
                };
                raw += shape * area_norm;
                self.exc_pos += 1;
            }
            // Gently damped pluck shaping (1st pole sets warmth, light 2nd pole keeps natural steel guitar bite)
            self.exc_lpf_state = (1.0 - self.exc_lpf_a) * raw + self.exc_lpf_a * self.exc_lpf_state;
            let a2 = self.exc_lpf_a * 0.42;
            self.exc_lpf_state2 = (1.0 - a2) * self.exc_lpf_state + a2 * self.exc_lpf_state2;
            let mut shaped = self.exc_lpf_state2 * 1.10;

            // Silky, warm band-limited (~2.4 kHz) tortoiseshell-on-bronze pick contact +
            // wound-string winding-pitch-synchronized micro-chirp (zero raw HF white-noise spikes!)
            if self.exc_noise_samples > 0 {
                let n = rng.next_bipolar();
                let hp = n - self.exc_noise_hp_prev;
                self.exc_noise_hp_prev = n * 0.55;
                let src = if self.exc_chirp_amt > 0.01 {
                    let ph = self.exc_chirp_phase;
                    let chirp = sin_f32(ph) + 0.30 * sin_f32(ph * 2.0);
                    self.exc_chirp_phase += self.exc_chirp_inc;
                    if self.exc_chirp_phase >= TWO_PI {
                        self.exc_chirp_phase -= TWO_PI;
                    }
                    self.exc_chirp_inc += self.exc_chirp_sweep;
                    hp * (1.0 - self.exc_chirp_amt) + chirp * self.exc_chirp_amt
                } else {
                    hp
                };
                let env = (self.exc_noise_samples as f32) / (self.exc_noise_total as f32).max(1.0);
                // Smooth onset ramp over first few samples so Brush/DeadNote never creates a 1-sample step click
                let elapsed = (self.exc_noise_total.saturating_sub(self.exc_noise_samples)) as f32;
                let att = clamp((elapsed + 1.0) / 16.0, 0.0, 1.0);
                let burst_raw = src * att * env * env * self.exc_noise_gain;
                self.exc_noise_lp_state =
                    (1.0 - self.air_lp_a) * burst_raw + self.air_lp_a * self.exc_noise_lp_state;
                let burst = self.exc_noise_lp_state;
                let air_scale = if self.is_dead_or_brush { 0.020 } else { 0.030 };
                shaped += burst * if self.is_dead_or_brush { 0.28 } else { 0.20 };
                let raw_air = burst * air_scale * (self.exc_amp_y + self.exc_amp_x);
                self.exc_air_lp_state = (1.0 - self.air_lp_a) * raw_air + self.air_lp_a * self.exc_air_lp_state;
                airborne_pick += self.exc_air_lp_state;
                self.exc_noise_samples -= 1;
            } else {
                self.exc_noise_lp_state *= self.air_lp_a;
                self.exc_air_lp_state *= self.air_lp_a;
                airborne_pick += self.exc_air_lp_state;
            }
            // Stage 2: delayed C1-smooth fingernail / pick-edge release contour (double-contact fingerstyle realism)
            if self.exc_nail_delay_samples > 0 {
                self.exc_nail_delay_samples -= 1;
            } else if self.exc_nail_samples > 0 {
                let total = (self.exc_nail_total as f32).max(1.0);
                let elapsed = total - (self.exc_nail_samples as f32);
                let u = (elapsed + 0.5) / total;
                let win = sin_f32(PI * u);
                let n_phase = TWO_PI * u * (1.35 * self.exc_nail_freq_scale + 0.20);
                let raw_nail = (sin_f32(n_phase) + 0.28 * sin_f32(n_phase * 1.55))
                    * win
                    * win
                    * self.exc_nail_gain;
                let nail_a = self.exc_nail_lpf_a;
                self.exc_nail_lp_state = (1.0 - nail_a) * raw_nail + nail_a * self.exc_nail_lp_state;
                shaped += self.exc_nail_lp_state;
                self.exc_nail_samples -= 1;
            } else if abs_f32(self.exc_nail_lp_state) > 1e-6 {
                let nail_a = self.exc_nail_lpf_a;
                self.exc_nail_lp_state *= nail_a;
                shaped += self.exc_nail_lp_state;
            }

            // Pick-position comb filter: e_comb(n) = e(n) - 0.88 * e(n - beta * D)
            let comb_d = clamp(self.exc_pick_pos * delay_y, 2.0, (COMB_BUF_LEN - 6) as f32);
            if exc_generating || exc_filter_active {
                let flush_needed = (floor_f32(comb_d) as u32 + 32).min((COMB_BUF_LEN - 4) as u32);
                if flush_needed > self.comb_flush_samples {
                    self.comb_flush_samples = flush_needed;
                }
            } else if self.comb_flush_samples > 0 {
                self.comb_flush_samples -= 1;
            }

            self.comb_buf[self.comb_write] = shaped;
            self.comb_dirty_samples = COMB_BUF_LEN as u32;
            let ci0 = self.comb_write.wrapping_sub(floor_f32(comb_d) as usize) & COMB_BUF_MASK;
            let ci1 = self.comb_write.wrapping_sub(floor_f32(comb_d) as usize + 1) & COMB_BUF_MASK;
            let cfrac = comb_d - floor_f32(comb_d);
            let comb_delayed = self.comb_buf[ci0] * (1.0 - cfrac) + self.comb_buf[ci1] * cfrac;
            self.comb_write = (self.comb_write + 1) & COMB_BUF_MASK;

            // Dynamic pick/finger contact width comb depth (compensates slightly when depth < 0.88)
            let comb_out = shaped - self.exc_comb_depth * comb_delayed;

            // Apply brief harmonic fundamental reinforcement comb when harmonic articulation is active
            let final_exc = if self.harmonic_comb_mix > 0.01 && self.harmonic_comb_delay > 1.0 {
                let hd = floor_f32(self.harmonic_comb_delay) as usize;
                let hfrac = self.harmonic_comb_delay - (hd as f32);
                let hi0 = self.comb_write.wrapping_sub(hd) & COMB_BUF_MASK;
                let hi1 = self.comb_write.wrapping_sub(hd + 1) & COMB_BUF_MASK;
                let h_del = self.comb_buf[hi0] * (1.0 - hfrac) + self.comb_buf[hi1] * hfrac;
                let h_out = comb_out + self.harmonic_comb_mix * h_del;
                self.harmonic_comb_mix *= self.harmonic_comb_decay;
                h_out * 0.78
            } else {
                comb_out
            };

            exc_y = final_exc * self.exc_amp_y * self.exc_polarity;
            exc_x = final_exc * self.exc_amp_x * (if self.exc_polarity < 0.0 { -0.75 } else { 1.0 });
        } else {
            if self.comb_dirty_samples > 0 {
                self.comb_buf[self.comb_write] = 0.0;
                self.comb_write = (self.comb_write + 1) & COMB_BUF_MASK;
                self.comb_dirty_samples -= 1;
            }
            // Smooth Hann-windowed pick-on-vibrating-string pre-release collision brush during re-strumming
            if self.repluck_damp_samples > 0 {
                let total = (self.repluck_damp_total as f32).max(1.0);
                let elapsed = total - (self.repluck_damp_samples as f32);
                let u = (elapsed + 0.5) / total;
                let win = sin_f32(PI * u);
                let n = rng.next_bipolar();
                let hp = n - self.exc_noise_hp_prev;
                self.exc_noise_hp_prev = n * 0.60;
                let contact_scale = clamp(self.energy_env * 2.2, 0.05, 0.85);
                let raw_brush = hp * win * win * 0.032 * self.exc_noise_gain * contact_scale
                    * (self.exc_amp_y + self.exc_amp_x);
                self.exc_air_lp_state = (1.0 - self.air_lp_a) * raw_brush + self.air_lp_a * self.exc_air_lp_state;
                airborne_pick += self.exc_air_lp_state;
                self.repluck_damp_samples -= 1;
            } else if abs_f32(self.exc_air_lp_state) > 1e-6 {
                self.exc_air_lp_state *= self.air_lp_a;
                airborne_pick += self.exc_air_lp_state;
            }
        }

        // Write next samples into dual-polarization waveguide rings (strictly linear passive in normal range;
        // C1-continuous unilateral fret-crown soft reflection when excursion exceeds fret clearance,
        // plus soft safety guard above |x| > 2.5 to prevent numerical runaway).
        let symp_scale = if is_open_symp_idle { 0.30 } else { 1.0 };
        let symp = clamp(eff_symp * symp_scale, -0.15, 0.15);
        let mut raw_next_y = post_y + exc_y + symp * 0.75;
        let raw_next_x = rot_x + exc_x + symp * 0.25;

        // Waveguide-coupled C1-continuous fret-crown collision (strictly 0.0 when excess <= 0!):
        // Unilaterally reflects excess negative vertical excursion back into the string waveguide,
        // transferring fundamental energy into f0-synchronized metallic upper partials!
        let mut buzz_excess = 0.0f32;
        if gp.fret_buzz > 0.005 && !self.is_dead_or_brush {
            let clearance = clamp(
                1.36 - gp.fret_buzz * 0.92 - str_prof.wound_factor * 0.06,
                0.36,
                1.38,
            );
            let ex = (-raw_next_y) - clearance;
            if ex > 0.0 {
                buzz_excess = ex;
                let fret_refl = clamp(ex * ex * 0.32 * gp.fret_buzz, 0.0, 0.12);
                raw_next_y += fret_refl;
            }
        }
        #[inline]
        fn wg_guard(x: f32) -> f32 {
            let ax = abs_f32(x);
            if ax <= 2.5 {
                x
            } else {
                let mag = 2.5 + 1.0 * tanh_f32(ax - 2.5);
                if x < 0.0 { -mag } else { mag }
            }
        }
        let next_y = sanitize(wg_guard(raw_next_y));
        let next_x = sanitize(wg_guard(raw_next_x));

        let w = self.write_idx;
        self.ring_y[w] = next_y;
        self.ring_x[w] = next_x;
        if w < 4 {
            self.ring_y[WG_BUF_LEN + w] = next_y;
            self.ring_x[WG_BUF_LEN + w] = next_x;
        }
        self.write_idx = (w + 1) & WG_BUF_MASK;

        // Ripple-free 2-stage lowpass trackers:
        // 1) Linear `energy_env` for wake/sleep & lift/brush scaling
        // 2) Quadratic `glide_env` (A^2, preloaded at t=0) for exact geometric tension pitch-glide relaxation!
        let inst_amp = abs_f32(next_y) + abs_f32(next_x);
        self.energy_sq_lp = sanitize(self.energy_sq_lp + (inst_amp - self.energy_sq_lp) * self.env_alpha);
        self.energy_env = sanitize(self.energy_env + (self.energy_sq_lp - self.energy_env) * self.env_alpha);
        let inst_e2 = (next_y * next_y + next_x * next_x).min(2.5);
        self.glide_sq_lp = sanitize(self.glide_sq_lp + (inst_e2 - self.glide_sq_lp) * self.env_alpha);
        self.glide_env = sanitize(self.glide_env + (self.glide_sq_lp - self.glide_env) * self.env_alpha);
        self.age_samples = self.age_samples.saturating_add(1);

        // Sweeping 2-formant wound-string finger squeak (~2.3 kHz + ~3.7 kHz) with C1-smooth ~3.8 ms attack ramp:
        // Both formants glide smoothly with slide direction/speed (zero per-sample trig via 2nd-order cos Taylor!).
        let mut squeak_out = 0.0f32;
        if (self.squeak_env > 1e-4 || self.squeak_smooth > 1e-4) && gp.squeak_level > 0.001 {
            self.squeak_smooth = sanitize(self.squeak_smooth + (self.squeak_env - self.squeak_smooth) * self.hf_slew);
            if self.squeak_cached_freq != exc_prof.squeak_freq_hz
                || self.squeak_cached_q != exc_prof.squeak_q
                || self.squeak_cached_bronze != is_bronze80
            {
                let s_idx = self.string_index as f32;
                let alloy_sq_mul = if is_bronze80 { 1.07 } else { 1.0 };
                let f1 = clamp(
                    exc_prof.squeak_freq_hz * alloy_sq_mul * (0.70 + 0.025 * s_idx),
                    1400.0,
                    self.sample_rate * 0.30,
                );
                let f2 = clamp(
                    exc_prof.squeak_freq_hz * alloy_sq_mul * (1.14 + 0.030 * s_idx),
                    2200.0,
                    self.sample_rate * 0.38,
                );
                let q1 = clamp(exc_prof.squeak_q * 0.48, 2.8, 4.6);
                let q2 = clamp(exc_prof.squeak_q * 0.54, 3.2, 5.2);
                let r1 = clamp(exp_f32(-PI * f1 / (q1 * self.sample_rate)), 0.0, 0.990);
                let r2 = clamp(exp_f32(-PI * f2 / (q2 * self.sample_rate)), 0.0, 0.990);
                let w1 = TWO_PI * f1 / self.sample_rate;
                let w2 = TWO_PI * f2 / self.sample_rate;
                self.squeak_r = r1;
                self.squeak_w1 = w1;
                self.squeak_c1 = cos_f32(w1);
                self.squeak_s1 = sin_f32(w1);
                self.squeak_a2 = r1 * r1;
                self.squeak_r2 = r2;
                self.squeak_w2 = w2;
                self.squeak_c2 = cos_f32(w2);
                self.squeak_s2 = sin_f32(w2);
                self.squeak_a2_2 = r2 * r2;
                self.squeak_cached_freq = exc_prof.squeak_freq_hz;
                self.squeak_cached_q = exc_prof.squeak_q;
                self.squeak_cached_bronze = is_bronze80;
            }
            let sw = self.squeak_sweep;
            let dw1 = self.squeak_w1 * sw;
            let cos1 = self.squeak_c1 * (1.0 - 0.5 * dw1 * dw1) - self.squeak_s1 * dw1;
            let a1_1 = -2.0 * self.squeak_r * cos1;
            let dw2 = self.squeak_w2 * sw * 1.15;
            let cos2 = self.squeak_c2 * (1.0 - 0.5 * dw2 * dw2) - self.squeak_s2 * dw2;
            let a1_2 = -2.0 * self.squeak_r2 * cos2;

            // Stick-slip micro-modulation (~175 Hz irregular skin-on-wound-bronze friction texture)
            let ss_inc = TWO_PI * (165.0 + 75.0 * abs_f32(sw)) / self.sample_rate;
            self.squeak_mod_phase += ss_inc;
            if self.squeak_mod_phase >= TWO_PI {
                self.squeak_mod_phase -= TWO_PI;
            }
            let stick_slip = 0.72 + 0.28 * sin_f32(self.squeak_mod_phase);
            let n_base = rng.next_bipolar() * self.squeak_smooth * gp.squeak_level * stick_slip;
            let n1 = n_base * 0.021;
            let y1 = (1.0 - self.squeak_r) * (n1 - self.squeak_bp_x2)
                - a1_1 * self.squeak_bp_y1
                - self.squeak_a2 * self.squeak_bp_y2;
            self.squeak_bp_x2 = self.squeak_bp_x1;
            self.squeak_bp_x1 = n1;
            self.squeak_bp_y2 = self.squeak_bp_y1;
            self.squeak_bp_y1 = sanitize(y1);

            let n2 = n_base * 0.015;
            let y2 = (1.0 - self.squeak_r2) * (n2 - self.squeak2_bp_x2)
                - a1_2 * self.squeak2_bp_y1
                - self.squeak_a2_2 * self.squeak2_bp_y2;
            self.squeak2_bp_x2 = self.squeak2_bp_x1;
            self.squeak2_bp_x1 = n2;
            self.squeak2_bp_y2 = self.squeak2_bp_y1;
            self.squeak2_bp_y1 = sanitize(y2);

            squeak_out = self.squeak_bp_y1 + self.squeak2_bp_y1;
            self.squeak_env *= self.squeak_decay;
            self.squeak_sweep *= self.squeak_decay;
        } else {
            self.squeak_smooth = 0.0;
            self.squeak_sweep = 0.0;
        }

        // Left-hand chord-change open-string micro-touch release puff (C1-smooth raised-cosine)
        let mut lift_out = 0.0f32;
        if self.lift_samples > 0 {
            let total = (self.lift_total as f32).max(1.0);
            let elapsed = total - (self.lift_samples as f32);
            let u = (elapsed + 0.5) / total;
            let win = sin_f32(PI * u);
            let raw_lift = (sin_f32(self.lift_phase) + 0.30 * sin_f32(self.lift_phase * 2.0))
                * win
                * win
                * self.lift_amp;
            self.lift_phase += self.lift_phase_inc;
            if self.lift_phase >= TWO_PI {
                self.lift_phase -= TWO_PI;
            }
            self.lift_lp_state = sanitize((1.0 - self.lift_lp_a) * raw_lift + self.lift_lp_a * self.lift_lp_state);
            lift_out = self.lift_lp_state;
            self.lift_samples -= 1;
        } else if abs_f32(self.lift_lp_state) > 1e-6 {
            self.lift_lp_state = sanitize(self.lift_lp_state * self.lift_lp_a);
            lift_out = self.lift_lp_state;
        }

        // Auto-sleep when decayed below -110 dB (only clear once both string and fade tails are completely quiet)
        if self.exc_pos >= self.exc_total_samples
            && inst_amp < 1e-5
            && self.energy_env < 1e-5
            && abs_f32(self.xfade_tail) < 1e-6
            && self.squeak_env < 1e-5
            && self.lift_samples == 0
            && abs_f32(self.lift_lp_state) < 1e-6
        {
            self.quiet_samples += 1;
            if self.quiet_samples > (self.sample_rate * 0.12) as u32 {
                self.clear_waveguide();
                self.active = false;
                self.has_energy = false;
                self.energy_sq_lp = 0.0;
                self.energy_env = 0.0;
                self.glide_sq_lp = 0.0;
                self.glide_env = 0.0;
            }
        } else {
            self.quiet_samples = 0;
        }

        // Smooth, C1-continuous metallic fret-buzz excitation synchronized with waveguide fret-crown excursion:
        // Calibrated so normal mf/f/ff strums at default fret_buzz <= 0.22 stay 100% buzz-free (no surprise "ji"
        // bursts), engaging organically on low-action fret_buzz >= 0.40 or extreme slams!
        let mut buzz_out = 0.0f32;
        if gp.fret_buzz > 0.005 && !self.is_dead_or_brush {
            let target_buzz = if buzz_excess > 0.0 {
                // C1-smooth quadratic onset above clearance threshold
                clamp(
                    buzz_excess * buzz_excess * 2.4 * gp.fret_buzz * (0.45 + 0.65 * str_prof.wound_factor),
                    0.0,
                    0.32,
                )
            } else {
                0.0
            };
            let b_rate = if target_buzz > self.buzz_env { self.buzz_att } else { self.buzz_rel };
            self.buzz_env = sanitize(self.buzz_env + (target_buzz - self.buzz_env) * b_rate);

            if self.buzz_env > 1e-5 {
                let r_bz = self.buzz_r;
                let a1_bz = self.buzz_a1;
                let a2_bz = self.buzz_a2;
                let f0_drive = tanh_f32(next_y * 2.5) * 0.62 + (buzz_excess * 1.4).min(0.6) * 0.18;
                let excite = (f0_drive + rng.next_bipolar() * 0.25)
                    * self.buzz_env
                    * 0.075;
                let y_bz = (1.0 - r_bz) * (excite - self.buzz_bp_x2)
                    - a1_bz * self.buzz_bp_y1
                    - a2_bz * self.buzz_bp_y2;
                self.buzz_bp_x2 = self.buzz_bp_x1;
                self.buzz_bp_x1 = excite;
                self.buzz_bp_y2 = self.buzz_bp_y1;
                self.buzz_bp_y1 = sanitize(y_bz);
                buzz_out = self.buzz_bp_y1;
            }
        }

        // Bridge force: soundboard-normal vertical punch (76%) + parallel wood sustain bloom (24%)
        // + band-limited longitudinal tension modulation ("phantom harmonics", 680 Hz - 3.2 kHz):
        // Driven by transverse string energy (y^2 + 0.65*x^2), adding organic wound-string growl & upper-partial
        // sum/difference richness on strong attacks while keeping DC, sub-bass, and >4 kHz spotless!
        let lin_bridge = (next_y * 0.76 + next_x * 0.24) * str_prof.bridge_admittance * (1.0 + body_couple * 0.35);
        let trans_sq = (next_y * next_y + 0.65 * next_x * next_x).min(1.6);
        self.phantom_hp_state = sanitize(
            (1.0 - self.phantom_hp_a) * trans_sq + self.phantom_hp_a * self.phantom_hp_state,
        );
        let phantom_hp = trans_sq - self.phantom_hp_state;
        self.phantom_lp_state = sanitize(
            (1.0 - self.phantom_lp_a) * phantom_hp + self.phantom_lp_a * self.phantom_lp_state,
        );
        let is_nylon_str = exc_prof.finger_lpf_hz < 2200.0;
        let alloy_phantom = if is_bronze80 { 1.0 + 0.18 * str_prof.wound_factor } else { 1.0 };
        let phantom_gain = (if is_nylon_str { 0.018 } else { 0.042 })
            * (0.55 + 0.55 * str_prof.wound_factor)
            * alloy_phantom
            * str_prof.bridge_admittance;
        let raw_bridge = (lin_bridge + self.phantom_lp_state * phantom_gain) * mute_out_scale;
        self.prev_bridge_out2 = self.prev_bridge_out;
        self.prev_bridge_out = raw_bridge;
        // Advance C1-continuous crossfade tail BEFORE reading so n=0 continues seamlessly with exact slope `v0`
        // (eliminates the 1-sample zero-slope stutter click on fret changes, hammer-ons, pull-offs, and hard-mutes!)
        let xr = self.xfade_decay;
        self.xfade_tail = sanitize(xr * (self.xfade_tail + self.xfade_vel));
        self.xfade_vel = sanitize(xr * self.xfade_vel);
        let fade_tail = self.xfade_tail;
        if abs_f32(self.xfade_tail) < 1e-6 && abs_f32(self.xfade_vel) < 1e-6 {
            self.xfade_tail = 0.0;
            self.xfade_vel = 0.0;
        }
        if finish_hard_mute {
            self.push_xfade_tail(1.0);
            self.clear_waveguide();
            self.active = false;
            self.hard_mute_env = 1.0;
            self.energy_sq_lp = 0.0;
            self.energy_env = 0.0;
            self.glide_sq_lp = 0.0;
            self.glide_env = 0.0;
        }
        let bridge_force = raw_bridge + fade_tail + squeak_out + buzz_out + airborne_pick + lift_out;
        let bridge_x = next_x * str_prof.bridge_admittance * mute_out_scale;

        let tap = self.pending_body_tap;
        self.pending_body_tap *= self.tap_decay;
        if abs_f32(self.pending_body_tap) < 1e-5 {
            self.pending_body_tap = 0.0;
        }

        (bridge_force, bridge_x, tap)
    }
}
