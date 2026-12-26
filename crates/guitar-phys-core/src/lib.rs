#![cfg_attr(not(test), no_std)]

pub mod allocator;
pub mod body_convolver;
pub mod generated_body_irs;
pub mod generated_profiles;
pub mod math;
pub mod profile;
pub mod string_wg;
pub mod strum;

use allocator::StringAllocator;
use body_convolver::BodyConvolver;
use generated_body_irs::body_ir_by_profile_and_wood;
#[cfg(test)]
use generated_body_irs::body_ir_by_profile_id;
use generated_profiles::{profile_by_id, PROFILE_STEEL_DREADNOUGHT};
use math::{abs_f32, clamp, exp_f32, sanitize, tanh_f32, Rng};
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use math::{simd::sin_f32x4, TWO_PI};
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::{f32x4, f32x4_extract_lane, f32x4_mul, f32x4_splat};
pub use profile::{BodyWood, GuitarProfile, StringMaterial, STRING_COUNT};
use string_wg::{Articulation, GlobalStringParams, PhysicalString, PickDirection, PluckParams};
use strum::StrumParams;

/// Standard open-string MIDI pitches ordered from String 1 (high) to String 6 (low).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TuningPreset {
    Standard = 0, // E4 B3 G3 D3 A2 E2
    DropD = 1,    // E4 B3 G3 D3 A2 D2
    Dadgad = 2,   // D4 A3 G3 D3 A2 D2
    OpenG = 3,    // D4 B3 G3 D3 G2 D2
    OpenD = 4,    // D4 A3 F#3 D3 A2 D2
}

impl TuningPreset {
    pub fn from_index(idx: i32) -> Self {
        match idx {
            1 => Self::DropD,
            2 => Self::Dadgad,
            3 => Self::OpenG,
            4 => Self::OpenD,
            _ => Self::Standard,
        }
    }

    pub fn open_midi(self) -> [f32; STRING_COUNT] {
        match self {
            Self::Standard => [64.0, 59.0, 55.0, 50.0, 45.0, 40.0],
            Self::DropD => [64.0, 59.0, 55.0, 50.0, 45.0, 38.0],
            Self::Dadgad => [62.0, 57.0, 55.0, 50.0, 45.0, 38.0],
            Self::OpenG => [62.0, 59.0, 55.0, 50.0, 43.0, 38.0],
            Self::OpenD => [62.0, 57.0, 54.0, 50.0, 45.0, 38.0],
        }
    }
}

/// Public parameter IDs matching `metadata/interface.soraoto` and `metadata/descriptor.json`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum GuitarParamId {
    MasterGain = 1,
    GuitarModel = 2,
    StringMode = 3,
    TuningPreset = 4,
    Capo = 5,
    PickPosition = 6,
    PickHardness = 7,
    PickNoise = 8,
    FingerMix = 9,
    FretBuzz = 10,
    SqueakLevel = 11,
    StringDamping = 12,
    Inharmonicity = 13,
    PalmMuteDepth = 14,
    PitchGlide = 15,
    SympatheticLevel = 16,
    TuningDrift = 17,
    PolarizationCoupling = 18,
    BodySize = 19,
    BodyMix = 20,
    BodyAirResonance = 21,
    BodyBrightness = 22,
    StereoWidth = 23,
    MicBlend = 24,
    VibratoRate = 25,
    VibratoDepth = 26,
    StrumSpeed = 27,
    StrumTempoSync = 28,
    StrumVelSpeed = 29,
    StrumCurve = 30,
    StrumUpStrings = 31,
    StrumHumanize = 32,
    ChordChangeGap = 33,
    RoomMix = 34,
    RoomSize = 35,
    BodyWood = 36,
    StringMaterial = 37,
}

impl GuitarParamId {
    pub fn from_u32(id: u32) -> Option<Self> {
        match id {
            1 => Some(Self::MasterGain),
            2 => Some(Self::GuitarModel),
            3 => Some(Self::StringMode),
            4 => Some(Self::TuningPreset),
            5 => Some(Self::Capo),
            6 => Some(Self::PickPosition),
            7 => Some(Self::PickHardness),
            8 => Some(Self::PickNoise),
            9 => Some(Self::FingerMix),
            10 => Some(Self::FretBuzz),
            11 => Some(Self::SqueakLevel),
            12 => Some(Self::StringDamping),
            13 => Some(Self::Inharmonicity),
            14 => Some(Self::PalmMuteDepth),
            15 => Some(Self::PitchGlide),
            16 => Some(Self::SympatheticLevel),
            17 => Some(Self::TuningDrift),
            18 => Some(Self::PolarizationCoupling),
            19 => Some(Self::BodySize),
            20 => Some(Self::BodyMix),
            21 => Some(Self::BodyAirResonance),
            22 => Some(Self::BodyBrightness),
            23 => Some(Self::StereoWidth),
            24 => Some(Self::MicBlend),
            25 => Some(Self::VibratoRate),
            26 => Some(Self::VibratoDepth),
            27 => Some(Self::StrumSpeed),
            28 => Some(Self::StrumTempoSync),
            29 => Some(Self::StrumVelSpeed),
            30 => Some(Self::StrumCurve),
            31 => Some(Self::StrumUpStrings),
            32 => Some(Self::StrumHumanize),
            33 => Some(Self::ChordChangeGap),
            34 => Some(Self::RoomMix),
            35 => Some(Self::RoomSize),
            36 => Some(Self::BodyWood),
            37 => Some(Self::StringMaterial),
            _ => None,
        }
    }
}

/// ABI-independent physical guitar events.
/// Designed so both `guitar-phys-wasm` and a future Rust `SuperSynth` can drive `GuitarEngine`.
#[derive(Copy, Clone, Debug)]
pub enum GuitarEvent {
    NoteOn {
        event_id: u64,
        pitch_semitones: f32,
        velocity: f32,
        articulation: Articulation,
        /// Optional explicit physical string (1..=6). `None` delegates to deterministic allocator.
        string: Option<u8>,
        /// Optional explicit relative fret (0..=24). `None` is derived from pitch and open string.
        fret: Option<i32>,
        pick_direction: PickDirection,
        harmonic_node: i32,
    },
    NoteOff {
        event_id: u64,
        release_velocity: f32,
    },
    PitchBend {
        event_id: u64,
        semitones: f32,
    },
    Pressure {
        event_id: u64,
        value: f32,
    },
    Timbre {
        event_id: u64,
        value: f32,
    },
    Brightness {
        event_id: u64,
        value: f32,
    },
    Vibrato {
        event_id: u64,
        depth_norm: f32,
    },
    ControllerPalmMute(f32),
    ControllerLetRing(f32),
    ControllerDamper(f32),
    ControllerPickPosition(f32),
}

#[derive(Copy, Clone, Debug)]
struct EngineParameters {
    master_gain: f32,
    guitar_model: i32,
    string_mode: i32,
    tuning_preset: TuningPreset,
    capo: i32,
    pick_position: f32,
    pick_hardness: f32,
    pick_noise: f32,
    finger_mix: f32,
    fret_buzz: f32,
    squeak_level: f32,
    string_damping: f32,
    inharmonicity: f32,
    palm_mute_depth: f32,
    pitch_glide: f32,
    sympathetic_level: f32,
    tuning_drift: f32,
    polarization_coupling: f32,
    body_size: f32,
    body_mix: f32,
    body_air_resonance: f32,
    body_brightness: f32,
    stereo_width: f32,
    mic_blend: f32,
    vibrato_rate: f32,
    vibrato_depth: f32,
    strum: StrumParams,
    room_mix: f32,
    room_size: f32,
    body_wood: BodyWood,
    string_material: StringMaterial,
}

impl EngineParameters {
    pub const fn default_const() -> Self {
        Self {
            master_gain: 0.72,
            guitar_model: 0,
            string_mode: 0,
            tuning_preset: TuningPreset::Standard,
            capo: 0,
            pick_position: 0.20,
            pick_hardness: 0.58,
            pick_noise: 0.36,
            finger_mix: 0.0,
            fret_buzz: 0.22,
            squeak_level: 0.32,
            string_damping: 0.30,
            inharmonicity: 0.42,
            palm_mute_depth: 0.72,
            pitch_glide: 0.38,
            sympathetic_level: 0.28,
            tuning_drift: 1.8,
            polarization_coupling: 0.45,
            body_size: 0.58,
            body_mix: 0.78,
            body_air_resonance: 0.64,
            body_brightness: 0.52,
            stereo_width: 0.56,
            mic_blend: 0.48,
            vibrato_rate: 5.4,
            vibrato_depth: 22.0,
            strum: StrumParams::default_const(),
            room_mix: 0.35,
            room_size: 0.45,
            body_wood: BodyWood::Rosewood,
            string_material: StringMaterial::PhosphorBronze,
        }
    }
}

impl Default for EngineParameters {
    fn default() -> Self {
        Self::default_const()
    }
}

/// Self-contained `#![no_std]` 6-string physical guitar engine.
pub struct GuitarEngine {
    sample_rate: f32,
    profile: &'static GuitarProfile,
    params: EngineParameters,
    strings: [PhysicalString; STRING_COUNT],
    body: BodyConvolver,
    allocator: StringAllocator,
    rng: Rng,

    // Realtime semantic controller states
    cc_palm_mute: f32,
    cc_let_ring: f32,
    cc_damper_prev: f32,
    cc_pick_pos_override: Option<f32>,

    // Per-sample smoothed gain, true-RMS optical leveler (+130 Hz sidechain HPF) + peak limiter, & bridge bus
    gain_smooth: f32,
    rms_sq_env: f32,
    sc_hp_l: f32,
    sc_hp_r: f32,
    sc_hp_a: f32,
    comp_gain_smooth: f32,
    peak_env: f32,
    peak_gain_smooth: f32,
    last_bridge_bus: f32,
    last_bridge_raw: f32,
    last_string_lp: [f32; STRING_COUNT],
    symp_hp_state: f32,
    symp_hp_a: f32,
    // Bidirectional low-frequency A0, T(1,1) & B1 bridge-body mode resonators (passive reactive feedback)
    body_mode_g: [f32; 3],
    body_mode_a1: [f32; 3],
    body_mode_a2: [f32; 3],
    body_mode_x1: [f32; 3],
    body_mode_x2: [f32; 3],
    body_mode_y1: [f32; 3],
    body_mode_y2: [f32; 3],
    // Precomputed sample-rate-calibrated engine coefficients (zero exp_f32 in process_block!)
    symp_lp_a: f32,
    gain_alpha: f32,
    rms_alpha: f32,
    gain_att: f32,
    gain_rel: f32,
    peak_att: f32,
    peak_rel: f32,
    body_dirty: bool,
    body_air_dirty: bool,
    body_fast_dirty: bool,
}

impl GuitarEngine {
    pub const fn new_const(profile: &'static GuitarProfile) -> Self {
        Self {
            sample_rate: 48_000.0,
            profile,
            params: EngineParameters::default_const(),
            strings: [
                PhysicalString::new(0),
                PhysicalString::new(1),
                PhysicalString::new(2),
                PhysicalString::new(3),
                PhysicalString::new(4),
                PhysicalString::new(5),
            ],
            body: BodyConvolver::new(),
            allocator: StringAllocator::new(),
            rng: Rng::new(0x51a7_9b3c_2026_1219),
            cc_palm_mute: 0.0,
            cc_let_ring: 0.0,
            cc_damper_prev: 0.0,
            cc_pick_pos_override: None,
            gain_smooth: 0.72,
            rms_sq_env: 0.0,
            sc_hp_l: 0.0,
            sc_hp_r: 0.0,
            sc_hp_a: 0.9831,
            comp_gain_smooth: 1.0,
            peak_env: 0.0,
            peak_gain_smooth: 1.0,
            last_bridge_bus: 0.0,
            last_bridge_raw: 0.0,
            last_string_lp: [0.0; STRING_COUNT],
            symp_hp_state: 0.0,
            symp_hp_a: 0.9915,
            body_mode_g: [0.00045, 0.00067, 0.00095],
            body_mode_a1: [-1.9980, -1.9960, -1.9930],
            body_mode_a2: [0.9991, 0.9986, 0.9981],
            body_mode_x1: [0.0; 3],
            body_mode_x2: [0.0; 3],
            body_mode_y1: [0.0; 3],
            body_mode_y2: [0.0; 3],
            // Exact 48 kHz defaults; recalculated for any SR in `prepare()`
            symp_lp_a: 0.7953,
            gain_alpha: 0.010417,
            rms_alpha: 0.0007437,
            gain_att: 0.0011567,
            gain_rel: 0.00009469,
            peak_att: 0.0257,
            peak_rel: 0.000130,
            body_dirty: true,
            body_air_dirty: false,
            body_fast_dirty: false,
        }
    }

    pub fn new(profile: &'static GuitarProfile) -> Self {
        let mut engine = Self::new_const(profile);
        engine.sync_open_pitches();
        engine.reconfigure_body();
        engine
    }

    pub fn new_default() -> Self {
        Self::new(&PROFILE_STEEL_DREADNOUGHT)
    }

    fn sync_open_pitches(&mut self) {
        let open = self.effective_open_midi();
        for s in 0..STRING_COUNT {
            self.strings[s].sync_open_pitch(open[s]);
        }
    }

    pub fn prepare(&mut self, sample_rate: f32, _max_frames: usize) {
        self.sample_rate = clamp(sample_rate, 8_000.0, 192_000.0);
        let sr = self.sample_rate;
        self.symp_lp_a = math::one_pole_coeff(1750.0, sr);
        self.symp_hp_a = math::one_pole_coeff(65.0, sr);
        self.sc_hp_a = math::one_pole_coeff(130.0, sr);
        self.gain_alpha = 1.0 - math::one_pole_coeff(80.0, sr);
        self.rms_alpha = 1.0 - exp_f32(-1.0 / (0.028 * sr).max(1.0));
        self.gain_att = 1.0 - exp_f32(-1.0 / (0.018 * sr).max(1.0));
        self.gain_rel = 1.0 - exp_f32(-1.0 / (0.220 * sr).max(1.0));
        self.peak_att = 1.0 - exp_f32(-1.0 / (0.000085 * sr).max(1.0));
        self.peak_rel = 1.0 - exp_f32(-1.0 / (0.180 * sr).max(1.0));
        for s in &mut self.strings {
            s.prepare(sr);
        }
        self.sync_open_pitches();
        self.body.reset();
        self.reconfigure_body();
        self.allocator.reset();
        self.rms_sq_env = 0.0;
        self.sc_hp_l = 0.0;
        self.sc_hp_r = 0.0;
        self.comp_gain_smooth = 1.0;
        self.peak_env = 0.0;
        self.peak_gain_smooth = 1.0;
        self.last_bridge_bus = 0.0;
        self.last_bridge_raw = 0.0;
        self.last_string_lp = [0.0; STRING_COUNT];
        self.symp_hp_state = 0.0;
        self.body_mode_x1 = [0.0; 3];
        self.body_mode_x2 = [0.0; 3];
        self.body_mode_y1 = [0.0; 3];
        self.body_mode_y2 = [0.0; 3];
    }

    pub fn reset(&mut self, seed: u64) {
        for s in &mut self.strings {
            s.reset();
        }
        self.sync_open_pitches();
        self.body.reset();
        self.allocator.reset();
        self.rng = Rng::new(if seed == 0 { 0x51a7_9b3c_2026_1219 } else { seed });
        self.cc_palm_mute = 0.0;
        self.cc_let_ring = 0.0;
        self.cc_damper_prev = 0.0;
        self.cc_pick_pos_override = None;
        self.rms_sq_env = 0.0;
        self.sc_hp_l = 0.0;
        self.sc_hp_r = 0.0;
        self.comp_gain_smooth = 1.0;
        self.peak_env = 0.0;
        self.peak_gain_smooth = 1.0;
        self.last_bridge_bus = 0.0;
        self.last_bridge_raw = 0.0;
        self.last_string_lp = [0.0; STRING_COUNT];
        self.symp_hp_state = 0.0;
        self.body_mode_x1 = [0.0; 3];
        self.body_mode_x2 = [0.0; 3];
        self.body_mode_y1 = [0.0; 3];
        self.body_mode_y2 = [0.0; 3];
        self.gain_smooth = self.params.master_gain;
    }

    pub fn apply_profile(&mut self, profile: &'static GuitarProfile) {
        self.profile = profile;
        self.body_dirty = true;
        self.reconfigure_body();
    }

    pub fn set_plain_parameter(&mut self, id: GuitarParamId, plain: f32) {
        let v = sanitize(plain);
        match id {
            GuitarParamId::MasterGain => self.params.master_gain = clamp(v, 0.0, 1.0),
            GuitarParamId::GuitarModel => {
                let idx = (v + 0.5) as i32;
                self.params.guitar_model = idx.clamp(0, 3);
                if let Some(p) = profile_by_id((self.params.guitar_model + 1) as u32) {
                    self.profile = p;
                    self.body_dirty = true;
                }
            }
            GuitarParamId::StringMode => self.params.string_mode = ((v + 0.5) as i32).clamp(0, 1),
            GuitarParamId::TuningPreset => {
                self.params.tuning_preset = TuningPreset::from_index((v + 0.5) as i32);
                self.sync_open_pitches();
            }
            GuitarParamId::Capo => {
                self.params.capo = ((v + 0.5) as i32).clamp(0, 12);
                self.sync_open_pitches();
            }
            GuitarParamId::PickPosition => self.params.pick_position = clamp(v, 0.05, 0.50),
            GuitarParamId::PickHardness => self.params.pick_hardness = clamp(v, 0.0, 1.0),
            GuitarParamId::PickNoise => self.params.pick_noise = clamp(v, 0.0, 1.0),
            GuitarParamId::FingerMix => self.params.finger_mix = clamp(v, 0.0, 1.0),
            GuitarParamId::FretBuzz => self.params.fret_buzz = clamp(v, 0.0, 1.0),
            GuitarParamId::SqueakLevel => self.params.squeak_level = clamp(v, 0.0, 1.0),
            GuitarParamId::StringDamping => self.params.string_damping = clamp(v, 0.0, 1.0),
            GuitarParamId::Inharmonicity => self.params.inharmonicity = clamp(v, 0.0, 1.0),
            GuitarParamId::PalmMuteDepth => self.params.palm_mute_depth = clamp(v, 0.0, 1.0),
            GuitarParamId::PitchGlide => self.params.pitch_glide = clamp(v, 0.0, 1.0),
            GuitarParamId::SympatheticLevel => self.params.sympathetic_level = clamp(v, 0.0, 1.0),
            GuitarParamId::TuningDrift => self.params.tuning_drift = clamp(v, 0.0, 15.0),
            GuitarParamId::PolarizationCoupling => {
                self.params.polarization_coupling = clamp(v, 0.0, 1.0)
            }
            GuitarParamId::BodySize => {
                self.params.body_size = clamp(v, 0.0, 1.0);
                self.body_dirty = true;
            }
            GuitarParamId::BodyMix => {
                self.params.body_mix = clamp(v, 0.0, 1.0);
                self.body_fast_dirty = true;
            }
            GuitarParamId::BodyAirResonance => {
                self.params.body_air_resonance = clamp(v, 0.0, 1.0);
                self.body_air_dirty = true;
            }
            GuitarParamId::BodyBrightness => {
                self.params.body_brightness = clamp(v, 0.0, 1.0);
                self.body_fast_dirty = true;
            }
            GuitarParamId::StereoWidth => {
                self.params.stereo_width = clamp(v, 0.0, 1.0);
                self.body_fast_dirty = true;
            }
            GuitarParamId::MicBlend => {
                self.params.mic_blend = clamp(v, 0.0, 1.0);
                self.body_fast_dirty = true;
            }
            GuitarParamId::VibratoRate => self.params.vibrato_rate = clamp(v, 1.0, 10.0),
            GuitarParamId::VibratoDepth => self.params.vibrato_depth = clamp(v, 0.0, 80.0),
            GuitarParamId::StrumSpeed => self.params.strum.strum_speed = clamp(v, 0.0, 1.0),
            GuitarParamId::StrumTempoSync => self.params.strum.strum_tempo_sync = clamp(v, 0.0, 1.0),
            GuitarParamId::StrumVelSpeed => self.params.strum.strum_vel_speed = clamp(v, 0.0, 1.0),
            GuitarParamId::StrumCurve => self.params.strum.strum_curve = clamp(v, -1.0, 1.0),
            GuitarParamId::StrumUpStrings => {
                self.params.strum.strum_up_strings = ((v + 0.5) as i32).clamp(2, 6) as u8;
            }
            GuitarParamId::StrumHumanize => self.params.strum.strum_humanize = clamp(v, 0.0, 1.0),
            GuitarParamId::ChordChangeGap => self.params.strum.chord_change_gap = clamp(v, 0.0, 1.0),
            GuitarParamId::RoomMix => {
                self.params.room_mix = clamp(v, 0.0, 1.0);
                self.body_fast_dirty = true;
            }
            GuitarParamId::RoomSize => {
                self.params.room_size = clamp(v, 0.0, 1.0);
                self.body_dirty = true;
            }
            GuitarParamId::BodyWood => {
                let wood = BodyWood::from_index((v + 0.5) as i32);
                if wood != self.params.body_wood {
                    self.params.body_wood = wood;
                    self.body_dirty = true;
                }
            }
            GuitarParamId::StringMaterial => {
                self.params.string_material = StringMaterial::from_index((v + 0.5) as i32);
            }
        }
    }

    pub fn strum_params(&self) -> StrumParams {
        self.params.strum
    }

    pub fn effective_open_midi(&self) -> [f32; STRING_COUNT] {
        let mut open = self.params.tuning_preset.open_midi();
        let capo = self.params.capo as f32;
        for p in &mut open {
            *p += capo;
        }
        open
    }

    pub fn active_string_mask(&self) -> u8 {
        let mut mask = 0u8;
        for (i, s) in self.strings.iter().enumerate() {
            if s.active {
                mask |= 1u8 << i;
            }
        }
        mask
    }

    pub fn is_silent(&self) -> bool {
        self.active_string_mask() == 0 && self.body.energy() < 1e-10
    }

    pub fn tail_samples(&self) -> u32 {
        (self.sample_rate * 4.5) as u32
    }

    fn effective_body_modes_hz(&self) -> [f32; 3] {
        // Unified single-source-of-truth body_size warp matching BodyConvolver::load_ir_sized
        let size_freq_scale = 1.0 + (0.56 - clamp(self.params.body_size, 0.0, 1.0)) * 0.16;
        let is_mahogany = self.params.body_wood == BodyWood::Mahogany;
        [
            clamp(
                self.profile.body.mode_freq_hz[0] * size_freq_scale * if is_mahogany { 1.032 } else { 1.0 },
                55.0,
                220.0,
            ),
            clamp(
                self.profile.body.mode_freq_hz[1] * size_freq_scale * if is_mahogany { 1.020 } else { 1.0 },
                110.0,
                380.0,
            ),
            clamp(
                self.profile.body.mode_freq_hz[2] * size_freq_scale * if is_mahogany { 1.055 } else { 1.0 },
                140.0,
                460.0,
            ),
        ]
    }

    fn update_body_mode_resonators(&mut self) {
        let sr = self.sample_rate.max(8_000.0);
        let freqs = self.effective_body_modes_hz();
        let qs = [7.0f32, 9.0f32, 8.5f32];
        for m in 0..3 {
            let r = clamp(exp_f32(-math::PI * freqs[m] / (qs[m] * sr)), 0.0, 0.9992);
            self.body_mode_g[m] = 0.5 * (1.0 - r * r);
            self.body_mode_a1[m] = -2.0 * r * math::cos_f32(math::TWO_PI * freqs[m] / sr);
            self.body_mode_a2[m] = r * r;
        }
    }

    fn reconfigure_body(&mut self) {
        let ir = body_ir_by_profile_and_wood(self.profile.id, self.params.body_wood);
        self.body.set_body_wood(self.params.body_wood);
        self.body.set_base_modes(
            self.profile.body.mode_freq_hz[0],
            self.profile.body.mode_freq_hz[1],
            self.profile.body.mode_freq_hz[3],
        );
        self.body.configure(
            self.sample_rate,
            self.profile.id,
            ir,
            &self.profile.bridge,
            self.params.body_size,
            self.params.body_mix,
            self.params.body_air_resonance,
            self.params.body_brightness,
            self.params.stereo_width,
            self.params.mic_blend,
            self.params.room_mix,
            self.params.room_size,
        );
        self.update_body_mode_resonators();
        self.body_dirty = false;
        self.body_air_dirty = false;
        self.body_fast_dirty = false;
    }

    fn find_string_by_event(&self, event_id: u64) -> Option<usize> {
        if event_id == 0 {
            return None;
        }
        for (i, s) in self.strings.iter().enumerate() {
            if s.active_event_id == event_id {
                return Some(i);
            }
        }
        None
    }

    pub fn handle_event(&mut self, event: GuitarEvent) {
        match event {
            GuitarEvent::NoteOn {
                event_id,
                pitch_semitones,
                velocity,
                articulation,
                string,
                fret,
                pick_direction,
                harmonic_node,
            } => {
                let open = self.effective_open_midi();
                let max_fret = (24 - self.params.capo).max(1);
                let (s_idx, resolved_fret) = if let Some(s_num) = string {
                    if (1..=6).contains(&s_num) {
                        let idx = (s_num - 1) as usize;
                        let f = fret.unwrap_or_else(|| {
                            ((pitch_semitones - open[idx]) + 0.5) as i32
                        });
                        let clamped_f = f.clamp(0, max_fret);
                        self.allocator.record_fret(idx, clamped_f);
                        (idx, clamped_f)
                    } else if self.params.string_mode == 1 {
                        self.allocator.choose_poly_fallback(
                            pitch_semitones,
                            &open,
                            self.active_string_mask(),
                            max_fret,
                        )
                    } else {
                        self.allocator.choose(
                            pitch_semitones,
                            &open,
                            self.active_string_mask(),
                            max_fret,
                        )
                    }
                } else if self.params.string_mode == 1 {
                    self.allocator.choose_poly_fallback(
                        pitch_semitones,
                        &open,
                        self.active_string_mask(),
                        max_fret,
                    )
                } else {
                    self.allocator.choose(
                        pitch_semitones,
                        &open,
                        self.active_string_mask(),
                        max_fret,
                    )
                };

                let pick_pos = self.cc_pick_pos_override.unwrap_or(self.params.pick_position);
                let pluck = PluckParams {
                    event_id,
                    pitch_semitones,
                    fret: resolved_fret,
                    velocity,
                    articulation,
                    pick_direction,
                    pick_position: pick_pos,
                    pick_hardness: self.params.pick_hardness,
                    pick_noise: self.params.pick_noise,
                    finger_mix: self.params.finger_mix,
                    harmonic_node,
                    tuning_drift_cents: self.params.tuning_drift,
                    string_material: self.params.string_material,
                };
                self.strings[s_idx].trigger(
                    &pluck,
                    &self.profile.strings[s_idx],
                    &self.profile.excitation,
                    &mut self.rng,
                );
            }
            GuitarEvent::NoteOff {
                event_id,
                release_velocity,
            } => {
                if let Some(idx) = self.find_string_by_event(event_id) {
                    self.strings[idx].release(release_velocity, self.cc_let_ring);
                }
            }
            GuitarEvent::PitchBend {
                event_id,
                semitones,
            } => {
                if let Some(idx) = self.find_string_by_event(event_id) {
                    self.strings[idx].set_bend(semitones);
                }
            }
            GuitarEvent::Pressure { event_id, value } => {
                if let Some(idx) = self.find_string_by_event(event_id) {
                    self.strings[idx].set_pressure(value);
                }
            }
            GuitarEvent::Timbre { event_id: _, value } => {
                // Map timbre 0..1 into pick position 0.05..0.50 for subsequent plucks
                self.cc_pick_pos_override = Some(0.05 + clamp(value, 0.0, 1.0) * 0.45);
            }
            GuitarEvent::Brightness { event_id, value } => {
                if let Some(idx) = self.find_string_by_event(event_id) {
                    self.strings[idx].set_brightness(value);
                }
            }
            GuitarEvent::Vibrato {
                event_id,
                depth_norm,
            } => {
                if let Some(idx) = self.find_string_by_event(event_id) {
                    self.strings[idx].set_vibrato(depth_norm);
                }
            }
            GuitarEvent::ControllerPalmMute(v) => {
                self.cc_palm_mute = clamp(v, 0.0, 1.0);
            }
            GuitarEvent::ControllerLetRing(v) => {
                self.cc_let_ring = clamp(v, 0.0, 1.0);
            }
            GuitarEvent::ControllerDamper(v) => {
                let c = clamp(v, 0.0, 1.0);
                if c >= 0.5 && self.cc_damper_prev < 0.5 {
                    for s in &mut self.strings {
                        s.trigger_hard_mute(0.012, 0.0010);
                    }
                }
                self.cc_damper_prev = c;
            }
            GuitarEvent::ControllerPickPosition(v) => {
                self.cc_pick_pos_override = Some(0.05 + clamp(v, 0.0, 1.0) * 0.45);
            }
        }
    }

    pub fn process_block(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        if self.body_dirty {
            self.reconfigure_body();
        } else {
            if self.body_air_dirty {
                self.body.update_air_filter(self.params.body_size, self.params.body_air_resonance);
                self.update_body_mode_resonators();
                self.body_air_dirty = false;
            }
            if self.body_fast_dirty {
                self.body.set_fast_params(
                    self.params.body_mix,
                    self.params.body_brightness,
                    self.params.stereo_width,
                    self.params.mic_blend,
                    self.params.room_mix,
                );
                self.body_fast_dirty = false;
            }
        }
        let frames = out_l.len().min(out_r.len());
        let is_mahogany = self.params.body_wood == BodyWood::Mahogany;
        let body_modes_hz = self.effective_body_modes_hz();
        let gp = GlobalStringParams {
            string_damping: self.params.string_damping,
            inharmonicity: self.params.inharmonicity,
            palm_mute_depth: self.params.palm_mute_depth,
            pitch_glide: self.params.pitch_glide,
            fret_buzz: self.params.fret_buzz,
            squeak_level: self.params.squeak_level,
            polarization_coupling: self.params.polarization_coupling,
            vibrato_rate_hz: self.params.vibrato_rate,
            vibrato_depth_cents: self.params.vibrato_depth,
            cc_palm_mute: self.cc_palm_mute,
            cc_let_ring: self.cc_let_ring,
            body_modes_hz,
            string_material: self.params.string_material,
        };
        let wood_symp_mul = if is_mahogany { 0.84 } else { 1.0 };
        let wood_fb_mul = if is_mahogany { 0.88 } else { 1.0 };
        let symp_gain = self.profile.bridge.sympathetic_return * self.params.sympathetic_level * wood_symp_mul;
        let body_fb_gain = self.profile.bridge.sympathetic_return
            * (0.45 + 0.55 * self.params.body_air_resonance)
            * 0.90
            * wood_fb_mul;
        let symp_lp_a = self.symp_lp_a;
        let symp_hp_a = self.symp_hp_a;
        let sc_hp_a = self.sc_hp_a;
        let target_gain = self.params.master_gain;
        let gain_alpha = self.gain_alpha;
        // Ultra-clean true-RMS optical acoustic leveler (28 ms RMS integration -> ZERO bass-cycle ripple,
        // ZERO intermodulation sizzle; smooth 18 ms attack / 220 ms release preserves pristine acoustic clarity).
        let rms_alpha = self.rms_alpha;
        let gain_att = self.gain_att;
        let gain_rel = self.gain_rel;
        let peak_att = self.peak_att;
        let peak_rel = self.peak_rel;
        // RMS threshold = 0.095 (-20.4 dBFS RMS -> gentle musical optical glue for DAW-ready loudness)
        const RMS_THRESH_SQ: f32 = 0.095 * 0.095;
        // Transparent peak-limiter knee (instant peak capture + single-stage 0.085 ms smooth attack /
        // 180 ms slow release -> zero transient soft_ceil clipping AND zero bass-cycle IM buzz!)
        const PEAK_THRESH: f32 = 0.60;
        // Wide smooth C1-continuous emergency safety ceiling (never engages on normal or ff acoustic playing)
        const SOFT_KNEE_T: f32 = 0.82;
        const SOFT_KNEE_CEIL: f32 = 0.96;
        const SOFT_KNEE_SPAN: f32 = SOFT_KNEE_CEIL - SOFT_KNEE_T;

        #[inline]
        fn soft_ceil(x: f32) -> f32 {
            let ax = abs_f32(x);
            if ax <= SOFT_KNEE_T {
                x
            } else {
                // C1-continuous emergency safety ceiling (never engages under normal acoustic playing)
                let mag = SOFT_KNEE_T + SOFT_KNEE_SPAN * tanh_f32((ax - SOFT_KNEE_T) / SOFT_KNEE_SPAN);
                if x < 0.0 { -mag } else { mag }
            }
        }

        // Per-string physical spatial bias along bridge saddle:
        // String 1 (index 0, treble E4) -> +1.0 (12F/treble mic R), String 6 (index 5, bass E2) -> -1.0 (soundhole mic L)
        const STRING_PAN: [f32; STRING_COUNT] = [1.0, 0.6, 0.2, -0.2, -0.6, -1.0];

        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let vib_inc = if gp.vibrato_depth_cents > 0.0 {
            TWO_PI * gp.vibrato_rate_hz / self.sample_rate
        } else {
            0.0
        };
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let vib_scale = gp.vibrato_depth_cents * 0.01;

        for i in 0..frames {
            let mut bridge_sum = 0.0f32;
            let mut bridge_x_sum = 0.0f32;
            let mut bridge_tilt = 0.0f32;
            let mut tap_sum = 0.0f32;
            let total_lp = self.last_bridge_bus;

            // Bidirectional low-frequency Helmholtz A0, top-plate T(1,1) & back-plate B1 bridge-body resonators:
            // Negative reactive return acts as passive mechanical loading at exact mode resonance (zero runaway)
            // while feeding back phase-shifted wooden cavity/top/back bloom & cross-string sympathy.
            let raw_in = self.last_bridge_raw;
            let mut y_modes = [0.0f32; 3];
            for m in 0..3 {
                let ym = sanitize(
                    self.body_mode_g[m] * (raw_in - self.body_mode_x2[m])
                        - self.body_mode_a1[m] * self.body_mode_y1[m]
                        - self.body_mode_a2[m] * self.body_mode_y2[m],
                );
                self.body_mode_x2[m] = self.body_mode_x1[m];
                self.body_mode_x1[m] = raw_in;
                self.body_mode_y2[m] = self.body_mode_y1[m];
                self.body_mode_y1[m] = ym;
                y_modes[m] = ym;
            }

            let body_mode_fb = clamp(
                -(y_modes[0] * 0.48 + y_modes[1] * 0.36 + y_modes[2] * 0.16) * body_fb_gain,
                -0.045,
                0.045,
            );

            // Batched 6-string vibrato LFO using WASM `simd128` branchless `sin_f32x4`
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            let vib_semi = {
                let (p0, e0) = self.strings[0].step_vibrato_phase(vib_inc);
                let (p1, e1) = self.strings[1].step_vibrato_phase(vib_inc);
                let (p2, e2) = self.strings[2].step_vibrato_phase(vib_inc);
                let (p3, e3) = self.strings[3].step_vibrato_phase(vib_inc);
                let (p4, e4) = self.strings[4].step_vibrato_phase(vib_inc);
                let (p5, e5) = self.strings[5].step_vibrato_phase(vib_inc);
                if (e0 + e1 + e2 + e3 + e4 + e5) > 0.0 {
                    let vs = f32x4_splat(vib_scale);
                    let v03 = f32x4_mul(
                        f32x4_mul(sin_f32x4(f32x4(p0, p1, p2, p3)), f32x4(e0, e1, e2, e3)),
                        vs,
                    );
                    let v45 = if (e4 + e5) > 0.0 {
                        f32x4_mul(
                            f32x4_mul(sin_f32x4(f32x4(p4, p5, 0.0, 0.0)), f32x4(e4, e5, 0.0, 0.0)),
                            vs,
                        )
                    } else {
                        f32x4_splat(0.0)
                    };
                    [
                        f32x4_extract_lane::<0>(v03),
                        f32x4_extract_lane::<1>(v03),
                        f32x4_extract_lane::<2>(v03),
                        f32x4_extract_lane::<3>(v03),
                        f32x4_extract_lane::<0>(v45),
                        f32x4_extract_lane::<1>(v45),
                    ]
                } else {
                    [0.0f32; STRING_COUNT]
                }
            };

            for s in 0..STRING_COUNT {
                // True cross-string wooden bridge coupling + bidirectional A0/T(1,1)/B1 body-mode reaction
                let symp_drive = (total_lp - self.last_string_lp[s]) * symp_gain
                    + body_mode_fb * self.profile.strings[s].bridge_admittance;
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                let (bf, bx, tap) = self.strings[s].process_sample_with_vib(
                    symp_drive,
                    vib_semi[s],
                    &self.profile.strings[s],
                    &self.profile.excitation,
                    &gp,
                    &mut self.rng,
                );
                #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                let (bf, bx, tap) = self.strings[s].process_sample(
                    symp_drive,
                    &self.profile.strings[s],
                    &self.profile.excitation,
                    &gp,
                    &mut self.rng,
                );
                self.last_string_lp[s] =
                    sanitize((1.0 - symp_lp_a) * bf + symp_lp_a * self.last_string_lp[s]);
                bridge_sum += bf;
                bridge_x_sum += bx;
                bridge_tilt += bf * STRING_PAN[s];
                tap_sum += tap;
            }
            self.last_bridge_raw = sanitize(bridge_sum);
            // Band-limited (65 Hz HPF .. 1750 Hz LPF) wooden bridge bus for musical harmonic sympathy
            let raw_symp_bus = self.last_string_lp[0]
                + self.last_string_lp[1]
                + self.last_string_lp[2]
                + self.last_string_lp[3]
                + self.last_string_lp[4]
                + self.last_string_lp[5];
            self.symp_hp_state = sanitize((1.0 - symp_hp_a) * raw_symp_bus + symp_hp_a * self.symp_hp_state);
            self.last_bridge_bus = sanitize(raw_symp_bus - self.symp_hp_state);

            let (bl, br) = self.body.process_sample_full(bridge_sum, bridge_x_sum, bridge_tilt, tap_sum);
            self.gain_smooth += (target_gain - self.gain_smooth) * gain_alpha;

            // DAW-calibrated studio drive (matches standard VSTi loudness with ample linear headroom)
            let drive = self.gain_smooth * 0.84;
            let dl = sanitize(bl * drive);
            let dr = sanitize(br * drive);

            // 130 Hz sidechain HPF (68% HPF + 32% fullband) prevents low E2/A0 boom from pumping treble sparkle
            self.sc_hp_l = sanitize((1.0 - sc_hp_a) * dl + sc_hp_a * self.sc_hp_l);
            self.sc_hp_r = sanitize((1.0 - sc_hp_a) * dr + sc_hp_a * self.sc_hp_r);
            let scl = dl - 0.68 * self.sc_hp_l;
            let scr = dr - 0.68 * self.sc_hp_r;

            // Stereo-linked max-channel true-RMS energy integration (catches panned treble & bass peaks equally!)
            let inst_sq = (scl * scl).max(scr * scr);
            self.rms_sq_env = sanitize(self.rms_sq_env + (inst_sq - self.rms_sq_env) * rms_alpha);

            // Gentle optical gain curve computed smoothly in power domain (no sqrt/log needed)
            let target_comp_g = if self.rms_sq_env > RMS_THRESH_SQ {
                let ratio = self.rms_sq_env / RMS_THRESH_SQ;
                1.0 / (1.0 + 0.32 * (ratio - 1.0))
            } else {
                1.0
            };
            let target_comp_g = clamp(target_comp_g, 0.45, 1.0);
            let g_rate = if target_comp_g < self.comp_gain_smooth {
                gain_att
            } else {
                gain_rel
            };
            self.comp_gain_smooth += (target_comp_g - self.comp_gain_smooth) * g_rate;

            let makeup = self.comp_gain_smooth * 1.15;
            let ml = sanitize(dl * makeup);
            let mr = sanitize(dr * makeup);

            // Transparent peak-hold envelope + single-stage 0.12 ms attack / 180 ms slow-release leveler:
            // Eliminates 2-stage attack lag so ff 6-string strum transients NEVER slam into soft_ceil!
            let inst_pk = abs_f32(ml).max(abs_f32(mr));
            if inst_pk > self.peak_env {
                self.peak_env = inst_pk;
            } else {
                self.peak_env = sanitize(self.peak_env + (inst_pk - self.peak_env) * peak_rel);
            }
            let target_pk_g = if self.peak_env > PEAK_THRESH {
                clamp(PEAK_THRESH / self.peak_env, 0.35, 1.0)
            } else {
                1.0
            };
            let pg_rate = if target_pk_g < self.peak_gain_smooth { peak_att } else { peak_rel };
            self.peak_gain_smooth += (target_pk_g - self.peak_gain_smooth) * pg_rate;

            out_l[i] = soft_ceil(sanitize(ml * self.peak_gain_smooth));
            out_r[i] = soft_ceil(sanitize(mr * self.peak_gain_smooth));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generated_profiles::{
        PROFILE_NYLON_CLASSICAL, PROFILE_STEEL_BRIGHT_PICK, PROFILE_STEEL_FINGERSTYLE,
    };

    #[inline(never)]
    fn new_boxed_engine(profile: &'static GuitarProfile) -> Box<GuitarEngine> {
        let mut eng = Box::new(GuitarEngine::new_const(profile));
        eng.sync_open_pitches();
        eng.reconfigure_body();
        eng
    }

    fn render_single_note(
        profile: &'static GuitarProfile,
        pitch: f32,
        string: u8,
        vel: f32,
        art: Articulation,
        samples: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let mut eng = new_boxed_engine(profile);
        eng.prepare(48_000.0, 128);
        eng.handle_event(GuitarEvent::NoteOn {
            event_id: 1,
            pitch_semitones: pitch,
            velocity: vel,
            articulation: art,
            string: Some(string),
            fret: None,
            pick_direction: PickDirection::Down,
            harmonic_node: 0,
        });
        let mut l = vec![0.0f32; samples];
        let mut r = vec![0.0f32; samples];
        for chunk in (0..samples).step_by(128) {
            let end = (chunk + 128).min(samples);
            eng.process_block(&mut l[chunk..end], &mut r[chunk..end]);
        }
        (l, r)
    }

    #[test]
    fn test_determinism_bit_exact() {
        let (l1, r1) = render_single_note(&PROFILE_STEEL_DREADNOUGHT, 40.0, 6, 0.85, Articulation::Normal, 8192);
        let (l2, r2) = render_single_note(&PROFILE_STEEL_DREADNOUGHT, 40.0, 6, 0.85, Articulation::Normal, 8192);
        assert_eq!(l1, l2);
        assert_eq!(r1, r2);
    }

    #[test]
    fn test_all_strings_and_articulations_finite_and_bounded() {
        let open = [64.0f32, 59.0, 55.0, 50.0, 45.0, 40.0];
        let arts = [
            Articulation::Normal,
            Articulation::PalmMute,
            Articulation::Brush,
            Articulation::DeadNote,
            Articulation::Harmonic,
            Articulation::Vibrato,
            Articulation::Staccato,
            Articulation::Accent,
        ];
        for (i, &p) in open.iter().enumerate() {
            for &art in &arts {
                let (l, r) = render_single_note(&PROFILE_STEEL_DREADNOUGHT, p, (i + 1) as u8, 0.95, art, 4800);
                let mut peak = 0.0f32;
                for (&a, &b) in l.iter().zip(r.iter()) {
                    assert!(a.is_finite() && b.is_finite(), "non-finite sample on string {} {:?}", i + 1, art);
                    peak = peak.max(a.abs()).max(b.abs());
                }
                assert!(peak > 0.005, "silent output on string {} {:?}", i + 1, art);
                assert!(peak <= 0.99, "clipped output {} on string {} {:?}", peak, i + 1, art);
            }
        }
    }

    #[test]
    fn test_pitch_accuracy_across_neck() {
        // Verify fundamental frequency via autocorrelation on steady sustain window (100ms..250ms)
        let sr = 48_000.0f32;
        let test_cases = [(6u8, 40.0f32), (5, 45.0), (4, 50.0), (3, 55.0), (2, 59.0), (1, 64.0), (1, 76.0)];
        for (s, midi) in test_cases {
            let mut eng = new_boxed_engine(&PROFILE_STEEL_DREADNOUGHT);
            eng.prepare(sr, 128);
            eng.set_plain_parameter(GuitarParamId::TuningDrift, 0.0);
            eng.set_plain_parameter(GuitarParamId::PitchGlide, 0.0);
            eng.set_plain_parameter(GuitarParamId::BodyMix, 0.0); // Measure pure string pitch
            eng.handle_event(GuitarEvent::NoteOn {
                event_id: 1,
                pitch_semitones: midi,
                velocity: 0.7,
                articulation: Articulation::Normal,
                string: Some(s),
                fret: None,
                pick_direction: PickDirection::Down,
                harmonic_node: 0,
            });
            let n = 16_384;
            let mut l = vec![0.0f32; n];
            let mut r = vec![0.0f32; n];
            eng.process_block(&mut l, &mut r);

            let expected_hz = 440.0 * 2.0f32.powf((midi - 69.0) / 12.0);
            let expected_lag = sr / expected_hz;
            let lag_lo = (expected_lag * 0.92).floor() as usize;
            let lag_hi = (expected_lag * 1.08).ceil() as usize;

            let start = 6000;
            let win = 4096;
            let mut best_lag = lag_lo;
            let mut best_corr = f32::NEG_INFINITY;
            for lag in lag_lo..=lag_hi {
                let mut sum = 0.0f32;
                for i in 0..win {
                    sum += l[start + i] * l[start + i + lag];
                }
                if sum > best_corr {
                    best_corr = sum;
                    best_lag = lag;
                }
            }
            let measured_hz = sr / (best_lag as f32);
            let cents_err = 1200.0 * (measured_hz / expected_hz).log2().abs();
            assert!(
                cents_err < 12.0,
                "string {} midi {}: expected {:.2} Hz, got {:.2} Hz ({:.1} cents err)",
                s, midi, expected_hz, measured_hz, cents_err
            );
        }
    }

    #[test]
    fn test_velocity_brightness_monotonicity() {
        // Higher velocity must yield higher RMS and higher high-frequency spectral ratio
        let (l_soft, _) = render_single_note(&PROFILE_STEEL_DREADNOUGHT, 50.0, 4, 0.25, Articulation::Normal, 8192);
        let (l_loud, _) = render_single_note(&PROFILE_STEEL_DREADNOUGHT, 50.0, 4, 0.95, Articulation::Normal, 8192);
        let rms = |buf: &[f32]| (buf.iter().map(|x| x * x).sum::<f32>() / buf.len() as f32).sqrt();
        // High-frequency energy proxy via 1st difference (high-pass)
        let hf_ratio = |buf: &[f32]| {
            let diff_e: f32 = buf.windows(2).map(|w| (w[1] - w[0]).powi(2)).sum();
            let tot_e: f32 = buf.iter().map(|x| x * x).sum::<f32>().max(1e-12);
            diff_e / tot_e
        };
        let r_soft = rms(&l_soft);
        let r_loud = rms(&l_loud);
        let h_soft = hf_ratio(&l_soft);
        let h_loud = hf_ratio(&l_loud);
        assert!(r_loud > r_soft * 2.0, "rms loud={} soft={}", r_loud, r_soft);
        assert!(h_loud > h_soft, "hf_ratio loud={} soft={}", h_loud, h_soft);
    }

    #[test]
    fn test_damper_silences_quickly() {
        let mut eng = new_boxed_engine(&PROFILE_STEEL_DREADNOUGHT);
        eng.prepare(48_000.0, 128);
        eng.handle_event(GuitarEvent::NoteOn {
            event_id: 1,
            pitch_semitones: 45.0,
            velocity: 0.9,
            articulation: Articulation::Normal,
            string: Some(5),
            fret: Some(0),
            pick_direction: PickDirection::Down,
            harmonic_node: 0,
        });
        let mut l = vec![0.0f32; 4800];
        let mut r = vec![0.0f32; 4800];
        eng.process_block(&mut l, &mut r);
        eng.handle_event(GuitarEvent::ControllerDamper(1.0));
        // Allow 85.3 ms acoustic body IR + subtle close studio room decay (~260 ms total)
        let mut tail_l = vec![0.0f32; 12_480];
        let mut tail_r = vec![0.0f32; 12_480];
        eng.process_block(&mut tail_l, &mut tail_r);
        let end_rms = (tail_l[11_880..].iter().map(|x| x * x).sum::<f32>() / 600.0).sqrt();
        assert!(end_rms < 0.008, "damper tail too loud: {}", end_rms);
    }

    #[test]
    fn test_all_factory_profiles_load() {
        for p in [
            &PROFILE_STEEL_DREADNOUGHT,
            &PROFILE_STEEL_FINGERSTYLE,
            &PROFILE_STEEL_BRIGHT_PICK,
            &PROFILE_NYLON_CLASSICAL,
        ] {
            let (l, _) = render_single_note(p, 55.0, 3, 0.8, Articulation::Normal, 2048);
            let peak = l.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            assert!(peak > 0.01);
        }
    }

    #[test]
    fn test_block_size_invariance() {
        let run_chunked = |chunk: usize| -> (Vec<f32>, Vec<f32>) {
            let mut eng = new_boxed_engine(&PROFILE_STEEL_DREADNOUGHT);
            eng.prepare(48_000.0, 128);
            eng.reset(42);
            eng.handle_event(GuitarEvent::NoteOn {
                event_id: 1,
                pitch_semitones: 52.0,
                velocity: 0.82,
                articulation: Articulation::Normal,
                string: Some(4),
                fret: Some(2),
                pick_direction: PickDirection::Down,
                harmonic_node: 0,
            });
            let total = 2400;
            let mut l = vec![0.0f32; total];
            let mut r = vec![0.0f32; total];
            let mut pos = 0;
            while pos < total {
                let end = (pos + chunk).min(total);
                eng.process_block(&mut l[pos..end], &mut r[pos..end]);
                pos = end;
            }
            (l, r)
        };
        let (l1, r1) = run_chunked(1);
        let (l37, r37) = run_chunked(37);
        let (l128, r128) = run_chunked(128);
        assert_eq!(l1, l128, "block size 1 vs 128 left channel mismatch");
        assert_eq!(r1, r128, "block size 1 vs 128 right channel mismatch");
        assert_eq!(l37, l128, "block size 37 vs 128 left channel mismatch");
        assert_eq!(r37, r128, "block size 37 vs 128 right channel mismatch");
    }

    #[test]
    fn test_loud_six_string_strum_has_no_clipping_or_discontinuities() {
        let mut eng = new_boxed_engine(&PROFILE_STEEL_DREADNOUGHT);
        eng.prepare(48_000.0, 128);
        eng.reset(7);
        // Hard 6-string G major chord strum at velocity 1.0 with Accent
        let chord = [(6u8, 3i32), (5, 2), (4, 0), (3, 0), (2, 0), (1, 3)];
        let open = [64.0f32, 59.0, 55.0, 50.0, 45.0, 40.0];
        let mut l = vec![0.0f32; 9600];
        let mut r = vec![0.0f32; 9600];
        let mut pos = 0usize;
        for (idx, &(s, f)) in chord.iter().enumerate() {
            let target = idx * 240; // 5 ms strum spread
            if target > pos {
                eng.process_block(&mut l[pos..target], &mut r[pos..target]);
                pos = target;
            }
            eng.handle_event(GuitarEvent::NoteOn {
                event_id: (idx + 1) as u64,
                pitch_semitones: open[(s - 1) as usize] + f as f32,
                velocity: 1.0,
                articulation: Articulation::Accent,
                string: Some(s),
                fret: Some(f),
                pick_direction: PickDirection::Down,
                harmonic_node: 0,
            });
        }
        eng.process_block(&mut l[pos..], &mut r[pos..]);
        let mut peak = 0.0f32;
        let mut max_step = 0.0f32;
        for i in 1..l.len() {
            peak = peak.max(l[i].abs()).max(r[i].abs());
            max_step = max_step.max((l[i] - l[i - 1]).abs()).max((r[i] - r[i - 1]).abs());
        }
        assert!(peak < 0.94, "loud 6-string strum clipped: peak={}", peak);
        assert!(
            max_step < 0.35,
            "loud 6-string strum had waveform discontinuity glitch: max_step={}",
            max_step
        );
    }

    #[test]
    fn test_repluck_noteoff_and_sympathetic_zero_chatter() {
        let mut eng = new_boxed_engine(&PROFILE_STEEL_DREADNOUGHT);
        eng.prepare(48_000.0, 128);
        eng.reset(99);
        let mut l = vec![0.0f32; 14_400];
        let mut r = vec![0.0f32; 14_400];

        // Pluck strings 5 & 4 (leaving strings 6, 3, 2, 1 inactive -> tests sympathetic zero-chatter)
        eng.handle_event(GuitarEvent::NoteOn {
            event_id: 1,
            pitch_semitones: 45.0,
            velocity: 0.85,
            articulation: Articulation::Normal,
            string: Some(5),
            fret: Some(0),
            pick_direction: PickDirection::Down,
            harmonic_node: 0,
        });
        eng.handle_event(GuitarEvent::NoteOn {
            event_id: 2,
            pitch_semitones: 52.0,
            velocity: 0.82,
            articulation: Articulation::Normal,
            string: Some(4),
            fret: Some(2),
            pick_direction: PickDirection::Down,
            harmonic_node: 0,
        });
        eng.process_block(&mut l[0..4800], &mut r[0..4800]);

        // Same-fret re-pluck on string 5 + NoteOff on string 4 (tests both step-click & delay_y jump fixes)
        eng.handle_event(GuitarEvent::NoteOn {
            event_id: 3,
            pitch_semitones: 45.0,
            velocity: 0.85,
            articulation: Articulation::Normal,
            string: Some(5),
            fret: Some(0),
            pick_direction: PickDirection::Down,
            harmonic_node: 0,
        });
        eng.handle_event(GuitarEvent::NoteOff {
            event_id: 2,
            release_velocity: 0.5,
        });
        eng.process_block(&mut l[4800..9600], &mut r[4800..9600]);

        // Fret change on string 5 (A2 -> C3)
        eng.handle_event(GuitarEvent::NoteOn {
            event_id: 4,
            pitch_semitones: 48.0,
            velocity: 0.85,
            articulation: Articulation::Normal,
            string: Some(5),
            fret: Some(3),
            pick_direction: PickDirection::Down,
            harmonic_node: 0,
        });
        eng.process_block(&mut l[9600..14_400], &mut r[9600..14_400]);

        let mut max_d3 = 0.0f32;
        for i in 3..l.len() {
            let d3l = (l[i] - 3.0 * l[i - 1] + 3.0 * l[i - 2] - l[i - 3]).abs();
            let d3r = (r[i] - 3.0 * r[i - 1] + 3.0 * r[i - 2] - r[i - 3]).abs();
            max_d3 = max_d3.max(d3l).max(d3r);
        }
        assert!(
            max_d3 < 0.025,
            "detected micro-click or sympathetic chatter: max|d3|={}",
            max_d3
        );
    }

    #[test]
    fn test_vibrato_toggle_and_sympathetic_isolation_zero_buzz() {
        let mut eng = new_boxed_engine(&PROFILE_STEEL_FINGERSTYLE);
        eng.prepare(48_000.0, 128);
        eng.reset(123);
        eng.set_plain_parameter(GuitarParamId::FingerMix, 0.50);
        eng.set_plain_parameter(GuitarParamId::SympatheticLevel, 0.52);
        eng.set_plain_parameter(GuitarParamId::VibratoRate, 5.1);
        eng.set_plain_parameter(GuitarParamId::VibratoDepth, 16.0);

        let mut l = vec![0.0f32; 24_000];
        let mut r = vec![0.0f32; 24_000];

        // Trigger A4 on string 1 (fret 5) and toggle vibrato ON at 130 ms and OFF at 350 ms
        eng.handle_event(GuitarEvent::NoteOn {
            event_id: 1,
            pitch_semitones: 69.0,
            velocity: 0.78,
            articulation: Articulation::Normal,
            string: Some(1),
            fret: Some(5),
            pick_direction: PickDirection::Down,
            harmonic_node: 0,
        });
        eng.process_block(&mut l[0..6240], &mut r[0..6240]);

        eng.handle_event(GuitarEvent::Vibrato {
            event_id: 1,
            depth_norm: 0.45,
        });
        eng.process_block(&mut l[6240..16_800], &mut r[6240..16_800]);

        eng.handle_event(GuitarEvent::Vibrato {
            event_id: 1,
            depth_norm: 0.0,
        });
        eng.process_block(&mut l[16_800..24_000], &mut r[16_800..24_000]);

        // Verify ZERO broadband click around vibrato ON (6240) and vibrato OFF (16800)
        // by comparing max|d3| right at each toggle against the steady sustain immediately before it!
        for &center in &[6240usize, 16_800usize] {
            let mut pre_d3 = 0.0f32;
            for i in (center - 512)..(center - 64) {
                let d3l = (l[i] - 3.0 * l[i - 1] + 3.0 * l[i - 2] - l[i - 3]).abs();
                let d3r = (r[i] - 3.0 * r[i - 1] + 3.0 * r[i - 2] - r[i - 3]).abs();
                pre_d3 = pre_d3.max(d3l).max(d3r);
            }
            let mut at_d3 = 0.0f32;
            for i in (center - 16)..(center + 256) {
                let d3l = (l[i] - 3.0 * l[i - 1] + 3.0 * l[i - 2] - l[i - 3]).abs();
                let d3r = (r[i] - 3.0 * r[i - 1] + 3.0 * r[i - 2] - r[i - 3]).abs();
                at_d3 = at_d3.max(d3l).max(d3r);
            }
            assert!(
                at_d3 < 0.012 && at_d3 <= pre_d3 * 1.45 + 1e-4,
                "detected vibrato toggle discontinuity at {}: pre_d3={} at_d3={}",
                center,
                pre_d3,
                at_d3
            );
        }
    }

    #[test]
    fn test_pull_off_keeps_fundamental_and_clean_rest_tail() {
        let mut eng = new_boxed_engine(&PROFILE_STEEL_FINGERSTYLE);
        eng.prepare(48_000.0, 128);
        eng.reset(77);
        eng.set_plain_parameter(GuitarParamId::FingerMix, 0.44);
        eng.set_plain_parameter(GuitarParamId::PickPosition, 0.19);
        eng.set_plain_parameter(GuitarParamId::SympatheticLevel, 0.14);

        let mut l = vec![0.0f32; 48_000];
        let mut r = vec![0.0f32; 48_000];

        // Pluck E5 (MIDI 76) on string 1 fret 12 for 220 ms, then Pull-off to D5 (MIDI 74, fret 10) for 220 ms, then NoteOff
        eng.handle_event(GuitarEvent::NoteOn {
            event_id: 1,
            pitch_semitones: 76.0,
            velocity: 0.78,
            articulation: Articulation::Normal,
            string: Some(1),
            fret: Some(12),
            pick_direction: PickDirection::Down,
            harmonic_node: 0,
        });
        eng.process_block(&mut l[0..10_560], &mut r[0..10_560]);

        eng.handle_event(GuitarEvent::NoteOn {
            event_id: 2,
            pitch_semitones: 74.0,
            velocity: 0.75,
            articulation: Articulation::Pull,
            string: Some(1),
            fret: Some(10),
            pick_direction: PickDirection::Auto,
            harmonic_node: 0,
        });
        eng.process_block(&mut l[10_560..21_120], &mut r[10_560..21_120]);

        eng.handle_event(GuitarEvent::NoteOff {
            event_id: 2,
            release_velocity: 0.4,
        });
        eng.process_block(&mut l[21_120..48_000], &mut r[21_120..48_000]);

        // Measure fundamental (587.33 Hz) vs 2nd harmonic (1174.66 Hz) during Pull-off sustain (12000..19000)
        let goertzel_mag = |freq_hz: f32, start: usize, end: usize| -> f32 {
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            let w = crate::math::TWO_PI * freq_hz / 48_000.0;
            for i in start..end {
                let x = 0.5 * (l[i] + r[i]);
                let ph = w * ((i - start) as f32);
                re += x * crate::math::cos_f32(ph);
                im += x * crate::math::sin_f32(ph);
            }
            (re * re + im * im).sqrt() / ((end - start) as f32)
        };
        let h1 = goertzel_mag(587.33, 12_000, 19_000);
        let h2 = goertzel_mag(1174.66, 12_000, 19_000);
        assert!(
            h1 > h2 * 1.2,
            "Pull-off suffered fundamental cancellation / octave squeal: h1={} h2={}",
            h1,
            h2
        );

        // Verify clean rest tail 300ms after NoteOff (no loud lingering open-string ghost drone!)
        let mut tail_sq = 0.0f32;
        for i in 35_520..48_000 {
            let m = 0.5 * (l[i] + r[i]);
            tail_sq += m * m;
        }
        let tail_rms = (tail_sq / (48_000 - 35_520) as f32).sqrt();
        assert!(
            tail_rms < 1.5e-4,
            "Rest tail still has lingering sympathetic ghost drone: tail_rms={}",
            tail_rms
        );
    }

    #[test]
    fn test_high_fret_melody_sustain_has_no_harmonic_swell_explosion() {
        // Regression test for polarization coupling spinning too fast on high fretted notes (D5/E5),
        // which previously caused a deep -30 dB phase null at ~250 ms followed by a +10..+22 dB
        // metallic H2/H3 swell right at the end of held melody phrases!
        let mut eng = new_boxed_engine(&PROFILE_STEEL_FINGERSTYLE);
        eng.prepare(48_000.0, 128);
        eng.reset(777);
        eng.set_plain_parameter(GuitarParamId::FingerMix, 0.45);
        eng.set_plain_parameter(GuitarParamId::PolarizationCoupling, 0.45);
        eng.set_plain_parameter(GuitarParamId::VibratoRate, 5.1);
        eng.set_plain_parameter(GuitarParamId::VibratoDepth, 15.0);

        // Pluck E5 (MIDI 76, string 1 fret 12) and hold for 520 ms with vibrato starting at 130 ms
        eng.handle_event(GuitarEvent::NoteOn {
            event_id: 10,
            pitch_semitones: 76.0,
            velocity: 0.88,
            articulation: Articulation::Normal,
            string: Some(1),
            fret: Some(12),
            pick_direction: PickDirection::Down,
            harmonic_node: 0,
        });
        let total = 25_000usize; // ~520 ms
        let mut l = vec![0.0f32; total];
        let mut r = vec![0.0f32; total];
        eng.process_block(&mut l[0..6240], &mut r[0..6240]);
        eng.handle_event(GuitarEvent::Vibrato {
            event_id: 10,
            depth_norm: 0.42,
        });
        eng.process_block(&mut l[6240..19_200], &mut r[6240..19_200]);
        eng.handle_event(GuitarEvent::Vibrato {
            event_id: 10,
            depth_norm: 0.0,
        });
        eng.process_block(&mut l[19_200..total], &mut r[19_200..total]);

        // Measure 25 ms RMS windows from 75 ms to 500 ms and ensure smooth natural decay (no > +1.5 dB swells!)
        let win = 1200usize; // 25 ms
        let mut prev_db = 0.0f32;
        let mut min_db_so_far = 0.0f32;
        for step_idx in 3..20 {
            let start = step_idx * win;
            let mut sq = 0.0f32;
            for i in start..(start + win) {
                let m = 0.5 * (l[i] + r[i]);
                sq += m * m;
            }
            let rms = (sq / win as f32).sqrt().max(1e-9);
            let db = 20.0 * rms.log10();
            if step_idx == 3 {
                prev_db = db;
                min_db_so_far = db;
            } else {
                let rise_from_min = db - min_db_so_far;
                assert!(
                    rise_from_min < 1.5,
                    "Detected abnormal sustain swell on high fretted E5 at {} ms: min_db={:.2}, cur_db={:.2} (+{:.2} dB, prev={:.2})",
                    step_idx * 25,
                    min_db_so_far,
                    db,
                    rise_from_min,
                    prev_db
                );
                if db < min_db_so_far {
                    min_db_so_far = db;
                }
                prev_db = db;
            }
        }
    }

    #[test]
    fn test_package_a_fret_buzz_and_per_string_stereo() {
        // 1. High fret_buzz on a hard low-E attack produces measurable smooth HF buzz difference vs fret_buzz=0
        let render_buzz = |buzz: f32| -> Vec<f32> {
            let mut eng = new_boxed_engine(&PROFILE_STEEL_DREADNOUGHT);
            eng.prepare(48_000.0, 128);
            eng.reset(55);
            eng.set_plain_parameter(GuitarParamId::FretBuzz, buzz);
            eng.handle_event(GuitarEvent::NoteOn {
                event_id: 1,
                pitch_semitones: 40.0,
                velocity: 1.0,
                articulation: Articulation::Accent,
                string: Some(6),
                fret: Some(0),
                pick_direction: PickDirection::Down,
                harmonic_node: 0,
            });
            let mut l = vec![0.0f32; 4800];
            let mut r = vec![0.0f32; 4800];
            eng.process_block(&mut l, &mut r);
            l
        };
        let b0 = render_buzz(0.0);
        let b1 = render_buzz(0.95);
        let diff_rms = (b0.iter().zip(b1.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / b0.len() as f32).sqrt();
        assert!(diff_rms > 1e-4, "fret_buzz=0.95 had no audible effect: diff_rms={}", diff_rms);

        // 1b. Normal nylon fingerstyle thumb pluck (vel=0.80, fret_buzz=0.08) must stay 100% buzz-free!
        let render_nylon_thumb = |buzz: f32| -> Vec<f32> {
            let mut eng = new_boxed_engine(&PROFILE_NYLON_CLASSICAL);
            eng.prepare(48_000.0, 128);
            eng.reset(56);
            eng.set_plain_parameter(GuitarParamId::FingerMix, 0.92);
            eng.set_plain_parameter(GuitarParamId::FretBuzz, buzz);
            eng.handle_event(GuitarEvent::NoteOn {
                event_id: 1,
                pitch_semitones: 41.0, // F2
                velocity: 0.80,
                articulation: Articulation::LetRing,
                string: Some(6),
                fret: Some(1),
                pick_direction: PickDirection::Thumb,
                harmonic_node: 0,
            });
            let mut l = vec![0.0f32; 9600];
            let mut r = vec![0.0f32; 9600];
            eng.process_block(&mut l, &mut r);
            l
        };
        let nb0 = render_nylon_thumb(0.0);
        let nb1 = render_nylon_thumb(0.08);
        let n_diff = (nb0.iter().zip(nb1.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / nb0.len() as f32).sqrt();
        assert!(n_diff < 1e-6, "normal nylon thumb pluck triggered unwanted fret buzz: diff={}", n_diff);

        // 2. Per-string stereo bias: string 6 (bass) leans slightly more L than string 1 (treble)
        let pan_ratio = |string: u8, pitch: f32| -> f32 {
            let mut eng = new_boxed_engine(&PROFILE_STEEL_DREADNOUGHT);
            eng.prepare(48_000.0, 128);
            eng.reset(11);
            eng.set_plain_parameter(GuitarParamId::StereoWidth, 0.85);
            eng.set_plain_parameter(GuitarParamId::BodyMix, 0.0); // Isolate direct saddle spatial bias cleanly
            eng.handle_event(GuitarEvent::NoteOn {
                event_id: 1,
                pitch_semitones: pitch,
                velocity: 0.8,
                articulation: Articulation::Normal,
                string: Some(string),
                fret: Some(0),
                pick_direction: PickDirection::Down,
                harmonic_node: 0,
            });
            let mut l = vec![0.0f32; 4800];
            let mut r = vec![0.0f32; 4800];
            eng.process_block(&mut l, &mut r);
            let el: f32 = l.iter().map(|x| x * x).sum();
            let er: f32 = r.iter().map(|x| x * x).sum();
            (er - el) / (er + el + 1e-12)
        };
        let pan_s6 = pan_ratio(6, 40.0);
        let pan_s1 = pan_ratio(1, 64.0);
        assert!(
            pan_s1 > pan_s6 + 0.10,
            "expected string 1 to pan right of string 6: s1={:.3}, s6={:.3}",
            pan_s1,
            pan_s6
        );
    }

    #[test]
    fn test_package_b_harmonics_nodes_and_release_velocity() {
        // Verify expanded harmonic nodes (12F, 7F, 5F, 4F/9F) all sound cleanly and stay bounded
        for &node in &[12i32, 7, 5, 4, 9, 3] {
            let mut eng = new_boxed_engine(&PROFILE_STEEL_DREADNOUGHT);
            eng.prepare(48_000.0, 128);
            eng.handle_event(GuitarEvent::NoteOn {
                event_id: 1,
                pitch_semitones: 50.0,
                velocity: 0.8,
                articulation: Articulation::Harmonic,
                string: Some(4),
                fret: Some(node),
                pick_direction: PickDirection::Finger,
                harmonic_node: node,
            });
            let mut l = vec![0.0f32; 4800];
            let mut r = vec![0.0f32; 4800];
            eng.process_block(&mut l, &mut r);
            let peak = l.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            assert!(peak > 0.01 && peak < 0.95, "harmonic node {} peak={}", node, peak);
        }

        // Fast release_velocity damps quicker than gentle release_velocity
        let release_tail_rms = |rvel: f32| -> f32 {
            let mut eng = new_boxed_engine(&PROFILE_STEEL_DREADNOUGHT);
            eng.prepare(48_000.0, 128);
            eng.reset(88);
            eng.set_plain_parameter(GuitarParamId::RoomMix, 0.0);
            eng.set_plain_parameter(GuitarParamId::BodyMix, 0.0);
            eng.handle_event(GuitarEvent::NoteOn {
                event_id: 1,
                pitch_semitones: 48.0,
                velocity: 0.85,
                articulation: Articulation::Normal,
                string: Some(5),
                fret: Some(3),
                pick_direction: PickDirection::Down,
                harmonic_node: 0,
            });
            let mut l = vec![0.0f32; 4800];
            let mut r = vec![0.0f32; 4800];
            eng.process_block(&mut l, &mut r);
            eng.handle_event(GuitarEvent::NoteOff {
                event_id: 1,
                release_velocity: rvel,
            });
            let mut tail_l = vec![0.0f32; 4800];
            let mut tail_r = vec![0.0f32; 4800];
            eng.process_block(&mut tail_l, &mut tail_r);
            (tail_l[1800..3600].iter().map(|x| x * x).sum::<f32>() / 1800.0).sqrt()
        };
        let fast_rms = release_tail_rms(0.95);
        let soft_rms = release_tail_rms(0.15);
        assert!(
            fast_rms < soft_rms * 0.75,
            "expected brisk release to damp faster: fast={} soft={}",
            fast_rms,
            soft_rms
        );
    }

    #[test]
    fn test_package_c_room_mix_and_nylon_warmth() {
        // 1. room_mix = 0.0 has much quieter late tail (>150ms after damper) than room_mix = 0.9
        let room_tail_rms = |room_mix: f32, room_size: f32| -> f32 {
            let mut eng = new_boxed_engine(&PROFILE_STEEL_DREADNOUGHT);
            eng.prepare(48_000.0, 128);
            eng.reset(19);
            eng.set_plain_parameter(GuitarParamId::RoomMix, room_mix);
            eng.set_plain_parameter(GuitarParamId::RoomSize, room_size);
            eng.handle_event(GuitarEvent::NoteOn {
                event_id: 1,
                pitch_semitones: 55.0,
                velocity: 0.9,
                articulation: Articulation::Normal,
                string: Some(3),
                fret: Some(0),
                pick_direction: PickDirection::Down,
                harmonic_node: 0,
            });
            let mut l = vec![0.0f32; 4800];
            let mut r = vec![0.0f32; 4800];
            eng.process_block(&mut l, &mut r);
            eng.handle_event(GuitarEvent::ControllerDamper(1.0));
            let mut tail_l = vec![0.0f32; 19_200];
            let mut tail_r = vec![0.0f32; 19_200];
            eng.process_block(&mut tail_l, &mut tail_r);
            (tail_l[9600..16_000].iter().map(|x| x * x).sum::<f32>() / 6400.0).sqrt()
        };
        let dry_rms = room_tail_rms(0.0, 0.45);
        let wet_rms = room_tail_rms(0.9, 0.85);
        assert!(wet_rms > dry_rms * 8.0 + 1e-4, "room_mix had insufficient effect: dry={} wet={}", dry_rms, wet_rms);

        // 2. Nylon classical guitar is warmer (lower HF/total ratio) than bright pick steel guitar
        let hf_ratio = |prof: &'static GuitarProfile, finger: f32| -> f32 {
            let mut eng = new_boxed_engine(prof);
            eng.prepare(48_000.0, 128);
            eng.reset(31);
            eng.set_plain_parameter(GuitarParamId::FingerMix, finger);
            eng.handle_event(GuitarEvent::NoteOn {
                event_id: 1,
                pitch_semitones: 64.0,
                velocity: 0.82,
                articulation: Articulation::Normal,
                string: Some(1),
                fret: Some(0),
                pick_direction: PickDirection::Down,
                harmonic_node: 0,
            });
            let mut l = vec![0.0f32; 8192];
            let mut r = vec![0.0f32; 8192];
            eng.process_block(&mut l, &mut r);
            let diff_e: f32 = l.windows(2).map(|w| (w[1] - w[0]).powi(2)).sum();
            let tot_e: f32 = l.iter().map(|x| x * x).sum::<f32>().max(1e-12);
            diff_e / tot_e
        };
        let nylon_hf = hf_ratio(&PROFILE_NYLON_CLASSICAL, 0.92);
        let bright_hf = hf_ratio(&PROFILE_STEEL_BRIGHT_PICK, 0.0);
        assert!(
            nylon_hf < bright_hf * 0.75,
            "expected nylon classical to be warmer than bright steel: nylon={} bright={}",
            nylon_hf,
            bright_hf
        );
    }

    #[test]
    fn test_package_d_multi_sample_rate_and_poly_fallback() {
        // 1. Pitch accuracy & stability across 44.1 kHz, 48 kHz, and 96 kHz
        for &sr in &[44_100.0f32, 48_000.0f32, 96_000.0f32] {
            let mut eng = new_boxed_engine(&PROFILE_STEEL_DREADNOUGHT);
            eng.prepare(sr, 128);
            eng.set_plain_parameter(GuitarParamId::TuningDrift, 0.0);
            eng.set_plain_parameter(GuitarParamId::PitchGlide, 0.0);
            eng.set_plain_parameter(GuitarParamId::BodySize, 0.42); // exercises windowed-sinc IR resampling
            eng.handle_event(GuitarEvent::NoteOn {
                event_id: 1,
                pitch_semitones: 57.0, // A3 = 220 Hz
                velocity: 0.82,
                articulation: Articulation::Normal,
                string: Some(3),
                fret: Some(2),
                pick_direction: PickDirection::Down,
                harmonic_node: 0,
            });
            let n = (sr * 0.35) as usize;
            let mut l = vec![0.0f32; n];
            let mut r = vec![0.0f32; n];
            eng.process_block(&mut l, &mut r);
            let mut peak = 0.0f32;
            for (&a, &b) in l.iter().zip(r.iter()) {
                assert!(a.is_finite() && b.is_finite(), "non-finite sample at SR={}", sr);
                peak = peak.max(a.abs()).max(b.abs());
            }
            assert!(peak > 0.02 && peak < 0.95, "unexpected peak={} at SR={}", peak, sr);
        }

        // 2. poly_fallback allocates an idle string instead of stealing when low notes overlap on string 6
        let mut eng = new_boxed_engine(&PROFILE_STEEL_DREADNOUGHT);
        eng.prepare(48_000.0, 128);
        eng.set_plain_parameter(GuitarParamId::StringMode, 1.0); // poly_fallback
        // Two notes in E2..G2 range (strict_6string only allows string 6, so second would steal string 6!)
        eng.handle_event(GuitarEvent::NoteOn {
            event_id: 1,
            pitch_semitones: 40.0, // E2
            velocity: 0.8,
            articulation: Articulation::LetRing,
            string: None,
            fret: None,
            pick_direction: PickDirection::Down,
            harmonic_node: 0,
        });
        eng.handle_event(GuitarEvent::NoteOn {
            event_id: 2,
            pitch_semitones: 43.0, // G2
            velocity: 0.8,
            articulation: Articulation::LetRing,
            string: None,
            fret: None,
            pick_direction: PickDirection::Down,
            harmonic_node: 0,
        });
        assert_eq!(
            eng.active_string_mask().count_ones(),
            2,
            "poly_fallback should allocate 2 distinct strings without voice stealing, mask={:06b}",
            eng.active_string_mask()
        );
    }

    #[test]
    fn test_comprehensive_noise_audit_all_models_and_techniques() {
        // Automated noise & artifact gate covering:
        // 1) Repeated 6-string accented strums + same-fret re-strums + Brush (catches limiter flat-top
        //    clipping, repluck waveguide notches, and unfiltered brush noise spikes)
        // 2) All 4 factory guitar models (including nylon_classical) with fret_buzz, fret-stepped slides,
        //    harmonics, and FDN room ambience -> checks DC, clipping, ceiling saturation, sustain d3/d2 buzz.
        let profiles = [
            &PROFILE_STEEL_DREADNOUGHT,
            &PROFILE_STEEL_FINGERSTYLE,
            &PROFILE_STEEL_BRIGHT_PICK,
            &PROFILE_NYLON_CLASSICAL,
        ];
        let open = [64.0f32, 59.0, 55.0, 50.0, 45.0, 40.0];
        let g_chord = [(6u8, 3i32), (5, 2), (4, 0), (3, 0), (2, 0), (1, 3)];

        for (p_idx, &prof) in profiles.iter().enumerate() {
            let mut eng = new_boxed_engine(prof);
            eng.prepare(48_000.0, 128);
            eng.reset(2026 + p_idx as u64);
            eng.set_plain_parameter(GuitarParamId::FretBuzz, 0.35);
            eng.set_plain_parameter(GuitarParamId::SqueakLevel, 0.25);
            eng.set_plain_parameter(GuitarParamId::RoomMix, 0.45);

            // Render 1.8 s sequence: Accent G strum -> same-fret re-strum (0.28s) -> Brush (0.56s) ->
            // Slide on string 4 (0.82s -> 0.96s) -> Harmonic 12F (1.20s) -> Damper (1.45s)
            let total = 86_400usize;
            let mut l = vec![0.0f32; total];
            let mut r = vec![0.0f32; total];
            let mut pos = 0usize;
            let mut next_id = 1u64;

            let mut advance = |eng: &mut GuitarEngine, target: usize, l: &mut [f32], r: &mut [f32]| {
                if target > pos {
                    eng.process_block(&mut l[pos..target], &mut r[pos..target]);
                    pos = target;
                }
            };

            // 1. Hard accented 6-string strum
            for (k, &(s, f)) in g_chord.iter().enumerate() {
                advance(&mut eng, k * 220, &mut l, &mut r);
                eng.handle_event(GuitarEvent::NoteOn {
                    event_id: next_id,
                    pitch_semitones: open[(s - 1) as usize] + f as f32,
                    velocity: 0.95,
                    articulation: Articulation::Accent,
                    string: Some(s),
                    fret: Some(f),
                    pick_direction: PickDirection::Down,
                    harmonic_node: 0,
                });
                next_id += 1;
            }
            // 2. Same-fret re-strum at 0.28s (exercises repluck damping & contact brush)
            for (k, &(s, f)) in g_chord.iter().enumerate() {
                advance(&mut eng, 13_440 + k * 200, &mut l, &mut r);
                eng.handle_event(GuitarEvent::NoteOn {
                    event_id: next_id,
                    pitch_semitones: open[(s - 1) as usize] + f as f32,
                    velocity: 0.88,
                    articulation: Articulation::Normal,
                    string: Some(s),
                    fret: Some(f),
                    pick_direction: PickDirection::Down,
                    harmonic_node: 0,
                });
                next_id += 1;
            }
            // 3. Brush strum at 0.56s
            for (k, &(s, f)) in g_chord.iter().enumerate() {
                advance(&mut eng, 26_880 + k * 140, &mut l, &mut r);
                eng.handle_event(GuitarEvent::NoteOn {
                    event_id: next_id,
                    pitch_semitones: open[(s - 1) as usize] + f as f32,
                    velocity: 0.80,
                    articulation: Articulation::Brush,
                    string: Some(s),
                    fret: Some(f),
                    pick_direction: PickDirection::Down,
                    harmonic_node: 0,
                });
                next_id += 1;
            }
            // 4. Fret-stepped Slide on wound string 4 (fret 2 -> 7)
            advance(&mut eng, 39_360, &mut l, &mut r);
            eng.handle_event(GuitarEvent::NoteOn {
                event_id: next_id,
                pitch_semitones: 52.0,
                velocity: 0.85,
                articulation: Articulation::Normal,
                string: Some(4),
                fret: Some(2),
                pick_direction: PickDirection::Down,
                harmonic_node: 0,
            });
            next_id += 1;
            advance(&mut eng, 46_080, &mut l, &mut r);
            eng.handle_event(GuitarEvent::NoteOn {
                event_id: next_id,
                pitch_semitones: 57.0,
                velocity: 0.82,
                articulation: Articulation::Slide,
                string: Some(4),
                fret: Some(7),
                pick_direction: PickDirection::Auto,
                harmonic_node: 0,
            });
            next_id += 1;
            // 5. Natural Harmonic 12F on string 3
            advance(&mut eng, 57_600, &mut l, &mut r);
            eng.handle_event(GuitarEvent::NoteOn {
                event_id: next_id,
                pitch_semitones: 55.0,
                velocity: 0.82,
                articulation: Articulation::Harmonic,
                string: Some(3),
                fret: Some(12),
                pick_direction: PickDirection::Finger,
                harmonic_node: 12,
            });
            // 6. Damper at 1.45s and inspect decay tail
            advance(&mut eng, 69_600, &mut l, &mut r);
            eng.handle_event(GuitarEvent::ControllerDamper(1.0));
            advance(&mut eng, total, &mut l, &mut r);

            let mut peak = 0.0f32;
            let mut sat_samples = 0usize;
            let mut sum_dc = 0.0f64;
            let mut max_d3_all = 0.0f32;
            for i in 0..total {
                assert!(l[i].is_finite() && r[i].is_finite(), "profile {} non-finite at {}", prof.id, i);
                let al = l[i].abs();
                let ar = r[i].abs();
                peak = peak.max(al).max(ar);
                if al >= 0.936 || ar >= 0.936 {
                    sat_samples += 1;
                }
                sum_dc += (l[i] as f64) + (r[i] as f64);
                if i >= 3 {
                    let d3l = (l[i] - 3.0 * l[i - 1] + 3.0 * l[i - 2] - l[i - 3]).abs();
                    let d3r = (r[i] - 3.0 * r[i - 1] + 3.0 * r[i - 2] - r[i - 3]).abs();
                    max_d3_all = max_d3_all.max(d3l).max(d3r);
                }
            }
            let dc = (sum_dc / (2 * total) as f64).abs();
            // Steady sustain window after same-fret re-strum (0.36s .. 0.52s) -> check zero buzz & zero clicks
            let mut sus_d3 = 0.0f32;
            let mut sus_d2_sq = 0.0f32;
            let mut sus_sig_sq = 0.0f32;
            for i in 17_280..24_960 {
                let d3l = (l[i] - 3.0 * l[i - 1] + 3.0 * l[i - 2] - l[i - 3]).abs();
                let d3r = (r[i] - 3.0 * r[i - 1] + 3.0 * r[i - 2] - r[i - 3]).abs();
                sus_d3 = sus_d3.max(d3l).max(d3r);
                let m0 = 0.5 * (l[i] + r[i]);
                let m1 = 0.5 * (l[i - 1] + r[i - 1]);
                let m2 = 0.5 * (l[i - 2] + r[i - 2]);
                let d2 = m0 - 2.0 * m1 + m2;
                sus_d2_sq += d2 * d2;
                sus_sig_sq += m0 * m0;
            }
            let sus_hf_ratio = (sus_d2_sq / (sus_sig_sq + 1e-12)).sqrt();

            assert!(peak < 0.945, "profile {} clipped: peak={}", prof.id, peak);
            assert!(
                sat_samples <= 6,
                "profile {} suffered flat-top ceiling saturation: {} samples >= 0.936",
                prof.id,
                sat_samples
            );
            assert!(dc < 0.001, "profile {} excessive DC offset: {}", prof.id, dc);
            assert!(
                max_d3_all < 0.11,
                "profile {} had sharp click/discontinuity: max_d3={}",
                prof.id,
                max_d3_all
            );
            assert!(
                sus_d3 < 0.030,
                "profile {} had sustain click after re-strum: sus_d3={}",
                prof.id,
                sus_d3
            );
            assert!(
                sus_hf_ratio < 0.075,
                "profile {} had sustain HF buzz: sus_d2/rms={}",
                prof.id,
                sus_hf_ratio
            );
        }
    }

    #[test]
    fn test_high_fret_melody_and_nylon_damper_zero_click_or_clip() {
        // 1. High-fret chorus lead melody (E5 / F5 / G5 on string 1, Steel Fingerstyle OM) must stay
        //    100% free of right-channel soft_ceil overdrive/clipping distortion.
        let mut eng = new_boxed_engine(&PROFILE_STEEL_FINGERSTYLE);
        eng.prepare(48_000.0, 128);
        eng.reset(606);
        eng.set_plain_parameter(GuitarParamId::FingerMix, 0.44);
        eng.set_plain_parameter(GuitarParamId::PickPosition, 0.19);
        eng.set_plain_parameter(GuitarParamId::PickHardness, 0.56);
        eng.set_plain_parameter(GuitarParamId::BodyBrightness, 0.64);
        eng.set_plain_parameter(GuitarParamId::FretBuzz, 0.08);
        let melody = [
            (76.0f32, 12i32, Articulation::Normal),
            (77.0, 13, Articulation::Hammer),
            (79.0, 15, Articulation::Normal),
            (76.0, 12, Articulation::Pull),
        ];
        let total = 48_000usize;
        let mut l = vec![0.0f32; total];
        let mut r = vec![0.0f32; total];
        let mut pos = 0usize;
        for (k, &(midi, fret, art)) in melody.iter().enumerate() {
            let target = k * 10_800;
            if target > pos {
                eng.process_block(&mut l[pos..target], &mut r[pos..target]);
                pos = target;
            }
            eng.handle_event(GuitarEvent::NoteOn {
                event_id: (k + 1) as u64,
                pitch_semitones: midi,
                velocity: 0.90,
                articulation: art,
                string: Some(1),
                fret: Some(fret),
                pick_direction: if k % 2 == 0 { PickDirection::Down } else { PickDirection::Up },
                harmonic_node: 0,
            });
        }
        eng.process_block(&mut l[pos..total], &mut r[pos..total]);
        let mut peak = 0.0f32;
        let mut sat = 0usize;
        let mut max_d3 = 0.0f32;
        let mut g5_d2_sq = 0.0f32;
        let mut g5_sig_sq = 0.0f32;
        for i in 3..total {
            peak = peak.max(l[i].abs()).max(r[i].abs());
            if l[i].abs() >= 0.92 || r[i].abs() >= 0.92 {
                sat += 1;
            }
            let d3l = (l[i] - 3.0 * l[i - 1] + 3.0 * l[i - 2] - l[i - 3]).abs();
            let d3r = (r[i] - 3.0 * r[i - 1] + 3.0 * r[i - 2] - r[i - 3]).abs();
            max_d3 = max_d3.max(d3l).max(d3r);
            // Measure G5 (15th fret) spectral warmth in sustain [24000..31000]
            if (24_000..31_000).contains(&i) {
                let m0 = 0.5 * (l[i] + r[i]);
                let m1 = 0.5 * (l[i - 1] + r[i - 1]);
                let m2 = 0.5 * (l[i - 2] + r[i - 2]);
                let d2 = m0 - 2.0 * m1 + m2;
                g5_d2_sq += d2 * d2;
                g5_sig_sq += m0 * m0;
            }
        }
        let g5_hf = (g5_d2_sq / (g5_sig_sq + 1e-12)).sqrt();
        assert_eq!(sat, 0, "high-fret lead melody hit saturation: peak={} sat={}", peak, sat);
        assert!(peak < 0.80, "high-fret lead melody spiked too loud: peak={}", peak);
        assert!(max_d3 < 0.025, "high-fret lead melody/legato had sharp click/transient: max_d3={}", max_d3);
        assert!(g5_hf < 0.055, "high-fret G5 sustain was overly metallic/brittle: d2/rms={}", g5_hf);

        // Verify zero damper chop click across multiple waveform phases (catches 1-sample g_y step bugs!)
        for &phase_off in &[0usize, 23, 57, 113] {
            let mut neng = new_boxed_engine(&PROFILE_NYLON_CLASSICAL);
            neng.prepare(48_000.0, 128);
            neng.reset(1010);
            neng.set_plain_parameter(GuitarParamId::FingerMix, 0.92);
            neng.set_plain_parameter(GuitarParamId::PickNoise, 0.05);
            neng.set_plain_parameter(GuitarParamId::FretBuzz, 0.05);
            neng.set_plain_parameter(GuitarParamId::RoomMix, 0.50);
            let ntot = 48_000usize;
            let mut nl = vec![0.0f32; ntot];
            let mut nr = vec![0.0f32; ntot];
            neng.handle_event(GuitarEvent::NoteOn {
                event_id: 1,
                pitch_semitones: 40.0,
                velocity: 0.80,
                articulation: Articulation::LetRing,
                string: Some(6),
                fret: Some(0),
                pick_direction: PickDirection::Thumb,
                harmonic_node: 0,
            });
            neng.handle_event(GuitarEvent::NoteOn {
                event_id: 2,
                pitch_semitones: 69.0,
                velocity: 0.82,
                articulation: Articulation::LetRing,
                string: Some(1),
                fret: Some(5),
                pick_direction: PickDirection::Finger,
                harmonic_node: 0,
            });
            neng.process_block(&mut nl[..14_400], &mut nr[..14_400]);
            neng.handle_event(GuitarEvent::NoteOn {
                event_id: 3,
                pitch_semitones: 67.0,
                velocity: 0.80,
                articulation: Articulation::LetRing,
                string: Some(1),
                fret: Some(3),
                pick_direction: PickDirection::Finger,
                harmonic_node: 0,
            });
            let damp_at = 28_800 + phase_off;
            neng.process_block(&mut nl[14_400..damp_at], &mut nr[14_400..damp_at]);
            neng.handle_event(GuitarEvent::ControllerDamper(1.0));
            neng.process_block(&mut nl[damp_at..ntot], &mut nr[damp_at..ntot]);

            let mut damper_d3 = 0.0f32;
            for i in (damp_at.saturating_sub(2))..(damp_at + 1700) {
                let d3l = (nl[i] - 3.0 * nl[i - 1] + 3.0 * nl[i - 2] - nl[i - 3]).abs();
                let d3r = (nr[i] - 3.0 * nr[i - 1] + 3.0 * nr[i - 2] - nr[i - 3]).abs();
                damper_d3 = damper_d3.max(d3l).max(d3r);
            }
            assert!(
                damper_d3 < 0.0006,
                "nylon damper created audible click at phase_off={}: damper_d3={}",
                phase_off,
                damper_d3
            );

            if phase_off == 0 {
                // Verify silky nylon sustain (no metallic 3-6 kHz wire ring) in A4 sustain [4800..12000]
                let mut d2_sq = 0.0f32;
                let mut sig_sq = 0.0f32;
                for i in 4800..12_000 {
                    let m0 = 0.5 * (nl[i] + nr[i]);
                    let m1 = 0.5 * (nl[i - 1] + nr[i - 1]);
                    let m2 = 0.5 * (nl[i - 2] + nr[i - 2]);
                    let d2 = m0 - 2.0 * m1 + m2;
                    d2_sq += d2 * d2;
                    sig_sq += m0 * m0;
                }
                let nylon_hf = (d2_sq / (sig_sq + 1e-12)).sqrt();
                assert!(nylon_hf < 0.012, "nylon A4 sustain had excessive HF wire ring: d2/rms={}", nylon_hf);
            }
        }
    }

    #[test]
    fn test_package_e_exciter_variation_nylon_contrast_and_early_reflections() {
        // 1. Consecutive identical fingerstyle plucks exhibit organic p-i-m-a micro-variation
        //    (non-identical transients) while staying strictly clean & deterministic.
        let mut eng = new_boxed_engine(&PROFILE_STEEL_FINGERSTYLE);
        eng.prepare(48_000.0, 128);
        eng.reset(707);
        eng.set_plain_parameter(GuitarParamId::FingerMix, 0.90);
        eng.set_plain_parameter(GuitarParamId::RoomMix, 0.0);
        let mut takes = Vec::new();
        for k in 0..3 {
            eng.handle_event(GuitarEvent::NoteOn {
                event_id: (k + 1) as u64,
                pitch_semitones: 64.0,
                velocity: 0.78,
                articulation: Articulation::Normal,
                string: Some(1),
                fret: Some(0),
                pick_direction: PickDirection::Finger,
                harmonic_node: 0,
            });
            let mut l = vec![0.0f32; 4800];
            let mut r = vec![0.0f32; 4800];
            eng.process_block(&mut l, &mut r);
            takes.push(l);
            eng.handle_event(GuitarEvent::ControllerDamper(1.0));
            let mut dl = vec![0.0f32; 4800];
            let mut dr = vec![0.0f32; 4800];
            eng.process_block(&mut dl, &mut dr);
        }
        let diff_01 = (takes[0]
            .iter()
            .zip(takes[1].iter())
            .take(1200)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            / 1200.0)
            .sqrt();
        assert!(
            diff_01 > 0.002,
            "consecutive fingerstyle plucks lacked organic p-i-m-a variation: diff={}",
            diff_01
        );

        // 2. Room ambience (`room_mix > 0`) adds clean studio space without comb-filter coloration
        let render_er = |room_mix: f32| -> (Vec<f32>, Vec<f32>) {
            let mut e = new_boxed_engine(&PROFILE_STEEL_DREADNOUGHT);
            e.prepare(48_000.0, 128);
            e.reset(808);
            e.set_plain_parameter(GuitarParamId::RoomMix, room_mix);
            e.handle_event(GuitarEvent::NoteOn {
                event_id: 1,
                pitch_semitones: 45.0,
                velocity: 0.82,
                articulation: Articulation::Normal,
                string: Some(5),
                fret: Some(0),
                pick_direction: PickDirection::Down,
                harmonic_node: 0,
            });
            let mut l = vec![0.0f32; 4800];
            let mut r = vec![0.0f32; 4800];
            e.process_block(&mut l, &mut r);
            (l, r)
        };
        let (dry_l, dry_r) = render_er(0.0);
        let (wet_l, wet_r) = render_er(0.45);
        let er_diff = (1200..4800)
            .map(|i| (wet_l[i] - dry_l[i]).powi(2) + (wet_r[i] - dry_r[i]).powi(2))
            .sum::<f32>()
            / (2.0 * 3600.0);
        assert!(
            er_diff.sqrt() > 0.0005,
            "studio room ambience had no audible energy: diff_rms={}",
            er_diff.sqrt()
        );

        // 3. Nylon classical bass E2/A2 sustain + fret_buzz=0.08 must stay 100% buzz-free (identical to fret_buzz=0.0)
        //    and keep low-buzz sustain ratio d2/rms < 0.010 across the entire bass sustain tail.
        let render_nylon_bass = |buzz: f32| -> (Vec<f32>, Vec<f32>) {
            let mut ne = new_boxed_engine(&PROFILE_NYLON_CLASSICAL);
            ne.prepare(48_000.0, 128);
            ne.reset(909);
            ne.set_plain_parameter(GuitarParamId::FingerMix, 0.92);
            ne.set_plain_parameter(GuitarParamId::FretBuzz, buzz);
            ne.set_plain_parameter(GuitarParamId::RoomMix, 0.52);
            ne.handle_event(GuitarEvent::NoteOn {
                event_id: 1,
                pitch_semitones: 40.0,
                velocity: 0.85,
                articulation: Articulation::LetRing,
                string: Some(6),
                fret: Some(0),
                pick_direction: PickDirection::Thumb,
                harmonic_node: 0,
            });
            let mut l = vec![0.0f32; 48_000];
            let mut r = vec![0.0f32; 48_000];
            ne.process_block(&mut l, &mut r);
            (l, r)
        };
        let (nb0_l, nb0_r) = render_nylon_bass(0.0);
        let (nb1_l, nb1_r) = render_nylon_bass(0.08);
        let buzz_leak = nb0_l
            .iter()
            .zip(nb1_l.iter())
            .chain(nb0_r.iter().zip(nb1_r.iter()))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            buzz_leak < 1e-6,
            "nylon bass leaked fret_buzz at default setting 0.08: max_diff={}",
            buzz_leak
        );
        let mut bd2 = 0.0f32;
        let mut bsig = 0.0f32;
        for i in 9_600..38_400 {
            let m0 = 0.5 * (nb1_l[i] + nb1_r[i]);
            let m1 = 0.5 * (nb1_l[i - 1] + nb1_r[i - 1]);
            let m2 = 0.5 * (nb1_l[i - 2] + nb1_r[i - 2]);
            let d2 = m0 - 2.0 * m1 + m2;
            bd2 += d2 * d2;
            bsig += m0 * m0;
        }
        let bass_d2_ratio = (bd2 / (bsig + 1e-12)).sqrt();
        assert!(
            bass_d2_ratio < 0.008,
            "nylon bass sustain had excessive HF buzz ratio: d2/rms={}",
            bass_d2_ratio
        );

        // 4. Hard ff 6-string steel dreadnought strum must stay strictly below soft_ceil saturation knee
        //    (|x| <= 0.82) AND have zero accidental fret_buzz leak at default fret_buzz=0.22!
        let render_ff_strum = |fb: f32| -> (Vec<f32>, Vec<f32>) {
            let mut eng = new_boxed_engine(&PROFILE_STEEL_DREADNOUGHT);
            eng.prepare(48_000.0, 128);
            eng.reset(7070);
            eng.set_plain_parameter(GuitarParamId::FretBuzz, fb);
            eng.set_plain_parameter(GuitarParamId::PickNoise, 0.14);
            eng.set_plain_parameter(GuitarParamId::SqueakLevel, 0.08);
            let chord: [(u8, i32, f32); 6] = [
                (6, 3, 43.0), (5, 2, 47.0), (4, 0, 50.0), (3, 0, 55.0), (2, 3, 62.0), (1, 3, 67.0),
            ];
            let tot = 24_000usize;
            let mut l = vec![0.0f32; tot];
            let mut r = vec![0.0f32; tot];
            let mut pos = 0usize;
            for (k, &(s, f, p)) in chord.iter().enumerate() {
                let at = 480 + k * 210; // fast 22 ms 6-string rake
                eng.process_block(&mut l[pos..at], &mut r[pos..at]);
                pos = at;
                eng.handle_event(GuitarEvent::NoteOn {
                    event_id: (k + 1) as u64,
                    pitch_semitones: p,
                    velocity: 0.92,
                    articulation: Articulation::Accent,
                    string: Some(s),
                    fret: Some(f),
                    pick_direction: PickDirection::Down,
                    harmonic_node: 0,
                });
            }
            eng.process_block(&mut l[pos..tot], &mut r[pos..tot]);
            (l, r)
        };
        let (s_def_l, s_def_r) = render_ff_strum(0.22);
        let (s_z_l, s_z_r) = render_ff_strum(0.0);
        let ff_pk = s_def_l.iter().chain(s_def_r.iter()).fold(0.0f32, |a, &b| a.max(b.abs()));
        let over_knee = s_def_l.iter().chain(s_def_r.iter()).filter(|&&x| x.abs() > 0.82).count();
        assert!(
            ff_pk <= 0.82 && over_knee == 0,
            "ff 6-string strum hit soft_ceil distortion knee: pk={:.4}, samples>0.82={}",
            ff_pk,
            over_knee
        );
        let steel_buzz_leak = s_def_l.iter().zip(s_z_l.iter())
            .chain(s_def_r.iter().zip(s_z_r.iter()))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            steel_buzz_leak < 1e-5,
            "default steel strum (vel=0.92, fret_buzz=0.22) leaked accidental fret_buzz 'ji' burst: max_diff={}",
            steel_buzz_leak
        );
    }

    #[test]
    fn test_package_f_128ms_ir_two_stage_finger_phantom_and_3band_dispersion() {
        // 1. Verify 128 ms (6144-tap) Body IR carries substantial low-end wooden bloom past 85 ms
        let ir = body_ir_by_profile_id(1);
        assert_eq!(ir.left.len(), 6144);
        let tail_85_115: f32 = (4096..5520)
            .map(|i| {
                let l = ir.left[i] as f32 * ir.scale;
                let r = ir.right[i] as f32 * ir.scale;
                l * l + r * r
            })
            .sum::<f32>()
            .sqrt();
        assert!(
            tail_85_115 > 0.005,
            "128ms Body IR should retain audible wooden cavity tail beyond 85ms: energy={}",
            tail_85_115
        );

        // 2. Verify two-stage finger-nail excitation differs cleanly from pick attack without clicks
        let render_attack = |dir: PickDirection, fmix: f32, vel: f32| -> (Vec<f32>, Vec<f32>) {
            let mut eng = new_boxed_engine(&PROFILE_STEEL_FINGERSTYLE);
            eng.prepare(48_000.0, 128);
            eng.reset(777);
            eng.set_plain_parameter(GuitarParamId::FingerMix, fmix);
            eng.handle_event(GuitarEvent::NoteOn {
                event_id: 1,
                pitch_semitones: 55.0,
                velocity: vel,
                articulation: Articulation::Normal,
                string: Some(3),
                fret: Some(0),
                pick_direction: dir,
                harmonic_node: 0,
            });
            let n = 12_000;
            let mut l = vec![0.0f32; n];
            let mut r = vec![0.0f32; n];
            eng.process_block(&mut l, &mut r);
            (l, r)
        };
        let (fl, fr) = render_attack(PickDirection::Finger, 0.90, 0.85);
        let (tl, tr) = render_attack(PickDirection::Thumb, 1.0, 0.85);
        let mut f_d3 = 0.0f32;
        let mut diff_ft = 0.0f32;
        for i in 3..fl.len() {
            f_d3 = f_d3
                .max((fl[i] - 3.0 * fl[i - 1] + 3.0 * fl[i - 2] - fl[i - 3]).abs())
                .max((fr[i] - 3.0 * fr[i - 1] + 3.0 * fr[i - 2] - fr[i - 3]).abs());
            diff_ft = diff_ft.max((fl[i] - tl[i]).abs()).max((fr[i] - tr[i]).abs());
        }
        assert!(f_d3 < 0.025, "two-stage finger excitation produced sharp click: d3={}", f_d3);
        assert!(diff_ft > 0.01, "finger vs thumb two-stage release must produce distinct contour: diff={}", diff_ft);

        // 3. Verify 3-band loss + 2nd-order dispersion preserves finite, clean sustain across 44.1 / 48 / 96 kHz
        for &sr in &[44_100.0f32, 48_000.0, 96_000.0] {
            let mut eng = new_boxed_engine(&PROFILE_STEEL_DREADNOUGHT);
            eng.prepare(sr, 128);
            eng.reset(888);
            eng.handle_event(GuitarEvent::NoteOn {
                event_id: 1,
                pitch_semitones: 40.0,
                velocity: 0.95,
                articulation: Articulation::Accent,
                string: Some(6),
                fret: Some(0),
                pick_direction: PickDirection::Down,
                harmonic_node: 0,
            });
            let n = (sr * 0.6) as usize;
            let mut l = vec![0.0f32; n];
            let mut r = vec![0.0f32; n];
            eng.process_block(&mut l, &mut r);
            let mut pk = 0.0f32;
            for (&a, &b) in l.iter().zip(r.iter()) {
                assert!(a.is_finite() && b.is_finite(), "non-finite sample at SR={}", sr);
                pk = pk.max(a.abs()).max(b.abs());
            }
            assert!(pk > 0.05 && pk < 0.92, "unexpected peak {} at SR={}", pk, sr);
        }
    }

    #[test]
    fn test_package_g_bidirectional_body_dual_mic_8ch_fdn_squeak_upstroke_and_loudness() {
        // 1. Verify Down vs Upstroke polarity inversion & contact asymmetry (no clicks)
        let render_dir = |dir: PickDirection| -> (Vec<f32>, Vec<f32>) {
            let mut eng = new_boxed_engine(&PROFILE_STEEL_DREADNOUGHT);
            eng.prepare(48_000.0, 128);
            eng.reset(4242);
            eng.handle_event(GuitarEvent::NoteOn {
                event_id: 1,
                pitch_semitones: 55.0,
                velocity: 0.85,
                articulation: Articulation::Normal,
                string: Some(3),
                fret: Some(0),
                pick_direction: dir,
                harmonic_node: 0,
            });
            let mut l = vec![0.0f32; 4800];
            let mut r = vec![0.0f32; 4800];
            eng.process_block(&mut l, &mut r);
            (l, r)
        };
        let (dl, _dr) = render_dir(PickDirection::Down);
        let (ul, _ur) = render_dir(PickDirection::Up);
        // Cross-correlation over initial 20 ms attack should be negative due to upstroke polarity inversion
        let dot: f32 = dl[..960].iter().zip(ul[..960].iter()).map(|(a, b)| a * b).sum();
        assert!(
            dot < -0.05,
            "upstroke excitation should exhibit negative initial correlation vs downstroke: dot={}",
            dot
        );

        // 2. Verify left-hand chord-change open-string lift touch + sweeping 2-formant squeak are click-free
        {
            let mut eng = new_boxed_engine(&PROFILE_STEEL_DREADNOUGHT);
            eng.prepare(48_000.0, 128);
            eng.reset(5150);
            eng.handle_event(GuitarEvent::NoteOn {
                event_id: 10,
                pitch_semitones: 50.0, // String 5 fret 5 (wound A string)
                velocity: 0.88,
                articulation: Articulation::Normal,
                string: Some(5),
                fret: Some(5),
                pick_direction: PickDirection::Down,
                harmonic_node: 0,
            });
            let mut l1 = vec![0.0f32; 9600];
            let mut r1 = vec![0.0f32; 9600];
            eng.process_block(&mut l1, &mut r1);
            eng.handle_event(GuitarEvent::NoteOff {
                event_id: 10,
                release_velocity: 0.72,
            });
            let mut l2 = vec![0.0f32; 9600];
            let mut r2 = vec![0.0f32; 9600];
            eng.process_block(&mut l2, &mut r2);
            let mut max_d3 = 0.0f32;
            for i in 3..l2.len() {
                max_d3 = max_d3
                    .max((l2[i] - 3.0 * l2[i - 1] + 3.0 * l2[i - 2] - l2[i - 3]).abs())
                    .max((r2[i] - 3.0 * r2[i - 1] + 3.0 * r2[i - 2] - r2[i - 3]).abs());
            }
            assert!(
                max_d3 < 0.020,
                "chord-change lift touch & 2-formant squeak must be click-free: d3={}",
                max_d3
            );
        }

        // 3. Verify dual-mic proximity warmth & 8ch FDN / diffused ER room behavior + dry bypass
        {
            let render_mic = |mic_blend: f32, room_mix: f32| -> (Vec<f32>, Vec<f32>) {
                let mut eng = new_boxed_engine(&PROFILE_STEEL_DREADNOUGHT);
                eng.prepare(48_000.0, 128);
                eng.reset(6161);
                eng.set_plain_parameter(GuitarParamId::MicBlend, mic_blend);
                eng.set_plain_parameter(GuitarParamId::RoomMix, room_mix);
                eng.handle_event(GuitarEvent::NoteOn {
                    event_id: 1,
                    pitch_semitones: 43.0, // G2 ~98 Hz near Helmholtz A0
                    velocity: 0.90,
                    articulation: Articulation::Normal,
                    string: Some(6),
                    fret: Some(3),
                    pick_direction: PickDirection::Down,
                    harmonic_node: 0,
                });
                let mut l = vec![0.0f32; 24_000];
                let mut r = vec![0.0f32; 24_000];
                eng.process_block(&mut l, &mut r);
                (l, r)
            };
            let (hole_l, _hole_r) = render_mic(0.05, 0.0);
            let (neck_l, _neck_r) = render_mic(0.95, 0.0);
            let hole_rms: f32 = (hole_l.iter().map(|x| x * x).sum::<f32>() / hole_l.len() as f32).sqrt();
            let neck_rms: f32 = (neck_l.iter().map(|x| x * x).sum::<f32>() / neck_l.len() as f32).sqrt();
            assert!(
                hole_rms > neck_rms * 1.05,
                "soundhole proximity effect should boost low A0 note on mic L: hole={} vs neck={}",
                hole_rms,
                neck_rms
            );
            let (dry_l, dry_r) = render_mic(0.50, 0.0);
            let (wet_l, wet_r) = render_mic(0.50, 0.45);
            let room_diff: f32 = dry_l
                .iter()
                .zip(wet_l.iter())
                .chain(dry_r.iter().zip(wet_r.iter()))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                room_diff > 0.005,
                "8ch FDN + diffused ER must add audible studio ambience when room_mix > 0: diff={}",
                room_diff
            );
        }

        // 4. Verify model-to-model DAW loudness parity (Nylon Classical within 3.5 dB of Steel Dreadnought)
        let render_model_rms = |profile: &'static GuitarProfile| -> f32 {
            let mut eng = new_boxed_engine(profile);
            eng.prepare(48_000.0, 128);
            eng.reset(7171);
            for (k, &(s, f, p)) in [(6u8, 0i32, 40.0f32), (5, 2, 47.0), (4, 2, 52.0), (3, 1, 56.0), (2, 0, 59.0), (1, 0, 64.0)]
                .iter()
                .enumerate()
            {
                eng.handle_event(GuitarEvent::NoteOn {
                    event_id: (k + 1) as u64,
                    pitch_semitones: p,
                    velocity: 0.80,
                    articulation: Articulation::Normal,
                    string: Some(s),
                    fret: Some(f),
                    pick_direction: PickDirection::Down,
                    harmonic_node: 0,
                });
            }
            let mut l = vec![0.0f32; 48_000];
            let mut r = vec![0.0f32; 48_000];
            eng.process_block(&mut l, &mut r);
            let sum_sq: f32 = l.iter().zip(r.iter()).map(|(a, b)| a * a + b * b).sum();
            (sum_sq / (2.0 * l.len() as f32)).sqrt()
        };
        let rms_dread = render_model_rms(&PROFILE_STEEL_DREADNOUGHT);
        let rms_finger = render_model_rms(&PROFILE_STEEL_FINGERSTYLE);
        let rms_bright = render_model_rms(&PROFILE_STEEL_BRIGHT_PICK);
        let rms_nylon = render_model_rms(&PROFILE_NYLON_CLASSICAL);
        let db_diff_nylon = 20.0 * (rms_nylon / rms_dread).log10();
        let db_diff_finger = 20.0 * (rms_finger / rms_dread).log10();
        let db_diff_bright = 20.0 * (rms_bright / rms_dread).log10();
        assert!(
            db_diff_nylon.abs() < 3.5 && db_diff_finger.abs() < 2.5 && db_diff_bright.abs() < 2.5,
            "model loudness parity out of DAW tolerance (dB vs Dreadnought): nylon={:.2}, finger={:.2}, bright={:.2}",
            db_diff_nylon,
            db_diff_finger,
            db_diff_bright
        );
    }

    #[test]
    fn test_body_wood_and_string_material_selection() {
        // 0. Verify dedicated Mahogany 128ms Body IR differs physically from Rosewood IR
        //    (tighter low/HF tail decay & distinct woody time-domain response)
        let ir_rw = body_ir_by_profile_and_wood(1, BodyWood::Rosewood);
        let ir_mh = body_ir_by_profile_and_wood(1, BodyWood::Mahogany);
        assert_eq!(ir_rw.left.len(), 6144);
        assert_eq!(ir_mh.left.len(), 6144);
        let tail_energy = |ir: &generated_body_irs::BodyIrData, start: usize, end: usize| -> f32 {
            (start..end)
                .map(|i| {
                    let l = ir.left[i] as f32 * ir.scale;
                    let r = ir.right[i] as f32 * ir.scale;
                    l * l + r * r
                })
                .sum::<f32>()
                .sqrt()
        };
        let rw_tail = tail_energy(ir_rw, 2400, 5600);
        let mh_tail = tail_energy(ir_mh, 2400, 5600);
        assert!(
            mh_tail < rw_tail,
            "Mahogany dedicated IR should decay tighter/drier in the 50-116ms tail than Rosewood: mh={} vs rw={}",
            mh_tail,
            rw_tail
        );

        let render_combo = |wood: BodyWood, alloy: StringMaterial| -> (Vec<f32>, Vec<f32>) {
            let mut eng = new_boxed_engine(&PROFILE_STEEL_DREADNOUGHT);
            eng.prepare(48_000.0, 128);
            eng.reset(9090);
            eng.set_plain_parameter(GuitarParamId::BodyWood, wood as u8 as f32);
            eng.set_plain_parameter(GuitarParamId::StringMaterial, alloy as u8 as f32);
            // Wound bass + mid chord (E2, B2, E3, G#3)
            for (k, &(s, f, p)) in [(6u8, 0i32, 40.0f32), (5, 2, 47.0), (4, 2, 52.0), (3, 1, 56.0)]
                .iter()
                .enumerate()
            {
                eng.handle_event(GuitarEvent::NoteOn {
                    event_id: (k + 1) as u64,
                    pitch_semitones: p,
                    velocity: 0.85,
                    articulation: Articulation::Normal,
                    string: Some(s),
                    fret: Some(f),
                    pick_direction: PickDirection::Down,
                    harmonic_node: 0,
                });
            }
            let mut l = vec![0.0f32; 24_000];
            let mut r = vec![0.0f32; 24_000];
            eng.process_block(&mut l, &mut r);
            (l, r)
        };

        let (rw_pb_l, rw_pb_r) = render_combo(BodyWood::Rosewood, StringMaterial::PhosphorBronze);
        let (rw_80_l, rw_80_r) = render_combo(BodyWood::Rosewood, StringMaterial::Bronze8020);
        let (mh_pb_l, mh_pb_r) = render_combo(BodyWood::Mahogany, StringMaterial::PhosphorBronze);
        let (mh_80_l, mh_80_r) = render_combo(BodyWood::Mahogany, StringMaterial::Bronze8020);

        // Verify all 4 combinations are finite, bounded, and click-free
        for &(ref l, ref r, label) in &[
            (&rw_pb_l, &rw_pb_r, "rosewood+PB"),
            (&rw_80_l, &rw_80_r, "rosewood+80/20"),
            (&mh_pb_l, &mh_pb_r, "mahogany+PB"),
            (&mh_80_l, &mh_80_r, "mahogany+80/20"),
        ] {
            let mut pk = 0.0f32;
            for (&a, &b) in l.iter().zip(r.iter()) {
                assert!(a.is_finite() && b.is_finite(), "non-finite in {}", label);
                pk = pk.max(a.abs()).max(b.abs());
            }
            assert!(pk > 0.10 && pk < 0.90, "unexpected peak {} in {}", pk, label);
        }

        // Verify Mahogany differs distinctly from Rosewood (woody midrange shaping)
        let diff_wood: f32 = rw_pb_l
            .iter()
            .zip(mh_pb_l.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff_wood > 0.015,
            "Rosewood vs Mahogany must yield distinct acoustic response: max_diff={}",
            diff_wood
        );

        // Verify 80/20 Bronze produces brighter high-frequency attack content (higher first-difference energy) than Phosphor Bronze
        let hf_energy = |sig: &[f32]| -> f32 {
            sig.windows(2).map(|w| (w[1] - w[0]) * (w[1] - w[0])).sum::<f32>()
        };
        let hf_pb = hf_energy(&rw_pb_l[..9600]);
        let hf_80 = hf_energy(&rw_80_l[..9600]);
        assert!(
            hf_80 > hf_pb * 1.03,
            "80/20 Bronze should deliver brighter HF shimmer than Phosphor Bronze: hf_80={} vs hf_pb={}",
            hf_80,
            hf_pb
        );

        // Verify Mahogany + 80/20 differs from both Mahogany + PB and Rosewood + 80/20
        let diff_mh_alloy: f32 = mh_pb_l
            .iter()
            .zip(mh_80_l.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff_mh_alloy > 0.010,
            "Mahogany+PB vs Mahogany+80/20 must differ cleanly: max_diff={}",
            diff_mh_alloy
        );
    }

    #[test]
    fn test_v1_finish_line_physics_and_room() {
        let sr = 48_000.0f32;

        // 1. Sub-2-cent pitch accuracy across neck including high frets (12F & 15F) via exact omega0 LPF & f0-tracking APF
        let measure_hz = |sig: &[f32], start: usize, win: usize, expected_hz: f32| -> f32 {
            let expected_lag = sr / expected_hz;
            let lag_lo = (expected_lag * 0.90).floor().max(8.0) as usize;
            let lag_hi = (expected_lag * 1.10).ceil() as usize;
            let mut best_lag = lag_lo;
            let mut best_c = f32::NEG_INFINITY;
            let mut corr_vals = vec![0.0f32; lag_hi + 2];
            for lag in (lag_lo.saturating_sub(1))..=(lag_hi + 1) {
                let mut sum = 0.0f32;
                for i in 0..win {
                    sum += sig[start + i] * sig[start + i + lag];
                }
                corr_vals[lag] = sum;
                if lag >= lag_lo && lag <= lag_hi && sum > best_c {
                    best_c = sum;
                    best_lag = lag;
                }
            }
            // Parabolic sub-sample peak interpolation for < 0.2 cent resolution
            let ym = corr_vals[best_lag - 1];
            let y0 = corr_vals[best_lag];
            let yp = corr_vals[best_lag + 1];
            let denom = (ym - 2.0 * y0 + yp).abs();
            let delta = if denom > 1e-12 {
                0.5 * (ym - yp) / (ym - 2.0 * y0 + yp)
            } else {
                0.0
            };
            sr / ((best_lag as f32) + delta.clamp(-0.5, 0.5))
        };

        for &(s, fret, midi) in &[(6u8, 0i32, 40.0f32), (4, 5, 55.0), (1, 12, 76.0), (1, 15, 79.0)] {
            let mut eng = new_boxed_engine(&PROFILE_STEEL_DREADNOUGHT);
            eng.prepare(sr, 128);
            eng.reset(1001);
            eng.set_plain_parameter(GuitarParamId::TuningDrift, 0.0);
            eng.set_plain_parameter(GuitarParamId::PitchGlide, 0.0);
            eng.set_plain_parameter(GuitarParamId::BodyMix, 0.0);
            eng.set_plain_parameter(GuitarParamId::RoomMix, 0.0);
            eng.handle_event(GuitarEvent::NoteOn {
                event_id: 1,
                pitch_semitones: midi,
                velocity: 0.72,
                articulation: Articulation::Normal,
                string: Some(s),
                fret: Some(fret),
                pick_direction: PickDirection::Down,
                harmonic_node: 0,
            });
            let mut l = vec![0.0f32; 16_384];
            let mut r = vec![0.0f32; 16_384];
            eng.process_block(&mut l, &mut r);
            let exp_hz = 440.0 * 2.0f32.powf((midi - 69.0) / 12.0);
            let got_hz = measure_hz(&l, 5000, 4096, exp_hz);
            let cents_err = 1200.0 * (got_hz / exp_hz).log2().abs();
            assert!(
                cents_err < 2.5,
                "v1.0 intonation out of tolerance on s{} f{}: exp={:.2} got={:.2} ({:.2} cents)",
                s, fret, exp_hz, got_hz, cents_err
            );
        }

        // 2. Quadratic t=0 tension pitch glide: immediate sharp attack settling monotonically downward
        {
            let mut eng = new_boxed_engine(&PROFILE_STEEL_DREADNOUGHT);
            eng.prepare(sr, 128);
            eng.reset(1002);
            eng.set_plain_parameter(GuitarParamId::TuningDrift, 0.0);
            eng.set_plain_parameter(GuitarParamId::PitchGlide, 0.90);
            eng.set_plain_parameter(GuitarParamId::BodyMix, 0.0);
            eng.set_plain_parameter(GuitarParamId::RoomMix, 0.0);
            eng.handle_event(GuitarEvent::NoteOn {
                event_id: 1,
                pitch_semitones: 40.0, // E2 = 82.41 Hz
                velocity: 0.96,
                articulation: Articulation::Accent,
                string: Some(6),
                fret: Some(0),
                pick_direction: PickDirection::Down,
                harmonic_node: 0,
            });
            let mut l = vec![0.0f32; 24_000];
            let mut r = vec![0.0f32; 24_000];
            eng.process_block(&mut l, &mut r);
            let hz_early = measure_hz(&l, 480, 2048, 82.41);   // 10..52 ms
            let hz_late = measure_hz(&l, 12_000, 4096, 82.41); // 250..335 ms
            let drop_cents = 1200.0 * (hz_early / hz_late).log2();
            assert!(
                drop_cents > 2.0,
                "t=0 tension pitch glide should start sharper and relax down: early={:.2}Hz late={:.2}Hz ({:.2}c)",
                hz_early, hz_late, drop_cents
            );
        }

        // 3. Unified body modes across profile & IR (Dreadnought A0=98, T1,1=192, B1=250)
        assert_eq!(PROFILE_STEEL_DREADNOUGHT.body.mode_freq_hz[0], 98.0);
        assert_eq!(PROFILE_STEEL_DREADNOUGHT.body.mode_freq_hz[1], 192.0);
        assert_eq!(PROFILE_STEEL_DREADNOUGHT.body.mode_freq_hz[2], 250.0);
        assert_eq!(PROFILE_STEEL_FINGERSTYLE.body.mode_freq_hz[0], 103.0);
        assert_eq!(PROFILE_STEEL_FINGERSTYLE.body.mode_freq_hz[1], 200.0);
        assert_eq!(PROFILE_STEEL_FINGERSTYLE.body.mode_freq_hz[2], 262.0);

        // 4. 96 kHz low-end wooden tail preservation (sr_ext_gain restores 128ms A0/T1,1 bloom past 64ms IR truncation)
        {
            let mut eng = new_boxed_engine(&PROFILE_STEEL_DREADNOUGHT);
            eng.prepare(96_000.0, 128);
            eng.reset(1004);
            eng.set_plain_parameter(GuitarParamId::RoomMix, 0.0);
            eng.handle_event(GuitarEvent::NoteOn {
                event_id: 1,
                pitch_semitones: 43.0, // G2 ~98 Hz (A0 cavity)
                velocity: 0.90,
                articulation: Articulation::Normal,
                string: Some(6),
                fret: Some(3),
                pick_direction: PickDirection::Down,
                harmonic_node: 0,
            });
            let n = 14_400; // 150 ms @ 96 kHz
            let mut l = vec![0.0f32; n];
            let mut r = vec![0.0f32; n];
            eng.process_block(&mut l, &mut r);
            // Energy beyond 70 ms (>6720 samples @ 96 kHz, past the 6144-tap IR end)
            let tail_rms = (l[7200..12_000].iter().map(|x| x * x).sum::<f32>() / 4800.0).sqrt();
            assert!(
                tail_rms > 0.015,
                "96 kHz low-end A0 wooden tail decayed prematurely: tail_rms={}",
                tail_rms
            );
        }

        // 5. Left-hand chord-change open-string release puff resonates at OPEN string pitch (A2=110Hz) not fretted D3
        {
            let mut eng = new_boxed_engine(&PROFILE_STEEL_DREADNOUGHT);
            eng.prepare(sr, 128);
            eng.reset(1005);
            eng.set_plain_parameter(GuitarParamId::BodyMix, 0.0);
            eng.set_plain_parameter(GuitarParamId::RoomMix, 0.0);
            eng.set_plain_parameter(GuitarParamId::SqueakLevel, 0.0);
            eng.handle_event(GuitarEvent::NoteOn {
                event_id: 1,
                pitch_semitones: 50.0, // String 5 fret 5 (D3 = 146.8 Hz; open string 5 is A2 = 110.0 Hz)
                velocity: 0.90,
                articulation: Articulation::Normal,
                string: Some(5),
                fret: Some(5),
                pick_direction: PickDirection::Down,
                harmonic_node: 0,
            });
            let mut l1 = vec![0.0f32; 4800];
            let mut r1 = vec![0.0f32; 4800];
            eng.process_block(&mut l1, &mut r1);
            eng.handle_event(GuitarEvent::NoteOff {
                event_id: 1,
                release_velocity: 0.85,
            });
            let mut l2 = vec![0.0f32; 2400];
            let mut r2 = vec![0.0f32; 2400];
            eng.process_block(&mut l2, &mut r2);
            // Goertzel energy at open A2 (110 Hz) right after release (0..18 ms) should be measurable & clean
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            let w = crate::math::TWO_PI * 110.0 / sr;
            for i in 0..864 {
                re += l2[i] * crate::math::cos_f32(w * i as f32);
                im += l2[i] * crate::math::sin_f32(w * i as f32);
            }
            let open_mag = (re * re + im * im).sqrt() / 864.0;
            assert!(
                open_mag > 1e-4,
                "open-string release puff should carry open A2 (110 Hz) touch energy: mag={}",
                open_mag
            );
        }

        // 6. Jot 8ch FDN room reverb: high frequencies decay smoothly faster than low-mids with zero comb buzz
        {
            let mut eng = new_boxed_engine(&PROFILE_STEEL_DREADNOUGHT);
            eng.prepare(sr, 128);
            eng.reset(1006);
            eng.set_plain_parameter(GuitarParamId::RoomMix, 0.80);
            eng.set_plain_parameter(GuitarParamId::RoomSize, 0.72);
            eng.handle_event(GuitarEvent::NoteOn {
                event_id: 1,
                pitch_semitones: 64.0,
                velocity: 0.85,
                articulation: Articulation::Staccato,
                string: Some(1),
                fret: Some(0),
                pick_direction: PickDirection::Down,
                harmonic_node: 0,
            });
            let mut l = vec![0.0f32; 38_400];
            let mut r = vec![0.0f32; 38_400];
            eng.process_block(&mut l, &mut r);
            // Measure L vs R decorrelation and smoothness in late tail [16000..32000]
            let mut lr_dot = 0.0f32;
            let mut ll = 0.0f32;
            let mut rr = 0.0f32;
            for i in 16_000..32_000 {
                lr_dot += l[i] * r[i];
                ll += l[i] * l[i];
                rr += r[i] * r[i];
            }
            let corr = lr_dot / ((ll * rr).sqrt() + 1e-12);
            assert!(
                ll > 1e-6 && rr > 1e-6 && corr.abs() < 0.85,
                "8ch orthogonal Jot FDN tail should be spacious & decorrelated: ll={} rr={} corr={}",
                ll, rr, corr
            );
        }
    }

    fn play_slide(eng: &mut GuitarEngine, seconds: usize) -> Vec<f32> {
        let on = |event_id, pitch_semitones, articulation| GuitarEvent::NoteOn {
            event_id,
            pitch_semitones,
            velocity: 0.8,
            articulation,
            string: Some(6),
            fret: None,
            pick_direction: PickDirection::Down,
            harmonic_node: 0,
        };
        let mut sound = Vec::new();
        let (mut l, mut r) = ([0.0f32; 128], [0.0f32; 128]);
        for block in 0..seconds * 375 {
            match block {
                0 => eng.handle_event(on(1, 43.0, Articulation::Normal)),
                100 => eng.handle_event(on(2, 50.0, Articulation::Slide)),
                200 => eng.handle_event(GuitarEvent::NoteOff { event_id: 2, release_velocity: 0.5 }),
                _ => {}
            }
            eng.process_block(&mut l, &mut r);
            sound.extend_from_slice(&l);
        }
        sound
    }

    #[test]
    fn test_parts_made_in_place_play_like_new_ones() {
        let mut new = new_boxed_engine(&PROFILE_STEEL_DREADNOUGHT);
        new.prepare(48_000.0, 128);
        let mut in_place = new_boxed_engine(&PROFILE_STEEL_DREADNOUGHT);
        // Leaves something behind in every part.
        in_place.prepare(48_000.0, 128);
        play_slide(&mut in_place, 1);
        for (i, s) in in_place.strings.iter_mut().enumerate() {
            s.init(i);
        }
        in_place.body.init();
        in_place.prepare(48_000.0, 128);
        in_place.reset(0x1234);
        new.reset(0x1234);
        assert!((new.strings[1].current_pitch() - in_place.strings[1].current_pitch()).abs() < 1e-6);
        assert_eq!(play_slide(&mut new, 1), play_slide(&mut in_place, 1));
        assert!((new.strings[5].current_pitch() - 50.0).abs() < 0.5);
    }

    #[test]
    fn test_string_sleeps_after_a_slide_without_squeak() {
        let mut eng = new_boxed_engine(&PROFILE_STEEL_DREADNOUGHT);
        eng.prepare(48_000.0, 128);
        eng.set_plain_parameter(GuitarParamId::SqueakLevel, 0.0);
        play_slide(&mut eng, 20);
        assert!(!eng.strings[5].active);
    }
}
