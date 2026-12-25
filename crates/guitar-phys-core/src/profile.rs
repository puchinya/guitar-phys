pub const STRING_COUNT: usize = 6;
pub const BODY_MODE_COUNT: usize = 24;
pub const BODY_SIMD_GROUPS: usize = BODY_MODE_COUNT / 4;

/// Back & side tonewood material selection (ABI parameter ID 36: `body_wood`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum BodyWood {
    /// Indian Rosewood: deep Helmholtz A0 low end, subtle mid-scoop, complex sparkling overtones.
    Rosewood = 0,
    /// Mahogany: dry, punchy woody midrange (~620 Hz), tighter low end, focused fundamental clarity.
    Mahogany = 1,
}

impl BodyWood {
    pub fn from_index(idx: i32) -> Self {
        match idx {
            1 => Self::Mahogany,
            _ => Self::Rosewood,
        }
    }
}

/// Acoustic string wrap alloy selection (ABI parameter ID 37: `string_material`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum StringMaterial {
    /// Phosphor Bronze (92/8 Cu-Sn + P): warm, rich, balanced midrange with smooth silky upper harmonics.
    PhosphorBronze = 0,
    /// 80/20 Bronze (80/20 Cu-Zn): brighter, snappier attack transient with crisp bell-like 2.5-6 kHz sparkle.
    Bronze8020 = 1,
}

impl StringMaterial {
    pub fn from_index(idx: i32) -> Self {
        match idx {
            1 => Self::Bronze8020,
            _ => Self::PhosphorBronze,
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct StringProfile {
    pub inharmonicity_b: f32,
    pub decay_y_sec: f32,
    pub decay_x_sec: f32,
    pub hf_loss_y: f32,
    pub hf_loss_x: f32,
    pub pol_detune_cents: f32,
    pub pol_coupling: f32,
    pub bridge_admittance: f32,
    pub wound_factor: f32,
    pub relative_gain: f32,
}

#[derive(Copy, Clone, Debug)]
pub struct ExcitationProfile {
    pub pick_pulse_ms_soft: f32,
    pub pick_pulse_ms_hard: f32,
    pub pick_lpf_hz_soft: f32,
    pub pick_lpf_hz_hard: f32,
    pub pick_noise_gain: f32,
    pub finger_pulse_ms: f32,
    pub finger_lpf_hz: f32,
    pub nail_transient_gain: f32,
    pub repluck_damp_ms: f32,
    pub down_pol_y_ratio: f32,
    pub up_pol_y_ratio: f32,
    pub pitch_glide_max_cents: f32,
    pub squeak_freq_hz: f32,
    pub squeak_q: f32,
}

#[derive(Copy, Clone, Debug)]
pub struct BridgeProfile {
    pub sympathetic_return: f32,
    pub direct_feed_gain: f32,
    pub body_drive_gain: f32,
    pub residual_lpf_hz: f32,
    pub residual_gain: f32,
}

#[derive(Copy, Clone, Debug)]
pub struct BodyProfile {
    pub mode_freq_hz: [f32; BODY_MODE_COUNT],
    pub mode_q: [f32; BODY_MODE_COUNT],
    pub mode_gain: [f32; BODY_MODE_COUNT],
    pub mode_pan: [f32; BODY_MODE_COUNT],
    pub hole_mic_weight: [f32; BODY_MODE_COUNT],
    pub neck_mic_weight: [f32; BODY_MODE_COUNT],
}

#[derive(Copy, Clone, Debug)]
pub struct GuitarProfile {
    pub id: u32,
    pub strings: [StringProfile; STRING_COUNT],
    pub excitation: ExcitationProfile,
    pub bridge: BridgeProfile,
    pub body: BodyProfile,
}
