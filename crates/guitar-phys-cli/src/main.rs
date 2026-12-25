mod song_guitardsl;

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use guitar_phys_core::generated_profiles::{
    PROFILE_NYLON_CLASSICAL, PROFILE_STEEL_BRIGHT_PICK, PROFILE_STEEL_DREADNOUGHT,
    PROFILE_STEEL_FINGERSTYLE,
};
use guitar_phys_core::math::Rng;
use guitar_phys_core::profile::GuitarProfile;
use guitar_phys_core::string_wg::{Articulation, PickDirection};
use guitar_phys_core::strum::{chord_change_lift_sec, plan_strum, StrumParams, StrumStroke};
use guitar_phys_core::{BodyWood, GuitarEngine, GuitarEvent, GuitarParamId, StringMaterial};

pub(crate) const SAMPLE_RATE: f32 = 48_000.0;
const BLOCK_SIZE: usize = 128;

// Standard tuning open MIDI: index 0 = string 1 (E4) .. index 5 = string 6 (E2)
pub(crate) const OPEN_STD: [f32; 6] = [64.0, 59.0, 55.0, 50.0, 45.0, 40.0];

struct ScheduledEvent {
    sample: usize,
    event: GuitarEvent,
}

pub(crate) struct Timeline {
    events: Vec<ScheduledEvent>,
    next_id: u64,
    active_ids: [Option<u64>; 6],
    active_frets: [Option<i32>; 6],
}

impl Timeline {
    pub(crate) fn new() -> Self {
        Self {
            events: Vec::new(),
            next_id: 1,
            active_ids: [None; 6],
            active_frets: [None; 6],
        }
    }

    pub(crate) fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn sec_to_sample(sec: f32) -> usize {
        (sec.max(0.0) * SAMPLE_RATE).round() as usize
    }

    pub(crate) fn push_sec(&mut self, sec: f32, event: GuitarEvent) {
        self.events.push(ScheduledEvent {
            sample: Self::sec_to_sample(sec),
            event,
        });
    }

    /// Trigger one physical string note `(string 1..=6, fret 0..=24)`.
    pub(crate) fn note(
        &mut self,
        start_sec: f32,
        dur_sec: Option<f32>,
        string: u8,
        fret: i32,
        vel: f32,
        art: Articulation,
        dir: PickDirection,
    ) -> u64 {
        let id = self.alloc_id();
        let pitch = OPEN_STD[(string - 1) as usize] + (fret as f32);
        self.push_sec(
            start_sec,
            GuitarEvent::NoteOn {
                event_id: id,
                pitch_semitones: pitch,
                velocity: vel,
                articulation: art,
                string: Some(string),
                fret: Some(fret),
                pick_direction: dir,
                harmonic_node: 0,
            },
        );
        if let Some(d) = dur_sec {
            self.push_sec(
                start_sec + d,
                GuitarEvent::NoteOff {
                    event_id: id,
                    release_velocity: 0.4,
                },
            );
        }
        id
    }

    /// Human-simulated chord strum driven by `StrumParams` (tempo-synced speed, wrist acceleration curve,
    /// velocity-to-speed & pick-position coupling, treble-focused upstrokes, and barre chord lift gap).
    pub(crate) fn strum_human(
        &mut self,
        start_sec: f32,
        params: &StrumParams,
        stroke: &StrumStroke,
        rng: &mut Rng,
    ) {
        if stroke.voicing != self.active_frets {
            let lift = chord_change_lift_sec(params, stroke.bpm, stroke.voicing);
            let release_t = (start_sec - lift).max(0.0);
            for idx in 0..6 {
                if let Some(old_id) = self.active_ids[idx] {
                    if stroke.voicing[idx].is_none() || stroke.voicing[idx] != self.active_frets[idx] {
                        self.push_sec(
                            release_t,
                            GuitarEvent::NoteOff {
                                event_id: old_id,
                                release_velocity: 0.45,
                            },
                        );
                        self.active_ids[idx] = None;
                    }
                }
            }
            self.active_frets = stroke.voicing;
        }

        let plan = plan_strum(params, stroke, rng);
        let eff_pos = (0.20 + plan.pick_position_delta).clamp(0.05, 0.50);
        let norm_pos = ((eff_pos - 0.05) / 0.45).clamp(0.0, 1.0);
        self.push_sec(
            (start_sec - 0.003).max(0.0),
            GuitarEvent::ControllerPickPosition(norm_pos),
        );
        for hit in plan.as_slice() {
            let id = self.note(
                (start_sec + hit.offset_sec).max(0.0),
                None,
                hit.string,
                hit.fret,
                hit.velocity,
                stroke.articulation,
                hit.direction,
            );
            self.active_ids[hit.voicing_idx] = Some(id);
        }
    }

    /// Strum a 6-string voicing `[s6, s5, s4, s3, s2, s1]` (`None` = muted string).
    /// Mutes previously ringing strings that become `'x'` or change fret on chord changes,
    /// and targets top 4 treble strings on upstrokes like a real acoustic guitarist.
    pub(crate) fn strum(
        &mut self,
        start_sec: f32,
        voicing_s6_to_s1: [Option<i32>; 6],
        down: bool,
        vel: f32,
        spread_ms: f32,
        art: Articulation,
    ) {
        if voicing_s6_to_s1 != self.active_frets {
            let release_t = (start_sec - 0.014).max(0.0);
            for idx in 0..6 {
                if let Some(old_id) = self.active_ids[idx] {
                    if voicing_s6_to_s1[idx].is_none() || voicing_s6_to_s1[idx] != self.active_frets[idx] {
                        self.push_sec(
                            release_t,
                            GuitarEvent::NoteOff {
                                event_id: old_id,
                                release_velocity: 0.45,
                            },
                        );
                        self.active_ids[idx] = None;
                    }
                }
            }
            self.active_frets = voicing_s6_to_s1;
        }

        let order: [usize; 6] = if down {
            [0, 1, 2, 3, 4, 5] // s6 -> s1
        } else {
            [5, 4, 3, 2, 1, 0] // s1 -> s6
        };
        let max_strings = if !down && art != Articulation::Brush { 4 } else { 6 };
        let mut step = 0usize;
        for &idx in &order {
            if step >= max_strings {
                break;
            }
            let string_num = (6 - idx) as u8;
            if let Some(fret) = voicing_s6_to_s1[idx] {
                let dt = (step as f32) * spread_ms * 0.001;
                // Natural velocity shaping: up-strokes emphasize treble strings
                let string_vel_weight = if down {
                    1.0 - 0.035 * (step as f32)
                } else {
                    0.96 - 0.11 * (step as f32)
                };
                let dir = if down {
                    PickDirection::Down
                } else {
                    PickDirection::Up
                };
                let id = self.note(
                    start_sec + dt,
                    None,
                    string_num,
                    fret,
                    (vel * string_vel_weight).clamp(0.15, 1.0),
                    art,
                    dir,
                );
                self.active_ids[idx] = Some(id);
                step += 1;
            }
        }
    }

    pub(crate) fn damper(&mut self, sec: f32) {
        self.push_sec(sec, GuitarEvent::ControllerDamper(1.0));
        self.push_sec(sec + 0.015, GuitarEvent::ControllerDamper(0.0));
        self.active_ids = [None; 6];
    }

    pub(crate) fn render(
        mut self,
        profile: &'static GuitarProfile,
        setup: impl FnOnce(&mut GuitarEngine),
        total_sec: f32,
    ) -> (Vec<f32>, Vec<f32>) {
        self.events.sort_by_key(|e| e.sample);
        let mut engine = GuitarEngine::new(profile);
        engine.prepare(SAMPLE_RATE, BLOCK_SIZE);
        setup(&mut engine);

        let total_samples = Self::sec_to_sample(total_sec);
        let mut out_l = vec![0.0f32; total_samples];
        let mut out_r = vec![0.0f32; total_samples];

        let mut ei = 0usize;
        let mut pos = 0usize;
        while pos < total_samples {
            while ei < self.events.len() && self.events[ei].sample <= pos {
                engine.handle_event(self.events[ei].event);
                ei += 1;
            }
            let next_ev = if ei < self.events.len() {
                self.events[ei].sample
            } else {
                total_samples
            };
            let seg_end = next_ev.min(pos + BLOCK_SIZE).min(total_samples).max(pos + 1);
            engine.process_block(&mut out_l[pos..seg_end], &mut out_r[pos..seg_end]);
            pos = seg_end;
        }
        (out_l, out_r)
    }
}

fn write_wav_stereo_16(path: &Path, l: &[f32], r: &[f32]) -> std::io::Result<()> {
    let n = l.len().min(r.len());
    let data_bytes = (n * 4) as u32;
    let riff_size = 36 + data_bytes;
    let mut w = BufWriter::new(File::create(path)?);
    w.write_all(b"RIFF")?;
    w.write_all(&riff_size.to_le_bytes())?;
    w.write_all(b"WAVE")?;
    w.write_all(b"fmt ")?;
    w.write_all(&16u32.to_le_bytes())?;
    w.write_all(&1u16.to_le_bytes())?; // PCM
    w.write_all(&2u16.to_le_bytes())?; // stereo
    w.write_all(&(SAMPLE_RATE as u32).to_le_bytes())?;
    w.write_all(&((SAMPLE_RATE as u32) * 4).to_le_bytes())?;
    w.write_all(&4u16.to_le_bytes())?;
    w.write_all(&16u16.to_le_bytes())?;
    w.write_all(b"data")?;
    w.write_all(&data_bytes.to_le_bytes())?;
    // Deterministic TPDF (+/-1 LSB triangular) dither eliminates 16-bit quantization buzz during quiet fadeouts
    let mut dither_rng = Rng::new(0xD174_E826_4800_1616);
    for i in 0..n {
        let dl = (dither_rng.next_bipolar() + dither_rng.next_bipolar()) * 0.5;
        let dr = (dither_rng.next_bipolar() + dither_rng.next_bipolar()) * 0.5;
        let sl = (l[i].clamp(-1.0, 1.0) * 32766.0 + dl).round().clamp(-32767.0, 32767.0) as i16;
        let sr = (r[i].clamp(-1.0, 1.0) * 32766.0 + dr).round().clamp(-32767.0, 32767.0) as i16;
        w.write_all(&sl.to_le_bytes())?;
        w.write_all(&sr.to_le_bytes())?;
    }
    w.flush()
}

pub(crate) fn save_and_report(dir: &Path, name: &str, l: &[f32], r: &[f32]) {
    let path = dir.join(name);
    write_wav_stereo_16(&path, l, r).expect("write wav");
    let mut peak = 0.0f32;
    let mut sum_sq = 0.0f64;
    let mut sum_dc = 0.0f64;
    let mut non_finite = 0usize;
    for (&a, &b) in l.iter().zip(r.iter()) {
        if !a.is_finite() || !b.is_finite() {
            non_finite += 1;
            continue;
        }
        peak = peak.max(a.abs()).max(b.abs());
        sum_sq += (a as f64) * (a as f64) + (b as f64) * (b as f64);
        sum_dc += (a as f64) + (b as f64);
    }
    let count = (l.len() * 2).max(1) as f64;
    let rms = (sum_sq / count).sqrt();
    let rms_db = if rms > 1e-9 { 20.0 * rms.log10() } else { -180.0 };
    let peak_db = if peak > 1e-9 { 20.0 * (peak as f64).log10() } else { -180.0 };
    let dc = sum_dc / count;
    println!(
        "{:<34} dur={:4.1}s peak={:+6.2} dBFS rms={:+6.2} dBFS dc={:+.5} non_finite={}",
        name,
        l.len() as f32 / SAMPLE_RATE,
        peak_db,
        rms_db,
        dc,
        non_finite
    );
}

fn render_01_open_strings_and_scale(out_dir: &Path) {
    let mut tl = Timeline::new();
    // 6 open strings ringing together (s6 -> s1)
    for (i, s) in [6u8, 5, 4, 3, 2, 1].iter().enumerate() {
        tl.note(
            0.15 + (i as f32) * 0.55,
            None,
            *s,
            0,
            0.80,
            Articulation::LetRing,
            PickDirection::Down,
        );
    }
    tl.damper(4.2);

    // Velocity progression on D3 (string 4 open): pp -> mp -> mf -> ff
    for (i, &vel) in [0.25f32, 0.50, 0.75, 0.98].iter().enumerate() {
        tl.note(
            4.5 + (i as f32) * 0.65,
            Some(0.58),
            4,
            0,
            vel,
            Articulation::Normal,
            PickDirection::Down,
        );
    }

    // C major scale across positions (string 5 fret 3 -> string 1 fret 8)
    let scale: [(u8, i32); 9] = [
        (5, 3), (4, 0), (4, 2), (4, 3), (3, 0), (3, 2), (2, 0), (2, 1), (1, 0),
    ];
    for (i, &(s, f)) in scale.iter().enumerate() {
        let dir = if i % 2 == 0 {
            PickDirection::Down
        } else {
            PickDirection::Up
        };
        let dur = if i == scale.len() - 1 { None } else { Some(0.32) };
        tl.note(7.4 + (i as f32) * 0.34, dur, s, f, 0.78, Articulation::Normal, dir);
    }

    let (l, r) = tl.render(&PROFILE_STEEL_DREADNOUGHT, |_| {}, 12.2);
    save_and_report(out_dir, "01_open_strings_and_scale.wav", &l, &r);
}

fn render_02_acoustic_8beat_strum(out_dir: &Path, strum_params: StrumParams) {
    let mut tl = Timeline::new();
    let mut strum_rng = Rng::new(0x0208_BE47_1040);
    let bpm = 104.0f32;
    let eighth = 30.0 / bpm;

    // Real guitar voicings [s6, s5, s4, s3, s2, s1]
    let c_maj = [None, Some(3), Some(2), Some(0), Some(1), Some(0)];
    let g_maj = [Some(3), Some(2), Some(0), Some(0), Some(0), Some(3)];
    let a_min = [None, Some(0), Some(2), Some(2), Some(1), Some(0)];
    let f_maj = [Some(1), Some(3), Some(3), Some(2), Some(1), Some(1)];

    let prog = [c_maj, g_maj, a_min, f_maj, c_maj, g_maj, c_maj];
    let mut t = 0.20f32;

    let make_stroke = |voicing, down, velocity, duration_beats, articulation, is_arp| StrumStroke {
        voicing,
        down,
        velocity,
        bpm,
        duration_beats,
        articulation,
        is_arp,
        is_fermata: false,
        soft_thumb: false,
    };

    for (bar_idx, &chord) in prog.iter().enumerate() {
        if bar_idx == prog.len() - 1 {
            // Final ringing bar with gentle arpeggiated roll
            let s = make_stroke(chord, true, 0.86, 4.0, Articulation::LetRing, true);
            tl.strum_human(t, &strum_params, &s, &mut strum_rng);
            t += eighth * 8.0;
            break;
        }
        // Classic 8-beat strum pattern: D - D U - U D U (with brush on beat 4 on odd bars)
        tl.strum_human(t, &strum_params, &make_stroke(chord, true, 0.90, 1.0, Articulation::Accent, false), &mut strum_rng);
        tl.strum_human(t + eighth * 2.0, &strum_params, &make_stroke(chord, true, 0.78, 0.5, Articulation::Normal, false), &mut strum_rng);
        tl.strum_human(t + eighth * 3.0, &strum_params, &make_stroke(chord, false, 0.68, 1.0, Articulation::Normal, false), &mut strum_rng);
        tl.strum_human(t + eighth * 5.0, &strum_params, &make_stroke(chord, false, 0.70, 0.5, Articulation::Normal, false), &mut strum_rng);
        if bar_idx % 2 == 1 {
            tl.strum_human(t + eighth * 6.0, &strum_params, &make_stroke(chord, true, 0.76, 0.5, Articulation::Brush, false), &mut strum_rng);
        } else {
            tl.strum_human(t + eighth * 6.0, &strum_params, &make_stroke(chord, true, 0.82, 0.5, Articulation::Normal, false), &mut strum_rng);
        }
        tl.strum_human(t + eighth * 7.0, &strum_params, &make_stroke(chord, false, 0.66, 0.5, Articulation::Normal, false), &mut strum_rng);
        if bar_idx == 3 {
            tl.damper(t + eighth * 7.75);
        }
        t += eighth * 8.0;
    }

    let (l, r) = tl.render(&PROFILE_STEEL_DREADNOUGHT, |_| {}, t + 2.2);
    save_and_report(out_dir, "02_acoustic_8beat_strum.wav", &l, &r);
}

fn render_03_fingerstyle_arpeggio(out_dir: &Path) {
    let mut tl = Timeline::new();
    let bpm = 86.0f32;
    let eighth = 30.0 / bpm;
    let mut t = 0.20f32;

    // Em -> C -> G -> D/F# -> Em
    // Each bar: thumb bass + finger pattern (p - i - m - a - m - i - m - i)
    let bars: [(u8, i32, [(u8, i32); 7]); 4] = [
        // Em: 6f0 bass, 4f2, 3f0, 2f0, 1f0
        (6, 0, [(4, 2), (3, 0), (2, 0), (1, 0), (2, 0), (3, 0), (2, 0)]),
        // C: 5f3 bass, 4f2, 3f0, 2f1, 1f0
        (5, 3, [(4, 2), (3, 0), (2, 1), (1, 0), (2, 1), (3, 0), (2, 1)]),
        // G: 6f3 bass, 4f0, 3f0, 2f0, 1f3
        (6, 3, [(4, 0), (3, 0), (2, 0), (1, 3), (2, 0), (3, 0), (2, 0)]),
        // D/F#: 6f2 bass, 4f0, 3f2, 2f3, 1f2
        (6, 2, [(4, 0), (3, 2), (2, 3), (1, 2), (2, 3), (3, 2), (2, 3)]),
    ];

    for (bass_s, bass_f, pattern) in bars {
        tl.note(t, None, bass_s, bass_f, 0.82, Articulation::LetRing, PickDirection::Thumb);
        for (i, &(s, f)) in pattern.iter().enumerate() {
            let vel = if i == 3 { 0.76 } else { 0.64 };
            tl.note(
                t + eighth * ((i + 1) as f32),
                None,
                s,
                f,
                vel,
                Articulation::LetRing,
                PickDirection::Finger,
            );
        }
        t += eighth * 8.0;
    }

    // Final Em chord softly rolled with thumb
    let em = [Some(0), Some(2), Some(2), Some(0), Some(0), Some(0)];
    tl.strum(t, em, true, 0.72, 22.0, Articulation::LetRing);

    let (l, r) = tl.render(
        &PROFILE_STEEL_FINGERSTYLE,
        |eng| {
            eng.set_plain_parameter(GuitarParamId::FingerMix, 0.86);
            eng.set_plain_parameter(GuitarParamId::PickPosition, 0.28);
            eng.set_plain_parameter(GuitarParamId::SympatheticLevel, 0.36);
        },
        t + 3.4,
    );
    save_and_report(out_dir, "03_fingerstyle_arpeggio.wav", &l, &r);
}

fn render_04_palm_mute_and_cutting(out_dir: &Path) {
    let mut tl = Timeline::new();
    let bpm = 112.0f32;
    let eighth = 30.0 / bpm;
    let mut t = 0.20f32;

    let e5 = [Some(0), Some(2), Some(2), None, None, None];
    let g5 = [Some(3), Some(5), Some(5), None, None, None];
    let a5 = [None, Some(0), Some(2), Some(2), None, None];
    let em_full = [Some(0), Some(2), Some(2), Some(0), Some(0), Some(0)];

    // Bar 1-2: Palm-muted 8th chug with open accents on beats 2.5 and 4
    for chord in [e5, g5] {
        for i in 0..8 {
            let open_hit = i == 3 || i == 6;
            let art = if open_hit {
                Articulation::Accent
            } else {
                Articulation::PalmMute
            };
            let vel = if open_hit { 0.92 } else { 0.78 };
            tl.strum(t + (i as f32) * eighth, chord, true, vel, 3.0, art);
        }
        t += eighth * 8.0;
    }

    // Bar 3: Funky brush + staccato + explicit mute (.m)
    tl.strum(t, a5, true, 0.90, 4.0, Articulation::Accent);
    tl.damper(t + eighth * 1.4);
    tl.strum(t + eighth * 2.0, em_full, true, 0.76, 2.5, Articulation::Brush);
    tl.strum(t + eighth * 2.5, em_full, false, 0.72, 2.5, Articulation::Brush);
    tl.strum(t + eighth * 3.0, em_full, true, 0.92, 4.5, Articulation::Accent);
    tl.damper(t + eighth * 5.0);
    tl.strum(t + eighth * 6.0, e5, true, 0.80, 3.0, Articulation::PalmMute);
    tl.strum(t + eighth * 7.0, e5, true, 0.85, 3.0, Articulation::PalmMute);
    t += eighth * 8.0;

    // Final Em hit
    tl.strum(t, em_full, true, 0.94, 6.0, Articulation::LetRing);

    let (l, r) = tl.render(
        &PROFILE_STEEL_BRIGHT_PICK,
        |eng| {
            eng.set_plain_parameter(GuitarParamId::PickPosition, 0.14);
            eng.set_plain_parameter(GuitarParamId::PickHardness, 0.78);
            eng.set_plain_parameter(GuitarParamId::PalmMuteDepth, 0.80);
        },
        t + 2.4,
    );
    save_and_report(out_dir, "04_palm_mute_and_cutting.wav", &l, &r);
}

fn render_05_techniques_showcase(out_dir: &Path) {
    let mut tl = Timeline::new();
    let mut t = 0.20f32;

    // 1. Hammer-on & Pull-off legato on string 3 (G3: 0 -> H2 -> H4 -> P2 -> P0)
    tl.note(t, None, 3, 0, 0.84, Articulation::Normal, PickDirection::Down);
    tl.note(t + 0.30, None, 3, 2, 0.80, Articulation::Hammer, PickDirection::Auto);
    tl.note(t + 0.60, None, 3, 4, 0.82, Articulation::Hammer, PickDirection::Auto);
    tl.note(t + 0.95, None, 3, 2, 0.76, Articulation::Pull, PickDirection::Auto);
    tl.note(t + 1.25, Some(0.55), 3, 0, 0.74, Articulation::Pull, PickDirection::Auto);
    t += 2.2;

    // 2. Slide up & down on wound string 4 (D3: fret 2 -> slide 7 -> slide 5 -> gliss 2) with string squeak
    tl.note(t, None, 4, 2, 0.86, Articulation::Normal, PickDirection::Down);
    tl.note(t + 0.35, None, 4, 7, 0.82, Articulation::Slide, PickDirection::Auto);
    tl.note(t + 0.90, None, 4, 5, 0.78, Articulation::Slide, PickDirection::Auto);
    tl.note(t + 1.35, Some(0.50), 4, 2, 0.76, Articulation::Gliss, PickDirection::Auto);
    t += 2.2;

    // 3. Whole-step Bend (+2 semitones) + Vibrato on string 2 fret 8 (G4 -> A4 -> vibrato -> release)
    let bend_id = tl.note(t, Some(1.90), 2, 8, 0.88, Articulation::Bend, PickDirection::Down);
    // Smooth bend curve over 180 ms
    for step in 1..=18 {
        let frac = (step as f32) / 18.0;
        let semi = 2.0 * (0.5 - 0.5 * (std::f32::consts::PI * frac).cos());
        tl.push_sec(
            t + 0.16 + frac * 0.18,
            GuitarEvent::PitchBend {
                event_id: bend_id,
                semitones: semi,
            },
        );
    }
    // Vibrato at peak
    tl.push_sec(
        t + 0.42,
        GuitarEvent::Vibrato {
            event_id: bend_id,
            depth_norm: 0.85,
        },
    );
    // Bend release back to 0
    for step in 1..=12 {
        let frac = (step as f32) / 12.0;
        tl.push_sec(
            t + 1.25 + frac * 0.14,
            GuitarEvent::PitchBend {
                event_id: bend_id,
                semitones: 2.0 * (1.0 - frac),
            },
        );
    }
    tl.push_sec(
        t + 1.25,
        GuitarEvent::Vibrato {
            event_id: bend_id,
            depth_norm: 0.0,
        },
    );
    t += 2.3;

    // 4. Natural Harmonics (12F on strings 6, 4, 3, 2, 1 + 7F on string 3)
    let harm_notes: [(u8, i32); 5] = [(6, 12), (4, 12), (3, 12), (2, 12), (3, 7)];
    for (i, &(s, node)) in harm_notes.iter().enumerate() {
        let id = tl.alloc_id();
        let open_p = OPEN_STD[(s - 1) as usize];
        tl.push_sec(
            t + (i as f32) * 0.42,
            GuitarEvent::NoteOn {
                event_id: id,
                pitch_semitones: open_p,
                velocity: 0.82,
                articulation: Articulation::Harmonic,
                string: Some(s),
                fret: Some(node),
                pick_direction: PickDirection::Finger,
                harmonic_node: node,
            },
        );
    }
    t += 3.2;

    // 5. Dead notes (x) + Brush + Mute (.m)
    tl.note(t, None, 6, 3, 0.85, Articulation::DeadNote, PickDirection::Down);
    tl.note(t + 0.18, None, 5, 3, 0.80, Articulation::DeadNote, PickDirection::Up);
    let g_maj = [Some(3), Some(2), Some(0), Some(0), Some(0), Some(3)];
    tl.strum(t + 0.36, g_maj, true, 0.88, 5.0, Articulation::Normal);
    tl.damper(t + 0.90);

    let (l, r) = tl.render(
        &PROFILE_STEEL_DREADNOUGHT,
        |eng| {
            eng.set_plain_parameter(GuitarParamId::SqueakLevel, 0.45);
        },
        t + 1.6,
    );
    save_and_report(out_dir, "05_techniques_showcase.wav", &l, &r);
}

fn render_07_classic_16beat_strum(out_dir: &Path, strum_params: StrumParams) {
    let mut tl = Timeline::new();
    let mut strum_rng = Rng::new(0x0716_BE47_0960);
    let bpm = 96.0f32;
    let sixteenth = 15.0 / bpm;

    // Warm open & barre voicings [s6, s5, s4, s3, s2, s1]
    let g_maj  = [Some(3), Some(2), Some(0), Some(0), Some(3), Some(3)];
    let d_fshp = [Some(2), Some(0), Some(0), Some(2), Some(3), Some(2)];
    let em7    = [Some(0), Some(2), Some(2), Some(0), Some(3), Some(3)];
    let bm7    = [None,    Some(2), Some(4), Some(2), Some(3), Some(2)];
    let cadd9  = [None,    Some(3), Some(2), Some(0), Some(3), Some(3)];
    let g_b    = [None,    Some(2), Some(0), Some(0), Some(3), Some(3)];
    let am7    = [None,    Some(0), Some(2), Some(0), Some(1), Some(0)];
    let dsus4  = [None,    None,    Some(0), Some(2), Some(3), Some(3)];
    let d_maj  = [None,    None,    Some(0), Some(2), Some(3), Some(2)];

    // Classic J-Pop / Folk 16-beat strum (strict alternating right-hand 16th pendulum: even=D, odd=U):
    // Grid: 1 e & a | 2 e & a | 3 e & a | 4 e & a
    // Hits: D - - - | D - D U | - U D U | D - D U
    //       0         4   6 7     9 10 11 12  14 15
    let pattern: [(usize, bool, f32, f32, Articulation); 10] = [
        (0,  true,  0.90, 1.00, Articulation::Accent),
        (4,  true,  0.80, 0.50, Articulation::Normal),
        (6,  true,  0.74, 0.25, Articulation::Normal),
        (7,  false, 0.72, 0.50, Articulation::Normal), // ties across beat 3!
        (9,  false, 0.76, 0.25, Articulation::Accent), // signature 16-beat 3e syncopated upstroke
        (10, true,  0.72, 0.25, Articulation::Normal),
        (11, false, 0.66, 0.25, Articulation::Normal),
        (12, true,  0.84, 0.50, Articulation::Accent), // warm beat-4 backbeat anchor
        (14, true,  0.74, 0.25, Articulation::Normal),
        (15, false, 0.68, 0.25, Articulation::Normal),
    ];

    let bars: [([Option<i32>; 6], Option<[Option<i32>; 6]>); 8] = [
        (g_maj,  None),
        (d_fshp, None),
        (em7,    None),
        (bm7,    None),
        (cadd9,  None),
        (g_b,    None),
        (am7,    None),
        (dsus4,  Some(d_maj)), // split bar on bar 8: beats 1-2 Dsus4 -> beats 3-4 D
    ];

    let mut t = 0.25f32;
    for (bar_idx, &(ch1, ch2)) in bars.iter().enumerate() {
        let dyn_scale = if bar_idx < 4 { 0.94 } else { 1.02 };
        for &(step, down, vel, dur_beats, art) in &pattern {
            let voicing = if step >= 8 { ch2.unwrap_or(ch1) } else { ch1 };
            let stroke = StrumStroke {
                voicing,
                down,
                velocity: (vel * dyn_scale).clamp(0.40, 0.98),
                bpm,
                duration_beats: dur_beats,
                articulation: art,
                is_arp: false,
                is_fermata: false,
                soft_thumb: false,
            };
            tl.strum_human(t + (step as f32) * sixteenth, &strum_params, &stroke, &mut strum_rng);
        }
        t += sixteenth * 16.0;
    }

    // Lush final ringing G chord gently arpeggiated across all 6 strings
    let final_stroke = StrumStroke {
        voicing: g_maj,
        down: true,
        velocity: 0.84,
        bpm,
        duration_beats: 4.0,
        articulation: Articulation::LetRing,
        is_arp: true,
        is_fermata: true,
        soft_thumb: false,
    };
    tl.strum_human(t, &strum_params, &final_stroke, &mut strum_rng);

    let (l, r) = tl.render(
        &PROFILE_STEEL_DREADNOUGHT,
        |eng| {
            eng.set_plain_parameter(GuitarParamId::PickPosition, 0.24);
            eng.set_plain_parameter(GuitarParamId::PickHardness, 0.48);
            eng.set_plain_parameter(GuitarParamId::PickNoise, 0.14);
            eng.set_plain_parameter(GuitarParamId::SqueakLevel, 0.08);
            eng.set_plain_parameter(GuitarParamId::SympatheticLevel, 0.42);
            eng.set_plain_parameter(GuitarParamId::BodyAirResonance, 0.72);
            eng.set_plain_parameter(GuitarParamId::BodyBrightness, 0.58);
            eng.set_plain_parameter(GuitarParamId::StereoWidth, 0.56);
        },
        t + 3.6,
    );
    save_and_report(out_dir, "07_classic_16beat_strum.wav", &l, &r);
}

fn render_08_classic_8beat_syncopation(out_dir: &Path, strum_params: StrumParams) {
    let mut tl = Timeline::new();
    let mut strum_rng = Rng::new(0x0808_57C0_1160);
    let bpm = 116.0f32;
    let eighth = 30.0 / bpm;

    // Classic acoustic guitar chord progression: C -> G -> Am -> Em -> F -> C -> Dm7 -> G -> C
    let c_maj = [None,    Some(3), Some(2), Some(0), Some(1), Some(0)];
    let g_maj = [Some(3), Some(2), Some(0), Some(0), Some(0), Some(3)];
    let a_min = [None,    Some(0), Some(2), Some(2), Some(1), Some(0)];
    let e_min = [Some(0), Some(2), Some(2), Some(0), Some(0), Some(0)];
    let f_maj = [Some(1), Some(3), Some(3), Some(2), Some(1), Some(1)];
    let d_m7  = [None,    None,    Some(0), Some(2), Some(1), Some(1)];

    // Iconic 8-beat syncopation ("ジャン・ジャ・ジャカ・ウ・ジャカ"):
    // Grid: 1 & | 2 & | 3 & | 4 &
    // Hits: D - | D U | - U | D U   (beat 2& upstroke accented & tied over beat 3!)
    //       0     2 3     5   6 7
    let pattern_a: [(usize, bool, f32, f32, Articulation); 6] = [
        (0, true,  0.88, 1.0, Articulation::Accent),
        (2, true,  0.76, 0.5, Articulation::Normal),
        (3, false, 0.84, 1.0, Articulation::Accent), // iconic 2& syncopated upstroke tied across beat 3!
        (5, false, 0.70, 0.5, Articulation::Normal),
        (6, true,  0.80, 0.5, Articulation::Normal),
        (7, false, 0.68, 0.5, Articulation::Normal),
    ];
    // Chorus lift variation (bars 5-8): adds light upbeat 1& on drive bars for extra forward momentum
    let pattern_b: [(usize, bool, f32, f32, Articulation); 7] = [
        (0, true,  0.92, 0.5, Articulation::Accent),
        (1, false, 0.64, 0.5, Articulation::Normal),
        (2, true,  0.80, 0.5, Articulation::Normal),
        (3, false, 0.88, 1.0, Articulation::Accent), // accented 2& syncopation tied across beat 3!
        (5, false, 0.74, 0.5, Articulation::Normal),
        (6, true,  0.84, 0.5, Articulation::Normal),
        (7, false, 0.72, 0.5, Articulation::Normal),
    ];

    let prog = [c_maj, g_maj, a_min, e_min, f_maj, c_maj, d_m7, g_maj];
    let mut t = 0.25f32;

    for (bar_idx, &chord) in prog.iter().enumerate() {
        let hits: &[(usize, bool, f32, f32, Articulation)] = if bar_idx < 4 {
            &pattern_a
        } else {
            &pattern_b
        };
        for &(step, down, vel, dur_beats, art) in hits {
            let stroke = StrumStroke {
                voicing: chord,
                down,
                velocity: vel,
                bpm,
                duration_beats: dur_beats,
                articulation: art,
                is_arp: false,
                is_fermata: false,
                soft_thumb: false,
            };
            tl.strum_human(t + (step as f32) * eighth, &strum_params, &stroke, &mut strum_rng);
        }
        t += eighth * 8.0;
    }

    // Warm final ringing C major roll
    let final_stroke = StrumStroke {
        voicing: c_maj,
        down: true,
        velocity: 0.86,
        bpm,
        duration_beats: 4.0,
        articulation: Articulation::LetRing,
        is_arp: true,
        is_fermata: true,
        soft_thumb: false,
    };
    tl.strum_human(t, &strum_params, &final_stroke, &mut strum_rng);

    let (l, r) = tl.render(
        &PROFILE_STEEL_DREADNOUGHT,
        |eng| {
            eng.set_plain_parameter(GuitarParamId::PickPosition, 0.23);
            eng.set_plain_parameter(GuitarParamId::PickHardness, 0.50);
            eng.set_plain_parameter(GuitarParamId::PickNoise, 0.15);
            eng.set_plain_parameter(GuitarParamId::SqueakLevel, 0.08);
            eng.set_plain_parameter(GuitarParamId::SympatheticLevel, 0.42);
            eng.set_plain_parameter(GuitarParamId::BodyAirResonance, 0.72);
            eng.set_plain_parameter(GuitarParamId::BodyBrightness, 0.58);
            eng.set_plain_parameter(GuitarParamId::StereoWidth, 0.56);
        },
        t + 3.6,
    );
    save_and_report(out_dir, "08_classic_8beat_syncopation.wav", &l, &r);
}

fn render_09_warm_solo_fingerstyle(out_dir: &Path) {
    // Original warm, nostalgic single-guitar solo fingerstyle waltz (84 BPM, 3/4)
    // Inspired by intimate solo steel-string acoustic guitar recordings (thumb bass + singing melody
    // + open-string arpeggios + hammer-ons, pull-offs, warm slides, and bell harmonics on ONE guitar).
    let mut tl = Timeline::new();
    let mut rng = Rng::new(0x0950_10F1_0840);
    let bpm = 84.0f32;
    let beat = 60.0 / bpm;
    let eighth = beat * 0.5;
    let mut t = 0.28f32;

    // Helper: schedule a fingerstyle pluck with natural human micro-timing & velocity breathing
    let mut pluck = |tl: &mut Timeline, time: f32, dur: Option<f32>, s: u8, f: i32, vel: f32, art: Articulation, dir: PickDirection| {
        let dt = rng.next_bipolar() * 0.0055;
        let dv = 1.0 + rng.next_bipolar() * 0.045;
        tl.note((time + dt).max(0.0), dur, s, f, (vel * dv).clamp(0.32, 0.96), art, dir)
    };

    // Bar 1: Em9 (thumb E2 + warm rolled chord + singing melody B4 -> C5 -> B4)
    pluck(&mut tl, t, None, 6, 0, 0.78, Articulation::LetRing, PickDirection::Thumb);
    pluck(&mut tl, t + 0.014, None, 4, 2, 0.56, Articulation::LetRing, PickDirection::Finger);
    pluck(&mut tl, t + 0.026, None, 3, 0, 0.60, Articulation::LetRing, PickDirection::Finger);
    pluck(&mut tl, t + 0.038, None, 1, 2, 0.78, Articulation::LetRing, PickDirection::Finger); // F#4
    pluck(&mut tl, t + eighth * 1.0, None, 2, 0, 0.52, Articulation::LetRing, PickDirection::Finger);
    pluck(&mut tl, t + eighth * 2.0, None, 1, 3, 0.80, Articulation::Hammer, PickDirection::Auto); // G4 hammer-on!
    pluck(&mut tl, t + eighth * 3.0, None, 3, 0, 0.50, Articulation::LetRing, PickDirection::Finger);
    pluck(&mut tl, t + eighth * 4.0, None, 1, 2, 0.72, Articulation::Pull, PickDirection::Auto); // F#4 pull-off!
    pluck(&mut tl, t + eighth * 5.0, None, 1, 0, 0.68, Articulation::LetRing, PickDirection::Finger); // E4
    t += beat * 3.0;

    // Bar 2: Cmaj7 (warm C3 bass + open G3/B3 + singing D4 -> E4 -> G4)
    pluck(&mut tl, t, None, 5, 3, 0.80, Articulation::LetRing, PickDirection::Thumb);
    pluck(&mut tl, t + 0.016, None, 4, 2, 0.54, Articulation::LetRing, PickDirection::Finger);
    pluck(&mut tl, t + 0.030, None, 2, 0, 0.76, Articulation::LetRing, PickDirection::Finger); // B3
    pluck(&mut tl, t + eighth * 1.0, None, 3, 0, 0.50, Articulation::LetRing, PickDirection::Finger);
    pluck(&mut tl, t + eighth * 2.0, None, 2, 3, 0.80, Articulation::LetRing, PickDirection::Finger); // D4
    pluck(&mut tl, t + eighth * 3.0, None, 4, 2, 0.48, Articulation::LetRing, PickDirection::Finger);
    pluck(&mut tl, t + eighth * 4.0, None, 1, 0, 0.84, Articulation::LetRing, PickDirection::Finger); // E4
    pluck(&mut tl, t + eighth * 5.0, None, 2, 0, 0.52, Articulation::LetRing, PickDirection::Finger);
    t += beat * 3.0;

    // Bar 3: G6 -> D/F# (warm slide up on string 1: 3 -> 5 -> 7!)
    pluck(&mut tl, t, None, 6, 3, 0.82, Articulation::LetRing, PickDirection::Thumb);
    pluck(&mut tl, t + 0.015, None, 3, 0, 0.54, Articulation::LetRing, PickDirection::Finger);
    pluck(&mut tl, t + 0.028, None, 1, 3, 0.82, Articulation::LetRing, PickDirection::Finger); // G4
    pluck(&mut tl, t + eighth * 1.0, None, 2, 0, 0.52, Articulation::LetRing, PickDirection::Finger);
    pluck(&mut tl, t + eighth * 2.0, None, 1, 5, 0.82, Articulation::Slide, PickDirection::Auto); // slide to A4!
    pluck(&mut tl, t + eighth * 3.0, None, 3, 0, 0.52, Articulation::LetRing, PickDirection::Finger);
    pluck(&mut tl, t + eighth * 4.0, None, 6, 2, 0.76, Articulation::LetRing, PickDirection::Thumb); // F#2 bass
    pluck(&mut tl, t + eighth * 4.018, None, 1, 7, 0.88, Articulation::LetRing, PickDirection::Finger); // B4 climax!
    pluck(&mut tl, t + eighth * 5.0, None, 2, 3, 0.54, Articulation::LetRing, PickDirection::Finger);
    t += beat * 3.0;

    // Bar 4: Em -> B7sus4 (warm lyrical cadence with vibrato on held F#4)
    pluck(&mut tl, t, None, 6, 0, 0.80, Articulation::LetRing, PickDirection::Thumb);
    pluck(&mut tl, t + 0.016, None, 4, 2, 0.56, Articulation::LetRing, PickDirection::Finger);
    pluck(&mut tl, t + 0.030, None, 1, 5, 0.80, Articulation::LetRing, PickDirection::Finger); // A4
    pluck(&mut tl, t + eighth * 1.0, None, 3, 0, 0.52, Articulation::LetRing, PickDirection::Finger);
    pluck(&mut tl, t + eighth * 2.0, None, 1, 3, 0.76, Articulation::Pull, PickDirection::Auto); // G4
    pluck(&mut tl, t + eighth * 3.0, None, 2, 0, 0.50, Articulation::LetRing, PickDirection::Finger);
    pluck(&mut tl, t + eighth * 4.0, None, 5, 2, 0.78, Articulation::LetRing, PickDirection::Thumb); // B2 bass
    let held_id = pluck(&mut tl, t + eighth * 4.018, None, 1, 2, 0.82, Articulation::LetRing, PickDirection::Finger); // F#4
    tl.push_sec(t + eighth * 4.4, GuitarEvent::Vibrato { event_id: held_id, depth_norm: 0.45 });
    tl.push_sec(t + beat * 3.0, GuitarEvent::Vibrato { event_id: held_id, depth_norm: 0.0 });
    pluck(&mut tl, t + eighth * 5.0, None, 3, 2, 0.54, Articulation::LetRing, PickDirection::Finger);
    t += beat * 3.0;

    // Bar 5: Am7 (tender upper register arpeggio + singing melody E4 -> G4 -> C5 -> B4)
    pluck(&mut tl, t, None, 5, 0, 0.82, Articulation::LetRing, PickDirection::Thumb);
    pluck(&mut tl, t + 0.015, None, 4, 2, 0.54, Articulation::LetRing, PickDirection::Finger);
    pluck(&mut tl, t + 0.028, None, 1, 0, 0.78, Articulation::LetRing, PickDirection::Finger);
    pluck(&mut tl, t + eighth * 1.0, None, 2, 1, 0.54, Articulation::LetRing, PickDirection::Finger);
    pluck(&mut tl, t + eighth * 2.0, None, 1, 3, 0.82, Articulation::LetRing, PickDirection::Finger); // G4
    pluck(&mut tl, t + eighth * 3.0, None, 3, 0, 0.52, Articulation::LetRing, PickDirection::Finger);
    pluck(&mut tl, t + eighth * 4.0, None, 1, 8, 0.88, Articulation::LetRing, PickDirection::Finger); // C5
    pluck(&mut tl, t + eighth * 5.0, None, 1, 7, 0.80, Articulation::Pull, PickDirection::Auto); // B4
    t += beat * 3.0;

    // Bar 6: D9 -> Gmaj7 (warm bass descent + singing A4 -> G4 -> F#4)
    pluck(&mut tl, t, None, 4, 0, 0.82, Articulation::LetRing, PickDirection::Thumb);
    pluck(&mut tl, t + 0.016, None, 3, 2, 0.56, Articulation::LetRing, PickDirection::Finger);
    pluck(&mut tl, t + 0.030, None, 1, 5, 0.84, Articulation::LetRing, PickDirection::Finger); // A4
    pluck(&mut tl, t + eighth * 1.0, None, 2, 3, 0.54, Articulation::LetRing, PickDirection::Finger);
    pluck(&mut tl, t + eighth * 2.0, None, 1, 3, 0.78, Articulation::LetRing, PickDirection::Finger); // G4
    pluck(&mut tl, t + eighth * 3.0, None, 3, 2, 0.52, Articulation::LetRing, PickDirection::Finger);
    pluck(&mut tl, t + eighth * 4.0, None, 6, 3, 0.80, Articulation::LetRing, PickDirection::Thumb); // G2
    pluck(&mut tl, t + eighth * 4.018, None, 1, 2, 0.80, Articulation::LetRing, PickDirection::Finger); // F#4
    pluck(&mut tl, t + eighth * 5.0, None, 2, 0, 0.52, Articulation::LetRing, PickDirection::Finger);
    t += beat * 3.0;

    // Bar 7: Cmaj7 -> B7 (gentle ritardando approaching final cadence)
    let rit_e = eighth * 1.12;
    pluck(&mut tl, t, None, 5, 3, 0.78, Articulation::LetRing, PickDirection::Thumb);
    pluck(&mut tl, t + 0.016, None, 3, 0, 0.54, Articulation::LetRing, PickDirection::Finger);
    pluck(&mut tl, t + 0.032, None, 1, 0, 0.78, Articulation::LetRing, PickDirection::Finger); // E4
    pluck(&mut tl, t + rit_e * 1.0, None, 2, 1, 0.54, Articulation::LetRing, PickDirection::Finger);
    pluck(&mut tl, t + rit_e * 2.0, None, 2, 0, 0.74, Articulation::LetRing, PickDirection::Finger); // B3
    pluck(&mut tl, t + rit_e * 3.0, None, 5, 2, 0.76, Articulation::LetRing, PickDirection::Thumb); // B2
    pluck(&mut tl, t + rit_e * 4.0, None, 3, 2, 0.72, Articulation::LetRing, PickDirection::Finger); // A3
    pluck(&mut tl, t + rit_e * 5.0, None, 2, 0, 0.70, Articulation::LetRing, PickDirection::Finger); // B3
    t += rit_e * 6.0;

    // Bar 8: Final warm rolled Em9 chord + delicate 12th-fret natural harmonics sparkle
    let em9_roll: [(u8, i32, f32, PickDirection); 6] = [
        (6, 0, 0.80, PickDirection::Thumb),
        (5, 2, 0.64, PickDirection::Thumb),
        (4, 2, 0.62, PickDirection::Thumb),
        (3, 0, 0.68, PickDirection::Finger),
        (2, 0, 0.72, PickDirection::Finger),
        (1, 2, 0.76, PickDirection::Finger),
    ];
    for (idx, &(s, f, vel, dir)) in em9_roll.iter().enumerate() {
        pluck(&mut tl, t + (idx as f32) * 0.042, None, s, f, vel, Articulation::LetRing, dir);
    }
    // Delicate 12F natural harmonic chime (G4, B4, E5) blooming over the Em9 chord
    for (idx, &s) in [3u8, 2u8, 1u8].iter().enumerate() {
        let id = tl.alloc_id();
        let open_p = OPEN_STD[(s - 1) as usize];
        tl.push_sec(
            t + 0.75 + (idx as f32) * 0.22,
            GuitarEvent::NoteOn {
                event_id: id,
                pitch_semitones: open_p,
                velocity: 0.68,
                articulation: Articulation::Harmonic,
                string: Some(s),
                fret: Some(12),
                pick_direction: PickDirection::Finger,
                harmonic_node: 12,
            },
        );
    }

    let (l, r) = tl.render(
        &PROFILE_STEEL_FINGERSTYLE,
        |eng| {
            eng.set_plain_parameter(GuitarParamId::FingerMix, 0.64);
            eng.set_plain_parameter(GuitarParamId::PickPosition, 0.21);
            eng.set_plain_parameter(GuitarParamId::PickHardness, 0.50);
            eng.set_plain_parameter(GuitarParamId::PickNoise, 0.16);
            eng.set_plain_parameter(GuitarParamId::SqueakLevel, 0.12);
            eng.set_plain_parameter(GuitarParamId::SympatheticLevel, 0.34);
            eng.set_plain_parameter(GuitarParamId::BodyAirResonance, 0.76);
            eng.set_plain_parameter(GuitarParamId::BodyBrightness, 0.64);
            eng.set_plain_parameter(GuitarParamId::VibratoRate, 4.9);
            eng.set_plain_parameter(GuitarParamId::VibratoDepth, 14.0);
            eng.set_plain_parameter(GuitarParamId::StereoWidth, 0.58);
        },
        t + 4.8,
    );
    save_and_report(out_dir, "09_warm_solo_fingerstyle.wav", &l, &r);
}

fn render_10_nylon_classical_etude(out_dir: &Path) {
    // Expressive Spanish/Classical guitar arpeggio etude (A minor, 78 BPM, 3/4)
    // Showcases the fan-braced Nylon Classical Concert model (warm cedar top, low-inharmonicity nylon strings,
    // singing melody on string 1 with thumb bass on strings 5-6 and lush concert studio ambience).
    let mut tl = Timeline::new();
    let mut rng = Rng::new(0x10C1_A551_0078);
    let bpm = 78.0f32;
    let eighth = 30.0 / bpm;
    let mut t = 0.28f32;

    let mut pluck = |tl: &mut Timeline, time: f32, s: u8, f: i32, vel: f32, art: Articulation, dir: PickDirection| {
        let dt = rng.next_bipolar() * 0.005;
        let dv = 1.0 + rng.next_bipolar() * 0.04;
        tl.note((time + dt).max(0.0), None, s, f, (vel * dv).clamp(0.30, 0.94), art, dir)
    };

    // 4-bar classical arpeggio progression (Am -> Dm -> E7 -> Am -> Fmaj7 -> Dm -> E7 -> Am)
    // Pattern per 3/4 bar (6 eighth notes): p+a (bass+melody), i, m, a, m, i
    let bars: [(u8, i32, (u8, i32), (u8, i32), (u8, i32), (u8, i32)); 8] = [
        // (bass_s, bass_f, top1, inner_i, inner_m, top2)
        (5, 0, (1, 0), (3, 2), (2, 1), (1, 0)), // Am: E4
        (5, 0, (1, 5), (3, 2), (2, 1), (1, 3)), // Am: A4 -> G4
        (4, 0, (1, 1), (3, 2), (2, 3), (1, 0)), // Dm: F4 -> E4
        (6, 0, (1, 4), (3, 1), (2, 0), (1, 0)), // E7: G#4 -> E4
        (6, 1, (1, 5), (3, 2), (2, 1), (1, 3)), // F: A4 -> G4
        (4, 0, (1, 5), (3, 2), (2, 3), (1, 1)), // Dm: A4 -> F4
        (6, 0, (1, 0), (3, 1), (2, 0), (2, 3)), // E7: E4 -> D4
        (5, 0, (1, 0), (3, 2), (2, 1), (2, 0)), // Am cadence: E4 -> B3 -> C4
    ];

    for (b_idx, &(bs, bf, t1, ii, im, t2)) in bars.iter().enumerate() {
        let step_t = if b_idx == 7 { eighth * 1.15 } else { eighth };
        // Clean left-hand bass damping on harmonic bass changes (e.g., Dm -> E7 -> F) so open bass notes never clash
        if b_idx == 3 || b_idx == 4 || b_idx == 6 || b_idx == 7 {
            tl.damper((t - 0.018).max(0.0));
        }
        pluck(&mut tl, t, bs, bf, 0.78, Articulation::LetRing, PickDirection::Thumb);
        pluck(&mut tl, t + 0.010, t1.0, t1.1, 0.80, Articulation::LetRing, PickDirection::Finger);
        pluck(&mut tl, t + step_t * 1.0, ii.0, ii.1, 0.50, Articulation::LetRing, PickDirection::Finger);
        pluck(&mut tl, t + step_t * 2.0, im.0, im.1, 0.52, Articulation::LetRing, PickDirection::Finger);
        let mel_id = pluck(&mut tl, t + step_t * 3.0, t2.0, t2.1, 0.76, Articulation::LetRing, PickDirection::Finger);
        if b_idx == 1 || b_idx == 3 || b_idx == 4 {
            tl.push_sec(t + step_t * 3.3, GuitarEvent::Vibrato { event_id: mel_id, depth_norm: 0.42 });
            tl.push_sec(t + step_t * 5.8, GuitarEvent::Vibrato { event_id: mel_id, depth_norm: 0.0 });
        }
        pluck(&mut tl, t + step_t * 4.0, im.0, im.1, 0.48, Articulation::LetRing, PickDirection::Finger);
        pluck(&mut tl, t + step_t * 5.0, ii.0, ii.1, 0.46, Articulation::LetRing, PickDirection::Finger);
        t += step_t * 6.0;
    }

    // Lush final rolled Am chord with thumb + finger bloom
    let am_roll: [(u8, i32, f32, PickDirection); 5] = [
        (5, 0, 0.80, PickDirection::Thumb),
        (4, 2, 0.62, PickDirection::Thumb),
        (3, 2, 0.66, PickDirection::Finger),
        (2, 1, 0.70, PickDirection::Finger),
        (1, 0, 0.78, PickDirection::Finger),
    ];
    for (idx, &(s, f, vel, dir)) in am_roll.iter().enumerate() {
        pluck(&mut tl, t + (idx as f32) * 0.048, s, f, vel, Articulation::LetRing, dir);
    }

    let (l, r) = tl.render(
        &PROFILE_NYLON_CLASSICAL,
        |eng| {
            eng.set_plain_parameter(GuitarParamId::FingerMix, 0.92);
            eng.set_plain_parameter(GuitarParamId::PickPosition, 0.28);
            eng.set_plain_parameter(GuitarParamId::PickHardness, 0.34);
            eng.set_plain_parameter(GuitarParamId::PickNoise, 0.05);
            eng.set_plain_parameter(GuitarParamId::FretBuzz, 0.05);
            eng.set_plain_parameter(GuitarParamId::SqueakLevel, 0.08);
            eng.set_plain_parameter(GuitarParamId::StringDamping, 0.28);
            eng.set_plain_parameter(GuitarParamId::Inharmonicity, 0.14);
            eng.set_plain_parameter(GuitarParamId::BodySize, 0.52);
            eng.set_plain_parameter(GuitarParamId::BodyMix, 0.84);
            eng.set_plain_parameter(GuitarParamId::BodyAirResonance, 0.56);
            eng.set_plain_parameter(GuitarParamId::BodyBrightness, 0.48);
            eng.set_plain_parameter(GuitarParamId::RoomMix, 0.52);
            eng.set_plain_parameter(GuitarParamId::RoomSize, 0.62);
            eng.set_plain_parameter(GuitarParamId::StereoWidth, 0.64);
        },
        t + 4.4,
    );
    save_and_report(out_dir, "10_nylon_classical_etude.wav", &l, &r);
}

fn render_11_wood_and_string_comparison(out_dir: &Path, strum_params: StrumParams) {
    // 4-way A/B showcase of identical acoustic phrase across:
    // 1) Rosewood + Phosphor Bronze
    // 2) Rosewood + 80/20 Bronze
    // 3) Mahogany + Phosphor Bronze
    // 4) Mahogany + 80/20 Bronze
    let g_chord: [Option<i32>; 6] = [Some(3), Some(2), Some(0), Some(0), Some(0), Some(3)];
    let c9_chord: [Option<i32>; 6] = [None, Some(3), Some(2), Some(0), Some(3), Some(3)];
    let d_chord: [Option<i32>; 6] = [None, None, Some(0), Some(2), Some(3), Some(2)];

    let combos: [(BodyWood, StringMaterial); 4] = [
        (BodyWood::Rosewood, StringMaterial::PhosphorBronze),
        (BodyWood::Rosewood, StringMaterial::Bronze8020),
        (BodyWood::Mahogany, StringMaterial::PhosphorBronze),
        (BodyWood::Mahogany, StringMaterial::Bronze8020),
    ];

    let mut full_l = Vec::new();
    let mut full_r = Vec::new();
    let gap_samples = (SAMPLE_RATE * 0.45) as usize;

    for (idx, &(wood, alloy)) in combos.iter().enumerate() {
        let mut tl = Timeline::new();
        let mut rng = Rng::new(0xA110_700D_0001);
        let bpm = 104.0f32;
        let beat = 60.0 / bpm;

        // Bar 1: G major strum + arpeggio pickup
        tl.strum_human(
            0.15,
            &strum_params,
            &StrumStroke {
                voicing: g_chord,
                bpm,
                down: true,
                velocity: 0.84,
                articulation: Articulation::Normal,
                is_arp: false,
                duration_beats: 1.5,
                is_fermata: false,
                soft_thumb: false,
            },
            &mut rng,
        );
        tl.strum_human(
            0.15 + beat * 1.5,
            &strum_params,
            &StrumStroke {
                voicing: g_chord,
                bpm,
                down: false,
                velocity: 0.66,
                articulation: Articulation::Normal,
                is_arp: false,
                duration_beats: 0.5,
                is_fermata: false,
                soft_thumb: false,
            },
            &mut rng,
        );
        // Bar 2: Cadd9 -> D strum
        tl.strum_human(
            0.15 + beat * 2.0,
            &strum_params,
            &StrumStroke {
                voicing: c9_chord,
                bpm,
                down: true,
                velocity: 0.82,
                articulation: Articulation::Normal,
                is_arp: false,
                duration_beats: 1.5,
                is_fermata: false,
                soft_thumb: false,
            },
            &mut rng,
        );
        tl.strum_human(
            0.15 + beat * 3.5,
            &strum_params,
            &StrumStroke {
                voicing: c9_chord,
                bpm,
                down: false,
                velocity: 0.68,
                articulation: Articulation::Normal,
                is_arp: false,
                duration_beats: 0.5,
                is_fermata: false,
                soft_thumb: false,
            },
            &mut rng,
        );
        tl.strum_human(
            0.15 + beat * 4.0,
            &strum_params,
            &StrumStroke {
                voicing: d_chord,
                bpm,
                down: true,
                velocity: 0.86,
                articulation: Articulation::Accent,
                is_arp: false,
                duration_beats: 1.25,
                is_fermata: false,
                soft_thumb: false,
            },
            &mut rng,
        );
        // Sustained open bass-to-treble arpeggio flourish on G
        for (k, &(s, f)) in [(6u8, 3i32), (5, 2), (4, 0), (3, 0), (2, 0), (1, 3)]
            .iter()
            .enumerate()
        {
            tl.note(
                0.15 + beat * 5.25 + (k as f32) * 0.11,
                None,
                s,
                f,
                0.76,
                Articulation::LetRing,
                PickDirection::Down,
            );
        }

        let seg_sec = 0.15 + beat * 5.25 + 6.0 * 0.11 + 1.85;
        let (l, r) = tl.render(
            &PROFILE_STEEL_DREADNOUGHT,
            |eng| {
                eng.set_plain_parameter(GuitarParamId::BodyWood, wood as u8 as f32);
                eng.set_plain_parameter(GuitarParamId::StringMaterial, alloy as u8 as f32);
                eng.set_plain_parameter(GuitarParamId::BodyMix, 0.80);
                eng.set_plain_parameter(GuitarParamId::BodyBrightness, 0.62);
                eng.set_plain_parameter(GuitarParamId::RoomMix, 0.34);
                eng.set_plain_parameter(GuitarParamId::RoomSize, 0.44);
            },
            seg_sec,
        );
        full_l.extend_from_slice(&l);
        full_r.extend_from_slice(&r);
        if idx + 1 < combos.len() {
            full_l.resize(full_l.len() + gap_samples, 0.0);
            full_r.resize(full_r.len() + gap_samples, 0.0);
        }
    }
    save_and_report(out_dir, "11_wood_and_string_comparison.wav", &full_l, &full_r);
}

fn render_12_eval_dynamic_fingerstyle_ballad(out_dir: &Path) {
    // v1.0.0 Evaluation Song 1 (OM Mahogany + Phosphor Bronze, ~28 s):
    // Evaluates pp->ff dynamics, bass-to-treble non-pumping (130 Hz sidechain HPF), high-fret intonation (7F-14F),
    // Hammer-on vs Pull-off fret-end physics, open-string sympathetic halo, x-dipole sustain bloom, and Jot FDN room.
    let mut tl = Timeline::new();
    let bpm = 76.0f32;
    let eighth = 30.0 / bpm;
    let mut t = 0.25f32;

    // Part A (pp -> mp): Intimate Gadd9 - D/F# - Em7 - Cadd9 arpeggio with thumb bass + finger melody & pull-offs
    let part_a: [((u8, i32), [(u8, i32, f32); 7]); 4] = [
        // G6/9: bass E6(3F) + singing treble melody
        ((6, 3), [(4, 0, 0.42), (3, 2, 0.46), (2, 0, 0.52), (1, 2, 0.62), (2, 3, 0.48), (3, 2, 0.44), (1, 0, 0.56)]),
        // Dadd9/F#: bass E6(2F) + delicate inner voices
        ((6, 2), [(4, 0, 0.44), (3, 2, 0.48), (2, 3, 0.56), (1, 0, 0.64), (2, 3, 0.50), (3, 2, 0.46), (4, 0, 0.42)]),
        // Em9: open E6(0F) resonant bass + high-register sparkle
        ((6, 0), [(4, 2, 0.48), (3, 0, 0.52), (2, 3, 0.60), (1, 2, 0.68), (2, 0, 0.52), (3, 0, 0.48), (1, 0, 0.58)]),
        // Cadd9: A5(3F) + open G3/B2/E1 sympathetic bloom
        ((5, 3), [(4, 2, 0.46), (3, 0, 0.50), (2, 3, 0.58), (1, 0, 0.62), (2, 1, 0.52), (3, 0, 0.46), (2, 0, 0.48)]),
    ];
    for &(bass, pattern) in &part_a {
        // Strong warm thumb bass anchor (tests sidechain HPF keeping treble sparkle un-pumped)
        tl.note(t, None, bass.0, bass.1, 0.68, Articulation::LetRing, PickDirection::Thumb);
        for (i, &(s, f, v)) in pattern.iter().enumerate() {
            let at = t + ((i + 1) as f32) * eighth;
            tl.note(at, None, s, f, v, Articulation::LetRing, PickDirection::Finger);
        }
        t += 8.0 * eighth;
    }

    // Part B (mf -> ff): High-fret singing melody (7F..14F) over open bass pedal + Hammer-on / Pull-off / Slide
    // Bar 5: Open E6(0) + E1 7F -> Hammer 10F -> 12F -> Pull 10F -> Slide 7F
    tl.note(t, None, 6, 0, 0.88, Articulation::LetRing, PickDirection::Thumb);
    tl.note(t + 0.015, None, 3, 0, 0.55, Articulation::LetRing, PickDirection::Finger);
    tl.note(t + eighth * 1.0, None, 1, 7, 0.78, Articulation::LetRing, PickDirection::Finger);
    tl.note(t + eighth * 2.0, None, 1, 10, 0.80, Articulation::Hammer, PickDirection::Auto);
    tl.note(t + eighth * 3.0, None, 1, 12, 0.86, Articulation::LetRing, PickDirection::Finger);
    tl.note(t + eighth * 4.5, None, 1, 10, 0.78, Articulation::Pull, PickDirection::Auto);
    tl.note(t + eighth * 5.5, None, 1, 7, 0.76, Articulation::Slide, PickDirection::Auto);
    tl.note(t + eighth * 7.0, None, 2, 8, 0.72, Articulation::LetRing, PickDirection::Finger);
    t += 8.0 * eighth;

    // Bar 6: Strong A5(0) + D4(7) + G3(7) -> high E1 12F -> 14F -> Pull 12F -> Vibrato sustain
    tl.note(t, None, 5, 0, 0.92, Articulation::LetRing, PickDirection::Thumb);
    tl.note(t + eighth * 0.5, None, 4, 7, 0.64, Articulation::LetRing, PickDirection::Finger);
    tl.note(t + eighth * 1.0, None, 2, 10, 0.78, Articulation::LetRing, PickDirection::Finger);
    tl.note(t + eighth * 2.0, None, 1, 12, 0.86, Articulation::LetRing, PickDirection::Finger);
    tl.note(t + eighth * 3.0, None, 1, 14, 0.90, Articulation::Hammer, PickDirection::Auto);
    tl.note(t + eighth * 4.5, None, 1, 12, 0.82, Articulation::Pull, PickDirection::Auto);
    let vib_id = tl.note(t + eighth * 5.5, Some(eighth * 2.4), 1, 10, 0.84, Articulation::Vibrato, PickDirection::Finger);
    tl.push_sec(t + eighth * 6.0, GuitarEvent::Vibrato { event_id: vib_id, depth_norm: 0.55 });
    t += 8.0 * eighth;

    // Bar 7-8: Natural 12F & 7F harmonics + lush final G major thumb roll with long studio tail
    for (k, &(s, node, delay)) in [(4u8, 12i32, 0.0f32), (3, 12, 0.28), (2, 12, 0.56), (1, 7, 0.88)]
        .iter()
        .enumerate()
    {
        let id = tl.alloc_id();
        tl.push_sec(
            t + delay,
            GuitarEvent::NoteOn {
                event_id: id,
                pitch_semitones: OPEN_STD[(s - 1) as usize],
                velocity: 0.72 + 0.03 * (k as f32),
                articulation: Articulation::Harmonic,
                string: Some(s),
                fret: Some(node),
                pick_direction: PickDirection::Finger,
                harmonic_node: node,
            },
        );
    }
    t += 1.85;
    for (k, &(s, f)) in [(6u8, 3i32), (5, 2), (4, 0), (3, 0), (2, 3), (1, 3)].iter().enumerate() {
        tl.note(
            t + (k as f32) * 0.055,
            None,
            s,
            f,
            0.76 - 0.03 * (k as f32),
            Articulation::LetRing,
            PickDirection::Thumb,
        );
    }

    let (l, r) = tl.render(
        &PROFILE_STEEL_FINGERSTYLE,
        |eng| {
            eng.set_plain_parameter(GuitarParamId::BodyWood, BodyWood::Mahogany as u8 as f32);
            eng.set_plain_parameter(GuitarParamId::StringMaterial, StringMaterial::PhosphorBronze as u8 as f32);
            eng.set_plain_parameter(GuitarParamId::FingerMix, 0.82);
            eng.set_plain_parameter(GuitarParamId::PickPosition, 0.25);
            eng.set_plain_parameter(GuitarParamId::SympatheticLevel, 0.52);
            eng.set_plain_parameter(GuitarParamId::PitchGlide, 0.24);
            eng.set_plain_parameter(GuitarParamId::BodyMix, 0.82);
            eng.set_plain_parameter(GuitarParamId::RoomMix, 0.44);
            eng.set_plain_parameter(GuitarParamId::RoomSize, 0.52);
            eng.set_plain_parameter(GuitarParamId::StereoWidth, 0.66);
        },
        t + 3.8,
    );
    save_and_report(out_dir, "12_eval_dynamic_fingerstyle_ballad.wav", &l, &r);
}

fn render_13_eval_acoustic_groove_and_percussion(out_dir: &Path, strum_params: StrumParams) {
    // v1.0.0 Evaluation Song 2 (Dreadnought Rosewood + 80/20 Bronze, ~22 s):
    // Evaluates 16th-note same-fret re-plucking (2-phase contact damping), wound-string micro-chirp,
    // quadratic t=0 tension pitch glide on accented low strings, palm-mute pitch stiffening + golpe thump,
    // chord-change open-string lift puff, and stick-slip slide squeak.
    let mut tl = Timeline::new();
    let mut rng = Rng::new(0xE0A1_1300_2026);
    let bpm = 112.0f32;
    let sixteenth = 15.0 / bpm;
    let mut t = 0.20f32;

    let em7: [Option<i32>; 6] = [Some(0), Some(2), Some(2), Some(0), Some(3), Some(0)];
    let g_maj: [Option<i32>; 6] = [Some(3), Some(2), Some(0), Some(0), Some(3), Some(3)];
    let d_sus: [Option<i32>; 6] = [None, None, Some(0), Some(2), Some(3), Some(0)];
    let c9: [Option<i32>; 6] = [None, Some(3), Some(2), Some(0), Some(3), Some(3)];
    let bm7_barre: [Option<i32>; 6] = [None, Some(2), Some(4), Some(2), Some(3), Some(2)];

    // Part A: Tight Palm-Mute 16th-note groove + percussive Brush backbeats (tests PM pitch lift + golpe thump)
    let pm_chords = [em7, g_maj, c9, d_sus];
    for &chord in &pm_chords {
        let groove: [(usize, bool, f32, Articulation); 10] = [
            (0, true, 0.90, Articulation::PalmMute),
            (2, true, 0.72, Articulation::PalmMute),
            (3, false, 0.64, Articulation::PalmMute),
            (4, true, 0.86, Articulation::Brush),
            (6, true, 0.80, Articulation::Normal),
            (7, false, 0.66, Articulation::Normal),
            (9, false, 0.62, Articulation::Normal),
            (10, true, 0.78, Articulation::PalmMute),
            (12, true, 0.88, Articulation::Brush),
            (14, false, 0.70, Articulation::Normal),
        ];
        for &(step, down, vel, art) in &groove {
            tl.strum_human(
                t + (step as f32) * sixteenth,
                &strum_params,
                &StrumStroke {
                    voicing: chord,
                    down,
                    velocity: vel,
                    bpm,
                    duration_beats: 0.25,
                    articulation: art,
                    is_arp: false,
                    is_fermata: false,
                    soft_thumb: false,
                },
                &mut rng,
            );
        }
        t += 16.0 * sixteenth;
    }

    // Part B: Open energetic 16th-note acoustic chorus strums + barre shift (Em7 -> G -> Bm7 -> Cadd9)
    // Exercises rapid same-fret re-plucking, wound-string chirp, chord-change open-string lift puff & tension glide
    let open_chords = [em7, g_maj, bm7_barre, c9];
    for &chord in &open_chords {
        let pat: [(usize, bool, f32, Articulation); 9] = [
            (0, true, 0.94, Articulation::Accent),
            (3, false, 0.68, Articulation::Normal),
            (4, true, 0.82, Articulation::Normal),
            (6, false, 0.70, Articulation::Normal),
            (8, true, 0.88, Articulation::Accent),
            (10, true, 0.76, Articulation::Normal),
            (11, false, 0.68, Articulation::Normal),
            (12, true, 0.84, Articulation::Normal),
            (14, false, 0.74, Articulation::Normal),
        ];
        for &(step, down, vel, art) in &pat {
            tl.strum_human(
                t + (step as f32) * sixteenth,
                &strum_params,
                &StrumStroke {
                    voicing: chord,
                    down,
                    velocity: vel,
                    bpm,
                    duration_beats: 0.25,
                    articulation: art,
                    is_arp: false,
                    is_fermata: false,
                    soft_thumb: false,
                },
                &mut rng,
            );
        }
        t += 16.0 * sixteenth;
    }

    // Part C: Acoustic flatpicking lick with wound-string slide squeak -> final ringing Em9 downstroke
    tl.note(t, None, 6, 0, 0.92, Articulation::Accent, PickDirection::Down);
    tl.note(t + sixteenth * 2.0, None, 5, 2, 0.82, Articulation::Normal, PickDirection::Down);
    tl.note(t + sixteenth * 3.0, None, 5, 5, 0.80, Articulation::Slide, PickDirection::Auto);
    tl.note(t + sixteenth * 6.0, None, 4, 2, 0.82, Articulation::Normal, PickDirection::Up);
    tl.note(t + sixteenth * 8.0, None, 4, 5, 0.84, Articulation::Slide, PickDirection::Auto);
    tl.note(t + sixteenth * 11.0, None, 4, 2, 0.78, Articulation::Slide, PickDirection::Auto);
    t += 14.0 * sixteenth;
    tl.strum_human(
        t,
        &strum_params,
        &StrumStroke {
            voicing: em7,
            down: true,
            velocity: 0.90,
            bpm,
            duration_beats: 4.0,
            articulation: Articulation::LetRing,
            is_arp: false,
            is_fermata: true,
            soft_thumb: false,
        },
        &mut rng,
    );

    let (l, r) = tl.render(
        &PROFILE_STEEL_DREADNOUGHT,
        |eng| {
            eng.set_plain_parameter(GuitarParamId::BodyWood, BodyWood::Rosewood as u8 as f32);
            eng.set_plain_parameter(GuitarParamId::StringMaterial, StringMaterial::Bronze8020 as u8 as f32);
            eng.set_plain_parameter(GuitarParamId::PickHardness, 0.64);
            eng.set_plain_parameter(GuitarParamId::PickNoise, 0.30);
            eng.set_plain_parameter(GuitarParamId::PitchGlide, 0.38);
            eng.set_plain_parameter(GuitarParamId::SqueakLevel, 0.24);
            eng.set_plain_parameter(GuitarParamId::BodyMix, 0.78);
            eng.set_plain_parameter(GuitarParamId::RoomMix, 0.34);
            eng.set_plain_parameter(GuitarParamId::RoomSize, 0.44);
            eng.set_plain_parameter(GuitarParamId::StereoWidth, 0.60);
        },
        t + 3.4,
    );
    save_and_report(out_dir, "13_eval_acoustic_groove_and_percussion.wav", &l, &r);
}

fn render_14_eval_classical_spanish_romance(out_dir: &Path) {
    // v1.0.0 Evaluation Song 3 (Nylon Classical Concert, ~25 s):
    // Evaluates warm cedar/rosewood classical nylon guitar in a concert acoustic room (Jot FDN room_size=0.65),
    // singing treble melody + thumb bass + p-i-m-a triplet arpeggio, high-position 7F-12F clarity,
    // silky nylon sustain (zero wire ring), and musical damper release.
    let mut tl = Timeline::new();
    let bpm = 86.0f32;
    let triplet = 20.0 / bpm; // 3 notes per beat
    let mut t = 0.25f32;

    // Classic Romance-style 3/4 triplet progression in E minor (melody on string 1, accompaniment on strings 2 & 3)
    let bars: [((u8, i32), [i32; 3], (u8, i32), (u8, i32)); 8] = [
        ((6, 0), [7, 7, 7], (2, 0), (3, 0)),       // Em (B4 on 7F)
        ((6, 0), [7, 5, 3], (2, 0), (3, 0)),       // Em descending (B4 - A4 - G4)
        ((6, 0), [3, 2, 0], (2, 0), (3, 0)),       // Em (G4 - F#4 - E4)
        ((6, 0), [0, 3, 7], (2, 0), (3, 0)),       // Em ascending (E4 - G4 - B4)
        ((6, 0), [12, 12, 12], (2, 0), (3, 0)),    // Em high E5 (12F)
        ((5, 0), [12, 10, 8], (2, 5), (3, 5)),     // Am (E5 - D5 - C5)
        ((5, 2), [7, 8, 7], (2, 0), (3, 2)),       // B7 (B4 - C5 - B4)
        ((6, 0), [7, 5, 3], (2, 0), (3, 0)),       // Em cadence
    ];

    for (bar_idx, &(bass, mel, mid2, mid3)) in bars.iter().enumerate() {
        let expr_bar = if bar_idx == 4 { 1.08 } else if bar_idx >= 5 { 0.96 } else { 0.90 };
        for beat_i in 0..3 {
            let bt = t + ((beat_i * 3) as f32) * triplet;
            if beat_i == 0 {
                tl.note(bt, None, bass.0, bass.1, 0.74 * expr_bar, Articulation::LetRing, PickDirection::Thumb);
            }
            // Melody note on string 1 (a-finger, slightly expressive)
            let m_vel = (0.72 + if beat_i == 0 { 0.08 } else { 0.0 }) * expr_bar;
            tl.note(bt, None, 1, mel[beat_i], m_vel.min(0.92), Articulation::LetRing, PickDirection::Finger);
            // Gentle inner triplet accompaniment (m -> i)
            tl.note(bt + triplet, None, mid2.0, mid2.1, 0.44 * expr_bar, Articulation::LetRing, PickDirection::Finger);
            tl.note(
                bt + 2.0 * triplet,
                None,
                mid3.0,
                mid3.1,
                0.40 * expr_bar,
                Articulation::LetRing,
                PickDirection::Finger,
            );
        }
        t += 9.0 * triplet;
    }

    // Final warm E minor cadential arpeggio roll + soft concert hall decay
    for (k, &(s, f)) in [(6u8, 0i32), (5, 2), (4, 2), (3, 0), (2, 0), (1, 0)].iter().enumerate() {
        tl.note(
            t + (k as f32) * 0.068,
            None,
            s,
            f,
            0.70 - 0.02 * (k as f32),
            Articulation::LetRing,
            if k < 2 { PickDirection::Thumb } else { PickDirection::Finger },
        );
    }

    let (l, r) = tl.render(
        &PROFILE_NYLON_CLASSICAL,
        |eng| {
            eng.set_plain_parameter(GuitarParamId::BodyWood, BodyWood::Rosewood as u8 as f32);
            eng.set_plain_parameter(GuitarParamId::FingerMix, 0.94);
            eng.set_plain_parameter(GuitarParamId::PickNoise, 0.04);
            eng.set_plain_parameter(GuitarParamId::FretBuzz, 0.06);
            eng.set_plain_parameter(GuitarParamId::SqueakLevel, 0.12);
            eng.set_plain_parameter(GuitarParamId::BodyMix, 0.85);
            eng.set_plain_parameter(GuitarParamId::BodyAirResonance, 0.56);
            eng.set_plain_parameter(GuitarParamId::BodyBrightness, 0.48);
            eng.set_plain_parameter(GuitarParamId::RoomMix, 0.50);
            eng.set_plain_parameter(GuitarParamId::RoomSize, 0.65);
            eng.set_plain_parameter(GuitarParamId::StereoWidth, 0.64);
        },
        t + 4.2,
    );
    save_and_report(out_dir, "14_eval_classical_spanish_romance.wav", &l, &r);
}

fn parse_strum_cli_args(args: &[String]) -> (Option<String>, StrumParams) {
    let mut song_only: Option<String> = None;
    let mut sp = StrumParams::default();
    let mut i = 1usize;
    while i < args.len() {
        let next_f32 = |idx: usize| -> Option<f32> { args.get(idx)?.parse().ok() };
        match args[i].as_str() {
            "--song" => {
                if let Some(p) = args.get(i + 1) {
                    song_only = Some(p.clone());
                    i += 2;
                    continue;
                }
            }
            "--strum-speed" => {
                if let Some(v) = next_f32(i + 1) {
                    sp.strum_speed = v.clamp(0.0, 1.0);
                    i += 2;
                    continue;
                }
            }
            "--strum-tempo-sync" => {
                if let Some(v) = next_f32(i + 1) {
                    sp.strum_tempo_sync = v.clamp(0.0, 1.0);
                    i += 2;
                    continue;
                }
            }
            "--strum-vel-speed" => {
                if let Some(v) = next_f32(i + 1) {
                    sp.strum_vel_speed = v.clamp(0.0, 1.0);
                    i += 2;
                    continue;
                }
            }
            "--strum-curve" => {
                if let Some(v) = next_f32(i + 1) {
                    sp.strum_curve = v.clamp(-1.0, 1.0);
                    i += 2;
                    continue;
                }
            }
            "--strum-up-strings" => {
                if let Some(v) = next_f32(i + 1) {
                    sp.strum_up_strings = (v.round() as i32).clamp(2, 6) as u8;
                    i += 2;
                    continue;
                }
            }
            "--strum-humanize" => {
                if let Some(v) = next_f32(i + 1) {
                    sp.strum_humanize = v.clamp(0.0, 1.0);
                    i += 2;
                    continue;
                }
            }
            "--chord-change-gap" => {
                if let Some(v) = next_f32(i + 1) {
                    sp.chord_change_gap = v.clamp(0.0, 1.0);
                    i += 2;
                    continue;
                }
            }
            _ => {}
        }
        i += 1;
    }
    (song_only, sp)
}

fn main() {
    let out_dir = Path::new("samples_out");
    fs::create_dir_all(out_dir).expect("create samples_out");
    let args: Vec<String> = std::env::args().collect();
    let (song_only, strum_params) = parse_strum_cli_args(&args);

    if let Some(song_path) = song_only {
        song_guitardsl::render_gozen0jino_page(Path::new(&song_path), out_dir, strum_params);
        return;
    }

    if args.iter().any(|a| a == "--only-11") {
        render_11_wood_and_string_comparison(out_dir, strum_params);
        return;
    }

    if args.iter().any(|a| a == "--eval-songs") {
        println!("Rendering v1.0.0 final listening evaluation songs (12..14)...");
        render_12_eval_dynamic_fingerstyle_ballad(out_dir);
        render_13_eval_acoustic_groove_and_percussion(out_dir, strum_params);
        render_14_eval_classical_spanish_romance(out_dir);
        println!("Done. Evaluation files written to {}/", out_dir.display());
        return;
    }

    println!("Rendering GuitarPhys acoustic guitar samples (48 kHz / 16-bit stereo)...");
    render_01_open_strings_and_scale(out_dir);
    render_02_acoustic_8beat_strum(out_dir, strum_params);
    render_03_fingerstyle_arpeggio(out_dir);
    render_04_palm_mute_and_cutting(out_dir);
    render_05_techniques_showcase(out_dir);
    render_07_classic_16beat_strum(out_dir, strum_params);
    render_08_classic_8beat_syncopation(out_dir, strum_params);
    render_09_warm_solo_fingerstyle(out_dir);
    render_10_nylon_classical_etude(out_dir);
    render_11_wood_and_string_comparison(out_dir, strum_params);
    render_12_eval_dynamic_fingerstyle_ballad(out_dir);
    render_13_eval_acoustic_groove_and_percussion(out_dir, strum_params);
    render_14_eval_classical_spanish_romance(out_dir);

    let local_song = Path::new("samples/sample_gozen0jino_page.guitardsl");
    let external_song = Path::new("../vscode-guitar-dsl/samples/sample_gozen0jino_page.guitardsl");
    if local_song.exists() {
        song_guitardsl::render_gozen0jino_page(local_song, out_dir, strum_params);
    } else if external_song.exists() {
        song_guitardsl::render_gozen0jino_page(external_song, out_dir, strum_params);
    }
    println!("Done. Files written to {}/", out_dir.display());
}
