use std::collections::HashMap;
use std::fs;
use std::path::Path;

use guitar_phys_core::generated_profiles::{PROFILE_STEEL_DREADNOUGHT, PROFILE_STEEL_FINGERSTYLE};
use guitar_phys_core::math::Rng;
use guitar_phys_core::string_wg::{Articulation, PickDirection};
use guitar_phys_core::strum::{chord_change_lift_sec, plan_strum, StrumParams, StrumStroke};
use guitar_phys_core::{GuitarEngine, GuitarEvent, GuitarParamId};

use crate::{save_and_report, Timeline, OPEN_STD, SAMPLE_RATE};

#[derive(Clone, Debug)]
struct RhythmToken {
    beats: f32,
    is_rest: bool,
    down: bool,
    up: bool,
    arp: bool,
    accent: bool,
    tie_out: bool,
    palm_mute: bool,
    fermata: bool,
}

#[derive(Clone, Debug)]
struct MelNote {
    beats: f32,
    midi: Option<i32>, // None = rest
}

#[derive(Clone, Debug)]
struct Measure {
    chords: Vec<String>,
    rhythm: Vec<RhythmToken>,
    melody: Vec<MelNote>,
    dynamic: String,
    rit: bool,
}

struct ParsedSong {
    bpm: f32,
    measures: Vec<Measure>,
}

/// Deterministic lightweight PRNG for subtle human timing/velocity feel.
struct HumanRng(u32);

impl HumanRng {
    fn new(seed: u32) -> Self {
        Self(seed)
    }

    fn next_bipolar(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        let u = ((self.0 >> 8) as f32) * (1.0 / 16_777_216.0);
        u * 2.0 - 1.0
    }
}

/// Standard voicing table matching `vscode-guitar-dsl` `CHORD_LIBRARY` (`[s6, s5, s4, s3, s2, s1]`).
fn chord_voicing(name: &str) -> [Option<i32>; 6] {
    match name.trim() {
        "C" => [None, Some(3), Some(2), Some(0), Some(1), Some(0)],
        "Cadd9" => [None, Some(3), Some(2), Some(0), Some(3), Some(3)],
        "Cmaj7" => [None, Some(3), Some(2), Some(0), Some(0), Some(0)],
        "G" => [Some(3), Some(2), Some(0), Some(0), Some(0), Some(3)],
        "G6" => [Some(3), Some(2), Some(0), Some(0), Some(0), Some(0)],
        "G/B" => [None, Some(2), Some(0), Some(0), Some(3), Some(3)],
        "G7" => [Some(3), Some(2), Some(0), Some(0), Some(0), Some(1)],
        "D" => [None, None, Some(0), Some(2), Some(3), Some(2)],
        "D/F#" => [Some(2), Some(0), Some(0), Some(2), Some(3), Some(2)],
        "Dsus4" => [None, None, Some(0), Some(2), Some(3), Some(3)],
        "Dadd9" => [None, None, Some(0), Some(2), Some(3), Some(0)],
        "Dm" => [None, None, Some(0), Some(2), Some(3), Some(1)],
        "Dm7" => [None, None, Some(0), Some(2), Some(1), Some(1)],
        "A" => [None, Some(0), Some(2), Some(2), Some(2), Some(0)],
        "Am" => [None, Some(0), Some(2), Some(2), Some(1), Some(0)],
        "Am7" => [None, Some(0), Some(2), Some(0), Some(1), Some(0)],
        "A7" => [None, Some(0), Some(2), Some(0), Some(2), Some(0)],
        "E" => [Some(0), Some(2), Some(2), Some(1), Some(0), Some(0)],
        "Em" => [Some(0), Some(2), Some(2), Some(0), Some(0), Some(0)],
        "Em7" => [Some(0), Some(2), Some(2), Some(0), Some(3), Some(3)],
        "Em9" => [Some(0), Some(2), Some(2), Some(0), Some(3), Some(2)],
        "E7" => [Some(0), Some(2), Some(0), Some(1), Some(0), Some(0)],
        "F" => [Some(1), Some(3), Some(3), Some(2), Some(1), Some(1)],
        "Fm" => [Some(1), Some(3), Some(3), Some(1), Some(1), Some(1)],
        "Fmaj7" => [None, None, Some(3), Some(2), Some(1), Some(0)],
        "Bm7" => [None, Some(2), Some(4), Some(2), Some(3), Some(2)],
        "B7" => [None, Some(2), Some(1), Some(2), Some(0), Some(2)],
        other => {
            eprintln!("Warning: unknown chord '{}', falling back to Am", other);
            [None, Some(0), Some(2), Some(2), Some(1), Some(0)]
        }
    }
}

fn parse_rhythm_token(tok: &str) -> Option<RhythmToken> {
    let t = tok.trim();
    if t.is_empty() {
        return None;
    }
    if let Some(rest_num) = t.strip_prefix('r') {
        let denom: f32 = rest_num.parse().ok()?;
        return Some(RhythmToken {
            beats: 4.0 / denom,
            is_rest: true,
            down: false,
            up: false,
            arp: false,
            accent: false,
            tie_out: false,
            palm_mute: false,
            fermata: false,
        });
    }
    let parts: Vec<&str> = t.split('.').collect();
    let denom: f32 = parts[0].parse().ok()?;
    let mut rt = RhythmToken {
        beats: 4.0 / denom,
        is_rest: false,
        down: false,
        up: false,
        arp: false,
        accent: false,
        tie_out: false,
        palm_mute: false,
        fermata: false,
    };
    for &m in &parts[1..] {
        match m {
            "d" => rt.down = true,
            "u" => rt.up = true,
            "arp" => rt.arp = true,
            "a" => rt.accent = true,
            "t" => rt.tie_out = true,
            "pm" => rt.palm_mute = true,
            "fermata" => rt.fermata = true,
            _ => {}
        }
    }
    Some(rt)
}

fn parse_note_midi(s: &str) -> Option<i32> {
    let s = s.trim();
    if s.eq_ignore_ascii_case("r") {
        return None;
    }
    let bytes = s.as_bytes();
    if bytes.len() < 2 {
        return None;
    }
    let base = match bytes[0].to_ascii_lowercase() {
        b'c' => 0,
        b'd' => 2,
        b'e' => 4,
        b'f' => 5,
        b'g' => 7,
        b'a' => 9,
        b'b' => 11,
        _ => return None,
    };
    let mut idx = 1;
    let mut accidental = 0i32;
    if idx < bytes.len() && bytes[idx] == b'#' {
        accidental = 1;
        idx += 1;
    } else if idx < bytes.len() && bytes[idx] == b'b' {
        accidental = -1;
        idx += 1;
    }
    let octave: i32 = s[idx..].parse().ok()?;
    Some((octave + 1) * 12 + base + accidental)
}

fn parse_mel_bar(bar: &str) -> Vec<MelNote> {
    let mut out = Vec::new();
    for tok in bar.split_whitespace() {
        let mut it = tok.split('/');
        let pitch_s = match it.next() {
            Some(v) => v,
            None => continue,
        };
        let denom_s = match it.next() {
            Some(v) => v,
            None => continue,
        };
        let denom: f32 = match denom_s.parse() {
            Ok(v) if v > 0.0 => v,
            _ => continue,
        };
        let beats = 4.0 / denom;
        let midi = if pitch_s.eq_ignore_ascii_case("r") {
            None
        } else {
            parse_note_midi(pitch_s)
        };
        out.push(MelNote { beats, midi });
    }
    out
}

fn parse_guitardsl(source: &str) -> ParsedSong {
    let mut bpm = 120.0f32;
    let mut macros: HashMap<String, String> = HashMap::new();
    let mut measures: Vec<Measure> = Vec::new();
    let mut current_dynamic = "mf".to_string();
    let mut current_rit = false;
    let mut prev_rhythm: Vec<RhythmToken> = Vec::new();

    for raw_line in source.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("---") || line.starts_with('[') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("bpm:") {
            if let Ok(v) = rest.trim().parse::<f32>() {
                bpm = v;
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("let ") {
            if let Some((lhs, rhs)) = rest.split_once('=') {
                macros.insert(lhs.trim().to_string(), rhs.trim().to_string());
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("@dynamic:") {
            current_dynamic = rest.trim().to_string();
            continue;
        }
        if let Some(rest) = line.strip_prefix("@tempo:") {
            let t = rest.trim().to_ascii_lowercase();
            current_rit = t.contains("rit");
            continue;
        }
        if line.starts_with("lyr:") {
            continue;
        }
        if let Some(rest) = line.strip_prefix("mel:") {
            let bars: Vec<&str> = rest
                .trim()
                .trim_matches('|')
                .split('|')
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .collect();
            let n = bars.len();
            if n > 0 && measures.len() >= n {
                let start_idx = measures.len() - n;
                for (i, bar_str) in bars.iter().enumerate() {
                    measures[start_idx + i].melody = parse_mel_bar(bar_str);
                }
            }
            continue;
        }
        if line.starts_with('|') {
            // Measure row: | Chords | Rhythm | (or ending with ||)
            let stripped = line.trim_end_matches('|').trim_start_matches('|');
            let cells: Vec<&str> = stripped.split('|').map(|s| s.trim()).collect();
            if cells.len() >= 2 {
                let chords: Vec<String> = cells[0]
                    .split_whitespace()
                    .map(|s| s.to_string())
                    .collect();
                let rhythm_cell = cells[1].trim();
                let rhythm = if rhythm_cell == "%" {
                    prev_rhythm.clone()
                } else {
                    let expanded = if let Some(mname) = rhythm_cell.strip_prefix('$') {
                        macros.get(mname.trim()).cloned().unwrap_or_default()
                    } else {
                        rhythm_cell.to_string()
                    };
                    let mut toks = Vec::new();
                    for tok in expanded.split_whitespace() {
                        if let Some(rt) = parse_rhythm_token(tok) {
                            toks.push(rt);
                        }
                    }
                    toks
                };
                if !rhythm.is_empty() {
                    prev_rhythm = rhythm.clone();
                }
                measures.push(Measure {
                    chords,
                    rhythm,
                    melody: Vec::new(),
                    dynamic: current_dynamic.clone(),
                    rit: current_rit,
                });
            }
        }
    }

    ParsedSong { bpm, measures }
}

fn dynamic_velocity(dyn_str: &str) -> f32 {
    match dyn_str {
        "pp" => 0.44,
        "p" => 0.56,
        "mp" => 0.67,
        "mf" => 0.77,
        "f" => 0.86,
        "ff" => 0.93,
        _ => 0.76,
    }
}

/// Choose an idiomatic acoustic guitar `(string 1..=4, fret 0..=17)` for a melody pitch
/// minimizing left-hand position jumps while favoring singing upper-neck timbre.
fn pick_melody_position(midi: i32, prev_fret: i32, prev_string: u8) -> (u8, i32) {
    let mut best = (1u8, (midi - 64).clamp(0, 19));
    let mut best_cost = f32::MAX;
    for s in 1u8..=4u8 {
        let open = OPEN_STD[(s - 1) as usize] as i32;
        let fret = midi - open;
        if !(0..=17).contains(&fret) {
            continue;
        }
        // Prefer open/lower-mid frets (0..8) on strings 1..3 for authentic singing acoustic guitar resonance
        // (avoids choked high-fret marimba/piano tone on string 1 frets 10-12 when lower positions exist)
        let target_center = if midi >= 74 { 7.0 } else { 3.5 };
        let range_cost = (fret as f32 - target_center).abs() * 0.48;
        let jump_cost = (fret - prev_fret).abs() as f32 * 0.85;
        let string_cost = if s == prev_string { 0.45 } else { 0.0 };
        let open_penalty = if fret == 0 && prev_fret >= 5 { 1.2 } else { 0.0 };
        let s4_penalty = if s == 4 { 2.5 } else { 0.0 };
        let cost = range_cost + jump_cost + string_cost + open_penalty + s4_penalty;
        if cost < best_cost {
            best_cost = cost;
            best = (s, fret);
        }
    }
    best
}

pub fn render_gozen0jino_page(guitardsl_path: &Path, out_dir: &Path, strum_params: StrumParams) {
    let src = fs::read_to_string(guitardsl_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {}", guitardsl_path.display(), e));
    let song = parse_guitardsl(&src);
    assert!(
        !song.measures.is_empty(),
        "no measures parsed from {}",
        guitardsl_path.display()
    );

    let mut rhythm_tl = Timeline::new();
    let mut lead_tl = Timeline::new();
    let mut rng = HumanRng::new(0x5A17_9C21);
    let mut strum_rng = Rng::new(0x5720_A619_1219);
    const BASE_PICK_POS: f32 = 0.24;

    let mut t = 0.25f32;
    let mut prev_chord_name = String::new();
    let mut prev_voicing: [Option<i32>; 6] = [None; 6];
    let mut active_rhythm_ids: [Option<u64>; 6] = [None; 6];

    let mut prev_mel_fret = 5i32;
    let mut prev_mel_string = 2u8;
    let mut mel_pick_alt = false;
    let mut extra_tail_sec = 3.2f32;

    let total_measures = song.measures.len();
    for (m_idx, m) in song.measures.iter().enumerate() {
        // Gentle ritardando on the final 2 bars marked `@tempo: rit.`
        let eff_bpm = if m.rit {
            let rem = total_measures.saturating_sub(m_idx);
            if rem <= 1 {
                song.bpm * 0.68
            } else if rem == 2 {
                song.bpm * 0.83
            } else {
                song.bpm * 0.92
            }
        } else {
            song.bpm
        };
        let sec_per_beat = 60.0 / eff_bpm;
        let dyn_vel = dynamic_velocity(&m.dynamic);

        // --- 1. Schedule Rhythm Guitar (Chords & Strumming / Arpeggio) ---
        let mut beat_in_bar = 0.0f32;
        let mut tied_from_prev = false;

        for tok in &m.rhythm {
            let tok_time = t + beat_in_bar * sec_per_beat;
            // Pick active chord for current beat (1 chord = full bar; 2 chords = beats 0..2 and 2..4)
            let chord_name = if m.chords.len() >= 2 && beat_in_bar >= 2.0 - 1e-4 {
                &m.chords[1]
            } else if !m.chords.is_empty() {
                &m.chords[0]
            } else {
                &prev_chord_name
            };
            let voicing = chord_voicing(chord_name);

            if tok.is_rest {
                // Clean right-hand stop on rests (e.g. `4.d.a r4 r2` before Chorus!)
                rhythm_tl.damper(tok_time);
                active_rhythm_ids = [None; 6];
                tied_from_prev = false;
                beat_in_bar += tok.beats;
                continue;
            }

            // Tied sustain continuation (bare duration token after `.t`, no direction)
            if tied_from_prev && !tok.down && !tok.up && !tok.arp {
                tied_from_prev = tok.tie_out;
                beat_in_bar += tok.beats;
                continue;
            }

            // Natural left-hand chord-change lift gap (tempo-scaled & slightly longer on barre chords like F/Fm/Bm7)
            if chord_name != &prev_chord_name {
                let lift_gap = chord_change_lift_sec(&strum_params, eff_bpm, voicing);
                let release_t = (tok_time - lift_gap).max(0.0);
                for s_idx in 0..6 {
                    if let Some(old_id) = active_rhythm_ids[s_idx] {
                        if voicing[s_idx].is_none() || voicing[s_idx] != prev_voicing[s_idx] {
                            rhythm_tl.push_sec(
                                release_t,
                                GuitarEvent::NoteOff {
                                    event_id: old_id,
                                    release_velocity: 0.45,
                                },
                            );
                            active_rhythm_ids[s_idx] = None;
                        }
                    }
                }
                prev_chord_name = chord_name.clone();
                prev_voicing = voicing;
            }

            let is_down = !tok.up;
            let base_vel = if tok.accent {
                (dyn_vel * 1.12).min(0.99)
            } else if tok.palm_mute {
                dyn_vel * 0.88
            } else if !is_down {
                dyn_vel * 0.80
            } else {
                dyn_vel
            };

            let art = if tok.fermata {
                extra_tail_sec = 5.4;
                Articulation::LetRing
            } else if tok.palm_mute {
                Articulation::PalmMute
            } else if tok.accent {
                Articulation::Accent
            } else if tok.arp {
                Articulation::LetRing
            } else {
                Articulation::Normal
            };

            // Human-simulated strum planning (tempo-synced, velocity-synced, non-linear wrist curve & humanize)
            let stroke = StrumStroke {
                voicing,
                down: is_down,
                velocity: base_vel,
                bpm: eff_bpm,
                duration_beats: tok.beats,
                articulation: art,
                is_arp: tok.arp,
                is_fermata: tok.fermata,
                soft_thumb: tok.arp && m.dynamic == "p",
            };
            let plan = plan_strum(&strum_params, &stroke, &mut strum_rng);

            // Apply dynamic stroke-level pick-position shift (accents move bridge-side, soft strokes soundhole-side)
            let eff_pick_pos = (BASE_PICK_POS + plan.pick_position_delta).clamp(0.05, 0.50);
            let norm_pick_pos = ((eff_pick_pos - 0.05) / 0.45).clamp(0.0, 1.0);
            rhythm_tl.push_sec(
                (tok_time - 0.004).max(0.0),
                GuitarEvent::ControllerPickPosition(norm_pick_pos),
            );

            for hit in plan.as_slice() {
                let id = rhythm_tl.note(
                    (tok_time + hit.offset_sec).max(0.0),
                    None,
                    hit.string,
                    hit.fret,
                    hit.velocity,
                    art,
                    hit.direction,
                );
                active_rhythm_ids[hit.voicing_idx] = Some(id);
            }

            tied_from_prev = tok.tie_out;
            beat_in_bar += tok.beats;
        }

        // --- 2. Schedule Lead Guitar (Melody from `mel:`) ---
        if !m.melody.is_empty() {
            let mut m_beat = 0.0f32;
            for (n_idx, mn) in m.melody.iter().enumerate() {
                let note_t = t + m_beat * sec_per_beat;
                let dur_sec = mn.beats * sec_per_beat;
                if let Some(midi) = mn.midi {
                    let (string_num, fret) =
                        pick_melody_position(midi, prev_mel_fret, prev_mel_string);
                    let prev_was_same_str = string_num == prev_mel_string && n_idx > 0;
                    let fret_delta = fret - prev_mel_fret;
                    let prev_was_note = n_idx > 0
                        && m.melody
                            .get(n_idx - 1)
                            .map(|p| p.midi.is_some() && p.beats <= 0.55)
                            .unwrap_or(false);
                    prev_mel_fret = fret;
                    prev_mel_string = string_num;

                    // Expressive acoustic phrasing contour: dynamic breathing arch across bar, tender off-beat 8ths,
                    // lyrical held-note lift, and laid-back singing lead rubato pocket
                    let pitch_lift = ((midi - 66) as f32 * 0.005).clamp(-0.05, 0.045);
                    let phrase_arch = (std::f32::consts::PI * ((m_beat + 0.30) / 4.2).clamp(0.0, 1.0)).sin();
                    let beat_accent = if (m_beat - m_beat.round()).abs() < 0.05 {
                        1.06
                    } else {
                        0.87
                    };
                    let climax_boost = if mn.beats >= 0.95 { 1.06 } else { 1.0 };
                    let mel_vel = ((dyn_vel * 0.80 + 0.03 + pitch_lift + phrase_arch * 0.075)
                        * beat_accent
                        * climax_boost
                        * (1.0 + rng.next_bipolar() * 0.065))
                        .clamp(0.36, 0.85);

                    // Organic singing lead timing pocket (slightly laid-back on held notes, lyrical breathing on 8ths)
                    let pocket_sec = if mn.beats >= 0.95 { 0.010 } else { 0.005 };
                    let jitter = pocket_sec + rng.next_bipolar() * 0.0075;
                    let dir = if mel_pick_alt {
                        PickDirection::Up
                    } else {
                        PickDirection::Down
                    };
                    mel_pick_alt = !mel_pick_alt;

                    // Natural guitar ring & legato phrasing (NOT piano dampers!):
                    // - Before rests: crisp left-hand release (0.86)
                    // - Into same-string Hammer/Pull: seamless overlap (1.02)
                    // - Moving to a DIFFERENT string: natural acoustic guitar cross-string ring (1.45)!
                    let next_is_rest = m
                        .melody
                        .get(n_idx + 1)
                        .map(|nx| nx.midi.is_none())
                        .unwrap_or(false);
                    let next_info = m.melody.get(n_idx + 1).and_then(|nx| {
                        let nx_midi = nx.midi?;
                        let (nx_str, nx_fret) = pick_melody_position(nx_midi, fret, string_num);
                        let nx_beat = m_beat + mn.beats;
                        let nx_offbeat = (nx_beat - nx_beat.round()).abs() > 0.2;
                        let is_legato = nx_str == string_num
                            && mn.beats <= 0.55
                            && nx.beats <= 0.55
                            && nx_offbeat
                            && (1..=2).contains(&(nx_fret - fret).abs());
                        Some((nx_str, is_legato))
                    });
                    let gate = if next_is_rest {
                        0.92
                    } else if let Some((nx_str, is_legato)) = next_info {
                        if is_legato {
                            1.02
                        } else if nx_str != string_num {
                            1.45
                        } else {
                            0.96
                        }
                    } else {
                        1.15
                    };
                    // Idiomatic left-hand hammer-on / pull-off on off-beat stepwise 8th-note runs
                    let offbeat = (m_beat - m_beat.round()).abs() > 0.2;
                    let art = if prev_was_same_str
                        && prev_was_note
                        && offbeat
                        && mn.beats <= 0.55
                        && (1..=2).contains(&fret_delta.abs())
                    {
                        if fret_delta > 0 {
                            Articulation::Hammer
                        } else {
                            Articulation::Pull
                        }
                    } else {
                        Articulation::Normal
                    };

                    let note_start = (note_t + jitter).max(0.0);
                    let id = lead_tl.note(
                        note_start,
                        Some((dur_sec * gate).max(0.06)),
                        string_num,
                        fret,
                        mel_vel,
                        art,
                        dir,
                    );

                    // Add gentle expressive acoustic vibrato on held quarter/dotted/half melody notes
                    if mn.beats >= 0.75 && dur_sec >= 0.32 {
                        let vib_start = note_t + 0.11;
                        let vib_end = note_t + dur_sec * 0.88;
                        if vib_end > vib_start + 0.04 {
                            lead_tl.push_sec(
                                vib_start,
                                GuitarEvent::Vibrato {
                                    event_id: id,
                                    depth_norm: if mn.beats >= 1.4 { 0.55 } else { 0.44 },
                                },
                            );
                            lead_tl.push_sec(
                                vib_end,
                                GuitarEvent::Vibrato {
                                    event_id: id,
                                    depth_norm: 0.0,
                                },
                            );
                        }
                    }
                }
                m_beat += mn.beats;
            }
        }

        t += 4.0 * sec_per_beat;
    }

    let total_sec = t + extra_tail_sec;

    // Render Guitar 1: Rhythm Steel Dreadnought (wide warm soundhole-focused studio strumming)
    let (rhy_l, rhy_r) = rhythm_tl.render(
        &PROFILE_STEEL_DREADNOUGHT,
        |eng: &mut GuitarEngine| {
            eng.set_plain_parameter(GuitarParamId::PickPosition, 0.24);
            eng.set_plain_parameter(GuitarParamId::PickHardness, 0.48);
            eng.set_plain_parameter(GuitarParamId::PickNoise, 0.18);
            eng.set_plain_parameter(GuitarParamId::SqueakLevel, 0.15);
            eng.set_plain_parameter(GuitarParamId::SympatheticLevel, 0.40);
            eng.set_plain_parameter(GuitarParamId::BodyAirResonance, 0.70);
            eng.set_plain_parameter(GuitarParamId::BodyBrightness, 0.54);
            eng.set_plain_parameter(GuitarParamId::MicBlend, 0.42);
            eng.set_plain_parameter(GuitarParamId::StereoWidth, 0.68);
            eng.set_plain_parameter(GuitarParamId::RoomMix, 0.38);
        },
        total_sec,
    );

    // Render Guitar 2: Lead Steel Fingerstyle OM (focused 12F-miked warm singing acoustic lead)
    let (lead_l, lead_r) = lead_tl.render(
        &PROFILE_STEEL_FINGERSTYLE,
        |eng: &mut GuitarEngine| {
            eng.set_plain_parameter(GuitarParamId::FingerMix, 0.48);
            eng.set_plain_parameter(GuitarParamId::PickPosition, 0.23);
            eng.set_plain_parameter(GuitarParamId::PickHardness, 0.46);
            eng.set_plain_parameter(GuitarParamId::PickNoise, 0.12);
            eng.set_plain_parameter(GuitarParamId::FretBuzz, 0.04);
            eng.set_plain_parameter(GuitarParamId::SqueakLevel, 0.10);
            eng.set_plain_parameter(GuitarParamId::SympatheticLevel, 0.14);
            eng.set_plain_parameter(GuitarParamId::BodyAirResonance, 0.72);
            eng.set_plain_parameter(GuitarParamId::BodyBrightness, 0.58);
            eng.set_plain_parameter(GuitarParamId::MicBlend, 0.66);
            eng.set_plain_parameter(GuitarParamId::VibratoRate, 5.1);
            eng.set_plain_parameter(GuitarParamId::VibratoDepth, 16.0);
            eng.set_plain_parameter(GuitarParamId::StereoWidth, 0.44);
            eng.set_plain_parameter(GuitarParamId::RoomMix, 0.42);
        },
        total_sec,
    );

    // Studio acoustic guitar duo stereo mix:
    // Carve a gentle -2.5 dB @ 2.2 kHz (Q=1.1) presence pocket on the rhythm bed so the lead guitar
    // sits effortlessly inside the same wooden studio room with natural stereo separation.
    let n = rhy_l.len().min(lead_l.len());
    let mut mix_l = vec![0.0f32; n];
    let mut mix_r = vec![0.0f32; n];
    let mut peak = 0.0f32;

    let w0 = 2.0 * std::f32::consts::PI * 2200.0 / SAMPLE_RATE;
    let a_lin = 10.0f32.powf(-2.5 / 40.0);
    let alpha = w0.sin() / (2.0 * 1.1);
    let b0 = (1.0 + alpha * a_lin) / (1.0 + alpha / a_lin);
    let b1 = (-2.0 * w0.cos()) / (1.0 + alpha / a_lin);
    let b2 = (1.0 - alpha * a_lin) / (1.0 + alpha / a_lin);
    let a1 = (-2.0 * w0.cos()) / (1.0 + alpha / a_lin);
    let a2 = (1.0 - alpha / a_lin) / (1.0 + alpha / a_lin);
    let (mut lx1, mut lx2, mut ly1, mut ly2) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut rx1, mut rx2, mut ry1, mut ry2) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

    for i in 0..n {
        let xl = rhy_l[i];
        let fl = b0 * xl + b1 * lx1 + b2 * lx2 - a1 * ly1 - a2 * ly2;
        lx2 = lx1; lx1 = xl; ly2 = ly1; ly1 = fl;
        let xr = rhy_r[i];
        let fr = b0 * xr + b1 * rx1 + b2 * rx2 - a1 * ry1 - a2 * ry2;
        rx2 = rx1; rx1 = xr; ry2 = ry1; ry1 = fr;

        let rl = fl * 0.88;
        let rr = fr * 0.70;
        let ll = lead_l[i] * 0.84;
        let lr = lead_r[i] * 1.04;
        let l = rl + ll;
        let r = rr + lr;
        mix_l[i] = l;
        mix_r[i] = r;
        peak = peak.max(l.abs()).max(r.abs());
    }

    let target_peak = 0.84f32; // -1.5 dBFS clean headroom (zero >0.85 saturation knee)
    if peak > target_peak {
        let scale = target_peak / peak;
        for i in 0..n {
            mix_l[i] *= scale;
            mix_r[i] *= scale;
        }
    }

    let dur_min = (n as f32 / SAMPLE_RATE) / 60.0;
    println!(
        "Parsed {} measures @ {:.0} BPM (duration {:.2} min) -> acoustic guitar duo (chords + melody)",
        song.measures.len(),
        song.bpm,
        dur_min
    );
    let stem = guitardsl_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("song");
    if stem == "sample_gozen0jino_page" {
        save_and_report(out_dir, "06_gozen0jino_page.wav", &mix_l, &mix_r);
        save_and_report(out_dir, "06_gozen0jino_page_chords.wav", &rhy_l[..n], &rhy_r[..n]);
        save_and_report(out_dir, "06_gozen0jino_page_melody.wav", &lead_l[..n], &lead_r[..n]);
    } else {
        save_and_report(out_dir, &format!("{}.wav", stem), &mix_l, &mix_r);
        save_and_report(out_dir, &format!("{}_chords.wav", stem), &rhy_l[..n], &rhy_r[..n]);
        save_and_report(out_dir, &format!("{}_melody.wav", stem), &lead_l[..n], &lead_r[..n]);
    }
}
