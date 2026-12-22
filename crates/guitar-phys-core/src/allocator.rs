use crate::profile::STRING_COUNT;

/// Deterministic 6-string allocator when `string` is omitted (generic note / MIDI input).
/// Follows soraotoDSL §36 ascending priority:
/// 1. Feasible string with fret in [0, max_fret]
/// 2. Prefer inactive string over active string (avoid stealing ringing chord tones)
/// 3. Minimum absolute fret movement from last fret
/// 4. Minimum fret number
/// 5. Lowest string number (1..=6)
#[derive(Copy, Clone, Debug)]
pub struct StringAllocator {
    last_fret: [i32; STRING_COUNT],
}

impl StringAllocator {
    pub const fn new() -> Self {
        Self {
            last_fret: [0; STRING_COUNT],
        }
    }

    pub fn reset(&mut self) {
        self.last_fret = [0; STRING_COUNT];
    }

    pub fn record_fret(&mut self, string_idx: usize, fret: i32) {
        if string_idx < STRING_COUNT {
            self.last_fret[string_idx] = fret.clamp(0, 24);
        }
    }

    /// `open_midi`: [string 1 (E4), string 2 (B3), ..., string 6 (E2)] including capo.
    /// `active_mask`: bit `s` is 1 if string `s` is currently sounding.
    /// Returns `(string_idx 0..6, fret 0..=24)`.
    pub fn choose(
        &mut self,
        pitch_semitones: f32,
        open_midi: &[f32; STRING_COUNT],
        active_mask: u8,
        max_fret: i32,
    ) -> (usize, i32) {
        let mut best: Option<(u8, i32, i32, usize, i32)> = None;
        for s in 0..STRING_COUNT {
            let rel = pitch_semitones - open_midi[s];
            let fret = if rel >= 0.0 {
                (rel + 0.5) as i32
            } else {
                (rel - 0.5) as i32
            };
            if fret < 0 || fret > max_fret {
                continue;
            }
            let busy = if (active_mask & (1u8 << s)) != 0 { 1 } else { 0 };
            let move_cost = (fret - self.last_fret[s]).abs();
            let key = (busy, move_cost, fret, s, fret);
            let better = match best {
                None => true,
                Some(cur) => (key.0, key.1, key.2, key.3) < (cur.0, cur.1, cur.2, cur.3),
            };
            if better {
                best = Some(key);
            }
        }
        if let Some((_, _, _, s, fret)) = best {
            self.last_fret[s] = fret;
            return (s, fret);
        }
        // Out of standard fretboard range: clamp to nearest boundary string (1 or 6)
        if pitch_semitones >= open_midi[0] {
            let fret = ((pitch_semitones - open_midi[0]) as i32).clamp(0, max_fret);
            self.last_fret[0] = fret;
            (0, fret)
        } else {
            self.last_fret[STRING_COUNT - 1] = 0;
            (STRING_COUNT - 1, 0)
        }
    }

    /// Polyphonic fallback allocator (`string_mode = poly_fallback`):
    /// Prefers an idle fretboard-feasible string first; if all feasible strings are busy,
    /// allocates any currently idle string closest in open pitch to avoid voice stealing on
    /// dense keyboard/MIDI chords.
    pub fn choose_poly_fallback(
        &mut self,
        pitch_semitones: f32,
        open_midi: &[f32; STRING_COUNT],
        active_mask: u8,
        max_fret: i32,
    ) -> (usize, i32) {
        let (s_strict, f_strict) = self.choose(pitch_semitones, open_midi, active_mask, max_fret);
        if (active_mask & (1u8 << s_strict)) == 0 {
            return (s_strict, f_strict);
        }
        // All feasible strings are busy -> pick the nearest inactive string to avoid cutting off active voices
        let mut best_idle: Option<(f32, usize, i32)> = None;
        for s in 0..STRING_COUNT {
            if (active_mask & (1u8 << s)) != 0 {
                continue;
            }
            let rel = pitch_semitones - open_midi[s];
            let dist = if rel < 0.0 { -rel } else { rel };
            let fret = ((rel + 0.5) as i32).clamp(0, max_fret);
            let better = match best_idle {
                None => true,
                Some((d, _, _)) => dist < d,
            };
            if better {
                best_idle = Some((dist, s, fret));
            }
        }
        if let Some((_, s, fret)) = best_idle {
            self.last_fret[s] = fret;
            return (s, fret);
        }
        (s_strict, f_strict)
    }
}
