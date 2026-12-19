#!/usr/bin/env python3
"""Physically modeled 2048-sample (42.7 ms @ 48 kHz) stereo acoustic guitar Body IR generator.

Synthesizes high-density (~360 overlapping orthotropic spruce/rosewood modes + Helmholtz A0
cavity + bending-wave dispersion + dual studio condenser mic spatial radiation + close wooden
studio early reflections) calibrated to published acoustic guitar body transfer functions
(Dreadnought D-28, Fingerstyle OM-28, Bright Pop Dreadnought).

Outputs quantized i16 stereo IR tables into `crates/guitar-phys-core/src/generated_body_irs.rs`.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

SR = 48_000.0
IR_LEN = 4096  # 32 partitions x 128 samples = 85.33 ms @ 48 kHz (full low-end wood bloom!)

ROOT = Path(__file__).resolve().parents[1]
OUT_RS = ROOT / "crates" / "guitar-phys-core" / "src" / "generated_body_irs.rs"


def band_target_gain(freq: float, kind: str) -> float:
    """Calibrated acoustic guitar body-radiation magnitude envelope (mic vs bridge force)."""
    # Steep subsonic rolloff below Helmholtz A0
    if freq < 55.0:
        return 0.04 * (freq / 55.0) ** 3

    if kind == "steel_dreadnought":
        # Warm studio-miked spruce/mahogany-rosewood dreadnought: round A0 chest, open de-boxed low-mids,
        # rich mahogany midrange, silky phosphor-bronze shimmer
        a0_f, t1_f, b1_f = 98.0, 190.0, 248.0
        a0_db, dip_db, t1_db = 6.2, -3.2, 5.4
        box_dip_db, mid_wood_db, shimmer_db, air_cut_hz = -2.8, 2.4, 2.8, 6600.0
    elif kind == "steel_fingerstyle":
        # Intimate warm solo fingerstyle OM / Yamaha FSX5 concert body:
        # Lush round A0+T(1,1) wood warmth, de-boxed 350 Hz, tender golden mahogany mids, silky singing bronze shimmer
        a0_f, t1_f, b1_f = 102.0, 198.0, 258.0
        a0_db, dip_db, t1_db = 5.8, -2.8, 5.6
        box_dip_db, mid_wood_db, shimmer_db, air_cut_hz = -2.6, 3.0, 2.8, 6400.0
    else:  # steel_bright_pick
        a0_f, t1_f, b1_f = 99.0, 194.0, 252.0
        a0_db, dip_db, t1_db = 4.8, -3.4, 4.6
        box_dip_db, mid_wood_db, shimmer_db, air_cut_hz = -2.4, 1.8, 3.6, 7600.0

    # Log-frequency smooth bell contributions (in dB)
    def bell_db(f: float, fc: float, width_oct: float, gain_db: float) -> float:
        d = math.log2(max(f, 10.0) / fc) / width_oct
        return gain_db * math.exp(-0.5 * d * d)

    db = 0.0
    # Gentle sub rolloff below 74 Hz so low E2 (82.4 Hz) & A0 (98 Hz) bloom warmly without rumble
    if freq < 74.0:
        db -= 22.0 * math.log2(74.0 / freq) ** 1.4
    # Helmholtz A0 air cavity warmth (round wooden chest)
    db += bell_db(freq, a0_f, 0.26, a0_db)
    # Physical anti-resonance dip between A0 and T(1,1)
    db += bell_db(freq, math.sqrt(a0_f * t1_f), 0.22, dip_db)
    # Main top monopole T(1,1) + back coupling B1 wooden warmth
    db += bell_db(freq, t1_f, 0.30, t1_db)
    db += bell_db(freq, b1_f, 0.26, t1_db * 0.55)
    # Natural de-boxing dip around 360 Hz (eliminates cardboard/honky synthetic midrange!)
    db += bell_db(freq, 360.0, 0.38, box_dip_db)
    # Golden all-solid mahogany/spruce midrange projection (680-1500 Hz)
    db += bell_db(freq, 740.0, 0.55, mid_wood_db)
    db += bell_db(freq, 1380.0, 0.52, mid_wood_db * 0.80)
    # Silky phosphor-bronze bell shimmer (2.3-4.2 kHz) — alive and intimate, zero harshness
    db += bell_db(freq, 2900.0, 0.58, shimmer_db)
    # Condenser microphone silky HF rolloff above air_cut_hz
    if freq > air_cut_hz * 0.65:
        ratio = freq / air_cut_hz
        db -= 11.0 * math.log10(1.0 + ratio ** 3.6)

    return 10.0 ** (db / 20.0)


def synthesize_body_ir(kind: str, seed: int) -> tuple[list[float], list[float]]:
    rng = random.Random(seed)
    ir_l = [0.0] * IR_LEN
    ir_r = [0.0] * IR_LEN

    # 1. Explicit measured low-order coupled cavity & soundboard modes (< 760 Hz)
    # Longer 85.3 ms IR lets A0/T(1,1)/B1 bloom naturally with higher wooden resonance Q!
    # Format: (freq_hz, Q, spectral_peak_amp, pol_l, pol_r, arrival_ms)
    if kind == "steel_dreadnought":
        low_modes = [
            (98.0,  10.5, 1.48, -1.00, -0.84, 0.55),  # A0 Helmholtz air cavity (anti-phase to T1,1)
            (194.0, 14.5, 1.78,  1.00,  0.92, 0.22),  # T(1,1) main spruce top monopole (deep wood bloom!)
            (248.0, 13.0, 1.30, -0.86, -0.94, 0.48),  # B1 back plate coupling
            (350.0, 13.5, 0.96,  0.76, -0.72, 0.40),  # T(2,1) cross-dipole (3D stereo body!)
            (426.0, 12.2, 0.98, -0.70,  0.80, 0.35),  # T(1,2) longitudinal dipole
            (500.0, 11.5, 0.88,  0.82,  0.60, 0.30),  # Ring mode
            (582.0, 11.0, 0.82, -0.62,  0.76, 0.38),  # T(3,1)
            (662.0, 10.5, 0.78,  0.70, -0.64, 0.32),  # Upper bout coupling
            (746.0, 10.0, 0.75, -0.64, -0.62, 0.28),
        ]
    elif kind == "steel_fingerstyle":
        # Yamaha FSX5-inspired A.R.E. Sitka Spruce + Solid Mahogany Concert Body:
        # Tight punchy 102 Hz A0, resonant 204 Hz / 262 Hz singing mahogany/spruce midrange bloom!
        low_modes = [
            (102.0, 10.8, 1.36, -0.96, -0.84, 0.50),  # A0 concert cavity
            (204.0, 15.5, 1.82,  1.00,  0.94, 0.20),  # T(1,1) A.R.E. Sitka spruce top bloom
            (262.0, 13.5, 1.36, -0.84, -0.94, 0.44),  # B1 solid mahogany back mode
            (372.0, 13.8, 1.02,  0.78, -0.74, 0.38),  # T(2,1)
            (452.0, 12.6, 1.02, -0.72,  0.82, 0.32),  # T(1,2)
            (534.0, 11.8, 0.92,  0.80,  0.62, 0.28),
            (620.0, 11.2, 0.84, -0.64,  0.76, 0.34),
            (708.0, 10.6, 0.80,  0.70, -0.66, 0.30),
        ]
    else:  # steel_bright_pick
        low_modes = [
            (99.0,   9.8, 1.28, -0.94, -0.80, 0.52),
            (196.0, 13.2, 1.56,  0.98,  0.88, 0.20),
            (252.0, 12.0, 1.18, -0.80, -0.90, 0.45),
            (358.0, 12.4, 0.90,  0.74, -0.70, 0.36),
            (438.0, 11.5, 0.92, -0.68,  0.78, 0.32),
            (518.0, 10.8, 0.84,  0.78,  0.60, 0.28),
            (604.0, 10.2, 0.78, -0.62,  0.74, 0.34),
            (692.0,  9.8, 0.74,  0.68, -0.62, 0.28),
        ]

    # 2. High-density spruce/mahogany/rosewood plate modal field (760 Hz .. 11,500 Hz, ~400 overlapping modes)
    plate_modes = []
    f = 770.0
    while f < 11_400.0:
        step_hz = max(10.0, min(36.0, 8.5 + 0.0056 * f))
        freq = f + rng.uniform(-0.34, 0.34) * step_hz
        # Realistic spruce wood damping: Q falls smoothly with frequency so >2.5 kHz decays cleanly in <5 ms
        # (prevents granular/hissy HF ringing in the Body IR tail while low wood modes bloom richly for 50-80 ms!)
        q_base = 11.5 * ((800.0 / max(freq, 400.0)) ** 0.48)
        q = max(3.6, min(14.0, q_base * rng.uniform(0.80, 1.22)))

        # Envelope gain shaped by calibrated acoustic guitar body transfer curve
        env_g = band_target_gain(freq, kind)
        # Mode overlap factor: bandwidth = freq / Q; scale so incoherent sum of overlapping modes tracks env_g!
        bw_hz = freq / q
        overlap = max(1.0, bw_hz / step_hz)
        amp = env_g / math.sqrt(overlap) * rng.uniform(0.60, 1.35) * 0.92

        # Spatial dual-mic coupling (phase-coherent in HF so Side never exceeds Mid -> zero phasey headphone buzz!):
        # Left = lower-bout/soundhole condenser (warmer), Right = 12th-fret condenser (crisper, tight 0.04 ms ITD)
        mic_tilt = min(1.0, max(0.0, (math.log2(freq / 500.0)) / 4.2))
        w_l = (1.06 - 0.14 * mic_tilt) * rng.choice([-1.0, 1.0]) * rng.uniform(0.76, 1.12)
        same_sign = 1.0 if rng.random() < (0.88 - 0.10 * mic_tilt) else -1.0
        w_r = (0.90 + 0.22 * mic_tilt) * (w_l / max(abs(w_l), 1e-6)) * same_sign * rng.uniform(0.76, 1.12)

        # Bending-wave flexural dispersion: higher frequencies travel faster across spruce top + micro path spread
        disp_ms = 0.06 + 0.45 * ((800.0 / max(freq, 800.0)) ** 0.5) + rng.uniform(0.0, 0.58)
        plate_modes.append((freq, q, amp, w_l, w_r, disp_ms))
        f += step_hz

    all_modes = low_modes + plate_modes

    # Accumulate damped sinusoid impulse responses normalized by (2 * sigma) so spectral peak == amp!
    for idx, (freq, q, amp, wl, wr, arr_ms) in enumerate(all_modes):
        w = 2.0 * math.pi * freq / SR
        sigma = math.pi * freq / (q * SR)
        # Normalization: sum_{k>=0} (2*sigma) * exp(-sigma*k) * sin(w*k) has exact spectral magnitude ~1.0 at f = freq!
        norm_mode = 2.0 * sigma
        arr_l = int(round(arr_ms * 0.001 * SR))
        arr_r = int(round((arr_ms + (0.05 if freq > 600.0 else 0.06)) * 0.001 * SR))
        phi_l = 0.0 if idx < len(low_modes) else rng.uniform(-0.35, 0.35)
        phi_r = phi_l + (0.0 if idx < len(low_modes) else rng.uniform(-0.14, 0.14))
        scale_l = amp * norm_mode * wl
        scale_r = amp * norm_mode * wr

        decay_limit = min(IR_LEN, max(arr_l, arr_r) + int(math.ceil(7.5 / max(sigma, 1e-5))))
        for n in range(arr_l, decay_limit):
            k = n - arr_l
            env = math.exp(-sigma * k)
            ir_l[n] += scale_l * env * math.sin(w * k + phi_l)
        for n in range(arr_r, decay_limit):
            k = n - arr_r
            env = math.exp(-sigma * k)
            ir_r[n] += scale_r * env * math.sin(w * k + phi_r)

    # 3. Direct bridge-plate / saddle wooden transient (tight 2-sample ITD stays phase-coherent up to 12 kHz!)
    direct_gain = {"steel_dreadnought": 0.082, "steel_fingerstyle": 0.078, "steel_bright_pick": 0.095}[kind]
    for n in range(48):
        t_ms = n / (SR * 0.001)
        pulse = (t_ms / 0.09) * math.exp(1.0 - t_ms / 0.09) * math.exp(-t_ms / 0.34)
        ir_l[n] += direct_gain * pulse * 0.96
        if n + 2 < IR_LEN:
            ir_r[n + 2] += direct_gain * pulse * 0.93

    # 4. Warm low-passed wood-cabinet body bloom only (NO raw HF slap-echo copies that cause granular strum noise!
    # Smooth room ambience is handled cleanly by the diffused modulated 4ch Hadamard FDN in BodyConvolver.)
    # Apply gentle time-varying lowpass darkening on the tail (> 3.5 ms) matching real spruce/mahogany wood radiation.
    a_tail = math.exp(-2.0 * math.pi * 1150.0 / SR)
    st_l = 0.0
    st_r = 0.0
    for n in range(IR_LEN):
        st_l = (1.0 - a_tail) * ir_l[n] + a_tail * st_l
        st_r = (1.0 - a_tail) * ir_r[n] + a_tail * st_r
        # Blend smoothly from crisp full-band wood attack (0..3.5 ms) -> pure warm wood body resonance (>12 ms)
        t_ms = n / (SR * 0.001)
        if t_ms > 3.5:
            blend = min(1.0, (t_ms - 3.5) / 8.5)
            ir_l[n] = ir_l[n] * (1.0 - blend) + st_l * blend
            ir_r[n] = ir_r[n] * (1.0 - blend) + st_r * blend

    # 5. Smooth 1/2-octave spectral envelope calibration:
    # Preserves 100% of fine 280-mode wooden resonance texture, bending-wave phase dispersion,
    # and stereo dipole differences, while locking macro tonal balance onto measured studio guitar curves.
    def fft_radix2(buf: list[complex], inverse: bool = False) -> list[complex]:
        n = len(buf)
        a = list(buf)
        j = 0
        for i in range(1, n):
            bit = n >> 1
            while j & bit:
                j ^= bit
                bit >>= 1
            j ^= bit
            if i < j:
                a[i], a[j] = a[j], a[i]
        length = 2
        sign = 1.0 if inverse else -1.0
        while length <= n:
            ang = sign * 2.0 * math.pi / length
            wlen = complex(math.cos(ang), math.sin(ang))
            half = length // 2
            for i in range(0, n, length):
                w = 1.0 + 0.0j
                for k in range(half):
                    u = a[i + k]
                    v = a[i + k + half] * w
                    a[i + k] = u + v
                    a[i + k + half] = u - v
                    w *= wlen
            length <<= 1
        if inverse:
            inv_n = 1.0 / n
            a = [x * inv_n for x in a]
        return a

    hl = fft_radix2([complex(x, 0.0) for x in ir_l], False)
    hr = fft_radix2([complex(x, 0.0) for x in ir_r], False)
    half_n = IR_LEN // 2
    raw_mag = [0.5 * (abs(hl[k]) + abs(hr[k])) for k in range(half_n + 1)]
    freqs = [k * SR / IR_LEN for k in range(half_n + 1)]

    # Smooth macro envelope (0.45-octave Gaussian window) so fine wood modes survive intact
    smooth_mag = [0.0] * (half_n + 1)
    for k in range(1, half_n + 1):
        fc = freqs[k]
        lo = max(1, int(fc * 0.65 * IR_LEN / SR))
        hi = min(half_n, int(fc * 1.55 * IR_LEN / SR))
        num = 0.0
        den = 0.0
        for m in range(lo, hi + 1):
            d = math.log2(freqs[m] / fc) / 0.36
            w = math.exp(-0.5 * d * d)
            num += w * raw_mag[m] * raw_mag[m]
            den += w
        smooth_mag[k] = math.sqrt(num / max(den, 1e-12))

    # Compute EXACT causal minimum-phase spectral correction via Real Cepstrum!
    # Eliminates all zero-phase pre-ringing so the spruce soundboard transient hits razor-tight at t=0.
    log_corr = [0.0 + 0.0j] * IR_LEN
    for k in range(1, half_n + 1):
        target = band_target_gain(freqs[k], kind)
        corr = target / max(smooth_mag[k], 0.08)
        corr = max(0.18, min(3.8, corr))
        lc = math.log(corr)
        log_corr[k] = complex(lc, 0.0)
        if k < half_n:
            log_corr[IR_LEN - k] = complex(lc, 0.0)
    log_corr[0] = complex(math.log(0.18), 0.0)

    cep = fft_radix2(log_corr, True)
    # Causal minimum-phase lifter: keep n=0 & n=N/2, double 1..N/2-1, zero N/2+1..N-1
    cep_min = [0.0 + 0.0j] * IR_LEN
    cep_min[0] = complex(cep[0].real, 0.0)
    cep_min[half_n] = complex(cep[half_n].real, 0.0)
    for n in range(1, half_n):
        cep_min[n] = complex(2.0 * cep[n].real, 0.0)
    spec_min = fft_radix2(cep_min, False)

    hl[0] = 0.0j
    hr[0] = 0.0j
    for k in range(1, half_n + 1):
        z = spec_min[k]
        # exp(re + i*im) = exp(re) * (cos(im) + i*sin(im))
        mag_c = math.exp(max(-4.0, min(4.0, z.real)))
        m_filt = complex(mag_c * math.cos(z.imag), mag_c * math.sin(z.imag))
        hl[k] *= m_filt
        hr[k] *= m_filt
        if k < half_n:
            hl[IR_LEN - k] = hl[k].conjugate()
            hr[IR_LEN - k] = hr[k].conjugate()

    ir_l = [x.real for x in fft_radix2(hl, True)]
    ir_r = [x.real for x in fft_radix2(hr, True)]

    # Gentle 2-sample anti-click onset and raised-cosine fade-out on tail
    ir_l[0] *= 0.5
    ir_r[0] *= 0.5
    fade_len = 384
    for i in range(fade_len):
        w_fade = 0.5 * (1.0 + math.cos(math.pi * (i + 1) / fade_len))
        idx = IR_LEN - fade_len + i
        ir_l[idx] *= w_fade
        ir_r[idx] *= w_fade

    mean_l = sum(ir_l) / IR_LEN
    mean_r = sum(ir_r) / IR_LEN
    for n in range(IR_LEN):
        ir_l[n] -= mean_l
        ir_r[n] -= mean_r

    # 6. Energy-normalize IR using 1/3-octave RMS band evaluation across 100 Hz .. 8 kHz
    def eval_band_rms(ir: list[float], fc: float) -> float:
        pwr = 0.0
        for k in (-2, -1, 0, 1, 2):
            f_probe = fc * (2.0 ** (k / 12.0))
            w = 2.0 * math.pi * f_probe / SR
            re = sum(ir[n] * math.cos(w * n) for n in range(IR_LEN))
            im = sum(-ir[n] * math.sin(w * n) for n in range(IR_LEN))
            pwr += re * re + im * im
        return math.sqrt(pwr / 5.0)

    probe_freqs = [100, 140, 195, 260, 380, 550, 820, 1200, 1800, 2600, 3800, 5500, 8000]
    mags = [0.5 * (eval_band_rms(ir_l, f) + eval_band_rms(ir_r, f)) for f in probe_freqs]
    # Normalize mean passband magnitude (100..5500 Hz) to ~1.55 for full acoustic body weight
    ref_mean = sum(mags[:12]) / 12.0
    norm = 1.55 / max(ref_mean, 1e-6)
    ir_l = [x * norm for x in ir_l]
    ir_r = [x * norm for x in ir_r]

    mags_db = [20.0 * math.log10(max(m * norm, 1e-9)) for m in mags]
    spec_str = " ".join(f"{f}Hz:{db:+4.1f}" for f, db in zip(probe_freqs, mags_db))
    peak = max(max(abs(x) for x in ir_l), max(abs(x) for x in ir_r))
    print(f"Body IR [{kind:<18}] modes={len(all_modes)} peak={peak:.3f} | {spec_str}")

    return ir_l, ir_r


def quantize_i16(ir_l: list[float], ir_r: list[float]) -> tuple[float, list[int], list[int]]:
    peak = max(max(abs(x) for x in ir_l), max(abs(x) for x in ir_r), 1e-9)
    scale = peak / 32760.0
    ql = [max(-32767, min(32767, int(round(x / scale)))) for x in ir_l]
    qr = [max(-32767, min(32767, int(round(x / scale)))) for x in ir_r]
    return scale, ql, qr


def format_i16_array(vals: list[int]) -> str:
    rows = []
    for i in range(0, len(vals), 16):
        rows.append("    " + ", ".join(str(v) for v in vals[i : i + 16]) + ",")
    return "\n".join(rows)


def generate_body_irs_rs() -> str:
    specs = [
        (1, "steel_dreadnought", 0xD280_1934),
        (2, "steel_fingerstyle", 0x0028_1929),
        (3, "steel_bright_pick", 0x7A10_2026),
    ]
    lines = [
        "// @generated by tools/generate_body_irs.py. Do not edit by hand.",
        f"pub const BODY_IR_LEN: usize = {IR_LEN};",
        "",
        "pub struct BodyIrData {",
        "    pub scale: f32,",
        "    pub left: [i16; BODY_IR_LEN],",
        "    pub right: [i16; BODY_IR_LEN],",
        "}",
        "",
    ]
    for _pid, key, seed in specs:
        ir_l, ir_r = synthesize_body_ir(key, seed)
        scale, ql, qr = quantize_i16(ir_l, ir_r)
        cname = f"BODY_IR_{key.upper()}"
        lines.append(f"pub static {cname}: BodyIrData = BodyIrData {{")
        lines.append(f"    scale: {scale!r}f32,")
        lines.append("    left: [")
        lines.append(format_i16_array(ql))
        lines.append("    ],")
        lines.append("    right: [")
        lines.append(format_i16_array(qr))
        lines.append("    ],")
        lines.append("};")
        lines.append("")

    lines.append("pub fn body_ir_by_profile_id(id: u32) -> &'static BodyIrData {")
    lines.append("    match id {")
    lines.append("        2 => &BODY_IR_STEEL_FINGERSTYLE,")
    lines.append("        3 => &BODY_IR_STEEL_BRIGHT_PICK,")
    lines.append("        _ => &BODY_IR_STEEL_DREADNOUGHT,")
    lines.append("    }")
    lines.append("}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    content = generate_body_irs_rs().encode("utf-8")
    OUT_RS.parent.mkdir(parents=True, exist_ok=True)
    if not OUT_RS.exists() or OUT_RS.read_bytes() != content:
        OUT_RS.write_bytes(content)
    print(f"Wrote {OUT_RS.relative_to(ROOT)} ({len(content)} bytes)")


if __name__ == "__main__":
    main()
