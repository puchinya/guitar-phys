#!/usr/bin/env python3
"""Comprehensive 9-category acoustic metrics & noise audit analyzer for rendered GuitarPhys WAV samples.
Audits:
  1. Hard clipping (|x| >= 0.995)
  2. Soft-clip ceiling knee saturation (|x| > 0.82, catches limiter lag / tanh crunch)
  3. DC offset drift (|mean| > 0.001)
  4. Subsonic rumble (< 35 Hz energy relative to RMS)
  5. Ultrasonic / Nyquist aliasing sizzle (> 10 kHz energy relative to RMS)
  6. Attack & Stereo Side-channel sharp impulse clicks (L/R d3 and Side L-R d3)
  7. Sustain / damper mid-cycle chop clicks (sus_d3 and peak-normalized click crest)
  8. Localized HF buzz / fret-buzz / squeak bursts (3 kHz+ HP peak & sustain burst ratio)
  9. Continuous sustain HF wire-ring / buzz (sus_d2 median & p95), stereo phase, & tail floor.
Pass `--check` to fail with exit code 1 on any regression."""

import math
import os
import struct
import sys
import wave


def read_wav_stereo(path: str):
    with wave.open(path, "rb") as w:
        ch = w.getnchannels()
        sr = w.getframerate()
        n = w.getnframes()
        raw = w.readframes(n)
    samples = struct.unpack(f"<{n * ch}h", raw)
    if ch == 2:
        l = [s / 32768.0 for s in samples[0::2]]
        r = [s / 32768.0 for s in samples[1::2]]
    else:
        l = [s / 32768.0 for s in samples]
        r = l
    return sr, l, r


def biquad_hp_coeffs(sr: int, fc: float):
    w0 = 2.0 * math.pi * fc / sr
    a = math.sin(w0) / (2.0 * 0.70710678)
    c = math.cos(w0)
    b0 = (1.0 + c) * 0.5
    b1 = -(1.0 + c)
    b2 = (1.0 + c) * 0.5
    a0 = 1.0 + a
    a1 = -2.0 * c
    a2 = 1.0 - a
    return b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0


def biquad_lp_coeffs(sr: int, fc: float):
    w0 = 2.0 * math.pi * fc / sr
    a = math.sin(w0) / (2.0 * 0.70710678)
    c = math.cos(w0)
    b0 = (1.0 - c) * 0.5
    b1 = 1.0 - c
    b2 = (1.0 - c) * 0.5
    a0 = 1.0 + a
    a1 = -2.0 * c
    a2 = 1.0 - a
    return b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0


def analyze_file(path: str, strict: bool = False) -> bool:
    sr, l, r = read_wav_stereo(path)
    n = len(l)
    dur = n / sr
    peak = 0.0
    clip_count = 0
    sat85_count = 0
    sum_l = 0.0
    sum_r = 0.0
    sum_sq_l = 0.0
    sum_sq_r = 0.0
    sum_lr = 0.0
    sum_m = 0.0
    sum_s = 0.0
    max_d3 = 0.0
    max_side_d3 = 0.0

    # Inline 2nd-order Butterworth filters: 35 Hz LP (subsonic), 3 kHz HP (buzz/squeak burst), 10 kHz HP (aliasing)
    s_b0, s_b1, s_b2, s_a1, s_a2 = biquad_lp_coeffs(sr, 35.0)
    s_x1 = s_x2 = s_y1 = s_y2 = 0.0
    sub_sq = 0.0

    h3_b0, h3_b1, h3_b2, h3_a1, h3_a2 = biquad_hp_coeffs(sr, 3000.0)
    h3_x1 = h3_x2 = h3_y1 = h3_y2 = 0.0
    hf3_pk = 0.0

    h10_b0, h10_b1, h10_b2, h10_a1, h10_a2 = biquad_hp_coeffs(sr, 10000.0)
    h10_x1 = h10_x2 = h10_y1 = h10_y2 = 0.0
    hi10_sq = 0.0

    blk = max(1, int(sr * 0.015))
    num_blks = n // blk
    blk_d3 = [0.0] * num_blks
    blk_hf3_sq = [0.0] * num_blks

    for i in range(n):
        a = l[i]
        b = r[i]
        pa = abs(a)
        pb = abs(b)
        if pa > peak:
            peak = pa
        if pb > peak:
            peak = pb
        if pa >= 0.995 or pb >= 0.995:
            clip_count += 1
        if pa > 0.85 or pb > 0.85:
            sat85_count += 1
        sum_l += a
        sum_r += b
        sum_sq_l += a * a
        sum_sq_r += b * b
        sum_lr += a * b
        m = 0.5 * (a + b)
        s = 0.5 * (a - b)
        sum_m += m * m
        sum_s += s * s

        sub_y = s_b0 * m + s_b1 * s_x1 + s_b2 * s_x2 - s_a1 * s_y1 - s_a2 * s_y2
        s_x2 = s_x1
        s_x1 = m
        s_y2 = s_y1
        s_y1 = sub_y
        sub_sq += sub_y * sub_y

        y3 = h3_b0 * m + h3_b1 * h3_x1 + h3_b2 * h3_x2 - h3_a1 * h3_y1 - h3_a2 * h3_y2
        h3_x2 = h3_x1
        h3_x1 = m
        h3_y2 = h3_y1
        h3_y1 = y3
        ay3 = abs(y3)
        if ay3 > hf3_pk:
            hf3_pk = ay3
        bi = i // blk
        if bi < num_blks:
            blk_hf3_sq[bi] += y3 * y3

        y10 = h10_b0 * m + h10_b1 * h10_x1 + h10_b2 * h10_x2 - h10_a1 * h10_y1 - h10_a2 * h10_y2
        h10_x2 = h10_x1
        h10_x1 = m
        h10_y2 = h10_y1
        h10_y1 = y10
        hi10_sq += y10 * y10

        if i >= 3:
            d3l = abs(a - 3.0 * l[i - 1] + 3.0 * l[i - 2] - l[i - 3])
            d3r = abs(b - 3.0 * r[i - 1] + 3.0 * r[i - 2] - r[i - 3])
            d3 = d3l if d3l > d3r else d3r
            if d3 > max_d3:
                max_d3 = d3
            s0 = s
            s1 = 0.5 * (l[i - 1] - r[i - 1])
            s2 = 0.5 * (l[i - 2] - r[i - 2])
            s3 = 0.5 * (l[i - 3] - r[i - 3])
            d3s = abs(s0 - 3.0 * s1 + 3.0 * s2 - s3)
            if d3s > max_side_d3:
                max_side_d3 = d3s
            if bi < num_blks and d3 > blk_d3[bi]:
                blk_d3[bi] = d3

    # Sustain-window HF buzz proxy & click crest on non-attack blocks
    blk_rms = []
    for bi in range(num_blks):
        s0 = bi * blk
        s1 = s0 + blk
        sq = 0.0
        for i in range(s0, s1):
            m = 0.5 * (l[i] + r[i])
            sq += m * m
        blk_rms.append(math.sqrt(sq / blk))

    sus_d2_ratios = []
    sus_d3_max = 0.0
    sus_click_crest = 0.0
    sus_hf3_max = 0.0
    for bi in range(5, max(5, num_blks - 2)):
        if (
            blk_rms[bi] > 0.006
            and blk_rms[bi] < blk_rms[bi - 1]
            and blk_rms[bi - 1] < blk_rms[bi - 2]
            and blk_rms[bi - 2] < blk_rms[bi - 3]
            and blk_rms[bi + 1] <= blk_rms[bi] * 1.15
        ):
            if blk_d3[bi] > sus_d3_max:
                sus_d3_max = blk_d3[bi]
            hf3_ratio = math.sqrt(blk_hf3_sq[bi] / blk) / max(blk_rms[bi], 1e-12)
            if hf3_ratio > sus_hf3_max:
                sus_hf3_max = hf3_ratio
            s0 = bi * blk
            s1 = s0 + blk
            d2_sq = 0.0
            d3_sq = 0.0
            sig_sq = 0.0
            for i in range(max(3, s0 + 2), s1):
                m0 = 0.5 * (l[i] + r[i])
                m1 = 0.5 * (l[i - 1] + r[i - 1])
                m2 = 0.5 * (l[i - 2] + r[i - 2])
                d2 = m0 - 2.0 * m1 + m2
                d2_sq += d2 * d2
                sig_sq += m0 * m0
                d3l = l[i] - 3.0 * l[i - 1] + 3.0 * l[i - 2] - l[i - 3]
                d3r = r[i] - 3.0 * r[i - 1] + 3.0 * r[i - 2] - r[i - 3]
                d3_sq += 0.5 * (d3l * d3l + d3r * d3r)
            sus_d2_ratios.append(math.sqrt(d2_sq / max(sig_sq, 1e-12)))
            d3_rms = math.sqrt(d3_sq / max(1, s1 - max(3, s0 + 2)))
            if blk_d3[bi] > max(0.0012, peak * 0.0035):
                crest = blk_d3[bi] / max(d3_rms, 1e-9)
                if crest > sus_click_crest:
                    sus_click_crest = crest

    sus_d2_sorted = sorted(sus_d2_ratios)
    med_d2 = sus_d2_sorted[len(sus_d2_sorted) // 2] if sus_d2_sorted else 0.0
    p95_d2 = sus_d2_sorted[int(len(sus_d2_sorted) * 0.95)] if sus_d2_sorted else 0.0

    # Tail floor (last 0.4s)
    tail_n = min(n, int(sr * 0.4))
    tail_sq = sum(l[i] * l[i] + r[i] * r[i] for i in range(n - tail_n, n))
    tail_db = 20.0 * math.log10(max(math.sqrt(tail_sq / max(1, 2 * tail_n)), 1e-12))

    rms = math.sqrt((sum_sq_l + sum_sq_r) / max(1, 2 * n))
    rms_m = math.sqrt(sum_m / max(1, n))
    peak_db = 20.0 * math.log10(max(peak, 1e-12))
    rms_db = 20.0 * math.log10(max(rms, 1e-12))
    crest_db = peak_db - rms_db
    side_ratio = math.sqrt(sum_s / max(sum_m, 1e-12))
    corr = sum_lr / max(math.sqrt(sum_sq_l * sum_sq_r), 1e-12)
    dc = max(abs(sum_l / max(1, n)), abs(sum_r / max(1, n)))
    sub35_db = 20.0 * math.log10(max(math.sqrt(sub_sq / max(1, n)), 1e-12) / max(rms_m, 1e-12))
    hi10k_db = 20.0 * math.log10(max(math.sqrt(hi10_sq / max(1, n)), 1e-12) / max(rms_m, 1e-12))

    issues = []
    if clip_count > 0:
        issues.append(f"CLIP({clip_count})")
    if sat85_count > 0:
        issues.append(f"SAT_KNEE({sat85_count})")
    if dc > 0.001:
        issues.append(f"DC({dc:.4f})")
    if sub35_db > -20.0:
        issues.append(f"SUB35({sub35_db:+.1f}dB)")
    if hi10k_db > -26.0:
        issues.append(f"HI10K({hi10k_db:+.1f}dB)")
    if max_d3 > 0.085 or max_side_d3 > 0.075:
        issues.append(f"ATK_D3(lr={max_d3:.4f},s={max_side_d3:.4f})")
    if sus_d3_max > 0.045 or sus_click_crest > 11.5:
        issues.append(f"SUS_CLICK(d3={sus_d3_max:.4f},crest={sus_click_crest:.1f})")
    if hf3_pk > 0.24 or sus_hf3_max > 0.42:
        issues.append(f"HF_BURST(pk={hf3_pk:.3f},sus={sus_hf3_max:.2f})")
    if med_d2 > 0.055 or p95_d2 > 0.085:
        issues.append(f"SUS_BUZZ(med={med_d2:.3f},p95={p95_d2:.3f})")
    if corr < 0.20:
        issues.append(f"PHASE({corr:.2f})")
    if tail_db > -42.0:
        issues.append(f"TAIL({tail_db:+.1f}dB)")

    status = "OK" if not issues else "WARN: " + ", ".join(issues)
    name = os.path.basename(path)
    print(
        f"{name:<32} dur={dur:5.1f}s pk={peak_db:+5.1f}dB rms={rms_db:+5.1f}dB "
        f"tail={tail_db:+5.1f}dB corr={corr:+.2f} | "
        f"sat85={sat85_count:2d} sub={sub35_db:+5.1f} >10k={hi10k_db:+5.1f} "
        f"d3={max_d3:.4f}(s={max_side_d3:.4f}) sus_d2={med_d2:.3f}(p95={p95_d2:.3f}) "
        f"hf3={hf3_pk:.3f} crest={sus_click_crest:4.1f} | {status}"
    )
    return (not issues) or (not strict)


def main():
    args = sys.argv[1:]
    strict = False
    if "--check" in args:
        strict = True
        args = [a for a in args if a != "--check"]
    paths = args
    if not paths:
        d = "samples_out"
        paths = sorted(
            os.path.join(d, f) for f in os.listdir(d) if f.endswith(".wav")
        )
    all_ok = True
    for p in paths:
        if not analyze_file(p, strict=strict):
            all_ok = False
    if strict and not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
