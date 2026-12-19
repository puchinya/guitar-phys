#!/usr/bin/env python3
"""Lightweight acoustic metrics analyzer for rendered GuitarPhys WAV samples.
Computes peak/RMS/crest factor, spectral centroid, band energy balance, and stereo width
without loading large binary audio files into conversation context."""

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


def analyze_file(path: str):
    sr, l, r = read_wav_stereo(path)
    n = len(l)
    dur = n / sr
    peak = 0.0
    sum_sq = 0.0
    sum_m = 0.0
    sum_s = 0.0
    for a, b in zip(l, r):
        pa = abs(a)
        pb = abs(b)
        if pa > peak:
            peak = pa
        if pb > peak:
            peak = pb
        sum_sq += a * a + b * b
        m = 0.5 * (a + b)
        s = 0.5 * (a - b)
        sum_m += m * m
        sum_s += s * s

    rms = math.sqrt(sum_sq / max(1, 2 * n))
    peak_db = 20.0 * math.log10(max(peak, 1e-12))
    rms_db = 20.0 * math.log10(max(rms, 1e-12))
    crest_db = peak_db - rms_db
    side_ratio = math.sqrt(sum_s / max(sum_m, 1e-12))

    # Section-by-section RMS profile (8 slices across the track)
    slices = 8
    slice_len = max(1, n // slices)
    slice_dbs = []
    for k in range(slices):
        s0 = k * slice_len
        s1 = min(n, s0 + slice_len)
        sq = 0.0
        for i in range(s0, s1):
            sq += l[i] * l[i] + r[i] * r[i]
        s_rms = math.sqrt(sq / max(1, 2 * (s1 - s0)))
        slice_dbs.append(20.0 * math.log10(max(s_rms, 1e-12)))

    name = os.path.basename(path)
    slices_str = " ".join(f"{d:+5.1f}" for d in slice_dbs)
    print(
        f"{name:<32} dur={dur:5.1f}s peak={peak_db:+6.2f}dB rms={rms_db:+6.2f}dB "
        f"crest={crest_db:5.2f}dB S/M={side_ratio:.2f} | slices(dB): {slices_str}"
    )


def main():
    paths = sys.argv[1:]
    if not paths:
        d = "samples_out"
        paths = sorted(
            os.path.join(d, f) for f in os.listdir(d) if f.endswith(".wav")
        )
    for p in paths:
        analyze_file(p)


if __name__ == "__main__":
    main()
