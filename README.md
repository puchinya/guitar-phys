# GuitarPhys

Physical-modeling 6-string acoustic guitar synthesizer (`v0.1.4`) built in `#![no_std]` Rust (`wasm32-unknown-unknown` + `simd128`) conforming to **soraotoDSL Plugin ABI 1.0 (`soraoto.plugin.v1`)**, shared across `soraoto_dsl` and `vscode-guitar-dsl` (and designed for future integration into a Rust `SuperSynth`).

## Key Capabilities

- **6-String Dual-Polarization Waveguide**: Vertical (`y`) & horizontal (`x`) rings with 3rd-order Lagrange fractional delay, 3-band passive loss (broadband + 2-stage LPF + symmetric 3-tap $f^2$ friction FIR), hybrid 1st/2nd-order dispersion APF with sub-cent pitch compensation, band-limited phantom harmonics, 2-stage finger-to-nail exciter, sweeping 2-formant string squeak, and $C^1$ fret buzz & crossfade transitions.
- **Bidirectional Body Coupling & Tonewood-Switched 128 ms Body IRs**: Cross-string bridge bus + passive bidirectional Helmholtz A0 / T(1,1) resonators, zero-latency 6144-tap (128.0 ms @ 48 kHz) stereo Body IR partitioned convolution (`simd128` FIR + 256-pt Overlap-Save FFT) with **8 dedicated IRs** (4 guitar models × Rosewood / Mahogany), and Phosphor Bronze / 80-20 Bronze string alloy modeling.
- **Dual-Mic Capture & 8ch Studio Room**: Soundhole proximity shelf, frequency-dependent $>260\,\text{Hz}$ ITD, 3-stage Schroeder diffuser, comb-free booth early reflections, modulated 8-channel unitary Walsh-Hadamard FDN, true-RMS optical leveler, transparent peak limiter, and $C^1$ soft safety ceiling.
- **37 Parameters / 10 Factory Presets / 15 Articulations**: 4 base models (Dreadnought, Fingerstyle OM, Bright Pick, Nylon Classical) plus 2×2 Rosewood/Mahogany × Phosphor/80-20 Bronze presets, human chord-strumming engine, 0 host imports, bit-exact determinism, and block-size invariance.

## Documentation

- **[Documentation Index](docs/README.md)**: Guide to all documents and canonical metadata sources.
- **[Audio Engine Specification](docs/specs/audio-engine-spec.md)**: Formal ABI & functional specification — 4 models, 10 factory presets, tunings, enum identifier definitions, all 37 parameters, 15 articulations, and automated QA gates.
- **[Physical Model & Math Specification](docs/specs/physical-model-spec.md)**: Physical-modeling architecture diagrams (system / single string / body & room) and complete mathematical equations for waveguides, coupling, Body IR synthesis, dual-mic capture, 8ch FDN, dynamics, and human strumming.
- **[DSP Implementation & Optimization Design](docs/design/dsp-architecture.md)**: Crate responsibilities, `#![no_std]` zero-heap memory layout, WASM ABI 1.0 lifecycle & 1 MiB LIFO arena, `simd128` vectorization, caching, and metadata/Body IR generation pipelines.

## Workspace Layout

- `crates/soraoto-plugin-abi`: `#![no_std]` ABI 1.0 `repr(C)` structs, deterministic CBOR codec, and LIFO fixed arena allocator.
- `crates/guitar-phys-core`: `#![no_std]` ABI-independent 6-string physical guitar engine (`GuitarEngine`), dual-polarization waveguides, zero-latency 6144-tap stereo Body IR convolver, 8ch Hadamard FDN room, and human strum planner.
- `crates/guitar-phys-wasm`: Zero-import Core Wasm `cdylib` exporting the 14 `soraoto_plugin_*` ABI entry points.
- `crates/guitar-phys-cli`: Native 48 kHz 16-bit (TPDF-dithered) stereo WAV renderer (including `.guitardsl` acoustic guitar duo song renderer) for auditioning and acoustic verification.
- `metadata/`: Canonical `descriptor.json`, `interface.soraoto`, and `presets.json`.
- `docs/`: Audio engine spec (`docs/specs/audio-engine-spec.md`), physical-model & math spec (`docs/specs/physical-model-spec.md`), implementation design (`docs/design/dsp-architecture.md`), and index (`docs/README.md`).
- `tools/`: Metadata/CBOR/Rust profile generator (`generate_metadata.py`), causal minimum-phase 6144-tap Body IR generator (`generate_body_irs.py`), WASM custom-section embedder (`append_custom_sections.py`), and 9-category WAV noise audit (`analyze_samples.py --check`).
- `tests/wasm/`: Node.js WASM ABI 1.0 conformance, 10-preset render, and determinism tests.

## Quick Commands

```bash
# 1. Generate CBOR descriptor, Rust physical profiles, and 8x 6144-tap Body IRs
python3 tools/generate_metadata.py
python3 tools/generate_body_irs.py

# 2. Run native Rust unit & acoustic regression tests (33 tests)
cargo test -p soraoto-plugin-abi -p guitar-phys-core

# 3. Build Core Wasm (simd128, zero host imports) & embed custom sections
cargo build -p guitar-phys-wasm --target wasm32-unknown-unknown --release
python3 tools/append_custom_sections.py \
  --input target/wasm32-unknown-unknown/release/guitar_phys_wasm.wasm \
  --output dist/guitar-phys.wasm \
  --descriptor target/generated/guitar-phys_descriptor.cbor \
  --interface metadata/interface.soraoto

# 4. Run Node.js WASM ABI 1.0 conformance test
node tests/wasm/abi-conformance.test.mjs

# 5. Render demo WAV samples into samples_out/ and run 9-category noise audit
cargo run --release -p guitar-phys-cli
python3 tools/analyze_samples.py --check

# Render a specific .guitardsl file only (chords + melody acoustic guitar duo)
cargo run --release -p guitar-phys-cli -- \
  --song samples/sample_gozen0jino_page.guitardsl \
  --strum-speed 0.50 --strum-tempo-sync 0.70 --strum-vel-speed 0.60 \
  --strum-curve 0.25 --strum-up-strings 4 --strum-humanize 0.35 --chord-change-gap 0.40
```
