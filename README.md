# GuitarPhys

Physical-modeling 6-string acoustic guitar synthesizer built in `#![no_std]` Rust (`wasm32-unknown-unknown` + `simd128`) conforming to **soraotoDSL Plugin ABI 1.0 (`soraoto.plugin.v1`)**, shared across `soraoto_dsl` and `vscode-guitar-dsl` (and designed for future integration into a Rust `SuperSynth`).

## Workspace Layout

- `crates/soraoto-plugin-abi`: `#![no_std]` ABI 1.0 `repr(C)` structs, deterministic CBOR codec, and LIFO fixed arena allocator.
- `crates/guitar-phys-core`: `#![no_std]` ABI-independent 6-string physical guitar engine (`GuitarEngine`), dual-polarization waveguide strings (2-stage frequency-selective loss, 3-stage dispersion, full guitar articulations), zero-latency 4096-sample (85.3 ms) stereo Body IR convolver (SIMD128 + partitioned FFT), 4-channel Hadamard FDN wooden studio room, and true-RMS optical leveler.
- `crates/guitar-phys-wasm`: Zero-import Core Wasm `cdylib` exporting the 14 `soraoto_plugin_*` ABI entry points.
- `crates/guitar-phys-cli`: Native 48 kHz stereo WAV renderer (including `.guitardsl` acoustic guitar duo song renderer) for auditioning and acoustic verification.
- `metadata/`: Canonical `descriptor.json`, `interface.soraoto`, and `presets.json`.
- `docs/specs/`: Formal audio engine & ABI specification (`audio-engine-spec.md`).
- `docs/design/`: Physical-modeling DSP, Body IR pipeline, and WASM runtime design (`dsp-architecture.md`).
- `tools/`: Metadata/CBOR/Rust profile generator (`generate_metadata.py`), causal minimum-phase 4096-tap Body IR generator (`generate_body_irs.py`), WASM custom-section embedder (`append_custom_sections.py`), and acoustic metrics & noise audit tool (`analyze_samples.py --check`).
- `tests/wasm/`: Node.js WASM ABI 1.0 conformance & determinism tests.

## Quick Commands

```bash
# 1. Generate CBOR descriptor & Rust physical profiles
python3 tools/generate_metadata.py

# 2. Run native Rust unit tests (ABI + physical DSP)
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

# 5. Render demo WAV samples (including sample_gozen0jino_page.guitardsl) into samples_out/
cargo run --release -p guitar-phys-cli

# Render a specific .guitardsl file only (chords + melody acoustic guitar duo)
cargo run --release -p guitar-phys-cli -- \
  --song ../vscode-guitar-dsl/samples/sample_gozen0jino_page.guitardsl \
  --strum-speed 0.50 --strum-tempo-sync 0.70 --strum-vel-speed 0.60 \
  --strum-curve 0.25 --strum-up-strings 4 --strum-humanize 0.35 --chord-change-gap 0.40
```
