import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "../..");
const WASM_PATH = path.join(ROOT, "dist/guitar-phys.wasm");
const CBOR_PATH = path.join(ROOT, "target/generated/guitar-phys_descriptor.cbor");
const IFACE_PATH = path.join(ROOT, "metadata/interface.soraoto");

const ABI = 0x00010000;
const SORAOTO_OK = 0;

function cborHead(major, value) {
  if (value < 24) return Uint8Array.from([(major << 5) | value]);
  if (value <= 0xff) return Uint8Array.from([(major << 5) | 24, value]);
  if (value <= 0xffff) return Uint8Array.from([(major << 5) | 25, value >> 8, value & 0xff]);
  throw new Error("cbor value too large");
}

function concatBytes(...arrays) {
  const total = arrays.reduce((s, a) => s + a.length, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const a of arrays) {
    out.set(a, off);
    off += a.length;
  }
  return out;
}

function cborText(s) {
  const enc = new TextEncoder().encode(s);
  return concatBytes(cborHead(3, enc.length), enc);
}

function cborF64(v) {
  const b = new Uint8Array(9);
  b[0] = 0xfb;
  new DataView(b.buffer).setFloat64(1, v, false);
  return b;
}

function encodeConfigure(sampleRate, maxFrames) {
  return concatBytes(
    cborHead(5, 2),
    cborText("max_frames"),
    cborHead(0, maxFrames),
    cborText("sample_rate"),
    cborF64(sampleRate)
  );
}

function encodePresetRequest(presetId) {
  return concatBytes(cborHead(5, 1), cborText("preset_id"), cborHead(0, presetId));
}

function bytesEqual(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

const wasmBytes = fs.readFileSync(WASM_PATH);
const expectedDesc = fs.readFileSync(CBOR_PATH);
const expectedIface = fs.readFileSync(IFACE_PATH);

const module = new WebAssembly.Module(wasmBytes);

// 1. Verify zero host imports (pure standalone Core Wasm)
const imports = WebAssembly.Module.imports(module);
assert.equal(imports.length, 0, `expected 0 host imports, got: ${JSON.stringify(imports)}`);

// 2. Verify custom sections
const pluginSections = WebAssembly.Module.customSections(module, "soraoto.plugin.v1");
assert.equal(pluginSections.length, 1, "must have exactly one soraoto.plugin.v1 custom section");
const embeddedDesc = new Uint8Array(pluginSections[0]);
assert.ok(bytesEqual(embeddedDesc, expectedDesc), "embedded descriptor CBOR matches generated file");

const ifaceSections = WebAssembly.Module.customSections(module, "soraoto.interface");
assert.equal(ifaceSections.length, 1, "must have exactly one soraoto.interface custom section");
assert.ok(bytesEqual(new Uint8Array(ifaceSections[0]), expectedIface), "embedded interface matches source");

// 3. Instantiate with empty import object (same as soraoto_dsl Web Player)
function runRender(presetId) {
  const instance = new WebAssembly.Instance(module, {});
  const ex = instance.exports;
  const mem = () => new Uint8Array(ex.memory.buffer);
  const dv = () => new DataView(ex.memory.buffer);

  // Verify required 14 ABI exports
  const requiredExports = [
    "memory",
    "soraoto_plugin_abi_version",
    "soraoto_plugin_init",
    "soraoto_plugin_terminate",
    "soraoto_alloc",
    "soraoto_free",
    "soraoto_plugin_control",
    "soraoto_plugin_activate",
    "soraoto_plugin_deactivate",
    "soraoto_plugin_start_processing",
    "soraoto_plugin_stop_processing",
    "soraoto_plugin_process",
    "soraoto_plugin_reset",
    "soraoto_plugin_latency_samples",
    "soraoto_plugin_tail_samples",
  ];
  for (const name of requiredExports) {
    assert.ok(name in ex, `missing required export: ${name}`);
  }

  assert.equal(ex.soraoto_plugin_abi_version() >>> 0, ABI);
  assert.equal(ex.soraoto_plugin_init(ABI), SORAOTO_OK);

  // GET_DESCRIPTOR byte-for-byte identity check
  const nullPtr = ex.soraoto_alloc(1, 8) >>> 0;
  assert.ok(nullPtr > 0);
  mem()[nullPtr] = 0xf6;
  const need = ex.soraoto_plugin_control(1, nullPtr, 1, 0, 0);
  assert.equal(need, embeddedDesc.length);
  const descPtr = ex.soraoto_alloc(need, 8) >>> 0;
  assert.equal(ex.soraoto_plugin_control(1, nullPtr, 1, descPtr, need), need);
  assert.ok(bytesEqual(mem().subarray(descPtr, descPtr + need), embeddedDesc));
  ex.soraoto_free(descPtr, need, 8);

  // CONFIGURE
  const cfg = encodeConfigure(48000, 128);
  const cfgPtr = ex.soraoto_alloc(cfg.length, 8) >>> 0;
  mem().set(cfg, cfgPtr);
  assert.equal(ex.soraoto_plugin_control(2, cfgPtr, cfg.length, 0, 0), SORAOTO_OK);
  ex.soraoto_free(cfgPtr, cfg.length, 8);

  // LOAD_FACTORY_PRESET
  const pr = encodePresetRequest(presetId);
  const prPtr = ex.soraoto_alloc(pr.length, 8) >>> 0;
  mem().set(pr, prPtr);
  assert.equal(ex.soraoto_plugin_control(10, prPtr, pr.length, 0, 0), SORAOTO_OK);
  ex.soraoto_free(prPtr, pr.length, 8);

  // GET_PARAMETER_SNAPSHOT
  const snapSize = ex.soraoto_plugin_control(4, nullPtr, 1, 0, 0);
  assert.ok(snapSize > 20, `expected non-trivial parameter snapshot, got ${snapSize}`);
  ex.soraoto_free(nullPtr, 1, 8);

  // Allocate process arena (aligned buffers)
  const pbPtr = ex.soraoto_alloc(176, 16) >>> 0;
  const outBusPtr = ex.soraoto_alloc(32, 16) >>> 0;
  const chTablePtr = ex.soraoto_alloc(8, 8) >>> 0;
  const outLPtr = ex.soraoto_alloc(128 * 4, 16) >>> 0;
  const outRPtr = ex.soraoto_alloc(128 * 4, 16) >>> 0;
  const evPtr = ex.soraoto_alloc(64 * 4, 16) >>> 0;

  assert.equal(ex.soraoto_plugin_activate(), SORAOTO_OK);
  assert.equal(ex.soraoto_plugin_latency_samples(), 0);
  assert.ok(ex.soraoto_plugin_tail_samples() > 0n);
  assert.equal(ex.soraoto_plugin_start_processing(), SORAOTO_OK);

  // soraoto_alloc must fail while Processing
  assert.equal(ex.soraoto_alloc(16, 8) >>> 0, 0);

  // Setup output bus
  dv().setUint32(chTablePtr, outLPtr, true);
  dv().setUint32(chTablePtr + 4, outRPtr, true);
  dv().setUint32(outBusPtr, 2, true);
  dv().setUint32(outBusPtr + 4, 2, true);
  dv().setUint32(outBusPtr + 8, chTablePtr, true);

  // Event 0: NOTE_ON E2 (MIDI 40) with articulation=1 (normal)
  const writeNoteOn = (slot, sampleOffset, eventId, pitch, vel, artId) => {
    const base = evPtr + slot * 64;
    mem().fill(0, base, base + 64);
    dv().setUint16(base, 1, true); // NOTE_ON
    dv().setUint32(base + 4, 64, true);
    dv().setUint32(base + 8, 1, true);
    dv().setUint32(base + 12, sampleOffset, true);
    dv().setBigUint64(base + 16, BigInt(eventId), true);
    dv().setFloat64(base + 24, pitch, true);
    dv().setFloat32(base + 32, vel, true);
    dv().setUint32(base + 44, artId, true);
  };
  // Event 1: one-shot NOTE_EXPRESSION_INT string=6
  const writeExprInt = (slot, sampleOffset, eventId, exprId, val) => {
    const base = evPtr + slot * 64;
    mem().fill(0, base, base + 64);
    dv().setUint16(base, 11, true); // NOTE_EXPRESSION_INT
    dv().setUint32(base + 4, 64, true);
    dv().setUint32(base + 8, 1, true);
    dv().setUint32(base + 12, sampleOffset, true);
    dv().setBigUint64(base + 16, BigInt(eventId), true);
    dv().setUint32(base + 24, exprId, true);
    dv().setBigInt64(base + 32, BigInt(val), true);
  };

  writeNoteOn(0, 0, 1, 40.0, 0.85, 1);
  writeExprInt(1, 0, 1, 0x00010001, 6); // string 6
  writeExprInt(2, 0, 1, 0x00010002, 0); // fret 0
  writeExprInt(3, 0, 1, 0x00010003, 1); // downstroke

  const outSamplesL = new Float32Array(128 * 32);
  const outSamplesR = new Float32Array(128 * 32);

  for (let b = 0; b < 32; b++) {
    mem().fill(0, pbPtr, pbPtr + 176);
    dv().setUint32(pbPtr, 176, true);
    dv().setUint32(pbPtr + 4, ABI, true);
    dv().setUint32(pbPtr + 8, 128, true);
    dv().setUint32(pbPtr + 24, outBusPtr, true);
    dv().setUint32(pbPtr + 28, 1, true);
    if (b === 0) {
      dv().setUint32(pbPtr + 32, evPtr, true);
      dv().setUint32(pbPtr + 36, 4, true);
    }
    assert.equal(ex.soraoto_plugin_process(pbPtr), SORAOTO_OK);
    outSamplesL.set(new Float32Array(ex.memory.buffer, outLPtr, 128), b * 128);
    outSamplesR.set(new Float32Array(ex.memory.buffer, outRPtr, 128), b * 128);
  }

  ex.soraoto_plugin_stop_processing();
  ex.soraoto_plugin_reset();
  ex.soraoto_plugin_deactivate();
  ex.soraoto_plugin_terminate();

  let peak = 0;
  for (let i = 0; i < outSamplesL.length; i++) {
    assert.ok(Number.isFinite(outSamplesL[i]) && Number.isFinite(outSamplesR[i]));
    peak = Math.max(peak, Math.abs(outSamplesL[i]), Math.abs(outSamplesR[i]));
  }
  assert.ok(peak > 0.02, `expected audible WASM output, got peak=${peak}`);
  assert.ok(peak <= 0.99, `expected bounded WASM output, got peak=${peak}`);
  return { outSamplesL, outSamplesR, peak };
}

const r1 = runRender(1);
const r2 = runRender(1);
assert.ok(bytesEqual(new Uint8Array(r1.outSamplesL.buffer), new Uint8Array(r2.outSamplesL.buffer)), "WASM output must be bit-deterministic");
const rFinger = runRender(2);
const rBright = runRender(3);
const rNylon = runRender(4);
const rDreadRwBronze = runRender(5);
const rDreadMhPb = runRender(6);
const rDreadMhBronze = runRender(7);
const rOmRwBronze = runRender(8);
const rOmMhPb = runRender(9);
const rOmMhBronze = runRender(10);

assert.ok(
  !bytesEqual(new Uint8Array(r1.outSamplesL.buffer), new Uint8Array(rDreadMhPb.outSamplesL.buffer)),
  "Rosewood vs Mahogany presets must render distinct audio"
);
assert.ok(
  !bytesEqual(new Uint8Array(r1.outSamplesL.buffer), new Uint8Array(rDreadRwBronze.outSamplesL.buffer)),
  "Phosphor Bronze vs 80/20 Bronze presets must render distinct audio"
);
assert.ok(
  !bytesEqual(new Uint8Array(rDreadMhPb.outSamplesL.buffer), new Uint8Array(rDreadMhBronze.outSamplesL.buffer)),
  "Mahogany + PB vs Mahogany + 80/20 Bronze presets must render distinct audio"
);

console.log(
  `PASS: guitar-phys.wasm ABI 1.0 conformance (${wasmBytes.length} bytes, 0 imports, 10 presets, peak=${r1.peak.toFixed(4)}, finger=${rFinger.peak.toFixed(4)}, bright=${rBright.peak.toFixed(4)}, nylon=${rNylon.peak.toFixed(4)}, mh_pb=${rDreadMhPb.peak.toFixed(4)}, mh_80=${rDreadMhBronze.peak.toFixed(4)}, om_rw_80=${rOmRwBronze.peak.toFixed(4)}, om_mh_pb=${rOmMhPb.peak.toFixed(4)}, om_mh_80=${rOmMhBronze.peak.toFixed(4)})`
);
