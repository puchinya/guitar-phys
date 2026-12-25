#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METADATA_DIR = ROOT / "metadata"
GENERATED_DIR = ROOT / "target" / "generated"
CORE_OUT = ROOT / "crates" / "guitar-phys-core" / "src" / "generated_profiles.rs"
WASM_OUT = ROOT / "crates" / "guitar-phys-wasm" / "src" / "generated_descriptor.rs"
DESCRIPTOR_EXTENSION = "x-net.daradara.soraotodsl-browser"


def cbor_head(major: int, value: int) -> bytes:
    if value < 24:
        return bytes([(major << 5) | value])
    if value <= 0xFF:
        return bytes([(major << 5) | 24, value])
    if value <= 0xFFFF:
        return bytes([(major << 5) | 25]) + struct.pack(">H", value)
    if value <= 0xFFFFFFFF:
        return bytes([(major << 5) | 26]) + struct.pack(">I", value)
    return bytes([(major << 5) | 27]) + struct.pack(">Q", value)


def cbor_encode(value) -> bytes:
    if value is None:
        return b"\xf6"
    if value is False:
        return b"\xf4"
    if value is True:
        return b"\xf5"
    if isinstance(value, int):
        return cbor_head(0, value) if value >= 0 else cbor_head(1, -1 - value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite float in CBOR payload")
        return b"\xfb" + struct.pack(">d", 0.0 if value == 0.0 else value)
    if isinstance(value, str):
        encoded = value.encode("utf-8")
        return cbor_head(3, len(encoded)) + encoded
    if isinstance(value, list):
        return cbor_head(4, len(value)) + b"".join(cbor_encode(x) for x in value)
    if isinstance(value, dict):
        entries = sorted(
            ((str(k).encode("utf-8"), str(k), v) for k, v in value.items()),
            key=lambda e: (len(e[0]), e[0]) if False else e[0],
        )
        # Match soraoto_dsl generate_plugin_metadata.py key sorting (UTF-8 byte order)
        return cbor_head(5, len(entries)) + b"".join(
            cbor_encode(k) + cbor_encode(v) for _, k, v in entries
        )
    raise TypeError(f"unsupported CBOR value type: {type(value).__name__}")


def normalize_param(param: dict, value) -> float:
    kind = param["type"]
    lo = param["min"]
    hi = param["max"]
    if kind == "bool":
        return 1.0 if bool(value) else 0.0
    if kind == "enum":
        values = param.get("enum_values") or []
        if isinstance(value, str):
            if value not in values:
                raise ValueError(f"unknown enum value for {param['path']}: {value}")
            idx = values.index(value)
        else:
            idx = int(round(float(value)))
        return 0.0 if len(values) <= 1 else max(0.0, min(1.0, idx / (len(values) - 1)))
    if kind == "int":
        num = max(int(lo), min(int(hi), int(round(float(value)))))
        count = int(hi - lo + 1)
        return 0.0 if count <= 1 else (num - lo) / (count - 1)
    num = float(value)
    if param.get("scale", {}).get("kind") == "log":
        return max(0.0, min(1.0, math.log(num / float(lo)) / math.log(float(hi) / float(lo))))
    return 0.0 if hi == lo else max(0.0, min(1.0, (num - float(lo)) / (float(hi) - float(lo))))


def enrich_parameters(params: list[dict]) -> list[dict]:
    enriched = []
    for p in params:
        item = dict(p)
        item.setdefault("read_only", False)
        item.setdefault("hidden", False)
        item.setdefault("meter", False)
        item.setdefault("bypass", False)
        item.setdefault("program_selector", False)
        item.setdefault("wrap_around", False)
        item.setdefault("list", p["type"] == "enum")
        item.setdefault("function", None)
        item.setdefault("display_precision", None)
        enriched.append(item)
    return enriched


def build_descriptor(raw_desc: dict, presets_doc: dict) -> tuple[dict, list[list[float]], list[dict]]:
    desc = dict(raw_desc)
    params = enrich_parameters(desc["parameters"])
    desc["parameters"] = params

    presets = presets_doc["presets"]
    factory_presets = []
    program_infos = []
    factory_rows: list[list[float]] = []
    browser_presets = {}
    browser_preset_ids = {}

    for pr in presets:
        pid = int(pr["id"])
        key = str(pr["key"])
        name = str(pr["name"])
        category = str(pr["category"])
        description = str(pr["description"])
        pvals = pr["parameters"]

        factory_presets.append({
            "id": pid,
            "meta": {
                "name": key,
                "display_name": name,
                "category": category,
                "description": description,
            },
        })
        program_infos.append({
            "id": pid,
            "name": name,
            "category": category,
            "attributes": {
                "preset_key": key,
                "description": description,
            },
        })
        row = [
            normalize_param(p, pvals[p["path"]])
            if p["path"] in pvals
            else normalize_param(p, p["default"])
            for p in params
        ]
        factory_rows.append(row)
        browser_preset_ids[key] = pid
        bp = dict(pvals)
        bp["category"] = category
        bp["description"] = description
        browser_presets[key] = bp

    desc["factory_presets"] = factory_presets
    desc["program_lists"] = [
        {
            "id": 1,
            "name": "Factory Guitar Models",
            "unit_id": 0,
            "mutable_program_names": False,
            "programs": program_infos,
        }
    ]
    desc[DESCRIPTOR_EXTENSION] = {
        "parameters": [p["path"] for p in params],
        "preset_ids": browser_preset_ids,
        "presets": browser_presets,
    }
    return desc, factory_rows, program_infos


def fmt_f32(v: float) -> str:
    s = repr(float(v))
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return f"{s}f32"


def fmt_f32_array(values: list[float]) -> str:
    return "[" + ", ".join(fmt_f32(v) for v in values) + "]"


def generate_profiles_rs(presets_doc: dict) -> str:
    lines = [
        "// @generated by tools/generate_metadata.py from metadata/presets.json. Do not edit by hand.",
        "use crate::profile::{BodyProfile, BridgeProfile, ExcitationProfile, GuitarProfile, StringProfile, BODY_MODE_COUNT, STRING_COUNT};",
        "",
    ]
    const_names = []
    for pr in presets_doc["presets"]:
        if "physics" not in pr:
            continue
        const_name = f"PROFILE_{pr['key'].upper()}"
        const_names.append(const_name)
        phys = pr["physics"]
        strings = phys["strings"]
        assert len(strings) == 6, "Each guitar profile must define exactly 6 strings"
        exc = phys["excitation"]
        br = phys["bridge"]
        body = phys["body"]
        for field in ("mode_freq_hz", "mode_q", "mode_gain", "mode_pan", "hole_mic_weight", "neck_mic_weight"):
            assert len(body[field]) == 24, f"body.{field} must have 24 entries"

        lines.append(f"pub const {const_name}: GuitarProfile = GuitarProfile {{")
        lines.append(f"    id: {int(pr['id'])},")
        lines.append(f"    strings: [")
        for s in strings:
            lines.append("        StringProfile {")
            lines.append(f"            inharmonicity_b: {fmt_f32(s['inharmonicity_b'])},")
            lines.append(f"            decay_y_sec: {fmt_f32(s['decay_y_sec'])},")
            lines.append(f"            decay_x_sec: {fmt_f32(s['decay_x_sec'])},")
            lines.append(f"            hf_loss_y: {fmt_f32(s['hf_loss_y'])},")
            lines.append(f"            hf_loss_x: {fmt_f32(s['hf_loss_x'])},")
            lines.append(f"            pol_detune_cents: {fmt_f32(s['pol_detune_cents'])},")
            lines.append(f"            pol_coupling: {fmt_f32(s['pol_coupling'])},")
            lines.append(f"            bridge_admittance: {fmt_f32(s['bridge_admittance'])},")
            lines.append(f"            wound_factor: {fmt_f32(s['wound_factor'])},")
            lines.append(f"            relative_gain: {fmt_f32(s['relative_gain'])},")
            lines.append("        },")
        lines.append("    ],")
        lines.append("    excitation: ExcitationProfile {")
        for k in (
            "pick_pulse_ms_soft",
            "pick_pulse_ms_hard",
            "pick_lpf_hz_soft",
            "pick_lpf_hz_hard",
            "pick_noise_gain",
            "finger_pulse_ms",
            "finger_lpf_hz",
            "nail_transient_gain",
            "repluck_damp_ms",
            "down_pol_y_ratio",
            "up_pol_y_ratio",
            "pitch_glide_max_cents",
            "squeak_freq_hz",
            "squeak_q",
        ):
            lines.append(f"        {k}: {fmt_f32(exc[k])},")
        lines.append("    },")
        lines.append("    bridge: BridgeProfile {")
        for k in ("sympathetic_return", "direct_feed_gain", "body_drive_gain", "residual_lpf_hz", "residual_gain"):
            lines.append(f"        {k}: {fmt_f32(br[k])},")
        lines.append("    },")
        lines.append("    body: BodyProfile {")
        for k in ("mode_freq_hz", "mode_q", "mode_gain", "mode_pan", "hole_mic_weight", "neck_mic_weight"):
            lines.append(f"        {k}: {fmt_f32_array(body[k])},")
        lines.append("    },")
        lines.append("};")
        lines.append("")

    lines.append(f"pub const FACTORY_PROFILES: [&GuitarProfile; {len(const_names)}] = [")
    for name in const_names:
        lines.append(f"    &{name},")
    lines.append("];")
    lines.append("")
    lines.append("const _: () = {")
    lines.append("    assert!(STRING_COUNT == 6);")
    lines.append("    assert!(BODY_MODE_COUNT == 24);")
    lines.append("};")
    lines.append("")
    lines.append("pub fn profile_by_id(id: u32) -> Option<&'static GuitarProfile> {")
    lines.append("    for p in FACTORY_PROFILES {")
    lines.append("        if p.id == id { return Some(p); }")
    lines.append("    }")
    lines.append("    None")
    lines.append("}")
    lines.append("")
    return "\n".join(lines)


def generate_wasm_descriptor_rs(
    desc: dict,
    cbor_bytes: bytes,
    factory_rows: list[list[float]],
    program_infos: list[dict],
) -> str:
    params = desc["parameters"]
    count = len(params)
    type_codes = {"float": 0, "int": 1, "enum": 2, "bool": 3}
    scale_codes = {"linear": 0, "log": 1, "power": 2, "piecewise": 3}

    ids = [int(p["id"]) for p in params]
    mins = [float(p["min"]) for p in params]
    maxs = [float(p["max"]) for p in params]
    defs = [normalize_param(p, p["default"]) for p in params]
    types = [type_codes[p["type"]] for p in params]
    scales = [scale_codes[p["scale"]["kind"]] for p in params]
    interps = [1 if p.get("interpolation") == "linear" else 0 for p in params]

    preset_ids = [int(pr["id"]) for pr in desc["factory_presets"]]
    prog_offsets = [0]
    prog_bytes = bytearray()
    for info in program_infos:
        prog_bytes.extend(cbor_encode(info))
        prog_offsets.append(len(prog_bytes))

    def fmt_bytes(b: bytes) -> str:
        chunks = []
        for i in range(0, len(b), 16):
            chunks.append("    " + ", ".join(f"0x{x:02x}" for x in b[i : i + 16]) + ",")
        return "\n".join(chunks)

    lines = [
        "// @generated by tools/generate_metadata.py. Do not edit by hand.",
        f"pub const PLUGIN_PARAM_COUNT: usize = {count};",
        f"pub const PLUGIN_FACTORY_PRESET_COUNT: usize = {len(preset_ids)};",
        "pub const PLUGIN_PROGRAM_LIST_ID: u32 = 1;",
        f"pub const PARAM_IDS: [u32; {count}] = {ids!r};",
        f"pub const PARAM_MIN: [f32; {count}] = {fmt_f32_array(mins)};",
        f"pub const PARAM_MAX: [f32; {count}] = {fmt_f32_array(maxs)};",
        f"pub const PARAM_DEFAULT_NORM: [f32; {count}] = {fmt_f32_array(defs)};",
        f"pub const PARAM_TYPE: [u8; {count}] = {types!r};",
        f"pub const PARAM_SCALE: [u8; {count}] = {scales!r};",
        f"pub const PARAM_INTERP: [u8; {count}] = {interps!r};",
        f"pub const FACTORY_PRESET_IDS: [u32; {len(preset_ids)}] = {preset_ids!r};",
        f"pub const FACTORY_PRESET_NORM: [[f32; {count}]; {len(preset_ids)}] = [",
    ]
    for row in factory_rows:
        lines.append(f"    {fmt_f32_array(row)},")
    lines.append("];")
    lines.append(f"pub const PROGRAM_IDS: [u32; {len(program_infos)}] = {[int(p['id']) for p in program_infos]!r};")
    lines.append(f"pub const PROGRAM_INFO_OFFSETS: [usize; {len(prog_offsets)}] = {prog_offsets!r};")
    lines.append(f"pub const PROGRAM_INFO_BYTES: [u8; {len(prog_bytes)}] = [")
    lines.append(fmt_bytes(bytes(prog_bytes)))
    lines.append("];")
    lines.append(f"pub const DESCRIPTOR_CBOR: [u8; {len(cbor_bytes)}] = [")
    lines.append(fmt_bytes(cbor_bytes))
    lines.append("];")
    lines.append("")
    return "\n".join(lines)


def write_if_changed(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_bytes() != data:
        path.write_bytes(data)


def main() -> None:
    raw_desc = json.loads((METADATA_DIR / "descriptor.json").read_text(encoding="utf-8"))
    presets_doc = json.loads((METADATA_DIR / "presets.json").read_text(encoding="utf-8"))
    desc, factory_rows, program_infos = build_descriptor(raw_desc, presets_doc)
    encoded = cbor_encode(desc)

    write_if_changed(GENERATED_DIR / "guitar-phys_descriptor.cbor", encoded)
    write_if_changed(GENERATED_DIR / "guitar-phys_descriptor.json", (json.dumps(desc, indent=2) + "\n").encode("utf-8"))
    write_if_changed(CORE_OUT, generate_profiles_rs(presets_doc).encode("utf-8"))
    write_if_changed(WASM_OUT, generate_wasm_descriptor_rs(desc, encoded, factory_rows, program_infos).encode("utf-8"))
    import generate_body_irs
    generate_body_irs.main()
    n_profiles = sum(1 for pr in presets_doc["presets"] if "physics" in pr)
    print(
        f"Generated descriptor ({len(encoded)} bytes CBOR), "
        f"{n_profiles} base profiles, {len(presets_doc['presets'])} factory presets."
    )


if __name__ == "__main__":
    main()
