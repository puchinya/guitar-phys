#![no_std]

mod generated_descriptor;

use core::cell::UnsafeCell;
use core::panic::PanicInfo;
use core::ptr;
use core::slice;

use guitar_phys_core::generated_profiles::{profile_by_id, PROFILE_STEEL_DREADNOUGHT};
use guitar_phys_core::math::{exp_f32, ln_f32};
use guitar_phys_core::string_wg::{Articulation, PickDirection};
use guitar_phys_core::{GuitarEngine, GuitarEvent, GuitarParamId};
use soraoto_plugin_abi::abi::{
    LifecycleState, SoraotoAudioBusBufferV1, SoraotoParameterPointV1, SoraotoProcessBlockV1,
    SoraotoRealtimeEventV1, SORAOTO_ABI_VERSION, SORAOTO_CONTROL_CONFIGURE,
    SORAOTO_CONTROL_GET_ACTIVE_CONFIG, SORAOTO_CONTROL_GET_DESCRIPTOR,
    SORAOTO_CONTROL_GET_PARAMETER_SNAPSHOT, SORAOTO_CONTROL_GET_PROGRAM_INFO,
    SORAOTO_CONTROL_LOAD_FACTORY_PRESET, SORAOTO_CONTROL_LOAD_PROGRAM, SORAOTO_EVENT_CONTROLLER,
    SORAOTO_EVENT_NOTE_EXPRESSION, SORAOTO_EVENT_NOTE_EXPRESSION_INT, SORAOTO_EVENT_NOTE_OFF,
    SORAOTO_EVENT_NOTE_ON, SORAOTO_EVENT_PROGRAM_CHANGE, SORAOTO_EXPR_BRIGHTNESS,
    SORAOTO_EXPR_PITCH, SORAOTO_EXPR_PRESSURE, SORAOTO_EXPR_TIMBRE, SORAOTO_EXPR_VIBRATO,
    SORAOTO_E_BAD_STATE, SORAOTO_E_BUFFER_TOO_SMALL, SORAOTO_E_INCOMPATIBLE_LAYOUT,
    SORAOTO_E_INTERNAL, SORAOTO_E_INVALID_ARGUMENT, SORAOTO_E_UNSUPPORTED, SORAOTO_OK,
};
use soraoto_plugin_abi::arena::FixedArena;
use soraoto_plugin_abi::cbor::{
    parameter_snapshot_size, parse_configure, parse_u32_field_map, write_parameter_snapshot,
};

use generated_descriptor::{
    DESCRIPTOR_CBOR, FACTORY_PRESET_IDS, FACTORY_PRESET_NORM, PARAM_DEFAULT_NORM, PARAM_IDS,
    PARAM_INTERP, PARAM_MAX, PARAM_MIN, PARAM_SCALE, PARAM_TYPE, PLUGIN_FACTORY_PRESET_COUNT,
    PLUGIN_PARAM_COUNT, PLUGIN_PROGRAM_LIST_ID, PROGRAM_IDS, PROGRAM_INFO_BYTES,
    PROGRAM_INFO_OFFSETS,
};

const EXPR_GUITAR_STRING: u32 = 0x0001_0001;
const EXPR_GUITAR_FRET: u32 = 0x0001_0002;
const EXPR_PICK_DIRECTION: u32 = 0x0001_0003;
const EXPR_HARMONIC_NODE: u32 = 0x0001_0004;

const CC_PALM_MUTE: u32 = 1;
const CC_LET_RING: u32 = 2;
const CC_DAMPER: u32 = 3;
const CC_PICK_POSITION: u32 = 4;

const CONFIG_BUF_CAP: usize = 4096;
const ARENA_BYTES: usize = 1024 * 1024; // 1 MiB fixed arena for host control & process buffers
const NO_POINT: u32 = u32::MAX;

#[cfg(target_arch = "wasm32")]
#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}

struct SyncCell<T>(UnsafeCell<T>);
unsafe impl<T> Sync for SyncCell<T> {}
impl<T> SyncCell<T> {
    const fn new(v: T) -> Self {
        Self(UnsafeCell::new(v))
    }
    #[inline]
    unsafe fn get_mut(&self) -> &mut T {
        &mut *self.0.get()
    }
}

struct PluginRuntime {
    state: LifecycleState,
    config_bytes: [u8; CONFIG_BUF_CAP],
    config_len: usize,
    param_norm: [f32; PLUGIN_PARAM_COUNT],
    engine: GuitarEngine,
}

impl PluginRuntime {
    const fn new() -> Self {
        Self {
            state: LifecycleState::Created,
            config_bytes: [0u8; CONFIG_BUF_CAP],
            config_len: 0,
            param_norm: PARAM_DEFAULT_NORM,
            engine: GuitarEngine::new_const(&PROFILE_STEEL_DREADNOUGHT),
        }
    }

    #[inline]
    fn ensure_engine(&mut self) -> &mut GuitarEngine {
        &mut self.engine
    }
}

static ARENA: SyncCell<FixedArena<ARENA_BYTES>> = SyncCell::new(FixedArena::new());
static RUNTIME: SyncCell<PluginRuntime> = SyncCell::new(PluginRuntime::new());

#[inline]
fn param_slot(id: u32) -> Option<usize> {
    for i in 0..PLUGIN_PARAM_COUNT {
        if PARAM_IDS[i] == id {
            return Some(i);
        }
    }
    None
}

#[inline]
fn norm_to_plain(slot: usize, norm: f64) -> f32 {
    let n = if norm.is_finite() {
        norm.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let lo = PARAM_MIN[slot];
    let hi = PARAM_MAX[slot];
    match PARAM_TYPE[slot] {
        3 => {
            if n >= 0.5 {
                1.0
            } else {
                0.0
            }
        }
        1 | 2 => {
            let count = ((hi - lo + 1.0) as i32).max(1);
            let idx = ((n * count as f64) as i32).min(count - 1).max(0);
            lo + idx as f32
        }
        _ => {
            if PARAM_SCALE[slot] == 1 && lo > 0.0 && hi > lo {
                lo * exp_f32((n as f32) * ln_f32(hi / lo))
            } else {
                lo + (n as f32) * (hi - lo)
            }
        }
    }
}

fn apply_param_slot(rt: &mut PluginRuntime, slot: usize, norm: f64) {
    if slot >= PLUGIN_PARAM_COUNT {
        return;
    }
    let n = if norm.is_finite() {
        norm.clamp(0.0, 1.0)
    } else {
        0.0
    };
    rt.param_norm[slot] = n as f32;
    if let Some(pid) = GuitarParamId::from_u32(PARAM_IDS[slot]) {
        let plain = norm_to_plain(slot, n);
        rt.ensure_engine().set_plain_parameter(pid, plain);
    }
}

fn apply_param_id(rt: &mut PluginRuntime, id: u32, norm: f64) {
    if let Some(slot) = param_slot(id) {
        apply_param_slot(rt, slot, norm);
    }
}

fn apply_default_params(rt: &mut PluginRuntime) {
    for slot in 0..PLUGIN_PARAM_COUNT {
        apply_param_slot(rt, slot, PARAM_DEFAULT_NORM[slot] as f64);
    }
}

fn apply_factory_preset(rt: &mut PluginRuntime, preset_id: u32) -> bool {
    for p in 0..PLUGIN_FACTORY_PRESET_COUNT {
        if FACTORY_PRESET_IDS[p] == preset_id {
            if let Some(prof) = profile_by_id(preset_id) {
                rt.ensure_engine().apply_profile(prof);
            }
            for slot in 0..PLUGIN_PARAM_COUNT {
                apply_param_slot(rt, slot, FACTORY_PRESET_NORM[p][slot] as f64);
            }
            return true;
        }
    }
    false
}

unsafe fn write_response(src: &[u8], out_ptr: i32, out_cap: i32) -> i32 {
    if out_ptr == 0 && out_cap == 0 {
        return src.len() as i32;
    }
    if out_ptr <= 0 || out_cap < 0 {
        return SORAOTO_E_INVALID_ARGUMENT;
    }
    if (out_cap as usize) < src.len() {
        return SORAOTO_E_BUFFER_TOO_SMALL;
    }
    let dst = out_ptr as u32 as *mut u8;
    ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len());
    src.len() as i32
}

#[no_mangle]
pub extern "C" fn soraoto_plugin_abi_version() -> i32 {
    SORAOTO_ABI_VERSION as i32
}

#[no_mangle]
pub extern "C" fn soraoto_plugin_init(host_abi: i32) -> i32 {
    let rt = unsafe { RUNTIME.get_mut() };
    if rt.state != LifecycleState::Created {
        return SORAOTO_E_BAD_STATE;
    }
    if ((host_abi as u32) >> 16) != 1 {
        return SORAOTO_E_INCOMPATIBLE_LAYOUT;
    }
    rt.state = LifecycleState::Initialized;
    SORAOTO_OK
}

#[no_mangle]
pub extern "C" fn soraoto_plugin_terminate() {
    let rt = unsafe { RUNTIME.get_mut() };
    if rt.state == LifecycleState::Initialized || rt.state == LifecycleState::Configured {
        rt.state = LifecycleState::Created;
        rt.config_len = 0;
        unsafe { ARENA.get_mut().reset() };
    }
}

#[no_mangle]
pub extern "C" fn soraoto_alloc(size: i32, align: i32) -> u32 {
    let rt = unsafe { RUNTIME.get_mut() };
    if rt.state == LifecycleState::Processing || size <= 0 || align < 8 || align > 64 {
        return 0;
    }
    let p = unsafe { ARENA.get_mut().alloc(size as usize, align as usize) };
    p as u32
}

#[no_mangle]
pub extern "C" fn soraoto_free(ptr: i32, size: i32, align: i32) {
    let rt = unsafe { RUNTIME.get_mut() };
    if rt.state == LifecycleState::Processing || ptr <= 0 || size <= 0 || align < 8 || align > 64 {
        return;
    }
    unsafe { ARENA.get_mut().free(ptr as u32 as *mut u8, size as usize, align as usize) };
}

#[no_mangle]
pub extern "C" fn soraoto_plugin_control(
    opcode: i32,
    request_ptr: i32,
    request_len: i32,
    response_ptr: i32,
    response_capacity: i32,
) -> i32 {
    let rt = unsafe { RUNTIME.get_mut() };
    if (rt.state as u8) < (LifecycleState::Initialized as u8)
        || (rt.state as u8) > (LifecycleState::Active as u8)
    {
        return SORAOTO_E_BAD_STATE;
    }

    match opcode {
        SORAOTO_CONTROL_GET_DESCRIPTOR => {
            if request_len != 1 || request_ptr <= 0 {
                return SORAOTO_E_INVALID_ARGUMENT;
            }
            let b = unsafe { *(request_ptr as u32 as *const u8) };
            if b != 0xf6 {
                return SORAOTO_E_INVALID_ARGUMENT;
            }
            unsafe { write_response(&DESCRIPTOR_CBOR, response_ptr, response_capacity) }
        }
        SORAOTO_CONTROL_CONFIGURE => {
            if request_ptr <= 0 || request_len <= 0 || (request_len as usize) > CONFIG_BUF_CAP {
                return SORAOTO_E_INVALID_ARGUMENT;
            }
            let req = unsafe { slice::from_raw_parts(request_ptr as u32 as *const u8, request_len as usize) };
            let (sr, max_frames) = match parse_configure(req) {
                Some(v) if v.1 <= 8192 => v,
                _ => return SORAOTO_E_INVALID_ARGUMENT,
            };
            rt.config_bytes[..req.len()].copy_from_slice(req);
            rt.config_len = req.len();
            rt.ensure_engine().prepare(sr as f32, max_frames as usize);
            apply_default_params(rt);
            rt.state = LifecycleState::Configured;
            SORAOTO_OK
        }
        SORAOTO_CONTROL_GET_ACTIVE_CONFIG => {
            if (rt.state as u8) < (LifecycleState::Configured as u8) {
                return SORAOTO_E_BAD_STATE;
            }
            if request_len != 1 || request_ptr <= 0 {
                return SORAOTO_E_INVALID_ARGUMENT;
            }
            let b = unsafe { *(request_ptr as u32 as *const u8) };
            if b != 0xf6 {
                return SORAOTO_E_INVALID_ARGUMENT;
            }
            unsafe { write_response(&rt.config_bytes[..rt.config_len], response_ptr, response_capacity) }
        }
        SORAOTO_CONTROL_GET_PARAMETER_SNAPSHOT => {
            if request_len != 1 || request_ptr <= 0 {
                return SORAOTO_E_INVALID_ARGUMENT;
            }
            let b = unsafe { *(request_ptr as u32 as *const u8) };
            if b != 0xf6 {
                return SORAOTO_E_INVALID_ARGUMENT;
            }
            let need = parameter_snapshot_size(&PARAM_IDS);
            if response_ptr == 0 && response_capacity == 0 {
                return need as i32;
            }
            if response_ptr <= 0 || response_capacity < 0 {
                return SORAOTO_E_INVALID_ARGUMENT;
            }
            if (response_capacity as usize) < need {
                return SORAOTO_E_BUFFER_TOO_SMALL;
            }
            let out = unsafe {
                slice::from_raw_parts_mut(response_ptr as u32 as *mut u8, response_capacity as usize)
            };
            match write_parameter_snapshot(out, &PARAM_IDS, &rt.param_norm) {
                Some(n) => n as i32,
                None => SORAOTO_E_INTERNAL,
            }
        }
        SORAOTO_CONTROL_LOAD_FACTORY_PRESET => {
            if rt.state != LifecycleState::Configured && rt.state != LifecycleState::Active {
                return SORAOTO_E_BAD_STATE;
            }
            if request_ptr <= 0 || request_len <= 0 || response_ptr != 0 || response_capacity != 0 {
                return SORAOTO_E_INVALID_ARGUMENT;
            }
            let req = unsafe { slice::from_raw_parts(request_ptr as u32 as *const u8, request_len as usize) };
            let (preset_id, _) = match parse_u32_field_map(req, b"preset_id", None) {
                Some(v) => v,
                None => return SORAOTO_E_INVALID_ARGUMENT,
            };
            if apply_factory_preset(rt, preset_id) {
                SORAOTO_OK
            } else {
                SORAOTO_E_INVALID_ARGUMENT
            }
        }
        SORAOTO_CONTROL_GET_PROGRAM_INFO => {
            if request_ptr <= 0 || request_len <= 0 {
                return SORAOTO_E_INVALID_ARGUMENT;
            }
            let req = unsafe { slice::from_raw_parts(request_ptr as u32 as *const u8, request_len as usize) };
            let (list_id, prog_id) =
                match parse_u32_field_map(req, b"program_list_id", Some(b"program_id")) {
                    Some(v) => v,
                    None => return SORAOTO_E_INVALID_ARGUMENT,
                };
            if list_id != PLUGIN_PROGRAM_LIST_ID {
                return SORAOTO_E_INVALID_ARGUMENT;
            }
            for i in 0..PROGRAM_IDS.len() {
                if PROGRAM_IDS[i] == prog_id {
                    let a = PROGRAM_INFO_OFFSETS[i];
                    let b = PROGRAM_INFO_OFFSETS[i + 1];
                    return unsafe {
                        write_response(&PROGRAM_INFO_BYTES[a..b], response_ptr, response_capacity)
                    };
                }
            }
            SORAOTO_E_INVALID_ARGUMENT
        }
        SORAOTO_CONTROL_LOAD_PROGRAM => {
            if rt.state != LifecycleState::Configured && rt.state != LifecycleState::Active {
                return SORAOTO_E_BAD_STATE;
            }
            if request_ptr <= 0 || request_len <= 0 || response_ptr != 0 || response_capacity != 0 {
                return SORAOTO_E_INVALID_ARGUMENT;
            }
            let req = unsafe { slice::from_raw_parts(request_ptr as u32 as *const u8, request_len as usize) };
            let (list_id, prog_id) =
                match parse_u32_field_map(req, b"program_list_id", Some(b"program_id")) {
                    Some(v) => v,
                    None => return SORAOTO_E_INVALID_ARGUMENT,
                };
            if list_id != PLUGIN_PROGRAM_LIST_ID {
                return SORAOTO_E_INVALID_ARGUMENT;
            }
            if apply_factory_preset(rt, prog_id) {
                SORAOTO_OK
            } else {
                SORAOTO_E_INVALID_ARGUMENT
            }
        }
        _ => SORAOTO_E_UNSUPPORTED,
    }
}

#[no_mangle]
pub extern "C" fn soraoto_plugin_activate() -> i32 {
    let rt = unsafe { RUNTIME.get_mut() };
    if rt.state != LifecycleState::Configured {
        return SORAOTO_E_BAD_STATE;
    }
    rt.state = LifecycleState::Active;
    SORAOTO_OK
}

#[no_mangle]
pub extern "C" fn soraoto_plugin_deactivate() {
    let rt = unsafe { RUNTIME.get_mut() };
    if rt.state == LifecycleState::Active {
        rt.state = LifecycleState::Configured;
    }
}

#[no_mangle]
pub extern "C" fn soraoto_plugin_start_processing() -> i32 {
    let rt = unsafe { RUNTIME.get_mut() };
    if rt.state != LifecycleState::Active {
        return SORAOTO_E_BAD_STATE;
    }
    rt.state = LifecycleState::Processing;
    SORAOTO_OK
}

#[no_mangle]
pub extern "C" fn soraoto_plugin_stop_processing() {
    let rt = unsafe { RUNTIME.get_mut() };
    if rt.state == LifecycleState::Processing {
        rt.state = LifecycleState::Active;
    }
}

#[no_mangle]
pub extern "C" fn soraoto_plugin_reset() {
    let rt = unsafe { RUNTIME.get_mut() };
    if rt.state == LifecycleState::Active {
        rt.ensure_engine().reset(0);
    }
}

#[no_mangle]
pub extern "C" fn soraoto_plugin_latency_samples() -> i32 {
    0
}

#[no_mangle]
pub extern "C" fn soraoto_plugin_tail_samples() -> i64 {
    let rt = unsafe { RUNTIME.get_mut() };
    if (rt.state as u8) >= (LifecycleState::Configured as u8) {
        rt.ensure_engine().tail_samples() as i64
    } else {
        0
    }
}

#[derive(Copy, Clone)]
struct ParamRamp {
    next_idx: u32,
    anchor_sample: u32,
    anchor_norm: f32,
}

fn find_next_param(params: &[SoraotoParameterPointV1], start: usize, id: u32) -> u32 {
    let mut i = start;
    while i < params.len() {
        if params[i].parameter_id == id {
            return i as u32;
        }
        i += 1;
    }
    NO_POINT
}

fn dispatch_events_at(
    rt: &mut PluginRuntime,
    events: &[SoraotoRealtimeEventV1],
    ei: &mut usize,
    sample: u32,
) {
    while *ei < events.len() {
        let ev = &events[*ei];
        if ev.sample_offset > sample {
            break;
        }
        if ev.sample_offset == sample {
            match ev.kind {
                SORAOTO_EVENT_NOTE_ON => {
                    let note = ev.read_note_payload();
                    let mut string_opt: Option<u8> = None;
                    let mut fret_opt: Option<i32> = None;
                    let mut pick_dir = PickDirection::Auto;
                    let mut harmonic_node: i32 = 0;

                    // Look ahead for same-sample, same-event_id one-shot NOTE_EXPRESSION_INT
                    let mut look = *ei + 1;
                    while look < events.len() {
                        let next_ev = &events[look];
                        if next_ev.sample_offset != sample {
                            break;
                        }
                        if next_ev.event_id == ev.event_id
                            && next_ev.kind == SORAOTO_EVENT_NOTE_EXPRESSION_INT
                        {
                            let expr = next_ev.read_note_expression_int();
                            match expr.expression_id {
                                EXPR_GUITAR_STRING => {
                                    if (1..=6).contains(&expr.value) {
                                        string_opt = Some(expr.value as u8);
                                    }
                                }
                                EXPR_GUITAR_FRET => {
                                    if (0..=24).contains(&expr.value) {
                                        fret_opt = Some(expr.value as i32);
                                    }
                                }
                                EXPR_PICK_DIRECTION => {
                                    pick_dir = PickDirection::from_i64(expr.value);
                                }
                                EXPR_HARMONIC_NODE => {
                                    harmonic_node = expr.value as i32;
                                }
                                _ => {}
                            }
                        }
                        look += 1;
                    }

                    rt.ensure_engine().handle_event(GuitarEvent::NoteOn {
                        event_id: ev.event_id,
                        pitch_semitones: note.pitch_semitones as f32,
                        velocity: note.velocity,
                        articulation: Articulation::from_id(note.articulation_id),
                        string: string_opt,
                        fret: fret_opt,
                        pick_direction: pick_dir,
                        harmonic_node,
                    });
                }
                SORAOTO_EVENT_NOTE_OFF => {
                    let note = ev.read_note_payload();
                    rt.ensure_engine().handle_event(GuitarEvent::NoteOff {
                        event_id: ev.event_id,
                        release_velocity: note.velocity,
                    });
                }
                SORAOTO_EVENT_NOTE_EXPRESSION => {
                    let expr = ev.read_note_expression();
                    let v = expr.value as f32;
                    let gev = match expr.expression_id {
                        SORAOTO_EXPR_PITCH => Some(GuitarEvent::PitchBend {
                            event_id: ev.event_id,
                            semitones: v,
                        }),
                        SORAOTO_EXPR_PRESSURE => Some(GuitarEvent::Pressure {
                            event_id: ev.event_id,
                            value: v,
                        }),
                        SORAOTO_EXPR_TIMBRE => Some(GuitarEvent::Timbre {
                            event_id: ev.event_id,
                            value: v,
                        }),
                        SORAOTO_EXPR_BRIGHTNESS => Some(GuitarEvent::Brightness {
                            event_id: ev.event_id,
                            value: v,
                        }),
                        SORAOTO_EXPR_VIBRATO => Some(GuitarEvent::Vibrato {
                            event_id: ev.event_id,
                            depth_norm: v,
                        }),
                        _ => None,
                    };
                    if let Some(g) = gev {
                        rt.ensure_engine().handle_event(g);
                    }
                }
                SORAOTO_EVENT_CONTROLLER => {
                    let cc = ev.read_controller();
                    let v = cc.value as f32;
                    let gev = match cc.controller_id {
                        CC_PALM_MUTE => Some(GuitarEvent::ControllerPalmMute(v)),
                        CC_LET_RING => Some(GuitarEvent::ControllerLetRing(v)),
                        CC_DAMPER => Some(GuitarEvent::ControllerDamper(v)),
                        CC_PICK_POSITION => Some(GuitarEvent::ControllerPickPosition(v)),
                        _ => None,
                    };
                    if let Some(g) = gev {
                        rt.ensure_engine().handle_event(g);
                    }
                }
                SORAOTO_EVENT_PROGRAM_CHANGE => {
                    let pc = ev.read_program_change();
                    if pc.program_list_id == PLUGIN_PROGRAM_LIST_ID {
                        apply_factory_preset(rt, pc.program_id);
                    }
                }
                _ => {}
            }
        }
        *ei += 1;
    }
}

#[no_mangle]
pub extern "C" fn soraoto_plugin_process(process_block_ptr: i32) -> i32 {
    let rt = unsafe { RUNTIME.get_mut() };
    if rt.state != LifecycleState::Processing {
        return SORAOTO_E_BAD_STATE;
    }
    if process_block_ptr <= 0 {
        return SORAOTO_E_INVALID_ARGUMENT;
    }
    let pb = unsafe { &mut *(process_block_ptr as u32 as *mut SoraotoProcessBlockV1) };
    if pb.size < 176 || pb.abi_version != SORAOTO_ABI_VERSION {
        return SORAOTO_E_INVALID_ARGUMENT;
    }
    if pb.audio_outputs_count < 1 || pb.audio_outputs_ptr == 0 {
        return SORAOTO_E_INCOMPATIBLE_LAYOUT;
    }

    let out_bus = unsafe { &mut *(pb.audio_outputs_ptr as *mut SoraotoAudioBusBufferV1) };
    if out_bus.channel_count < 2 || out_bus.channels_ptr == 0 {
        return SORAOTO_E_INCOMPATIBLE_LAYOUT;
    }
    let ch_ptrs = unsafe { slice::from_raw_parts(out_bus.channels_ptr as *const u32, 2) };
    if ch_ptrs[0] == 0 || ch_ptrs[1] == 0 {
        return SORAOTO_E_INVALID_ARGUMENT;
    }

    let frames = pb.num_frames as usize;
    let events: &[SoraotoRealtimeEventV1] = if pb.input_events_count > 0 && pb.input_events_ptr != 0 {
        unsafe {
            slice::from_raw_parts(
                pb.input_events_ptr as *const SoraotoRealtimeEventV1,
                pb.input_events_count as usize,
            )
        }
    } else {
        &[]
    };
    let params: &[SoraotoParameterPointV1] = if pb.input_params_count > 0 && pb.input_params_ptr != 0 {
        unsafe {
            slice::from_raw_parts(
                pb.input_params_ptr as *const SoraotoParameterPointV1,
                pb.input_params_count as usize,
            )
        }
    } else {
        &[]
    };

    let mut ei = 0usize;
    if frames == 0 {
        for p in params {
            if p.sample_offset == 0 {
                apply_param_id(rt, p.parameter_id, p.normalized_value);
            }
        }
        dispatch_events_at(rt, events, &mut ei, 0);
        return SORAOTO_OK;
    }

    let out_l = unsafe { slice::from_raw_parts_mut(ch_ptrs[0] as *mut f32, frames) };
    let out_r = unsafe { slice::from_raw_parts_mut(ch_ptrs[1] as *mut f32, frames) };

    let mut ramps = [ParamRamp {
        next_idx: NO_POINT,
        anchor_sample: 0,
        anchor_norm: 0.0,
    }; PLUGIN_PARAM_COUNT];

    for slot in 0..PLUGIN_PARAM_COUNT {
        ramps[slot].anchor_norm = rt.param_norm[slot];
        ramps[slot].next_idx = find_next_param(params, 0, PARAM_IDS[slot]);
    }

    let mut i = 0usize;
    while i < frames {
        let sample = i as u32;
        let mut has_active_ramp = false;
        let mut next_param_sample = frames as u32;

        for slot in 0..PLUGIN_PARAM_COUNT {
            let r = &mut ramps[slot];
            while r.next_idx != NO_POINT {
                let pt = &params[r.next_idx as usize];
                if pt.sample_offset > sample {
                    break;
                }
                let n = if pt.normalized_value.is_finite() {
                    pt.normalized_value.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                apply_param_slot(rt, slot, n);
                r.anchor_sample = pt.sample_offset;
                r.anchor_norm = n as f32;
                r.next_idx = find_next_param(params, (r.next_idx as usize) + 1, PARAM_IDS[slot]);
            }
            if r.next_idx != NO_POINT {
                let pt = &params[r.next_idx as usize];
                if pt.sample_offset < next_param_sample {
                    next_param_sample = pt.sample_offset;
                }
                if PARAM_INTERP[slot] != 0 && pt.sample_offset > sample && pt.sample_offset > r.anchor_sample {
                    let target = if pt.normalized_value.is_finite() {
                        pt.normalized_value.clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let t = (sample - r.anchor_sample) as f64
                        / (pt.sample_offset - r.anchor_sample) as f64;
                    let interp = (r.anchor_norm as f64) + (target - (r.anchor_norm as f64)) * t;
                    apply_param_slot(rt, slot, interp);
                    has_active_ramp = true;
                }
            }
        }

        dispatch_events_at(rt, events, &mut ei, sample);

        // Process contiguous segment up to the next event or parameter change (100% sample-accurate & bit-identical!)
        let seg_end = if has_active_ramp {
            i + 1
        } else {
            let next_ev_sample = if ei < events.len() {
                events[ei].sample_offset.min(frames as u32)
            } else {
                frames as u32
            };
            (next_ev_sample.min(next_param_sample) as usize).max(i + 1).min(frames)
        };

        rt.ensure_engine()
            .process_block(&mut out_l[i..seg_end], &mut out_r[i..seg_end]);
        i = seg_end;
    }

    out_bus.silence_mask = if rt.ensure_engine().is_silent() { 0b11 } else { 0 };
    pb.output_events_count = 0;
    pb.output_params_count = 0;
    pb.output_blob_size = 0;
    pb.asset_requests_count = 0;
    pb.host_requests_count = 0;
    pb.process_status_flags = if rt.ensure_engine().is_silent() { 1 } else { 0 };
    pb.data_exchange_packets_count = 0;
    SORAOTO_OK
}
