use core::mem::size_of;

pub const SORAOTO_ABI_VERSION: u32 = 0x0001_0000;

pub const SORAOTO_OK: i32 = 0;
pub const SORAOTO_E_INVALID_ARGUMENT: i32 = -1;
pub const SORAOTO_E_BAD_STATE: i32 = -2;
pub const SORAOTO_E_UNSUPPORTED: i32 = -3;
pub const SORAOTO_E_BUFFER_TOO_SMALL: i32 = -4;
pub const SORAOTO_E_INCOMPATIBLE_LAYOUT: i32 = -5;
pub const SORAOTO_E_OUT_OF_MEMORY: i32 = -6;
pub const SORAOTO_E_INTERNAL: i32 = -9;

// Control opcodes
pub const SORAOTO_CONTROL_GET_DESCRIPTOR: i32 = 1;
pub const SORAOTO_CONTROL_CONFIGURE: i32 = 2;
pub const SORAOTO_CONTROL_GET_ACTIVE_CONFIG: i32 = 3;
pub const SORAOTO_CONTROL_GET_PARAMETER_SNAPSHOT: i32 = 4;
pub const SORAOTO_CONTROL_LOAD_FACTORY_PRESET: i32 = 10;
pub const SORAOTO_CONTROL_GET_PROGRAM_INFO: i32 = 20;
pub const SORAOTO_CONTROL_LOAD_PROGRAM: i32 = 21;

// Realtime event kinds
pub const SORAOTO_EVENT_NOTE_ON: u16 = 1;
pub const SORAOTO_EVENT_NOTE_OFF: u16 = 2;
pub const SORAOTO_EVENT_NOTE_EXPRESSION: u16 = 3;
pub const SORAOTO_EVENT_CONTROLLER: u16 = 4;
pub const SORAOTO_EVENT_PROGRAM_CHANGE: u16 = 5;
pub const SORAOTO_EVENT_NOTE_EXPRESSION_INT: u16 = 11;

// Standard NoteExpression IDs
pub const SORAOTO_EXPR_PITCH: u32 = 1;
pub const SORAOTO_EXPR_PRESSURE: u32 = 2;
pub const SORAOTO_EXPR_TIMBRE: u32 = 3;
pub const SORAOTO_EXPR_VOLUME: u32 = 4;
pub const SORAOTO_EXPR_PAN: u32 = 5;
pub const SORAOTO_EXPR_BRIGHTNESS: u32 = 6;
pub const SORAOTO_EXPR_VIBRATO: u32 = 7;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum LifecycleState {
    Created = 0,
    Initialized = 1,
    Configured = 2,
    Active = 3,
    Processing = 4,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SoraotoAudioBusBufferV1 {
    pub bus_id: u32,
    pub channel_count: u32,
    pub channels_ptr: u32,
    pub flags: u32,
    pub silence_mask: u64,
    pub reserved: u64,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SoraotoParameterPointV1 {
    pub parameter_id: u32,
    pub sample_offset: u32,
    pub normalized_value: f64,
    pub gesture_id: u64,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SoraotoRealtimeEventV1 {
    pub kind: u16,
    pub flags: u16,
    pub size: u32,
    pub bus_id: u32,
    pub sample_offset: u32,
    pub event_id: u64,
    pub payload: [u8; 40],
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SoraotoProcessContextV1 {
    pub size: u32,
    pub valid_flags: u32,
    pub state_flags: u64,
    pub project_sample: i64,
    pub continuous_sample: i64,
    pub beat_position: f64,
    pub bar_start_beat: f64,
    pub tempo_bpm: f64,
    pub cycle_start_beat: f64,
    pub cycle_end_beat: f64,
    pub time_sig_num: u32,
    pub time_sig_den: u32,
    pub system_time_ns: i64,
    pub smpte_offset_subframes: i32,
    pub frame_rate_num: u32,
    pub frame_rate_den: u32,
    pub frame_rate_flags: u32,
    pub samples_to_next_clock: i32,
    pub input_presentation_latency_samples: u32,
    pub output_presentation_latency_samples: u32,
    pub transport_epoch: u32,
    pub chord_key_pitch_class: u8,
    pub chord_bass_pitch_class: u8,
    pub chord_interval_mask: u16,
    pub scale_root_pitch_class: u8,
    pub reserved0: u8,
    pub scale_pitch_class_mask: u16,
    pub channel_context_revision: u64,
    pub reserved: [u8; 56],
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SoraotoProcessBlockV1 {
    pub size: u32,
    pub abi_version: u32,
    pub num_frames: u32,
    pub flags: u32,
    pub audio_inputs_ptr: u32,
    pub audio_inputs_count: u32,
    pub audio_outputs_ptr: u32,
    pub audio_outputs_count: u32,
    pub input_events_ptr: u32,
    pub input_events_count: u32,
    pub output_events_ptr: u32,
    pub output_events_capacity: u32,
    pub output_events_count: u32,
    pub reserved0: u32,
    pub input_params_ptr: u32,
    pub input_params_count: u32,
    pub output_params_ptr: u32,
    pub output_params_capacity: u32,
    pub output_params_count: u32,
    pub reserved1: u32,
    pub modulations_ptr: u32,
    pub modulations_count: u32,
    pub context_ptr: u32,
    pub reserved2: u32,
    pub input_blob_ptr: u32,
    pub input_blob_size: u32,
    pub output_blob_ptr: u32,
    pub output_blob_capacity: u32,
    pub output_blob_size: u32,
    pub reserved3: u32,
    pub asset_requests_ptr: u32,
    pub asset_requests_capacity: u32,
    pub asset_requests_count: u32,
    pub asset_completions_ptr: u32,
    pub asset_completions_count: u32,
    pub host_requests_ptr: u32,
    pub host_requests_capacity: u32,
    pub host_requests_count: u32,
    pub process_status_flags: u32,
    pub reserved4: u32,
    pub data_exchange_packets_ptr: u32,
    pub data_exchange_packets_capacity: u32,
    pub data_exchange_packets_count: u32,
    pub reserved5: u32,
}

const _: () = {
    assert!(size_of::<SoraotoAudioBusBufferV1>() == 32);
    assert!(size_of::<SoraotoParameterPointV1>() == 24);
    assert!(size_of::<SoraotoRealtimeEventV1>() == 64);
    assert!(size_of::<SoraotoProcessContextV1>() == 192);
    assert!(size_of::<SoraotoProcessBlockV1>() == 176);
};

#[derive(Copy, Clone, Debug)]
pub struct NotePayload {
    pub pitch_semitones: f64,
    pub velocity: f32,
    pub unit_id: u32,
    pub channel: u16,
    pub articulation_id: u32,
    pub length_samples_hint: u32,
}

#[derive(Copy, Clone, Debug)]
pub struct NoteExpressionPayload {
    pub expression_id: u32,
    pub unit_id: u32,
    pub value: f64,
}

#[derive(Copy, Clone, Debug)]
pub struct NoteExpressionIntPayload {
    pub expression_id: u32,
    pub unit_id: u32,
    pub value: i64,
}

#[derive(Copy, Clone, Debug)]
pub struct ControllerPayload {
    pub controller_id: u32,
    pub channel: u16,
    pub group: u16,
    pub value: f64,
}

#[derive(Copy, Clone, Debug)]
pub struct ProgramChangePayload {
    pub program_list_id: u32,
    pub program_id: u32,
    pub unit_id: u32,
}

impl SoraotoRealtimeEventV1 {
    #[inline]
    pub fn read_note_payload(&self) -> NotePayload {
        let p = &self.payload;
        NotePayload {
            pitch_semitones: f64::from_le_bytes([p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]]),
            velocity: f32::from_le_bytes([p[8], p[9], p[10], p[11]]),
            unit_id: u32::from_le_bytes([p[12], p[13], p[14], p[15]]),
            channel: u16::from_le_bytes([p[16], p[17]]),
            articulation_id: u32::from_le_bytes([p[20], p[21], p[22], p[23]]),
            length_samples_hint: u32::from_le_bytes([p[24], p[25], p[26], p[27]]),
        }
    }

    #[inline]
    pub fn read_note_expression(&self) -> NoteExpressionPayload {
        let p = &self.payload;
        NoteExpressionPayload {
            expression_id: u32::from_le_bytes([p[0], p[1], p[2], p[3]]),
            unit_id: u32::from_le_bytes([p[4], p[5], p[6], p[7]]),
            value: f64::from_le_bytes([p[8], p[9], p[10], p[11], p[12], p[13], p[14], p[15]]),
        }
    }

    #[inline]
    pub fn read_note_expression_int(&self) -> NoteExpressionIntPayload {
        let p = &self.payload;
        NoteExpressionIntPayload {
            expression_id: u32::from_le_bytes([p[0], p[1], p[2], p[3]]),
            unit_id: u32::from_le_bytes([p[4], p[5], p[6], p[7]]),
            value: i64::from_le_bytes([p[8], p[9], p[10], p[11], p[12], p[13], p[14], p[15]]),
        }
    }

    #[inline]
    pub fn read_controller(&self) -> ControllerPayload {
        let p = &self.payload;
        ControllerPayload {
            controller_id: u32::from_le_bytes([p[0], p[1], p[2], p[3]]),
            channel: u16::from_le_bytes([p[4], p[5]]),
            group: u16::from_le_bytes([p[6], p[7]]),
            value: f64::from_le_bytes([p[8], p[9], p[10], p[11], p[12], p[13], p[14], p[15]]),
        }
    }

    #[inline]
    pub fn read_program_change(&self) -> ProgramChangePayload {
        let p = &self.payload;
        ProgramChangePayload {
            program_list_id: u32::from_le_bytes([p[0], p[1], p[2], p[3]]),
            program_id: u32::from_le_bytes([p[4], p[5], p[6], p[7]]),
            unit_id: u32::from_le_bytes([p[8], p[9], p[10], p[11]]),
        }
    }
}
