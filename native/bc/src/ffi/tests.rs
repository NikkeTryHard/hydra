mod mjai_session;
mod v71_critic;
mod v71_parallel;
mod v71_stream;
mod v71_wire;
mod val_dirs;

use std::collections::BTreeMap;
use std::ffi::{CStr, CString, c_char};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::ptr;

use super::*;
use crate::decompress::read_mjai_file;
use crate::grp_eb::{GRP_INPUT_DIM, GRP_MAGIC, GRP_OUT_DIM};
use crate::mahjax_wire::{
    ACTION_RIICHI, ACTION_TSUMOGIRI, ACTION_WIDTH, KIND_RIICHI_DISCARD, SOURCE_ABSENT, TILE_FACES,
    TOKEN_ELEMS, f32_to_bf16,
};
use crate::mahjax_wire_v71::{
    ACTION_RIICHI_DISCARD_FIRST, ACTION_RIICHI_TSUMOGIRI, RECENCY_STEP_LUT, RECENCY_TURN_LUT,
    TOKEN_ELEMS_V71, TOKEN_WIDTH_V71,
};
use crate::replay_v71::replay_mjai_jsonl_v71;

fn crc32_u16_le(vals: &[u16]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &v in vals {
        for b in v.to_le_bytes() {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if (crc & 1) != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
    }
    !crc
}
