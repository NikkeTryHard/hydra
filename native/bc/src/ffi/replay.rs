//! C ABI single-game MJAI byte-buffer replay exports (v7 and v7.1).

use std::ffi::{c_char, c_int};
use std::ptr;

use super::error::{
    clear_last_error, free_leaked, leak_vec, pack_actions_i32_to_i8, parse_opt_path, set_last_error,
};
use crate::decompress::decompress_mjai_bytes;
use crate::mahjax_wire::{ACTION_WIDTH, TILE_FACES};
use crate::replay::replay_mjai_jsonl;
use crate::replay_v71::replay_mjai_jsonl_v71;

#[repr(C)]
pub struct H3BcReplayResult {
    pub tokens_bf16: *mut u16,
    pub tokens_len_u16: usize,
    pub actions_i8: *mut i8,
    pub actions_len_i8: usize,
    pub offsets_u32: *mut u32,
    pub legal_u8: *mut u8,
    pub chosen_u8: *mut u8,
    pub seats_u8: *mut u8,
    pub targets_f32: *mut f32,
    pub decisions: usize,
    pub action_rows: usize,
    pub scores: [i32; 4],
    pub ranks: [u8; 4],
    pub max_readout_tokens: u8,
}

#[repr(C)]
pub struct H3BcReplayV71Result {
    pub tokens_bf16: *mut u16,
    pub tokens_len_u16: usize,
    pub actions_i8: *mut i8,
    pub actions_len_i8: usize,
    pub offsets_u32: *mut u32,
    pub legal_u8: *mut u8,
    pub chosen_u8: *mut u8,
    pub seats_u8: *mut u8,
    pub targets_f32: *mut f32,
    pub b1_owner_u8: *mut u8,
    pub b2a_tenpai_u8: *mut u8,
    pub b2b_waits_u64: *mut u64,
    pub b3_delta_f32: *mut f32,
    pub b3_outcome_u8: *mut u8,
    pub decisions: usize,
    pub action_rows: usize,
    pub scores: [i32; 4],
    pub ranks: [u8; 4],
}

/// Replays a single raw or compressed MJAI JSONL payload into newly allocated buffers.
///
/// # Safety
/// `raw` must point to `raw_len` readable bytes. `out` must point to valid writable memory for
/// `H3BcReplayResult`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_bc_replay_bytes(
    raw: *const u8,
    raw_len: usize,
    out: *mut H3BcReplayResult,
) -> c_int {
    clear_last_error();
    if raw.is_null() || out.is_null() {
        set_last_error("raw and out must not be null".to_owned());
        return -1;
    }
    // SAFETY: Caller provided readable slice `[raw, raw + raw_len)`.
    let slice = unsafe { std::slice::from_raw_parts(raw, raw_len) };
    let game = match decompress_mjai_bytes(slice).and_then(|d| replay_mjai_jsonl(&d)) {
        Ok(g) => g,
        Err(e) => {
            set_last_error(e);
            return -1;
        }
    };

    let n_dec = game.legal.len();
    let n_act = game.actions_i32.len() / ACTION_WIDTH;
    let mut actions_i8 = Vec::with_capacity(game.actions_i32.len());
    pack_actions_i32_to_i8(&game.actions_i32, &mut actions_i8);

    let mut offsets_u32 = Vec::with_capacity(n_dec);
    let mut legal_u8 = Vec::with_capacity(n_dec);
    let mut chosen_u8 = Vec::with_capacity(n_dec);
    let mut row_off = 0u32;
    for i in 0..n_dec {
        let l = game.legal[i] as u8;
        offsets_u32.push(row_off);
        row_off += u32::from(l);
        legal_u8.push(l);
        chosen_u8.push(game.chosen_index[i] as u8);
    }

    let tokens_len = game.tokens_bf16.len();
    let actions_len = actions_i8.len();
    let res = H3BcReplayResult {
        tokens_bf16: leak_vec(game.tokens_bf16),
        tokens_len_u16: tokens_len,
        actions_i8: leak_vec(actions_i8),
        actions_len_i8: actions_len,
        offsets_u32: leak_vec(offsets_u32),
        legal_u8: leak_vec(legal_u8),
        chosen_u8: leak_vec(chosen_u8),
        seats_u8: leak_vec(game.seats),
        targets_f32: leak_vec(game.targets),
        decisions: n_dec,
        action_rows: n_act,
        scores: game.scores,
        ranks: game.ranks,
        max_readout_tokens: game.max_readout_tokens,
    };
    // SAFETY: Caller passed a valid writable pointer to `H3BcReplayResult`.
    unsafe {
        *out = res;
    }
    0
}

/// Frees buffers populated by [`h3_bc_replay_bytes`].
///
/// # Safety
/// `res` must be null or point to a `H3BcReplayResult` populated by `h3_bc_replay_bytes` whose
/// buffers have not yet been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_bc_replay_free(res: *mut H3BcReplayResult) {
    if res.is_null() {
        return;
    }
    // SAFETY: Buffers were allocated by `h3_bc_replay_bytes`.
    unsafe {
        let r = &mut *res;
        free_leaked(r.tokens_bf16, r.tokens_len_u16);
        free_leaked(r.actions_i8, r.actions_len_i8);
        free_leaked(r.offsets_u32, r.decisions);
        free_leaked(r.legal_u8, r.decisions);
        free_leaked(r.chosen_u8, r.decisions);
        free_leaked(r.seats_u8, r.decisions);
        free_leaked(r.targets_f32, r.decisions);
        *r = H3BcReplayResult {
            tokens_bf16: ptr::null_mut(),
            tokens_len_u16: 0,
            actions_i8: ptr::null_mut(),
            actions_len_i8: 0,
            offsets_u32: ptr::null_mut(),
            legal_u8: ptr::null_mut(),
            chosen_u8: ptr::null_mut(),
            seats_u8: ptr::null_mut(),
            targets_f32: ptr::null_mut(),
            decisions: 0,
            action_rows: 0,
            scores: [0; 4],
            ranks: [0; 4],
            max_readout_tokens: 0,
        };
    }
}

/// Replays a single raw or compressed MJAI JSONL payload into v7.1 `[39, 64]` BF16 tokens,
/// fused-Riichi `[K, 16]` `i8` descriptors (`0..124`), and B1/B2a/B2b/B3 belief targets.
///
/// # Safety
/// `raw` must point to `raw_len` readable bytes. `assets_dir_or_null`, when non-null, must be a
/// valid NUL-terminated UTF-8 string. `out` must point to valid writable `H3BcReplayV71Result`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_bc_replay_v71_bytes(
    raw: *const u8,
    raw_len: usize,
    assets_dir_or_null: *const c_char,
    out: *mut H3BcReplayV71Result,
) -> c_int {
    clear_last_error();
    if raw.is_null() || out.is_null() {
        set_last_error("raw and out must not be null".to_owned());
        return -1;
    }
    // SAFETY: Caller passes null or a valid NUL-terminated UTF-8 path.
    let assets_dir = match unsafe { parse_opt_path(assets_dir_or_null, "assets_dir") } {
        Ok(p) => p,
        Err(e) => {
            set_last_error(e);
            return -1;
        }
    };
    // SAFETY: Caller provided readable slice `[raw, raw + raw_len)`.
    let slice = unsafe { std::slice::from_raw_parts(raw, raw_len) };
    let game = match decompress_mjai_bytes(slice)
        .and_then(|d| replay_mjai_jsonl_v71(&d, assets_dir.as_deref()))
    {
        Ok(g) => g,
        Err(e) => {
            set_last_error(e);
            return -1;
        }
    };
    let n_dec = game.legal_u8.len();
    let n_act = game.actions_i8.len() / ACTION_WIDTH;
    let tokens_len = game.tokens_bf16.len();
    let actions_len = game.actions_i8.len();
    let res = H3BcReplayV71Result {
        tokens_bf16: leak_vec(game.tokens_bf16),
        tokens_len_u16: tokens_len,
        actions_i8: leak_vec(game.actions_i8),
        actions_len_i8: actions_len,
        offsets_u32: leak_vec(game.offsets_u32),
        legal_u8: leak_vec(game.legal_u8),
        chosen_u8: leak_vec(game.chosen_u8),
        seats_u8: leak_vec(game.seats_u8),
        targets_f32: leak_vec(game.targets_f32),
        b1_owner_u8: leak_vec(game.b1_owner_u8),
        b2a_tenpai_u8: leak_vec(game.b2a_tenpai_u8),
        b2b_waits_u64: leak_vec(game.b2b_waits_u64),
        b3_delta_f32: leak_vec(game.b3_delta_f32),
        b3_outcome_u8: leak_vec(game.b3_outcome_u8),
        decisions: n_dec,
        action_rows: n_act,
        scores: game.scores,
        ranks: game.ranks,
    };
    // SAFETY: Caller passed a valid writable pointer to `H3BcReplayV71Result`.
    unsafe {
        *out = res;
    }
    0
}

/// Frees buffers populated by [`h3_bc_replay_v71_bytes`].
///
/// # Safety
/// `res` must be null or point to a live `H3BcReplayV71Result` from `h3_bc_replay_v71_bytes`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_bc_replay_v71_free(res: *mut H3BcReplayV71Result) {
    if res.is_null() {
        return;
    }
    // SAFETY: Buffers were allocated by `h3_bc_replay_v71_bytes`.
    unsafe {
        let r = &mut *res;
        free_leaked(r.tokens_bf16, r.tokens_len_u16);
        free_leaked(r.actions_i8, r.actions_len_i8);
        free_leaked(r.offsets_u32, r.decisions);
        free_leaked(r.legal_u8, r.decisions);
        free_leaked(r.chosen_u8, r.decisions);
        free_leaked(r.seats_u8, r.decisions);
        free_leaked(r.targets_f32, r.decisions);
        free_leaked(r.b1_owner_u8, r.decisions * TILE_FACES);
        free_leaked(r.b2a_tenpai_u8, r.decisions * 3);
        free_leaked(r.b2b_waits_u64, r.decisions * 3);
        free_leaked(r.b3_delta_f32, r.decisions);
        free_leaked(r.b3_outcome_u8, r.decisions);
        *r = H3BcReplayV71Result {
            tokens_bf16: ptr::null_mut(),
            tokens_len_u16: 0,
            actions_i8: ptr::null_mut(),
            actions_len_i8: 0,
            offsets_u32: ptr::null_mut(),
            legal_u8: ptr::null_mut(),
            chosen_u8: ptr::null_mut(),
            seats_u8: ptr::null_mut(),
            targets_f32: ptr::null_mut(),
            b1_owner_u8: ptr::null_mut(),
            b2a_tenpai_u8: ptr::null_mut(),
            b2b_waits_u64: ptr::null_mut(),
            b3_delta_f32: ptr::null_mut(),
            b3_outcome_u8: ptr::null_mut(),
            decisions: 0,
            action_rows: 0,
            scores: [0; 4],
            ranks: [0; 4],
        };
    }
}
