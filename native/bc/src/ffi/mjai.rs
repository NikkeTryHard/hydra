//! C ABI exports for zero-leakage live MJAI session pools (`hydra3 mjai-serve`).

use std::ffi::{c_char, c_int};
use std::ptr;

use super::error::{clear_last_error, parse_opt_path, set_last_error};
use crate::mahjax_wire::ACTION_WIDTH;
use crate::mjai_serve::{H3MjaiOorasuMeta, H3MjaiPublicState, H3MjaiSession};

/// Allocates a stateful zero-leakage live MJAI session pool indexed by `slot`.
#[unsafe(no_mangle)]
pub extern "C" fn h3_mjai_session_new() -> *mut H3MjaiSession {
    Box::into_raw(Box::new(H3MjaiSession::new()))
}

/// Allocates a stateful zero-leakage v7.1 (`[39, 64]` + fused Riichi) live MJAI session pool.
///
/// # Safety
/// `assets_dir_or_null`, when non-null, must be a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_mjai_session_new_v71(
    assets_dir_or_null: *const c_char,
) -> *mut H3MjaiSession {
    clear_last_error();
    // SAFETY: Caller passes null or a valid NUL-terminated UTF-8 path.
    let assets_dir = match unsafe { parse_opt_path(assets_dir_or_null, "assets_dir") } {
        Ok(p) => p,
        Err(e) => {
            set_last_error(e);
            return ptr::null_mut();
        }
    };
    match H3MjaiSession::new_v71(assets_dir.as_deref()) {
        Ok(sess) => Box::into_raw(Box::new(sess)),
        Err(e) => {
            set_last_error(e);
            ptr::null_mut()
        }
    }
}

/// Frees a session previously allocated by [`h3_mjai_session_new`].
///
/// # Safety
/// `s` must be null or a live pointer returned by `h3_mjai_session_new` not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_mjai_session_free(s: *mut H3MjaiSession) {
    if !s.is_null() {
        // SAFETY: `s` was allocated by `h3_mjai_session_new`.
        unsafe {
            let _ = Box::from_raw(s);
        }
    }
}

/// Resets `slot` to a fresh live game state tracking focal seat `player_id` (0..4).
///
/// # Safety
/// `s` must be a valid non-null pointer returned by `h3_mjai_session_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_mjai_session_reset_game(
    s: *mut H3MjaiSession,
    slot: u32,
    player_id: u8,
) -> c_int {
    clear_last_error();
    if s.is_null() {
        set_last_error("session must not be null".to_owned());
        return -1;
    }
    // SAFETY: Caller passed a valid live `H3MjaiSession` pointer.
    let sess = unsafe { &mut *s };
    match sess.reset_game(slot as usize, player_id) {
        Ok(()) => 0,
        Err(e) => {
            set_last_error(e);
            -1
        }
    }
}

/// Feeds incremental MJAI JSON events into `slot` and encodes `[39*48]` BF16 tokens,
/// `[legal_count*16]` int8 action descriptors, and `action_ids[legal_count]`.
///
/// # Safety
/// `s` and all output pointers must be valid writable memory; `events_json` must point to
/// `events_len` readable UTF-8 bytes when `events_len > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_mjai_session_encode(
    s: *mut H3MjaiSession,
    slot: u32,
    events_json: *const c_char,
    events_len: usize,
    tokens_bf16_out: *mut u16,
    actions_i8_out: *mut i8,
    actions_cap_rows: usize,
    legal_count_out: *mut u8,
    action_ids_out: *mut u8,
) -> c_int {
    clear_last_error();
    if s.is_null()
        || tokens_bf16_out.is_null()
        || actions_i8_out.is_null()
        || legal_count_out.is_null()
        || action_ids_out.is_null()
    {
        set_last_error("session and output pointers must not be null".to_owned());
        return -1;
    }
    let events_str = if events_len == 0 {
        ""
    } else if events_json.is_null() {
        set_last_error("events_json is null with nonzero events_len".to_owned());
        return -1;
    } else {
        // SAFETY: Caller provided readable byte slice of length `events_len`.
        let bytes = unsafe { std::slice::from_raw_parts(events_json.cast::<u8>(), events_len) };
        match std::str::from_utf8(bytes) {
            Ok(v) => v,
            Err(e) => {
                set_last_error(format!("events_json invalid UTF-8: {e}"));
                return -1;
            }
        }
    };
    // SAFETY: Caller passed a valid live `H3MjaiSession` pointer.
    let sess = unsafe { &mut *s };
    let enc = match sess.encode(slot as usize, events_str) {
        Ok(v) => v,
        Err(e) => {
            set_last_error(e);
            return -1;
        }
    };
    let lc = usize::from(enc.legal_count);
    if lc > actions_cap_rows {
        set_last_error(format!(
            "actions_cap_rows too small: need {lc}, have {actions_cap_rows}"
        ));
        return -1;
    }
    // SAFETY: Caller provided non-overlapping writable output buffers with sufficient capacity.
    unsafe {
        ptr::copy_nonoverlapping(
            enc.tokens_bf16.as_ptr(),
            tokens_bf16_out,
            enc.tokens_bf16.len(),
        );
        if lc > 0 {
            ptr::copy_nonoverlapping(enc.actions_i8.as_ptr(), actions_i8_out, lc * ACTION_WIDTH);
            ptr::copy_nonoverlapping(enc.action_ids.as_ptr(), action_ids_out, lc);
        }
        *legal_count_out = enc.legal_count;
    }
    0
}

/// Formats a legal `action_id` for `slot` into canonical MJAI reaction JSON (NUL-terminated).
/// Returns `-1` if `action_id` is illegal or buffer is too small.
///
/// # Safety
/// `s`, `json_buf_out` (`json_buf_cap` bytes), and `json_len_out` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_mjai_session_format_action(
    s: *mut H3MjaiSession,
    slot: u32,
    action_id: u8,
    json_buf_out: *mut c_char,
    json_buf_cap: usize,
    json_len_out: *mut usize,
) -> c_int {
    clear_last_error();
    if s.is_null() || json_buf_out.is_null() || json_len_out.is_null() {
        set_last_error("session, json_buf_out, and json_len_out must not be null".to_owned());
        return -1;
    }
    // SAFETY: Caller passed a valid live `H3MjaiSession` pointer.
    let sess = unsafe { &mut *s };
    let json = match sess.format_action(slot as usize, action_id) {
        Ok(v) => v,
        Err(e) => {
            set_last_error(e);
            return -1;
        }
    };
    let bytes = json.as_bytes();
    if bytes.len() + 1 > json_buf_cap {
        set_last_error(format!(
            "json_buf_cap too small: need {}, have {json_buf_cap}",
            bytes.len() + 1
        ));
        return -1;
    }
    // SAFETY: Caller provided writable buffer of `json_buf_cap >= bytes.len() + 1` bytes.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), json_buf_out.cast::<u8>(), bytes.len());
        *json_buf_out.add(bytes.len()) = 0;
        *json_len_out = bytes.len();
    }
    0
}

/// Reads exact All-Last (Oorasu) metadata & deterministic Ron/Tsumo win scores for `slot`.
///
/// # Safety
/// `s` and `meta_out` must be valid non-null pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_mjai_session_oorasu_meta(
    s: *const H3MjaiSession,
    slot: u32,
    meta_out: *mut H3MjaiOorasuMeta,
) -> c_int {
    clear_last_error();
    if s.is_null() || meta_out.is_null() {
        set_last_error("session and meta_out must not be null".to_owned());
        return -1;
    }
    // SAFETY: Caller passed a valid live `H3MjaiSession` pointer.
    let sess = unsafe { &*s };
    match sess.oorasu_meta(slot as usize) {
        Ok(m) => {
            // SAFETY: Caller provided valid writable `meta_out`.
            unsafe {
                *meta_out = m;
            }
            0
        }
        Err(e) => {
            set_last_error(e);
            -1
        }
    }
}

/// Feeds incremental MJAI JSON events into `slot` without encoding a Hero decision (for pondering).
///
/// # Safety
/// `s` must be a valid non-null `H3MjaiSession`. If `events_len > 0`, `events_json` must point to
/// `events_len` readable UTF-8 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_mjai_session_feed(
    s: *mut H3MjaiSession,
    slot: u32,
    events_json: *const c_char,
    events_len: usize,
) -> c_int {
    clear_last_error();
    if s.is_null() {
        set_last_error("session must not be null".to_owned());
        return -1;
    }
    let evs = if events_len == 0 {
        ""
    } else {
        if events_json.is_null() {
            set_last_error("events_json null with non-zero length".to_owned());
            return -1;
        }
        // SAFETY: Caller guaranteed `events_json` points to `events_len` readable bytes.
        let bytes = unsafe { std::slice::from_raw_parts(events_json.cast::<u8>(), events_len) };
        match std::str::from_utf8(bytes) {
            Ok(v) => v,
            Err(e) => {
                set_last_error(format!("events_json invalid utf-8: {e}"));
                return -1;
            }
        }
    };
    // SAFETY: Caller passed a valid live mutable `H3MjaiSession` pointer.
    let sess = unsafe { &mut *s };
    match sess.feed(slot as usize, evs) {
        Ok(()) => 0,
        Err(e) => {
            set_last_error(e);
            -1
        }
    }
}

/// Reads zero-leakage public table state + focal Hero hand for `slot` (used by Rung-1 search).
///
/// # Safety
/// `s` and `out` must be valid non-null pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_mjai_session_public_state(
    s: *const H3MjaiSession,
    slot: u32,
    out: *mut H3MjaiPublicState,
) -> c_int {
    clear_last_error();
    if s.is_null() || out.is_null() {
        set_last_error("session and out must not be null".to_owned());
        return -1;
    }
    // SAFETY: Caller passed a valid live `H3MjaiSession` pointer.
    let sess = unsafe { &*s };
    match sess.public_state(slot as usize) {
        Ok(st) => {
            // SAFETY: Caller provided valid writable `out`.
            unsafe {
                *out = st;
            }
            0
        }
        Err(e) => {
            set_last_error(e);
            -1
        }
    }
}
