//! PyO3-free C ABI static library for multi-core deduplicated MJAI corpus indexing,
//! MahJax-wire replay, and double-buffered streaming into caller-owned pinned host buffers.

mod augment;
mod decompress;
mod grp_eb;
mod index;
mod mahjax_wire;
mod mahjax_wire_v71;
mod mjai_serve;
mod replay;
mod replay_v71;
mod reservoir;
mod shanten_v71;

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_int};
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use crossbeam_channel::{Receiver, Sender, bounded};
use rayon::prelude::*;

use self::augment::{augment_decision_mp_swap, should_swap_seeded};
pub use self::augment::{
    S3_SUIT_INV, S3_SUIT_PERMS, S3AugmentAux, S3GuardMode, augment_decision_s3_v72,
    permute_action_id_s3, permute_face_s3, permute_waits_mask_s3, pick_s3_perm_seeded,
};
use self::decompress::{decompress_mjai_bytes, read_mjai_file};
use self::grp_eb::{GrpModel, PlayerWeights, clamp_actor_weight, compute_game_soft_targets};
use self::index::{
    CorpusManifest, build_manifest_filtered, compute_filter_sig, load_manifest_checked,
    save_manifest, shuffle_strings,
};
pub use self::mjai_serve::{H3MjaiOorasuMeta, H3MjaiPublicState, H3MjaiSession};
use self::mahjax_wire::{ACTION_WIDTH, TILE_FACES, TOKEN_ELEMS};
use self::mahjax_wire_v71::TOKEN_ELEMS_V71;
use self::replay::{EncodedGame, replay_mjai_jsonl};
use self::replay_v71::replay_mjai_jsonl_v71;
use self::reservoir::{
    EncodedV71Chunk, PreparedGameV71, PushGameSlice, ReservoirDecisionMeta, ReservoirV71,
};
use self::shanten_v71::shanten_table;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn set_last_error(msg: String) {
    let raw = msg.replace('\0', " ");
    let cstr = CString::new(raw).unwrap_or_default();
    LAST_ERROR.with(|cell| {
        *cell.borrow_mut() = cstr;
    });
}

fn clear_last_error() {
    LAST_ERROR.with(|cell| {
        *cell.borrow_mut() = CString::default();
    });
}

unsafe fn cstr_to_str<'a>(ptr: *const c_char, label: &str) -> Result<&'a str, String> {
    if ptr.is_null() {
        return Err(format!("{label} must not be null"));
    }
    // SAFETY: Caller passed a valid NUL-terminated C string.
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|e| format!("{label} is not valid UTF-8: {e}"))
}

#[repr(C)]
pub struct H3BcManifestSummary {
    pub train_count: usize,
    pub val_count: usize,
    pub total_files: usize,
    pub skipped_non_mjai: usize,
    pub dupes_dropped: usize,
}

#[repr(C)]
pub struct H3BcChunkDst {
    pub tokens_bf16: *mut u16,
    pub tokens_cap_u16: usize,
    pub actions_i8: *mut i8,
    pub actions_cap_i8: usize,
    pub offsets_u32: *mut u32,
    pub offsets_cap: usize,
    pub legal_u8: *mut u8,
    pub legal_cap: usize,
    pub chosen_u8: *mut u8,
    pub chosen_cap: usize,
    pub targets_f32: *mut f32,
    pub targets_cap: usize,
    pub forced_u8: *mut u8,
    pub forced_cap: usize,
}

#[repr(C)]
pub struct H3BcChunkMeta {
    pub decisions: usize,
    pub action_rows: usize,
    pub games_completed: usize,
    pub games_skipped: usize,
    pub next_game_cursor: usize,
    pub next_decision_offset: usize,
    pub max_readout_tokens: u8,
}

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

pub struct H3BcManifest {
    inner: CorpusManifest,
}

struct EncodedChunk {
    tokens_bf16: Vec<u16>,
    actions_i8: Vec<i8>,
    offsets_u32: Vec<u32>,
    legal_u8: Vec<u8>,
    chosen_u8: Vec<u8>,
    targets_f32: Vec<f32>,
    forced_u8: Vec<u8>,
    max_readout_tokens: u8,
    games_consumed: usize,
    games_skipped: usize,
    next_game_cursor: usize,
    next_decision_offset: usize,
}

pub struct H3BcStream {
    rx: Receiver<Result<EncodedChunk, String>>,
    stop: Arc<AtomicBool>,
    handle: Mutex<Option<JoinHandle<()>>>,
}

impl H3BcStream {
    fn shutdown(&self) {
        self.stop.store(true, Ordering::Relaxed);
        while self.rx.try_recv().is_ok() {}
        if let Ok(mut guard) = self.handle.lock()
            && let Some(handle) = guard.take()
        {
            let _ = handle.join();
        }
        while self.rx.try_recv().is_ok() {}
    }
}

impl Drop for H3BcStream {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn leak_vec<T>(v: Vec<T>) -> *mut T {
    if v.is_empty() {
        ptr::null_mut()
    } else {
        Box::into_raw(v.into_boxed_slice()).cast::<T>()
    }
}

unsafe fn free_leaked<T>(ptr_val: *mut T, len: usize) {
    if !ptr_val.is_null() && len > 0 {
        // SAFETY: `ptr_val` came from `Box::into_raw(v.into_boxed_slice())` with exact `len`.
        unsafe {
            let _ = Box::from_raw(ptr::slice_from_raw_parts_mut(ptr_val, len));
        }
    }
}

fn pack_actions_i32_to_i8(src: &[i32], dst: &mut Vec<i8>) {
    dst.reserve(src.len());
    for &v in src {
        debug_assert!(
            (-128..=127).contains(&v),
            "action descriptor value out of i8 range: {v}"
        );
        dst.push(v as i8);
    }
}

/// Returns a thread-local NUL-terminated error message from the last failed FFI call.
///
/// # Safety
/// The returned pointer remains valid only until the next `h3_bc_*` call on the same thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_bc_last_error() -> *const c_char {
    LAST_ERROR.with(|cell| cell.borrow().as_ptr())
}

fn parse_csv_opt(ptr_val: *const c_char, label: &str) -> Result<Option<Vec<String>>, String> {
    if ptr_val.is_null() {
        return Ok(None);
    }
    // SAFETY: Caller passes a valid NUL-terminated UTF-8 string when non-null.
    let raw = unsafe { cstr_to_str(ptr_val, label) }?;
    let items: Vec<String> = raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    if items.is_empty() {
        Ok(None)
    } else {
        Ok(Some(items))
    }
}

/// Indexes an MJAI corpus directory with optional directory allowlists, temporal
/// validation split directories, and Tenhou `00a9` filtering.
///
/// # Safety
/// Pointer arguments that are non-null must point to valid NUL-terminated UTF-8 strings;
/// `summary_out`, when non-null, must be valid writable memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_bc_index_corpus_filtered(
    root_dir: *const c_char,
    seed: u64,
    val_games: usize,
    manifest_path_or_null: *const c_char,
    allow_dirs_csv_or_null: *const c_char,
    val_dirs_csv_or_null: *const c_char,
    tenhou_00a9_only: c_int,
    summary_out: *mut H3BcManifestSummary,
) -> *mut H3BcManifest {
    clear_last_error();
    // SAFETY: Caller passes a NUL-terminated UTF-8 path (or null, checked inside cstr_to_str).
    let root = match unsafe { cstr_to_str(root_dir, "root_dir") } {
        Ok(s) => s,
        Err(e) => {
            set_last_error(e);
            return ptr::null_mut();
        }
    };
    let manifest_path = if manifest_path_or_null.is_null() {
        None
    } else {
        // SAFETY: Caller passes a valid NUL-terminated manifest path when non-null.
        match unsafe { cstr_to_str(manifest_path_or_null, "manifest_path") } {
            Ok(s) if !s.is_empty() => Some(s),
            Ok(_) => None,
            Err(e) => {
                set_last_error(e);
                return ptr::null_mut();
            }
        }
    };
    let allow_dirs = match parse_csv_opt(allow_dirs_csv_or_null, "allow_dirs") {
        Ok(v) => v,
        Err(e) => {
            set_last_error(e);
            return ptr::null_mut();
        }
    };
    let val_dirs = match parse_csv_opt(val_dirs_csv_or_null, "val_dirs") {
        Ok(v) => v,
        Err(e) => {
            set_last_error(e);
            return ptr::null_mut();
        }
    };

    let expected_sig = compute_filter_sig(
        allow_dirs.as_deref(),
        val_dirs.as_deref(),
        tenhou_00a9_only != 0,
        seed,
        val_games,
    );
    let manifest_res = (|| -> Result<CorpusManifest, String> {
        if let Some(mp) = manifest_path {
            let p = Path::new(mp);
            if p.is_file() {
                let mut loaded = load_manifest_checked(p, Some(&expected_sig))?;
                if loaded.explicit_val_dirs || val_dirs.is_some() {
                    if val_games > 0 && loaded.val_paths.len() > val_games {
                        loaded.val_paths.truncate(val_games);
                    }
                } else if val_games > 0 {
                    loaded.resplit(val_games);
                }
                return Ok(loaded);
            }
        }
        let built = build_manifest_filtered(
            Path::new(root),
            seed,
            val_games,
            allow_dirs.as_deref(),
            val_dirs.as_deref(),
            tenhou_00a9_only != 0,
        )?;
        if let Some(mp) = manifest_path {
            save_manifest(Path::new(mp), &built)?;
        }
        Ok(built)
    })();

    let inner = match manifest_res {
        Ok(m) => m,
        Err(e) => {
            set_last_error(e);
            return ptr::null_mut();
        }
    };

    if !summary_out.is_null() {
        // SAFETY: Caller passed a valid writable pointer to `H3BcManifestSummary`.
        unsafe {
            *summary_out = H3BcManifestSummary {
                train_count: inner.train_paths.len(),
                val_count: inner.val_paths.len(),
                total_files: inner.total_files,
                skipped_non_mjai: inner.skipped_non_mjai,
                dupes_dropped: inner.dupes_dropped,
            };
        }
    }
    Box::into_raw(Box::new(H3BcManifest { inner }))
}

/// Indexes an MJAI corpus directory and returns an owned manifest handle.
///
/// # Safety
/// `root_dir` must be a valid NUL-terminated UTF-8 string. `manifest_path_or_null`, when non-null,
/// must be a valid NUL-terminated UTF-8 string. `summary_out`, when non-null, must point to valid
/// writable memory for `H3BcManifestSummary`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_bc_index_corpus(
    root_dir: *const c_char,
    seed: u64,
    val_games: usize,
    manifest_path_or_null: *const c_char,
    summary_out: *mut H3BcManifestSummary,
) -> *mut H3BcManifest {
    // SAFETY: Caller invariants are identical to `h3_bc_index_corpus_filtered`.
    unsafe {
        h3_bc_index_corpus_filtered(
            root_dir,
            seed,
            val_games,
            manifest_path_or_null,
            ptr::null(),
            ptr::null(),
            0,
            summary_out,
        )
    }
}

/// Frees a manifest handle previously returned by [`h3_bc_index_corpus`].
///
/// # Safety
/// `manifest` must be null or a live pointer returned by `h3_bc_index_corpus` that has not yet
/// been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_bc_manifest_free(manifest: *mut H3BcManifest) {
    if !manifest.is_null() {
        // SAFETY: `manifest` was allocated by `h3_bc_index_corpus`.
        unsafe {
            let _ = Box::from_raw(manifest);
        }
    }
}

/// Opens a multi-threaded MJAI replay stream over a corpus manifest split.
///
/// # Safety
/// `manifest` must be a valid non-null pointer returned by `h3_bc_index_corpus`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_bc_stream_open(
    manifest: *const H3BcManifest,
    use_val: c_int,
    chunk_decisions: usize,
    max_action_rows: usize,
    num_workers: usize,
    start_game: usize,
    start_decision: usize,
    has_shuffle_seed: c_int,
    shuffle_seed: u64,
) -> *mut H3BcStream {
    clear_last_error();
    if manifest.is_null() {
        set_last_error("manifest must not be null".to_owned());
        return ptr::null_mut();
    }
    if chunk_decisions == 0 || max_action_rows == 0 {
        set_last_error("chunk_decisions and max_action_rows must be positive".to_owned());
        return ptr::null_mut();
    }
    // SAFETY: Caller provided a valid `H3BcManifest` pointer.
    let m = unsafe { &*manifest };
    let mut paths = if use_val != 0 {
        m.inner.val_paths.clone()
    } else {
        m.inner.train_paths.clone()
    };
    if has_shuffle_seed != 0 {
        shuffle_strings(&mut paths, shuffle_seed);
    }

    let workers = if num_workers > 0 {
        num_workers
    } else {
        let cpus = thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
        cpus.saturating_sub(2).clamp(1, 16)
    };

    let (tx, rx) = bounded::<Result<EncodedChunk, String>>(2);
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);

    let spawn_res = thread::Builder::new()
        .name("hydra3-mjai-producer".to_owned())
        .spawn(move || {
            let pool = match rayon::ThreadPoolBuilder::new().num_threads(workers).build() {
                Ok(p) => p,
                Err(e) => {
                    let _ = tx.send(Err(format!("rayon pool init failed: {e}")));
                    return;
                }
            };
            let mut cursor = start_game.min(paths.len());
            let mut pending_start_decision = start_decision;
            let batch_games = (workers * 4).clamp(16, 128);

            let mut tokens_bf16: Vec<u16> = Vec::with_capacity(chunk_decisions * TOKEN_ELEMS);
            let mut actions_i8: Vec<i8> = Vec::with_capacity(max_action_rows * ACTION_WIDTH);
            let mut offsets_u32: Vec<u32> = Vec::with_capacity(chunk_decisions);
            let mut legal_u8: Vec<u8> = Vec::with_capacity(chunk_decisions);
            let mut chosen_u8: Vec<u8> = Vec::with_capacity(chunk_decisions);
            let mut targets_f32: Vec<f32> = Vec::with_capacity(chunk_decisions);
            let mut forced_u8: Vec<u8> = Vec::with_capacity(chunk_decisions);
            let mut max_readout_tokens = 0u8;
            let mut games_consumed = 0usize;
            let mut games_skipped = 0usize;

            let flush = |tokens_bf16: &mut Vec<u16>,
                         actions_i8: &mut Vec<i8>,
                         offsets_u32: &mut Vec<u32>,
                         legal_u8: &mut Vec<u8>,
                         chosen_u8: &mut Vec<u8>,
                         targets_f32: &mut Vec<f32>,
                         forced_u8: &mut Vec<u8>,
                         max_readout_tokens: &mut u8,
                         games_consumed: &mut usize,
                         games_skipped: &mut usize,
                         next_cursor: usize,
                         next_decision_offset: usize|
             -> bool {
                if legal_u8.is_empty() {
                    return true;
                }
                let chunk = EncodedChunk {
                    tokens_bf16: std::mem::replace(
                        tokens_bf16,
                        Vec::with_capacity(chunk_decisions * TOKEN_ELEMS),
                    ),
                    actions_i8: std::mem::replace(
                        actions_i8,
                        Vec::with_capacity(max_action_rows * ACTION_WIDTH),
                    ),
                    offsets_u32: std::mem::replace(
                        offsets_u32,
                        Vec::with_capacity(chunk_decisions),
                    ),
                    legal_u8: std::mem::replace(legal_u8, Vec::with_capacity(chunk_decisions)),
                    chosen_u8: std::mem::replace(chosen_u8, Vec::with_capacity(chunk_decisions)),
                    targets_f32: std::mem::replace(
                        targets_f32,
                        Vec::with_capacity(chunk_decisions),
                    ),
                    forced_u8: std::mem::replace(forced_u8, Vec::with_capacity(chunk_decisions)),
                    max_readout_tokens: std::mem::take(max_readout_tokens),
                    games_consumed: *games_consumed,
                    games_skipped: *games_skipped,
                    next_game_cursor: next_cursor,
                    next_decision_offset,
                };
                *games_consumed = 0;
                *games_skipped = 0;
                tx.send(Ok(chunk)).is_ok()
            };

            while cursor < paths.len() && !stop_bg.load(Ordering::Relaxed) {
                let end = (cursor + batch_games).min(paths.len());
                let slice = &paths[cursor..end];
                let decoded: Vec<Result<EncodedGame, ()>> = pool.install(|| {
                    slice
                        .par_iter()
                        .map(|p| {
                            let raw = read_mjai_file(Path::new(p)).map_err(|_| ())?;
                            replay_mjai_jsonl(&raw).map_err(|_| ())
                        })
                        .collect()
                });

                for (offset_in_batch, res) in decoded.into_iter().enumerate() {
                    if stop_bg.load(Ordering::Relaxed) {
                        return;
                    }
                    let game_idx = cursor + offset_in_batch;
                    let game_cursor_after = game_idx + 1;
                    let Ok(game) = res else {
                        if pending_start_decision > 0 {
                            let _ = tx.send(Err(format!(
                                "cannot resume at game {game_idx} decision {pending_start_decision}: game failed to decode"
                            )));
                            return;
                        }
                        games_skipped += 1;
                        continue;
                    };
                    let n_dec = game.legal.len();
                    if n_dec == 0 {
                        if pending_start_decision > 0 {
                            let _ = tx.send(Err(format!(
                                "cannot resume at game {game_idx} decision {pending_start_decision}: game has 0 decisions"
                            )));
                            return;
                        }
                        games_skipped += 1;
                        continue;
                    }
                    let mut dec_off = 0usize;
                    let mut act_off = 0usize;
                    if pending_start_decision > 0 {
                        if pending_start_decision >= n_dec {
                            let _ = tx.send(Err(format!(
                                "cannot resume at game {game_idx} decision {pending_start_decision}: game only has {n_dec} decisions"
                            )));
                            return;
                        }
                        dec_off = pending_start_decision;
                        for &l in &game.legal[..dec_off] {
                            act_off += usize::from(l);
                        }
                        pending_start_decision = 0;
                    }

                    while dec_off < n_dec {
                        if stop_bg.load(Ordering::Relaxed) {
                            return;
                        }
                        let cur_dec = legal_u8.len();
                        let cur_act = actions_i8.len() / ACTION_WIDTH;
                        let room_dec = chunk_decisions - cur_dec;
                        let room_act = max_action_rows - cur_act;

                        let mut take_dec = 0usize;
                        let mut take_act = 0usize;
                        let max_take = room_dec.min(n_dec - dec_off);
                        for &l_u16 in &game.legal[dec_off..dec_off + max_take] {
                            let l = usize::from(l_u16);
                            if take_act + l > room_act {
                                break;
                            }
                            take_dec += 1;
                            take_act += l;
                        }

                        if take_dec == 0 {
                            if cur_dec == 0 {
                                games_skipped += 1;
                                break;
                            }
                            if !flush(
                                &mut tokens_bf16,
                                &mut actions_i8,
                                &mut offsets_u32,
                                &mut legal_u8,
                                &mut chosen_u8,
                                &mut targets_f32,
                                &mut forced_u8,
                                &mut max_readout_tokens,
                                &mut games_consumed,
                                &mut games_skipped,
                                game_idx,
                                dec_off,
                            ) {
                                return;
                            }
                            continue;
                        }

                        let mut row_off = cur_act as u32;
                        tokens_bf16.extend_from_slice(
                            &game.tokens_bf16
                                [dec_off * TOKEN_ELEMS..(dec_off + take_dec) * TOKEN_ELEMS],
                        );
                        pack_actions_i32_to_i8(
                            &game.actions_i32
                                [act_off * ACTION_WIDTH..(act_off + take_act) * ACTION_WIDTH],
                            &mut actions_i8,
                        );
                        max_readout_tokens = max_readout_tokens.max(game.max_readout_tokens);
                        for i in dec_off..dec_off + take_dec {
                            let l = game.legal[i] as u8;
                            offsets_u32.push(row_off);
                            row_off += u32::from(l);
                            legal_u8.push(l);
                            chosen_u8.push(game.chosen_index[i] as u8);
                            targets_f32.push(game.targets[i]);
                            forced_u8.push(u8::from(l == 1));
                        }
                        dec_off += take_dec;
                        act_off += take_act;

                        let completed = dec_off == n_dec;
                        if completed {
                            games_consumed += 1;
                        }
                        let (next_cur, next_dec_off) = if completed {
                            (game_cursor_after, 0)
                        } else {
                            (game_idx, dec_off)
                        };

                        if legal_u8.len() == chunk_decisions
                            && !flush(
                                &mut tokens_bf16,
                                &mut actions_i8,
                                &mut offsets_u32,
                                &mut legal_u8,
                                &mut chosen_u8,
                                &mut targets_f32,
                                &mut forced_u8,
                                &mut max_readout_tokens,
                                &mut games_consumed,
                                &mut games_skipped,
                                next_cur,
                                next_dec_off,
                            )
                        {
                            return;
                        }
                    }
                }
                cursor = end;
            }

            if !stop_bg.load(Ordering::Relaxed) {
                let _ = flush(
                    &mut tokens_bf16,
                    &mut actions_i8,
                    &mut offsets_u32,
                    &mut legal_u8,
                    &mut chosen_u8,
                    &mut targets_f32,
                    &mut forced_u8,
                    &mut max_readout_tokens,
                    &mut games_consumed,
                    &mut games_skipped,
                    cursor,
                    0,
                );
            }
        });

    match spawn_res {
        Ok(handle) => Box::into_raw(Box::new(H3BcStream {
            rx,
            stop,
            handle: Mutex::new(Some(handle)),
        })),
        Err(e) => {
            set_last_error(format!("spawn producer failed: {e}"));
            ptr::null_mut()
        }
    }
}

/// Reads the next chunk of replayed BC decisions into caller-owned staging buffers.
///
/// # Safety
/// `stream` must be a valid pointer returned by `h3_bc_stream_open`. `dst` must point to a valid
/// `H3BcChunkDst` whose buffer pointers are writable for their declared element capacities.
/// `meta_out` must point to valid writable memory for `H3BcChunkMeta`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_bc_stream_next(
    stream: *mut H3BcStream,
    dst: *const H3BcChunkDst,
    meta_out: *mut H3BcChunkMeta,
) -> c_int {
    clear_last_error();
    if stream.is_null() || dst.is_null() || meta_out.is_null() {
        set_last_error("stream, dst, and meta_out must not be null".to_owned());
        return -1;
    }
    // SAFETY: Caller provided valid pointers.
    let s = unsafe { &*stream };
    let d = unsafe { &*dst };

    let Ok(chunk_res) = s.rx.recv() else {
        return 0;
    };
    let chunk = match chunk_res {
        Ok(c) => c,
        Err(e) => {
            set_last_error(e);
            return -1;
        }
    };

    let n_dec = chunk.legal_u8.len();
    let n_act = chunk.actions_i8.len() / ACTION_WIDTH;

    let copy_slice = |src_ptr: *const u8,
                      src_elems: usize,
                      elem_size: usize,
                      dst_ptr: *mut u8,
                      dst_cap: usize,
                      label: &str|
     -> Result<(), String> {
        if src_elems > dst_cap {
            return Err(format!(
                "{label} buffer too small: need {src_elems} elems, have {dst_cap}"
            ));
        }
        if src_elems > 0 {
            if dst_ptr.is_null() {
                return Err(format!("{label} buffer pointer is null"));
            }
            // SAFETY: Valid non-overlapping buffers with verified capacity.
            unsafe {
                ptr::copy_nonoverlapping(src_ptr, dst_ptr, src_elems * elem_size);
            }
        }
        Ok(())
    };

    let res = (|| -> Result<(), String> {
        copy_slice(
            chunk.tokens_bf16.as_ptr().cast::<u8>(),
            chunk.tokens_bf16.len(),
            size_of::<u16>(),
            d.tokens_bf16.cast::<u8>(),
            d.tokens_cap_u16,
            "tokens_bf16",
        )?;
        copy_slice(
            chunk.actions_i8.as_ptr().cast::<u8>(),
            chunk.actions_i8.len(),
            size_of::<i8>(),
            d.actions_i8.cast::<u8>(),
            d.actions_cap_i8,
            "actions_i8",
        )?;
        copy_slice(
            chunk.offsets_u32.as_ptr().cast::<u8>(),
            chunk.offsets_u32.len(),
            size_of::<u32>(),
            d.offsets_u32.cast::<u8>(),
            d.offsets_cap,
            "offsets_u32",
        )?;
        copy_slice(
            chunk.legal_u8.as_ptr(),
            chunk.legal_u8.len(),
            1,
            d.legal_u8,
            d.legal_cap,
            "legal_u8",
        )?;
        copy_slice(
            chunk.chosen_u8.as_ptr(),
            chunk.chosen_u8.len(),
            1,
            d.chosen_u8,
            d.chosen_cap,
            "chosen_u8",
        )?;
        copy_slice(
            chunk.targets_f32.as_ptr().cast::<u8>(),
            chunk.targets_f32.len(),
            size_of::<f32>(),
            d.targets_f32.cast::<u8>(),
            d.targets_cap,
            "targets_f32",
        )?;
        copy_slice(
            chunk.forced_u8.as_ptr(),
            chunk.forced_u8.len(),
            1,
            d.forced_u8,
            d.forced_cap,
            "forced_u8",
        )?;
        Ok(())
    })();

    if let Err(e) = res {
        set_last_error(e);
        return -1;
    }

    // SAFETY: Caller passed a valid writable pointer to `H3BcChunkMeta`.
    unsafe {
        *meta_out = H3BcChunkMeta {
            decisions: n_dec,
            action_rows: n_act,
            games_completed: chunk.games_consumed,
            games_skipped: chunk.games_skipped,
            next_game_cursor: chunk.next_game_cursor,
            next_decision_offset: chunk.next_decision_offset,
            max_readout_tokens: chunk.max_readout_tokens,
        };
    }
    1
}

/// Signals background stream workers to stop producing further chunks.
///
/// # Safety
/// `stream` must be null or a live pointer returned by `h3_bc_stream_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_bc_stream_cancel(stream: *mut H3BcStream) {
    if !stream.is_null() {
        // SAFETY: Valid `H3BcStream` pointer.
        unsafe {
            (*stream).stop.store(true, Ordering::Relaxed);
        }
    }
}

/// Stops workers and frees a stream handle returned by [`h3_bc_stream_open`].
///
/// # Safety
/// `stream` must be null or a live pointer returned by `h3_bc_stream_open` that has not yet been
/// closed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_bc_stream_close(stream: *mut H3BcStream) {
    if !stream.is_null() {
        // SAFETY: `stream` was allocated by `h3_bc_stream_open`.
        unsafe {
            let s = Box::from_raw(stream);
            s.shutdown();
        }
    }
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
    let assets_dir = if assets_dir_or_null.is_null() {
        None
    } else {
        // SAFETY: Caller passes a valid NUL-terminated UTF-8 path when non-null.
        match unsafe { cstr_to_str(assets_dir_or_null, "assets_dir") } {
            Ok(s) if !s.is_empty() => Some(Path::new(s)),
            Ok(_) => None,
            Err(e) => {
                set_last_error(e);
                return -1;
            }
        }
    };
    // SAFETY: Caller provided readable slice `[raw, raw + raw_len)`.
    let slice = unsafe { std::slice::from_raw_parts(raw, raw_len) };
    let game = match decompress_mjai_bytes(slice).and_then(|d| replay_mjai_jsonl_v71(&d, assets_dir)) {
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
    let assets_dir = if assets_dir_or_null.is_null() {
        None
    } else {
        // SAFETY: Caller passes a valid NUL-terminated UTF-8 path when non-null.
        match unsafe { cstr_to_str(assets_dir_or_null, "assets_dir") } {
            Ok(s) if !s.is_empty() => Some(Path::new(s)),
            Ok(_) => None,
            Err(e) => {
                set_last_error(e);
                return ptr::null_mut();
            }
        }
    };
    match H3MjaiSession::new_v71(assets_dir) {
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
        ptr::copy_nonoverlapping(enc.tokens_bf16.as_ptr(), tokens_bf16_out, enc.tokens_bf16.len());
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

#[repr(C)]
#[derive(Clone, Copy)]
pub struct H3BcV71StreamOpts {
    pub use_val: c_int,
    pub chunk_decisions: usize,
    pub max_action_rows: usize,
    pub num_workers: usize,
    pub start_game: usize,
    pub start_decision: usize,
    pub has_shuffle_seed: c_int,
    pub shuffle_seed: u64,
    pub reservoir_decisions: usize,
    pub augment_mode: c_int,
    pub grp_lambda_mc: f32,
    pub assets_dir_or_null: *const c_char,
    pub grp_weights_path_or_null: *const c_char,
    pub player_weights_path_or_null: *const c_char,
    pub actor_weight_min: f32,
    pub actor_weight_max: f32,
    pub critic_subsample_kyoku: c_int,
}

#[repr(C)]
pub struct H3BcV71ChunkDst {
    pub tokens_bf16: *mut u16,
    pub tokens_cap_u16: usize,
    pub actions_i8: *mut i8,
    pub actions_cap_i8: usize,
    pub offsets_u32: *mut u32,
    pub offsets_cap: usize,
    pub legal_u8: *mut u8,
    pub legal_cap: usize,
    pub chosen_u8: *mut u8,
    pub chosen_cap: usize,
    pub soft_target4_f32: *mut f32,
    pub soft_target4_cap: usize,
    pub final_rank_u8: *mut u8,
    pub final_rank_cap: usize,
    pub actor_weight_f32: *mut f32,
    pub actor_weight_cap: usize,
    pub forced_u8: *mut u8,
    pub forced_cap: usize,
    pub b1_owner_u8: *mut u8,
    pub b1_owner_cap: usize,
    pub b2a_tenpai_u8: *mut u8,
    pub b2a_tenpai_cap: usize,
    pub b2b_waits_u64: *mut u64,
    pub b2b_waits_cap: usize,
    pub b3_delta_f32: *mut f32,
    pub b3_delta_cap: usize,
    pub b3_outcome_u8: *mut u8,
    pub b3_outcome_cap: usize,
}

struct PendingV71Chunk {
    chunk: EncodedV71Chunk,
    dec_cursor: usize,
    act_cursor: usize,
}

struct V71StreamState {
    rx: Receiver<Result<EncodedV71Chunk, String>>,
    carryover: Option<PendingV71Chunk>,
}

struct DecodedBatchV71 {
    start_game_idx: usize,
    games: Vec<Result<PreparedGameV71, ()>>,
}

/// Minimum decision count to fan out the `tokens_bf16` host copy across `gather_pool`.
const V71_NEXT_PAR_COPY_MIN_DECS: usize = 4096;

pub struct H3BcV71Stream {
    state: Mutex<Option<V71StreamState>>,
    recycle_tx: Mutex<Option<Sender<EncodedV71Chunk>>>,
    gather_pool: Arc<rayon::ThreadPool>,
    stop: Arc<AtomicBool>,
    reservoir_handle: Mutex<Option<JoinHandle<()>>>,
    decoder_handle: Mutex<Option<JoinHandle<()>>>,
}

impl H3BcV71Stream {
    fn shutdown(&self) {
        self.stop.store(true, Ordering::Release);
        // Drop `rx` first so Stage B unblocks immediately if parked inside `tx.send(...)`.
        if let Ok(mut guard) = self.state.lock() {
            *guard = None;
        }
        if let Ok(mut guard) = self.recycle_tx.lock() {
            *guard = None;
        }
        // Join Stage B (reservoir) before Stage A (decoder): Stage B exiting drops `batch_rx`,
        // immediately unblocking Stage A if parked inside `batch_tx.send(...)`.
        if let Ok(mut guard) = self.reservoir_handle.lock()
            && let Some(handle) = guard.take()
        {
            let _ = handle.join();
        }
        if let Ok(mut guard) = self.decoder_handle.lock()
            && let Some(handle) = guard.take()
        {
            let _ = handle.join();
        }
    }
}

impl Drop for H3BcV71Stream {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct V71DecodeContext {
    assets_dir: Option<std::path::PathBuf>,
    grp: Option<Arc<GrpModel>>,
    player_weights: Option<Arc<PlayerWeights>>,
    grp_lambda_mc: f32,
    actor_weight_min: f32,
    actor_weight_max: f32,
    augment_mode: c_int,
    augment_seed: u64,
    critic_subsample_kyoku: bool,
}

#[inline]
const fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn decode_and_prepare_v71_game(
    path: &str,
    game_idx: usize,
    ctx: &V71DecodeContext,
) -> Result<PreparedGameV71, ()> {
    let raw = read_mjai_file(Path::new(path)).map_err(|_| ())?;
    let mut game = replay_mjai_jsonl_v71(&raw, ctx.assets_dir.as_deref()).map_err(|_| ())?;
    let n_dec = game.legal_u8.len();
    if n_dec == 0 {
        return Err(());
    }
    let soft_targets = compute_game_soft_targets(
        ctx.grp.as_deref(),
        &game.kyokus,
        &game.kyoku_idx,
        &game.seats_u8,
        game.ranks,
        ctx.grp_lambda_mc,
    );
    let seat_weights: [f32; 4] = std::array::from_fn(|s| match &ctx.player_weights {
        Some(pw) => pw.weight_for(&game.names[s], ctx.actor_weight_min, ctx.actor_weight_max),
        None => clamp_actor_weight(1.0, ctx.actor_weight_min, ctx.actor_weight_max),
    });

    // Optional 1-turn-per-kyoku critic subsampling: select exactly one non-forced
    // (`legal_u8 > 1`) decision per kyoku for critic supervision and mask all others
    // with the `soft_target4[0] < 0.0` sentinel while leaving Policy + B1 + B2 + B3 untouched.
    let keep_critic: Option<Vec<bool>> = if ctx.critic_subsample_kyoku {
        let mut keep = vec![false; n_dec];
        let mut by_kyoku: Vec<(u16, usize)> = Vec::with_capacity(n_dec);
        for (d, (&k, &lc)) in game.kyoku_idx.iter().zip(game.legal_u8.iter()).enumerate() {
            if lc > 1 {
                by_kyoku.push((k, d));
            }
        }
        by_kyoku.sort_unstable_by_key(|&(k, d)| (k, d));
        let mut start = 0usize;
        while start < by_kyoku.len() {
            let k = by_kyoku[start].0;
            let mut end = start + 1;
            while end < by_kyoku.len() && by_kyoku[end].0 == k {
                end += 1;
            }
            let cnt = end - start;
            let chosen_slot = (splitmix64(
                ctx.augment_seed
                    ^ (game_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ u64::from(k).wrapping_mul(0xBF58_476D_1CE4_E5B9),
            ) as usize)
                % cnt;
            keep[by_kyoku[start + chosen_slot].1] = true;
            start = end;
        }
        Some(keep)
    } else {
        None
    };

    let mut meta = Vec::with_capacity(n_dec);
    for d in 0..n_dec {
        let seat = usize::from(game.seats_u8[d]).min(3);
        let lc_u8 = game.legal_u8[d];
        let lc = usize::from(lc_u8);
        let act_off = game.offsets_u32[d] as usize;
        let mut b1: [u8; TILE_FACES] = [0u8; TILE_FACES];
        b1.copy_from_slice(&game.b1_owner_u8[d * TILE_FACES..(d + 1) * TILE_FACES]);
        let mut b2a = [0u8; 3];
        b2a.copy_from_slice(&game.b2a_tenpai_u8[d * 3..(d + 1) * 3]);
        let mut b2b = [0u64; 3];
        b2b.copy_from_slice(&game.b2b_waits_u64[d * 3..(d + 1) * 3]);

        let do_swap = match ctx.augment_mode {
            1 => true,
            2 => should_swap_seeded(ctx.augment_seed, game_idx, d),
            _ => false,
        };
        if do_swap {
            let tok_slice = &mut game.tokens_bf16[d * TOKEN_ELEMS_V71..(d + 1) * TOKEN_ELEMS_V71];
            let tok_arr: &mut [u16; TOKEN_ELEMS_V71] =
                tok_slice.try_into().map_err(|_| ())?;
            let act_slice =
                &mut game.actions_i8[act_off * ACTION_WIDTH..(act_off + lc) * ACTION_WIDTH];
            augment_decision_mp_swap(tok_arr, act_slice, lc, Some(&mut b1), Some(&mut b2b));
        }

        let soft_target4 = match &keep_critic {
            Some(keep) if !keep[d] => [-1.0_f32, 0.0_f32, 0.0_f32, 0.0_f32],
            _ => soft_targets[d],
        };

        meta.push(ReservoirDecisionMeta {
            legal_u8: lc_u8,
            chosen_u8: game.chosen_u8[d],
            soft_target4,
            final_rank_u8: game.ranks[seat].saturating_sub(1).min(3),
            actor_weight_f32: seat_weights[seat],
            forced_u8: u8::from(lc_u8 == 1),
            b1_owner_u8: b1,
            b2a_tenpai_u8: b2a,
            b2b_waits_u64: b2b,
            b3_delta_f32: game.b3_delta_f32[d],
            b3_outcome_u8: game.b3_outcome_u8[d],
            #[cfg(test)]
            game_id: game_idx,
        });
    }

    Ok(PreparedGameV71 {
        tokens_bf16: game.tokens_bf16,
        actions_i8: game.actions_i8,
        offsets_u32: game.offsets_u32,
        meta,
    })
}

fn parse_opt_path(ptr_val: *const c_char, label: &str) -> Result<Option<std::path::PathBuf>, String> {
    if ptr_val.is_null() {
        return Ok(None);
    }
    // SAFETY: Caller passes a valid NUL-terminated UTF-8 path when non-null.
    let s = unsafe { cstr_to_str(ptr_val, label) }?;
    if s.is_empty() {
        Ok(None)
    } else {
        Ok(Some(std::path::PathBuf::from(s)))
    }
}

/// Opens a multi-core Hydra3 v7.1 BC stream with optional rolling cross-game reservoir shuffle,
/// exact `m <-> p` suit-swap augmentation, Rao-Blackwellized GRP 4-class soft targets,
/// Empirical-Bayes player-skill weights, and B1/B2/B3 belief targets.
///
/// # Safety
/// `manifest` must be a valid non-null pointer from `h3_bc_index_corpus*`, and `opts` must be a
/// valid non-null pointer to `H3BcV71StreamOpts` whose non-null path fields are valid
/// NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_bc_v71_stream_open(
    manifest: *const H3BcManifest,
    opts: *const H3BcV71StreamOpts,
) -> *mut H3BcV71Stream {
    clear_last_error();
    if manifest.is_null() || opts.is_null() {
        set_last_error("manifest and opts must not be null".to_owned());
        return ptr::null_mut();
    }
    // SAFETY: Caller passed valid pointers to `H3BcManifest` and `H3BcV71StreamOpts`.
    let (m, o) = unsafe { (&*manifest, &*opts) };

    if o.chunk_decisions == 0 || o.max_action_rows == 0 {
        set_last_error("chunk_decisions and max_action_rows must be positive".to_owned());
        return ptr::null_mut();
    }
    if !(0..=2).contains(&o.augment_mode) {
        set_last_error(format!("invalid augment_mode {} (expected 0, 1, or 2)", o.augment_mode));
        return ptr::null_mut();
    }
    if !o.grp_lambda_mc.is_finite() || !(0.0..=1.0).contains(&o.grp_lambda_mc) {
        set_last_error(format!(
            "grp_lambda_mc must be finite in [0, 1], got {}",
            o.grp_lambda_mc
        ));
        return ptr::null_mut();
    }
    if !o.actor_weight_min.is_finite() || !o.actor_weight_max.is_finite() {
        set_last_error("actor_weight_min and actor_weight_max must be finite".to_owned());
        return ptr::null_mut();
    }
    let (actor_weight_min, actor_weight_max) = if o.actor_weight_min == 0.0 && o.actor_weight_max == 0.0 {
        (0.5f32, 2.0f32)
    } else {
        if o.actor_weight_min < 0.0 || o.actor_weight_max <= 0.0 || o.actor_weight_min > o.actor_weight_max {
            set_last_error(format!(
                "invalid actor_weight bounds [{}, {}]",
                o.actor_weight_min, o.actor_weight_max
            ));
            return ptr::null_mut();
        }
        (o.actor_weight_min, o.actor_weight_max)
    };

    let assets_dir = match parse_opt_path(o.assets_dir_or_null, "assets_dir") {
        Ok(v) => v,
        Err(e) => {
            set_last_error(e);
            return ptr::null_mut();
        }
    };
    let grp_path = match parse_opt_path(o.grp_weights_path_or_null, "grp_weights_path") {
        Ok(v) => v,
        Err(e) => {
            set_last_error(e);
            return ptr::null_mut();
        }
    };
    let eb_path = match parse_opt_path(o.player_weights_path_or_null, "player_weights_path") {
        Ok(v) => v,
        Err(e) => {
            set_last_error(e);
            return ptr::null_mut();
        }
    };

    // Eagerly validate shanten cache, GRP binary, and player-weights TSV before spawning workers.
    if let Err(e) = shanten_table(assets_dir.as_deref()) {
        set_last_error(e);
        return ptr::null_mut();
    }
    let grp = match grp_path {
        Some(p) => match GrpModel::load(&p) {
            Ok(model) => Some(Arc::new(model)),
            Err(e) => {
                set_last_error(e);
                return ptr::null_mut();
            }
        },
        None => None,
    };
    let player_weights = match eb_path {
        Some(p) => match PlayerWeights::load(&p) {
            Ok(pw) => Some(Arc::new(pw)),
            Err(e) => {
                set_last_error(e);
                return ptr::null_mut();
            }
        },
        None => None,
    };

    let use_val = o.use_val != 0;
    let chunk_decisions = o.chunk_decisions;
    let max_action_rows = o.max_action_rows;
    let start_game = o.start_game;
    let start_decision = o.start_decision;
    let has_shuffle_seed = o.has_shuffle_seed != 0;
    let shuffle_seed = o.shuffle_seed;
    let use_reservoir = !use_val && o.reservoir_decisions > 0;
    let reservoir_cap = o.reservoir_decisions.max(chunk_decisions);
    let augment_mode = o.augment_mode;
    let grp_lambda_mc = o.grp_lambda_mc;

    let mut paths = if use_val {
        m.inner.val_paths.clone()
    } else {
        m.inner.train_paths.clone()
    };
    if has_shuffle_seed {
        shuffle_strings(&mut paths, shuffle_seed);
    }

    let workers = if o.num_workers > 0 {
        o.num_workers
    } else {
        let cpus = thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
        cpus.saturating_sub(2).clamp(1, 32)
    };

    let decode_ctx = V71DecodeContext {
        assets_dir,
        grp,
        player_weights,
        grp_lambda_mc,
        actor_weight_min,
        actor_weight_max,
        augment_mode,
        augment_seed: if has_shuffle_seed {
            shuffle_seed ^ 0x6A09_E667_F3BC_C908
        } else {
            0x6A09_E667_F3BC_C908
        },
        critic_subsample_kyoku: (o.critic_subsample_kyoku != 0) && !use_val,
    };

    let decode_pool = match rayon::ThreadPoolBuilder::new().num_threads(workers).build() {
        Ok(p) => p,
        Err(e) => {
            set_last_error(format!("v7.1 decode rayon pool init failed: {e}"));
            return ptr::null_mut();
        }
    };
    let gather_threads = workers.clamp(1, 8);
    let gather_pool = match rayon::ThreadPoolBuilder::new().num_threads(gather_threads).build() {
        Ok(p) => Arc::new(p),
        Err(e) => {
            set_last_error(format!("v7.1 gather rayon pool init failed: {e}"));
            return ptr::null_mut();
        }
    };

    let (tx, rx) = bounded::<Result<EncodedV71Chunk, String>>(4);
    let (recycle_tx, recycle_rx) = bounded::<EncodedV71Chunk>(6);
    let (batch_tx, batch_rx) = bounded::<DecodedBatchV71>(3);
    let stop = Arc::new(AtomicBool::new(false));
    let stop_dec = Arc::clone(&stop);
    let stop_res = Arc::clone(&stop);
    let gather_pool_res = Arc::clone(&gather_pool);

    let paths_len = paths.len();
    let batch_games = (workers * 4).clamp(64, 256);

    // Stage A: dedicated decoder thread driving the `workers`-thread Rayon pool into `bounded(3)`.
    let dec_spawn = thread::Builder::new()
        .name("hydra3-v71-decoder".to_owned())
        .spawn(move || {
            let mut cursor = start_game.min(paths.len());
            while cursor < paths.len() && !stop_dec.load(Ordering::Acquire) {
                let end = (cursor + batch_games).min(paths.len());
                let slice = &paths[cursor..end];
                let games: Vec<Result<PreparedGameV71, ()>> = decode_pool.install(|| {
                    slice
                        .par_iter()
                        .enumerate()
                        .map(|(off, p)| {
                            if stop_dec.load(Ordering::Relaxed) {
                                return Err(());
                            }
                            decode_and_prepare_v71_game(p, cursor + off, &decode_ctx)
                        })
                        .collect()
                });
                if stop_dec.load(Ordering::Acquire) {
                    return;
                }
                if batch_tx
                    .send(DecodedBatchV71 {
                        start_game_idx: cursor,
                        games,
                    })
                    .is_err()
                {
                    return;
                }
                cursor = end;
            }
        });

    let decoder_handle = match dec_spawn {
        Ok(h) => h,
        Err(e) => {
            set_last_error(format!("spawn v7.1 decoder failed: {e}"));
            return ptr::null_mut();
        }
    };

    // Stage B: reservoir / chunk-packing thread consuming decoded batches and emitting chunks
    // into lazily-created recycled buffers (zero steady-state `mmap`/`munmap`).
    let res_spawn = thread::Builder::new()
        .name("hydra3-v71-reservoir".to_owned())
        .spawn(move || {
            let mut last_cursor = start_game.min(paths_len);
            let mut pending_start_decision = start_decision;
            let mut games_consumed = 0usize;
            let mut games_skipped = 0usize;

            let acquire_chunk = |r_rx: &Receiver<EncodedV71Chunk>| -> EncodedV71Chunk {
                if let Ok(mut recycled) = r_rx.try_recv() {
                    recycled.clear_reuse();
                    recycled
                } else {
                    EncodedV71Chunk::with_capacity(
                        chunk_decisions,
                        max_action_rows.min(chunk_decisions * 16).max(16),
                    )
                }
            };

            if use_reservoir {
                let res_seed = if has_shuffle_seed {
                    shuffle_seed ^ 0x517C_C1B7_2722_0A95
                } else {
                    0x9E37_79B9_7F4A_7C15
                };
                let mut reservoir = ReservoirV71::new(reservoir_cap, res_seed);

                while let Ok(batch) = batch_rx.recv() {
                    if stop_res.load(Ordering::Acquire) {
                        return;
                    }
                    let batch_len = batch.games.len();
                    let mut idx = 0usize;

                    while idx < batch_len {
                        if stop_res.load(Ordering::Acquire) {
                            return;
                        }
                        // Collect maximal push run up to the exact game boundary where the
                        // reservoir first reaches capacity (preserves 100% RNG determinism and
                        // identical `games_consumed`/`games_skipped`/`next_game_cursor`).
                        let mut push_slices: Vec<PushGameSlice<'_>> = Vec::new();
                        let mut pending_decs = 0usize;
                        let mut pop_game_cursor = batch.start_game_idx + idx;

                        while idx < batch_len {
                            let game_idx = batch.start_game_idx + idx;
                            let game_cursor_after = game_idx + 1;
                            idx += 1;

                            let Ok(game) = &batch.games[idx - 1] else {
                                if pending_start_decision > 0 {
                                    let _ = tx.send(Err(format!(
                                        "cannot resume at game {game_idx} decision {pending_start_decision}: game failed to decode"
                                    )));
                                    return;
                                }
                                games_skipped += 1;
                                continue;
                            };
                            let n_dec = game.meta.len();
                            let dec_start = if pending_start_decision > 0 {
                                if pending_start_decision >= n_dec {
                                    let _ = tx.send(Err(format!(
                                        "cannot resume at game {game_idx} decision {pending_start_decision}: game only has {n_dec} decisions"
                                    )));
                                    return;
                                }
                                let s = pending_start_decision;
                                pending_start_decision = 0;
                                s
                            } else {
                                0
                            };

                            push_slices.push(PushGameSlice { game, dec_start });
                            pending_decs += n_dec - dec_start;
                            games_consumed += 1;
                            pop_game_cursor = game_cursor_after;

                            if reservoir.len() + pending_decs >= reservoir.capacity() {
                                break;
                            }
                        }

                        if !push_slices.is_empty() {
                            reservoir.push_batch(&push_slices, Some(&gather_pool_res));
                        }

                        while reservoir.len() >= reservoir.capacity() {
                            if stop_res.load(Ordering::Acquire) {
                                return;
                            }
                            let mut chunk = acquire_chunk(&recycle_rx);
                            match reservoir.pop_chunk_into(
                                &mut chunk,
                                chunk_decisions,
                                max_action_rows,
                                games_consumed,
                                games_skipped,
                                pop_game_cursor,
                                Some(&gather_pool_res),
                            ) {
                                Ok(()) => {
                                    games_consumed = 0;
                                    games_skipped = 0;
                                    if stop_res.load(Ordering::Acquire) || tx.send(Ok(chunk)).is_err()
                                    {
                                        return;
                                    }
                                }
                                Err(e) => {
                                    let _ = tx.send(Err(e));
                                    return;
                                }
                            }
                        }
                    }
                    last_cursor = batch.start_game_idx + batch_len;
                }

                // Drain all remaining buffered decisions at EOF in shuffled chunks.
                while !reservoir.is_empty() && !stop_res.load(Ordering::Acquire) {
                    let mut chunk = acquire_chunk(&recycle_rx);
                    match reservoir.pop_chunk_into(
                        &mut chunk,
                        chunk_decisions,
                        max_action_rows,
                        games_consumed,
                        games_skipped,
                        last_cursor,
                        Some(&gather_pool_res),
                    ) {
                        Ok(()) => {
                            games_consumed = 0;
                            games_skipped = 0;
                            if stop_res.load(Ordering::Acquire) || tx.send(Ok(chunk)).is_err() {
                                return;
                            }
                        }
                        Err(e) => {
                            let _ = tx.send(Err(e));
                            return;
                        }
                    }
                }
            } else {
                // Deterministic sequential mode (validation or reservoir_decisions == 0).
                let mut cur_chunk = acquire_chunk(&recycle_rx);
                let flush_seq = |chunk: &mut EncodedV71Chunk,
                                 games_consumed: &mut usize,
                                 games_skipped: &mut usize,
                                 next_cur: usize,
                                 next_dec_off: usize|
                 -> bool {
                    if chunk.is_empty() {
                        return true;
                    }
                    if stop_res.load(Ordering::Acquire) {
                        return false;
                    }
                    let mut out = std::mem::replace(chunk, acquire_chunk(&recycle_rx));
                    out.games_consumed = *games_consumed;
                    out.games_skipped = *games_skipped;
                    out.next_game_cursor = next_cur;
                    out.next_decision_offset = next_dec_off;
                    *games_consumed = 0;
                    *games_skipped = 0;
                    tx.send(Ok(out)).is_ok()
                };

                while let Ok(batch) = batch_rx.recv() {
                    if stop_res.load(Ordering::Acquire) {
                        return;
                    }
                    let batch_len = batch.games.len();
                    for (off_in_batch, res) in batch.games.into_iter().enumerate() {
                        if stop_res.load(Ordering::Acquire) {
                            return;
                        }
                        let game_idx = batch.start_game_idx + off_in_batch;
                        let game_cursor_after = game_idx + 1;
                        let Ok(game) = res else {
                            if pending_start_decision > 0 {
                                let _ = tx.send(Err(format!(
                                    "cannot resume at game {game_idx} decision {pending_start_decision}: game failed to decode"
                                )));
                                return;
                            }
                            games_skipped += 1;
                            continue;
                        };
                        let n_dec = game.meta.len();
                        let mut dec_off = if pending_start_decision > 0 {
                            if pending_start_decision >= n_dec {
                                let _ = tx.send(Err(format!(
                                    "cannot resume at game {game_idx} decision {pending_start_decision}: game only has {n_dec} decisions"
                                )));
                                return;
                            }
                            let s = pending_start_decision;
                            pending_start_decision = 0;
                            s
                        } else {
                            0
                        };

                        while dec_off < n_dec {
                            if stop_res.load(Ordering::Acquire) {
                                return;
                            }
                            let m_d = game.meta[dec_off];
                            let lc = usize::from(m_d.legal_u8);
                            if cur_chunk.decisions() >= chunk_decisions
                                || cur_chunk.action_rows() + lc > max_action_rows
                            {
                                if cur_chunk.is_empty() {
                                    let _ = tx.send(Err(format!(
                                        "single decision requires {lc} action rows, exceeds max_action_rows={max_action_rows}"
                                    )));
                                    return;
                                }
                                if !flush_seq(
                                    &mut cur_chunk,
                                    &mut games_consumed,
                                    &mut games_skipped,
                                    game_idx,
                                    dec_off,
                                ) {
                                    return;
                                }
                                continue;
                            }
                            let act_off = game.offsets_u32[dec_off] as usize;
                            cur_chunk.push_decision(
                                &game.tokens_bf16
                                    [dec_off * TOKEN_ELEMS_V71..(dec_off + 1) * TOKEN_ELEMS_V71],
                                &game.actions_i8
                                    [act_off * ACTION_WIDTH..(act_off + lc) * ACTION_WIDTH],
                                &m_d,
                            );
                            dec_off += 1;

                            let completed = dec_off == n_dec;
                            if completed {
                                games_consumed += 1;
                            }
                            if cur_chunk.decisions() == chunk_decisions {
                                let (nc, nd) = if completed {
                                    (game_cursor_after, 0)
                                } else {
                                    (game_idx, dec_off)
                                };
                                if !flush_seq(
                                    &mut cur_chunk,
                                    &mut games_consumed,
                                    &mut games_skipped,
                                    nc,
                                    nd,
                                ) {
                                    return;
                                }
                            }
                        }
                    }
                    last_cursor = batch.start_game_idx + batch_len;
                }

                if !stop_res.load(Ordering::Acquire) {
                    let _ = flush_seq(
                        &mut cur_chunk,
                        &mut games_consumed,
                        &mut games_skipped,
                        last_cursor,
                        0,
                    );
                }
            }
        });

    match res_spawn {
        Ok(reservoir_handle) => Box::into_raw(Box::new(H3BcV71Stream {
            state: Mutex::new(Some(V71StreamState {
                rx,
                carryover: None,
            })),
            recycle_tx: Mutex::new(Some(recycle_tx)),
            gather_pool,
            stop,
            reservoir_handle: Mutex::new(Some(reservoir_handle)),
            decoder_handle: Mutex::new(Some(decoder_handle)),
        })),
        Err(e) => {
            // Stage B failed to spawn: cancel and join Stage A cleanly with zero thread leak.
            stop.store(true, Ordering::Release);
            let _ = decoder_handle.join();
            set_last_error(format!("spawn v7.1 reservoir failed: {e}"));
            ptr::null_mut()
        }
    }
}

/// Copies offsets and per-decision metadata fields of a v7.1 chunk slice `[d0..d0 + take_dec)`
/// into caller-owned staging pointers (tokens and actions are copied separately).
///
/// # Safety
/// All required metadata pointers in `d` must be non-null and writable for `take_dec`, optional
/// pointers must be either null or writable for their counts, and none may overlap with `c`.
unsafe fn copy_v71_metadata_fields(
    c: &EncodedV71Chunk,
    d: &H3BcV71ChunkDst,
    d0: usize,
    a0: usize,
    take_dec: usize,
) {
    // SAFETY: Caller verified all pointer validity, non-overlap, and capacity bounds.
    unsafe {
        if a0 == 0 {
            ptr::copy_nonoverlapping(c.offsets_u32.as_ptr().add(d0), d.offsets_u32, take_dec);
        } else {
            let base_off = a0 as u32;
            let dst_off = std::slice::from_raw_parts_mut(d.offsets_u32, take_dec);
            for (dst_slot, &src_off) in dst_off.iter_mut().zip(&c.offsets_u32[d0..d0 + take_dec]) {
                *dst_slot = src_off - base_off;
            }
        }
        ptr::copy_nonoverlapping(c.legal_u8.as_ptr().add(d0), d.legal_u8, take_dec);
        ptr::copy_nonoverlapping(c.chosen_u8.as_ptr().add(d0), d.chosen_u8, take_dec);

        if !d.soft_target4_f32.is_null() {
            ptr::copy_nonoverlapping(
                c.soft_target4_f32.as_ptr().add(d0 * 4),
                d.soft_target4_f32,
                take_dec * 4,
            );
        }
        if !d.final_rank_u8.is_null() {
            ptr::copy_nonoverlapping(c.final_rank_u8.as_ptr().add(d0), d.final_rank_u8, take_dec);
        }
        if !d.actor_weight_f32.is_null() {
            ptr::copy_nonoverlapping(
                c.actor_weight_f32.as_ptr().add(d0),
                d.actor_weight_f32,
                take_dec,
            );
        }
        if !d.forced_u8.is_null() {
            ptr::copy_nonoverlapping(c.forced_u8.as_ptr().add(d0), d.forced_u8, take_dec);
        }
        if !d.b1_owner_u8.is_null() {
            ptr::copy_nonoverlapping(
                c.b1_owner_u8.as_ptr().add(d0 * TILE_FACES),
                d.b1_owner_u8,
                take_dec * TILE_FACES,
            );
        }
        if !d.b2a_tenpai_u8.is_null() {
            ptr::copy_nonoverlapping(
                c.b2a_tenpai_u8.as_ptr().add(d0 * 3),
                d.b2a_tenpai_u8,
                take_dec * 3,
            );
        }
        if !d.b2b_waits_u64.is_null() {
            ptr::copy_nonoverlapping(
                c.b2b_waits_u64.as_ptr().add(d0 * 3),
                d.b2b_waits_u64,
                take_dec * 3,
            );
        }
        if !d.b3_delta_f32.is_null() {
            ptr::copy_nonoverlapping(c.b3_delta_f32.as_ptr().add(d0), d.b3_delta_f32, take_dec);
        }
        if !d.b3_outcome_u8.is_null() {
            ptr::copy_nonoverlapping(c.b3_outcome_u8.as_ptr().add(d0), d.b3_outcome_u8, take_dec);
        }
    }
}

/// Receives the next Hydra3 v7.1 BC chunk into caller-owned staging buffers.
///
/// Optional/auxiliary destination pointers (`soft_target4_f32`, `final_rank_u8`,
/// `actor_weight_f32`, `forced_u8`, `b1_owner_u8`, `b2a_tenpai_u8`, `b2b_waits_u64`,
/// `b3_delta_f32`, `b3_outcome_u8`) may be NULL to opt out of copying that field.
/// If caller `dst.actions_cap_i8` or decision capacity is tighter than the producer chunk,
/// remaining decisions are held cleanly in stream carryover for the next call (never dropped).
/// Returns `1` on chunk filled, `0` on clean EOF, `-1` on error.
///
/// # Safety
/// `stream` must be a live handle from `h3_bc_v71_stream_open`. `dst` must point to a valid
/// `H3BcV71ChunkDst` whose non-null pointers are writable for their declared capacities.
/// `meta_out` must point to valid writable `H3BcChunkMeta`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_bc_v71_stream_next(
    stream: *mut H3BcV71Stream,
    dst: *const H3BcV71ChunkDst,
    meta_out: *mut H3BcChunkMeta,
) -> c_int {
    clear_last_error();
    if stream.is_null() || dst.is_null() || meta_out.is_null() {
        set_last_error("stream, dst, and meta_out must not be null".to_owned());
        return -1;
    }
    // SAFETY: Caller passed valid pointers.
    let (s, d) = unsafe { (&*stream, &*dst) };

    let mut cap_dec = (d.tokens_cap_u16 / TOKEN_ELEMS_V71)
        .min(d.offsets_cap)
        .min(d.legal_cap)
        .min(d.chosen_cap);
    if !d.soft_target4_f32.is_null() {
        cap_dec = cap_dec.min(d.soft_target4_cap / 4);
    }
    if !d.final_rank_u8.is_null() {
        cap_dec = cap_dec.min(d.final_rank_cap);
    }
    if !d.actor_weight_f32.is_null() {
        cap_dec = cap_dec.min(d.actor_weight_cap);
    }
    if !d.forced_u8.is_null() {
        cap_dec = cap_dec.min(d.forced_cap);
    }
    if !d.b1_owner_u8.is_null() {
        cap_dec = cap_dec.min(d.b1_owner_cap / TILE_FACES);
    }
    if !d.b2a_tenpai_u8.is_null() {
        cap_dec = cap_dec.min(d.b2a_tenpai_cap / 3);
    }
    if !d.b2b_waits_u64.is_null() {
        cap_dec = cap_dec.min(d.b2b_waits_cap / 3);
    }
    if !d.b3_delta_f32.is_null() {
        cap_dec = cap_dec.min(d.b3_delta_cap);
    }
    if !d.b3_outcome_u8.is_null() {
        cap_dec = cap_dec.min(d.b3_outcome_cap);
    }
    let cap_act_rows = d.actions_cap_i8 / ACTION_WIDTH;

    let mut state_guard = match s.state.lock() {
        Ok(g) => g,
        Err(_) => {
            set_last_error("v7.1 stream state mutex poisoned".to_owned());
            return -1;
        }
    };
    let Some(inner) = state_guard.as_mut() else {
        return 0;
    };

    if inner.carryover.is_none() {
        let Ok(chunk_res) = inner.rx.recv() else {
            return 0;
        };
        let chunk = match chunk_res {
            Ok(c) => c,
            Err(e) => {
                set_last_error(e);
                return -1;
            }
        };
        inner.carryover = Some(PendingV71Chunk {
            chunk,
            dec_cursor: 0,
            act_cursor: 0,
        });
    }

    let Some(pending) = inner.carryover.as_mut() else {
        return 0;
    };

    let d0 = pending.dec_cursor;
    let a0 = pending.act_cursor;
    let rem_dec = pending.chunk.decisions() - d0;
    let max_dec = rem_dec.min(cap_dec);
    let mut take_dec = 0usize;
    let mut take_act = 0usize;
    for &l_u8 in &pending.chunk.legal_u8[d0..d0 + max_dec] {
        let l = usize::from(l_u8);
        if take_act + l > cap_act_rows {
            break;
        }
        take_dec += 1;
        take_act += l;
    }

    if take_dec == 0 {
        let next_lc = usize::from(pending.chunk.legal_u8[d0]);
        set_last_error(format!(
            "destination buffer too small for next decision (cap_dec={cap_dec}, cap_act_rows={cap_act_rows}, need_act_rows={next_lc})"
        ));
        return -1;
    }

    if d.tokens_bf16.is_null()
        || d.offsets_u32.is_null()
        || d.legal_u8.is_null()
        || d.chosen_u8.is_null()
        || (take_act > 0 && d.actions_i8.is_null())
    {
        set_last_error("required destination buffer pointer is null".to_owned());
        return -1;
    }

    let c = &pending.chunk;
    let tok_elems = take_dec * TOKEN_ELEMS_V71;
    let act_elems = take_act * ACTION_WIDTH;
    if take_dec >= V71_NEXT_PAR_COPY_MIN_DECS && s.gather_pool.current_num_threads() > 1 {
        let src_tok = &c.tokens_bf16[d0 * TOKEN_ELEMS_V71..d0 * TOKEN_ELEMS_V71 + tok_elems];
        // SAFETY: `d.tokens_bf16` is verified non-null, writable for `tok_elems` u16s, and
        // non-overlapping with `c.tokens_bf16`.
        let dst_tok = unsafe { std::slice::from_raw_parts_mut(d.tokens_bf16, tok_elems) };
        let act_pair = if act_elems > 0 {
            let src_act = &c.actions_i8[a0 * ACTION_WIDTH..a0 * ACTION_WIDTH + act_elems];
            // SAFETY: `d.actions_i8` is verified non-null, writable for `act_elems` i8s, and
            // non-overlapping with `c.actions_i8`.
            let dst_act = unsafe { std::slice::from_raw_parts_mut(d.actions_i8, act_elems) };
            Some((dst_act, src_act))
        } else {
            None
        };
        let groups = s.gather_pool.current_num_threads().min(8);
        let chunk_elems = tok_elems.div_ceil(groups);
        s.gather_pool.scope(|scope| {
            for (dst_part, src_part) in dst_tok.chunks_mut(chunk_elems).zip(src_tok.chunks(chunk_elems))
            {
                scope.spawn(move |_| {
                    dst_part.copy_from_slice(src_part);
                });
            }
            if let Some((dst_act, src_act)) = act_pair {
                scope.spawn(move |_| {
                    dst_act.copy_from_slice(src_act);
                });
            }
        });
        // SAFETY: Required and non-null optional destination pointers are verified above.
        unsafe {
            copy_v71_metadata_fields(c, d, d0, a0, take_dec);
        }
    } else {
        // SAFETY: Non-null pointers verified above and element counts strictly <= declared capacities.
        unsafe {
            ptr::copy_nonoverlapping(
                c.tokens_bf16.as_ptr().add(d0 * TOKEN_ELEMS_V71),
                d.tokens_bf16,
                tok_elems,
            );
            if act_elems > 0 {
                ptr::copy_nonoverlapping(
                    c.actions_i8.as_ptr().add(a0 * ACTION_WIDTH),
                    d.actions_i8,
                    act_elems,
                );
            }
            copy_v71_metadata_fields(c, d, d0, a0, take_dec);
        }
    }

    pending.dec_cursor += take_dec;
    pending.act_cursor += take_act;
    let finished = pending.dec_cursor == pending.chunk.decisions();
    let (games_completed, games_skipped, next_game_cursor, next_decision_offset) = if finished {
        (
            pending.chunk.games_consumed,
            pending.chunk.games_skipped,
            pending.chunk.next_game_cursor,
            pending.chunk.next_decision_offset,
        )
    } else {
        (0, 0, pending.chunk.next_game_cursor, pending.chunk.next_decision_offset)
    };
    if finished && let Some(mut done) = inner.carryover.take() {
        done.chunk.clear_reuse();
        if let Ok(rtx_guard) = s.recycle_tx.lock()
            && let Some(rtx) = rtx_guard.as_ref()
        {
            let _ = rtx.try_send(done.chunk);
        }
    }

    // SAFETY: Caller passed a valid writable pointer to `H3BcChunkMeta`.
    unsafe {
        *meta_out = H3BcChunkMeta {
            decisions: take_dec,
            action_rows: take_act,
            games_completed,
            games_skipped,
            next_game_cursor,
            next_decision_offset,
            max_readout_tokens: 39,
        };
    }
    1
}

/// Signals background v7.1 stream workers to stop producing further chunks.
///
/// # Safety
/// `stream` must be null or a live pointer returned by `h3_bc_v71_stream_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_bc_v71_stream_cancel(stream: *mut H3BcV71Stream) {
    if !stream.is_null() {
        // SAFETY: Valid `H3BcV71Stream` pointer.
        unsafe {
            (*stream).stop.store(true, Ordering::Release);
        }
    }
}

/// Stops workers, joins the producer thread, frees carryover/reservoir memory, and frees stream.
///
/// # Safety
/// `stream` must be null or a live pointer returned by `h3_bc_v71_stream_open` not yet closed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_bc_v71_stream_close(stream: *mut H3BcV71Stream) {
    if !stream.is_null() {
        // SAFETY: `stream` was allocated by `h3_bc_v71_stream_open`.
        unsafe {
            let s = Box::from_raw(stream);
            s.shutdown();
        }
    }
}

/// Test hook applying the exact `m <-> p` suit-swap involution in-place to a single v7.1 decision.
///
/// # Safety
/// `tokens_bf16` must point to `2496` writable `u16`s. When `legal_count > 0`, `actions_i8` must
/// point to `legal_count * 16` writable `i8`s. When non-null, `b1_owner_u8` must point to `34`
/// writable `u8`s and `b2b_waits_u64` must point to `3` writable `u64`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_bc_v71_augment_mp_swap_test(
    tokens_bf16: *mut u16,
    actions_i8: *mut i8,
    legal_count: usize,
    b1_owner_u8: *mut u8,
    b2b_waits_u64: *mut u64,
) -> c_int {
    clear_last_error();
    if tokens_bf16.is_null() {
        set_last_error("tokens_bf16 must not be null".to_owned());
        return -1;
    }
    if legal_count > 0 && actions_i8.is_null() {
        set_last_error("actions_i8 must not be null when legal_count > 0".to_owned());
        return -1;
    }
    // SAFETY: Caller guarantees valid non-overlapping mutable regions of the documented sizes.
    unsafe {
        let tok_arr = &mut *tokens_bf16.cast::<[u16; TOKEN_ELEMS_V71]>();
        let act_slice = if legal_count > 0 {
            std::slice::from_raw_parts_mut(actions_i8, legal_count * ACTION_WIDTH)
        } else {
            &mut []
        };
        let b1_opt = if b1_owner_u8.is_null() {
            None
        } else {
            Some(&mut *b1_owner_u8.cast::<[u8; TILE_FACES]>())
        };
        let b2b_opt = if b2b_waits_u64.is_null() {
            None
        } else {
            Some(&mut *b2b_waits_u64.cast::<[u64; 3]>())
        };
        augment_decision_mp_swap(tok_arr, act_slice, legal_count, b1_opt, b2b_opt);
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::{self, File};
    use std::path::PathBuf;

    #[test]
    fn c_abi_explicit_val_dirs_never_leaks_2026_into_train_when_val_games_zero() {
        let base = std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."))
            .join("tmp")
            .join("hydra3_bc_cabi_val_leak_unit");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(base.join("tenhou-houou-2025")).unwrap();
        fs::create_dir_all(base.join("tenhou-houou-2026")).unwrap();
        File::create(base.join("tenhou-houou-2025/2025010100gm-00a9-0000-aaaaaaaa.mjai.json.zst"))
            .unwrap();
        File::create(base.join("tenhou-houou-2026/2026010100gm-00a9-0000-bbbbbbbb.mjai.json.zst"))
            .unwrap();

        let root_c = CString::new(base.to_str().unwrap()).unwrap();
        let man_path = base.join("val2026.manifest");
        let man_c = CString::new(man_path.to_str().unwrap()).unwrap();
        let allow_c = CString::new("tenhou-houou-2025").unwrap();
        let val_c = CString::new("tenhou-houou-2026").unwrap();

        let mut summary = H3BcManifestSummary {
            train_count: 0,
            val_count: 0,
            total_files: 0,
            skipped_non_mjai: 0,
            dupes_dropped: 0,
        };
        let m1 = unsafe {
            h3_bc_index_corpus_filtered(
                root_c.as_ptr(),
                17,
                0,
                man_c.as_ptr(),
                allow_c.as_ptr(),
                val_c.as_ptr(),
                1,
                &mut summary,
            )
        };
        assert!(!m1.is_null(), "initial manifest build must succeed");
        assert_eq!(summary.train_count, 1);
        assert_eq!(summary.val_count, 1);
        unsafe {
            assert!((*m1).inner.train_paths.iter().all(|p| !p.contains("2026")));
            assert!((*m1).inner.val_paths.iter().all(|p| p.contains("2026")));
            h3_bc_manifest_free(m1);
        }

        // Reload with identical args (val_games == 0): 0 2026 files in train, 1 in val.
        let m2 = unsafe {
            h3_bc_index_corpus_filtered(
                root_c.as_ptr(),
                17,
                0,
                man_c.as_ptr(),
                allow_c.as_ptr(),
                val_c.as_ptr(),
                1,
                &mut summary,
            )
        };
        assert!(!m2.is_null(), "matching manifest reload must succeed");
        assert_eq!(summary.train_count, 1);
        assert_eq!(summary.val_count, 1);
        unsafe {
            assert!((*m2).inner.train_paths.iter().all(|p| !p.contains("2026")));
            h3_bc_manifest_free(m2);
        }

        // Reloading with val_dirs omitted (null) MUST fail filter_sig mismatch (never leak 2026!).
        let m_bad = unsafe {
            h3_bc_index_corpus_filtered(
                root_c.as_ptr(),
                17,
                0,
                man_c.as_ptr(),
                allow_c.as_ptr(),
                ptr::null(),
                1,
                &mut summary,
            )
        };
        assert!(m_bad.is_null(), "mismatched val_dirs must be rejected");
        let err = unsafe { CStr::from_ptr(h3_bc_last_error()).to_string_lossy().into_owned() };
        assert!(err.contains("filter_sig mismatch"), "unexpected err: {err}");

        // Legacy v1 manifest with 2026 in val + val_games == 0 + val_dirs == null MUST NOT leak 2026.
        let v1_path = base.join("v1.manifest");
        fs::write(
            &v1_path,
            "#hydra3.mjai.manifest.v1 2 0 0 1 1\n/x/tenhou-houou-2026/a.mjai.json\n/x/tenhou-houou-2025/b.mjai.json\n",
        )
        .unwrap();
        let v1_c = CString::new(v1_path.to_str().unwrap()).unwrap();
        let mv1 = unsafe {
            h3_bc_index_corpus_filtered(
                root_c.as_ptr(),
                17,
                0,
                v1_c.as_ptr(),
                ptr::null(),
                ptr::null(),
                0,
                &mut summary,
            )
        };
        assert!(!mv1.is_null(), "v1 manifest reload must succeed");
        assert_eq!(summary.val_count, 1);
        assert_eq!(summary.train_count, 1);
        unsafe {
            assert!((*mv1).inner.train_paths.iter().all(|p| !p.contains("2026")));
            h3_bc_manifest_free(mv1);
        }

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn c_abi_mjai_session_roundtrip() {
        let sess = h3_mjai_session_new();
        assert!(!sess.is_null(), "session allocation must succeed");
        unsafe {
            assert_eq!(h3_mjai_session_reset_game(sess, 2, 0), 0);
            let evs = concat!(
                r#"[{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"#,
                r#""scores":[25000,25000,25000,25000],"dora_marker":"1m","#,
                r#""tehais":[["1m","2m","3m","4m","5mr","6m","1p","2p","3p","7s","8s","9s","E"],"#,
                r#"["?","?","?","?","?","?","?","?","?","?","?","?","?"],"#,
                r#"["?","?","?","?","?","?","?","?","?","?","?","?","?"],"#,
                r#"["?","?","?","?","?","?","?","?","?","?","?","?","?"]]},"#,
                r#"{"type":"tsumo","actor":0,"pai":"E"}]"#
            );
            let mut toks = [0u16; TOKEN_ELEMS];
            let mut acts = [0i8; 64 * ACTION_WIDTH];
            let mut lc = 0u8;
            let mut ids = [0u8; 64];
            let rc = h3_mjai_session_encode(
                sess,
                2,
                evs.as_ptr().cast::<c_char>(),
                evs.len(),
                toks.as_mut_ptr(),
                acts.as_mut_ptr(),
                64,
                &mut lc,
                ids.as_mut_ptr(),
            );
            assert_eq!(rc, 0, "encode failed: {:?}", CStr::from_ptr(h3_bc_last_error()));
            assert!(lc > 0);
            let mut buf = [0u8; 256];
            let mut jlen = 0usize;
            assert_eq!(
                h3_mjai_session_format_action(
                    sess,
                    2,
                    ids[0],
                    buf.as_mut_ptr().cast::<c_char>(),
                    buf.len(),
                    &mut jlen,
                ),
                0
            );
            let out = std::str::from_utf8(&buf[..jlen]).unwrap();
            assert!(out.contains("\"type\""), "unexpected reaction: {out}");
            // Illegal action ID 84 (PASS) on a draw turn must fail with -1.
            assert_eq!(
                h3_mjai_session_format_action(
                    sess,
                    2,
                    84,
                    buf.as_mut_ptr().cast::<c_char>(),
                    buf.len(),
                    &mut jlen,
                ),
                -1
            );
            h3_mjai_session_free(sess);
        }
    }

    fn crc32_u16_le(vals: &[u16]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &v in vals {
            for b in v.to_le_bytes() {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    crc = if (crc & 1) != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
                }
            }
        }
        !crc
    }

    #[test]
    fn shanten_v71_packed_fallback_edge_cases_and_bruteforce_parity() {
        use crate::mahjax_wire::is_five_face;
        use crate::replay::hand34_waits_mask;
        use crate::shanten_v71::{
            HONOR_CODE_COUNT, NodePhase, POW5, SUIT_CODE_COUNT, ShantenInput, ShantenTable,
            compute_shanten_v71, opponent_tenpai_and_waits, shanten_table,
        };

        let table = shanten_table(None).expect("load shanten_cache.bin");
        let packed_slice = match table {
            ShantenTable::Packed(b) => b,
            ShantenTable::FallbackDp => panic!("expected Packed shanten_cache.bin in repo"),
        };
        assert_eq!(packed_slice.len(), SUIT_CODE_COUNT + HONOR_CODE_COUNT);

        // 1. Packed vs FallbackDp exact agreement across suit + honor codes (incl. 8m9m penchan & 1123455m).
        let edge_codes = [
            0usize,
            POW5[7] + POW5[8],                                     // 8m 9m penchan
            POW5[6] + POW5[8],                                     // 7m 9m kanchan
            2 * POW5[0] + POW5[1] + POW5[2] + POW5[3] + 2 * POW5[4], // 1123455m
            4 * POW5[0] + POW5[1] + POW5[2],                       // 111123m
            SUIT_CODE_COUNT + 3 * POW5[2] + 2 * POW5[8],           // EEE CCC
        ];
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            rng.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };
        let eval_direct_hand = |t: &ShantenTable, h: &[u8; TILE_FACES], mc: u8| -> (i8, i8, i8, i8) {
            let inp = ShantenInput {
                hand34: h,
                meld_count: mc,
                phase: NodePhase::Response,
                tiles_seen: h,
                dora_mult: &[0; TILE_FACES],
                own_red: &[false; TILE_FACES],
                pub_red: &[false; TILE_FACES],
                own_discarded_river: &[false; TILE_FACES],
            };
            let full = compute_shanten_v71(t, &inp).full_shanten;
            // Also extract exact chiitoi & kokushi for closed hands.
            let (mut pairs, mut kinds, mut op, mut ok) = (0i8, 0i8, 0i8, 0i8);
            for (f, &c) in h.iter().enumerate() {
                if c >= 2 { pairs += 1; }
                if c >= 1 { kinds += 1; }
                if f >= 27 || f.is_multiple_of(9) || f % 9 == 8 {
                    if c >= 2 { op += 1; }
                    if c >= 1 { ok += 1; }
                }
            }
            let dp = if mc == 0 { (6 - pairs) + (7 - kinds).max(0) } else { 14 };
            let do_ = if mc == 0 { 13 - ok - i8::from(op > 0) } else { 14 };
            (full, dp, do_, full)
        };
        // Check Packed vs FallbackDp on edge suit/honor codes by embedding each into a hand.
        for &code in edge_codes.iter().chain(
            &(0..120)
                .map(|i| {
                    if i % 4 == 0 {
                        SUIT_CODE_COUNT + (next_u64() as usize % HONOR_CODE_COUNT)
                    } else {
                        next_u64() as usize % SUIT_CODE_COUNT
                    }
                })
                .collect::<Vec<_>>(),
        ) {
            let mut h = [0u8; TILE_FACES];
            if code < SUIT_CODE_COUNT {
                let mut rem = code;
                for i in (0..9).rev() {
                    h[i] = (rem % 5) as u8;
                    rem /= 5;
                }
            } else {
                let mut rem = code - SUIT_CODE_COUNT;
                for i in (0..7).rev() {
                    h[27 + i] = (rem % 5) as u8;
                    rem /= 5;
                }
            }
            let sum: u8 = h.iter().sum();
            if sum > 14 { continue; }
            for mc in 0..=3u8 {
                let (fp, _, _, _) = eval_direct_hand(table, &h, mc);
                let (ff, _, _, _) = eval_direct_hand(&ShantenTable::FallbackDp, &h, mc);
                assert_eq!(fp, ff, "Packed vs FallbackDp mismatch for code {code} mc {mc}");
            }
        }

        // 2. Open-meld chiitoi/kokushi gate: 1 open meld + 10 distinct orphans + 2m (11 tiles).
        let mut h_open_orph = [0u8; TILE_FACES];
        for &f in &[0usize, 8, 9, 17, 18, 26, 27, 28, 29, 30, 1] {
            h_open_orph[f] = 1;
        }
        let out_open = compute_shanten_v71(table, &ShantenInput {
            hand34: &h_open_orph,
            meld_count: 1,
            phase: NodePhase::Discard,
            tiles_seen: &h_open_orph,
            dora_mult: &[0; TILE_FACES],
            own_red: &[false; TILE_FACES],
            pub_red: &[false; TILE_FACES],
            own_discarded_river: &[false; TILE_FACES],
        });
        assert_eq!(out_open.d_pairs, [14; TILE_FACES], "open meld must gate chiitoi");
        assert_eq!(out_open.d_orph, [14; TILE_FACES], "open meld must gate kokushi");
        assert!(out_open.full_shanten >= 4, "open orphan hand must not get kokushi shanten");

        // 3. 4-of-a-kind karaten / base-5 carry guard: 1111m 234p 567p 789s + 9p.
        let mut h_kara = [0u8; TILE_FACES];
        h_kara[0] = 4;
        for &f in &[10usize, 11, 12, 13, 14, 15, 24, 25, 26, 17] {
            h_kara[f] = 1;
        }
        let out_kara = compute_shanten_v71(table, &ShantenInput {
            hand34: &h_kara,
            meld_count: 0,
            phase: NodePhase::Discard,
            tiles_seen: &h_kara,
            dora_mult: &[0; TILE_FACES],
            own_red: &[false; TILE_FACES],
            pub_red: &[false; TILE_FACES],
            own_discarded_river: &[false; TILE_FACES],
        });
        assert_eq!(out_kara.d_min[17], 1, "1111m 234p 567p 789s is 1-shanten (5th 1m illegal)");
        assert!(!out_kara.riichi_tenpai[17], "5th-tile 1m karaten must NOT be riichi_tenpai");
        assert_eq!(out_kara.ukeire_live[17], 122, "all 33 other live faces reduce 1-shanten -> 0");
        assert_eq!(out_kara.d_min[0], 0, "discarding 1m leaves 0-shanten 9p tanki");
        assert!(out_kara.riichi_tenpai[0], "discarding 1m leaves valid 9p tanki tenpai");
        assert_eq!(out_kara.ukeire_live[0], 3, "9p tanki has 3 live 9p remaining");
        assert!(!out_kara.disc_tenpai_furiten[0], "9p tanki is not furiten");

        // 4. Backstep a == d on complete hand: 123m 456m 789m 123p 55s.
        let mut h_comp = [0u8; TILE_FACES];
        for &f in &[0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] {
            h_comp[f] = 1;
        }
        h_comp[22] = 2;
        let out_comp = compute_shanten_v71(table, &ShantenInput {
            hand34: &h_comp,
            meld_count: 0,
            phase: NodePhase::Discard,
            tiles_seen: &h_comp,
            dora_mult: &[0; TILE_FACES],
            own_red: &[false; TILE_FACES],
            pub_red: &[false; TILE_FACES],
            own_discarded_river: &[false; TILE_FACES],
        });
        assert_eq!(out_comp.full_shanten, -1);
        assert_eq!(out_comp.d_min[0], 0);
        assert!(out_comp.riichi_tenpai[0], "discarding 1m waits on 1m (a==d backstep) & 4m");
        assert!(out_comp.disc_tenpai_furiten[0], "a==d backstep wait must mark furiten");
        assert!(out_comp.ukeire_live[0] >= 3, "a==d backstep must count remaining 1m tiles");

        // 5. Brute-force reference parity across 200 random hands (same-group + cross-group + opponent waits).
        for case in 0..200usize {
            let mc = (case % 4) as u8;
            let is_disc = (case & 1) == 0;
            let target_tiles = 3 * usize::from(4 - mc) + if is_disc { 2 } else { 1 };
            let mut h = [0u8; TILE_FACES];
            let mut n = 0usize;
            while n < target_tiles {
                let f = (next_u64() as usize) % TILE_FACES;
                if h[f] < 4 {
                    h[f] += 1;
                    n += 1;
                }
            }
            let tiles_seen: [u8; TILE_FACES] = std::array::from_fn(|f| (h[f] + (next_u64() as u8 % 2)).min(4));
            let dora_mult: [u8; TILE_FACES] = std::array::from_fn(|_| u8::from(next_u64().is_multiple_of(11)));
            let own_red: [bool; TILE_FACES] = std::array::from_fn(|f| is_five_face(f as u8) && h[f] > 0 && next_u64().is_multiple_of(2));
            let pub_red: [bool; TILE_FACES] = std::array::from_fn(|f| is_five_face(f as u8) && !own_red[f] && tiles_seen[f] > h[f] && next_u64().is_multiple_of(2));
            let own_disc: [bool; TILE_FACES] = std::array::from_fn(|_| next_u64().is_multiple_of(7));

            let got = compute_shanten_v71(table, &ShantenInput {
                hand34: &h,
                meld_count: mc,
                phase: if is_disc { NodePhase::Discard } else { NodePhase::Response },
                tiles_seen: &tiles_seen,
                dora_mult: &dora_mult,
                own_red: &own_red,
                pub_red: &pub_red,
                own_discarded_river: &own_disc,
            });
            if !is_disc {
                let (tp, wmask) = opponent_tenpai_and_waits(table, &h, mc);
                let ref_mask = hand34_waits_mask(&h);
                assert_eq!(wmask, ref_mask, "opponent waits mismatch on case {case}");
                assert_eq!(tp, ref_mask != 0);
            } else {
                for d in 0..TILE_FACES {
                    if h[d] == 0 { continue; }
                    let mut hd = h;
                    hd[d] -= 1;
                    let (dm, dp, do_, _) = eval_direct_hand(table, &hd, mc);
                    assert_eq!(got.d_min[d], dm, "d_min mismatch case {case} d {d}");
                    assert_eq!(got.d_pairs[d], dp, "d_pairs mismatch case {case} d {d}");
                    assert_eq!(got.d_orph[d], do_, "d_orph mismatch case {case} d {d}");
                    let (mut ul, mut uk, mut ud, mut rtp, mut fur) = (0u16, 0u8, 0u16, false, false);
                    for a in 0..TILE_FACES {
                        if hd[a] >= 4 { continue; }
                        let mut hda = hd;
                        hda[a] += 1;
                        let (nsh, _, _, _) = eval_direct_hand(table, &hda, mc);
                        if nsh < dm {
                            let live = u16::from(4u8.saturating_sub(tiles_seen[a]));
                            ul += live;
                            if live > 0 {
                                uk += 1;
                                let aka = u16::from(is_five_face(a as u8) && !own_red[a] && !pub_red[a]);
                                ud += u16::from(dora_mult[a]) * live + aka;
                            }
                        }
                        if dm == 0 && nsh == -1 {
                            rtp = true;
                            if own_disc[a] || a == d { fur = true; }
                        }
                    }
                    assert_eq!(got.ukeire_live[d], ul, "ukeire_live mismatch case {case} d {d}");
                    assert_eq!(got.ukeire_kinds[d], uk, "ukeire_kinds mismatch case {case} d {d}");
                    assert_eq!(got.ukeire_dora[d], ud, "ukeire_dora mismatch case {case} d {d}");
                    assert_eq!(got.riichi_tenpai[d], rtp, "riichi_tenpai mismatch case {case} d {d}");
                    assert_eq!(got.disc_tenpai_furiten[d], fur, "furiten mismatch case {case} d {d}");
                }
            }
        }
    }

    #[test]
    fn v71_wire_lut_descriptors_beliefs_and_c_abi_houou_replay() {
        use crate::mahjax_wire::{
            ACTION_RIICHI, ACTION_TSUMOGIRI, KIND_RIICHI_DISCARD, SOURCE_ABSENT, f32_to_bf16,
        };
        use crate::mahjax_wire_v71::{
            ACTION_RIICHI_DISCARD_FIRST, ACTION_RIICHI_TSUMOGIRI, RECENCY_STEP_LUT,
            RECENCY_TURN_LUT, TOKEN_ELEMS_V71, TOKEN_WIDTH_V71,
        };
        use crate::replay_v71::replay_mjai_jsonl_v71;

        // 1. Exact Recency LUT verification & canonical checksums (shared with P2-A token_wire_v71.hpp).
        for (i, &v) in RECENCY_STEP_LUT.iter().enumerate() {
            assert_eq!(v, f32_to_bf16((-0.08_f64 * i as f64).exp() as f32), "STEP_LUT[{i}]");
        }
        for (i, &v) in RECENCY_TURN_LUT.iter().enumerate() {
            assert_eq!(v, f32_to_bf16((-0.15_f64 * i as f64).exp() as f32), "TURN_LUT[{i}]");
        }
        assert_eq!(crc32_u16_le(&RECENCY_STEP_LUT), 0x1C8E_9FF5);
        assert_eq!(RECENCY_STEP_LUT.iter().map(|&v| u64::from(v)).sum::<u64>(), 3_677_465);
        assert_eq!(RECENCY_STEP_LUT.iter().fold(0u16, |a, &b| a ^ b), 0x070D);
        assert_eq!(crc32_u16_le(&RECENCY_TURN_LUT), 0x7E7C_D969);
        assert_eq!(RECENCY_TURN_LUT.iter().map(|&v| u64::from(v)).sum::<u64>(), 506_220);
        assert_eq!(RECENCY_TURN_LUT.iter().fold(0u16, |a, &b| a ^ b), 0x01E8);

        // 2. Synthetic Turn-1 Double Riichi + open terminal Pon (1m) + Ankan (P) + post_riichi_turns + B1/B2/B3.
        let synth = concat!(
            r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"1m","tehais":[["2m","3m","4m","5mr","6m","7m","2p","3p","4p","5s","6s","7s","E"],["1m","1m","P","P","P","P","1s","2s","3s","7s","8s","9s","S"],["1m","1m","1p","2p","3p","4p","5p","6p","7p","8p","9p","W","N"],["2m","3m","4m","7m","8m","9m","1s","2s","3s","7p","8p","9p","C"]]}"#, "\n",
            // Seat 0 draws 1m, declares Turn-1 Double Riichi discarding 1m (tsumogiri -> act 124).
            // Seat 1 has 1m 1m so Seat 1 gets a Pon response window BEFORE ReachAccepted!
            r#"{"type":"tsumo","actor":0,"pai":"1m"}"#, "\n",
            r#"{"type":"reach","actor":0}"#, "\n",
            r#"{"type":"dahai","actor":0,"pai":"1m","tsumogiri":true}"#, "\n",
            // Seat 1 calls Pon on 1m -> ReachAccepted arrives -> Seat 0's double_riichi promotes!
            r#"{"type":"reach_accepted","actor":0}"#, "\n",
            r#"{"type":"pon","actor":1,"target":0,"pai":"1m","consumed":["1m","1m"]}"#, "\n",
            r#"{"type":"dahai","actor":1,"pai":"S","tsumogiri":false}"#, "\n",
            r#"{"type":"tsumo","actor":2,"pai":"W"}"#, "\n",
            r#"{"type":"dahai","actor":2,"pai":"W","tsumogiri":true}"#, "\n",
            r#"{"type":"tsumo","actor":3,"pai":"C"}"#, "\n",
            r#"{"type":"dahai","actor":3,"pai":"C","tsumogiri":true}"#, "\n",
            // Seat 0 draws 9p and tsumogiris -> post_riichi_turns == 0 right before this discard, 1/18 after!
            r#"{"type":"tsumo","actor":0,"pai":"9p"}"#, "\n",
            r#"{"type":"dahai","actor":0,"pai":"9p","tsumogiri":true}"#, "\n",
            // Seat 1 draws 8p, declares Ankan of P -> melds: open Pon(1m) + Ankan(P).
            r#"{"type":"tsumo","actor":1,"pai":"8p"}"#, "\n",
            r#"{"type":"ankan","actor":1,"consumed":["P","P","P","P"]}"#, "\n",
            r#"{"type":"dora","dora_marker":"9s"}"#, "\n",
            r#"{"type":"tsumo","actor":1,"pai":"E"}"#, "\n",
            r#"{"type":"dahai","actor":1,"pai":"E","tsumogiri":true}"#, "\n",
            // Seat 0 wins Ron on Seat 1's E!
            r#"{"type":"hora","actor":0,"target":1,"pai":"E","deltas":[12000,-12000,0,0]}"#, "\n",
            r#"{"type":"end_kyoku"}"#, "\n",
            r#"{"type":"end_game"}"#, "\n"
        );
        let g = replay_mjai_jsonl_v71(synth.as_bytes(), None).expect("synth v7.1 replay ok");
        assert!(g.legal_u8.len() >= 8, "expected >= 8 decisions, got {}", g.legal_u8.len());
        // Decision 0: Seat 0 Turn-1 fused Riichi tsumogiri (124) on 1m (face 0, red 0).
        let off0 = g.offsets_u32[0] as usize;
        let lc0 = usize::from(g.legal_u8[0]);
        let c0 = usize::from(g.chosen_u8[0]);
        let row0 = &g.actions_i8[(off0 + c0) * ACTION_WIDTH..(off0 + c0 + 1) * ACTION_WIDTH];
        assert_eq!(
            row0,
            &[
                ACTION_RIICHI_TSUMOGIRI as i8,
                KIND_RIICHI_DISCARD as i8,
                SOURCE_ABSENT as i8,
                0, 0, 1, 1, 0, -1, -1, -1, 0, 0, 0, 0, 0
            ],
            "fused riichi tsumogiri descriptor must match canonical §6 layout"
        );
        // Legacy ACTION_RIICHI (72) must NEVER appear in ANY row.
        for r in 0..(g.actions_i8.len() / ACTION_WIDTH) {
            assert_ne!(g.actions_i8[r * ACTION_WIDTH], ACTION_RIICHI as i8);
        }
        // Check Tile col 0 raw count (5m face=4 has hc=1 -> 1.0 = 0x3F80) and col 1 raw own_red (5mr -> 1.0).
        let t0 = &g.tokens_bf16[0..TOKEN_ELEMS_V71];
        assert_eq!(t0[4 * TOKEN_WIDTH_V71], 0x3F80);
        assert_eq!(t0[4 * TOKEN_WIDTH_V71 + 1], 0x3F80);
        // Decision 1: Seat 1's response to Seat 0's riichi 1m discard (BEFORE ReachAccepted).
        assert_eq!(g.seats_u8[1], 1);
        let t1 = &g.tokens_bf16[TOKEN_ELEMS_V71..2 * TOKEN_ELEMS_V71];
        // Rel seat 3 from seat 1 is seat 0 -> row 34 + 3 = 37: double_riichi (col 28) MUST be 0 before ReachAccepted!
        assert_eq!(t1[37 * TOKEN_WIDTH_V71 + 28], 0, "double_riichi must be 0 before ReachAccepted");
        assert_eq!(t1[37 * TOKEN_WIDTH_V71 + 27], 0x3F80, "riichi_declared must be 1");
        // Genbutsu for opp seat 0 (rel=3 -> tile col 28 + 2*6 = 40) on face 0 (1m): MUST be 1 even before/after call.
        assert_eq!(t1[40], 0x3F80);
        // Decision 2: Seat 1's post-Pon discard (AFTER ReachAccepted, 1m was called away = gray!).
        assert_eq!(g.seats_u8[2], 1);
        let t2 = &g.tokens_bf16[2 * TOKEN_ELEMS_V71..3 * TOKEN_ELEMS_V71];
        assert_eq!(t2[37 * TOKEN_WIDTH_V71 + 28], 0x3F80, "double_riichi must promote after ReachAccepted");
        assert_eq!(t2[37 * TOKEN_WIDTH_V71 + 30], 0x3F80, "riichi_tile_called must be 1 after 1m Pon");
        assert_eq!(t2[37 * TOKEN_WIDTH_V71 + 39], 0, "post_riichi_turns must be 0 right after riichi discard");
        // Genbutsu for seat 0 on gray/called 1m (face 0, rel=3 -> col 40) MUST still be 1!
        assert_eq!(t2[40], 0x3F80, "genbutsu must include gray/called riichi discard");
        // Seat 1's open Pon of 1m: col 49 all_tanyao == 0, col 51 single_suit == 1 (1m is manzu!).
        assert_eq!(t2[34 * TOKEN_WIDTH_V71 + 49], 0);
        assert_eq!(t2[34 * TOKEN_WIDTH_V71 + 51], 0x3F80);
        // Find Seat 1's post-Ankan(P) discard decision (after Seat 0's 9p discard).
        let post_ankan_dec = g.seats_u8.len() - 2; // second-to-last is Seat 1's E dahai; last is Seat 0's Ron!
        assert_eq!(g.seats_u8[post_ankan_dec], 1);
        let t_pa = &g.tokens_bf16[post_ankan_dec * TOKEN_ELEMS_V71..(post_ankan_dec + 1) * TOKEN_ELEMS_V71];
        assert_eq!(t_pa[34 * TOKEN_WIDTH_V71 + 50], 0x3F80, "Ankan of P sets melds_has_yakuhai");
        assert_eq!(t_pa[34 * TOKEN_WIDTH_V71 + 51], 0x3F80, "open Pon 1m + Ankan P keeps single_suit == 1");
        assert_eq!(
            t_pa[37 * TOKEN_WIDTH_V71 + 39],
            f32_to_bf16(1.0 / 18.0),
            "post_riichi_turns must be 1/18 after 1 subsequent discard"
        );
        // B1 on post_ankan_dec (actor=1): P (face 31) has all 4 in Seat 1's Ankan -> tiles_seen[31]==4 -> 255!
        assert_eq!(g.b1_owner_u8[post_ankan_dec * TILE_FACES + 31], 255);
        // B2a/B2b on post_ankan_dec (actor=1): rel=3 is Seat 0 (waiting on E, face 27) -> b2a=1, b2b=1<<27!
        assert_eq!(g.b2a_tenpai_u8[post_ankan_dec * 3 + 2], 1);
        assert_eq!(g.b2b_waits_u64[post_ankan_dec * 3 + 2], 1u64 << 27);
        // B3: Seat 0 won (+12000 - 1000 riichi = +11000 -> 11000/24000, outcome=0); Seat 1 dealt in (-12000 -> -0.5, outcome=1).
        assert_eq!(g.b3_outcome_u8[0], 0);
        assert!((g.b3_delta_f32[0] - 11_000.0 / 24_000.0).abs() < 1e-6, "unexpected b3 delta[0]={}", g.b3_delta_f32[0]);
        assert_eq!(g.b3_outcome_u8[1], 1);
        assert!((g.b3_delta_f32[1] - (-12_000.0 / 24_000.0)).abs() < 1e-6, "unexpected b3 delta[1]={}", g.b3_delta_f32[1]);
        assert!(lc0 >= 2, "expected >= 2 legal actions on dec 0, got {lc0}");

        // 3. Real Tenhou Houou 2025 replay through C ABI h3_bc_replay_v71_bytes + h3_bc_replay_v71_free.
        let houou = Path::new("/mnt/samsung_nvme/samsung/mahjong_dataset/tenhou-houou-2025");
        if houou.is_dir() {
            let mut tested = 0usize;
            let mut total_fused_riichi = 0usize;
            for ent in fs::read_dir(houou).unwrap().flatten() {
                let p = ent.path();
                if !p.to_str().is_some_and(|s| s.ends_with(".mjai.json.zst")) { continue; }
                let raw = fs::read(&p).unwrap();
                let mut res = H3BcReplayV71Result {
                    tokens_bf16: ptr::null_mut(), tokens_len_u16: 0,
                    actions_i8: ptr::null_mut(), actions_len_i8: 0,
                    offsets_u32: ptr::null_mut(), legal_u8: ptr::null_mut(),
                    chosen_u8: ptr::null_mut(), seats_u8: ptr::null_mut(),
                    targets_f32: ptr::null_mut(), b1_owner_u8: ptr::null_mut(),
                    b2a_tenpai_u8: ptr::null_mut(), b2b_waits_u64: ptr::null_mut(),
                    b3_delta_f32: ptr::null_mut(), b3_outcome_u8: ptr::null_mut(),
                    decisions: 0, action_rows: 0, scores: [0; 4], ranks: [0; 4],
                };
                // SAFETY: `raw` points to `raw.len()` valid bytes and `res` is a valid writable struct.
                let rc = unsafe { h3_bc_replay_v71_bytes(raw.as_ptr(), raw.len(), ptr::null(), &mut res) };
                if rc != 0 { continue; }
                // SAFETY: `rc == 0` guarantees all output buffers in `res` are valid until `h3_bc_replay_v71_free`.
                unsafe {
                    assert!(res.decisions > 100, "expected >100 decisions, got {}", res.decisions);
                    assert_eq!(res.tokens_len_u16, res.decisions * TOKEN_ELEMS_V71);
                    assert_eq!(res.actions_len_i8, res.action_rows * ACTION_WIDTH);
                    let toks = std::slice::from_raw_parts(res.tokens_bf16, res.tokens_len_u16);
                    assert!(toks.iter().all(|&b| (b & 0x7F80) != 0x7F80), "no NaN/Inf BF16 tokens");
                    let acts = std::slice::from_raw_parts(res.actions_i8, res.actions_len_i8);
                    for r in 0..res.action_rows {
                        let aid = acts[r * ACTION_WIDTH] as u8;
                        assert_ne!(aid, ACTION_RIICHI as u8, "72 must never appear in v7.1");
                        assert!(usize::from(aid) < 125, "v7.1 action_id out of range: {aid}");
                        if (ACTION_RIICHI_DISCARD_FIRST as u8..=ACTION_RIICHI_TSUMOGIRI as u8).contains(&aid) {
                            total_fused_riichi += 1;
                        }
                    }
                    let b1 = std::slice::from_raw_parts(res.b1_owner_u8, res.decisions * TILE_FACES);
                    assert!(b1.iter().all(|&v| v <= 3 || v == 255), "invalid b1 class in Houou replay");
                    let b2a = std::slice::from_raw_parts(res.b2a_tenpai_u8, res.decisions * 3);
                    let b2b = std::slice::from_raw_parts(res.b2b_waits_u64, res.decisions * 3);
                    for (&tp, &wm) in b2a.iter().zip(b2b.iter()) {
                        assert_eq!(tp != 0, wm != 0);
                    }
                    let b3d = std::slice::from_raw_parts(res.b3_delta_f32, res.decisions);
                    let b3o = std::slice::from_raw_parts(res.b3_outcome_u8, res.decisions);
                    assert!(b3d.iter().all(|&d| (-1.0..=1.0).contains(&d)), "b3_delta out of [-1, 1]");
                    assert!(b3o.iter().all(|&o| o <= 3), "b3_outcome out of 0..=3");
                    h3_bc_replay_v71_free(&mut res);
                    assert!(res.tokens_bf16.is_null(), "free must null out tokens_bf16");
                }
                tested += 1;
                if tested >= 3 { break; }
            }
            assert!(tested >= 1, "expected >= 1 real Houou game replayed via C ABI v7.1");
            assert!(total_fused_riichi >= 1, "expected fused Riichi actions in real Houou games");
        }

        // 4. C ABI h3_mjai_session_new_v71 fused-Riichi roundtrip.
        // SAFETY: Passing NULL assets_dir uses auto-discovery and returns a heap-allocated session.
        let sess = unsafe { h3_mjai_session_new_v71(ptr::null()) };
        assert!(!sess.is_null(), "h3_mjai_session_new_v71 returned null");
        // SAFETY: `sess` is non-null and valid until `h3_mjai_session_free`; stack buffers meet required sizes.
        unsafe {
            assert_eq!(h3_mjai_session_reset_game(sess, 0, 0), 0);
            let ev1 = concat!(
                r#"[{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"#,
                r#""scores":[25000,25000,25000,25000],"dora_marker":"1m","#,
                r#""tehais":[["1m","2m","3m","4m","5mr","6m","1p","2p","3p","7s","8s","9s","E"],"#,
                r#"["?","?","?","?","?","?","?","?","?","?","?","?","?"],"#,
                r#"["?","?","?","?","?","?","?","?","?","?","?","?","?"],"#,
                r#"["?","?","?","?","?","?","?","?","?","?","?","?","?"]]},"#,
                r#"{"type":"tsumo","actor":0,"pai":"N"}]"#
            );
            let mut toks = [0u16; TOKEN_ELEMS_V71];
            let mut acts = [0i8; 64 * ACTION_WIDTH];
            let mut lc = 0u8;
            let mut ids = [0u8; 64];
            assert_eq!(
                h3_mjai_session_encode(
                    sess, 0, ev1.as_ptr().cast::<c_char>(), ev1.len(),
                    toks.as_mut_ptr(), acts.as_mut_ptr(), 64, &mut lc, ids.as_mut_ptr(),
                ),
                0
            );
            assert!(ids[..usize::from(lc)].contains(&(ACTION_RIICHI_TSUMOGIRI as u8)), "missing fused riichi 124");
            assert!(!ids[..usize::from(lc)].contains(&(ACTION_RIICHI as u8)), "legacy 72 must not appear");
            let mut buf = [0u8; 256];
            let mut jlen = 0usize;
            assert_eq!(
                h3_mjai_session_format_action(
                    sess, 0, ACTION_RIICHI_TSUMOGIRI as u8, buf.as_mut_ptr().cast::<c_char>(), buf.len(), &mut jlen,
                ),
                0
            );
            assert_eq!(std::str::from_utf8(&buf[..jlen]).unwrap(), r#"{"type":"reach","actor":0}"#);
            let ev2 = r#"[{"type":"reach","actor":0}]"#;
            assert_eq!(
                h3_mjai_session_encode(
                    sess, 0, ev2.as_ptr().cast::<c_char>(), ev2.len(),
                    toks.as_mut_ptr(), acts.as_mut_ptr(), 64, &mut lc, ids.as_mut_ptr(),
                ),
                0
            );
            assert_eq!(lc, 1, "step2 auto-dahai must return lc == 1");
            assert_eq!(ids[0], ACTION_TSUMOGIRI as u8);
            assert_eq!(
                h3_mjai_session_format_action(
                    sess, 0, ids[0], buf.as_mut_ptr().cast::<c_char>(), buf.len(), &mut jlen,
                ),
                0
            );
            assert_eq!(
                std::str::from_utf8(&buf[..jlen]).unwrap(),
                r#"{"type":"dahai","actor":0,"pai":"N","tsumogiri":true}"#
            );
            h3_mjai_session_free(sess);
        }
    }

    #[test]
    fn c_abi_v71_stream_end_to_end_reservoir_augment_grp_eb_and_tight_dst() {
        use crate::grp_eb::{GRP_INPUT_DIM, GRP_MAGIC, GRP_OUT_DIM};
        use crate::mahjax_wire::ACTION_RIICHI;

        let houou = Path::new("/mnt/samsung_nvme/samsung/mahjong_dataset/tenhou-houou-2025");
        if !houou.is_dir() {
            return;
        }
        let mut src_files: Vec<PathBuf> = fs::read_dir(houou)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.to_str().is_some_and(|s| s.ends_with(".mjai.json.zst")))
            .collect();
        src_files.sort();
        let chosen_files: Vec<PathBuf> = src_files.into_iter().take(6).collect();
        assert!(chosen_files.len() >= 4, "need >= 4 Houou 2025 files");

        let base = std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."))
            .join("tmp")
            .join("hydra3_bc_v71_stream_cabi_unit");
        let _ = fs::remove_dir_all(&base);
        let tr_dir = base.join("tenhou-houou-2025");
        let va_dir = base.join("tenhou-houou-2026");
        fs::create_dir_all(&tr_dir).unwrap();
        fs::create_dir_all(&va_dir).unwrap();

        #[cfg(unix)]
        {
            for (i, src) in chosen_files.iter().enumerate() {
                let dst_dir = if i == 0 { &va_dir } else { &tr_dir };
                let link = dst_dir.join(src.file_name().unwrap());
                std::os::unix::fs::symlink(src, &link).unwrap();
            }
        }
        #[cfg(not(unix))]
        {
            for (i, src) in chosen_files.iter().enumerate() {
                let dst_dir = if i == 0 { &va_dir } else { &tr_dir };
                let dst = dst_dir.join(src.file_name().unwrap());
                fs::copy(src, &dst).unwrap();
            }
        }

        // Write a valid 2-layer H3GRP1 binary (input=7, hidden=8, layers=2, out=24).
        let grp_path = base.join("grp_test.bin");
        {
            let hidden = 8usize;
            let layers = 2usize;
            let mut bytes = Vec::new();
            bytes.extend_from_slice(GRP_MAGIC);
            bytes.extend_from_slice(&(GRP_INPUT_DIM as u32).to_le_bytes());
            bytes.extend_from_slice(&(hidden as u32).to_le_bytes());
            bytes.extend_from_slice(&(layers as u32).to_le_bytes());
            bytes.extend_from_slice(&(GRP_OUT_DIM as u32).to_le_bytes());
            let mut k = 1u32;
            let total_floats = (3 * hidden * GRP_INPUT_DIM + 3 * hidden * hidden + 6 * hidden)
                + (3 * hidden * hidden + 3 * hidden * hidden + 6 * hidden)
                + (GRP_OUT_DIM * hidden + GRP_OUT_DIM);
            for _ in 0..total_floats {
                k = k.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let v = (((k >> 8) as f32) / ((1u32 << 24) as f32) - 0.5) * 0.25;
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            fs::write(&grp_path, &bytes).unwrap();
        }

        // Extract a real player name from one of the training games to test EB lookup + clamping.
        let sample_raw = read_mjai_file(&chosen_files[1]).unwrap();
        let sample_game = replay_mjai_jsonl_v71(&sample_raw, None).unwrap();
        let real_name_hi = sample_game.names[0].clone();
        let real_name_lo = sample_game.names[1].clone();
        assert!(!real_name_hi.is_empty(), "real Houou 2025 game must carry player names");
        assert!(sample_game.kyokus.len() >= 4, "real Houou game must have >= 4 kyokus");

        let eb_path = base.join("eb_test.tsv");
        fs::write(
            &eb_path,
            format!(
                "# test eb weights\nplayer_name\tweight\tgames\tavg_rank\n{real_name_hi}\t3.50\t800\t2.25\n{real_name_lo}\t0.10\t400\t2.75\n"
            ),
        )
        .unwrap();

        let root_c = CString::new(base.to_str().unwrap()).unwrap();
        let allow_c = CString::new("tenhou-houou-2025").unwrap();
        let val_c = CString::new("tenhou-houou-2026").unwrap();
        let grp_c = CString::new(grp_path.to_str().unwrap()).unwrap();
        let eb_c = CString::new(eb_path.to_str().unwrap()).unwrap();
        let mut summary = H3BcManifestSummary {
            train_count: 0,
            val_count: 0,
            total_files: 0,
            skipped_non_mjai: 0,
            dupes_dropped: 0,
        };
        // SAFETY: All CString pointers and summary out-pointer are valid for this FFI call.
        let manifest = unsafe {
            h3_bc_index_corpus_filtered(
                root_c.as_ptr(),
                123,
                0,
                ptr::null(),
                allow_c.as_ptr(),
                val_c.as_ptr(),
                1,
                &mut summary,
            )
        };
        assert!(!manifest.is_null(), "manifest must not be null");
        assert!(summary.train_count >= 3, "expected >= 3 train games");
        assert_eq!(summary.val_count, 1);

        struct DrainedStream {
            toks: Vec<u16>,
            acts: Vec<i8>,
            leg: Vec<u8>,
            ch: Vec<u8>,
            st4: Vec<f32>,
            aw: Vec<f32>,
            chunks: usize,
        }

        let drain_stream = |opts: H3BcV71StreamOpts,
                            dst_max_decs: usize,
                            dst_max_act_rows: usize,
                            nullable_beliefs: bool|
         -> DrainedStream {
            // SAFETY: `manifest` and `&opts` (and its CString pointers) are valid during `open`.
            let st = unsafe { h3_bc_v71_stream_open(manifest, &opts) };
            // SAFETY: `h3_bc_last_error` returns a valid NUL-terminated thread-local string.
            assert!(!st.is_null(), "open failed: {:?}", unsafe {
                CStr::from_ptr(h3_bc_last_error())
            });
            let mut toks_buf = vec![0u16; dst_max_decs * TOKEN_ELEMS_V71];
            let mut acts_buf = vec![0i8; dst_max_act_rows * ACTION_WIDTH];
            let mut offs_buf = vec![0u32; dst_max_decs];
            let mut leg_buf = vec![0u8; dst_max_decs];
            let mut ch_buf = vec![0u8; dst_max_decs];
            let mut st4_buf = vec![0.0f32; dst_max_decs * 4];
            let mut fr_buf = vec![0u8; dst_max_decs];
            let mut aw_buf = vec![0.0f32; dst_max_decs];
            let mut frc_buf = vec![0u8; dst_max_decs];
            let mut b1_buf = vec![0u8; dst_max_decs * TILE_FACES];
            let mut b2a_buf = vec![0u8; dst_max_decs * 3];
            let mut b2b_buf = vec![0u64; dst_max_decs * 3];
            let mut b3d_buf = vec![0.0f32; dst_max_decs];
            let mut b3o_buf = vec![0u8; dst_max_decs];

            let dst = H3BcV71ChunkDst {
                tokens_bf16: toks_buf.as_mut_ptr(),
                tokens_cap_u16: toks_buf.len(),
                actions_i8: acts_buf.as_mut_ptr(),
                actions_cap_i8: acts_buf.len(),
                offsets_u32: offs_buf.as_mut_ptr(),
                offsets_cap: offs_buf.len(),
                legal_u8: leg_buf.as_mut_ptr(),
                legal_cap: leg_buf.len(),
                chosen_u8: ch_buf.as_mut_ptr(),
                chosen_cap: ch_buf.len(),
                soft_target4_f32: st4_buf.as_mut_ptr(),
                soft_target4_cap: st4_buf.len(),
                final_rank_u8: fr_buf.as_mut_ptr(),
                final_rank_cap: fr_buf.len(),
                actor_weight_f32: aw_buf.as_mut_ptr(),
                actor_weight_cap: aw_buf.len(),
                forced_u8: frc_buf.as_mut_ptr(),
                forced_cap: frc_buf.len(),
                b1_owner_u8: if nullable_beliefs { ptr::null_mut() } else { b1_buf.as_mut_ptr() },
                b1_owner_cap: if nullable_beliefs { 0 } else { b1_buf.len() },
                b2a_tenpai_u8: if nullable_beliefs { ptr::null_mut() } else { b2a_buf.as_mut_ptr() },
                b2a_tenpai_cap: if nullable_beliefs { 0 } else { b2a_buf.len() },
                b2b_waits_u64: if nullable_beliefs { ptr::null_mut() } else { b2b_buf.as_mut_ptr() },
                b2b_waits_cap: if nullable_beliefs { 0 } else { b2b_buf.len() },
                b3_delta_f32: if nullable_beliefs { ptr::null_mut() } else { b3d_buf.as_mut_ptr() },
                b3_delta_cap: if nullable_beliefs { 0 } else { b3d_buf.len() },
                b3_outcome_u8: if nullable_beliefs { ptr::null_mut() } else { b3o_buf.as_mut_ptr() },
                b3_outcome_cap: if nullable_beliefs { 0 } else { b3o_buf.len() },
            };

            let mut all_toks = Vec::new();
            let mut all_acts = Vec::new();
            let mut all_leg = Vec::new();
            let mut all_ch = Vec::new();
            let mut all_st4 = Vec::new();
            let mut all_fr = Vec::new();
            let mut all_aw = Vec::new();
            let mut chunks = 0usize;

            loop {
                let mut meta = H3BcChunkMeta {
                    decisions: 0,
                    action_rows: 0,
                    games_completed: 0,
                    games_skipped: 0,
                    next_game_cursor: 0,
                    next_decision_offset: 0,
                    max_readout_tokens: 0,
                };
                // SAFETY: `st`, `&dst`, and `&mut meta` point to valid live buffers with matching capacities.
                let rc = unsafe { h3_bc_v71_stream_next(st, &dst, &mut meta) };
                if rc == 0 {
                    break;
                }
                // SAFETY: `h3_bc_last_error` returns a valid NUL-terminated thread-local string.
                assert_eq!(rc, 1, "stream_next failed: {:?}", unsafe {
                    CStr::from_ptr(h3_bc_last_error())
                });
                chunks += 1;
                assert!(meta.decisions > 0 && meta.decisions <= dst_max_decs);
                assert!(meta.action_rows <= dst_max_act_rows);
                assert_eq!(meta.max_readout_tokens, 39);
                let mut exp_off = 0u32;
                for i in 0..meta.decisions {
                    assert_eq!(offs_buf[i], exp_off);
                    let lc = leg_buf[i];
                    assert!(lc >= 1);
                    assert!(ch_buf[i] < lc);
                    assert_eq!(frc_buf[i], u8::from(lc == 1));
                    assert!(fr_buf[i] <= 3, "final_rank_u8 must be 0..=3");
                    let s: f32 = st4_buf[i * 4..(i + 1) * 4].iter().sum();
                    assert!((s - 1.0).abs() < 1e-4, "soft_target4 sum={s}");
                    exp_off += u32::from(lc);
                }
                assert_eq!(exp_off as usize, meta.action_rows);
                for r in 0..meta.action_rows {
                    let aid = acts_buf[r * ACTION_WIDTH] as u8;
                    assert_ne!(aid, ACTION_RIICHI as u8);
                    assert!(aid < 125);
                }
                if !nullable_beliefs {
                    assert!(b1_buf[..meta.decisions * TILE_FACES].iter().all(|&v| v <= 3 || v == 255));
                    for i in 0..meta.decisions * 3 {
                        assert_eq!(b2a_buf[i] != 0, b2b_buf[i] != 0);
                    }
                    assert!(b3d_buf[..meta.decisions].iter().all(|&v| (-1.0..=1.0).contains(&v)));
                    assert!(b3o_buf[..meta.decisions].iter().all(|&v| v <= 3));
                }

                all_toks.extend_from_slice(&toks_buf[..meta.decisions * TOKEN_ELEMS_V71]);
                all_acts.extend_from_slice(&acts_buf[..meta.action_rows * ACTION_WIDTH]);
                all_leg.extend_from_slice(&leg_buf[..meta.decisions]);
                all_ch.extend_from_slice(&ch_buf[..meta.decisions]);
                all_st4.extend_from_slice(&st4_buf[..meta.decisions * 4]);
                all_fr.extend_from_slice(&fr_buf[..meta.decisions]);
                all_aw.extend_from_slice(&aw_buf[..meta.decisions]);
            }
            // SAFETY: `st` is a live handle returned by `h3_bc_v71_stream_open`.
            unsafe { h3_bc_v71_stream_close(st) };
            let _ = all_fr;
            DrainedStream {
                toks: all_toks,
                acts: all_acts,
                leg: all_leg,
                ch: all_ch,
                st4: all_st4,
                aw: all_aw,
                chunks,
            }
        };

        let base_opts = H3BcV71StreamOpts {
            use_val: 0,
            chunk_decisions: 512,
            max_action_rows: 512 * 16,
            num_workers: 2,
            start_game: 0,
            start_decision: 0,
            has_shuffle_seed: 1,
            shuffle_seed: 99,
            reservoir_decisions: 0,
            augment_mode: 0,
            grp_lambda_mc: 0.20,
            assets_dir_or_null: ptr::null(),
            grp_weights_path_or_null: grp_c.as_ptr(),
            player_weights_path_or_null: eb_c.as_ptr(),
            actor_weight_min: 0.5,
            actor_weight_max: 2.0,
            critic_subsample_kyoku: 0,
        };

        // 1. Sequential mode (augment=0) with GRP + EB.
        let d0 = drain_stream(base_opts, 512, 512 * 16, false);
        assert!(d0.leg.len() >= 1000, "expected >= 1000 train decisions, got {}", d0.leg.len());
        // Verify GRP produced genuinely soft (non-one-hot) targets on non-final kyokus.
        let soft_count = d0
            .st4
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|t| t.iter().all(|&p| p < 0.999))
            .count();
        assert!(soft_count > d0.leg.len() / 2, "expected majority soft GRP targets, got {soft_count}");
        // Verify EB clamping applied both 2.0 (clamped from 3.50) and 0.5 (clamped from 0.10).
        assert!(d0.aw.iter().all(|&w| (0.5..=2.0).contains(&w)));
        assert!(d0.aw.iter().any(|&w| (w - 2.0).abs() < 1e-6), "expected clamped hi weight 2.0");
        assert!(d0.aw.iter().any(|&w| (w - 0.5).abs() < 1e-6), "expected clamped lo weight 0.5");

        // 2. Deterministic augment_mode=1 must match applying h3_bc_v71_augment_mp_swap_test to mode=0!
        let mut opts_aug1 = base_opts;
        opts_aug1.augment_mode = 1;
        let d1 = drain_stream(opts_aug1, 512, 512 * 16, true);
        assert_eq!(d0.leg, d1.leg);
        assert_eq!(d0.ch, d1.ch);
        let mut tok0_swapped = d0.toks.clone();
        let mut act0_swapped = d0.acts.clone();
        let mut row_cursor = 0usize;
        for (d, &lc_u8) in d0.leg.iter().enumerate() {
            let lc = usize::from(lc_u8);
            // SAFETY: `tok0_swapped` and `act0_swapped` have sufficient writable elements at offsets.
            let rc = unsafe {
                h3_bc_v71_augment_mp_swap_test(
                    tok0_swapped.as_mut_ptr().add(d * TOKEN_ELEMS_V71),
                    act0_swapped.as_mut_ptr().add(row_cursor * ACTION_WIDTH),
                    lc,
                    ptr::null_mut(),
                    ptr::null_mut(),
                )
            };
            assert_eq!(rc, 0);
            row_cursor += lc;
        }
        assert_eq!(tok0_swapped, d1.toks, "augment_mode=1 tokens must match C ABI test hook bit-for-bit");
        assert_eq!(act0_swapped, d1.acts, "augment_mode=1 actions must match C ABI test hook bit-for-bit");

        // 3. Reservoir mode + tight dst.actions_cap_i8 carryover -> exact conservation, 0 drops!
        let mut opts_res = base_opts;
        opts_res.reservoir_decisions = 1024;
        opts_res.augment_mode = 2;
        let dr = drain_stream(opts_res, 512, 400, false);
        assert_eq!(
            dr.leg.len(),
            d0.leg.len(),
            "reservoir + tight dst carryover must conserve 100% of decisions"
        );
        assert!(dr.chunks >= 5, "tight dst_max_act_rows=400 must trigger carryover splits");

        // 4. Validation mode (use_val=1) ignores reservoir_decisions > 0 and stays deterministic.
        let mut opts_val = base_opts;
        opts_val.use_val = 1;
        opts_val.reservoir_decisions = 2048;
        let dv1 = drain_stream(opts_val, 512, 512 * 16, true);
        let dv2 = drain_stream(opts_val, 512, 512 * 16, true);
        assert!(!dv1.leg.is_empty());
        assert_eq!(dv1.leg, dv2.leg);
        assert_eq!(dv1.toks, dv2.toks, "use_val=1 must be strictly deterministic");

        // 5. Cancel + close exercises clean early shutdown.
        // SAFETY: `manifest` and `&opts_res` are valid for `open`, `cancel`, and `close`.
        unsafe {
            let st_cancel = h3_bc_v71_stream_open(manifest, &opts_res);
            assert!(!st_cancel.is_null(), "cancel-test open must succeed");
            h3_bc_v71_stream_cancel(st_cancel);
            h3_bc_v71_stream_close(st_cancel);
        }

        // SAFETY: `manifest` was allocated by `h3_bc_index_corpus_filtered`.
        unsafe { h3_bc_manifest_free(manifest) };
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn c_abi_v71_critic_subsample_kyoku_masking_val_and_determinism() {
        use std::collections::BTreeMap;

        // Build a synthetic 4-kyoku MJAI game where every kyoku contains multiple non-forced
        // decisions (`legal_u8 > 1`) plus a post-riichi forced tsumogiri (`legal_u8 == 1`).
        let mut synth = String::new();
        let start_scores = [
            [25000, 25000, 25000, 25000],
            [29000, 21000, 25000, 25000],
            [33000, 17000, 25000, 25000],
            [37000, 13000, 25000, 25000],
        ];
        for (k_i, sc) in start_scores.iter().enumerate() {
            let kyoku_num = k_i + 1;
            let oya = k_i % 4;
            synth.push_str(&format!(
                concat!(
                    r#"{{"type":"start_kyoku","bakaze":"E","kyoku":{kyoku_num},"honba":0,"kyoutaku":0,"oya":{oya},"scores":[{s0},{s1},{s2},{s3}],"dora_marker":"1m","tehais":[["2m","3m","4m","5mr","6m","7m","2p","3p","4p","5s","6s","7s","E"],["1m","1m","P","P","P","P","1s","2s","3s","7s","8s","9s","S"],["1m","1m","1p","2p","3p","4p","5p","6p","7p","8p","9p","W","N"],["2m","3m","4m","7m","8m","9m","1s","2s","3s","7p","8p","9p","C"]]}}"#,
                    "\n"
                ),
                kyoku_num = kyoku_num,
                oya = oya,
                s0 = sc[0],
                s1 = sc[1],
                s2 = sc[2],
                s3 = sc[3],
            ));
            synth.push_str(concat!(
                r#"{"type":"tsumo","actor":0,"pai":"1m"}"#, "\n",
                r#"{"type":"reach","actor":0}"#, "\n",
                r#"{"type":"dahai","actor":0,"pai":"1m","tsumogiri":true}"#, "\n",
                r#"{"type":"reach_accepted","actor":0}"#, "\n",
                r#"{"type":"pon","actor":1,"target":0,"pai":"1m","consumed":["1m","1m"]}"#, "\n",
                r#"{"type":"dahai","actor":1,"pai":"S","tsumogiri":false}"#, "\n",
                r#"{"type":"tsumo","actor":2,"pai":"W"}"#, "\n",
                r#"{"type":"dahai","actor":2,"pai":"W","tsumogiri":true}"#, "\n",
                r#"{"type":"tsumo","actor":3,"pai":"C"}"#, "\n",
                r#"{"type":"dahai","actor":3,"pai":"C","tsumogiri":true}"#, "\n",
                r#"{"type":"tsumo","actor":0,"pai":"9p"}"#, "\n",
                r#"{"type":"dahai","actor":0,"pai":"9p","tsumogiri":true}"#, "\n",
                r#"{"type":"tsumo","actor":1,"pai":"8p"}"#, "\n",
                r#"{"type":"ankan","actor":1,"consumed":["P","P","P","P"]}"#, "\n",
                r#"{"type":"dora","dora_marker":"9s"}"#, "\n",
                r#"{"type":"tsumo","actor":1,"pai":"E"}"#, "\n",
                r#"{"type":"dahai","actor":1,"pai":"E","tsumogiri":true}"#, "\n",
                r#"{"type":"hora","actor":0,"target":1,"pai":"E","deltas":[4000,-4000,0,0]}"#, "\n",
                r#"{"type":"end_kyoku"}"#, "\n",
            ));
        }
        synth.push_str("{\"type\":\"end_game\"}\n");

        let replayed = replay_mjai_jsonl_v71(synth.as_bytes(), None).expect("synth 4-kyoku replay ok");
        let n_dec = replayed.legal_u8.len();
        assert!(n_dec >= 32, "expected >= 32 decisions across 4 kyokus, got {n_dec}");
        assert!(
            replayed.legal_u8.contains(&1),
            "expected at least one forced decision (legal_u8 == 1) in synthetic game"
        );
        let mut nonforced_per_kyoku: BTreeMap<u16, usize> = BTreeMap::new();
        for (&k, &lc) in replayed.kyoku_idx.iter().zip(replayed.legal_u8.iter()) {
            if lc > 1 {
                *nonforced_per_kyoku.entry(k).or_insert(0) += 1;
            }
        }
        let expected_active_kyokus = nonforced_per_kyoku.len();
        assert_eq!(expected_active_kyokus, 4, "expected 4 kyokus with non-forced decisions");
        assert!(
            nonforced_per_kyoku.values().all(|&c| c >= 4),
            "expected >= 4 non-forced decisions per kyoku"
        );

        let base = std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."))
            .join("tmp")
            .join("hydra3_bc_v71_critic_subsample_unit");
        let _ = fs::remove_dir_all(&base);
        let tr_dir = base.join("tenhou-houou-2025");
        let va_dir = base.join("tenhou-houou-2026");
        fs::create_dir_all(&tr_dir).unwrap();
        fs::create_dir_all(&va_dir).unwrap();
        fs::write(tr_dir.join("2025010100gm-00a9-0000-00000001.mjai.json"), &synth).unwrap();
        fs::write(va_dir.join("2026010100gm-00a9-0000-00000002.mjai.json"), &synth).unwrap();

        let root_c = CString::new(base.to_str().unwrap()).unwrap();
        let allow_c = CString::new("tenhou-houou-2025").unwrap();
        let val_c = CString::new("tenhou-houou-2026").unwrap();
        let mut summary = H3BcManifestSummary {
            train_count: 0,
            val_count: 0,
            total_files: 0,
            skipped_non_mjai: 0,
            dupes_dropped: 0,
        };
        // SAFETY: All CString pointers and summary out-pointer are valid for this FFI call.
        let manifest = unsafe {
            h3_bc_index_corpus_filtered(
                root_c.as_ptr(),
                77,
                0,
                ptr::null(),
                allow_c.as_ptr(),
                val_c.as_ptr(),
                1,
                &mut summary,
            )
        };
        assert!(!manifest.is_null(), "manifest must not be null");
        assert_eq!(summary.train_count, 1);
        assert_eq!(summary.val_count, 1);

        struct DrainedFull {
            toks: Vec<u16>,
            acts: Vec<i8>,
            leg: Vec<u8>,
            ch: Vec<u8>,
            st4: Vec<f32>,
            fr: Vec<u8>,
            aw: Vec<f32>,
            frc: Vec<u8>,
            b1: Vec<u8>,
            b2a: Vec<u8>,
            b2b: Vec<u64>,
            b3d: Vec<f32>,
            b3o: Vec<u8>,
        }

        let drain = |opts: H3BcV71StreamOpts| -> DrainedFull {
            // SAFETY: `manifest` and `&opts` are valid for this call.
            let st = unsafe { h3_bc_v71_stream_open(manifest, &opts) };
            // SAFETY: `h3_bc_last_error` returns a valid NUL-terminated C string.
            assert!(!st.is_null(), "open failed: {:?}", unsafe {
                CStr::from_ptr(h3_bc_last_error())
            });
            let cap_dec = 256usize;
            let cap_act = cap_dec * 32;
            let mut toks_buf = vec![0u16; cap_dec * TOKEN_ELEMS_V71];
            let mut acts_buf = vec![0i8; cap_act * ACTION_WIDTH];
            let mut offs_buf = vec![0u32; cap_dec];
            let mut leg_buf = vec![0u8; cap_dec];
            let mut ch_buf = vec![0u8; cap_dec];
            let mut st4_buf = vec![0.0f32; cap_dec * 4];
            let mut fr_buf = vec![0u8; cap_dec];
            let mut aw_buf = vec![0.0f32; cap_dec];
            let mut frc_buf = vec![0u8; cap_dec];
            let mut b1_buf = vec![0u8; cap_dec * TILE_FACES];
            let mut b2a_buf = vec![0u8; cap_dec * 3];
            let mut b2b_buf = vec![0u64; cap_dec * 3];
            let mut b3d_buf = vec![0.0f32; cap_dec];
            let mut b3o_buf = vec![0u8; cap_dec];

            let dst = H3BcV71ChunkDst {
                tokens_bf16: toks_buf.as_mut_ptr(),
                tokens_cap_u16: toks_buf.len(),
                actions_i8: acts_buf.as_mut_ptr(),
                actions_cap_i8: acts_buf.len(),
                offsets_u32: offs_buf.as_mut_ptr(),
                offsets_cap: offs_buf.len(),
                legal_u8: leg_buf.as_mut_ptr(),
                legal_cap: leg_buf.len(),
                chosen_u8: ch_buf.as_mut_ptr(),
                chosen_cap: ch_buf.len(),
                soft_target4_f32: st4_buf.as_mut_ptr(),
                soft_target4_cap: st4_buf.len(),
                final_rank_u8: fr_buf.as_mut_ptr(),
                final_rank_cap: fr_buf.len(),
                actor_weight_f32: aw_buf.as_mut_ptr(),
                actor_weight_cap: aw_buf.len(),
                forced_u8: frc_buf.as_mut_ptr(),
                forced_cap: frc_buf.len(),
                b1_owner_u8: b1_buf.as_mut_ptr(),
                b1_owner_cap: b1_buf.len(),
                b2a_tenpai_u8: b2a_buf.as_mut_ptr(),
                b2a_tenpai_cap: b2a_buf.len(),
                b2b_waits_u64: b2b_buf.as_mut_ptr(),
                b2b_waits_cap: b2b_buf.len(),
                b3_delta_f32: b3d_buf.as_mut_ptr(),
                b3_delta_cap: b3d_buf.len(),
                b3_outcome_u8: b3o_buf.as_mut_ptr(),
                b3_outcome_cap: b3o_buf.len(),
            };

            let mut out = DrainedFull {
                toks: Vec::new(),
                acts: Vec::new(),
                leg: Vec::new(),
                ch: Vec::new(),
                st4: Vec::new(),
                fr: Vec::new(),
                aw: Vec::new(),
                frc: Vec::new(),
                b1: Vec::new(),
                b2a: Vec::new(),
                b2b: Vec::new(),
                b3d: Vec::new(),
                b3o: Vec::new(),
            };
            loop {
                let mut meta = H3BcChunkMeta {
                    decisions: 0,
                    action_rows: 0,
                    games_completed: 0,
                    games_skipped: 0,
                    next_game_cursor: 0,
                    next_decision_offset: 0,
                    max_readout_tokens: 0,
                };
                // SAFETY: `st`, `&dst`, and `&mut meta` point to valid live buffers.
                let rc = unsafe { h3_bc_v71_stream_next(st, &dst, &mut meta) };
                if rc == 0 {
                    break;
                }
                assert_eq!(rc, 1, "stream_next failed");
                out.toks.extend_from_slice(&toks_buf[..meta.decisions * TOKEN_ELEMS_V71]);
                out.acts.extend_from_slice(&acts_buf[..meta.action_rows * ACTION_WIDTH]);
                out.leg.extend_from_slice(&leg_buf[..meta.decisions]);
                out.ch.extend_from_slice(&ch_buf[..meta.decisions]);
                out.st4.extend_from_slice(&st4_buf[..meta.decisions * 4]);
                out.fr.extend_from_slice(&fr_buf[..meta.decisions]);
                out.aw.extend_from_slice(&aw_buf[..meta.decisions]);
                out.frc.extend_from_slice(&frc_buf[..meta.decisions]);
                out.b1.extend_from_slice(&b1_buf[..meta.decisions * TILE_FACES]);
                out.b2a.extend_from_slice(&b2a_buf[..meta.decisions * 3]);
                out.b2b.extend_from_slice(&b2b_buf[..meta.decisions * 3]);
                out.b3d.extend_from_slice(&b3d_buf[..meta.decisions]);
                out.b3o.extend_from_slice(&b3o_buf[..meta.decisions]);
            }
            // SAFETY: `st` is a live handle returned by `h3_bc_v71_stream_open`.
            unsafe { h3_bc_v71_stream_close(st) };
            out
        };

        let base_opts = H3BcV71StreamOpts {
            use_val: 0,
            chunk_decisions: 128,
            max_action_rows: 128 * 32,
            num_workers: 1,
            start_game: 0,
            start_decision: 0,
            has_shuffle_seed: 1,
            shuffle_seed: 101,
            reservoir_decisions: 0,
            augment_mode: 0,
            grp_lambda_mc: 0.20,
            assets_dir_or_null: ptr::null(),
            grp_weights_path_or_null: ptr::null(),
            player_weights_path_or_null: ptr::null(),
            actor_weight_min: 0.5,
            actor_weight_max: 2.0,
            critic_subsample_kyoku: 0,
        };

        // 1. Baseline vs critic_subsample_kyoku=1 on train stream (use_val=0).
        let d_base = drain(base_opts);
        assert_eq!(d_base.leg.len(), n_dec);
        let mut sub_opts_a = base_opts;
        sub_opts_a.critic_subsample_kyoku = 1;
        let d_sub_a1 = drain(sub_opts_a);

        // Policy, tokens, actions, actor weights, forced flags, final ranks, and B1/B2/B3 unchanged.
        assert_eq!(d_sub_a1.leg.len(), d_base.leg.len());
        assert_eq!(d_sub_a1.toks, d_base.toks);
        assert_eq!(d_sub_a1.acts, d_base.acts);
        assert_eq!(d_sub_a1.leg, d_base.leg);
        assert_eq!(d_sub_a1.ch, d_base.ch);
        assert_eq!(d_sub_a1.fr, d_base.fr);
        assert_eq!(d_sub_a1.aw, d_base.aw);
        assert_eq!(d_sub_a1.frc, d_base.frc);
        assert_eq!(d_sub_a1.b1, d_base.b1);
        assert_eq!(d_sub_a1.b2a, d_base.b2a);
        assert_eq!(d_sub_a1.b2b, d_base.b2b);
        assert_eq!(d_sub_a1.b3d, d_base.b3d);
        assert_eq!(d_sub_a1.b3o, d_base.b3o);

        let mut valid_count = 0usize;
        let mut active_per_kyoku: BTreeMap<u16, usize> = BTreeMap::new();
        let mut mask_a1 = Vec::with_capacity(n_dec);
        for d in 0..n_dec {
            let t = &d_sub_a1.st4[d * 4..(d + 1) * 4];
            if t[0] >= 0.0 {
                valid_count += 1;
                mask_a1.push(true);
                assert!(d_sub_a1.leg[d] > 1, "critic-active decision {d} must be non-forced");
                let s: f32 = t.iter().sum();
                assert!((s - 1.0).abs() < 1e-5, "valid soft_target4 sum={s}");
                assert_eq!(t, &d_base.st4[d * 4..(d + 1) * 4]);
                *active_per_kyoku.entry(replayed.kyoku_idx[d]).or_insert(0) += 1;
            } else {
                mask_a1.push(false);
                assert_eq!(t, &[-1.0_f32, 0.0_f32, 0.0_f32, 0.0_f32]);
            }
        }
        assert_eq!(valid_count, expected_active_kyokus);
        assert_eq!(active_per_kyoku.len(), expected_active_kyokus);
        assert!(active_per_kyoku.values().all(|&c| c == 1));

        // 2. Reservoir mode preserves sentinel + exact valid count.
        let mut sub_res_opts = sub_opts_a;
        sub_res_opts.reservoir_decisions = 64;
        let d_res = drain(sub_res_opts);
        assert_eq!(d_res.leg.len(), n_dec);
        let mut res_valid = 0usize;
        for d in 0..n_dec {
            let t = &d_res.st4[d * 4..(d + 1) * 4];
            if t[0] >= 0.0 {
                res_valid += 1;
                assert!(d_res.leg[d] > 1);
                let s: f32 = t.iter().sum();
                assert!((s - 1.0).abs() < 1e-5);
            } else {
                assert_eq!(t, &[-1.0_f32, 0.0_f32, 0.0_f32, 0.0_f32]);
            }
        }
        assert_eq!(res_valid, expected_active_kyokus);

        // 3. Validation stream (use_val=1) NEVER subsamples even when critic_subsample_kyoku=1.
        let mut val_base_opts = base_opts;
        val_base_opts.use_val = 1;
        let d_val_base = drain(val_base_opts);
        let mut val_sub_opts = val_base_opts;
        val_sub_opts.critic_subsample_kyoku = 1;
        let d_val_sub = drain(val_sub_opts);
        assert_eq!(d_val_sub.leg.len(), n_dec);
        assert!(
            d_val_sub.st4.as_chunks::<4>().0.iter().all(|t| {
                let s: f32 = t.iter().sum();
                t[0] >= 0.0 && (s - 1.0).abs() < 1e-5
            }),
            "validation stream must have zero masked critic targets"
        );
        assert_eq!(d_val_sub.st4, d_val_base.st4);

        // 4. Determinism: identical seed => identical mask; different seed => shifted turn selection.
        let d_sub_a2 = drain(sub_opts_a);
        assert_eq!(d_sub_a2.st4, d_sub_a1.st4, "same seed must produce identical masked positions");

        let mut sub_opts_b = sub_opts_a;
        sub_opts_b.shuffle_seed = 202;
        let d_sub_b = drain(sub_opts_b);
        let mask_b: Vec<bool> =
            d_sub_b.st4.as_chunks::<4>().0.iter().map(|t| t[0] >= 0.0).collect();
        assert_eq!(mask_b.iter().filter(|&&v| v).count(), expected_active_kyokus);
        assert_ne!(mask_b, mask_a1, "different seed must shift per-kyoku turn selection");

        // SAFETY: `manifest` was allocated by `h3_bc_index_corpus_filtered`.
        unsafe { h3_bc_manifest_free(manifest) };
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn c_abi_v71_stream_parallel_pipeline_recycle_and_worker_count_determinism() {
        // Exercises the full Tier-1 loader end-to-end across > 5 chunks of 4096 decisions:
        // - Stage A decoupled decoder -> bounded(3) -> Stage B reservoir thread -> bounded(4),
        // - Parallel `push_batch` & `pop_chunk_into` (>= 2048 decisions),
        // - Parallel `tokens_bf16` copy in `h3_bc_v71_stream_next` (>= 4096 decisions),
        // - Lazy chunk recycling (zero realloc/munmap after chunk 5),
        // - Bit-for-bit determinism between `num_workers = 1` and `num_workers = 4`,
        //   plus `start_decision > 0` mid-game resume and early cancel shutdown.
        let build_synth_game = |game_seed: usize, kyokus: usize| -> String {
            let mut s = String::with_capacity(kyokus * 900);
            for k_i in 0..kyokus {
                let kyoku_num = (k_i % 4) + 1;
                let bakaze = if k_i < 4 { "E" } else { "S" };
                let oya = k_i % 4;
                let base_sc = 25_000i32 + ((game_seed % 7) as i32) * 100 - (k_i as i32) * 100;
                let s0 = base_sc;
                let s1 = 50_000 - base_sc;
                s.push_str(&format!(
                    concat!(
                        r#"{{"type":"start_kyoku","bakaze":"{bakaze}","kyoku":{kyoku_num},"honba":0,"kyoutaku":0,"oya":{oya},"scores":[{s0},{s1},25000,25000],"dora_marker":"1m","tehais":[["2m","3m","4m","5mr","6m","7m","2p","3p","4p","5s","6s","7s","E"],["1m","1m","P","P","P","P","1s","2s","3s","7s","8s","9s","S"],["1m","1m","1p","2p","3p","4p","5p","6p","7p","8p","9p","W","N"],["2m","3m","4m","7m","8m","9m","1s","2s","3s","7p","8p","9p","C"]]}}"#,
                        "\n"
                    ),
                    bakaze = bakaze,
                    kyoku_num = kyoku_num,
                    oya = oya,
                    s0 = s0,
                    s1 = s1,
                ));
                s.push_str(concat!(
                    r#"{"type":"tsumo","actor":0,"pai":"1m"}"#, "\n",
                    r#"{"type":"reach","actor":0}"#, "\n",
                    r#"{"type":"dahai","actor":0,"pai":"1m","tsumogiri":true}"#, "\n",
                    r#"{"type":"reach_accepted","actor":0}"#, "\n",
                    r#"{"type":"pon","actor":1,"target":0,"pai":"1m","consumed":["1m","1m"]}"#, "\n",
                    r#"{"type":"dahai","actor":1,"pai":"S","tsumogiri":false}"#, "\n",
                    r#"{"type":"tsumo","actor":2,"pai":"W"}"#, "\n",
                    r#"{"type":"dahai","actor":2,"pai":"W","tsumogiri":true}"#, "\n",
                    r#"{"type":"tsumo","actor":3,"pai":"C"}"#, "\n",
                    r#"{"type":"dahai","actor":3,"pai":"C","tsumogiri":true}"#, "\n",
                    r#"{"type":"tsumo","actor":0,"pai":"9p"}"#, "\n",
                    r#"{"type":"dahai","actor":0,"pai":"9p","tsumogiri":true}"#, "\n",
                    r#"{"type":"tsumo","actor":1,"pai":"8p"}"#, "\n",
                    r#"{"type":"ankan","actor":1,"consumed":["P","P","P","P"]}"#, "\n",
                    r#"{"type":"dora","dora_marker":"9s"}"#, "\n",
                    r#"{"type":"tsumo","actor":1,"pai":"E"}"#, "\n",
                    r#"{"type":"dahai","actor":1,"pai":"E","tsumogiri":true}"#, "\n",
                    r#"{"type":"hora","actor":0,"target":1,"pai":"E","deltas":[4000,-4000,0,0]}"#, "\n",
                    r#"{"type":"end_kyoku"}"#, "\n",
                ));
            }
            s.push_str("{\"type\":\"end_game\"}\n");
            s
        };

        let base = std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."))
            .join("tmp")
            .join("hydra3_bc_v71_parallel_pipeline_unit");
        let _ = fs::remove_dir_all(&base);
        let tr_dir = base.join("tenhou-houou-2025");
        let va_dir = base.join("tenhou-houou-2026");
        fs::create_dir_all(&tr_dir).unwrap();
        fs::create_dir_all(&va_dir).unwrap();

        // 160 games * 16 kyokus (~160 decisions/game) ≈ 25,600 decisions -> >= 6 chunks of 4,096!
        const NUM_GAMES: usize = 160;
        let templates: Vec<String> = (0..7).map(|t| build_synth_game(t, 16)).collect();
        for g in 0..NUM_GAMES {
            fs::write(
                tr_dir.join(format!("2025010100gm-00a9-0000-{g:08x}.mjai.json")),
                &templates[g % templates.len()],
            )
            .unwrap();
        }
        // Include one corrupt file to exercise `games_skipped` accounting across Stage A/B.
        fs::write(tr_dir.join("2025010100gm-00a9-0000-ffffffff.mjai.json"), b"{bad json\n")
            .unwrap();
        fs::write(va_dir.join("2026010100gm-00a9-0000-00000001.mjai.json"), &templates[0])
            .unwrap();

        let root_c = CString::new(base.to_str().unwrap()).unwrap();
        let allow_c = CString::new("tenhou-houou-2025").unwrap();
        let val_c = CString::new("tenhou-houou-2026").unwrap();
        let mut summary = H3BcManifestSummary {
            train_count: 0,
            val_count: 0,
            total_files: 0,
            skipped_non_mjai: 0,
            dupes_dropped: 0,
        };
        // SAFETY: Valid CString and summary pointers for manifest creation.
        let manifest = unsafe {
            h3_bc_index_corpus_filtered(
                root_c.as_ptr(),
                42,
                0,
                ptr::null(),
                allow_c.as_ptr(),
                val_c.as_ptr(),
                1,
                &mut summary,
            )
        };
        assert!(!manifest.is_null(), "manifest build failed");
        assert_eq!(summary.train_count, NUM_GAMES + 1);

        #[derive(PartialEq, Debug)]
        struct StreamDigest {
            chunk_metas: Vec<(usize, usize, usize, usize, usize, usize)>,
            tok_hash: u64,
            act_hash: u64,
            off_hash: u64,
            leg_hash: u64,
            ch_hash: u64,
            st4_bits_hash: u64,
            b1_hash: u64,
            b2_hash: u64,
            b3_hash: u64,
            total_decisions: usize,
        }

        let fnv1a_bytes = |mut h: u64, bytes: &[u8]| -> u64 {
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01B3);
            }
            h
        };
        let mix_u16s = |mut h: u64, vals: &[u16]| -> u64 {
            let (quads, tail) = vals.as_chunks::<4>();
            for &[a, b, c, d] in quads {
                let w = u64::from(a)
                    | (u64::from(b) << 16)
                    | (u64::from(c) << 32)
                    | (u64::from(d) << 48);
                h ^= w;
                h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(27);
            }
            for &v in tail {
                h ^= u64::from(v);
                h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(13);
            }
            h
        };

        let drain_digest = |opts: H3BcV71StreamOpts| -> StreamDigest {
            const CAP_DEC: usize = 4096;
            const CAP_ACT: usize = CAP_DEC * 16;
            // SAFETY: Valid manifest and opts pointers.
            let st = unsafe { h3_bc_v71_stream_open(manifest, &opts) };
            // SAFETY: `h3_bc_last_error` returns a valid NUL-terminated thread-local C string.
            assert!(!st.is_null(), "open failed: {:?}", unsafe {
                CStr::from_ptr(h3_bc_last_error())
            });

            let mut toks_buf = vec![0u16; CAP_DEC * TOKEN_ELEMS_V71];
            let mut acts_buf = vec![0i8; CAP_ACT * ACTION_WIDTH];
            let mut offs_buf = vec![0u32; CAP_DEC];
            let mut leg_buf = vec![0u8; CAP_DEC];
            let mut ch_buf = vec![0u8; CAP_DEC];
            let mut st4_buf = vec![0.0f32; CAP_DEC * 4];
            let mut fr_buf = vec![0u8; CAP_DEC];
            let mut aw_buf = vec![0.0f32; CAP_DEC];
            let mut frc_buf = vec![0u8; CAP_DEC];
            let mut b1_buf = vec![0u8; CAP_DEC * TILE_FACES];
            let mut b2a_buf = vec![0u8; CAP_DEC * 3];
            let mut b2b_buf = vec![0u64; CAP_DEC * 3];
            let mut b3d_buf = vec![0.0f32; CAP_DEC];
            let mut b3o_buf = vec![0u8; CAP_DEC];

            let dst = H3BcV71ChunkDst {
                tokens_bf16: toks_buf.as_mut_ptr(),
                tokens_cap_u16: toks_buf.len(),
                actions_i8: acts_buf.as_mut_ptr(),
                actions_cap_i8: acts_buf.len(),
                offsets_u32: offs_buf.as_mut_ptr(),
                offsets_cap: offs_buf.len(),
                legal_u8: leg_buf.as_mut_ptr(),
                legal_cap: leg_buf.len(),
                chosen_u8: ch_buf.as_mut_ptr(),
                chosen_cap: ch_buf.len(),
                soft_target4_f32: st4_buf.as_mut_ptr(),
                soft_target4_cap: st4_buf.len(),
                final_rank_u8: fr_buf.as_mut_ptr(),
                final_rank_cap: fr_buf.len(),
                actor_weight_f32: aw_buf.as_mut_ptr(),
                actor_weight_cap: aw_buf.len(),
                forced_u8: frc_buf.as_mut_ptr(),
                forced_cap: frc_buf.len(),
                b1_owner_u8: b1_buf.as_mut_ptr(),
                b1_owner_cap: b1_buf.len(),
                b2a_tenpai_u8: b2a_buf.as_mut_ptr(),
                b2a_tenpai_cap: b2a_buf.len(),
                b2b_waits_u64: b2b_buf.as_mut_ptr(),
                b2b_waits_cap: b2b_buf.len(),
                b3_delta_f32: b3d_buf.as_mut_ptr(),
                b3_delta_cap: b3d_buf.len(),
                b3_outcome_u8: b3o_buf.as_mut_ptr(),
                b3_outcome_cap: b3o_buf.len(),
            };

            const FNV_INIT: u64 = 0xCBF2_9CE4_8422_2325;
            let mut chunk_metas = Vec::new();
            let mut tok_hash = FNV_INIT;
            let mut act_hash = FNV_INIT;
            let mut off_hash = FNV_INIT;
            let mut leg_hash = FNV_INIT;
            let mut ch_hash = FNV_INIT;
            let mut st4_bits_hash = FNV_INIT;
            let mut b1_hash = FNV_INIT;
            let mut b2_hash = FNV_INIT;
            let mut b3_hash = FNV_INIT;
            let mut total_decisions = 0usize;

            loop {
                let mut meta = H3BcChunkMeta {
                    decisions: 0,
                    action_rows: 0,
                    games_completed: 0,
                    games_skipped: 0,
                    next_game_cursor: 0,
                    next_decision_offset: 0,
                    max_readout_tokens: 0,
                };
                // SAFETY: Valid live stream, destination buffers, and meta pointer.
                let rc = unsafe { h3_bc_v71_stream_next(st, &dst, &mut meta) };
                if rc == 0 {
                    break;
                }
                assert_eq!(rc, 1, "stream_next failed");
                let n = meta.decisions;
                let a = meta.action_rows;
                total_decisions += n;
                chunk_metas.push((
                    n,
                    a,
                    meta.games_completed,
                    meta.games_skipped,
                    meta.next_game_cursor,
                    meta.next_decision_offset,
                ));
                tok_hash = mix_u16s(tok_hash, &toks_buf[..n * TOKEN_ELEMS_V71]);
                for &v in &acts_buf[..a * ACTION_WIDTH] {
                    act_hash = fnv1a_bytes(act_hash, &[v as u8]);
                }
                for &v in &offs_buf[..n] {
                    off_hash = fnv1a_bytes(off_hash, &v.to_le_bytes());
                }
                leg_hash = fnv1a_bytes(leg_hash, &leg_buf[..n]);
                ch_hash = fnv1a_bytes(ch_hash, &ch_buf[..n]);
                for &v in &st4_buf[..n * 4] {
                    st4_bits_hash = fnv1a_bytes(st4_bits_hash, &v.to_bits().to_le_bytes());
                }
                st4_bits_hash = fnv1a_bytes(st4_bits_hash, &fr_buf[..n]);
                for &v in &aw_buf[..n] {
                    st4_bits_hash = fnv1a_bytes(st4_bits_hash, &v.to_bits().to_le_bytes());
                }
                st4_bits_hash = fnv1a_bytes(st4_bits_hash, &frc_buf[..n]);
                b1_hash = fnv1a_bytes(b1_hash, &b1_buf[..n * TILE_FACES]);
                b2_hash = fnv1a_bytes(b2_hash, &b2a_buf[..n * 3]);
                for &v in &b2b_buf[..n * 3] {
                    b2_hash = fnv1a_bytes(b2_hash, &v.to_le_bytes());
                }
                for &v in &b3d_buf[..n] {
                    b3_hash = fnv1a_bytes(b3_hash, &v.to_bits().to_le_bytes());
                }
                b3_hash = fnv1a_bytes(b3_hash, &b3o_buf[..n]);
            }

            // SAFETY: `st` was created by `h3_bc_v71_stream_open`.
            unsafe { h3_bc_v71_stream_close(st) };

            StreamDigest {
                chunk_metas,
                tok_hash,
                act_hash,
                off_hash,
                leg_hash,
                ch_hash,
                st4_bits_hash,
                b1_hash,
                b2_hash,
                b3_hash,
                total_decisions,
            }
        };

        let opts_w1 = H3BcV71StreamOpts {
            use_val: 0,
            chunk_decisions: 4096,
            max_action_rows: 4096 * 16,
            num_workers: 1,
            start_game: 0,
            start_decision: 0,
            has_shuffle_seed: 1,
            shuffle_seed: 42,
            reservoir_decisions: 6000,
            augment_mode: 2,
            grp_lambda_mc: 0.2,
            assets_dir_or_null: ptr::null(),
            grp_weights_path_or_null: ptr::null(),
            player_weights_path_or_null: ptr::null(),
            actor_weight_min: 0.5,
            actor_weight_max: 2.0,
            critic_subsample_kyoku: 1,
        };
        let mut opts_w4 = opts_w1;
        opts_w4.num_workers = 4;

        let d_w1 = drain_digest(opts_w1);
        let d_w4 = drain_digest(opts_w4);

        assert!(
            d_w4.chunk_metas.len() >= 6,
            "expected >= 6 chunks to exercise chunk recycling, got {}",
            d_w4.chunk_metas.len()
        );
        assert_eq!(d_w1, d_w4, "num_workers=4 parallel pipeline must match num_workers=1 bit-for-bit");
        let total_games_completed: usize = d_w4.chunk_metas.iter().map(|m| m.2).sum();
        let total_games_skipped: usize = d_w4.chunk_metas.iter().map(|m| m.3).sum();
        assert_eq!(total_games_completed, NUM_GAMES);
        assert_eq!(total_games_skipped, 1);

        // Mid-game resume (`start_decision = 5`) must also match bit-for-bit across worker counts.
        let mut opts_resume_w1 = opts_w1;
        opts_resume_w1.start_game = 1;
        opts_resume_w1.start_decision = 5;
        let mut opts_resume_w4 = opts_resume_w1;
        opts_resume_w4.num_workers = 4;
        assert_eq!(
            drain_digest(opts_resume_w1),
            drain_digest(opts_resume_w4),
            "mid-game resume must stay bit-for-bit deterministic across worker counts"
        );

        // Early cancel + close while Stage A and Stage B are actively running (must never deadlock).
        // SAFETY: Valid manifest and opts pointers.
        unsafe {
            let st_early = h3_bc_v71_stream_open(manifest, &opts_w4);
            assert!(!st_early.is_null());
            h3_bc_v71_stream_cancel(st_early);
            h3_bc_v71_stream_close(st_early);
            h3_bc_manifest_free(manifest);
        }
        let _ = fs::remove_dir_all(&base);
    }
}
