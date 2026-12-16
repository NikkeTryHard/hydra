//! C ABI legacy v7 BC streaming producer exports (`[39, 48]` BF16 tokens, 87 actions).

use std::ffi::c_int;
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use crossbeam_channel::{Receiver, bounded};
use rayon::prelude::*;

use super::corpus::H3BcManifest;
use super::error::{clear_last_error, pack_actions_i32_to_i8, set_last_error};
use crate::decompress::read_mjai_file;
use crate::index::shuffle_strings;
use crate::mahjax_wire::{ACTION_WIDTH, TOKEN_ELEMS};
use crate::replay::{EncodedGame, replay_mjai_jsonl};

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

struct V7StreamState {
    rx: Receiver<Result<EncodedChunk, String>>,
    pending: Option<EncodedChunk>,
}

pub struct H3BcStream {
    state: Mutex<Option<V7StreamState>>,
    stop: Arc<AtomicBool>,
    handle: Mutex<Option<JoinHandle<()>>>,
}

impl H3BcStream {
    fn shutdown(&self) {
        self.stop.store(true, Ordering::Release);
        // Drop `rx` first so the producer unblocks immediately if parked inside `tx.send(...)`.
        if let Ok(mut guard) = self.state.lock() {
            *guard = None;
        }
        if let Ok(mut guard) = self.handle.lock()
            && let Some(handle) = guard.take()
        {
            let _ = handle.join();
        }
    }
}

impl Drop for H3BcStream {
    fn drop(&mut self) {
        self.shutdown();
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

            while cursor < paths.len() && !stop_bg.load(Ordering::Acquire) {
                let end = (cursor + batch_games).min(paths.len());
                let slice = &paths[cursor..end];
                let decoded: Vec<Result<EncodedGame, ()>> = pool.install(|| {
                    slice
                        .par_iter()
                        .map(|p| {
                            if stop_bg.load(Ordering::Relaxed) {
                                return Err(());
                            }
                            let raw = read_mjai_file(Path::new(p)).map_err(|_| ())?;
                            replay_mjai_jsonl(&raw).map_err(|_| ())
                        })
                        .collect()
                });
                if stop_bg.load(Ordering::Acquire) {
                    return;
                }

                for (offset_in_batch, res) in decoded.into_iter().enumerate() {
                    if stop_bg.load(Ordering::Acquire) {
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
                        if stop_bg.load(Ordering::Acquire) {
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

            if !stop_bg.load(Ordering::Acquire) {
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
            state: Mutex::new(Some(V7StreamState { rx, pending: None })),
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

    let mut state_guard = match s.state.lock() {
        Ok(g) => g,
        Err(_) => {
            set_last_error("v7 stream state mutex poisoned".to_owned());
            return -1;
        }
    };
    let Some(inner) = state_guard.as_mut() else {
        return 0;
    };

    if inner.pending.is_none() {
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
        inner.pending = Some(chunk);
    }

    let validate_dst =
        |src_elems: usize, dst_ptr: *const u8, dst_cap: usize, label: &str| -> Result<(), String> {
            if src_elems > dst_cap {
                return Err(format!(
                    "{label} buffer too small: need {src_elems} elems, have {dst_cap}"
                ));
            }
            if src_elems > 0 && dst_ptr.is_null() {
                return Err(format!("{label} buffer pointer is null"));
            }
            Ok(())
        };

    // Pre-validate all 7 destination capacities and pointers before mutating any destination
    // buffer or consuming `inner.pending`, so a caller error never drops a popped chunk.
    let Some(chunk_ref) = inner.pending.as_ref() else {
        return 0;
    };
    let valid_res = (|| -> Result<(), String> {
        validate_dst(
            chunk_ref.tokens_bf16.len(),
            d.tokens_bf16.cast::<u8>(),
            d.tokens_cap_u16,
            "tokens_bf16",
        )?;
        validate_dst(
            chunk_ref.actions_i8.len(),
            d.actions_i8.cast::<u8>(),
            d.actions_cap_i8,
            "actions_i8",
        )?;
        validate_dst(
            chunk_ref.offsets_u32.len(),
            d.offsets_u32.cast::<u8>(),
            d.offsets_cap,
            "offsets_u32",
        )?;
        validate_dst(
            chunk_ref.legal_u8.len(),
            d.legal_u8,
            d.legal_cap,
            "legal_u8",
        )?;
        validate_dst(
            chunk_ref.chosen_u8.len(),
            d.chosen_u8,
            d.chosen_cap,
            "chosen_u8",
        )?;
        validate_dst(
            chunk_ref.targets_f32.len(),
            d.targets_f32.cast::<u8>(),
            d.targets_cap,
            "targets_f32",
        )?;
        validate_dst(
            chunk_ref.forced_u8.len(),
            d.forced_u8,
            d.forced_cap,
            "forced_u8",
        )?;
        Ok(())
    })();

    if let Err(e) = valid_res {
        set_last_error(e);
        return -1;
    }

    let Some(chunk) = inner.pending.take() else {
        return 0;
    };
    let n_dec = chunk.legal_u8.len();
    let n_act = chunk.actions_i8.len() / ACTION_WIDTH;

    let copy_validated =
        |src_ptr: *const u8, src_elems: usize, elem_size: usize, dst_ptr: *mut u8| {
            if src_elems > 0 {
                // SAFETY: Validated non-null, non-overlapping destination with verified capacity.
                unsafe {
                    ptr::copy_nonoverlapping(src_ptr, dst_ptr, src_elems * elem_size);
                }
            }
        };

    copy_validated(
        chunk.tokens_bf16.as_ptr().cast::<u8>(),
        chunk.tokens_bf16.len(),
        size_of::<u16>(),
        d.tokens_bf16.cast::<u8>(),
    );
    copy_validated(
        chunk.actions_i8.as_ptr().cast::<u8>(),
        chunk.actions_i8.len(),
        size_of::<i8>(),
        d.actions_i8.cast::<u8>(),
    );
    copy_validated(
        chunk.offsets_u32.as_ptr().cast::<u8>(),
        chunk.offsets_u32.len(),
        size_of::<u32>(),
        d.offsets_u32.cast::<u8>(),
    );
    copy_validated(chunk.legal_u8.as_ptr(), chunk.legal_u8.len(), 1, d.legal_u8);
    copy_validated(
        chunk.chosen_u8.as_ptr(),
        chunk.chosen_u8.len(),
        1,
        d.chosen_u8,
    );
    copy_validated(
        chunk.targets_f32.as_ptr().cast::<u8>(),
        chunk.targets_f32.len(),
        size_of::<f32>(),
        d.targets_f32.cast::<u8>(),
    );
    copy_validated(
        chunk.forced_u8.as_ptr(),
        chunk.forced_u8.len(),
        1,
        d.forced_u8,
    );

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
            (*stream).stop.store(true, Ordering::Release);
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

#[cfg(test)]
mod tests {
    use std::ffi::CString;
    use std::fs;
    use std::path::PathBuf;

    use super::*;
    use crate::ffi::corpus::{H3BcManifestSummary, h3_bc_index_corpus, h3_bc_manifest_free};

    fn sample_v7_mjai() -> &'static str {
        concat!(
            r#"{"type":"start_game","names":["A","B","C","D"]}"#,
            "\n",
            r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"1m","tehais":[["2m","3m","4m","5mr","6m","7m","2p","3p","4p","5s","6s","7s","E"],["1m","1m","P","P","P","P","1s","2s","3s","7s","8s","9s","S"],["1m","1m","1p","2p","3p","4p","5p","6p","7p","8p","9p","W","N"],["2m","3m","4m","7m","8m","9m","1s","2s","3s","7p","8p","9p","C"]]}"#,
            "\n",
            r#"{"type":"tsumo","actor":0,"pai":"1m"}"#,
            "\n",
            r#"{"type":"dahai","actor":0,"pai":"E","tsumogiri":false}"#,
            "\n",
            r#"{"type":"tsumo","actor":1,"pai":"1s"}"#,
            "\n",
            r#"{"type":"dahai","actor":1,"pai":"S","tsumogiri":false}"#,
            "\n",
            r#"{"type":"tsumo","actor":2,"pai":"W"}"#,
            "\n",
            r#"{"type":"dahai","actor":2,"pai":"W","tsumogiri":true}"#,
            "\n",
            r#"{"type":"end_kyoku"}"#,
            "\n",
            r#"{"type":"end_game"}"#,
            "\n",
        )
    }

    fn make_temp_corpus(tag: &str, count: usize) -> (PathBuf, *mut H3BcManifest) {
        let base = std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."))
            .join("tmp")
            .join(format!("hydra3_v7_stream_unit_{tag}"));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let body = sample_v7_mjai();
        for i in 0..count {
            let p = base.join(format!("game_{i:04}.mjai.json"));
            fs::write(&p, body).unwrap();
        }
        let root_c = CString::new(base.to_str().unwrap()).unwrap();
        let mut summary = H3BcManifestSummary {
            train_count: 0,
            val_count: 0,
            total_files: 0,
            skipped_non_mjai: 0,
            dupes_dropped: 0,
        };
        // SAFETY: Valid CString and writable summary pointer.
        let m = unsafe { h3_bc_index_corpus(root_c.as_ptr(), 42, 0, ptr::null(), &mut summary) };
        assert!(!m.is_null());
        assert_eq!(summary.train_count, count);
        (base, m)
    }

    #[test]
    fn v7_stream_short_dst_does_not_mutate_or_drop_chunk() {
        let (dir, m) = make_temp_corpus("short_dst", 2);
        // SAFETY: `m` is a valid manifest handle.
        let st = unsafe { h3_bc_stream_open(m, 0, 16, 512, 1, 0, 0, 0, 0) };
        assert!(!st.is_null());

        let mut tokens = vec![0xBEEFu16; 16 * TOKEN_ELEMS];
        let mut actions = vec![0x5Au8 as i8; 512 * ACTION_WIDTH];
        let mut offsets = vec![0xDEAD_BEEFu32; 16];
        let mut legal = vec![0x77u8; 16];
        let mut chosen = vec![0x66u8; 16];
        let mut targets = vec![-123.0f32; 16];
        let mut forced = vec![0x55u8; 16];

        let bad_dst = H3BcChunkDst {
            tokens_bf16: tokens.as_mut_ptr(),
            tokens_cap_u16: tokens.len(),
            actions_i8: actions.as_mut_ptr(),
            actions_cap_i8: actions.len(),
            offsets_u32: offsets.as_mut_ptr(),
            offsets_cap: offsets.len(),
            legal_u8: legal.as_mut_ptr(),
            legal_cap: legal.len(),
            chosen_u8: chosen.as_mut_ptr(),
            chosen_cap: 0, // intentionally short buffer #5
            targets_f32: targets.as_mut_ptr(),
            targets_cap: targets.len(),
            forced_u8: forced.as_mut_ptr(),
            forced_cap: forced.len(),
        };
        let mut meta = H3BcChunkMeta {
            decisions: 0,
            action_rows: 0,
            games_completed: 0,
            games_skipped: 0,
            next_game_cursor: 0,
            next_decision_offset: 0,
            max_readout_tokens: 0,
        };
        // SAFETY: All destination buffers and meta pointer are valid for declared capacities.
        let rc_bad = unsafe { h3_bc_stream_next(st, &bad_dst, &mut meta) };
        assert_eq!(rc_bad, -1);
        // Earlier buffers must be completely untouched.
        assert!(tokens.iter().all(|&x| x == 0xBEEF));
        assert!(actions.iter().all(|&x| x == 0x5Au8 as i8));
        assert!(offsets.iter().all(|&x| x == 0xDEAD_BEEF));
        assert!(legal.iter().all(|&x| x == 0x77));

        let good_dst = H3BcChunkDst {
            chosen_cap: chosen.len(),
            ..bad_dst
        };
        // Retrying with sufficient capacities must deliver the retained chunk without dropping it.
        // SAFETY: All destination buffers and meta pointer are valid for declared capacities.
        let rc_ok = unsafe { h3_bc_stream_next(st, &good_dst, &mut meta) };
        assert_eq!(rc_ok, 1);
        assert!(meta.decisions >= 6);
        assert_eq!(meta.games_completed, 2);

        // SAFETY: `st` and `m` are live handles.
        unsafe {
            h3_bc_stream_close(st);
            h3_bc_manifest_free(m);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v7_stream_rapid_cancel_and_close_never_deadlocks() {
        let (dir, m) = make_temp_corpus("rapid_close", 16);
        for _ in 0..8 {
            // SAFETY: `m` is a valid manifest handle.
            let st = unsafe { h3_bc_stream_open(m, 0, 2, 64, 2, 0, 0, 0, 0) };
            assert!(!st.is_null());
            // Give the producer a chance to fill `bounded(2)` and park in `tx.send(...)`.
            thread::yield_now();
            // SAFETY: `st` is a live handle.
            unsafe {
                h3_bc_stream_cancel(st);
                h3_bc_stream_close(st);
            }
        }
        // SAFETY: `m` is a live handle.
        unsafe {
            h3_bc_manifest_free(m);
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
