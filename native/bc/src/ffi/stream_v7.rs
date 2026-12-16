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
