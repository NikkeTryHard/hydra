use std::ffi::c_int;
use std::ptr;
use std::sync::Arc;

use super::types::{
    H3BcReplayV72Result, H3BcV72ChunkDst, H3BcV72StreamOpts, MAX_PAR_GROUPS,
    V72_NEXT_PAR_COPY_MIN_DECS,
};
use super::worker::{H3BcV72Stream, PendingV72Chunk, V72PipelineArgs, spawn_v72_stream};
use crate::decompress::decompress_mjai_bytes;
use crate::ffi::corpus::H3BcManifest;
use crate::ffi::error::{clear_last_error, free_leaked, leak_vec, parse_opt_path, set_last_error};
use crate::ffi::stream_v7::H3BcChunkMeta;
use crate::grp_eb::PlayerWeights;
use crate::index::shuffle_strings;
use crate::replay_v72::replay_mjai_jsonl_v72;

/// Opens a multi-core Hydra3 v7.2 raw omniscient BC stream with optional rolling cross-game
/// reservoir shuffle, Empirical-Bayes player weights, and 1-turn-per-kyoku critic subsampling.
///
/// # Safety
/// `manifest` must be a valid non-null pointer from `h3_bc_index_corpus*`, and `opts` must be a
/// valid non-null pointer to `H3BcV72StreamOpts` whose non-null `player_weights_path_or_null` is
/// a valid NUL-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_bc_v72_stream_open(
    manifest: *const H3BcManifest,
    opts: *const H3BcV72StreamOpts,
) -> *mut H3BcV72Stream {
    clear_last_error();
    if manifest.is_null() || opts.is_null() {
        set_last_error("manifest and opts must not be null".to_owned());
        return ptr::null_mut();
    }
    // SAFETY: Caller passed valid pointers to `H3BcManifest` and `H3BcV72StreamOpts`.
    let (m, o) = unsafe { (&*manifest, &*opts) };

    if o.chunk_decisions == 0 {
        set_last_error("chunk_decisions must be positive".to_owned());
        return ptr::null_mut();
    }
    if !(0..=2).contains(&o.augment_mode) {
        set_last_error(format!(
            "invalid augment_mode {} (expected 0, 1, or 2)",
            o.augment_mode
        ));
        return ptr::null_mut();
    }
    if !o.actor_weight_min.is_finite() || !o.actor_weight_max.is_finite() {
        set_last_error("actor_weight_min and actor_weight_max must be finite".to_owned());
        return ptr::null_mut();
    }
    let (actor_weight_min, actor_weight_max) =
        if o.actor_weight_min == 0.0 && o.actor_weight_max == 0.0 {
            (0.5f32, 2.0f32)
        } else {
            if o.actor_weight_min < 0.0
                || o.actor_weight_max <= 0.0
                || o.actor_weight_min > o.actor_weight_max
            {
                set_last_error(format!(
                    "invalid actor_weight bounds [{}, {}]",
                    o.actor_weight_min, o.actor_weight_max
                ));
                return ptr::null_mut();
            }
            (o.actor_weight_min, o.actor_weight_max)
        };

    // SAFETY: Caller passes null or a valid NUL-terminated UTF-8 path in `opts`.
    let eb_path =
        match unsafe { parse_opt_path(o.player_weights_path_or_null, "player_weights_path") } {
            Ok(v) => v,
            Err(e) => {
                set_last_error(e);
                return ptr::null_mut();
            }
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
    let start_game = o.start_game;
    let start_decision = o.start_decision;
    let has_shuffle_seed = o.has_shuffle_seed != 0;
    let shuffle_seed = o.shuffle_seed;
    let use_reservoir = !use_val && o.reservoir_decisions > 0;
    let reservoir_cap = o.reservoir_decisions.max(chunk_decisions);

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
        let cpus = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
        cpus.saturating_sub(2).clamp(1, 32)
    };

    let args = V72PipelineArgs {
        paths,
        player_weights,
        actor_weight_min,
        actor_weight_max,
        start_game,
        start_decision,
        chunk_decisions,
        use_reservoir,
        reservoir_cap,
        has_shuffle_seed,
        shuffle_seed,
        workers,
        critic_subsample_kyoku: (o.critic_subsample_kyoku != 0) && !use_val,
        augment_mode: if use_val { 0 } else { o.augment_mode },
    };

    match spawn_v72_stream(args) {
        Ok(stream) => Box::into_raw(stream),
        Err(e) => {
            set_last_error(e);
            ptr::null_mut()
        }
    }
}

/// Receives the next slice of Hydra3 v7.2 raw omniscient decisions into caller-owned memory.
///
/// If `dst.decisions_cap` is smaller than the buffered producer chunk, remaining decisions stay
/// in stream carryover for subsequent calls without dropping data.
/// Returns `1` on slice filled, `0` on clean EOF, `-1` on error (see `h3_bc_last_error`).
///
/// # Safety
/// `stream` must be a live handle from `h3_bc_v72_stream_open`. `dst` must point to a valid
/// `H3BcV72ChunkDst` whose `decisions` pointer is writable for `decisions_cap` elements.
/// `meta_out` must point to valid writable `H3BcChunkMeta`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_bc_v72_stream_next(
    stream: *mut H3BcV72Stream,
    dst: *const H3BcV72ChunkDst,
    meta_out: *mut H3BcChunkMeta,
) -> c_int {
    clear_last_error();
    if stream.is_null() || dst.is_null() || meta_out.is_null() {
        set_last_error("stream, dst, and meta_out must not be null".to_owned());
        return -1;
    }
    // SAFETY: Caller passed valid pointers.
    let (s, d) = unsafe { (&*stream, &*dst) };

    let mut state_guard = match s.state.lock() {
        Ok(g) => g,
        Err(_) => {
            set_last_error("v7.2 stream state mutex poisoned".to_owned());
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
        inner.carryover = Some(PendingV72Chunk {
            chunk,
            dec_cursor: 0,
        });
    }

    let Some(pending) = inner.carryover.as_mut() else {
        return 0;
    };

    let d0 = pending.dec_cursor;
    let rem_dec = pending.chunk.decisions.len() - d0;
    let take_dec = rem_dec.min(d.decisions_cap);
    if take_dec == 0 {
        set_last_error(format!(
            "destination buffer too small for next decision (decisions_cap={})",
            d.decisions_cap
        ));
        return -1;
    }
    if d.decisions.is_null() {
        set_last_error("dst.decisions must not be null".to_owned());
        return -1;
    }

    let src_slice = &pending.chunk.decisions[d0..d0 + take_dec];
    if take_dec >= V72_NEXT_PAR_COPY_MIN_DECS && s.gather_pool.current_num_threads() > 1 {
        // SAFETY: `d.decisions` is verified non-null, writable for `take_dec` items, and
        // non-overlapping with `pending.chunk.decisions`.
        let dst_slice = unsafe { std::slice::from_raw_parts_mut(d.decisions, take_dec) };
        let groups = s.gather_pool.current_num_threads().min(MAX_PAR_GROUPS);
        let step = take_dec.div_ceil(groups);
        s.gather_pool.scope(|scope| {
            for (dst_part, src_part) in dst_slice.chunks_mut(step).zip(src_slice.chunks(step)) {
                scope.spawn(move |_| dst_part.copy_from_slice(src_part));
            }
        });
    } else {
        // SAFETY: Non-null, non-overlapping destination with `take_dec <= d.decisions_cap`.
        unsafe {
            ptr::copy_nonoverlapping(src_slice.as_ptr(), d.decisions, take_dec);
        }
    }

    pending.dec_cursor += take_dec;
    let finished = pending.dec_cursor == pending.chunk.decisions.len();
    let (games_completed, games_skipped, next_game_cursor, next_decision_offset) = if finished {
        (
            pending.chunk.games_consumed,
            pending.chunk.games_skipped,
            pending.chunk.next_game_cursor,
            pending.chunk.next_decision_offset,
        )
    } else {
        (
            0,
            0,
            pending.chunk.next_game_cursor,
            pending.chunk.next_decision_offset,
        )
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
            action_rows: 0,
            games_completed,
            games_skipped,
            next_game_cursor,
            next_decision_offset,
            max_readout_tokens: 39,
        };
    }
    1
}

/// Signals background v7.2 stream workers to stop producing further chunks.
///
/// # Safety
/// `stream` must be null or a live pointer returned by `h3_bc_v72_stream_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_bc_v72_stream_cancel(stream: *mut H3BcV72Stream) {
    if !stream.is_null() {
        // SAFETY: Valid `H3BcV72Stream` pointer.
        unsafe {
            (*stream)
                .stop
                .store(true, std::sync::atomic::Ordering::Release);
        }
    }
}

/// Stops workers, joins producer threads, releases reservoir memory, and frees the stream.
///
/// # Safety
/// `stream` must be null or a live pointer returned by `h3_bc_v72_stream_open` not yet closed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_bc_v72_stream_close(stream: *mut H3BcV72Stream) {
    if !stream.is_null() {
        // SAFETY: `stream` was allocated by `h3_bc_v72_stream_open`.
        unsafe {
            let s = Box::from_raw(stream);
            s.shutdown();
        }
    }
}

/// Replays a single raw or compressed (`.gz`/`.zst`) MJAI JSONL payload into raw omniscient
/// Hydra3 v7.2 decisions. Returns `0` on success, `-1` on error (see `h3_bc_last_error`).
///
/// # Safety
/// `mjai_bytes` must point to `mjai_len` readable bytes. `out` must point to valid writable
/// memory for `H3BcReplayV72Result`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_bc_replay_v72_bytes(
    mjai_bytes: *const u8,
    mjai_len: usize,
    out: *mut H3BcReplayV72Result,
) -> c_int {
    clear_last_error();
    if mjai_bytes.is_null() || out.is_null() {
        set_last_error("mjai_bytes and out must not be null".to_owned());
        return -1;
    }
    // SAFETY: Caller provided readable slice `[mjai_bytes, mjai_bytes + mjai_len)`.
    let slice = unsafe { std::slice::from_raw_parts(mjai_bytes, mjai_len) };
    let game = match decompress_mjai_bytes(slice).and_then(|d| replay_mjai_jsonl_v72(&d)) {
        Ok(g) => g,
        Err(e) => {
            set_last_error(e);
            return -1;
        }
    };
    let decisions_len = game.decisions.len();
    let res = H3BcReplayV72Result {
        decisions: leak_vec(game.decisions),
        decisions_len,
        scores: game.scores,
        ranks: game.ranks,
    };
    // SAFETY: Caller passed a valid writable pointer to `H3BcReplayV72Result`.
    unsafe {
        *out = res;
    }
    0
}

/// Frees decision buffers allocated by [`h3_bc_replay_v72_bytes`].
///
/// # Safety
/// `r` must be null or point to a live `H3BcReplayV72Result` from `h3_bc_replay_v72_bytes` whose
/// buffer has not yet been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_bc_replay_v72_free(r: *mut H3BcReplayV72Result) {
    if r.is_null() {
        return;
    }
    // SAFETY: Buffer was allocated by `h3_bc_replay_v72_bytes`.
    unsafe {
        let res = &mut *r;
        free_leaked(res.decisions, res.decisions_len);
        *res = H3BcReplayV72Result {
            decisions: ptr::null_mut(),
            decisions_len: 0,
            scores: [0; 4],
            ranks: [0; 4],
        };
    }
}
