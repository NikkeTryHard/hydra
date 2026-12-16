//! C ABI exports for the Hydra3 v7.1 2-stage decoupled BC stream pipeline
//! (parallel decoder -> rolling AoS reservoir -> recycled chunk gather) and `m <-> p` test hook.

use std::ffi::{c_char, c_int};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use crossbeam_channel::{Receiver, Sender, bounded};
use rayon::prelude::*;

use super::corpus::H3BcManifest;
use super::error::{clear_last_error, parse_opt_path, set_last_error};
use super::stream_v7::H3BcChunkMeta;
use crate::augment::{augment_decision_mp_swap, should_swap_seeded};
use crate::decompress::read_mjai_file;
use crate::grp_eb::{GrpModel, PlayerWeights, clamp_actor_weight, compute_game_soft_targets};
use crate::index::shuffle_strings;
use crate::mahjax_wire::{ACTION_WIDTH, TILE_FACES};
use crate::mahjax_wire_v71::TOKEN_ELEMS_V71;
use crate::replay_v71::replay_mjai_jsonl_v71;
use crate::reservoir::{
    EncodedV71Chunk, PreparedGameV71, PushGameSlice, ReservoirDecisionMeta, ReservoirV71,
};
use crate::rng::{SPLITMIX_GAMMA, SPLITMIX_MUL1, splitmix64_mix};
use crate::shanten_v71::shanten_table;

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
    assets_dir: Option<PathBuf>,
    grp: Option<Arc<GrpModel>>,
    player_weights: Option<Arc<PlayerWeights>>,
    grp_lambda_mc: f32,
    actor_weight_min: f32,
    actor_weight_max: f32,
    augment_mode: c_int,
    augment_seed: u64,
    critic_subsample_kyoku: bool,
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
            let chosen_slot = (splitmix64_mix(
                ctx.augment_seed
                    ^ (game_idx as u64).wrapping_mul(SPLITMIX_GAMMA)
                    ^ u64::from(k).wrapping_mul(SPLITMIX_MUL1),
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
            let tok_arr: &mut [u16; TOKEN_ELEMS_V71] = tok_slice.try_into().map_err(|_| ())?;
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
        set_last_error(format!(
            "invalid augment_mode {} (expected 0, 1, or 2)",
            o.augment_mode
        ));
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

    // SAFETY: Caller passes null or valid NUL-terminated UTF-8 paths in `opts`.
    let assets_dir = match unsafe { parse_opt_path(o.assets_dir_or_null, "assets_dir") } {
        Ok(v) => v,
        Err(e) => {
            set_last_error(e);
            return ptr::null_mut();
        }
    };
    // SAFETY: Caller passes null or valid NUL-terminated UTF-8 paths in `opts`.
    let grp_path = match unsafe { parse_opt_path(o.grp_weights_path_or_null, "grp_weights_path") } {
        Ok(v) => v,
        Err(e) => {
            set_last_error(e);
            return ptr::null_mut();
        }
    };
    // SAFETY: Caller passes null or valid NUL-terminated UTF-8 paths in `opts`.
    let eb_path =
        match unsafe { parse_opt_path(o.player_weights_path_or_null, "player_weights_path") } {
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
    let gather_pool = match rayon::ThreadPoolBuilder::new()
        .num_threads(gather_threads)
        .build()
    {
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
                    SPLITMIX_GAMMA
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
            for (dst_part, src_part) in dst_tok
                .chunks_mut(chunk_elems)
                .zip(src_tok.chunks(chunk_elems))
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
    let Some(act_len) = legal_count.checked_mul(ACTION_WIDTH) else {
        set_last_error("legal_count * ACTION_WIDTH overflow".to_owned());
        return -1;
    };
    // SAFETY: Caller guarantees valid non-overlapping mutable regions of the documented sizes.
    unsafe {
        let tok_arr = &mut *tokens_bf16.cast::<[u16; TOKEN_ELEMS_V71]>();
        let act_slice = if legal_count > 0 {
            std::slice::from_raw_parts_mut(actions_i8, act_len)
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
