use std::ffi::c_int;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use crossbeam_channel::{Receiver, Sender, bounded};
use rayon::ThreadPoolBuilder;
use rayon::iter::{IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator};

use super::encode::{V72DecodeContext, decode_and_prepare_v72_game};
use super::types::{EncodedV72Chunk, PushSliceV72, ReservoirV72};
use crate::grp_eb::PlayerWeights;
use crate::replay_v72::H3BcV72RawDecision;
use crate::rng::SPLITMIX_GAMMA;

pub(super) struct PendingV72Chunk {
    pub(super) chunk: EncodedV72Chunk,
    pub(super) dec_cursor: usize,
}

pub(super) struct V72StreamState {
    pub(super) rx: Receiver<Result<EncodedV72Chunk, String>>,
    pub(super) carryover: Option<PendingV72Chunk>,
}

struct DecodedBatchV72 {
    start_game_idx: usize,
    games: Vec<Result<Vec<H3BcV72RawDecision>, ()>>,
}

pub struct H3BcV72Stream {
    pub(super) state: Mutex<Option<V72StreamState>>,
    pub(super) recycle_tx: Mutex<Option<Sender<EncodedV72Chunk>>>,
    pub(super) gather_pool: Arc<rayon::ThreadPool>,
    pub(super) stop: Arc<AtomicBool>,
    reservoir_handle: Mutex<Option<JoinHandle<()>>>,
    decoder_handle: Mutex<Option<JoinHandle<()>>>,
}

impl H3BcV72Stream {
    pub(super) fn shutdown(&self) {
        self.stop.store(true, Ordering::Release);
        if let Ok(mut guard) = self.state.lock() {
            *guard = None;
        }
        if let Ok(mut guard) = self.recycle_tx.lock() {
            *guard = None;
        }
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

impl Drop for H3BcV72Stream {
    fn drop(&mut self) {
        self.shutdown();
    }
}

pub(super) struct V72PipelineArgs {
    pub(super) paths: Vec<String>,
    pub(super) player_weights: Option<Arc<PlayerWeights>>,
    pub(super) actor_weight_min: f32,
    pub(super) actor_weight_max: f32,
    pub(super) start_game: usize,
    pub(super) start_decision: usize,
    pub(super) chunk_decisions: usize,
    pub(super) use_reservoir: bool,
    pub(super) reservoir_cap: usize,
    pub(super) has_shuffle_seed: bool,
    pub(super) shuffle_seed: u64,
    pub(super) workers: usize,
    pub(super) critic_subsample_kyoku: bool,
    pub(super) augment_mode: c_int,
}

pub(super) fn spawn_v72_stream(args: V72PipelineArgs) -> Result<Box<H3BcV72Stream>, String> {
    let V72PipelineArgs {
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
        critic_subsample_kyoku,
        augment_mode,
    } = args;

    let decode_ctx = V72DecodeContext {
        player_weights,
        actor_weight_min,
        actor_weight_max,
        subsample_seed: if has_shuffle_seed {
            shuffle_seed ^ 0x6A09_E667_F3BC_C908
        } else {
            0x6A09_E667_F3BC_C908
        },
        critic_subsample_kyoku,
        augment_mode,
        augment_seed: shuffle_seed,
    };

    let decode_pool = ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .map_err(|e| format!("v7.2 decode rayon pool init failed: {e}"))?;
    let gather_threads = workers.clamp(1, 8);
    let gather_pool = ThreadPoolBuilder::new()
        .num_threads(gather_threads)
        .build()
        .map(Arc::new)
        .map_err(|e| format!("v7.2 gather rayon pool init failed: {e}"))?;

    let (tx, rx) = bounded::<Result<EncodedV72Chunk, String>>(4);
    let (recycle_tx, recycle_rx) = bounded::<EncodedV72Chunk>(6);
    let (batch_tx, batch_rx) = bounded::<DecodedBatchV72>(3);
    let stop = Arc::new(AtomicBool::new(false));
    let stop_dec = Arc::clone(&stop);
    let stop_res = Arc::clone(&stop);
    let gather_pool_res = Arc::clone(&gather_pool);

    let paths_len = paths.len();
    let batch_games = (workers * 4).clamp(64, 256);

    let dec_spawn = thread::Builder::new()
        .name("hydra3-v72-decoder".to_owned())
        .spawn(move || {
            let mut cursor = start_game.min(paths.len());
            while cursor < paths.len() && !stop_dec.load(Ordering::Acquire) {
                let end = (cursor + batch_games).min(paths.len());
                let slice = &paths[cursor..end];
                let games: Vec<Result<Vec<H3BcV72RawDecision>, ()>> = decode_pool.install(|| {
                    slice
                        .par_iter()
                        .enumerate()
                        .map(|(off, p)| {
                            if stop_dec.load(Ordering::Relaxed) {
                                return Err(());
                            }
                            decode_and_prepare_v72_game(p, cursor + off, &decode_ctx)
                        })
                        .collect()
                });
                if stop_dec.load(Ordering::Acquire) {
                    return;
                }
                if batch_tx
                    .send(DecodedBatchV72 {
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
        Err(e) => return Err(format!("spawn v7.2 decoder failed: {e}")),
    };

    let res_spawn = thread::Builder::new()
        .name("hydra3-v72-reservoir".to_owned())
        .spawn(move || {
            let mut last_cursor = start_game.min(paths_len);
            let mut pending_start_decision = start_decision;
            let mut games_consumed = 0usize;
            let mut games_skipped = 0usize;

            let acquire_chunk = |r_rx: &Receiver<EncodedV72Chunk>| -> EncodedV72Chunk {
                if let Ok(mut recycled) = r_rx.try_recv() {
                    recycled.clear_reuse();
                    recycled
                } else {
                    EncodedV72Chunk::with_capacity(chunk_decisions)
                }
            };

            if use_reservoir {
                let res_seed = if has_shuffle_seed {
                    shuffle_seed ^ 0x517C_C1B7_2722_0A95
                } else {
                    SPLITMIX_GAMMA
                };
                let mut reservoir = ReservoirV72::new(reservoir_cap, res_seed);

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
                        let mut push_slices: Vec<PushSliceV72<'_>> = Vec::new();
                        let mut pending_decs = 0usize;
                        let mut pop_game_cursor = batch.start_game_idx + idx;

                        while idx < batch_len {
                            let game_idx = batch.start_game_idx + idx;
                            let game_cursor_after = game_idx + 1;
                            idx += 1;

                            let Ok(game_decs) = &batch.games[idx - 1] else {
                                if pending_start_decision > 0 {
                                    let _ = tx.send(Err(format!(
                                        "cannot resume at game {game_idx} decision {pending_start_decision}: game failed to decode"
                                    )));
                                    return;
                                }
                                games_skipped += 1;
                                continue;
                            };
                            let n_dec = game_decs.len();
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

                            push_slices.push(PushSliceV72 {
                                decisions: &game_decs[dec_start..],
                            });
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
                            reservoir.pop_chunk_into(
                                &mut chunk,
                                chunk_decisions,
                                games_consumed,
                                games_skipped,
                                pop_game_cursor,
                                Some(&gather_pool_res),
                            );
                            games_consumed = 0;
                            games_skipped = 0;
                            if stop_res.load(Ordering::Acquire) || tx.send(Ok(chunk)).is_err() {
                                return;
                            }
                        }
                    }
                    last_cursor = batch.start_game_idx + batch_len;
                }

                while !reservoir.is_empty() && !stop_res.load(Ordering::Acquire) {
                    let mut chunk = acquire_chunk(&recycle_rx);
                    reservoir.pop_chunk_into(
                        &mut chunk,
                        chunk_decisions,
                        games_consumed,
                        games_skipped,
                        last_cursor,
                        Some(&gather_pool_res),
                    );
                    games_consumed = 0;
                    games_skipped = 0;
                    if stop_res.load(Ordering::Acquire) || tx.send(Ok(chunk)).is_err() {
                        return;
                    }
                }
            } else {
                let mut cur_chunk = acquire_chunk(&recycle_rx);
                let flush_seq = |chunk: &mut EncodedV72Chunk,
                                 games_consumed: &mut usize,
                                 games_skipped: &mut usize,
                                 next_cur: usize,
                                 next_dec_off: usize|
                 -> bool {
                    if chunk.decisions.is_empty() {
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
                        let Ok(game_decs) = res else {
                            if pending_start_decision > 0 {
                                let _ = tx.send(Err(format!(
                                    "cannot resume at game {game_idx} decision {pending_start_decision}: game failed to decode"
                                )));
                                return;
                            }
                            games_skipped += 1;
                            continue;
                        };
                        let n_dec = game_decs.len();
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
                            let room = chunk_decisions - cur_chunk.decisions.len();
                            let take = room.min(n_dec - dec_off);
                            cur_chunk
                                .decisions
                                .extend_from_slice(&game_decs[dec_off..dec_off + take]);
                            dec_off += take;

                            let completed = dec_off == n_dec;
                            if completed {
                                games_consumed += 1;
                            }
                            if cur_chunk.decisions.len() == chunk_decisions {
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
        Ok(reservoir_handle) => Ok(Box::new(H3BcV72Stream {
            state: Mutex::new(Some(V72StreamState {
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
            stop.store(true, Ordering::Release);
            let _ = decoder_handle.join();
            Err(format!("spawn v7.2 reservoir failed: {e}"))
        }
    }
}
