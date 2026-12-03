//! PyO3 entry points for multi-core deduplicated MJAI corpus streaming into pinned RAM.

mod decompress;
mod index;
mod mahjax_wire;
mod replay;

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use crossbeam_channel::{Receiver, bounded};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;

use self::decompress::{decompress_mjai_bytes, read_mjai_file};
use self::index::{build_manifest, load_manifest, save_manifest, shuffle_strings};
use self::mahjax_wire::{ACTION_WIDTH, TOKEN_ELEMS};
use self::replay::{EncodedGame, replay_mjai_jsonl};

struct EncodedChunk {
    tokens_bf16: Vec<u16>,
    actions_i32: Vec<i32>,
    offsets: Vec<i64>,
    legal: Vec<i64>,
    chosen_index: Vec<i64>,
    targets: Vec<f32>,
    forced: Vec<u8>,
    max_readout_tokens: u8,
    games_consumed: usize,
    games_skipped: usize,
    next_game_cursor: usize,
    next_decision_offset: usize,
}

type IndexResult = (Vec<String>, Vec<String>, usize, usize, usize);
type ReplayResult<'py> = (
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Vec<u16>,
    Vec<u16>,
    Vec<u8>,
    Vec<f32>,
    [i32; 4],
    [i32; 4],
);
type ChunkMeta = (usize, usize, usize, usize, usize, usize, u8);

/// Build (or load) a deduplicated, shuffled game manifest with disjoint train/val splits.
#[pyfunction]
#[pyo3(signature = (root_dir, seed, val_games, manifest_path=None))]
pub(crate) fn index_mjai_corpus(
    py: Python<'_>,
    root_dir: &str,
    seed: u64,
    val_games: usize,
    manifest_path: Option<&str>,
) -> PyResult<IndexResult> {
    let root = root_dir.to_owned();
    let mpath = manifest_path.map(str::to_owned);
    let manifest = py
        .detach(move || -> Result<index::CorpusManifest, String> {
            if let Some(ref mp) = mpath {
                let p = Path::new(mp);
                if p.is_file() {
                    let mut loaded = load_manifest(p)?;
                    loaded.resplit(val_games);
                    return Ok(loaded);
                }
            }
            let built = build_manifest(Path::new(&root), seed, val_games)?;
            if let Some(ref mp) = mpath {
                save_manifest(Path::new(mp), &built)?;
            }
            Ok(built)
        })
        .map_err(PyValueError::new_err)?;
    Ok((
        manifest.train_paths,
        manifest.val_paths,
        manifest.total_files,
        manifest.skipped_non_mjai,
        manifest.dupes_dropped,
    ))
}

/// Replay raw (or compressed) MJAI bytes into MahJax-wire tensors for testing and parity checks.
#[pyfunction]
pub(crate) fn replay_mjai_bytes<'py>(
    py: Python<'py>,
    raw: &[u8],
) -> PyResult<ReplayResult<'py>> {
    let raw_owned = raw.to_vec();
    let game: EncodedGame = py
        .detach(move || {
            let decompressed = decompress_mjai_bytes(&raw_owned)?;
            replay_mjai_jsonl(&decompressed)
        })
        .map_err(PyValueError::new_err)?;

    let tok_bytes = unsafe {
        // SAFETY: `tokens_bf16` is a valid aligned contiguous `Vec<u16>`; reinterpreting as
        // read-only little-endian bytes for immediate copy into PyBytes is valid.
        std::slice::from_raw_parts(
            game.tokens_bf16.as_ptr().cast::<u8>(),
            game.tokens_bf16.len() * std::mem::size_of::<u16>(),
        )
    };
    let act_bytes = unsafe {
        // SAFETY: `actions_i32` is a valid aligned contiguous `Vec<i32>`; reinterpreting as
        // read-only little-endian bytes for immediate copy into PyBytes is valid.
        std::slice::from_raw_parts(
            game.actions_i32.as_ptr().cast::<u8>(),
            game.actions_i32.len() * std::mem::size_of::<i32>(),
        )
    };
    let ranks_i32 = [
        i32::from(game.ranks[0]),
        i32::from(game.ranks[1]),
        i32::from(game.ranks[2]),
        i32::from(game.ranks[3]),
    ];
    Ok((
        PyBytes::new(py, tok_bytes),
        PyBytes::new(py, act_bytes),
        game.legal,
        game.chosen_index,
        game.seats,
        game.targets,
        game.scores,
        ranks_i32,
    ))
}

/// Multi-core background MJAI -> MahJax-wire chunk producer with bounded double-buffering.
#[pyclass]
pub(crate) struct MjaiStream {
    rx: Receiver<Result<EncodedChunk, String>>,
    stop: Arc<AtomicBool>,
    handle: Mutex<Option<JoinHandle<()>>>,
}

#[pymethods]
impl MjaiStream {
    #[new]
    #[pyo3(signature = (paths, chunk_decisions, max_action_rows, num_workers=0, start_game=0, shuffle_seed=None, start_decision=0))]
    fn new(
        mut paths: Vec<String>,
        chunk_decisions: usize,
        max_action_rows: usize,
        num_workers: usize,
        start_game: usize,
        shuffle_seed: Option<u64>,
        start_decision: usize,
    ) -> PyResult<Self> {
        if chunk_decisions == 0 || max_action_rows == 0 {
            return Err(PyValueError::new_err(
                "chunk_decisions and max_action_rows must be positive",
            ));
        }
        if let Some(seed) = shuffle_seed {
            shuffle_strings(&mut paths, seed);
        }
        let workers = if num_workers > 0 {
            num_workers
        } else {
            let cpus = thread::available_parallelism().map_or(4, |n| n.get());
            cpus.saturating_sub(2).clamp(1, 16)
        };
        let (tx, rx) = bounded::<Result<EncodedChunk, String>>(2);
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);

        let handle = thread::Builder::new()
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
                let mut actions_i32: Vec<i32> = Vec::with_capacity(max_action_rows * ACTION_WIDTH);
                let mut offsets: Vec<i64> = Vec::with_capacity(chunk_decisions);
                let mut legal: Vec<i64> = Vec::with_capacity(chunk_decisions);
                let mut chosen_index: Vec<i64> = Vec::with_capacity(chunk_decisions);
                let mut targets: Vec<f32> = Vec::with_capacity(chunk_decisions);
                let mut forced: Vec<u8> = Vec::with_capacity(chunk_decisions);
                let mut max_readout_tokens = 0u8;
                let mut games_consumed = 0usize;
                let mut games_skipped = 0usize;

                let flush = |tokens_bf16: &mut Vec<u16>,
                             actions_i32: &mut Vec<i32>,
                             offsets: &mut Vec<i64>,
                             legal: &mut Vec<i64>,
                             chosen_index: &mut Vec<i64>,
                             targets: &mut Vec<f32>,
                             forced: &mut Vec<u8>,
                             max_readout_tokens: &mut u8,
                             games_consumed: &mut usize,
                             games_skipped: &mut usize,
                             next_cursor: usize,
                             next_decision_offset: usize|
                 -> bool {
                    if legal.is_empty() {
                        return true;
                    }
                    let chunk = EncodedChunk {
                        tokens_bf16: std::mem::replace(
                            tokens_bf16,
                            Vec::with_capacity(chunk_decisions * TOKEN_ELEMS),
                        ),
                        actions_i32: std::mem::replace(
                            actions_i32,
                            Vec::with_capacity(max_action_rows * ACTION_WIDTH),
                        ),
                        offsets: std::mem::replace(offsets, Vec::with_capacity(chunk_decisions)),
                        legal: std::mem::replace(legal, Vec::with_capacity(chunk_decisions)),
                        chosen_index: std::mem::replace(
                            chosen_index,
                            Vec::with_capacity(chunk_decisions),
                        ),
                        targets: std::mem::replace(targets, Vec::with_capacity(chunk_decisions)),
                        forced: std::mem::replace(forced, Vec::with_capacity(chunk_decisions)),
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

                        // Pack exact `chunk_decisions` across game boundaries so steady-state
                        // chunks never leave eager remainder tails on GPU.
                        while dec_off < n_dec {
                            if stop_bg.load(Ordering::Relaxed) {
                                return;
                            }
                            let cur_dec = legal.len();
                            let cur_act = actions_i32.len() / ACTION_WIDTH;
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
                                    // Single decision exceeds `max_action_rows`; skip malformed game.
                                    games_skipped += 1;
                                    break;
                                }
                                if !flush(
                                    &mut tokens_bf16,
                                    &mut actions_i32,
                                    &mut offsets,
                                    &mut legal,
                                    &mut chosen_index,
                                    &mut targets,
                                    &mut forced,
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

                            let mut row_off = cur_act as i64;
                            tokens_bf16.extend_from_slice(
                                &game.tokens_bf16
                                    [dec_off * TOKEN_ELEMS..(dec_off + take_dec) * TOKEN_ELEMS],
                            );
                            actions_i32.extend_from_slice(
                                &game.actions_i32
                                    [act_off * ACTION_WIDTH..(act_off + take_act) * ACTION_WIDTH],
                            );
                            // A game-wide maximum remains a safe bound when this chunk contains
                            // only part of that game, including after a mid-game resume.
                            max_readout_tokens = max_readout_tokens.max(game.max_readout_tokens);
                            for i in dec_off..dec_off + take_dec {
                                let l = i64::from(game.legal[i]);
                                offsets.push(row_off);
                                row_off += l;
                                legal.push(l);
                                chosen_index.push(i64::from(game.chosen_index[i]));
                                targets.push(game.targets[i]);
                                forced.push(u8::from(l == 1));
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

                            if legal.len() == chunk_decisions
                                && !flush(
                                    &mut tokens_bf16,
                                    &mut actions_i32,
                                    &mut offsets,
                                    &mut legal,
                                    &mut chosen_index,
                                    &mut targets,
                                    &mut forced,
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
                        &mut actions_i32,
                        &mut offsets,
                        &mut legal,
                        &mut chosen_index,
                        &mut targets,
                        &mut forced,
                        &mut max_readout_tokens,
                        &mut games_consumed,
                        &mut games_skipped,
                        cursor,
                        0,
                    );
                }
            })
            .map_err(|e| PyValueError::new_err(format!("spawn producer failed: {e}")))?;

        Ok(Self {
            rx,
            stop,
            handle: Mutex::new(Some(handle)),
        })
    }

    /// Copy the next ready chunk straight into caller-owned pinned host buffers.
    ///
    /// Returns ``None`` at end of stream, or
    /// ``(decisions, action_rows, games_completed, games_skipped, next_game_cursor,
    /// next_decision_offset, max_readout_tokens)``. The last field bounds final token demand
    /// for every decision, independent of the minibatch shuffle.
    #[allow(clippy::too_many_arguments)]
    fn next_into(
        &self,
        py: Python<'_>,
        tokens_buf: PyBuffer<u8>,
        actions_buf: PyBuffer<u8>,
        offsets_buf: PyBuffer<u8>,
        legal_buf: PyBuffer<u8>,
        chosen_buf: PyBuffer<u8>,
        targets_buf: PyBuffer<u8>,
        forced_buf: PyBuffer<u8>,
    ) -> PyResult<Option<ChunkMeta>> {
        for (name, buf) in [
            ("tokens", &tokens_buf),
            ("actions", &actions_buf),
            ("offsets", &offsets_buf),
            ("legal", &legal_buf),
            ("chosen", &chosen_buf),
            ("targets", &targets_buf),
            ("forced", &forced_buf),
        ] {
            if buf.readonly() || !buf.is_c_contiguous() {
                return Err(PyValueError::new_err(format!(
                    "{name} buffer must be writable and C-contiguous"
                )));
            }
        }
        let dsts = [
            (tokens_buf.buf_ptr() as usize, tokens_buf.len_bytes()),
            (actions_buf.buf_ptr() as usize, actions_buf.len_bytes()),
            (offsets_buf.buf_ptr() as usize, offsets_buf.len_bytes()),
            (legal_buf.buf_ptr() as usize, legal_buf.len_bytes()),
            (chosen_buf.buf_ptr() as usize, chosen_buf.len_bytes()),
            (targets_buf.buf_ptr() as usize, targets_buf.len_bytes()),
            (forced_buf.buf_ptr() as usize, forced_buf.len_bytes()),
        ];

        let rx = self.rx.clone();
        let res = py.detach(move || -> Result<Option<ChunkMeta>, String> {
            let Ok(chunk_res) = rx.recv() else {
                return Ok(None);
            };
            let chunk = chunk_res?;
            let n_dec = chunk.legal.len();
            let n_act = chunk.actions_i32.len() / ACTION_WIDTH;

            let copy_typed = |src_ptr: *const u8, nbytes: usize, dst_addr: usize, dst_cap: usize, label: &str| -> Result<(), String> {
                if nbytes > dst_cap {
                    return Err(format!("{label} buffer too small: need {nbytes}, have {dst_cap}"));
                }
                if nbytes > 0 {
                    // SAFETY: Python holds writable C-contiguous pinned buffers across the `detach`
                    // scope and we verified `nbytes <= dst_cap`; source Vecs do not alias Python buffers.
                    unsafe {
                        std::ptr::copy_nonoverlapping(src_ptr, dst_addr as *mut u8, nbytes);
                    }
                }
                Ok(())
            };

            copy_typed(
                chunk.tokens_bf16.as_ptr().cast::<u8>(),
                chunk.tokens_bf16.len() * std::mem::size_of::<u16>(),
                dsts[0].0,
                dsts[0].1,
                "tokens",
            )?;
            copy_typed(
                chunk.actions_i32.as_ptr().cast::<u8>(),
                chunk.actions_i32.len() * std::mem::size_of::<i32>(),
                dsts[1].0,
                dsts[1].1,
                "actions",
            )?;
            copy_typed(
                chunk.offsets.as_ptr().cast::<u8>(),
                chunk.offsets.len() * std::mem::size_of::<i64>(),
                dsts[2].0,
                dsts[2].1,
                "offsets",
            )?;
            copy_typed(
                chunk.legal.as_ptr().cast::<u8>(),
                chunk.legal.len() * std::mem::size_of::<i64>(),
                dsts[3].0,
                dsts[3].1,
                "legal",
            )?;
            copy_typed(
                chunk.chosen_index.as_ptr().cast::<u8>(),
                chunk.chosen_index.len() * std::mem::size_of::<i64>(),
                dsts[4].0,
                dsts[4].1,
                "chosen",
            )?;
            copy_typed(
                chunk.targets.as_ptr().cast::<u8>(),
                chunk.targets.len() * std::mem::size_of::<f32>(),
                dsts[5].0,
                dsts[5].1,
                "targets",
            )?;
            copy_typed(
                chunk.forced.as_ptr(),
                chunk.forced.len(),
                dsts[6].0,
                dsts[6].1,
                "forced",
            )?;

            Ok(Some((
                n_dec,
                n_act,
                chunk.games_consumed,
                chunk.games_skipped,
                chunk.next_game_cursor,
                chunk.next_decision_offset,
                chunk.max_readout_tokens,
            )))
        });

        res.map_err(PyValueError::new_err)
    }

    fn close(&self, py: Python<'_>) {
        self.stop.store(true, Ordering::Relaxed);
        py.detach(|| {
            while self.rx.try_recv().is_ok() {}
            if let Ok(mut guard) = self.handle.lock()
                && let Some(handle) = guard.take()
            {
                let _ = handle.join();
            }
            while self.rx.try_recv().is_ok() {}
        });
    }
}

impl Drop for MjaiStream {
    fn drop(&mut self) {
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
