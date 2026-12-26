//! C ABI exports for the Hydra3 v7.2 raw omniscient BC streamer (parallel MJAI replay ->
//! rolling hugepage-advised cross-game reservoir -> recycled chunk copy) and byte replay hook.

use std::ffi::{c_char, c_int};
use std::mem::MaybeUninit;
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use crossbeam_channel::{Receiver, Sender, bounded};
use rayon::prelude::*;

use super::corpus::H3BcManifest;
use super::error::{clear_last_error, free_leaked, leak_vec, parse_opt_path, set_last_error};
use super::stream_v7::H3BcChunkMeta;
use crate::augment::{
    S3GuardMode, permute_raw_decision_s3_inplace, pick_s3_perm_seeded, raw_decision_s3_guard_mode,
};
use crate::decompress::{decompress_mjai_bytes, read_mjai_file};
use crate::grp_eb::{PlayerWeights, clamp_actor_weight};
use crate::index::shuffle_strings;
use crate::replay_v72::{H3BcV72RawDecision, replay_mjai_jsonl_v72};
use crate::rng::{SPLITMIX_GAMMA, SPLITMIX_MUL1, SplitMix64, splitmix64_mix};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct H3BcV72StreamOpts {
    pub use_val: c_int,
    pub chunk_decisions: usize,
    pub num_workers: usize,
    pub start_game: usize,
    pub start_decision: usize,
    pub has_shuffle_seed: c_int,
    pub shuffle_seed: u64,
    pub reservoir_decisions: usize,
    pub player_weights_path_or_null: *const c_char,
    pub actor_weight_min: f32,
    pub actor_weight_max: f32,
    pub critic_subsample_kyoku: c_int,
    pub augment_mode: c_int,
}

#[repr(C)]
pub struct H3BcV72ChunkDst {
    pub decisions: *mut H3BcV72RawDecision,
    pub decisions_cap: usize,
}

#[repr(C)]
pub struct H3BcReplayV72Result {
    pub decisions: *mut H3BcV72RawDecision,
    pub decisions_len: usize,
    pub scores: [i32; 4],
    pub ranks: [u8; 4],
}

#[cfg(target_os = "linux")]
const HUGEPAGE_MIN_BYTES: usize = 16 * 1024 * 1024;

#[cfg(target_os = "linux")]
const MADV_HUGEPAGE: c_int = 14;

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn madvise(addr: *mut core::ffi::c_void, length: usize, advice: c_int) -> c_int;
}

/// Best-effort transparent huge-page hint for large contiguous allocations (`>= 16 MiB`).
///
/// # Safety
/// When `ptr_val` is non-null, `[ptr_val, ptr_val + cap_elems)` must lie within a live heap
/// allocation owned or borrowed for the duration of this call.
#[inline]
unsafe fn advise_hugepage_slice<T>(ptr_val: *mut T, cap_elems: usize) {
    #[cfg(target_os = "linux")]
    {
        const PAGE_ALIGN: usize = 64 * 1024;
        let bytes = cap_elems.saturating_mul(size_of::<T>());
        if ptr_val.is_null() || bytes < HUGEPAGE_MIN_BYTES {
            return;
        }
        let base = ptr_val as usize;
        let Some(end) = base.checked_add(bytes) else {
            return;
        };
        let aligned_start = (base.saturating_add(PAGE_ALIGN - 1)) & !(PAGE_ALIGN - 1);
        if aligned_start >= end {
            return;
        }
        let aligned_len = end - aligned_start;
        // SAFETY: Caller guarantees `[base, end)` is a live allocation and `[aligned_start, end)`
        // is a page-aligned subrange inside it.
        unsafe {
            let _ = madvise(
                ptr_val.with_addr(aligned_start).cast::<core::ffi::c_void>(),
                aligned_len,
                MADV_HUGEPAGE,
            );
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptr_val, cap_elems);
    }
}

const PAR_THRESHOLD: usize = 2048;
const MAX_PAR_GROUPS: usize = 8;
const V72_NEXT_PAR_COPY_MIN_DECS: usize = 4096;

struct EncodedV72Chunk {
    decisions: Vec<H3BcV72RawDecision>,
    games_consumed: usize,
    games_skipped: usize,
    next_game_cursor: usize,
    next_decision_offset: usize,
}

impl EncodedV72Chunk {
    fn with_capacity(cap: usize) -> Self {
        let mut decisions = Vec::with_capacity(cap);
        // SAFETY: `decisions` owns a live heap allocation of `decisions.capacity()` items.
        unsafe {
            advise_hugepage_slice(decisions.as_mut_ptr(), decisions.capacity());
        }
        Self {
            decisions,
            games_consumed: 0,
            games_skipped: 0,
            next_game_cursor: 0,
            next_decision_offset: 0,
        }
    }

    fn clear_reuse(&mut self) {
        self.decisions.clear();
        self.games_consumed = 0;
        self.games_skipped = 0;
        self.next_game_cursor = 0;
        self.next_decision_offset = 0;
    }
}

#[derive(Clone, Copy)]
struct PushSliceV72<'a> {
    decisions: &'a [H3BcV72RawDecision],
}

#[derive(Clone, Copy)]
struct PushItemV72 {
    slice_idx: u32,
    dec_idx: u32,
    slot_u32: u32,
}

#[derive(Clone, Copy)]
struct SyncRawDecPtr(*mut H3BcV72RawDecision);

// SAFETY: Used strictly during Phase 2 scatter where every `PushItemV72` targets a strictly
// unique `slot_u32 < new_slots_len <= slots.capacity()` with no `&self.slots` slice alive.
unsafe impl Send for SyncRawDecPtr {}
// SAFETY: See `Send` invariant above.
unsafe impl Sync for SyncRawDecPtr {}

struct ReservoirV72 {
    capacity: usize,
    slots: Vec<H3BcV72RawDecision>,
    active: Vec<u32>,
    free: Vec<u32>,
    rng: SplitMix64,
    picked_slots: Vec<u32>,
    push_items: Vec<PushItemV72>,
    advised_ptr: usize,
    advised_cap: usize,
}

impl ReservoirV72 {
    fn new(capacity: usize, seed: u64) -> Self {
        let cap = capacity.max(1);
        let init_slots = cap.min(16_384);
        let mut this = Self {
            capacity: cap,
            slots: Vec::with_capacity(init_slots),
            active: Vec::with_capacity(init_slots),
            free: Vec::with_capacity(init_slots),
            rng: SplitMix64::new(seed),
            picked_slots: Vec::new(),
            push_items: Vec::new(),
            advised_ptr: 0,
            advised_cap: 0,
        };
        this.maybe_advise_hugepage();
        this
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    fn len(&self) -> usize {
        self.active.len()
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.active.is_empty()
    }

    fn maybe_advise_hugepage(&mut self) {
        let ptr_val = self.slots.as_mut_ptr();
        let cap = self.slots.capacity();
        let addr = ptr_val as usize;
        if addr != self.advised_ptr || cap != self.advised_cap {
            // SAFETY: `self.slots` owns a live heap allocation of `cap` elements.
            unsafe {
                advise_hugepage_slice(ptr_val, cap);
            }
            self.advised_ptr = addr;
            self.advised_cap = cap;
        }
    }

    fn ensure_slot_capacity(&mut self, need_new: usize) {
        let needed = self
            .slots
            .len()
            .checked_add(need_new)
            .expect("v7.2 reservoir slot count overflow");
        if needed <= self.slots.capacity() {
            return;
        }
        let doubled = self.slots.capacity().saturating_mul(2).max(needed);
        let cap_headroom = self.capacity.saturating_add(4096);
        let target_cap = if needed <= cap_headroom {
            doubled.min(cap_headroom).max(needed)
        } else {
            doubled
        };
        self.slots.reserve_exact(target_cap - self.slots.len());
        self.maybe_advise_hugepage();
    }

    fn push_batch(&mut self, slices: &[PushSliceV72<'_>], pool: Option<&rayon::ThreadPool>) {
        let total_decs: usize = slices.iter().map(|s| s.decisions.len()).sum();
        if total_decs == 0 {
            return;
        }
        let from_free = self.free.len().min(total_decs);
        let need_new = total_decs - from_free;
        let old_slots_len = self.slots.len();
        let new_slots_len = old_slots_len
            .checked_add(need_new)
            .expect("v7.2 reservoir slot overflow");
        assert!(
            new_slots_len <= u32::MAX as usize,
            "v7.2 reservoir exceeded u32::MAX slots"
        );
        if need_new > 0 {
            self.ensure_slot_capacity(need_new);
        }
        self.active.reserve(total_decs);
        self.push_items.clear();
        self.push_items.reserve(total_decs);

        let mut next_new_slot = old_slots_len as u32;
        for (si, sl) in slices.iter().enumerate() {
            for d in 0..sl.decisions.len() {
                let slot_u32 = if let Some(s) = self.free.pop() {
                    s
                } else {
                    let s = next_new_slot;
                    next_new_slot += 1;
                    s
                };
                self.push_items.push(PushItemV72 {
                    slice_idx: si as u32,
                    dec_idx: d as u32,
                    slot_u32,
                });
            }
        }
        debug_assert_eq!(next_new_slot as usize, new_slots_len);

        let slots_ptr = SyncRawDecPtr(self.slots.as_mut_ptr());
        let items: &[PushItemV72] = &self.push_items;
        let scatter_slice = |sub: &[PushItemV72]| {
            let base = slots_ptr;
            for (idx, item) in sub.iter().enumerate() {
                let _ = idx;
                #[cfg(target_arch = "x86_64")]
                if idx + 2 < sub.len() {
                    let pf_slot = sub[idx + 2].slot_u32 as usize;
                    // SAFETY: `pf_slot < new_slots_len <= slots.capacity()`.
                    unsafe {
                        let p = base.0.add(pf_slot).cast::<i8>();
                        core::arch::x86_64::_mm_prefetch(p, core::arch::x86_64::_MM_HINT_T0);
                    }
                }
                let src = &slices[item.slice_idx as usize].decisions[item.dec_idx as usize];
                // SAFETY: Every `item.slot_u32` is unique and `< new_slots_len <= slots.capacity()`.
                unsafe {
                    ptr::copy_nonoverlapping(src, base.0.add(item.slot_u32 as usize), 1);
                }
            }
        };

        if total_decs >= PAR_THRESHOLD
            && let Some(tp) = pool
            && tp.current_num_threads() > 1
        {
            let groups = tp.current_num_threads().min(MAX_PAR_GROUPS);
            let chunk_len = total_decs.div_ceil(groups);
            tp.scope(|scope| {
                for sub in items.chunks(chunk_len) {
                    scope.spawn(move |_| scatter_slice(sub));
                }
            });
        } else {
            scatter_slice(items);
        }

        // SAFETY: Phase 2 initialized every newly assigned slot in `old_slots_len..new_slots_len`.
        unsafe {
            self.slots.set_len(new_slots_len);
        }
        self.active
            .extend(self.push_items.iter().map(|it| it.slot_u32));
    }

    fn pop_chunk_into(
        &mut self,
        dst: &mut EncodedV72Chunk,
        chunk_decisions: usize,
        games_consumed: usize,
        games_skipped: usize,
        next_game_cursor: usize,
        pool: Option<&rayon::ThreadPool>,
    ) {
        let take_cap = chunk_decisions.min(self.active.len());
        self.picked_slots.clear();
        self.picked_slots.reserve(take_cap);

        for _ in 0..take_cap {
            let pos = self.rng.gen_range(self.active.len());
            let slot_u32 = self.active.swap_remove(pos);
            self.picked_slots.push(slot_u32);
        }

        let n_dec = self.picked_slots.len();
        if n_dec == 0 {
            dst.clear_reuse();
            dst.games_consumed = games_consumed;
            dst.games_skipped = games_skipped;
            dst.next_game_cursor = next_game_cursor;
            dst.next_decision_offset = 0;
            return;
        }

        dst.decisions.clear();
        if dst.decisions.capacity() < n_dec {
            dst.decisions.reserve_exact(n_dec);
            // SAFETY: `dst.decisions` owns a live heap allocation of `capacity()` elements.
            unsafe {
                advise_hugepage_slice(dst.decisions.as_mut_ptr(), dst.decisions.capacity());
            }
        }

        {
            let slots: &[H3BcV72RawDecision] = &self.slots;
            let picked: &[u32] = &self.picked_slots;
            let rem_out = &mut dst.decisions.spare_capacity_mut()[..n_dec];

            let gather_slice = |sub_picked: &[u32], out: &mut [MaybeUninit<H3BcV72RawDecision>]| {
                for (i, (&slot_u32, dst_slot)) in sub_picked.iter().zip(out.iter_mut()).enumerate()
                {
                    let _ = i;
                    #[cfg(target_arch = "x86_64")]
                    if i + 2 < sub_picked.len() {
                        let pf_slot = sub_picked[i + 2] as usize;
                        // SAFETY: `pf_slot < slots.len()`.
                        unsafe {
                            let p = slots.as_ptr().add(pf_slot).cast::<i8>();
                            core::arch::x86_64::_mm_prefetch(p, core::arch::x86_64::_MM_HINT_T0);
                        }
                    }
                    // SAFETY: `slot_u32 < slots.len()` and `dst_slot` is exclusively writable.
                    unsafe {
                        ptr::copy_nonoverlapping(
                            slots.as_ptr().add(slot_u32 as usize),
                            dst_slot.as_mut_ptr(),
                            1,
                        );
                    }
                }
            };

            if n_dec >= PAR_THRESHOLD
                && let Some(tp) = pool
                && tp.current_num_threads() > 1
            {
                let groups = tp.current_num_threads().min(MAX_PAR_GROUPS);
                let step = n_dec.div_ceil(groups);
                tp.scope(|scope| {
                    for (sub_p, sub_out) in picked.chunks(step).zip(rem_out.chunks_mut(step)) {
                        scope.spawn(move |_| gather_slice(sub_p, sub_out));
                    }
                });
            } else {
                gather_slice(picked, rem_out);
            }
        }

        // SAFETY: Every element in `0..n_dec` was initialized above.
        unsafe {
            dst.decisions.set_len(n_dec);
        }
        dst.games_consumed = games_consumed;
        dst.games_skipped = games_skipped;
        dst.next_game_cursor = next_game_cursor;
        dst.next_decision_offset = 0;

        self.free.extend_from_slice(&self.picked_slots);
    }
}

struct PendingV72Chunk {
    chunk: EncodedV72Chunk,
    dec_cursor: usize,
}

struct V72StreamState {
    rx: Receiver<Result<EncodedV72Chunk, String>>,
    carryover: Option<PendingV72Chunk>,
}

struct DecodedBatchV72 {
    start_game_idx: usize,
    games: Vec<Result<Vec<H3BcV72RawDecision>, ()>>,
}

pub struct H3BcV72Stream {
    state: Mutex<Option<V72StreamState>>,
    recycle_tx: Mutex<Option<Sender<EncodedV72Chunk>>>,
    gather_pool: Arc<rayon::ThreadPool>,
    stop: Arc<AtomicBool>,
    reservoir_handle: Mutex<Option<JoinHandle<()>>>,
    decoder_handle: Mutex<Option<JoinHandle<()>>>,
}

impl H3BcV72Stream {
    fn shutdown(&self) {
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

struct V72DecodeContext {
    player_weights: Option<Arc<PlayerWeights>>,
    actor_weight_min: f32,
    actor_weight_max: f32,
    subsample_seed: u64,
    critic_subsample_kyoku: bool,
    augment_mode: c_int,
    augment_seed: u64,
}

fn decode_and_prepare_v72_game(
    path: &str,
    game_idx: usize,
    ctx: &V72DecodeContext,
) -> Result<Vec<H3BcV72RawDecision>, ()> {
    let raw = read_mjai_file(Path::new(path)).map_err(|_| ())?;
    let mut game = replay_mjai_jsonl_v72(&raw).map_err(|_| ())?;
    let n_dec = game.decisions.len();
    if n_dec == 0 {
        return Err(());
    }
    if ctx.augment_mode != 0 {
        for (dec_idx, dec) in game.decisions.iter_mut().enumerate() {
            let mode = match ctx.augment_mode {
                1 => S3GuardMode::MpOnly,
                _ => raw_decision_s3_guard_mode(dec),
            };
            let perm_id = pick_s3_perm_seeded(ctx.augment_seed, game_idx, dec_idx, mode);
            permute_raw_decision_s3_inplace(dec, perm_id);
        }
    }
    let seat_weights: [f32; 4] = std::array::from_fn(|s| {
        ctx.player_weights.as_ref().map_or_else(
            || clamp_actor_weight(1.0, ctx.actor_weight_min, ctx.actor_weight_max),
            |pw| pw.weight_for(&game.names[s], ctx.actor_weight_min, ctx.actor_weight_max),
        )
    });
    for dec in &mut game.decisions {
        let seat = usize::from(dec.r#pub.seat).min(3);
        dec.actor_weight = seat_weights[seat];
    }

    if ctx.critic_subsample_kyoku {
        let mut by_kyoku: Vec<(u16, usize)> = Vec::with_capacity(n_dec);
        for (d, (&k, dec)) in game
            .kyoku_idx
            .iter()
            .zip(game.decisions.iter_mut())
            .enumerate()
        {
            dec.critic_keep = 0;
            if dec.forced == 0 {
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
                ctx.subsample_seed
                    ^ (game_idx as u64).wrapping_mul(SPLITMIX_GAMMA)
                    ^ u64::from(k).wrapping_mul(SPLITMIX_MUL1),
            ) as usize)
                % cnt;
            game.decisions[by_kyoku[start + chosen_slot].1].critic_keep = 1;
            start = end;
        }
    }

    Ok(game.decisions)
}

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
        let cpus = thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
        cpus.saturating_sub(2).clamp(1, 32)
    };

    let decode_ctx = V72DecodeContext {
        player_weights,
        actor_weight_min,
        actor_weight_max,
        subsample_seed: if has_shuffle_seed {
            shuffle_seed ^ 0x6A09_E667_F3BC_C908
        } else {
            0x6A09_E667_F3BC_C908
        },
        critic_subsample_kyoku: (o.critic_subsample_kyoku != 0) && !use_val,
        augment_mode: if use_val { 0 } else { o.augment_mode },
        augment_seed: shuffle_seed,
    };

    let decode_pool = match rayon::ThreadPoolBuilder::new().num_threads(workers).build() {
        Ok(p) => p,
        Err(e) => {
            set_last_error(format!("v7.2 decode rayon pool init failed: {e}"));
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
            set_last_error(format!("v7.2 gather rayon pool init failed: {e}"));
            return ptr::null_mut();
        }
    };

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
        Err(e) => {
            set_last_error(format!("spawn v7.2 decoder failed: {e}"));
            return ptr::null_mut();
        }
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
        Ok(reservoir_handle) => Box::into_raw(Box::new(H3BcV72Stream {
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
            set_last_error(format!("spawn v7.2 reservoir failed: {e}"));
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
            (*stream).stop.store(true, Ordering::Release);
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

#[cfg(test)]
mod tests {
    use std::ffi::{CStr, CString};
    use std::fs;
    use std::path::{Path, PathBuf};

    use super::*;
    use crate::ffi::corpus::{H3BcManifestSummary, h3_bc_index_corpus, h3_bc_manifest_free};
    use crate::ffi::error::h3_bc_last_error;
    use crate::mahjax_wire::{ACTION_RIICHI, TILE_FACES, TILE_WITH_RED, tile37_face};
    use crate::mahjax_wire_v71::ACTION_COUNT_V71;

    fn sample_two_kyoku_mjai(scores_k2: [i32; 4], names: [&str; 4]) -> String {
        format!(
            concat!(
                r#"{{"type":"start_game","names":["{}","{}","{}","{}"]}}"#,
                "\n",
                r#"{{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"N","tehais":[["2m","3m","4m","5mr","6m","7m","2p","3p","4p","5s","6s","7s","E"],["1m","1m","P","P","P","P","1s","2s","3s","7s","8s","9s","S"],["8m","9m","1p","2p","3p","4p","5p","6p","7p","8p","9p","W","F"],["2m","3m","4m","7m","8m","9m","1s","2s","3s","7p","8p","9p","C"]]}}"#,
                "\n",
                r#"{{"type":"tsumo","actor":0,"pai":"1m"}}"#,
                "\n",
                r#"{{"type":"reach","actor":0}}"#,
                "\n",
                r#"{{"type":"dahai","actor":0,"pai":"1m","tsumogiri":true}}"#,
                "\n",
                r#"{{"type":"reach_accepted","actor":0}}"#,
                "\n",
                r#"{{"type":"pon","actor":1,"target":0,"pai":"1m","consumed":["1m","1m"]}}"#,
                "\n",
                r#"{{"type":"dahai","actor":1,"pai":"S","tsumogiri":false}}"#,
                "\n",
                r#"{{"type":"tsumo","actor":2,"pai":"W"}}"#,
                "\n",
                r#"{{"type":"dahai","actor":2,"pai":"W","tsumogiri":true}}"#,
                "\n",
                r#"{{"type":"tsumo","actor":3,"pai":"C"}}"#,
                "\n",
                r#"{{"type":"dahai","actor":3,"pai":"C","tsumogiri":true}}"#,
                "\n",
                r#"{{"type":"tsumo","actor":0,"pai":"9p"}}"#,
                "\n",
                r#"{{"type":"dahai","actor":0,"pai":"9p","tsumogiri":true}}"#,
                "\n",
                r#"{{"type":"tsumo","actor":1,"pai":"E"}}"#,
                "\n",
                r#"{{"type":"dahai","actor":1,"pai":"E","tsumogiri":true}}"#,
                "\n",
                r#"{{"type":"hora","actor":0,"target":1,"pai":"E","deltas":[8000,-8000,0,0]}}"#,
                "\n",
                r#"{{"type":"end_kyoku"}}"#,
                "\n",
                r#"{{"type":"start_kyoku","bakaze":"E","kyoku":2,"honba":0,"kyoutaku":0,"oya":1,"scores":[{},{},{},{}],"dora_marker":"2p","tehais":[["1m","2m","3m","4m","5m","6m","1s","2s","3s","7s","8s","9s","E"],["2p","3p","4p","5p","6p","7p","2s","3s","4s","7m","8m","9m","S"],["1m","2m","3m","7m","8m","9m","1p","2p","3p","7p","8p","9p","W"],["4m","5m","6m","7m","8m","9m","4s","5s","6s","7s","8s","9s","N"]]}}"#,
                "\n",
                r#"{{"type":"tsumo","actor":1,"pai":"9p"}}"#,
                "\n",
                r#"{{"type":"dahai","actor":1,"pai":"S","tsumogiri":false}}"#,
                "\n",
                r#"{{"type":"tsumo","actor":2,"pai":"W"}}"#,
                "\n",
                r#"{{"type":"dahai","actor":2,"pai":"W","tsumogiri":true}}"#,
                "\n",
                r#"{{"type":"ryukyoku","reason":"fanpai","scores":[{},{},{},{}]}}"#,
                "\n",
                r#"{{"type":"end_kyoku"}}"#,
                "\n",
                r#"{{"type":"end_game"}}"#,
                "\n"
            ),
            names[0],
            names[1],
            names[2],
            names[3],
            scores_k2[0],
            scores_k2[1],
            scores_k2[2],
            scores_k2[3],
            scores_k2[0],
            scores_k2[1],
            scores_k2[2],
            scores_k2[3],
        )
    }

    fn verify_decision_invariants(dec: &H3BcV72RawDecision) {
        let p = &dec.r#pub;
        assert_eq!(p.valid, 1);
        assert!(p.seat < 4);
        assert_eq!(
            p.hero_hand_with_red,
            dec.all_hands_with_red[usize::from(p.seat)]
        );
        assert!(usize::from(dec.chosen_action_id) < ACTION_COUNT_V71);
        assert_ne!(dec.chosen_action_id, ACTION_RIICHI as u8);
        let mut r = dec.term_ranks4;
        r.sort_unstable();
        assert_eq!(r, [0, 1, 2, 3]);

        let mut face_cnt = [0u32; TILE_FACES];
        let mut total = 0u32;
        for seat in 0..4usize {
            for (t37, &c) in dec.all_hands_with_red[seat].iter().enumerate() {
                if c > 0 {
                    face_cnt[usize::from(tile37_face(t37 as u8))] += u32::from(c);
                    total += u32::from(c);
                }
            }
            for ri in 0..usize::from(p.river_len[seat]) {
                if (p.river_flags[seat][ri] & 4) == 0 {
                    face_cnt[usize::from(tile37_face(p.river_tile37[seat][ri]))] += 1;
                    total += 1;
                }
            }
            for mi in 0..usize::from(p.meld_len[seat]) {
                let mc = match p.meld_kind[seat][mi] {
                    4 | 5 => 3,
                    6..=8 => 4,
                    _ => 0,
                };
                for slot in 0..mc {
                    face_cnt[usize::from(p.meld_faces[seat][mi][slot])] += 1;
                    total += 1;
                }
            }
        }
        for &dt in p.dora.iter().take(usize::from(p.dora_len)) {
            assert!(
                dt >= 0 && (dt as usize) < TILE_WITH_RED,
                "dora indicator {dt} out of 0..37"
            );
            face_cnt[usize::from(tile37_face(dt as u8))] += 1;
            total += 1;
        }
        assert!(total <= 136, "total tiles {total} > 136");
        assert!(face_cnt.iter().all(|&c| c <= 4), "tile face count > 4");
    }

    fn last_err_string() -> String {
        // SAFETY: `h3_bc_last_error` returns a valid NUL-terminated thread-local C string.
        unsafe {
            CStr::from_ptr(h3_bc_last_error())
                .to_string_lossy()
                .into_owned()
        }
    }

    #[test]
    fn c_abi_replay_v72_bytes_synthetic_and_houou() {
        let synth = sample_two_kyoku_mjai([32000, 17000, 26000, 25000], ["A", "B", "C", "D"]);
        let mut res = H3BcReplayV72Result {
            decisions: ptr::null_mut(),
            decisions_len: 0,
            scores: [0; 4],
            ranks: [0; 4],
        };
        // SAFETY: Valid input byte slice and writable `res` out-pointer.
        let rc = unsafe { h3_bc_replay_v72_bytes(synth.as_ptr(), synth.len(), &mut res) };
        assert_eq!(rc, 0, "replay_v72_bytes failed: {}", last_err_string());
        assert!(res.decisions_len >= 8);
        assert_eq!(res.scores, [32000, 17000, 26000, 25000]);
        assert_eq!(res.ranks, [1, 4, 2, 3]);
        // SAFETY: `rc == 0` guarantees `res.decisions` is valid for `res.decisions_len` items.
        unsafe {
            let decs = std::slice::from_raw_parts(res.decisions, res.decisions_len);
            for dec in decs {
                verify_decision_invariants(dec);
                assert_eq!(dec.term_ranks4, [0, 3, 1, 2]);
            }
            h3_bc_replay_v72_free(&mut res);
            assert!(res.decisions.is_null());
            assert_eq!(res.decisions_len, 0);
        }

        // Also validate real Tenhou Houou 2025 compressed games if present on workstation.
        let houou = Path::new("/mnt/samsung_nvme/samsung/mahjong_dataset/tenhou-houou-2025");
        if houou.is_dir() {
            let mut tested = 0usize;
            for ent in fs::read_dir(houou).unwrap().flatten() {
                let p = ent.path();
                if !p.to_str().is_some_and(|s| s.ends_with(".mjai.json.zst")) {
                    continue;
                }
                let raw = fs::read(&p).unwrap();
                let mut hr = H3BcReplayV72Result {
                    decisions: ptr::null_mut(),
                    decisions_len: 0,
                    scores: [0; 4],
                    ranks: [0; 4],
                };
                // SAFETY: Valid input bytes and writable `hr`.
                let rc = unsafe { h3_bc_replay_v72_bytes(raw.as_ptr(), raw.len(), &mut hr) };
                if rc != 0 {
                    continue;
                }
                // SAFETY: `rc == 0` guarantees valid slice until `h3_bc_replay_v72_free`.
                unsafe {
                    assert!(hr.decisions_len > 100);
                    let decs = std::slice::from_raw_parts(hr.decisions, hr.decisions_len);
                    for dec in decs {
                        verify_decision_invariants(dec);
                    }
                    h3_bc_replay_v72_free(&mut hr);
                    assert!(hr.decisions.is_null());
                }
                tested += 1;
                if tested >= 3 {
                    break;
                }
            }
            assert!(tested >= 1, "expected >= 1 Houou 2025 game replayed");
        }
    }

    #[test]
    fn c_abi_v72_stream_reservoir_carryover_subsample_and_eb_weights() {
        let base = std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."))
            .join("tmp")
            .join("hydra3_v72_stream_cabi_unit");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let n_games = 6usize;
        for g in 0..n_games {
            let s0 = 30_000 + (g as i32) * 1000;
            let body = sample_two_kyoku_mjai(
                [s0, 100_000 - s0 - 45_000, 23_000, 22_000],
                ["HiPlayer", "LoPlayer", "MidPlayer", "Unseen"],
            );
            fs::write(base.join(format!("game_{g:04}.mjai.json")), body).unwrap();
        }
        let eb_path = base.join("eb.tsv");
        fs::write(
            &eb_path,
            "player_name\tweight\nHiPlayer\t4.0\nLoPlayer\t0.1\nMidPlayer\t1.25\n",
        )
        .unwrap();

        let root_c = CString::new(base.to_str().unwrap()).unwrap();
        let eb_c = CString::new(eb_path.to_str().unwrap()).unwrap();
        let mut summary = H3BcManifestSummary {
            train_count: 0,
            val_count: 0,
            total_files: 0,
            skipped_non_mjai: 0,
            dupes_dropped: 0,
        };
        // SAFETY: Valid CString and writable summary pointer.
        let manifest =
            unsafe { h3_bc_index_corpus(root_c.as_ptr(), 77, 0, ptr::null(), &mut summary) };
        assert!(!manifest.is_null());
        assert_eq!(summary.train_count, n_games);

        let drain = |opts: H3BcV72StreamOpts, dst_cap: usize| -> Vec<H3BcV72RawDecision> {
            // SAFETY: `manifest` and `opts` are valid for this call.
            let st = unsafe { h3_bc_v72_stream_open(manifest, &opts) };
            assert!(!st.is_null(), "open failed: {}", last_err_string());
            let mut buf = vec![
                H3BcV72RawDecision {
                    r#pub: Default::default(),
                    all_hands_with_red: [[0; TILE_WITH_RED]; 4],
                    pon_pos: [[-1; 4]; 4],
                    pon_has_red: [[0; 4]; 4],
                    term_ranks4: [0; 4],
                    chosen_action_id: 0,
                    forced: 0,
                    critic_keep: 0,
                    pad0: 0,
                    kyoku_delta_pts: 0,
                    actor_weight: 0.0,
                    final_scores4: [0; 4],
                };
                dst_cap
            ];
            let dst = H3BcV72ChunkDst {
                decisions: buf.as_mut_ptr(),
                decisions_cap: buf.len(),
            };
            let mut out = Vec::new();
            let mut meta = H3BcChunkMeta {
                decisions: 0,
                action_rows: 0,
                games_completed: 0,
                games_skipped: 0,
                next_game_cursor: 0,
                next_decision_offset: 0,
                max_readout_tokens: 0,
            };
            loop {
                // SAFETY: `st`, `dst`, and `meta` are valid.
                let rc = unsafe { h3_bc_v72_stream_next(st, &dst, &mut meta) };
                if rc == 0 {
                    break;
                }
                assert_eq!(rc, 1, "stream_next error: {}", last_err_string());
                assert!(meta.decisions > 0 && meta.decisions <= dst_cap);
                out.extend_from_slice(&buf[..meta.decisions]);
            }
            // SAFETY: `st` is a live handle.
            unsafe {
                h3_bc_v72_stream_close(st);
            }
            out
        };

        let base_opts = H3BcV72StreamOpts {
            use_val: 0,
            chunk_decisions: 16,
            num_workers: 2,
            start_game: 0,
            start_decision: 0,
            has_shuffle_seed: 1,
            shuffle_seed: 999,
            reservoir_decisions: 64,
            player_weights_path_or_null: eb_c.as_ptr(),
            actor_weight_min: 0.5,
            actor_weight_max: 2.0,
            critic_subsample_kyoku: 1,
            augment_mode: 0,
        };

        // 1. Determinism & tight carryover parity (dst_cap=5 vs dst_cap=32).
        let run_a = drain(base_opts, 32);
        let run_b = drain(base_opts, 5);
        assert_eq!(run_a.len(), run_b.len());
        assert!(run_a.len() >= n_games * 8);
        for (a, b) in run_a.iter().zip(run_b.iter()) {
            assert_eq!(a.final_scores4, b.final_scores4);
            assert_eq!(a.r#pub.seat, b.r#pub.seat);
            assert_eq!(a.chosen_action_id, b.chosen_action_id);
            assert_eq!(a.critic_keep, b.critic_keep);
            assert_eq!(a.actor_weight, b.actor_weight);
        }

        // 2. Verify reservoir mixed multiple games inside the first 16 decisions.
        let distinct_games_first_chunk: std::collections::BTreeSet<i32> =
            run_a[..16].iter().map(|d| d.final_scores4[0]).collect();
        assert!(
            distinct_games_first_chunk.len() >= 2,
            "reservoir shuffle must interleave games, got {distinct_games_first_chunk:?}"
        );

        // 3. Verify critic_subsample_kyoku kept exactly 1 non-forced turn per kyoku (2 per game).
        let kept_total: usize = run_a.iter().filter(|d| d.critic_keep == 1).count();
        assert_eq!(
            kept_total,
            n_games * 2,
            "expected exactly 1 critic_keep per kyoku ({} total), got {kept_total}",
            n_games * 2
        );
        assert!(
            run_a.iter().all(|d| !(d.forced == 1 && d.critic_keep == 1)),
            "forced turns must never be kept when critic_subsample_kyoku is enabled"
        );

        // 4. Verify EB player weights clamping ([0.5, 2.0]).
        for dec in &run_a {
            verify_decision_invariants(dec);
            let exp_w = match dec.r#pub.seat {
                0 => 2.0f32,
                1 => 0.5f32,
                2 => 1.25f32,
                _ => 1.0f32,
            };
            assert!(
                (dec.actor_weight - exp_w).abs() < 1e-6,
                "seat {} expected weight {exp_w}, got {}",
                dec.r#pub.seat,
                dec.actor_weight
            );
        }

        // 5. Verify sequential mode (reservoir_decisions=0) + start_decision resume parity.
        let seq_opts = H3BcV72StreamOpts {
            reservoir_decisions: 0,
            critic_subsample_kyoku: 0,
            ..base_opts
        };
        let seq_all = drain(seq_opts, 32);
        assert_eq!(seq_all.len(), run_a.len());
        assert!(
            seq_all.iter().all(|d| d.critic_keep == 1),
            "critic_keep must stay 1 when critic_subsample_kyoku == 0"
        );
        let resume_opts = H3BcV72StreamOpts {
            start_game: 0,
            start_decision: 3,
            ..seq_opts
        };
        let seq_resumed = drain(resume_opts, 7);
        assert_eq!(seq_resumed.len(), seq_all.len() - 3);
        for (a, b) in seq_all[3..].iter().zip(seq_resumed.iter()) {
            assert_eq!(a.final_scores4, b.final_scores4);
            assert_eq!(a.r#pub.seat, b.r#pub.seat);
            assert_eq!(a.chosen_action_id, b.chosen_action_id);
        }

        // 6. Verify rapid cancel + close never deadlocks.
        for _ in 0..6 {
            // SAFETY: `manifest` and `base_opts` are valid.
            let st = unsafe { h3_bc_v72_stream_open(manifest, &base_opts) };
            assert!(!st.is_null());
            thread::yield_now();
            // SAFETY: `st` is a live handle.
            unsafe {
                h3_bc_v72_stream_cancel(st);
                h3_bc_v72_stream_close(st);
            }
        }

        // SAFETY: `manifest` is a live handle.
        unsafe {
            h3_bc_manifest_free(manifest);
        }
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn c_abi_v72_stream_augment_modes_and_validation() {
        let base = std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."))
            .join("tmp")
            .join("hydra3_v72_stream_augment_unit");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        // Game 0: standard non-green game (< 6 green tiles per seat -> FullS3 allowed in mode 2).
        let g_normal = sample_two_kyoku_mjai([30000, 25000, 23000, 22000], ["A", "B", "C", "D"]);
        // Game 1: seat 0 holds 6 green tiles (2s, 3s, 4s, 6s, 8s, F) -> Ryuuiisou guard forces MpOnly.
        let g_green = concat!(
            r#"{"type":"start_game","names":["A","B","C","D"]}"#,
            "\n",
            r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"2s","tehais":[["2s","3s","4s","6s","8s","F","1m","2m","3m","4m","5m","6m","E"],["1p","2p","3p","4p","5p","6p","7p","8p","9p","1m","2m","3m","S"],["1m","2m","3m","7m","8m","9m","1p","2p","3p","7p","8p","9p","W"],["4m","5m","6m","7m","8m","9m","1s","5s","7s","9s","P","P","N"]]}"#,
            "\n",
            r#"{"type":"tsumo","actor":0,"pai":"9m"}"#,
            "\n",
            r#"{"type":"dahai","actor":0,"pai":"9m","tsumogiri":true}"#,
            "\n",
            r#"{"type":"tsumo","actor":1,"pai":"S"}"#,
            "\n",
            r#"{"type":"dahai","actor":1,"pai":"S","tsumogiri":true}"#,
            "\n",
            r#"{"type":"ryukyoku","reason":"fanpai","scores":[25000,25000,25000,25000]}"#,
            "\n",
            r#"{"type":"end_kyoku"}"#,
            "\n",
            r#"{"type":"end_game"}"#,
            "\n"
        );
        for g in 0..8usize {
            let body = if g == 0 { g_green } else { g_normal.as_str() };
            fs::write(base.join(format!("aug_{g:04}.mjai.json")), body).unwrap();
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
        let manifest =
            unsafe { h3_bc_index_corpus(root_c.as_ptr(), 123, 0, ptr::null(), &mut summary) };
        assert!(!manifest.is_null());
        assert_eq!(summary.train_count, 8);

        let drain_stream = |target_manifest: *const H3BcManifest,
                            use_val: c_int,
                            augment_mode: c_int,
                            shuffle_seed: u64|
         -> Vec<H3BcV72RawDecision> {
            let opts = H3BcV72StreamOpts {
                use_val,
                chunk_decisions: 32,
                num_workers: 2,
                start_game: 0,
                start_decision: 0,
                has_shuffle_seed: 0,
                shuffle_seed,
                reservoir_decisions: 0,
                player_weights_path_or_null: ptr::null(),
                actor_weight_min: 1.0,
                actor_weight_max: 1.0,
                critic_subsample_kyoku: 0,
                augment_mode,
            };
            // SAFETY: Valid manifest and opts.
            let st = unsafe { h3_bc_v72_stream_open(target_manifest, &opts) };
            assert!(!st.is_null(), "open failed: {}", last_err_string());
            let mut buf = vec![
                H3BcV72RawDecision {
                    r#pub: Default::default(),
                    all_hands_with_red: [[0; TILE_WITH_RED]; 4],
                    pon_pos: [[-1; 4]; 4],
                    pon_has_red: [[0; 4]; 4],
                    term_ranks4: [0; 4],
                    chosen_action_id: 0,
                    forced: 0,
                    critic_keep: 0,
                    pad0: 0,
                    kyoku_delta_pts: 0,
                    actor_weight: 0.0,
                    final_scores4: [0; 4],
                };
                64
            ];
            let dst = H3BcV72ChunkDst {
                decisions: buf.as_mut_ptr(),
                decisions_cap: buf.len(),
            };
            let mut out = Vec::new();
            let mut meta = H3BcChunkMeta {
                decisions: 0,
                action_rows: 0,
                games_completed: 0,
                games_skipped: 0,
                next_game_cursor: 0,
                next_decision_offset: 0,
                max_readout_tokens: 0,
            };
            loop {
                // SAFETY: Valid stream, dst, and meta.
                let rc = unsafe { h3_bc_v72_stream_next(st, &dst, &mut meta) };
                if rc == 0 {
                    break;
                }
                assert_eq!(rc, 1, "next failed: {}", last_err_string());
                out.extend_from_slice(&buf[..meta.decisions]);
            }
            // SAFETY: Live handle.
            unsafe {
                h3_bc_v72_stream_close(st);
            }
            out
        };
        let drain_seq = |augment_mode: c_int, shuffle_seed: u64| -> Vec<H3BcV72RawDecision> {
            drain_stream(manifest, 0, augment_mode, shuffle_seed)
        };

        // 1. Invalid augment_mode values are rejected cleanly.
        for bad_mode in [-1, 3, 99] {
            let bad_opts = H3BcV72StreamOpts {
                use_val: 0,
                chunk_decisions: 16,
                num_workers: 1,
                start_game: 0,
                start_decision: 0,
                has_shuffle_seed: 0,
                shuffle_seed: 0,
                reservoir_decisions: 0,
                player_weights_path_or_null: ptr::null(),
                actor_weight_min: 1.0,
                actor_weight_max: 1.0,
                critic_subsample_kyoku: 0,
                augment_mode: bad_mode,
            };
            // SAFETY: Valid manifest and opts.
            let st = unsafe { h3_bc_v72_stream_open(manifest, &bad_opts) };
            assert!(st.is_null(), "bad augment_mode {bad_mode} must fail");
            assert!(last_err_string().contains("augment_mode"));
        }

        // 2. Mode 0 vs Mode 1 (MpOnly) vs Mode 2 (RyuuiisouGuardedS3).
        let seed = 2026_1226u64;
        let decs_off = drain_seq(0, seed);
        let decs_mp = drain_seq(1, seed);
        let decs_s3 = drain_seq(2, seed);
        assert_eq!(decs_off.len(), decs_mp.len());
        assert_eq!(decs_off.len(), decs_s3.len());

        let mut sou_moved_in_mp = false;
        let mut sou_moved_in_s3 = false;
        let mut green_checked = 0usize;
        for i in 0..decs_off.len() {
            verify_decision_invariants(&decs_off[i]);
            verify_decision_invariants(&decs_mp[i]);
            verify_decision_invariants(&decs_s3[i]);
            // In mode 1 (MpOnly), Souzu counts (18..27 and 36) never change on any decision.
            for s in 0..4usize {
                if decs_mp[i].all_hands_with_red[s][18..27]
                    != decs_off[i].all_hands_with_red[s][18..27]
                    || decs_mp[i].all_hands_with_red[s][36] != decs_off[i].all_hands_with_red[s][36]
                {
                    sou_moved_in_mp = true;
                }
                if decs_s3[i].all_hands_with_red[s][18..27]
                    != decs_off[i].all_hands_with_red[s][18..27]
                {
                    sou_moved_in_s3 = true;
                }
            }
            // Any decision guarded by Ryuuiisou (max_green >= 6) must keep Souzu fixed in mode 2!
            if raw_decision_s3_guard_mode(&decs_off[i]) == S3GuardMode::MpOnly {
                green_checked += 1;
                for s in 0..4usize {
                    assert_eq!(
                        decs_s3[i].all_hands_with_red[s][18..27],
                        decs_off[i].all_hands_with_red[s][18..27],
                        "guarded green decision {i} must keep Souzu untouched"
                    );
                }
            }
        }
        assert!(!sou_moved_in_mp, "mode 1 (MpOnly) must never move Souzu");
        assert!(
            sou_moved_in_s3,
            "mode 2 (RyuuiisouGuardedS3) must move Souzu on non-green decisions"
        );
        assert!(
            green_checked >= 1,
            "expected >= 1 publicly guarded green decision tested, got {green_checked}"
        );

        // 3. Validation streams (use_val = 1) must NEVER augment even if caller sets augment_mode = 2.
        let mut val_summary = H3BcManifestSummary {
            train_count: 0,
            val_count: 0,
            total_files: 0,
            skipped_non_mjai: 0,
            dupes_dropped: 0,
        };
        // SAFETY: Valid CString and writable summary pointer.
        let val_manifest =
            unsafe { h3_bc_index_corpus(root_c.as_ptr(), 123, 4, ptr::null(), &mut val_summary) };
        assert!(!val_manifest.is_null());
        assert_eq!(val_summary.val_count, 4);
        let val_off = drain_stream(val_manifest, 1, 0, seed);
        let val_aug2 = drain_stream(val_manifest, 1, 2, seed);
        assert!(!val_off.is_empty());
        assert_eq!(val_off.len(), val_aug2.len());
        for (i, (a, b)) in val_off.iter().zip(val_aug2.iter()).enumerate() {
            assert_eq!(a.r#pub.scores, b.r#pub.scores, "val dec {i} scores");
            assert_eq!(
                a.r#pub.river_pos, b.r#pub.river_pos,
                "val dec {i} river_pos"
            );
            assert_eq!(
                a.r#pub.riichi_pos, b.r#pub.riichi_pos,
                "val dec {i} riichi_pos"
            );
            assert_eq!(
                a.r#pub.meld_call_pos, b.r#pub.meld_call_pos,
                "val dec {i} meld_call_pos"
            );
            assert_eq!(a.r#pub.valid, b.r#pub.valid);
            assert_eq!(a.r#pub.seat, b.r#pub.seat);
            assert_eq!(a.r#pub.round_index, b.r#pub.round_index);
            assert_eq!(a.r#pub.dealer, b.r#pub.dealer);
            assert_eq!(a.r#pub.honba, b.r#pub.honba);
            assert_eq!(a.r#pub.kyotaku, b.r#pub.kyotaku);
            assert_eq!(a.r#pub.live_wall, b.r#pub.live_wall);
            assert_eq!(a.r#pub.dora_len, b.r#pub.dora_len);
            assert_eq!(a.r#pub.dora, b.r#pub.dora);
            assert_eq!(a.r#pub.last_draw, b.r#pub.last_draw);
            assert_eq!(a.r#pub.last_player, b.r#pub.last_player);
            assert_eq!(a.r#pub.target_tile, b.r#pub.target_tile);
            assert_eq!(a.r#pub.kan_declared, b.r#pub.kan_declared);
            assert_eq!(a.r#pub.is_after_kan, b.r#pub.is_after_kan);
            assert_eq!(a.r#pub.is_chankan, b.r#pub.is_chankan);
            assert_eq!(a.r#pub.init_wind, b.r#pub.init_wind);
            assert_eq!(a.r#pub.seat_wind, b.r#pub.seat_wind);
            assert_eq!(a.r#pub.riichi_declared, b.r#pub.riichi_declared);
            assert_eq!(a.r#pub.riichi_accepted, b.r#pub.riichi_accepted);
            assert_eq!(a.r#pub.double_riichi, b.r#pub.double_riichi);
            assert_eq!(a.r#pub.ippatsu, b.r#pub.ippatsu);
            assert_eq!(a.r#pub.furiten_by_discard, b.r#pub.furiten_by_discard);
            assert_eq!(a.r#pub.furiten_by_pass, b.r#pub.furiten_by_pass);
            assert_eq!(a.r#pub.n_kan, b.r#pub.n_kan);
            assert_eq!(a.r#pub.hero_hand_with_red, b.r#pub.hero_hand_with_red);
            assert_eq!(a.r#pub.river_len, b.r#pub.river_len);
            assert_eq!(a.r#pub.river_tile37, b.r#pub.river_tile37);
            assert_eq!(a.r#pub.river_flags, b.r#pub.river_flags);
            assert_eq!(a.r#pub.meld_len, b.r#pub.meld_len);
            assert_eq!(a.r#pub.meld_kind, b.r#pub.meld_kind);
            assert_eq!(a.r#pub.meld_faces, b.r#pub.meld_faces);
            assert_eq!(a.r#pub.meld_red, b.r#pub.meld_red);
            assert_eq!(a.r#pub.meld_called_slot, b.r#pub.meld_called_slot);
            assert_eq!(a.r#pub.meld_source_abs, b.r#pub.meld_source_abs);
            assert_eq!(a.r#pub.pon_count, b.r#pub.pon_count);
            assert_eq!(a.r#pub.legal_mask, b.r#pub.legal_mask);
            assert_eq!(a.all_hands_with_red, b.all_hands_with_red);
            assert_eq!(a.pon_pos, b.pon_pos);
            assert_eq!(a.pon_has_red, b.pon_has_red);
            assert_eq!(a.term_ranks4, b.term_ranks4);
            assert_eq!(a.chosen_action_id, b.chosen_action_id);
            assert_eq!(a.forced, b.forced);
            assert_eq!(a.critic_keep, b.critic_keep);
            assert_eq!(a.pad0, b.pad0);
            assert_eq!(a.kyoku_delta_pts, b.kyoku_delta_pts);
            assert_eq!(a.actor_weight.to_bits(), b.actor_weight.to_bits());
            assert_eq!(a.final_scores4, b.final_scores4);
        }

        // SAFETY: Live manifest handles.
        unsafe {
            h3_bc_manifest_free(val_manifest);
            h3_bc_manifest_free(manifest);
        }
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn reservoir_v72_parallel_scatter_gather_matches_sequential_bit_for_bit() {
        let synth = sample_two_kyoku_mjai([32000, 17000, 26000, 25000], ["A", "B", "C", "D"]);
        let base_game = replay_mjai_jsonl_v72(synth.as_bytes()).expect("base game replay ok");
        let n_copies = 450usize;
        let mut all_games: Vec<Vec<H3BcV72RawDecision>> = Vec::with_capacity(n_copies);
        for g in 0..n_copies {
            let mut decs = base_game.decisions.clone();
            for dec in &mut decs {
                dec.final_scores4[0] = g as i32;
            }
            all_games.push(decs);
        }
        let total_decs: usize = all_games.iter().map(Vec::len).sum();
        assert!(
            total_decs >= PAR_THRESHOLD * 2,
            "need >= {} decisions to trigger parallel scatter/gather, got {total_decs}",
            PAR_THRESHOLD * 2
        );

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("test rayon pool");
        let mut res_seq = ReservoirV72::new(total_decs, 0xCAFE_BABE);
        let mut res_par = ReservoirV72::new(total_decs, 0xCAFE_BABE);
        let slices: Vec<PushSliceV72<'_>> = all_games
            .iter()
            .map(|g| PushSliceV72 { decisions: g })
            .collect();
        res_seq.push_batch(&slices, None);
        res_par.push_batch(&slices, Some(&pool));

        let mut c_seq = EncodedV72Chunk::with_capacity(total_decs);
        let mut c_par = EncodedV72Chunk::with_capacity(total_decs);
        res_seq.pop_chunk_into(&mut c_seq, total_decs, n_copies, 0, n_copies, None);
        res_par.pop_chunk_into(&mut c_par, total_decs, n_copies, 0, n_copies, Some(&pool));

        assert_eq!(c_seq.decisions.len(), total_decs);
        assert_eq!(c_par.decisions.len(), total_decs);
        for (a, b) in c_seq.decisions.iter().zip(c_par.decisions.iter()) {
            assert_eq!(a.final_scores4, b.final_scores4);
            assert_eq!(a.r#pub.seat, b.r#pub.seat);
            assert_eq!(a.chosen_action_id, b.chosen_action_id);
            assert_eq!(a.kyoku_delta_pts, b.kyoku_delta_pts);
        }
    }
}
