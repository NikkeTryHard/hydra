use std::ffi::{c_char, c_int};

use crate::replay_v72::H3BcV72RawDecision;
use crate::rng::SplitMix64;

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
pub(super) unsafe fn advise_hugepage_slice<T>(ptr_val: *mut T, cap_elems: usize) {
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

pub(super) const PAR_THRESHOLD: usize = 2048;
pub(super) const MAX_PAR_GROUPS: usize = 8;
pub(super) const V72_NEXT_PAR_COPY_MIN_DECS: usize = 4096;

pub(super) struct EncodedV72Chunk {
    pub(super) decisions: Vec<H3BcV72RawDecision>,
    pub(super) games_consumed: usize,
    pub(super) games_skipped: usize,
    pub(super) next_game_cursor: usize,
    pub(super) next_decision_offset: usize,
}

impl EncodedV72Chunk {
    pub(super) fn with_capacity(cap: usize) -> Self {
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

    pub(super) fn clear_reuse(&mut self) {
        self.decisions.clear();
        self.games_consumed = 0;
        self.games_skipped = 0;
        self.next_game_cursor = 0;
        self.next_decision_offset = 0;
    }
}

#[derive(Clone, Copy)]
pub(super) struct PushSliceV72<'a> {
    pub(super) decisions: &'a [H3BcV72RawDecision],
}

#[derive(Clone, Copy)]
pub(super) struct PushItemV72 {
    pub(super) slice_idx: u32,
    pub(super) dec_idx: u32,
    pub(super) slot_u32: u32,
}

#[derive(Clone, Copy)]
pub(super) struct SyncRawDecPtr(pub(super) *mut H3BcV72RawDecision);

// SAFETY: Used strictly during Phase 2 scatter where every `PushItemV72` targets a strictly
// unique `slot_u32 < new_slots_len <= slots.capacity()` with no `&self.slots` slice alive.
unsafe impl Send for SyncRawDecPtr {}
// SAFETY: See `Send` invariant above.
unsafe impl Sync for SyncRawDecPtr {}

pub(super) struct ReservoirV72 {
    pub(super) capacity: usize,
    pub(super) slots: Vec<H3BcV72RawDecision>,
    pub(super) active: Vec<u32>,
    pub(super) free: Vec<u32>,
    pub(super) rng: SplitMix64,
    pub(super) picked_slots: Vec<u32>,
    pub(super) push_items: Vec<PushItemV72>,
    pub(super) advised_ptr: usize,
    pub(super) advised_cap: usize,
}
