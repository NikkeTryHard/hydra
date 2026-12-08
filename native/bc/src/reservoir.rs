//! Rolling cross-game reservoir shuffle buffer and chunk builder for Hydra3 v7.1 BC streaming.
//!
//! Layout and concurrency architecture:
//! - Unified 64-byte-aligned AoS [`ReservoirSlot`] (`5,376 B` = 84 cache lines) packs tokens,
//!   inline action rows (`<= 16`, covering ~99.5% of Riichi decisions with zero per-slot heap
//!   allocations), and decision metadata into a single contiguous slab backed by Linux
//!   `MADV_HUGEPAGE` transparent huge pages.
//! - A tiny `2 MB` dense `slot_legal_u8` sidecar stays L3-resident so Phase 1 of
//!   [`ReservoirV71::pop_chunk_into`] executes the exact deterministic `SplitMix64` RNG draw and
//!   prefix-sum check without touching the `11.3 GB` slot slab.
//! - Phase 2 of both [`ReservoirV71::push_batch`] and [`ReservoirV71::pop_chunk_into`] executes
//!   lock-free, bit-for-bit deterministic multi-threaded scatter/gather across disjoint slices
//!   with x86-64 software prefetching (`+2` slot lookahead).

use std::mem::MaybeUninit;
use std::ptr;

use rustc_hash::FxHashMap;

use super::mahjax_wire::{ACTION_WIDTH, TILE_FACES};
use super::mahjax_wire_v71::TOKEN_ELEMS_V71;

/// Number of action rows stored inline inside each [`ReservoirSlot`].
/// Covers ~99.5% of Riichi decisions (mean ~8.5 legal actions) with zero per-slot heap allocations.
pub(crate) const INLINE_ACT_ROWS: usize = 16;
const INLINE_ACT_BYTES: usize = INLINE_ACT_ROWS * ACTION_WIDTH;

/// Minimum decision count required to dispatch parallel Rayon scatter/gather in Phase 2.
const PAR_THRESHOLD: usize = 2048;

/// Maximum parallel worker slices for reservoir scatter/gather (saturates DDR5 memory channels).
const MAX_PAR_GROUPS: usize = 8;

/// Minimum allocation size (`16 MiB`) before issuing a Linux `MADV_HUGEPAGE` hint.
#[cfg(target_os = "linux")]
const HUGEPAGE_MIN_BYTES: usize = 16 * 1024 * 1024;

#[cfg(target_os = "linux")]
const MADV_HUGEPAGE: core::ffi::c_int = 14;

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn madvise(
        addr: *mut core::ffi::c_void,
        length: usize,
        advice: core::ffi::c_int,
    ) -> core::ffi::c_int;
}

/// Best-effort transparent huge-page hint for large contiguous backing slabs (`>= 16 MiB`).
#[inline]
pub(crate) fn advise_hugepage_slice<T>(ptr_val: *mut T, cap_elems: usize) {
    #[cfg(target_os = "linux")]
    {
        // 64 KiB is an integer multiple of every Linux base page size (4 KiB, 16 KiB, 64 KiB).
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
        // SAFETY: `[aligned_start, aligned_start + aligned_len)` is a page-aligned subrange
        // strictly inside the caller's live heap allocation. `madvise` is a non-destructive kernel
        // VM hint whose non-zero error return is safely ignored.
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

#[inline]
fn write_uninit_slice<T: Copy>(dst: &mut [MaybeUninit<T>], src: &[T]) {
    debug_assert_eq!(dst.len(), src.len());
    // SAFETY: `dst` and `src` are valid non-overlapping slices of identical length, `T: Copy`,
    // and `MaybeUninit<T>` has identical size and alignment to `T`.
    unsafe {
        ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<T>(), src.len());
    }
}

#[inline]
fn prepare_vec_uninit<T>(v: &mut Vec<T>, needed: usize) {
    v.clear();
    if v.capacity() < needed {
        v.reserve_exact(needed);
        advise_hugepage_slice(v.as_mut_ptr(), v.capacity());
    }
}

pub(crate) struct SplitMix64(u64);

impl SplitMix64 {
    pub(crate) const fn new(seed: u64) -> Self {
        Self(seed ^ 0xA076_1D64_78BD_642F)
    }

    #[inline]
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub(crate) fn gen_range(&mut self, upper: usize) -> usize {
        debug_assert!(upper > 0, "gen_range upper bound must be > 0");
        let u = upper as u64;
        let zone = u64::MAX - (u64::MAX % u);
        loop {
            let v = self.next_u64();
            if v < zone {
                return (v % u) as usize;
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct ReservoirDecisionMeta {
    pub legal_u8: u8,
    pub chosen_u8: u8,
    pub soft_target4: [f32; 4],
    pub final_rank_u8: u8,
    pub actor_weight_f32: f32,
    pub forced_u8: u8,
    pub b1_owner_u8: [u8; TILE_FACES],
    pub b2a_tenpai_u8: [u8; 3],
    pub b2b_waits_u64: [u64; 3],
    pub b3_delta_f32: f32,
    pub b3_outcome_u8: u8,
    #[cfg(test)]
    pub game_id: usize,
}

/// Decoded and target-annotated v7.1 game ready for bulk insertion into [`ReservoirV71`] or
/// sequential chunk emission.
pub(crate) struct PreparedGameV71 {
    pub tokens_bf16: Vec<u16>,
    pub actions_i8: Vec<i8>,
    pub offsets_u32: Vec<u32>,
    pub meta: Vec<ReservoirDecisionMeta>,
}

/// Borrowed slice of a [`PreparedGameV71`] starting at `dec_start` (supports mid-game resume).
#[derive(Clone, Copy)]
pub(crate) struct PushGameSlice<'a> {
    pub game: &'a PreparedGameV71,
    pub dec_start: usize,
}

/// Cache-line-aligned AoS reservoir slot collapsing tokens, inline actions (`<= 16` rows), and
/// metadata into one contiguous `5,376 B` (`84` cache lines) DRAM row access.
#[repr(C, align(64))]
pub(crate) struct ReservoirSlot {
    pub tokens_bf16: [u16; TOKEN_ELEMS_V71],
    pub actions_inline: [i8; INLINE_ACT_BYTES],
    pub meta: ReservoirDecisionMeta,
}

const _: () = {
    assert!(align_of::<ReservoirSlot>() == 64);
    assert!(size_of::<ReservoirSlot>() == 5376);
    assert!(!std::mem::needs_drop::<ReservoirSlot>());
};

/// Writes all fields of a [`ReservoirSlot`] directly through `dst` without materializing a
/// `5.3 KiB` stack temporary.
///
/// # Safety
/// `dst` must be 64-byte aligned and point to valid writable (initialized or uninitialized)
/// memory exclusively accessed by this call.
#[inline]
unsafe fn write_slot_fields(
    dst: *mut ReservoirSlot,
    tokens: &[u16],
    actions: &[i8],
    meta: ReservoirDecisionMeta,
) {
    debug_assert_eq!(tokens.len(), TOKEN_ELEMS_V71, "token slice must be 2496 u16s");
    debug_assert_eq!(
        actions.len(),
        usize::from(meta.legal_u8) * ACTION_WIDTH,
        "actions length must match legal_u8 * 16"
    );
    // SAFETY: Caller guarantees `dst` is valid, properly aligned, and exclusively writable.
    // All three fields are written completely so the slot contains zero uninitialized field data.
    unsafe {
        let tok_ptr = ptr::addr_of_mut!((*dst).tokens_bf16).cast::<u16>();
        ptr::copy_nonoverlapping(tokens.as_ptr(), tok_ptr, TOKEN_ELEMS_V71);

        let act_ptr = ptr::addr_of_mut!((*dst).actions_inline).cast::<i8>();
        if actions.len() <= INLINE_ACT_BYTES {
            ptr::copy_nonoverlapping(actions.as_ptr(), act_ptr, actions.len());
            if actions.len() < INLINE_ACT_BYTES {
                ptr::write_bytes(act_ptr.add(actions.len()), 0, INLINE_ACT_BYTES - actions.len());
            }
        } else {
            // Overflow actions live in `ReservoirV71::overflow_acts`; keep inline bytes initialized.
            ptr::write_bytes(act_ptr, 0, INLINE_ACT_BYTES);
        }

        ptr::addr_of_mut!((*dst).meta).write(meta);
    }
}

#[derive(Clone, Copy)]
struct PushItem {
    game_idx: u32,
    dec_idx: u32,
    slot_u32: u32,
}

#[derive(Clone, Copy)]
struct SyncSlotsPtr(*mut ReservoirSlot);

// SAFETY: Used strictly within `ReservoirV71::push_batch` Phase 2, where Phase 1 assigns a
// strictly unique `slot_u32 < new_slots_len <= slots.capacity()` to every `PushItem`, guaranteeing
// disjoint per-thread writes with no active `&self.slots` references.
unsafe impl Send for SyncSlotsPtr {}
// SAFETY: See `Send` invariant above.
unsafe impl Sync for SyncSlotsPtr {}

pub(crate) struct EncodedV71Chunk {
    pub tokens_bf16: Vec<u16>,
    pub actions_i8: Vec<i8>,
    pub offsets_u32: Vec<u32>,
    pub legal_u8: Vec<u8>,
    pub chosen_u8: Vec<u8>,
    pub soft_target4_f32: Vec<f32>,
    pub final_rank_u8: Vec<u8>,
    pub actor_weight_f32: Vec<f32>,
    pub forced_u8: Vec<u8>,
    pub b1_owner_u8: Vec<u8>,
    pub b2a_tenpai_u8: Vec<u8>,
    pub b2b_waits_u64: Vec<u64>,
    pub b3_delta_f32: Vec<f32>,
    pub b3_outcome_u8: Vec<u8>,
    pub games_consumed: usize,
    pub games_skipped: usize,
    pub next_game_cursor: usize,
    pub next_decision_offset: usize,
    #[cfg(test)]
    pub game_ids: Vec<usize>,
}

impl EncodedV71Chunk {
    pub(crate) fn with_capacity(chunk_decisions: usize, max_action_rows: usize) -> Self {
        let mut tokens_bf16 = Vec::with_capacity(chunk_decisions * TOKEN_ELEMS_V71);
        advise_hugepage_slice(tokens_bf16.as_mut_ptr(), tokens_bf16.capacity());
        let mut actions_i8 = Vec::with_capacity(max_action_rows * ACTION_WIDTH);
        advise_hugepage_slice(actions_i8.as_mut_ptr(), actions_i8.capacity());
        Self {
            tokens_bf16,
            actions_i8,
            offsets_u32: Vec::with_capacity(chunk_decisions),
            legal_u8: Vec::with_capacity(chunk_decisions),
            chosen_u8: Vec::with_capacity(chunk_decisions),
            soft_target4_f32: Vec::with_capacity(chunk_decisions * 4),
            final_rank_u8: Vec::with_capacity(chunk_decisions),
            actor_weight_f32: Vec::with_capacity(chunk_decisions),
            forced_u8: Vec::with_capacity(chunk_decisions),
            b1_owner_u8: Vec::with_capacity(chunk_decisions * TILE_FACES),
            b2a_tenpai_u8: Vec::with_capacity(chunk_decisions * 3),
            b2b_waits_u64: Vec::with_capacity(chunk_decisions * 3),
            b3_delta_f32: Vec::with_capacity(chunk_decisions),
            b3_outcome_u8: Vec::with_capacity(chunk_decisions),
            games_consumed: 0,
            games_skipped: 0,
            next_game_cursor: 0,
            next_decision_offset: 0,
            #[cfg(test)]
            game_ids: Vec::with_capacity(chunk_decisions),
        }
    }

    /// Clears all vector lengths while retaining backing heap allocations so recycled chunks
    /// incur zero `mmap`/`munmap` syscalls or minor page faults in steady state.
    pub(crate) fn clear_reuse(&mut self) {
        self.tokens_bf16.clear();
        self.actions_i8.clear();
        self.offsets_u32.clear();
        self.legal_u8.clear();
        self.chosen_u8.clear();
        self.soft_target4_f32.clear();
        self.final_rank_u8.clear();
        self.actor_weight_f32.clear();
        self.forced_u8.clear();
        self.b1_owner_u8.clear();
        self.b2a_tenpai_u8.clear();
        self.b2b_waits_u64.clear();
        self.b3_delta_f32.clear();
        self.b3_outcome_u8.clear();
        self.games_consumed = 0;
        self.games_skipped = 0;
        self.next_game_cursor = 0;
        self.next_decision_offset = 0;
        #[cfg(test)]
        self.game_ids.clear();
    }

    #[inline]
    pub(crate) fn decisions(&self) -> usize {
        self.legal_u8.len()
    }

    #[inline]
    pub(crate) fn action_rows(&self) -> usize {
        self.actions_i8.len() / ACTION_WIDTH
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.legal_u8.is_empty()
    }

    #[inline]
    pub(crate) fn push_decision(
        &mut self,
        tokens: &[u16],
        actions: &[i8],
        meta: &ReservoirDecisionMeta,
    ) {
        debug_assert_eq!(tokens.len(), TOKEN_ELEMS_V71, "token slice must be 2496 u16s");
        debug_assert_eq!(
            actions.len(),
            usize::from(meta.legal_u8) * ACTION_WIDTH,
            "actions slice length must match legal_u8 * 16"
        );
        let row_off = self.action_rows() as u32;
        self.tokens_bf16.extend_from_slice(tokens);
        self.actions_i8.extend_from_slice(actions);
        self.offsets_u32.push(row_off);
        self.legal_u8.push(meta.legal_u8);
        self.chosen_u8.push(meta.chosen_u8);
        self.soft_target4_f32.extend_from_slice(&meta.soft_target4);
        self.final_rank_u8.push(meta.final_rank_u8);
        self.actor_weight_f32.push(meta.actor_weight_f32);
        self.forced_u8.push(meta.forced_u8);
        self.b1_owner_u8.extend_from_slice(&meta.b1_owner_u8);
        self.b2a_tenpai_u8.extend_from_slice(&meta.b2a_tenpai_u8);
        self.b2b_waits_u64.extend_from_slice(&meta.b2b_waits_u64);
        self.b3_delta_f32.push(meta.b3_delta_f32);
        self.b3_outcome_u8.push(meta.b3_outcome_u8);
        #[cfg(test)]
        self.game_ids.push(meta.game_id);
    }
}

struct GatherDstSlices<'a> {
    tokens: &'a mut [MaybeUninit<u16>],
    actions: &'a mut [MaybeUninit<i8>],
    offsets: &'a mut [MaybeUninit<u32>],
    legal: &'a mut [MaybeUninit<u8>],
    chosen: &'a mut [MaybeUninit<u8>],
    soft_target4: &'a mut [MaybeUninit<f32>],
    final_rank: &'a mut [MaybeUninit<u8>],
    actor_weight: &'a mut [MaybeUninit<f32>],
    forced: &'a mut [MaybeUninit<u8>],
    b1_owner: &'a mut [MaybeUninit<u8>],
    b2a_tenpai: &'a mut [MaybeUninit<u8>],
    b2b_waits: &'a mut [MaybeUninit<u64>],
    b3_delta: &'a mut [MaybeUninit<f32>],
    b3_outcome: &'a mut [MaybeUninit<u8>],
    #[cfg(test)]
    game_ids: &'a mut [MaybeUninit<usize>],
}

fn gather_range(
    slots: &[ReservoirSlot],
    overflow_acts: &FxHashMap<u32, Box<[i8]>>,
    slice_slots: &[u32],
    slice_offs: &[u32],
    act_lo: usize,
    dst: GatherDstSlices<'_>,
) {
    for (local_idx, &slot_u32) in slice_slots.iter().enumerate() {
        #[cfg(target_arch = "x86_64")]
        if local_idx + 2 < slice_slots.len() {
            let pf_slot = slice_slots[local_idx + 2] as usize;
            // SAFETY: `pf_slot < slots.len()` is guaranteed by Phase 1; `_mm_prefetch` is a
            // non-faulting hardware cache hint targeting token start, inline actions, and meta.
            unsafe {
                let base = slots.as_ptr().add(pf_slot).cast::<i8>();
                core::arch::x86_64::_mm_prefetch(base, core::arch::x86_64::_MM_HINT_T0);
                core::arch::x86_64::_mm_prefetch(base.add(4992), core::arch::x86_64::_MM_HINT_T0);
                core::arch::x86_64::_mm_prefetch(base.add(5248), core::arch::x86_64::_MM_HINT_T0);
            }
        }

        let s = &slots[slot_u32 as usize];
        write_uninit_slice(
            &mut dst.tokens[local_idx * TOKEN_ELEMS_V71..(local_idx + 1) * TOKEN_ELEMS_V71],
            &s.tokens_bf16,
        );

        let lc = usize::from(s.meta.legal_u8);
        let act_bytes = lc * ACTION_WIDTH;
        let local_act_row = slice_offs[local_idx] as usize - act_lo;
        let src_act: &[i8] = if lc <= INLINE_ACT_ROWS {
            &s.actions_inline[..act_bytes]
        } else {
            &overflow_acts[&slot_u32]
        };
        write_uninit_slice(
            &mut dst.actions[local_act_row * ACTION_WIDTH..(local_act_row + lc) * ACTION_WIDTH],
            src_act,
        );

        dst.offsets[local_idx].write(slice_offs[local_idx]);
        dst.legal[local_idx].write(s.meta.legal_u8);
        dst.chosen[local_idx].write(s.meta.chosen_u8);
        write_uninit_slice(
            &mut dst.soft_target4[local_idx * 4..(local_idx + 1) * 4],
            &s.meta.soft_target4,
        );
        dst.final_rank[local_idx].write(s.meta.final_rank_u8);
        dst.actor_weight[local_idx].write(s.meta.actor_weight_f32);
        dst.forced[local_idx].write(s.meta.forced_u8);
        write_uninit_slice(
            &mut dst.b1_owner[local_idx * TILE_FACES..(local_idx + 1) * TILE_FACES],
            &s.meta.b1_owner_u8,
        );
        write_uninit_slice(
            &mut dst.b2a_tenpai[local_idx * 3..(local_idx + 1) * 3],
            &s.meta.b2a_tenpai_u8,
        );
        write_uninit_slice(
            &mut dst.b2b_waits[local_idx * 3..(local_idx + 1) * 3],
            &s.meta.b2b_waits_u64,
        );
        dst.b3_delta[local_idx].write(s.meta.b3_delta_f32);
        dst.b3_outcome[local_idx].write(s.meta.b3_outcome_u8);
        #[cfg(test)]
        dst.game_ids[local_idx].write(s.meta.game_id);
    }
}

pub(crate) struct ReservoirV71 {
    capacity: usize,
    slots: Vec<ReservoirSlot>,
    overflow_acts: FxHashMap<u32, Box<[i8]>>,
    slot_legal_u8: Vec<u8>,
    active: Vec<u32>,
    free: Vec<u32>,
    rng: SplitMix64,
    picked_slots: Vec<u32>,
    out_act_offs: Vec<u32>,
    push_items: Vec<PushItem>,
    advised_slots_ptr: usize,
    advised_slots_cap: usize,
}

impl ReservoirV71 {
    pub(crate) fn new(capacity: usize, seed: u64) -> Self {
        let cap = capacity.max(1);
        let init_slots = cap.min(16_384);
        let mut this = Self {
            capacity: cap,
            slots: Vec::with_capacity(init_slots),
            overflow_acts: FxHashMap::default(),
            slot_legal_u8: Vec::with_capacity(init_slots),
            active: Vec::with_capacity(init_slots),
            free: Vec::with_capacity(init_slots),
            rng: SplitMix64::new(seed),
            picked_slots: Vec::new(),
            out_act_offs: Vec::new(),
            push_items: Vec::new(),
            advised_slots_ptr: 0,
            advised_slots_cap: 0,
        };
        this.maybe_advise_hugepage();
        this
    }

    #[inline]
    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.active.len()
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.active.is_empty()
    }

    fn maybe_advise_hugepage(&mut self) {
        let ptr_val = self.slots.as_mut_ptr();
        let cap = self.slots.capacity();
        let addr = ptr_val as usize;
        if addr != self.advised_slots_ptr || cap != self.advised_slots_cap {
            advise_hugepage_slice(ptr_val, cap);
            self.advised_slots_ptr = addr;
            self.advised_slots_cap = cap;
        }
    }

    /// Reserves backing storage for `need_new` additional slots while capping geometric doubling
    /// at `self.capacity + 4096` so a `2M`-slot reservoir never overshoots into a `22.5 GB`
    /// reallocation when a final game pushes slightly past `capacity`.
    fn ensure_slot_capacity(&mut self, need_new: usize) {
        let needed = self.slots.len().checked_add(need_new).expect("reservoir slot count overflow");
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
        if self.slot_legal_u8.capacity() < target_cap {
            self.slot_legal_u8.reserve_exact(target_cap - self.slot_legal_u8.len());
        }
        self.maybe_advise_hugepage();
    }

    /// Inserts a single decision into a freed slot (zero realloc) or appends a new slab slot.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn push(&mut self, tokens: &[u16], actions: &[i8], meta: ReservoirDecisionMeta) {
        debug_assert_eq!(tokens.len(), TOKEN_ELEMS_V71, "token slice must be 2496 u16s");
        debug_assert_eq!(
            actions.len(),
            usize::from(meta.legal_u8) * ACTION_WIDTH,
            "actions length must match legal_u8 * 16"
        );
        if let Some(slot_u32) = self.free.pop() {
            let slot = slot_u32 as usize;
            self.slot_legal_u8[slot] = meta.legal_u8;
            if usize::from(meta.legal_u8) > INLINE_ACT_ROWS {
                self.overflow_acts.insert(slot_u32, actions.into());
            } else {
                debug_assert!(
                    !self.overflow_acts.contains_key(&slot_u32),
                    "reused slot {slot_u32} still had stale overflow actions"
                );
            }
            // SAFETY: `slot < self.slots.len()` is a valid exclusively owned slot.
            unsafe {
                write_slot_fields(self.slots.as_mut_ptr().add(slot), tokens, actions, meta);
            }
            self.active.push(slot_u32);
        } else {
            let slot = self.slots.len();
            assert!(slot <= u32::MAX as usize, "reservoir exceeded u32::MAX slots");
            let slot_u32 = slot as u32;
            self.ensure_slot_capacity(1);
            self.slot_legal_u8.push(meta.legal_u8);
            if usize::from(meta.legal_u8) > INLINE_ACT_ROWS {
                self.overflow_acts.insert(slot_u32, actions.into());
            }
            // SAFETY: `ensure_slot_capacity(1)` reserved capacity for `slot`; `write_slot_fields`
            // initializes every field before `set_len(slot + 1)`.
            unsafe {
                write_slot_fields(self.slots.as_mut_ptr().add(slot), tokens, actions, meta);
                self.slots.set_len(slot + 1);
            }
            self.active.push(slot_u32);
        }
    }

    /// Inserts a batch of prepared games into the reservoir using a deterministic 2-phase
    /// lock-free scatter:
    /// - Phase 1 (sequential): pops strictly unique `slot_u32` indices from `self.free` (or grows
    ///   `self.slots` in one shot), populates `slot_legal_u8`, and stores any rare `legal_u8 > 16`
    ///   overflow action buffers.
    /// - Phase 2 (parallel across up to 8 threads when `total_decs >= 2048` and `pool` provided):
    ///   scatters tokens, inline actions, and metadata directly into disjoint `self.slots[slot]`.
    /// - Phase 3: commits `self.slots.len()` and appends `slot_u32`s to `self.active` in exact
    ///   sequential decision order (100% bit-identical to calling [`Self::push`] one by one).
    pub(crate) fn push_batch(
        &mut self,
        games: &[PushGameSlice<'_>],
        pool: Option<&rayon::ThreadPool>,
    ) {
        let total_decs: usize =
            games.iter().map(|gs| gs.game.meta.len().saturating_sub(gs.dec_start)).sum();
        if total_decs == 0 {
            return;
        }

        // Validate input slice bounds before mutating freelist so Phase 2 is infallible.
        for gs in games {
            let g = gs.game;
            let n_dec = g.meta.len();
            assert_eq!(
                g.tokens_bf16.len(),
                n_dec * TOKEN_ELEMS_V71,
                "prepared game token buffer length mismatch"
            );
            assert_eq!(g.offsets_u32.len(), n_dec, "prepared game offsets length mismatch");
            let act_rows = g.actions_i8.len() / ACTION_WIDTH;
            for d in gs.dec_start..n_dec {
                let off = g.offsets_u32[d] as usize;
                let lc = usize::from(g.meta[d].legal_u8);
                assert!(
                    off + lc <= act_rows,
                    "prepared game action slice out of bounds: off={off} lc={lc} act_rows={act_rows}"
                );
            }
        }

        // Phase 1: assign strictly unique `slot_u32`s in exact sequential order.
        let from_free = self.free.len().min(total_decs);
        let need_new = total_decs - from_free;
        let old_slots_len = self.slots.len();
        let new_slots_len = old_slots_len.checked_add(need_new).expect("reservoir slot overflow");
        assert!(new_slots_len <= u32::MAX as usize, "reservoir exceeded u32::MAX slots");

        if need_new > 0 {
            self.ensure_slot_capacity(need_new);
            self.slot_legal_u8.resize(new_slots_len, 0);
        }
        self.active.reserve(total_decs);
        self.push_items.clear();
        self.push_items.reserve(total_decs);

        let mut next_new_slot = old_slots_len as u32;
        for (gi, gs) in games.iter().enumerate() {
            let g = gs.game;
            let n_dec = g.meta.len();
            for d in gs.dec_start..n_dec {
                let slot_u32 = if let Some(s) = self.free.pop() {
                    s
                } else {
                    let s = next_new_slot;
                    next_new_slot += 1;
                    s
                };
                let m_d = g.meta[d];
                let lc = usize::from(m_d.legal_u8);
                self.slot_legal_u8[slot_u32 as usize] = m_d.legal_u8;
                if lc > INLINE_ACT_ROWS {
                    let act_off = g.offsets_u32[d] as usize;
                    let act_slice =
                        &g.actions_i8[act_off * ACTION_WIDTH..(act_off + lc) * ACTION_WIDTH];
                    self.overflow_acts.insert(slot_u32, act_slice.into());
                } else {
                    debug_assert!(
                    !self.overflow_acts.contains_key(&slot_u32),
                    "reused slot {slot_u32} still had stale overflow actions"
                );
                }
                self.push_items.push(PushItem {
                    game_idx: gi as u32,
                    dec_idx: d as u32,
                    slot_u32,
                });
            }
        }
        debug_assert_eq!(next_new_slot as usize, new_slots_len);
        debug_assert_eq!(self.push_items.len(), total_decs);

        #[cfg(debug_assertions)]
        {
            let mut seen =
                rustc_hash::FxHashSet::with_capacity_and_hasher(total_decs, Default::default());
            for it in &self.push_items {
                debug_assert!(
                    (it.slot_u32 as usize) < new_slots_len,
                    "push_batch slot {} out of bounds (len={new_slots_len})",
                    it.slot_u32
                );
                debug_assert!(seen.insert(it.slot_u32), "duplicate slot_u32 in push_batch");
            }
        }

        // Phase 2: scatter-copy into disjoint `self.slots[slot_u32]`.
        let slots_ptr = SyncSlotsPtr(self.slots.as_mut_ptr());
        let items: &[PushItem] = &self.push_items;

        let scatter_slice = |sub: &[PushItem]| {
            let base = slots_ptr;
            for (idx, item) in sub.iter().enumerate() {
                #[cfg(target_arch = "x86_64")]
                if idx + 2 < sub.len() {
                    let pf_slot = sub[idx + 2].slot_u32 as usize;
                    // SAFETY: `pf_slot < new_slots_len <= slots.capacity()`.
                    unsafe {
                        let p = base.0.add(pf_slot).cast::<i8>();
                        core::arch::x86_64::_mm_prefetch(p, core::arch::x86_64::_MM_HINT_T0);
                        core::arch::x86_64::_mm_prefetch(
                            p.add(4992),
                            core::arch::x86_64::_MM_HINT_T0,
                        );
                    }
                }
                let g = games[item.game_idx as usize].game;
                let d = item.dec_idx as usize;
                let m_d = g.meta[d];
                let lc = usize::from(m_d.legal_u8);
                let tok = &g.tokens_bf16[d * TOKEN_ELEMS_V71..(d + 1) * TOKEN_ELEMS_V71];
                let act_off = g.offsets_u32[d] as usize;
                let act = &g.actions_i8[act_off * ACTION_WIDTH..(act_off + lc) * ACTION_WIDTH];
                // SAFETY: Every `item.slot_u32` is strictly unique and `< new_slots_len <=
                // slots.capacity()`, and no `&self.slots` slice reference exists during Phase 2.
                unsafe {
                    write_slot_fields(base.0.add(item.slot_u32 as usize), tok, act, m_d);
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

        // Phase 3: commit initialized new slots and append indices to `active`.
        // SAFETY: Phase 2 initialized every newly assigned slot in `old_slots_len..new_slots_len`.
        unsafe {
            self.slots.set_len(new_slots_len);
        }
        self.active.extend(self.push_items.iter().map(|it| it.slot_u32));
    }

    /// Uniformly swap-removes up to `chunk_decisions` slots without exceeding `max_action_rows`
    /// into a caller-supplied (typically recycled) [`EncodedV71Chunk`].
    ///
    /// - Phase 1 (sequential, L3-resident): runs the exact `SplitMix64` RNG draw and checks
    ///   `slot_legal_u8` against `max_action_rows` without touching the `11 GB` slot slab.
    /// - Phase 2 (parallel across up to 8 threads when `n_dec >= 2048` and `pool` provided):
    ///   gathers tokens, actions, and metadata directly into uninitialized spare capacity of
    ///   `dst` (zero reallocations and zero redundant `memset(0)` once warmed up).
    /// - Phase 3: returns popped slots to `self.free` and removes popped `overflow_acts` keys.
    #[allow(clippy::too_many_arguments, reason = "internal v7.1 reservoir chunk pop contract")]
    pub(crate) fn pop_chunk_into(
        &mut self,
        dst: &mut EncodedV71Chunk,
        chunk_decisions: usize,
        max_action_rows: usize,
        games_consumed: usize,
        games_skipped: usize,
        next_game_cursor: usize,
        pool: Option<&rayon::ThreadPool>,
    ) -> Result<(), String> {
        // Phase 1 (sequential, L3-resident): deterministic RNG draw + action offset prefix sum.
        let take_cap = chunk_decisions.min(self.active.len());
        self.picked_slots.clear();
        self.out_act_offs.clear();
        self.picked_slots.reserve(take_cap);
        self.out_act_offs.reserve(take_cap);

        let mut cur_act_rows = 0usize;
        while self.picked_slots.len() < chunk_decisions && !self.active.is_empty() {
            let pos = self.rng.gen_range(self.active.len());
            let slot_u32 = self.active[pos];
            let lc = usize::from(self.slot_legal_u8[slot_u32 as usize]);
            if cur_act_rows + lc > max_action_rows {
                if self.picked_slots.is_empty() {
                    return Err(format!(
                        "single decision requires {lc} action rows, exceeds max_action_rows={max_action_rows}"
                    ));
                }
                break;
            }
            self.active.swap_remove(pos);
            self.picked_slots.push(slot_u32);
            self.out_act_offs.push(cur_act_rows as u32);
            cur_act_rows += lc;
        }

        let n_dec = self.picked_slots.len();
        let total_act_rows = cur_act_rows;

        if n_dec == 0 {
            dst.clear_reuse();
            dst.games_consumed = games_consumed;
            dst.games_skipped = games_skipped;
            dst.next_game_cursor = next_game_cursor;
            dst.next_decision_offset = 0;
            return Ok(());
        }

        // Phase 2: prepare recycled `dst` buffers (zero realloc, zero memset once warmed up)
        // and gather disjoint slices into `spare_capacity_mut()`.
        prepare_vec_uninit(&mut dst.tokens_bf16, n_dec * TOKEN_ELEMS_V71);
        prepare_vec_uninit(&mut dst.actions_i8, total_act_rows * ACTION_WIDTH);
        prepare_vec_uninit(&mut dst.offsets_u32, n_dec);
        prepare_vec_uninit(&mut dst.legal_u8, n_dec);
        prepare_vec_uninit(&mut dst.chosen_u8, n_dec);
        prepare_vec_uninit(&mut dst.soft_target4_f32, n_dec * 4);
        prepare_vec_uninit(&mut dst.final_rank_u8, n_dec);
        prepare_vec_uninit(&mut dst.actor_weight_f32, n_dec);
        prepare_vec_uninit(&mut dst.forced_u8, n_dec);
        prepare_vec_uninit(&mut dst.b1_owner_u8, n_dec * TILE_FACES);
        prepare_vec_uninit(&mut dst.b2a_tenpai_u8, n_dec * 3);
        prepare_vec_uninit(&mut dst.b2b_waits_u64, n_dec * 3);
        prepare_vec_uninit(&mut dst.b3_delta_f32, n_dec);
        prepare_vec_uninit(&mut dst.b3_outcome_u8, n_dec);
        #[cfg(test)]
        prepare_vec_uninit(&mut dst.game_ids, n_dec);

        {
            let slots: &[ReservoirSlot] = &self.slots;
            let overflow_acts = &self.overflow_acts;
            let picked: &[u32] = &self.picked_slots;
            let offs: &[u32] = &self.out_act_offs;

            let mut rem_tokens = &mut dst.tokens_bf16.spare_capacity_mut()[..n_dec * TOKEN_ELEMS_V71];
            let mut rem_actions =
                &mut dst.actions_i8.spare_capacity_mut()[..total_act_rows * ACTION_WIDTH];
            let mut rem_offsets = &mut dst.offsets_u32.spare_capacity_mut()[..n_dec];
            let mut rem_legal = &mut dst.legal_u8.spare_capacity_mut()[..n_dec];
            let mut rem_chosen = &mut dst.chosen_u8.spare_capacity_mut()[..n_dec];
            let mut rem_st4 = &mut dst.soft_target4_f32.spare_capacity_mut()[..n_dec * 4];
            let mut rem_fr = &mut dst.final_rank_u8.spare_capacity_mut()[..n_dec];
            let mut rem_aw = &mut dst.actor_weight_f32.spare_capacity_mut()[..n_dec];
            let mut rem_frc = &mut dst.forced_u8.spare_capacity_mut()[..n_dec];
            let mut rem_b1 = &mut dst.b1_owner_u8.spare_capacity_mut()[..n_dec * TILE_FACES];
            let mut rem_b2a = &mut dst.b2a_tenpai_u8.spare_capacity_mut()[..n_dec * 3];
            let mut rem_b2b = &mut dst.b2b_waits_u64.spare_capacity_mut()[..n_dec * 3];
            let mut rem_b3d = &mut dst.b3_delta_f32.spare_capacity_mut()[..n_dec];
            let mut rem_b3o = &mut dst.b3_outcome_u8.spare_capacity_mut()[..n_dec];
            #[cfg(test)]
            let mut rem_gid = &mut dst.game_ids.spare_capacity_mut()[..n_dec];

            if n_dec >= PAR_THRESHOLD
                && let Some(tp) = pool
                && tp.current_num_threads() > 1
            {
                let groups = tp.current_num_threads().min(MAX_PAR_GROUPS);
                let step = n_dec.div_ceil(groups);
                tp.scope(|scope| {
                    let mut lo = 0usize;
                    while lo < n_dec {
                        let hi = (lo + step).min(n_dec);
                        let cnt = hi - lo;
                        let act_lo = offs[lo] as usize;
                        let act_hi = if hi < n_dec { offs[hi] as usize } else { total_act_rows };
                        let act_cnt = act_hi - act_lo;

                        let (tok_g, r) = rem_tokens.split_at_mut(cnt * TOKEN_ELEMS_V71);
                        rem_tokens = r;
                        let (act_g, r) = rem_actions.split_at_mut(act_cnt * ACTION_WIDTH);
                        rem_actions = r;
                        let (off_g, r) = rem_offsets.split_at_mut(cnt);
                        rem_offsets = r;
                        let (leg_g, r) = rem_legal.split_at_mut(cnt);
                        rem_legal = r;
                        let (ch_g, r) = rem_chosen.split_at_mut(cnt);
                        rem_chosen = r;
                        let (st4_g, r) = rem_st4.split_at_mut(cnt * 4);
                        rem_st4 = r;
                        let (fr_g, r) = rem_fr.split_at_mut(cnt);
                        rem_fr = r;
                        let (aw_g, r) = rem_aw.split_at_mut(cnt);
                        rem_aw = r;
                        let (frc_g, r) = rem_frc.split_at_mut(cnt);
                        rem_frc = r;
                        let (b1_g, r) = rem_b1.split_at_mut(cnt * TILE_FACES);
                        rem_b1 = r;
                        let (b2a_g, r) = rem_b2a.split_at_mut(cnt * 3);
                        rem_b2a = r;
                        let (b2b_g, r) = rem_b2b.split_at_mut(cnt * 3);
                        rem_b2b = r;
                        let (b3d_g, r) = rem_b3d.split_at_mut(cnt);
                        rem_b3d = r;
                        let (b3o_g, r) = rem_b3o.split_at_mut(cnt);
                        rem_b3o = r;
                        #[cfg(test)]
                        let gid_g = {
                            let (g, r) = rem_gid.split_at_mut(cnt);
                            rem_gid = r;
                            g
                        };

                        let slice_slots = &picked[lo..hi];
                        let slice_offs = &offs[lo..hi];
                        let part = GatherDstSlices {
                            tokens: tok_g,
                            actions: act_g,
                            offsets: off_g,
                            legal: leg_g,
                            chosen: ch_g,
                            soft_target4: st4_g,
                            final_rank: fr_g,
                            actor_weight: aw_g,
                            forced: frc_g,
                            b1_owner: b1_g,
                            b2a_tenpai: b2a_g,
                            b2b_waits: b2b_g,
                            b3_delta: b3d_g,
                            b3_outcome: b3o_g,
                            #[cfg(test)]
                            game_ids: gid_g,
                        };
                        scope.spawn(move |_| {
                            gather_range(slots, overflow_acts, slice_slots, slice_offs, act_lo, part);
                        });

                        lo = hi;
                    }
                    debug_assert!(
                        rem_tokens.is_empty(),
                        "unwritten token tail in parallel gather: {}",
                        rem_tokens.len()
                    );
                    debug_assert!(
                        rem_actions.is_empty(),
                        "unwritten action tail in parallel gather: {}",
                        rem_actions.len()
                    );
                    debug_assert!(
                        rem_offsets.is_empty(),
                        "unwritten offsets tail in parallel gather: {}",
                        rem_offsets.len()
                    );
                });
            } else {
                gather_range(
                    slots,
                    overflow_acts,
                    picked,
                    offs,
                    0,
                    GatherDstSlices {
                        tokens: rem_tokens,
                        actions: rem_actions,
                        offsets: rem_offsets,
                        legal: rem_legal,
                        chosen: rem_chosen,
                        soft_target4: rem_st4,
                        final_rank: rem_fr,
                        actor_weight: rem_aw,
                        forced: rem_frc,
                        b1_owner: rem_b1,
                        b2a_tenpai: rem_b2a,
                        b2b_waits: rem_b2b,
                        b3_delta: rem_b3d,
                        b3_outcome: rem_b3o,
                        #[cfg(test)]
                        game_ids: rem_gid,
                    },
                );
            }
        }

        // SAFETY: Phase 2 initialized every element across `[0..n_dec)` and `[0..total_act_rows)`.
        unsafe {
            dst.tokens_bf16.set_len(n_dec * TOKEN_ELEMS_V71);
            dst.actions_i8.set_len(total_act_rows * ACTION_WIDTH);
            dst.offsets_u32.set_len(n_dec);
            dst.legal_u8.set_len(n_dec);
            dst.chosen_u8.set_len(n_dec);
            dst.soft_target4_f32.set_len(n_dec * 4);
            dst.final_rank_u8.set_len(n_dec);
            dst.actor_weight_f32.set_len(n_dec);
            dst.forced_u8.set_len(n_dec);
            dst.b1_owner_u8.set_len(n_dec * TILE_FACES);
            dst.b2a_tenpai_u8.set_len(n_dec * 3);
            dst.b2b_waits_u64.set_len(n_dec * 3);
            dst.b3_delta_f32.set_len(n_dec);
            dst.b3_outcome_u8.set_len(n_dec);
            #[cfg(test)]
            dst.game_ids.set_len(n_dec);
        }

        dst.games_consumed = games_consumed;
        dst.games_skipped = games_skipped;
        dst.next_game_cursor = next_game_cursor;
        dst.next_decision_offset = 0;

        // Phase 3: return all popped slots to freelist and remove popped overflow action entries.
        self.free.extend_from_slice(&self.picked_slots);
        if !self.overflow_acts.is_empty() {
            for &slot_u32 in &self.picked_slots {
                if usize::from(self.slot_legal_u8[slot_u32 as usize]) > INLINE_ACT_ROWS {
                    self.overflow_acts.remove(&slot_u32);
                }
            }
        }

        Ok(())
    }

    /// Convenience wrapper allocating a fresh [`EncodedV71Chunk`] and delegating to
    /// [`Self::pop_chunk_into`].
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn pop_chunk(
        &mut self,
        chunk_decisions: usize,
        max_action_rows: usize,
        games_consumed: usize,
        games_skipped: usize,
        next_game_cursor: usize,
    ) -> Result<EncodedV71Chunk, String> {
        let take_cap = chunk_decisions.min(self.active.len());
        let mut chunk =
            EncodedV71Chunk::with_capacity(take_cap, max_action_rows.min(take_cap * 16).max(16));
        self.pop_chunk_into(
            &mut chunk,
            chunk_decisions,
            max_action_rows,
            games_consumed,
            games_skipped,
            next_game_cursor,
            None,
        )?;
        Ok(chunk)
    }
}

#[cfg(test)]
mod tests {
    use rustc_hash::FxHashSet;

    use super::*;

    fn make_dummy_decision(
        game_id: usize,
        dec_in_game: usize,
        legal: u8,
    ) -> ([u16; TOKEN_ELEMS_V71], Vec<i8>, ReservoirDecisionMeta) {
        let mut toks = [0u16; TOKEN_ELEMS_V71];
        toks[0] = game_id as u16;
        toks[1] = dec_in_game as u16;
        toks[TOKEN_ELEMS_V71 - 1] = ((game_id * 31 + dec_in_game * 17) & 0xFFFF) as u16;
        let mut acts = vec![0i8; usize::from(legal) * ACTION_WIDTH];
        for r in 0..usize::from(legal) {
            acts[r * ACTION_WIDTH] = r as i8;
            acts[r * ACTION_WIDTH + ACTION_WIDTH - 1] = ((game_id + dec_in_game + r) % 127) as i8;
        }
        let p0 = 0.1 + 0.05 * ((game_id % 5) as f32);
        let p1 = 0.2;
        let p2 = 0.3;
        let p3 = 1.0 - p0 - p1 - p2;
        let mut b1 = [255u8; TILE_FACES];
        b1[dec_in_game % TILE_FACES] = (game_id % 4) as u8;
        let meta = ReservoirDecisionMeta {
            legal_u8: legal,
            chosen_u8: (dec_in_game % usize::from(legal)) as u8,
            soft_target4: [p0, p1, p2, p3],
            final_rank_u8: (game_id % 4) as u8,
            actor_weight_f32: 0.5 + 0.25 * ((game_id % 5) as f32),
            forced_u8: u8::from(legal == 1),
            b1_owner_u8: b1,
            b2a_tenpai_u8: [(game_id & 1) as u8, ((dec_in_game >> 1) & 1) as u8, 0],
            b2b_waits_u64: [
                1u64 << (game_id % 34),
                1u64 << (dec_in_game % 34),
                0,
            ],
            b3_delta_f32: ((game_id as i32 % 11) - 5) as f32 * 0.1,
            b3_outcome_u8: (dec_in_game % 4) as u8,
            game_id,
        };
        (toks, acts, meta)
    }

    fn make_prepared_game(game_id: usize, n_decs: usize, legal_fn: impl Fn(usize) -> u8) -> PreparedGameV71 {
        let mut tokens_bf16 = Vec::with_capacity(n_decs * TOKEN_ELEMS_V71);
        let mut actions_i8 = Vec::new();
        let mut offsets_u32 = Vec::with_capacity(n_decs);
        let mut meta = Vec::with_capacity(n_decs);
        let mut cur_act = 0u32;
        for d in 0..n_decs {
            let lc = legal_fn(d);
            let (toks, acts, m) = make_dummy_decision(game_id, d, lc);
            tokens_bf16.extend_from_slice(&toks);
            actions_i8.extend_from_slice(&acts);
            offsets_u32.push(cur_act);
            cur_act += u32::from(lc);
            meta.push(m);
        }
        PreparedGameV71 {
            tokens_bf16,
            actions_i8,
            offsets_u32,
            meta,
        }
    }

    fn assert_chunks_bit_identical(a: &EncodedV71Chunk, b: &EncodedV71Chunk, label: &str) {
        assert_eq!(a.decisions(), b.decisions(), "{label}: decisions mismatch");
        assert_eq!(a.action_rows(), b.action_rows(), "{label}: action_rows mismatch");
        assert_eq!(a.tokens_bf16, b.tokens_bf16, "{label}: tokens_bf16 mismatch");
        assert_eq!(a.actions_i8, b.actions_i8, "{label}: actions_i8 mismatch");
        assert_eq!(a.offsets_u32, b.offsets_u32, "{label}: offsets_u32 mismatch");
        assert_eq!(a.legal_u8, b.legal_u8, "{label}: legal_u8 mismatch");
        assert_eq!(a.chosen_u8, b.chosen_u8, "{label}: chosen_u8 mismatch");
        assert_eq!(a.soft_target4_f32, b.soft_target4_f32, "{label}: soft_target4_f32 mismatch");
        assert_eq!(a.final_rank_u8, b.final_rank_u8, "{label}: final_rank_u8 mismatch");
        assert_eq!(a.actor_weight_f32, b.actor_weight_f32, "{label}: actor_weight_f32 mismatch");
        assert_eq!(a.forced_u8, b.forced_u8, "{label}: forced_u8 mismatch");
        assert_eq!(a.b1_owner_u8, b.b1_owner_u8, "{label}: b1_owner_u8 mismatch");
        assert_eq!(a.b2a_tenpai_u8, b.b2a_tenpai_u8, "{label}: b2a_tenpai_u8 mismatch");
        assert_eq!(a.b2b_waits_u64, b.b2b_waits_u64, "{label}: b2b_waits_u64 mismatch");
        assert_eq!(a.b3_delta_f32, b.b3_delta_f32, "{label}: b3_delta_f32 mismatch");
        assert_eq!(a.b3_outcome_u8, b.b3_outcome_u8, "{label}: b3_outcome_u8 mismatch");
        assert_eq!(a.game_ids, b.game_ids, "{label}: game_ids mismatch");
        assert_eq!(a.games_consumed, b.games_consumed, "{label}: games_consumed mismatch");
        assert_eq!(a.games_skipped, b.games_skipped, "{label}: games_skipped mismatch");
        assert_eq!(a.next_game_cursor, b.next_game_cursor, "{label}: next_game_cursor mismatch");
        assert_eq!(
            a.next_decision_offset, b.next_decision_offset,
            "{label}: next_decision_offset mismatch"
        );
    }

    #[test]
    fn reservoir_cross_game_mixing_conservation_and_eof_drain() {
        const GAMES: usize = 250;
        const DECS_PER_GAME: usize = 100;
        const TOTAL_DECS: usize = GAMES * DECS_PER_GAME;
        const RES_CAP: usize = 12_500;
        const CHUNK_DECS: usize = 1024;

        let mut res = ReservoirV71::new(RES_CAP, 0xC0FF_EE42);
        let mut seen = FxHashSet::default();
        let mut adj_total = 0usize;
        let mut adj_distinct = 0usize;
        let mut chunks_emitted = 0usize;

        for g in 0..GAMES {
            for d in 0..DECS_PER_GAME {
                let legal = ((g + d) % 10 + 1) as u8;
                let (toks, acts, meta) = make_dummy_decision(g, d, legal);
                res.push(&toks, &acts, meta);
            }
            while res.len() >= res.capacity() {
                let chunk = res.pop_chunk(CHUNK_DECS, CHUNK_DECS * 16, 1, 0, g + 1).unwrap();
                chunks_emitted += 1;
                assert_eq!(chunk.decisions(), CHUNK_DECS);
                for w in chunk.game_ids.array_windows::<2>() {
                    adj_total += 1;
                    if w[0] != w[1] {
                        adj_distinct += 1;
                    }
                }
                for i in 0..chunk.decisions() {
                    let gid = chunk.tokens_bf16[i * TOKEN_ELEMS_V71];
                    let did = chunk.tokens_bf16[i * TOKEN_ELEMS_V71 + 1];
                    assert!(
                        seen.insert((gid, did)),
                        "duplicate decision emitted: ({gid}, {did})"
                    );
                }
            }
        }

        // Drain remainder at EOF.
        while !res.is_empty() {
            let chunk = res.pop_chunk(CHUNK_DECS, CHUNK_DECS * 16, 0, 0, GAMES).unwrap();
            chunks_emitted += 1;
            for i in 0..chunk.decisions() {
                let gid = chunk.tokens_bf16[i * TOKEN_ELEMS_V71];
                let did = chunk.tokens_bf16[i * TOKEN_ELEMS_V71 + 1];
                assert!(
                    seen.insert((gid, did)),
                    "duplicate decision on EOF drain: ({gid}, {did})"
                );
            }
        }

        assert!(res.is_empty(), "reservoir must be completely drained at EOF");
        assert_eq!(seen.len(), TOTAL_DECS, "exact 1-to-1 decision conservation failed");
        assert!(chunks_emitted >= TOTAL_DECS / CHUNK_DECS);
        let distinct_ratio = adj_distinct as f64 / adj_total as f64;
        assert!(
            distinct_ratio > 0.99,
            "cross-game mixing too low: {distinct_ratio:.4} (expected > 0.99)"
        );
    }

    #[test]
    fn reservoir_respects_tight_max_action_rows_without_dropping() {
        let mut res = ReservoirV71::new(200, 7);
        for d in 0..60usize {
            let legal = ((d % 8) + 3) as u8; // 3..=10 action rows
            let (toks, acts, meta) = make_dummy_decision(d / 5, d % 5, legal);
            res.push(&toks, &acts, meta);
        }

        // Single decision exceeds max_action_rows -> explicit Err (never drop).
        let mut tiny = ReservoirV71::new(4, 1);
        let (toks, acts, meta) = make_dummy_decision(0, 0, 12);
        tiny.push(&toks, &acts, meta);
        assert!(tiny.pop_chunk(4, 5, 0, 0, 1).is_err(), "overflowing single decision must error");

        // Tight cap = 25 rows (< 60 * avg 6.5): must split cleanly into multiple chunks with 0 drops.
        let mut seen = FxHashSet::default();
        let mut n_chunks = 0usize;
        while !res.is_empty() {
            let chunk = res.pop_chunk(60, 25, 0, 0, 12).unwrap();
            n_chunks += 1;
            assert!(chunk.action_rows() <= 25, "chunk exceeded max_action_rows=25");
            assert!(!chunk.is_empty(), "chunk must make progress");
            let mut exp_off = 0u32;
            for i in 0..chunk.decisions() {
                assert_eq!(chunk.offsets_u32[i], exp_off);
                exp_off += u32::from(chunk.legal_u8[i]);
                let key = (
                    chunk.tokens_bf16[i * TOKEN_ELEMS_V71],
                    chunk.tokens_bf16[i * TOKEN_ELEMS_V71 + 1],
                );
                assert!(seen.insert(key), "duplicate key {key:?}");
            }
            assert_eq!(exp_off as usize, chunk.action_rows());
        }
        assert!(n_chunks >= 10, "expected multiple tight chunks, got {n_chunks}");
        assert_eq!(seen.len(), 60, "all 60 decisions must be conserved without drop");
    }

    #[test]
    fn reservoir_parallel_push_batch_and_pop_chunk_into_bit_identical_with_overflow_and_tight_rows()
    {
        // Exercise >= PAR_THRESHOLD (2048) decisions per push_batch and pop_chunk_into across
        // 8 Rayon threads, including overflow slots (`legal_u8 > 16`, up to 34), mid-game
        // `dec_start > 0`, tight `max_action_rows`, and recycled chunk reuse with zero realloc.
        const GAMES: usize = 96;
        const DECS_PER_GAME: usize = 160;
        const RES_CAP: usize = 6_000;
        const CHUNK_DECS: usize = 2_560; // > PAR_THRESHOLD (2048)
        // Tight enough that ~2560 decisions with avg ~9.4 rows hit the row limit early (~2300
        // decisions/chunk) while still exceeding PAR_THRESHOLD (2048) for 8-way parallel gather.
        const TIGHT_ACT_ROWS: usize = 22_000;
        const SEED: u64 = 42;

        let pool = rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();

        let games: Vec<PreparedGameV71> = (0..GAMES)
            .map(|g| {
                make_prepared_game(g, DECS_PER_GAME, |d| {
                    // Mix forced (1), typical (2..=16), and overflow (17..=34) legal counts.
                    if (g + d).is_multiple_of(19) {
                        (17 + ((g * 7 + d) % 18)) as u8
                    } else {
                        (1 + ((g * 3 + d) % 16)) as u8
                    }
                })
            })
            .collect();

        let mut seq_res = ReservoirV71::new(RES_CAP, SEED);
        let mut par_res = ReservoirV71::new(RES_CAP, SEED);

        // Pre-sized recycled chunk reused across all parallel pops.
        let mut recycled = EncodedV71Chunk::with_capacity(CHUNK_DECS, TIGHT_ACT_ROWS);
        let initial_tok_ptr = recycled.tokens_bf16.as_ptr();
        let initial_act_ptr = recycled.actions_i8.as_ptr();

        let mut chunk_idx = 0usize;
        let mut overflow_seen = 0usize;
        let mut tight_splits = 0usize;
        let mut seen_keys = FxHashSet::default();

        // Feed in multi-game batches sliced at exact capacity-crossing boundaries (matching Stage B).
        let mut g_cursor = 0usize;
        let mut first_game_dec_start = 13usize; // exercise mid-game dec_start > 0
        while g_cursor < GAMES {
            let mut batch_slices = Vec::new();
            let mut pending_decs = 0usize;
            let start_g = g_cursor;

            while g_cursor < GAMES {
                let dec_start = if first_game_dec_start > 0 {
                    let s = first_game_dec_start;
                    first_game_dec_start = 0;
                    s
                } else {
                    0
                };
                let g = &games[g_cursor];
                // Feed sequential reference decision-by-decision.
                for d in dec_start..g.meta.len() {
                    let m = g.meta[d];
                    let off = g.offsets_u32[d] as usize;
                    let lc = usize::from(m.legal_u8);
                    seq_res.push(
                        &g.tokens_bf16[d * TOKEN_ELEMS_V71..(d + 1) * TOKEN_ELEMS_V71],
                        &g.actions_i8[off * ACTION_WIDTH..(off + lc) * ACTION_WIDTH],
                        m,
                    );
                }
                batch_slices.push(PushGameSlice { game: g, dec_start });
                pending_decs += g.meta.len() - dec_start;
                g_cursor += 1;

                if par_res.len() + pending_decs >= par_res.capacity() {
                    break;
                }
            }

            // Push whole run in parallel via `push_batch`.
            par_res.push_batch(&batch_slices, Some(&pool));
            assert_eq!(seq_res.len(), par_res.len());
            assert_eq!(seq_res.active, par_res.active, "active slot table diverged after batch");

            let consumed = g_cursor - start_g;
            while seq_res.len() >= seq_res.capacity() {
                let seq_chunk = seq_res
                    .pop_chunk(CHUNK_DECS, TIGHT_ACT_ROWS, consumed, 0, g_cursor)
                    .unwrap();
                par_res
                    .pop_chunk_into(
                        &mut recycled,
                        CHUNK_DECS,
                        TIGHT_ACT_ROWS,
                        consumed,
                        0,
                        g_cursor,
                        Some(&pool),
                    )
                    .unwrap();

                assert_chunks_bit_identical(
                    &seq_chunk,
                    &recycled,
                    &format!("steady chunk {chunk_idx}"),
                );
                assert_eq!(
                    recycled.tokens_bf16.as_ptr(),
                    initial_tok_ptr,
                    "recycled chunk tokens_bf16 must not reallocate"
                );
                assert_eq!(
                    recycled.actions_i8.as_ptr(),
                    initial_act_ptr,
                    "recycled chunk actions_i8 must not reallocate"
                );
                if recycled.decisions() < CHUNK_DECS {
                    tight_splits += 1;
                }
                assert!(
                    recycled.decisions() >= PAR_THRESHOLD,
                    "steady chunk {} had {} decisions (< PAR_THRESHOLD={PAR_THRESHOLD})",
                    chunk_idx,
                    recycled.decisions()
                );
                for i in 0..recycled.decisions() {
                    if usize::from(recycled.legal_u8[i]) > INLINE_ACT_ROWS {
                        overflow_seen += 1;
                    }
                    let key = (
                        recycled.tokens_bf16[i * TOKEN_ELEMS_V71],
                        recycled.tokens_bf16[i * TOKEN_ELEMS_V71 + 1],
                    );
                    assert!(seen_keys.insert(key), "duplicate decision {key:?}");
                }
                chunk_idx += 1;
            }
        }

        // EOF drain on both reservoirs.
        while !seq_res.is_empty() {
            let seq_chunk = seq_res.pop_chunk(CHUNK_DECS, TIGHT_ACT_ROWS, 0, 0, GAMES).unwrap();
            par_res
                .pop_chunk_into(
                    &mut recycled,
                    CHUNK_DECS,
                    TIGHT_ACT_ROWS,
                    0,
                    0,
                    GAMES,
                    Some(&pool),
                )
                .unwrap();
            assert_chunks_bit_identical(&seq_chunk, &recycled, &format!("eof chunk {chunk_idx}"));
            for i in 0..recycled.decisions() {
                if usize::from(recycled.legal_u8[i]) > INLINE_ACT_ROWS {
                    overflow_seen += 1;
                }
                let key = (
                    recycled.tokens_bf16[i * TOKEN_ELEMS_V71],
                    recycled.tokens_bf16[i * TOKEN_ELEMS_V71 + 1],
                );
                assert!(seen_keys.insert(key), "duplicate decision on EOF {key:?}");
            }
            chunk_idx += 1;
        }

        assert!(par_res.is_empty());
        assert!(seq_res.overflow_acts.is_empty(), "seq overflow_acts leaked entries");
        assert!(par_res.overflow_acts.is_empty(), "par overflow_acts leaked entries");
        assert_eq!(
            seen_keys.len(),
            GAMES * DECS_PER_GAME - 13,
            "exact 1-to-1 conservation failed"
        );
        assert!(overflow_seen > 500, "expected >500 overflow (>16) slots exercised, got {overflow_seen}");
        assert!(tight_splits >= 1, "expected tight max_action_rows early breaks to be exercised");
        assert!(chunk_idx >= 5, "expected multiple parallel chunks, got {chunk_idx}");
    }
}
