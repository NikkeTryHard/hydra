//! Rolling cross-game reservoir shuffle buffer and chunk builder for Hydra3 v7.1 BC streaming.
//!
//! Layout and concurrency architecture:
//! - Unified 64-byte-aligned AoS [`slot::ReservoirSlot`] (`5,376 B` = 84 cache lines) packs tokens,
//!   inline action rows (`<= 16`, covering ~99.5% of Riichi decisions with zero per-slot heap
//!   allocations), and decision metadata into a single contiguous slab backed by Linux
//!   `MADV_HUGEPAGE` transparent huge pages.
//! - A tiny `2 MB` dense `slot_legal_u8` sidecar stays L3-resident so Phase 1 of
//!   [`ReservoirV71::pop_chunk_into`] executes the exact deterministic `SplitMix64` RNG draw and
//!   prefix-sum check without touching the `11.3 GB` slot slab.
//! - Phase 2 of both [`ReservoirV71::push_batch`] and [`ReservoirV71::pop_chunk_into`] executes
//!   lock-free, bit-for-bit deterministic multi-threaded scatter/gather across disjoint slices
//!   with x86-64 software prefetching (`+2` slot lookahead).

mod chunk;
mod ingest;
mod pop;
mod slot;
#[cfg(test)]
mod tests;

use rustc_hash::FxHashMap;

pub(crate) use chunk::EncodedV71Chunk;
use slot::{INLINE_ACT_ROWS, PushItem, ReservoirSlot, advise_hugepage_slice, write_slot_fields};
pub(crate) use slot::{PreparedGameV71, PushGameSlice, ReservoirDecisionMeta};

use crate::mahjax_wire::ACTION_WIDTH;
#[cfg(test)]
use crate::mahjax_wire::TILE_FACES;
use crate::mahjax_wire_v71::TOKEN_ELEMS_V71;
use crate::rng::SplitMix64;

/// Minimum decision count required to dispatch parallel Rayon scatter/gather in Phase 2.
const PAR_THRESHOLD: usize = 2048;

/// Maximum parallel worker slices for reservoir scatter/gather (saturates DDR5 memory channels).
const MAX_PAR_GROUPS: usize = 8;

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
            // SAFETY: `self.slots` owns a live heap allocation of `cap` `ReservoirSlot` elements.
            unsafe {
                advise_hugepage_slice(ptr_val, cap);
            }
            self.advised_slots_ptr = addr;
            self.advised_slots_cap = cap;
        }
    }

    /// Reserves backing storage for `need_new` additional slots while capping geometric doubling
    /// at `self.capacity + 4096` so a `2M`-slot reservoir never overshoots into a `22.5 GB`
    /// reallocation when a final game pushes slightly past `capacity`.
    fn ensure_slot_capacity(&mut self, need_new: usize) {
        let needed = self
            .slots
            .len()
            .checked_add(need_new)
            .expect("reservoir slot count overflow");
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
            self.slot_legal_u8
                .reserve_exact(target_cap - self.slot_legal_u8.len());
        }
        self.maybe_advise_hugepage();
    }

    /// Inserts a single decision into a freed slot (zero realloc) or appends a new slab slot.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn push(&mut self, tokens: &[u16], actions: &[i8], meta: ReservoirDecisionMeta) {
        debug_assert_eq!(
            tokens.len(),
            TOKEN_ELEMS_V71,
            "token slice must be 2496 u16s"
        );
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
            assert!(
                slot <= u32::MAX as usize,
                "reservoir exceeded u32::MAX slots"
            );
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
}
