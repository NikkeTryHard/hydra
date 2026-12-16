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
mod slot;
#[cfg(test)]
mod tests;

use rustc_hash::FxHashMap;

pub(crate) use chunk::EncodedV71Chunk;
use chunk::{GatherDstSlices, gather_range};
use slot::{
    INLINE_ACT_ROWS, PushItem, ReservoirSlot, SyncSlotsPtr, advise_hugepage_slice,
    prepare_vec_uninit, write_slot_fields,
};
pub(crate) use slot::{PreparedGameV71, PushGameSlice, ReservoirDecisionMeta};

use crate::mahjax_wire::{ACTION_WIDTH, TILE_FACES};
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
        let total_decs: usize = games
            .iter()
            .map(|gs| gs.game.meta.len().saturating_sub(gs.dec_start))
            .sum();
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
            assert_eq!(
                g.offsets_u32.len(),
                n_dec,
                "prepared game offsets length mismatch"
            );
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
        let new_slots_len = old_slots_len
            .checked_add(need_new)
            .expect("reservoir slot overflow");
        assert!(
            new_slots_len <= u32::MAX as usize,
            "reservoir exceeded u32::MAX slots"
        );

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
        self.active
            .extend(self.push_items.iter().map(|it| it.slot_u32));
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
    #[allow(
        clippy::too_many_arguments,
        reason = "internal v7.1 reservoir chunk pop contract"
    )]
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

            let mut rem_tokens =
                &mut dst.tokens_bf16.spare_capacity_mut()[..n_dec * TOKEN_ELEMS_V71];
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
                        let act_hi = if hi < n_dec {
                            offs[hi] as usize
                        } else {
                            total_act_rows
                        };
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
                            gather_range(
                                slots,
                                overflow_acts,
                                slice_slots,
                                slice_offs,
                                act_lo,
                                part,
                            );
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
