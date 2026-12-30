use super::slot::{INLINE_ACT_ROWS, PushItem, SyncSlotsPtr, write_slot_fields};
use super::{MAX_PAR_GROUPS, PAR_THRESHOLD, PushGameSlice, ReservoirV71};
use crate::mahjax_wire::ACTION_WIDTH;
use crate::mahjax_wire_v71::TOKEN_ELEMS_V71;

impl ReservoirV71 {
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
}
