use std::ffi::c_int;
use std::mem::MaybeUninit;
use std::path::Path;
use std::ptr;
use std::sync::Arc;

use super::types::{
    EncodedV72Chunk, MAX_PAR_GROUPS, PAR_THRESHOLD, PushItemV72, PushSliceV72, ReservoirV72,
    SyncRawDecPtr, advise_hugepage_slice,
};
use crate::augment::{
    S3GuardMode, permute_raw_decision_s3_inplace, pick_s3_perm_seeded, raw_decision_s3_guard_mode,
};
use crate::decompress::read_mjai_file;
use crate::grp_eb::{PlayerWeights, clamp_actor_weight};
use crate::replay_v72::{H3BcV72RawDecision, replay_mjai_jsonl_v72};
use crate::rng::{SPLITMIX_GAMMA, SPLITMIX_MUL1, SplitMix64, splitmix64_mix};

pub(super) struct V72DecodeContext {
    pub(super) player_weights: Option<Arc<PlayerWeights>>,
    pub(super) actor_weight_min: f32,
    pub(super) actor_weight_max: f32,
    pub(super) subsample_seed: u64,
    pub(super) critic_subsample_kyoku: bool,
    pub(super) augment_mode: c_int,
    pub(super) augment_seed: u64,
}

pub(super) fn decode_and_prepare_v72_game(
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

impl ReservoirV72 {
    pub(super) fn new(capacity: usize, seed: u64) -> Self {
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
    pub(super) fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.active.len()
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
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

    pub(super) fn push_batch(
        &mut self,
        slices: &[PushSliceV72<'_>],
        pool: Option<&rayon::ThreadPool>,
    ) {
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

    pub(super) fn pop_chunk_into(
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
