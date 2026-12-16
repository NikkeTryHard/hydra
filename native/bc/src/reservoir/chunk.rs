//! Recycled v7.1 chunk buffers and lock-free range gather from [`super::slot::ReservoirSlot`].

use std::mem::MaybeUninit;

use rustc_hash::FxHashMap;

use super::slot::{
    INLINE_ACT_ROWS, ReservoirDecisionMeta, ReservoirSlot, advise_hugepage_slice,
    write_uninit_slice,
};
use crate::mahjax_wire::{ACTION_WIDTH, TILE_FACES};
use crate::mahjax_wire_v71::TOKEN_ELEMS_V71;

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
        // SAFETY: `tokens_bf16` owns a live allocation of `tokens_bf16.capacity()` elements.
        unsafe {
            advise_hugepage_slice(tokens_bf16.as_mut_ptr(), tokens_bf16.capacity());
        }
        let mut actions_i8 = Vec::with_capacity(max_action_rows * ACTION_WIDTH);
        // SAFETY: `actions_i8` owns a live allocation of `actions_i8.capacity()` elements.
        unsafe {
            advise_hugepage_slice(actions_i8.as_mut_ptr(), actions_i8.capacity());
        }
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
        debug_assert_eq!(
            tokens.len(),
            TOKEN_ELEMS_V71,
            "token slice must be 2496 u16s"
        );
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

pub(super) struct GatherDstSlices<'a> {
    pub tokens: &'a mut [MaybeUninit<u16>],
    pub actions: &'a mut [MaybeUninit<i8>],
    pub offsets: &'a mut [MaybeUninit<u32>],
    pub legal: &'a mut [MaybeUninit<u8>],
    pub chosen: &'a mut [MaybeUninit<u8>],
    pub soft_target4: &'a mut [MaybeUninit<f32>],
    pub final_rank: &'a mut [MaybeUninit<u8>],
    pub actor_weight: &'a mut [MaybeUninit<f32>],
    pub forced: &'a mut [MaybeUninit<u8>],
    pub b1_owner: &'a mut [MaybeUninit<u8>],
    pub b2a_tenpai: &'a mut [MaybeUninit<u8>],
    pub b2b_waits: &'a mut [MaybeUninit<u64>],
    pub b3_delta: &'a mut [MaybeUninit<f32>],
    pub b3_outcome: &'a mut [MaybeUninit<u8>],
    #[cfg(test)]
    pub game_ids: &'a mut [MaybeUninit<usize>],
}

pub(super) fn gather_range(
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
