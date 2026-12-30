use super::chunk::{GatherDstSlices, gather_range};
use super::slot::{INLINE_ACT_ROWS, ReservoirSlot, prepare_vec_uninit};
use super::{EncodedV71Chunk, MAX_PAR_GROUPS, PAR_THRESHOLD, ReservoirV71};
use crate::mahjax_wire::{ACTION_WIDTH, TILE_FACES};
use crate::mahjax_wire_v71::TOKEN_ELEMS_V71;

impl ReservoirV71 {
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
