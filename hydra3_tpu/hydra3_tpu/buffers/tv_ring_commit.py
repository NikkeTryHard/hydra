"""TerminalVerifiedRing terminal commit mixin."""

from __future__ import annotations

import numpy as np

from .host_put import _DTYPE_I8, _DTYPE_I32


class _TvRingCommitMixin:
    """Commit-stage methods for TerminalVerifiedRing."""

    def _ensure_commit_buf_cap(self, need: int) -> None:
        new_cap = max(int(need), self._commit_buf_cap * 2)
        self._commit_buf_cap = new_cap
        self._commit_tr_slots = np.empty((new_cap,), dtype=np.int32)
        self._commit_tr_dst = np.empty((new_cap,), dtype=np.int32)
        self._commit_tr_rk4 = np.empty((new_cap, 4), dtype=np.int8)
        self._commit_ho_slots = np.empty((new_cap,), dtype=np.int32)
        self._commit_ho_rk4 = np.empty((new_cap, 4), dtype=np.int8)

    def _alloc_v_dst_slots(self, n_all: int) -> np.ndarray:
        """Allocate `n_all` destination row slots across 64-row blocks.

        Uses dense linear fill while `v_fill < cap` (zero uninitialized prefix holes),
        then switches to 64-block super-tile striped allocation at steady state so
        consecutive snapshots from one finished hanchan land in distinct 64-row blocks
        while keeping per-generation dirty-block H2D sync bounded.
        """
        if n_all > self._commit_buf_cap:
            self._ensure_commit_buf_cap(n_all)
        n_blk = self._n_v_blocks
        ptr_mod = self.v_ptr % self.cap
        exp_ptr = (int(self._v_blk_order[self._v_blk_cursor]) * 64 + self._v_blk_off) % self.cap
        if self.v_fill == 0 or (
            self.v_fill < self.cap and (self._v_blk_is_shuffled or exp_ptr != ptr_mod)
        ):
            self._v_blk_order = np.arange(n_blk, dtype=np.int32)
            self._v_blk_is_shuffled = False
            self._v_blk_cursor = (ptr_mod // 64) % n_blk
            self._v_blk_off = ptr_mod % 64
        out = self._commit_tr_dst[:n_all]
        pos = 0
        rem = n_all
        cur_filled = self.v_fill
        stripe_w = min(64, max(1, n_blk // 2))
        while rem > 0:
            if cur_filled < self.cap:
                blk_id = int(self._v_blk_order[self._v_blk_cursor])
                avail = 64 - self._v_blk_off
                take = min(rem, avail, self.cap - cur_filled)
                base = blk_id * 64 + self._v_blk_off
                out[pos : pos + take] = np.arange(base, base + take, dtype=np.int32)
                self._v_dirty_blocks.add(blk_id)
                pos += take
                rem -= take
                cur_filled += take
                self._v_blk_off += take
                if self._v_blk_off >= 64:
                    self._v_blk_off = 0
                    self._v_blk_cursor += 1
                    if self._v_blk_cursor >= n_blk:
                        self._v_blk_cursor = 0
                        if cur_filled >= self.cap:
                            self._v_blk_order = self._slot_rng.permutation(n_blk).astype(np.int32)
                            self._v_blk_is_shuffled = True
            else:
                stripe_start = (self._v_blk_cursor // stripe_w) * stripe_w
                cur_w = min(stripe_w, n_blk - stripe_start)
                blk_in_stripe = self._v_blk_cursor - stripe_start
                row_off = self._v_blk_off
                take = min(rem, cur_w - blk_in_stripe)
                blks = self._v_blk_order[
                    stripe_start + blk_in_stripe : stripe_start + blk_in_stripe + take
                ]
                out[pos : pos + take] = blks * np.int32(64) + np.int32(row_off)
                self._v_dirty_blocks.update(blks.tolist())
                pos += take
                rem -= take
                blk_in_stripe += take
                if blk_in_stripe >= cur_w:
                    blk_in_stripe = 0
                    row_off += 1
                    if row_off >= 64:
                        row_off = 0
                        stripe_start += cur_w
                        if stripe_start >= n_blk:
                            stripe_start = 0
                            self._v_blk_order = self._slot_rng.permutation(n_blk).astype(np.int32)
                            self._v_blk_is_shuffled = True
                self._v_blk_cursor = stripe_start + blk_in_stripe
                self._v_blk_off = row_off
        return out

    def _write_ring_batch(
        self,
        pool_slots: np.ndarray,
        ranks_per_entry: np.ndarray,
        dst_tok: np.ndarray | tuple[np.ndarray, np.ndarray],
        dst_priv: np.ndarray,
        dst_ev: np.ndarray,
        dst_evl: np.ndarray,
        dst_desc: np.ndarray,
        dst_ret: np.ndarray,
        dst_rk4: np.ndarray,
        cur_ptr: int,
        cur_fill: int,
        ring_cap: int,
        dst_tok_ext: np.ndarray | None = None,
        dst_ch_cf: np.ndarray | None = None,
        dst_u4_act: np.ndarray | None = None,
        dst_slots: np.ndarray | None = None,
    ) -> tuple[int, int, int]:
        n_all = int(pool_slots.size)
        if n_all == 0:
            return cur_ptr, cur_fill, 0
        bridge = self._cpp_bridge
        if self.packed_tok_pub:
            is_v_ring = (
                isinstance(dst_tok, tuple)
                and len(dst_tok) == 2
                and (dst_tok[0] is self.v_tok_tile)
                and (dst_tok[1] is self.v_tok_meta)
            )
            is_u_ring = (
                isinstance(dst_tok, tuple)
                and len(dst_tok) == 2
                and (dst_tok[0] is self.u_tok_tile)
                and (dst_tok[1] is self.u_tok_meta)
            )
        else:
            is_v_ring = dst_tok is self.v_tok_pub
            is_u_ring = dst_tok is self.u_tok_pub
        if (
            bridge is not None
            and (is_v_ring or is_u_ring)
            and (
                (self._bridge_pool_bound and self._bridge_rings_bound)
                if bridge is self._bound_bridge
                else bool(bridge.is_pool_bound and bridge.is_rings_bound)
            )
        ):
            src_i32 = (
                pool_slots
                if (pool_slots.dtype == _DTYPE_I32 and pool_slots.flags.c_contiguous)
                else np.ascontiguousarray(pool_slots, dtype=np.int32)
            )
            rk4_arg = (
                ranks_per_entry
                if (
                    (ranks_per_entry.dtype == _DTYPE_I8 or ranks_per_entry.dtype == _DTYPE_I32)
                    and ranks_per_entry.flags.c_contiguous
                )
                else np.ascontiguousarray(ranks_per_entry, dtype=np.int8)
            )
            if dst_slots is not None:
                dst_i32 = (
                    dst_slots
                    if (dst_slots.dtype == _DTYPE_I32 and dst_slots.flags.c_contiguous)
                    else np.ascontiguousarray(dst_slots, dtype=np.int32)
                )
                bridge.commit_slots_direct(
                    src_i32,
                    dst_i32,
                    n_all,
                    is_u_ring,
                    rk4_arg,
                    -1,
                )
            else:
                bridge.commit_slots_direct(
                    src_i32,
                    None,
                    n_all,
                    is_u_ring,
                    rk4_arg,
                    cur_ptr,
                )
            new_ptr = (cur_ptr + n_all) % ring_cap
            new_fill = min(cur_fill + n_all, ring_cap)
            return new_ptr, new_fill, n_all
        if dst_slots is not None:
            step_n = self._block_size if self._block_size > 0 else ring_cap
            for chunk_off in range(0, n_all, step_n):
                chunk_end = min(chunk_off + step_n, n_all)
                c_slots = pool_slots[chunk_off:chunk_end]
                c_ranks = ranks_per_entry[chunk_off:chunk_end]
                c_dst = dst_slots[chunk_off:chunk_end]
                n_c = int(c_slots.size)
                seats = (self._pool_seat[c_slots].astype(np.int32)) & 3
                abs_p = (seats[:, None] + self._rel4[None, :]) & 3
                rel_r = np.take_along_axis(c_ranks, abs_p, axis=1)
                rel_oh = self._eye4[rel_r]
                u4_eff: np.ndarray | None = None
                if (
                    self.has_multi_utility
                    and (self._pool_u4_act is not None)
                    and (dst_u4_act is not None)
                ):
                    u4_eff = self._pool_u4_act[c_slots]
                    ret = u4_eff[np.arange(n_c, dtype=np.int32), rel_r[:, 0]].astype(
                        np.float32, copy=False
                    )
                else:
                    ret = self.u4[rel_r[:, 0]]
                if self.packed_tok_pub:
                    assert (
                        isinstance(dst_tok, tuple)
                        and self._pool_tok_tile is not None
                        and self._pool_tok_meta is not None
                    )
                    dst_tok[0][c_dst] = self._pool_tok_tile[c_slots]
                    dst_tok[1][c_dst] = self._pool_tok_meta[c_slots]
                else:
                    assert isinstance(dst_tok, np.ndarray)
                    dst_tok[c_dst] = self._pool_tok_pub[c_slots]
                dst_priv[c_dst] = self._pool_priv_ex[c_slots]
                dst_ev[c_dst] = self._pool_events[c_slots]
                dst_evl[c_dst] = self._pool_ev_lens[c_slots]
                dst_desc[c_dst] = self._pool_ch_desc[c_slots]
                dst_ret[c_dst] = ret
                dst_rk4[c_dst] = rel_oh
                if self.has_tok_ext:
                    assert dst_tok_ext is not None and self._pool_tok_ext is not None
                    dst_tok_ext[c_dst] = self._pool_tok_ext[c_slots]
                if self.has_cand_feat:
                    assert dst_ch_cf is not None and self._pool_ch_cf is not None
                    dst_ch_cf[c_dst] = self._pool_ch_cf[c_slots]
                if u4_eff is not None and dst_u4_act is not None:
                    dst_u4_act[c_dst] = u4_eff
            new_ptr = (cur_ptr + n_all) % ring_cap
            new_fill = min(cur_fill + n_all, ring_cap)
            return new_ptr, new_fill, n_all
        if n_all > ring_cap:
            eff_slots = pool_slots[n_all - ring_cap :]
            eff_ranks = ranks_per_entry[n_all - ring_cap :]
            wp_eff = (cur_ptr + n_all - ring_cap) % ring_cap
            n_eff = ring_cap
        else:
            eff_slots = pool_slots
            eff_ranks = ranks_per_entry
            wp_eff = cur_ptr
            n_eff = n_all

        seats = (self._pool_seat[eff_slots].astype(np.int32)) & 3
        abs_p = (seats[:, None] + self._rel4[None, :]) & 3
        rel_r = np.take_along_axis(eff_ranks, abs_p, axis=1)
        rel_oh = self._eye4[rel_r]
        u4_eff: np.ndarray | None = None
        if self.has_multi_utility and (self._pool_u4_act is not None) and (dst_u4_act is not None):
            u4_eff = self._pool_u4_act[eff_slots]
            ret = u4_eff[np.arange(n_eff, dtype=np.int32), rel_r[:, 0]].astype(
                np.float32, copy=False
            )
        else:
            ret = self.u4[rel_r[:, 0]]

        if wp_eff + n_eff <= ring_cap:
            sl = slice(wp_eff, wp_eff + n_eff)
            if self.packed_tok_pub:
                assert (
                    isinstance(dst_tok, tuple)
                    and self._pool_tok_tile is not None
                    and self._pool_tok_meta is not None
                )
                dst_tok[0][sl] = self._pool_tok_tile[eff_slots]
                dst_tok[1][sl] = self._pool_tok_meta[eff_slots]
            else:
                assert isinstance(dst_tok, np.ndarray)
                dst_tok[sl] = self._pool_tok_pub[eff_slots]
            dst_priv[sl] = self._pool_priv_ex[eff_slots]
            dst_ev[sl] = self._pool_events[eff_slots]
            dst_evl[sl] = self._pool_ev_lens[eff_slots]
            dst_desc[sl] = self._pool_ch_desc[eff_slots]
            dst_ret[sl] = ret
            dst_rk4[sl] = rel_oh
            if self.has_tok_ext:
                assert dst_tok_ext is not None and self._pool_tok_ext is not None
                dst_tok_ext[sl] = self._pool_tok_ext[eff_slots]
            if self.has_cand_feat:
                assert dst_ch_cf is not None and self._pool_ch_cf is not None
                dst_ch_cf[sl] = self._pool_ch_cf[eff_slots]
            if u4_eff is not None and dst_u4_act is not None:
                dst_u4_act[sl] = u4_eff
        else:
            n1 = ring_cap - wp_eff
            n2 = n_eff - n1
            f1, f2 = eff_slots[:n1], eff_slots[n1:]
            s1, s2 = slice(wp_eff, ring_cap), slice(0, n2)
            if self.packed_tok_pub:
                assert (
                    isinstance(dst_tok, tuple)
                    and self._pool_tok_tile is not None
                    and self._pool_tok_meta is not None
                )
                dst_tok[0][s1] = self._pool_tok_tile[f1]
                dst_tok[1][s1] = self._pool_tok_meta[f1]
                dst_tok[0][s2] = self._pool_tok_tile[f2]
                dst_tok[1][s2] = self._pool_tok_meta[f2]
            else:
                assert isinstance(dst_tok, np.ndarray)
                dst_tok[s1] = self._pool_tok_pub[f1]
                dst_tok[s2] = self._pool_tok_pub[f2]
            dst_priv[s1] = self._pool_priv_ex[f1]
            dst_ev[s1] = self._pool_events[f1]
            dst_evl[s1] = self._pool_ev_lens[f1]
            dst_desc[s1] = self._pool_ch_desc[f1]
            dst_ret[s1] = ret[:n1]
            dst_rk4[s1] = rel_oh[:n1]

            dst_priv[s2] = self._pool_priv_ex[f2]
            dst_ev[s2] = self._pool_events[f2]
            dst_evl[s2] = self._pool_ev_lens[f2]
            dst_desc[s2] = self._pool_ch_desc[f2]
            dst_ret[s2] = ret[n1:]
            dst_rk4[s2] = rel_oh[n1:]
            if self.has_tok_ext:
                assert dst_tok_ext is not None and self._pool_tok_ext is not None
                dst_tok_ext[s1] = self._pool_tok_ext[f1]
                dst_tok_ext[s2] = self._pool_tok_ext[f2]
            if self.has_cand_feat:
                assert dst_ch_cf is not None and self._pool_ch_cf is not None
                dst_ch_cf[s1] = self._pool_ch_cf[f1]
                dst_ch_cf[s2] = self._pool_ch_cf[f2]
            if u4_eff is not None and dst_u4_act is not None:
                dst_u4_act[s1] = u4_eff[:n1]
                dst_u4_act[s2] = u4_eff[n1:]

        new_ptr = (cur_ptr + n_all) % ring_cap
        new_fill = min(cur_fill + n_all, ring_cap)
        return new_ptr, new_fill, n_all

    def commit_terminals(self, cohort: int, term_done: np.ndarray, term_rank4: np.ndarray) -> int:
        """Stamp exact terminal 4-seat ranks onto all pending snapshots of finished hanchans."""
        done_local = np.flatnonzero(term_done)
        n_done = done_local.size
        if n_done == 0:
            return 0
        base = cohort * self.Bc
        pend = self._pend_by_lane
        done_item = done_local.item

        active_g: list[int] | None = None
        if n_done == 1:
            g0 = int(done_item(0))
            if not pend[base + g0]:
                return 0
            active_g = [g0]
        else:
            for i in range(n_done):
                g_i = int(done_item(i))
                if pend[base + g_i]:
                    if active_g is None:
                        active_g = [g_i]
                    else:
                        active_g.append(g_i)
            if active_g is None:
                return 0

        ho_mask = self._heldout_mask_cohort(cohort)
        ho_item = ho_mask.item
        n_ho = 0
        n_tr = 0
        for g_loc in active_g:
            n_l = len(pend[base + g_loc])
            if ho_item(g_loc):
                n_ho += n_l
            else:
                n_tr += n_l
        max_need = max(n_ho, n_tr)
        if max_need > self._commit_buf_cap:
            self._ensure_commit_buf_cap(max_need)

        tr_slots_buf = self._commit_tr_slots
        tr_rk4_buf = self._commit_tr_rk4
        ho_slots_buf = self._commit_ho_slots
        ho_rk4_buf = self._commit_ho_rk4
        free_stack = self._free_stack
        free_top = self._free_top
        rk_item = term_rank4.item
        ho_off = 0
        tr_off = 0

        for g_loc in active_g:
            lane_slots = pend[base + g_loc]
            n_l = len(lane_slots)
            r0 = max(0, min(3, int(rk_item(g_loc, 0))))
            r1 = max(0, min(3, int(rk_item(g_loc, 1))))
            r2 = max(0, min(3, int(rk_item(g_loc, 2))))
            r3 = max(0, min(3, int(rk_item(g_loc, 3))))
            if ho_item(g_loc):
                end_h = ho_off + n_l
                if n_l == 1:
                    sl0 = lane_slots[0]
                    ho_slots_buf[ho_off] = sl0
                    free_stack[free_top] = sl0
                    ho_rk4_buf[ho_off, 0] = r0
                    ho_rk4_buf[ho_off, 1] = r1
                    ho_rk4_buf[ho_off, 2] = r2
                    ho_rk4_buf[ho_off, 3] = r3
                else:
                    ho_slots_buf[ho_off:end_h] = lane_slots
                    free_stack[free_top : free_top + n_l] = ho_slots_buf[ho_off:end_h]
                    ho_rk4_buf[ho_off:end_h, 0] = r0
                    ho_rk4_buf[ho_off:end_h, 1] = r1
                    ho_rk4_buf[ho_off:end_h, 2] = r2
                    ho_rk4_buf[ho_off:end_h, 3] = r3
                ho_off = end_h
            else:
                end_t = tr_off + n_l
                if n_l == 1:
                    sl0 = lane_slots[0]
                    tr_slots_buf[tr_off] = sl0
                    free_stack[free_top] = sl0
                    tr_rk4_buf[tr_off, 0] = r0
                    tr_rk4_buf[tr_off, 1] = r1
                    tr_rk4_buf[tr_off, 2] = r2
                    tr_rk4_buf[tr_off, 3] = r3
                else:
                    tr_slots_buf[tr_off:end_t] = lane_slots
                    free_stack[free_top : free_top + n_l] = tr_slots_buf[tr_off:end_t]
                    tr_rk4_buf[tr_off:end_t, 0] = r0
                    tr_rk4_buf[tr_off:end_t, 1] = r1
                    tr_rk4_buf[tr_off:end_t, 2] = r2
                    tr_rk4_buf[tr_off:end_t, 3] = r3
                tr_off = end_t
            free_top += n_l
            lane_slots.clear()
        self._free_top = free_top

        committed = 0
        if ho_off > 0:
            # When resuming a smaller u_ring (e.g. 2048) into a larger unif_cap (8192),
            # a wrapped u_ptr < u_fill would overwrite [:u_fill] while advancing u_fill
            # into unwritten zero rows [u_fill:]; pin u_ptr to u_fill until dense.
            if self.u_ptr < self.u_fill < self.unif_cap:
                self.u_ptr = self.u_fill
            u_dst_tok: np.ndarray | tuple[np.ndarray, np.ndarray] = (
                (self.u_tok_tile, self.u_tok_meta)  # type: ignore[assignment]
                if self.packed_tok_pub
                else self.u_tok_pub
            )
            self.u_ptr, self.u_fill, n_u = self._write_ring_batch(
                ho_slots_buf[:ho_off],
                ho_rk4_buf[:ho_off],
                u_dst_tok,
                self.u_priv_ex,
                self.u_events,
                self.u_ev_lens,
                self.u_ch_desc,
                self.u_ret,
                self.u_rk4,
                self.u_ptr,
                self.u_fill,
                self.unif_cap,
                self.u_tok_ext,
                self.u_ch_cf,
                self.u_u4_act,
            )
            self.u_committed_total += n_u
            committed += n_u

        if tr_off > 0:
            wp_before = self.v_ptr
            v_dst_tok: np.ndarray | tuple[np.ndarray, np.ndarray] = (
                (self.v_tok_tile, self.v_tok_meta)  # type: ignore[assignment]
                if self.packed_tok_pub
                else self.v_tok_pub
            )
            v_dst_slots: np.ndarray | None = (
                self._alloc_v_dst_slots(tr_off) if self._block_size == 64 else None
            )
            self.v_ptr, self.v_fill, n_v = self._write_ring_batch(
                tr_slots_buf[:tr_off],
                tr_rk4_buf[:tr_off],
                v_dst_tok,
                self.v_priv_ex,
                self.v_events,
                self.v_ev_lens,
                self.v_ch_desc,
                self.v_ret,
                self.v_rk4,
                self.v_ptr,
                self.v_fill,
                self.cap,
                self.v_tok_ext,
                self.v_ch_cf,
                self.v_u4_act,
                dst_slots=v_dst_slots,
            )
            if self._block_size == 64:
                self.v_ptr = (
                    int(self._v_blk_order[self._v_blk_cursor]) * 64 + self._v_blk_off
                ) % self.cap
            else:
                if self._v_dirty_count == 0:
                    self._v_dirty_start = wp_before
                self._v_dirty_count = min(self._v_dirty_count + n_v, self.cap)
            self.v_committed_total += n_v
            committed += n_v

        self.verified_total += committed
        return committed
