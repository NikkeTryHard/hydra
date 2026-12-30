"""TerminalVerifiedRing host-pool capture mixin."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..config import (
    CAND_FEAT_COLS_V73,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    TOK_EXT_COLS_V73,
)
from .host_put import (
    _DTYPE_F32,
    _DTYPE_I32,
    TOK_META_ROWS,
    TOK_TILE_U32_COLS,
    _FastSerialWorker,
    _MahCuTpuPool,
)


class _TvRingCaptureMixin:
    """Capture-stage methods for TerminalVerifiedRing."""

    def select_capture_indices(
        self,
        cohort: int,
        legal_counts: np.ndarray,  # [Bc]
        call_opp: np.ndarray,  # [Bc] u8 (unused when tv_weight is provided)
        riichi_opp: np.ndarray,  # [Bc] u8 (unused when tv_weight is provided)
        hero_mask: np.ndarray | None = None,  # optional [Bc] bool
        *,
        tv_weight: np.ndarray | None = None,  # optional [Bc] f32 precomputed in C++ L1 cache
        win_legal: np.ndarray | None = None,  # optional [Bc] bool/u8
        opp_threat: np.ndarray | None = None,  # optional [Bc] bool/u8 (opp_riichi || opp_open2)
        round_id: np.ndarray | None = None,  # optional [Bc] i32 (0..11)
        scores4: np.ndarray | None = None,  # optional [Bc, 4] i32 (100-pt units)
        actor_seat: np.ndarray | None = None,  # optional [Bc] i32 (0..3)
        cb_or_still4th: np.ndarray
        | None = None,  # optional [Bc] bool (Match[38,114] | Match[38,116])
    ) -> np.ndarray:
        """Fast O(Bc) horizon-independent stratified Bernoulli draw matching CUDA v72_rl_ops.cu:2135-2171."""
        ho_mask = self._heldout_mask_cohort(cohort)
        if self.uniform_train:
            np.greater_equal(legal_counts, 2, out=self._tmp_active)
            if hero_mask is not None:
                np.bitwise_and(self._tmp_active, hero_mask, out=self._tmp_active)
            if not np.any(self._tmp_active):
                return self._empty_i32
            self._tmp_p.fill(np.float32(min(1.0, self.c_tv)))
            self._tmp_p[ho_mask] = np.float32(self.p_calib)
            self.rng.random(self.Bc, dtype=np.float32, out=self._tmp_u)
            np.less(self._tmp_u, self._tmp_p, out=self._tmp_take)
            np.bitwise_and(self._tmp_active, self._tmp_take, out=self._tmp_take)
            if not np.any(self._tmp_take):
                return self._empty_i32
            return np.flatnonzero(self._tmp_take).astype(np.int32)
        if tv_weight is not None:
            if float(self._tv_p_max) < 0.15:
                # Sparse Bernoulli fast path (<1 ms / 128 steps on Bc=512!):
                # upper-bound prefilter reduces 512 lanes to ~5 scalar candidates per step!
                u_arr = self._tmp_u
                self.rng.random(self.Bc, dtype=np.float32, out=u_arr)
                np.less(u_arr, self._tv_p_max, out=self._tmp_take)
                cand = np.flatnonzero(self._tmp_take)
                if cand.size == 0:
                    return self._empty_i32
                c_tv = self.c_tv
                p_cal = self.p_calib
                out: list[int] = []
                if hero_mask is None:
                    for idx in cand.tolist():
                        if legal_counts[idx] >= 2:
                            p_i = p_cal if ho_mask[idx] else min(1.0, c_tv * float(tv_weight[idx]))
                            if float(u_arr[idx]) < p_i:
                                out.append(idx)
                else:
                    for idx in cand.tolist():
                        if legal_counts[idx] >= 2 and hero_mask[idx]:
                            p_i = p_cal if ho_mask[idx] else min(1.0, c_tv * float(tv_weight[idx]))
                            if float(u_arr[idx]) < p_i:
                                out.append(idx)
                return np.asarray(out, dtype=np.int32) if out else self._empty_i32
            np.greater_equal(legal_counts, 2, out=self._tmp_active)
            if hero_mask is not None:
                np.bitwise_and(self._tmp_active, hero_mask, out=self._tmp_active)
            if not np.any(self._tmp_active):
                return self._empty_i32
            np.multiply(tv_weight, np.float32(self.c_tv), out=self._tmp_p)
            np.minimum(self._tmp_p, np.float32(1.0), out=self._tmp_p)
            self._tmp_p[ho_mask] = np.float32(self.p_calib)
            self.rng.random(self.Bc, dtype=np.float32, out=self._tmp_u)
            np.less(self._tmp_u, self._tmp_p, out=self._tmp_take)
            np.bitwise_and(self._tmp_active, self._tmp_take, out=self._tmp_take)
            if not np.any(self._tmp_take):
                return self._empty_i32
            return np.flatnonzero(self._tmp_take).astype(np.int32)

        active = legal_counts >= 2
        if hero_mask is not None:
            active = active & np.asarray(hero_mask, dtype=np.bool_)
        if not np.any(active):
            return np.empty((0,), dtype=np.int32)
        riichi_b = np.asarray(riichi_opp, dtype=np.bool_)
        call_b = np.asarray(call_opp, dtype=np.bool_) & (~riichi_b)
        w_t = np.ones((self.Bc,), dtype=np.float32)
        w_t += np.where(riichi_b, np.float32(7.0), np.float32(0.0))
        w_t += np.where(call_b, np.float32(5.0), np.float32(0.0))
        if opp_threat is not None:
            w_t += np.where(
                np.asarray(opp_threat, dtype=np.bool_), np.float32(5.0), np.float32(0.0)
            )
        if round_id is not None:
            rnd = np.asarray(round_id, dtype=np.int32)
            oorasu = rnd >= 6
            w_t += np.where(oorasu, np.float32(5.0), np.float32(0.0))
            if scores4 is not None and actor_seat is not None:
                south_mid = (rnd >= 4) & (~oorasu)
                if np.any(south_mid):
                    sc = np.asarray(scores4, dtype=np.int32)
                    seat = np.asarray(actor_seat, dtype=np.int32) & 3
                    hs = sc[np.arange(self.Bc), seat][:, None]
                    diffs = np.abs(sc - hs)
                    diffs[np.arange(self.Bc), seat] = 100000
                    tight = south_mid & (np.min(diffs, axis=1) <= 40)
                    w_t += np.where(tight, np.float32(3.0), np.float32(0.0))
        w_t = np.minimum(w_t, np.float32(8.0))
        if win_legal is not None:
            wl_b = np.asarray(win_legal, dtype=np.bool_)
            if cb_or_still4th is not None:
                cb_b = np.asarray(cb_or_still4th, dtype=np.bool_)
                w_t = np.where(
                    wl_b,
                    np.where(cb_b, np.maximum(w_t, np.float32(6.0)), np.float32(1.0)),
                    w_t,
                )
            else:
                w_t = np.where(wl_b, np.float32(1.0), w_t)
        p_train = np.minimum(1.0, self.c_tv * w_t)
        p_t = np.where(ho_mask, np.float32(self.p_calib), p_train)
        u_draw = self.rng.random(self.Bc)
        take = active & (u_draw < p_t)
        if not np.any(take):
            return np.empty((0,), dtype=np.int32)
        return np.flatnonzero(take).astype(np.int32)

    def store_captured_rows(
        self,
        cohort: int,
        idx: np.ndarray,  # [n_take] i32
        tok_sub: np.ndarray
        | tuple[
            np.ndarray, np.ndarray
        ],  # [n_take, 39, 128] u16 OR (tile [N,384] u32, meta [N,5,128] u16)
        priv_sub: np.ndarray,  # [n_take, 39, 16] u16
        ev_sub: np.ndarray,  # [n_take, max_events] u32
        el_sub: np.ndarray,  # [n_take] i32
        ch_desc_sub: np.ndarray,  # [n_take, 16] i8
        seat_sub: np.ndarray,  # [n_take] i8/i32
        tok_ext_sub: np.ndarray | None = None,  # [n_take, 39, 16] u16 (v7.3)
        ch_cand_feat_sub: np.ndarray | None = None,  # [n_take, 16] u16 (v7.3)
        u4_act_sub: np.ndarray | None = None,  # [n_take, 4] f32 (multi-utility)
    ) -> None:
        """Insert pre-sliced rows into flat pending pool (safe to run on dedicated FIFO worker thread)."""
        n_take = int(idx.size)
        if n_take == 0:
            return
        if u4_act_sub is not None and (not self.has_multi_utility):
            self._enable_multi_utility()
        if self._free_top < n_take:
            self._grow_pool(n_take - self._free_top)

        new_top = self._free_top - n_take
        slots = np.ascontiguousarray(self._free_stack[new_top : self._free_top][::-1])
        self._free_top = new_top
        base = cohort * self.Bc
        pend = self._pend_by_lane
        for g_i, sl_i in zip(idx.tolist(), slots.tolist()):
            pend[base + g_i].append(sl_i)

        if self.packed_tok_pub:
            assert (
                isinstance(tok_sub, tuple)
                and len(tok_sub) == 2
                and self._pool_tok_tile is not None
                and self._pool_tok_meta is not None
            )
            self._pool_tok_tile[slots] = tok_sub[0]
            self._pool_tok_meta[slots] = tok_sub[1]
        else:
            assert isinstance(tok_sub, np.ndarray)
            self._pool_tok_pub[slots] = tok_sub
        self._pool_priv_ex[slots] = priv_sub
        self._pool_events[slots] = ev_sub
        self._pool_ev_lens[slots] = el_sub
        self._pool_ch_desc[slots] = ch_desc_sub
        self._pool_seat[slots] = seat_sub.astype(np.int8, copy=False)
        if self.has_tok_ext:
            assert self._pool_tok_ext is not None
            if tok_ext_sub is not None:
                self._pool_tok_ext[slots] = tok_ext_sub
            else:
                self._pool_tok_ext[slots] = 0
        if self.has_cand_feat:
            assert self._pool_ch_cf is not None
            if ch_cand_feat_sub is not None:
                self._pool_ch_cf[slots] = ch_cand_feat_sub
            else:
                self._pool_ch_cf[slots] = 0
        if self.has_multi_utility:
            assert self._pool_u4_act is not None
            if u4_act_sub is not None:
                self._pool_u4_act[slots] = np.asarray(u4_act_sub, dtype=np.float32)
            else:
                self._pool_u4_act[slots] = self.u4[None, :]

    def _ensure_cpp_tv_scratch(self) -> None:
        """Lazily allocate one reusable `[Bc, ...]` C-contiguous scratch set for legacy fallback."""
        if (self._cpp_tv_tok_tile if self.packed_tok_pub else self._cpp_tv_tok) is not None:
            return
        bc = self.Bc
        if self.packed_tok_pub:
            self._cpp_tv_tok_tile = np.empty((bc, TOK_TILE_U32_COLS), dtype=np.uint32)
            self._cpp_tv_tok_meta = np.empty(
                (bc, TOK_META_ROWS, PUBLIC_WIRE_WIDTH), dtype=np.uint16
            )
        else:
            self._cpp_tv_tok = np.empty((bc, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.uint16)
        self._cpp_tv_priv = np.empty((bc, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.uint16)
        self._cpp_tv_ev = np.empty((bc, self.max_events), dtype=np.uint32)
        self._cpp_tv_el = np.empty((bc,), dtype=np.int32)
        self._cpp_tv_desc = np.empty((bc, 16), dtype=np.int8)
        self._cpp_tv_seat = np.empty((bc,), dtype=np.int8)
        self._cpp_tv_tok_ext = (
            np.empty((bc, SEQ_LEN, TOK_EXT_COLS_V73), dtype=np.uint16) if self.has_tok_ext else None
        )
        self._cpp_tv_ch_cf = (
            np.empty((bc, CAND_FEAT_COLS_V73), dtype=np.uint16) if self.has_cand_feat else None
        )

    def capture_uniform_cpp_into(
        self,
        pool: Any,
        cohort: int,
        ch_local: np.ndarray,  # [Bc] i32
        hero_mask: np.ndarray | None = None,  # optional [Bc] bool
        *,
        step_seed: int | None = None,
        u4_seat_prof_c: np.ndarray | None = None,  # optional [Bc, 4] i32
        mu_u4_table: np.ndarray | None = None,  # optional [K, 4] f32
    ) -> int:
        """Zero-allocation GIL-released C++ uniform TV capture directly into pending pool.

        Uses 1-copy `TvHostRingBridge.capture_uniform_direct` directly into `_pool_*` slots
        (0 intermediate scratch arrays, 0 NumPy scatters) on native `MahCuTpuPool`, with an
        atomic `-1` free-slot exhaustion grow+rebind retry and automatic legacy fallback for mocks.
        """
        if self.packed_tok_pub and (not bool(getattr(pool, "packed_tok_pub", False))):
            raise ValueError(
                "TerminalVerifiedRing(packed_tok_pub=True).capture_uniform_cpp_into requires a "
                "packed pool (pool.packed_tok_pub=True)"
            )
        if (not self.packed_tok_pub) and bool(getattr(pool, "packed_tok_pub", False)):
            raise ValueError(
                "TerminalVerifiedRing(packed_tok_pub=False).capture_uniform_cpp_into received a "
                "packed pool (pool.packed_tok_pub=True)"
            )
        ch_arg = (
            ch_local
            if (ch_local.dtype == _DTYPE_I32 and ch_local.flags.c_contiguous)
            else np.ascontiguousarray(ch_local, dtype=np.int32)
        )
        hero_arg = (
            hero_mask
            if (hero_mask is None or hero_mask.flags.c_contiguous)
            else np.ascontiguousarray(hero_mask)
        )
        seed_u64 = int(self.rng.integers(0, (1 << 63) - 1)) if step_seed is None else int(step_seed)
        bridge = self._cpp_bridge
        if (
            bridge is not None
            and (
                self._bridge_pool_bound
                if bridge is self._bound_bridge
                else bool(bridge.is_pool_bound)
            )
            and _MahCuTpuPool is not None
            and (type(pool) is _MahCuTpuPool or isinstance(pool, _MahCuTpuPool))
        ):
            if u4_seat_prof_c is not None and mu_u4_table is not None:
                if not self.has_multi_utility:
                    self._enable_multi_utility()
                prof_arg: np.ndarray | None = (
                    u4_seat_prof_c
                    if (u4_seat_prof_c.dtype == _DTYPE_I32 and u4_seat_prof_c.flags.c_contiguous)
                    else np.ascontiguousarray(u4_seat_prof_c, dtype=np.int32)
                )
                mu_arg: np.ndarray | None = (
                    mu_u4_table
                    if (mu_u4_table.dtype == _DTYPE_F32 and mu_u4_table.flags.c_contiguous)
                    else np.ascontiguousarray(mu_u4_table, dtype=np.float32)
                )
            else:
                prof_arg = None
                mu_arg = None
            gid_arr = self._cpp_tv_gid
            slot_arr = self._cpp_tv_slots
            n_sel = int(
                bridge.capture_uniform_direct(
                    pool,
                    cohort,
                    self.c_tv,
                    self.p_calib,
                    self.crn_group,
                    self.L,
                    seed_u64,
                    hero_arg,
                    ch_arg,
                    None,
                    self._free_stack,
                    self._free_top,
                    gid_arr,
                    slot_arr,
                    self.uniform_train,
                    prof_arg,
                    mu_arg,
                    True,
                )
            )
            if n_sel < 0:
                self._grow_pool(max(self.Bc, self.Bc - self._free_top))
                n_sel = int(
                    bridge.capture_uniform_direct(
                        pool,
                        cohort,
                        self.c_tv,
                        self.p_calib,
                        self.crn_group,
                        self.L,
                        seed_u64,
                        hero_arg,
                        ch_arg,
                        None,
                        self._free_stack,
                        self._free_top,
                        gid_arr,
                        slot_arr,
                        self.uniform_train,
                        prof_arg,
                        mu_arg,
                        True,
                    )
                )
                assert n_sel >= 0, (
                    f"capture_uniform_direct retry exhausted free slots "
                    f"(free_top={self._free_top}, Bc={self.Bc})"
                )
            if n_sel <= 0:
                return 0
            self._free_top -= n_sel
            base = cohort * self.Bc
            pend = self._pend_by_lane
            if n_sel == 1:
                pend[base + int(gid_arr.item(0))].append(int(slot_arr.item(0)))
            else:
                gid_item = gid_arr.item
                slot_item = slot_arr.item
                for i in range(n_sel):
                    pend[base + int(gid_item(i))].append(int(slot_item(i)))
            return n_sel

        self._ensure_cpp_tv_scratch()
        assert (
            self._cpp_tv_priv is not None
            and self._cpp_tv_ev is not None
            and self._cpp_tv_el is not None
            and self._cpp_tv_desc is not None
            and self._cpp_tv_seat is not None
        )
        if self.packed_tok_pub:
            assert self._cpp_tv_tok_tile is not None and self._cpp_tv_tok_meta is not None
            n_sel = int(
                pool.select_tv_uniform_into(
                    cohort,
                    self.c_tv,
                    self.p_calib,
                    self.crn_group,
                    self.L,
                    seed_u64,
                    self._cpp_tv_gid,
                    hero_mask=hero_arg,
                    ch_local=ch_arg,
                    out_tok_pub=None,
                    out_priv_extra=self._cpp_tv_priv,
                    out_events=self._cpp_tv_ev,
                    out_event_lens=self._cpp_tv_el,
                    out_ch_desc=self._cpp_tv_desc,
                    out_seat=self._cpp_tv_seat,
                    out_weight=self._cpp_tv_weight,
                    out_tok_ext=self._cpp_tv_tok_ext,
                    out_ch_cand_feat=self._cpp_tv_ch_cf,
                    out_tok_tile_u32=self._cpp_tv_tok_tile,
                    out_tok_meta_u16=self._cpp_tv_tok_meta,
                )
            )
        else:
            assert self._cpp_tv_tok is not None
            n_sel = int(
                pool.select_tv_uniform_into(
                    cohort,
                    self.c_tv,
                    self.p_calib,
                    self.crn_group,
                    self.L,
                    seed_u64,
                    self._cpp_tv_gid,
                    hero_mask=hero_arg,
                    ch_local=ch_arg,
                    out_tok_pub=self._cpp_tv_tok,
                    out_priv_extra=self._cpp_tv_priv,
                    out_events=self._cpp_tv_ev,
                    out_event_lens=self._cpp_tv_el,
                    out_ch_desc=self._cpp_tv_desc,
                    out_seat=self._cpp_tv_seat,
                    out_weight=self._cpp_tv_weight,
                    out_tok_ext=self._cpp_tv_tok_ext,
                    out_ch_cand_feat=self._cpp_tv_ch_cf,
                )
            )
        if n_sel <= 0:
            return 0
        idx_sub = self._cpp_tv_gid[:n_sel]
        seat_sub = self._cpp_tv_seat[:n_sel]
        u4_act_sub: np.ndarray | None = None
        if (u4_seat_prof_c is not None) and (mu_u4_table is not None):
            tv_prof_act = u4_seat_prof_c[idx_sub, seat_sub.astype(np.int32) & 3]
            u4_act_sub = mu_u4_table[tv_prof_act]
        if self.packed_tok_pub:
            assert self._cpp_tv_tok_tile is not None and self._cpp_tv_tok_meta is not None
            tok_cap_sub: np.ndarray | tuple[np.ndarray, np.ndarray] = (
                self._cpp_tv_tok_tile[:n_sel],
                self._cpp_tv_tok_meta[:n_sel],
            )
        else:
            assert self._cpp_tv_tok is not None
            tok_cap_sub = self._cpp_tv_tok[:n_sel]
        self.store_captured_rows(
            cohort,
            idx_sub,
            tok_cap_sub,
            self._cpp_tv_priv[:n_sel],
            self._cpp_tv_ev[:n_sel],
            self._cpp_tv_el[:n_sel],
            self._cpp_tv_desc[:n_sel],
            seat_sub,
            self._cpp_tv_tok_ext[:n_sel] if self._cpp_tv_tok_ext is not None else None,
            self._cpp_tv_ch_cf[:n_sel] if self._cpp_tv_ch_cf is not None else None,
            u4_act_sub,
        )
        return n_sel

    def submit_capture_uniform_cpp_into(
        self,
        worker: _FastSerialWorker | Any,
        pool: Any,
        cohort: int,
        ch_local: np.ndarray,
        hero_mask: np.ndarray | None = None,
        *,
        step_seed: int | None = None,
        u4_seat_prof_c: np.ndarray | None = None,
        mu_u4_table: np.ndarray | None = None,
    ) -> Any:
        """Submit `capture_uniform_cpp_into` onto a single-thread FIFO TV worker.

        Caller MUST join the returned future before mutating `pool.buffers(cohort)`
        (e.g. before `pool.step_and_encode(cohort, ...)`) or `u4_seat_prof_c`.
        Uses the zero-kwargs positional path on the common non-multi-utility hot loop.
        """
        if step_seed is None and u4_seat_prof_c is None and mu_u4_table is None:
            return worker.submit(self.capture_uniform_cpp_into, pool, cohort, ch_local, hero_mask)
        return worker.submit(
            self.capture_uniform_cpp_into,
            pool,
            cohort,
            ch_local,
            hero_mask,
            step_seed=step_seed,
            u4_seat_prof_c=u4_seat_prof_c,
            mu_u4_table=mu_u4_table,
        )

    def capture_step(
        self,
        cohort: int,
        tok_pub_u16: np.ndarray | tuple[np.ndarray, np.ndarray],  # [Bc, 39, 128] or (tile, meta)
        priv_extra_u16: np.ndarray,  # [Bc, 39, 16]
        events_u32: np.ndarray,  # [Bc, max_events]
        event_lens: np.ndarray,  # [Bc]
        chosen_desc_i8: np.ndarray,  # [Bc, 16]
        actor_seat: np.ndarray,  # [Bc]
        legal_counts: np.ndarray,  # [Bc]
        call_opp: np.ndarray,  # [Bc] u8
        riichi_opp: np.ndarray,  # [Bc] u8
        hero_mask: np.ndarray | None = None,  # optional [Bc] bool
        *,
        tok_ext_u16: np.ndarray | None = None,  # optional [Bc, 39, 16] u16 (v7.3)
        chosen_cand_feat_u16: np.ndarray | None = None,  # optional [Bc, 16] u16 (v7.3)
        u4_act: np.ndarray | None = None,  # optional [Bc, 4] f32 (multi-utility)
    ) -> None:
        """Horizon-independent stratified Bernoulli capture into zero-cap flat pending pool."""
        if self.packed_tok_pub:
            if not (isinstance(tok_pub_u16, tuple) and len(tok_pub_u16) == 2):
                raise ValueError(
                    "TerminalVerifiedRing(packed_tok_pub=True).capture_step expects "
                    "tok_pub_u16=(tok_tile_u32, tok_meta_u16)"
                )
        elif not isinstance(tok_pub_u16, np.ndarray):
            raise ValueError(
                "TerminalVerifiedRing(packed_tok_pub=False).capture_step expects "
                "an unpacked tok_pub_u16 ndarray"
            )
        idx = self.select_capture_indices(
            cohort, legal_counts, call_opp, riichi_opp, hero_mask=hero_mask
        )
        if idx.size == 0:
            return
        tok_sub: np.ndarray | tuple[np.ndarray, np.ndarray] = (
            (tok_pub_u16[0][idx], tok_pub_u16[1][idx])
            if isinstance(tok_pub_u16, tuple)
            else tok_pub_u16[idx]
        )
        self.store_captured_rows(
            cohort,
            idx,
            tok_sub,
            priv_extra_u16[idx],
            events_u32[idx],
            event_lens[idx],
            chosen_desc_i8[idx],
            actor_seat[idx],
            tok_ext_u16[idx] if tok_ext_u16 is not None else None,
            chosen_cand_feat_u16[idx] if chosen_cand_feat_u16 is not None else None,
            u4_act[idx] if u4_act is not None else None,
        )
