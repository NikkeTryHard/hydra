"""ForkRuntime: views, actor/bootstrap input prep, cohort stepping, target extraction."""

from __future__ import annotations

from typing import Any

import jax
import numpy as np

from ..init_state import (
    _get_desc_bk_np,
    _get_tok_pad128_u16,
)
from ..league_metrics_helpers import (
    _put_tuple,
)
from ..raw_unpack_split import (
    _prefetch_d2h,
)


class ForkRuntime:
    def __init__(
        self,
        trainer: Any,
        pool: Any,
        *,
        Bc: int,
        k_br: int,
        use_delta_p: bool,
        use_stop_kyoku: bool,
        n_rem: int,
        eye4_np: np.ndarray,
        is_native_pool: bool,
        cached_fviews: dict[int, dict[str, Any]],
        use_skip_compact_fork: bool,
        fork_actor_flat_fn: Any,
        actor_ema_inf: Any,
        privq_boot_inf: Any,
        fork_prof_by_c: dict[int, np.ndarray | None],
        fork_u4_lane_by_c: dict[int, np.ndarray | None],
        use_ban_rii_dama: bool,
        fork_aivat_kw: dict[str, Any],
    ) -> None:
        self.trainer = trainer
        self.pool = pool
        self.Bc = Bc
        self.k_br = k_br
        self.use_delta_p = use_delta_p
        self.use_stop_kyoku = use_stop_kyoku
        self.n_rem = n_rem
        self.eye4_np = eye4_np
        self.is_native_pool = is_native_pool
        self.cached_fviews = cached_fviews
        self.use_skip_compact_fork = use_skip_compact_fork
        self.fork_actor_flat_fn = fork_actor_flat_fn
        self.actor_ema_inf = actor_ema_inf
        self.privq_boot_inf = privq_boot_inf
        self.fork_prof_by_c = fork_prof_by_c
        self.fork_u4_lane_by_c = fork_u4_lane_by_c
        self.use_ban_rii_dama = use_ban_rii_dama
        self.fork_aivat_kw = fork_aivat_kw
        self.fork_acts_buf = np.zeros((Bc,), dtype=np.int32)

    def fviews(self, c: int) -> dict[str, Any]:
        return self.cached_fviews[c] if self.is_native_pool else self.pool.views(c)

    def prep_fork_actor_in(
        self, c: int, b_len: int, dama_lane_c: np.ndarray, hero_seat_c: np.ndarray
    ) -> Any:
        vf = self.fviews(c)
        fp_c = self.fork_prof_by_c.get(c)
        if fp_c is not None:
            self.trainer._stamp_multi_utility_views(
                vf, fp_c, n_rows=min(b_len, int(fp_c.shape[0])), stamp_priv=False
            )
        if self.use_ban_rii_dama:
            cur_actor_seat = np.asarray(vf["actor_seat"][:b_len], dtype=np.int32)
            ban_rii_np = dama_lane_c[:b_len] & (cur_actor_seat == hero_seat_c[:b_len])
        else:
            ban_rii_np = np.zeros((b_len,), dtype=np.bool_)
        if self.fork_actor_flat_fn is not None:
            return _put_tuple(
                (self.pool.pack_slice_actor_flat_u32(c, b_len), ban_rii_np), self.trainer._sharding
            )
        raw: tuple[Any, ...] = (
            _get_tok_pad128_u16(vf)[:b_len],
            vf["events_u32"][:b_len],
            np.asarray(vf["event_lens"], dtype=np.int32)[:b_len],
            _get_desc_bk_np(vf)[:b_len],
            np.asarray(vf["legal_counts"], dtype=np.int32)[:b_len],
            ban_rii_np,
        )
        if self.trainer._has_tok_ext and ("tok_ext_u16" in vf):
            raw = raw + (vf["tok_ext_u16"][:b_len],)
            if self.trainer._has_cand_feat and ("cand_feat_u16" in vf):
                raw = raw + (vf["cand_feat_u16"][:b_len],)
        return _put_tuple(raw, self.trainer._sharding)

    def launch_fork_actor_in(self, inp: Any) -> jax.Array:
        if self.fork_actor_flat_fn is not None:
            ch_d = self.fork_actor_flat_fn(self.actor_ema_inf, inp[0], inp[1])
        else:
            _, ch_d = self.trainer._fork_actor_step(self.actor_ema_inf, *inp)
        _prefetch_d2h(ch_d)
        return ch_d

    def prep_fork_boot(self, c: int, b_len: int, hero_seat_sub: np.ndarray) -> tuple[Any, ...]:
        vend = self.fviews(c)
        fp_c = self.fork_prof_by_c.get(c)
        if fp_c is not None:
            self.trainer._stamp_multi_utility_views(
                vend, fp_c, n_rows=min(b_len, int(fp_c.shape[0])), stamp_priv=True
            )
        raw: tuple[Any, ...] = (
            _get_tok_pad128_u16(vend)[:b_len],
            vend["priv_extra_u16"][:b_len],
            vend["events_u32"][:b_len],
            np.asarray(vend["event_lens"], dtype=np.int32)[:b_len],
            np.asarray(vend["actor_seat"], dtype=np.int32)[:b_len],
            hero_seat_sub,
        )
        has_ext_b = bool(self.trainer._has_tok_ext and ("tok_ext_u16" in vend))
        u4_lc = self.fork_u4_lane_by_c.get(c)
        if u4_lc is not None:
            if has_ext_b:
                d_b = _put_tuple(
                    raw + (vend["tok_ext_u16"][:b_len], u4_lc[:b_len]), self.trainer._sharding
                )
                return d_b
            d_b = _put_tuple(raw + (u4_lc[:b_len],), self.trainer._sharding)
            return d_b[:6] + (None, d_b[6])
        if has_ext_b:
            raw = raw + (vend["tok_ext_u16"][:b_len],)
        return _put_tuple(raw, self.trainer._sharding)

    def step_pool_fork(self, c: int, acts_arr: np.ndarray) -> None:
        if self.use_stop_kyoku:
            if self.use_skip_compact_fork:
                self.pool.step_and_encode(
                    c,
                    acts_arr,
                    False,
                    False,
                    skip_compact=True,
                    stop_at_kyoku=True,
                    **self.fork_aivat_kw,
                )
            else:
                self.pool.step_and_encode(
                    c, acts_arr, False, False, stop_at_kyoku=True, **self.fork_aivat_kw
                )
        elif self.use_skip_compact_fork:
            self.pool.step_and_encode(
                c, acts_arr, False, False, skip_compact=True, **self.fork_aivat_kw
            )
        else:
            self.pool.step_and_encode(c, acts_arr, False, False, **self.fork_aivat_kw)

    def record_done(
        self,
        vn: dict[str, Any],
        n_lanes: int,
        term_done_arr: np.ndarray,
        frozen_arr: np.ndarray,
        term_val: np.ndarray,
        h_seat: np.ndarray,
        dama_lane_arr: np.ndarray | None = None,
        u4_lane_arr: np.ndarray | None = None,
    ) -> None:
        td_sub = vn["term_done"][:n_lanes]
        if td_sub.any():
            newly = (td_sub > 0) & (~term_done_arr[:n_lanes])
            if newly.any():
                idx = np.flatnonzero(newly)
                rk = np.clip(vn["term_rank4"][idx, h_seat[idx]].astype(np.int32), 0, 3)
                if self.use_delta_p:
                    term_val[idx] = self.eye4_np[rk]
                elif u4_lane_arr is not None:
                    term_val[idx] = u4_lane_arr[idx, rk]
                else:
                    term_val[idx] = self.trainer.u4_np[rk]
                term_done_arr[idx] = True
                frozen_arr[idx] = True
        kd_sub = vn["kyoku_done"][:n_lanes]
        if dama_lane_arr is not None and (td_sub.any() or kd_sub.any()):
            dama_lane_arr[:n_lanes] &= ~((td_sub > 0) | (kd_sub > 0))
        if self.use_stop_kyoku:
            kf_sub = vn["fork_frozen"][:n_lanes] if "fork_frozen" in vn else kd_sub
            if kf_sub.any():
                frozen_arr[:n_lanes] |= kf_sub > 0

    def step_fork_cohort(
        self,
        c: int,
        ch_local: np.ndarray,
        n_lanes: int,
        term_done_arr: np.ndarray,
        frozen_arr: np.ndarray,
        term_val: np.ndarray,
        h_seat: np.ndarray,
        dama_lane_arr: np.ndarray | None = None,
    ) -> None:
        vf = self.fviews(c)
        lcs = vf["legal_counts"]
        self.fork_acts_buf.fill(0)
        alive = (~frozen_arr[:n_lanes]) & (lcs[:n_lanes] > 0)
        if alive.any():
            aidx = np.flatnonzero(alive)
            if "cand_action_id_bk" in vf:
                self.fork_acts_buf[aidx] = vf["cand_action_id_bk"][aidx, ch_local[aidx]]
            else:
                offs = vf["cand_offsets"]
                aids = vf["cand_action_id"]
                self.fork_acts_buf[aidx] = aids[offs[aidx] + ch_local[aidx]].astype(np.int32)
        self.step_pool_fork(c, self.fork_acts_buf)
        self.record_done(
            self.fviews(c),
            n_lanes,
            term_done_arr,
            frozen_arr,
            term_val,
            h_seat,
            dama_lane_arr,
            self.fork_u4_lane_by_c.get(c),
        )

    def extract_targets(
        self,
        term_done_arr: np.ndarray,
        term_val: np.ndarray,
        bv: np.ndarray,
        n_roots: int,
        u4_root_sub: np.ndarray | None = None,
    ) -> tuple[
        np.ndarray,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
    ]:
        nl = self.k_br * n_roots
        if self.use_delta_p:
            vals = np.where(term_done_arr[:nl, None], term_val[:nl], bv[:nl])
            p0 = vals[0 : nl : self.k_br]
            p1 = vals[1 : nl : self.k_br]
            dp01 = (p1 - p0).astype(np.float32)
            dg01 = (
                np.sum(dp01 * u4_root_sub, axis=-1).astype(np.float32)
                if u4_root_sub is not None
                else (dp01 @ self.trainer.u4_np).astype(np.float32)
            )
            if self.k_br == 3:
                p2 = vals[2:nl:3]
                dp02 = (p2 - p0).astype(np.float32)
                dp12 = (p2 - p1).astype(np.float32)
                dg02 = (
                    np.sum(dp02 * u4_root_sub, axis=-1).astype(np.float32)
                    if u4_root_sub is not None
                    else (dp02 @ self.trainer.u4_np).astype(np.float32)
                )
                dg12 = (
                    np.sum(dp12 * u4_root_sub, axis=-1).astype(np.float32)
                    if u4_root_sub is not None
                    else (dp12 @ self.trainer.u4_np).astype(np.float32)
                )
                return dg01, dp01, dp02, dp12, dg02, dg12
            return dg01, dp01, None, None, None, None
        vals = np.where(term_done_arr[:nl], term_val[:nl], bv[:nl])
        dg01 = (vals[1 : nl : self.k_br] - vals[0 : nl : self.k_br]).astype(np.float32)
        if self.k_br == 3:
            dg02 = (vals[2:nl:3] - vals[0:nl:3]).astype(np.float32)
            dg12 = (vals[2:nl:3] - vals[1:nl:3]).astype(np.float32)
            return dg01, None, None, None, dg02, dg12
        return dg01, None, None, None, None, None
