"""CRN fork root preparation and candidate snapshot helpers."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..model import ParamsDict
from .boot_capability_helpers import (
    _supports_per_seat_draw_queues,
    _supports_skip_compact_cached,
)
from .init_state import (
    _get_desc_bk_np,
    _get_tok_pad128_u16,
)
from .league_metrics_helpers import (
    _put_tuple,
)
from .raw_unpack_split import (
    _prefetch_d2h,
)
from .raw_views import (
    RolloutInferParams,
)


class _CrnRootPrepareMixin:
    def _prepare_crn_fork_root(
        self,
        actor_ema_inf: RolloutInferParams | ParamsDict,
        privq_ema_inf: RolloutInferParams | ParamsDict,
        pool: Any,
        gen: int,
        num_pairs: int,
        *,
        snap_indices_np: np.ndarray | None = None,
        fork_prof_seat_np: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Materialize CRN fork cohorts and enqueue root Actor/PrivQ evals (overlaps with sweep_and_gae!)."""
        Bc = self.rl_cfg.batch_per_cohort
        P = int(num_pairs)
        k_br = 3 if self.rl_cfg.fork_triangle_k3 else 2
        use_indexed = (k_br == 3) or (snap_indices_np is not None)
        assert pool.num_cohorts >= 3
        pair_seed_base = (int(self.seed) * 0x9E3779B97F4A7C15 + int(gen) * 0xBF58476D1CE4E5B9) & (
            (1 << 64) - 1
        )

        is_native_pool = type(pool).__module__ == "_mahcu_tpu_ext"
        fork_cohorts = (2, 3) if pool.num_cohorts >= 4 else (2,)
        cached_fviews = {c: pool.views(c) for c in fork_cohorts} if is_native_pool else {}

        def _fviews(c: int) -> dict[str, Any]:
            return cached_fviews[c] if is_native_pool else pool.views(c)

        sample_fv = _fviews(2)
        use_skip_compact_fork = _supports_skip_compact_cached(pool) and (
            "cand_action_id_bk" in sample_fv
        )
        has_psq = _supports_per_seat_draw_queues(pool)
        psq_kw: dict[str, Any] = (
            {"per_seat_draw_queues": bool(self.rl_cfg.fork_per_seat_draw_queues)} if has_psq else {}
        )

        use_2c = (pool.num_cohorts >= 4) and (P >= 2)
        P0 = P // 2
        P1 = P - P0
        if use_2c:
            assert k_br * max(P0, P1) <= Bc
            if use_indexed:
                sidx = np.ascontiguousarray(
                    snap_indices_np[:P]
                    if snap_indices_np is not None
                    else np.arange(P, dtype=np.int32),
                    dtype=np.int32,
                )
                pool.materialize_crn_forks_indexed(
                    2, sidx[:P0], k_br, pair_seed_base, True, use_skip_compact_fork, **psq_kw
                )
                pool.materialize_crn_forks_indexed(
                    3,
                    sidx[P0:],
                    k_br,
                    (pair_seed_base + P0) & ((1 << 64) - 1),
                    True,
                    use_skip_compact_fork,
                    **psq_kw,
                )
            else:
                try:
                    pool.materialize_crn_forks(2, P0, pair_seed_base, True, 0, **psq_kw)
                    pool.materialize_crn_forks(3, P1, pair_seed_base, True, P0, **psq_kw)
                except TypeError:
                    use_2c = False

        use_mu_fork = bool(
            self._use_multi_utility
            and (fork_prof_seat_np is not None)
            and (self._mu_u4_table_np is not None)
        )
        fork_prof_2: np.ndarray | None = None
        fork_prof_3: np.ndarray | None = None
        if use_2c:
            _, bf_shape, _ = self._fork_shapes(use_2c=True)
            B_f = min(Bc, max(k_br * max(P0, P1), bf_shape)) if k_br == 3 else (2 * max(P0, P1))
            v2 = _fviews(2)
            v3 = _fviews(3)
            ev2 = np.arange(0, k_br * P0, k_br, dtype=np.int32)
            ev3 = np.arange(0, k_br * P1, k_br, dtype=np.int32)
            if use_mu_fork and fork_prof_seat_np is not None:
                fork_prof_2 = np.repeat(fork_prof_seat_np[:P0], k_br, axis=0)
                fork_prof_3 = np.repeat(fork_prof_seat_np[P0:P], k_br, axis=0)
                self._stamp_multi_utility_views(v2, fork_prof_2, n_rows=k_br * P0, stamp_priv=True)
                self._stamp_multi_utility_views(v3, fork_prof_3, n_rows=k_br * P1, stamp_priv=True)

            root_tok_p128 = np.concatenate(
                [_get_tok_pad128_u16(v2)[ev2], _get_tok_pad128_u16(v3)[ev3]], axis=0
            )
            root_priv_ex = np.concatenate(
                [v2["priv_extra_u16"][ev2], v3["priv_extra_u16"][ev3]], axis=0
            )
            root_tok_ext: np.ndarray | None = (
                np.concatenate([v2["tok_ext_u16"][ev2], v3["tok_ext_u16"][ev3]], axis=0)
                if (self._has_tok_ext and "tok_ext_u16" in v2 and "tok_ext_u16" in v3)
                else None
            )
            root_cand_feat: np.ndarray | None = (
                np.concatenate([v2["cand_feat_u16"][ev2], v3["cand_feat_u16"][ev3]], axis=0)
                if (self._has_cand_feat and "cand_feat_u16" in v2 and "cand_feat_u16" in v3)
                else None
            )
            root_ev = np.concatenate([v2["events_u32"][ev2], v3["events_u32"][ev3]], axis=0)
            root_el = np.concatenate(
                [
                    np.asarray(v2["event_lens"], dtype=np.int32)[ev2],
                    np.asarray(v3["event_lens"], dtype=np.int32)[ev3],
                ],
                axis=0,
            )
            root_desc_bk = np.concatenate(
                [_get_desc_bk_np(v2)[ev2], _get_desc_bk_np(v3)[ev3]], axis=0
            )
            root_lcs = np.concatenate(
                [
                    np.asarray(v2["legal_counts"], dtype=np.int32)[ev2],
                    np.asarray(v3["legal_counts"], dtype=np.int32)[ev3],
                ],
                axis=0,
            )
            root_seat = np.concatenate(
                [
                    np.asarray(v2["actor_seat"], dtype=np.int32)[ev2],
                    np.asarray(v3["actor_seat"], dtype=np.int32)[ev3],
                ],
                axis=0,
            )
            aids_root = np.concatenate(
                [self._extract_aids_bk_np(v2, ev2), self._extract_aids_bk_np(v3, ev3)], axis=0
            )
        else:
            B_f = Bc
            assert k_br * P <= Bc
            if use_indexed:
                sidx = np.ascontiguousarray(
                    snap_indices_np[:P]
                    if snap_indices_np is not None
                    else np.arange(P, dtype=np.int32),
                    dtype=np.int32,
                )
                pool.materialize_crn_forks_indexed(
                    2, sidx[:P], k_br, pair_seed_base, True, use_skip_compact_fork, **psq_kw
                )
            else:
                pool.materialize_crn_forks(2, P, pair_seed_base, True, **psq_kw)
            v0 = _fviews(2)
            nl0 = k_br * P
            ev0 = np.arange(0, nl0, k_br, dtype=np.int32)
            if use_mu_fork and fork_prof_seat_np is not None:
                fork_prof_2 = np.repeat(fork_prof_seat_np[:P], k_br, axis=0)
                self._stamp_multi_utility_views(v0, fork_prof_2, n_rows=nl0, stamp_priv=True)
            root_tok_p128 = _get_tok_pad128_u16(v0)[ev0].copy()
            root_priv_ex = v0["priv_extra_u16"][ev0].copy()
            root_tok_ext = (
                v0["tok_ext_u16"][ev0].copy()
                if (self._has_tok_ext and "tok_ext_u16" in v0)
                else None
            )
            root_cand_feat = (
                v0["cand_feat_u16"][ev0].copy()
                if (self._has_cand_feat and "cand_feat_u16" in v0)
                else None
            )
            root_ev = v0["events_u32"][ev0].copy()
            root_el = np.asarray(v0["event_lens"], dtype=np.int32)[ev0].copy()
            root_desc_bk = _get_desc_bk_np(v0)[ev0].copy()
            root_lcs = np.asarray(v0["legal_counts"], dtype=np.int32)[ev0].copy()
            root_seat = np.asarray(v0["actor_seat"], dtype=np.int32)[ev0].copy()
            aids_root = self._extract_aids_bk_np(v0, ev0)

        root_u4_np: np.ndarray | None = None
        if use_mu_fork and (fork_prof_seat_np is not None) and (self._mu_u4_table_np is not None):
            root_act_prof = fork_prof_seat_np[:P][
                np.arange(P, dtype=np.int32), root_seat.astype(np.int32) & 3
            ]
            root_u4_np = self._mu_u4_table_np[root_act_prof].astype(np.float32, copy=True)

        d0_raw: tuple[Any, ...] = (
            root_tok_p128,
            root_priv_ex,
            root_ev,
            root_el,
            root_desc_bk,
            root_lcs,
            np.zeros((P,), dtype=np.bool_),
        )
        if root_tok_ext is not None and root_cand_feat is not None:
            if root_u4_np is not None:
                d0 = _put_tuple(d0_raw + (root_tok_ext, root_cand_feat, root_u4_np), self._sharding)
                logits0_d, _ = self._fork_actor_step(
                    actor_ema_inf, d0[0], d0[2], d0[3], d0[4], d0[5], d0[6], d0[7], d0[8]
                )
                qvals0_d = self._fork_privq_root(
                    privq_ema_inf, d0[0], d0[1], d0[2], d0[3], d0[4], d0[5], d0[7], d0[8], d0[9]
                )
            else:
                d0 = _put_tuple(d0_raw + (root_tok_ext, root_cand_feat), self._sharding)
                logits0_d, _ = self._fork_actor_step(
                    actor_ema_inf, d0[0], d0[2], d0[3], d0[4], d0[5], d0[6], d0[7], d0[8]
                )
                qvals0_d = self._fork_privq_root(
                    privq_ema_inf, d0[0], d0[1], d0[2], d0[3], d0[4], d0[5], d0[7], d0[8]
                )
        elif root_tok_ext is not None:
            if root_u4_np is not None:
                d0 = _put_tuple(d0_raw + (root_tok_ext, root_u4_np), self._sharding)
                logits0_d, _ = self._fork_actor_step(
                    actor_ema_inf, d0[0], d0[2], d0[3], d0[4], d0[5], d0[6], d0[7]
                )
                qvals0_d = self._fork_privq_root(
                    privq_ema_inf, d0[0], d0[1], d0[2], d0[3], d0[4], d0[5], d0[7], None, d0[8]
                )
            else:
                d0 = _put_tuple(d0_raw + (root_tok_ext,), self._sharding)
                logits0_d, _ = self._fork_actor_step(
                    actor_ema_inf, d0[0], d0[2], d0[3], d0[4], d0[5], d0[6], d0[7]
                )
                qvals0_d = self._fork_privq_root(
                    privq_ema_inf, d0[0], d0[1], d0[2], d0[3], d0[4], d0[5], d0[7]
                )
        elif root_u4_np is not None:
            d0 = _put_tuple(d0_raw + (root_u4_np,), self._sharding)
            logits0_d, _ = self._fork_actor_step(
                actor_ema_inf, d0[0], d0[2], d0[3], d0[4], d0[5], d0[6]
            )
            qvals0_d = self._fork_privq_root(
                privq_ema_inf, d0[0], d0[1], d0[2], d0[3], d0[4], d0[5], None, None, d0[7]
            )
        else:
            d0 = _put_tuple(d0_raw, self._sharding)
            logits0_d, _ = self._fork_actor_step(
                actor_ema_inf, d0[0], d0[2], d0[3], d0[4], d0[5], d0[6]
            )
            qvals0_d = self._fork_privq_root(
                privq_ema_inf, d0[0], d0[1], d0[2], d0[3], d0[4], d0[5]
            )
        _prefetch_d2h(logits0_d)
        _prefetch_d2h(qvals0_d)
        return {
            "use_2c": use_2c,
            "P0": P0,
            "P1": P1,
            "B_f": B_f,
            "is_native_pool": is_native_pool,
            "cached_fviews": cached_fviews,
            "use_skip_compact_fork": use_skip_compact_fork,
            "root_tok_p128": root_tok_p128,
            "root_priv_ex": root_priv_ex,
            "root_tok_ext": root_tok_ext,
            "root_cand_feat": root_cand_feat,
            "root_ev": root_ev,
            "root_el": root_el,
            "root_desc_bk": root_desc_bk,
            "root_lcs": root_lcs,
            "root_seat": root_seat,
            "aids_root": aids_root,
            "logits0_d": logits0_d,
            "qvals0_d": qvals0_d,
            "fork_prof_2": fork_prof_2,
            "fork_prof_3": fork_prof_3,
            "root_u4_np": root_u4_np,
        }
