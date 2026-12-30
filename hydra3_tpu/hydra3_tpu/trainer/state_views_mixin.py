"""Trainer state view extraction mixin."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ..config import (
    CAND_FEAT_COLS_V73,
    PRIV_EXTRA_COLS,
    TOK_EXT_COLS_V73,
)
from ..model import ParamsDict
from .infer_params import (
    BootValInferParams,
    pack_boot_val_infer_params,
)
from .raw_views import (
    RolloutInferParams,
    _build_rollout_infer_from_packed,
)


class _StateViewsMixin:
    def _fork_shapes(self, *, use_2c: bool) -> tuple[int, int, int]:
        """Return `(P_roots, B_f, k_branches)` preserving exact static TPU `B_f` shape across K=2 and K=3."""
        rl_cfg = self.rl_cfg
        if not self._has_fork_feature:
            return 0, 0, 2
        Bc = rl_cfg.batch_per_cohort
        fw = max(1, self._fork_n_waves)
        base_fn_w = max(1, rl_cfg.fork_max_count // fw)
        base_pairs = fw * base_fn_w
        base_p_half = (base_pairs + 1) // 2
        base_bf_2c = min(Bc, 2 * base_p_half)

        if not rl_cfg.fork_triangle_k3:
            if rl_cfg.fork_asi_ppi:
                max_p = Bc if use_2c else (Bc // 2)
                P = max(1, min(rl_cfg.fork_max_count, max_p))
            else:
                P = base_pairs
            P_half = (P + 1) // 2
            B_f = min(Bc, 2 * P_half) if (use_2c and P >= 2) else Bc
            return P, B_f, 2

        if use_2c and base_bf_2c >= 6:
            B_f = base_bf_2c
            rpc = B_f // 3
            if rpc >= 6 and (rpc % 3) != 0 and (2 * (rpc - (rpc % 3))) >= fw:
                rpc = rpc - (rpc % 3)
            P_cap = min(rl_cfg.fork_max_count, 2 * rpc)
            if rl_cfg.fork_asi_ppi:
                P = max(2, P_cap)
            else:
                P = fw * max(1, P_cap // fw) if P_cap >= fw else max(2, P_cap)
            P = min(P, 2 * (B_f // 3))
            return P, B_f, 3

        B_f = Bc
        P_cap = min(rl_cfg.fork_max_count, max(1, Bc // 3))
        if rl_cfg.fork_asi_ppi:
            P = max(1, P_cap)
        else:
            P = fw * max(1, P_cap // fw) if P_cap >= fw else max(1, P_cap)
        P = min(P, max(1, Bc // 3))
        return P, B_f, 3

    def _with_actor_infer(self, params: ParamsDict, *, cache_kind: str = "") -> RolloutInferParams:
        """Build/cache slim `RolloutInferParams` (reusing pre-stacked 6L rollout weights)."""
        if cache_kind == "actor":
            if self._actor_infer_cache is not None and self._actor_infer_cache[0] is params:
                return self._actor_infer_cache[1]
            p = self._ensure_on_device(params)
            if (
                self._can_pack_a
                and self._actor_ro_cache is not None
                and self._actor_ro_cache[0] is params
            ):
                s35 = None if self.actor_cfg.uses_per_tile_readout else self._pack_s35(p)
                inf = _build_rollout_infer_from_packed(
                    p, self.actor_cfg, self._actor_ro_cache[1], s35
                )
            else:
                inf = self._pack_actor_infer(p)
            self._actor_infer_cache = (params, inf)
            if inf.stacked_w is not None:
                self._actor_ro_cache = (params, inf.stacked_w)
            return inf
        if cache_kind == "actor_ema":
            if self._actor_ema_infer_cache is not None and self._actor_ema_infer_cache[0] is params:
                return self._actor_ema_infer_cache[1]
            p = self._ensure_on_device(params)
            if (
                self._can_pack_a
                and self._actor_ema_ro_cache is not None
                and self._actor_ema_ro_cache[0] is params
            ):
                s35 = None if self.actor_cfg.uses_per_tile_readout else self._pack_s35(p)
                inf = _build_rollout_infer_from_packed(
                    p, self.actor_cfg, self._actor_ema_ro_cache[1], s35
                )
            else:
                inf = self._pack_actor_infer(p)
            self._actor_ema_infer_cache = (params, inf)
            if inf.stacked_w is not None:
                self._actor_ema_ro_cache = (params, inf.stacked_w)
            return inf
        if cache_kind == "opp":
            if self._opp_infer_cache is not None and self._opp_infer_cache[0] is params:
                return self._opp_infer_cache[1]
            p = self._ensure_on_device(self._maybe_upgrade_v73_actor(params))
            if (
                self._can_pack_a
                and self._opp_ro_cache is not None
                and self._opp_ro_cache[0] is params
            ):
                s35 = None if self.actor_cfg.uses_per_tile_readout else self._pack_s35(p)
                inf = _build_rollout_infer_from_packed(
                    p, self.actor_cfg, self._opp_ro_cache[1], s35
                )
            else:
                inf = self._pack_actor_infer(p)
            self._opp_infer_cache = (params, inf)
            if inf.stacked_w is not None:
                self._opp_ro_cache = (params, inf.stacked_w)
            return inf
        if self._actor_infer_cache is not None and self._actor_infer_cache[0] is params:
            return self._actor_infer_cache[1]
        if self._actor_ema_infer_cache is not None and self._actor_ema_infer_cache[0] is params:
            return self._actor_ema_infer_cache[1]
        p = self._ensure_on_device(self._maybe_upgrade_v73_actor(params))
        return self._pack_actor_infer(p)

    def _with_privq_infer(self, params: ParamsDict) -> RolloutInferParams:
        """Build/cache slim 36-leaf `RolloutInferParams` for PrivQ `_fork_privq_root`."""
        if self._privq_infer_cache is not None and self._privq_infer_cache[0] is params:
            return self._privq_infer_cache[1]
        p = self._ensure_on_device(params)
        if self._privq_ro_cache is not None and self._privq_ro_cache[0] is params:
            s35 = None if self.privq_cfg.uses_per_tile_readout else self._pack_s35(p)
            inf = _build_rollout_infer_from_packed(p, self.privq_cfg, self._privq_ro_cache[1], s35)
        else:
            inf = self._pack_privq_infer(p)
        self._privq_infer_cache = (params, inf)
        if inf.stacked_w is not None:
            self._privq_ro_cache = (params, inf.stacked_w)
        return inf

    def _with_privq_boot_infer(self, params: ParamsDict) -> BootValInferParams:
        """Build/cache slim 36-leaf `BootValInferParams` for PrivQ `_fork_boot_val`."""
        if self._privq_boot_infer_cache is not None and self._privq_boot_infer_cache[0] is params:
            return self._privq_boot_infer_cache[1]
        p = self._ensure_on_device(params)
        if self._privq_ro_cache is not None and self._privq_ro_cache[0] is params:
            inf = pack_boot_val_infer_params(p, self.privq_cfg, self._privq_ro_cache[1])
        else:
            inf = self._pack_privq_boot_infer(p)
            if inf.stacked_w is not None:
                self._privq_ro_cache = (params, inf.stacked_w)
        self._privq_boot_infer_cache = (params, inf)
        return inf

    def _with_actor_ro(self, params: ParamsDict, *, cache_kind: str = "") -> ParamsDict:
        p = self._ensure_on_device(self._maybe_upgrade_v73_actor(params))
        if self._pack_actor_ro is None:
            return p
        if cache_kind == "actor":
            if self._actor_ro_cache is not None and self._actor_ro_cache[0] is params:
                return {**p, "_stacked_rollout_w": self._actor_ro_cache[1]}
            packed = self._pack_actor_ro(p)
            self._actor_ro_cache = (params, packed)
            return {**p, "_stacked_rollout_w": packed}
        if cache_kind == "actor_ema":
            if self._actor_ema_ro_cache is not None and self._actor_ema_ro_cache[0] is params:
                return {**p, "_stacked_rollout_w": self._actor_ema_ro_cache[1]}
            packed = self._pack_actor_ro(p)
            self._actor_ema_ro_cache = (params, packed)
            return {**p, "_stacked_rollout_w": packed}
        if cache_kind == "opp":
            if self._opp_ro_cache is not None and self._opp_ro_cache[0] is params:
                return {**p, "_stacked_rollout_w": self._opp_ro_cache[1]}
            packed = self._pack_actor_ro(p)
            self._opp_ro_cache = (params, packed)
            return {**p, "_stacked_rollout_w": packed}
        if self._actor_ro_cache is not None and self._actor_ro_cache[0] is params:
            return {**p, "_stacked_rollout_w": self._actor_ro_cache[1]}
        return {**p, "_stacked_rollout_w": self._pack_actor_ro(p)}

    def _with_privq_ro(self, params: ParamsDict) -> ParamsDict:
        p = self._ensure_on_device(params)
        if self._pack_privq_ro is None:
            return p
        if self._privq_ro_cache is not None and self._privq_ro_cache[0] is params:
            return {**p, "_stacked_rollout_w": self._privq_ro_cache[1]}
        packed = self._pack_privq_ro(p)
        self._privq_ro_cache = (params, packed)
        return {**p, "_stacked_rollout_w": packed}

    def _get_zero_privq_grads(self, privq_p: ParamsDict) -> ParamsDict:
        if self._zero_privq_grads_cache is None:
            z = jax.tree.map(jnp.zeros_like, privq_p)
            self._zero_privq_grads_cache = jax.device_put(z, self._sharding)
        return self._zero_privq_grads_cache

    def _get_part_unused_tail(self) -> tuple[jax.Array, ...]:
        """Cached zero placeholders on device for the 5 unused training fields of PartitionedLeagueStep."""
        if self._part_unused_tail_dev is None:
            Bc = self.rl_cfg.batch_per_cohort
            if self._skip_belief_targets:
                priv_d, seat_d = jax.device_put(
                    (
                        np.zeros((Bc, 39, PRIV_EXTRA_COLS), dtype=np.uint16),
                        np.zeros((Bc,), dtype=np.int32),
                    ),
                    self._sharding,
                )
                self._part_unused_tail_dev = (priv_d, *self._dummy_belief_dev, seat_d)
            else:
                self._part_unused_tail_dev = jax.device_put(
                    (
                        np.zeros((Bc, 39, PRIV_EXTRA_COLS), dtype=np.uint16),
                        np.zeros((Bc, 4, 37), dtype=np.uint8),
                        np.zeros((Bc, 3, 2), dtype=np.uint32),
                        np.zeros((Bc, 3, 2), dtype=np.uint32),
                        np.zeros((Bc,), dtype=np.int32),
                    ),
                    self._sharding,
                )
        return self._part_unused_tail_dev

    def _get_host_stage_bufs(self) -> list[list[tuple[np.ndarray, ...]]]:
        """Double-buffered host `[K, Bc, ...]` staging slabs per cohort for zero-SC-gather H2D."""
        if self._host_stage_bufs is None:
            C = self.rl_cfg.num_cohorts
            K = self.pack_steps
            Bc = self.rl_cfg.batch_per_cohort
            max_ev = self._max_events
            has_tok_ext = self._has_tok_ext
            has_cand_feat = self._has_cand_feat

            def _mk_one() -> tuple[np.ndarray, ...]:
                base: tuple[np.ndarray, ...] = (
                    np.empty((K, Bc, 39, 128), dtype=np.uint16),
                    np.empty((K, Bc, 39, PRIV_EXTRA_COLS), dtype=np.uint16),
                    np.empty((K, Bc, max_ev), dtype=np.uint32),
                    np.empty((K, Bc), dtype=np.int32),
                    np.empty((K, Bc, 32, 16), dtype=np.int8),
                    np.empty((K, Bc), dtype=np.int32),
                    np.empty((K, Bc, 4, 37), dtype=np.uint8),
                    np.empty((K, Bc, 3, 2), dtype=np.uint32),
                    np.empty((K, Bc, 3, 2), dtype=np.uint32),
                    np.empty((K, Bc), dtype=np.int32),
                )
                if has_tok_ext:
                    base = base + (np.empty((K, Bc, 39, TOK_EXT_COLS_V73), dtype=np.uint16),)
                if has_cand_feat:
                    base = base + (np.empty((K, Bc, 32, CAND_FEAT_COLS_V73), dtype=np.uint16),)
                return base

            self._host_stage_bufs = [[_mk_one(), _mk_one()] for _ in range(C)]
        return self._host_stage_bufs
