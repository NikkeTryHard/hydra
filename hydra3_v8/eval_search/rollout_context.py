"""Shared state object for one Stage-2 rollout invocation."""

from __future__ import annotations

from typing import Any

from hydra3_v8.eval_search.rollout_launch import _RolloutLaunchMixin
from hydra3_v8.eval_search.rollout_leaf import _RolloutLeafMixin
from hydra3_v8.eval_search.rollout_scheduler import _RolloutSchedulerMixin

_ROLLOUT_ADAPTER_FORWARD_ATTRS = (
    "_load_wave_supports_active_bucket",
    "_step_wave_supports_skip_hero",
)


class _RolloutRun(_RolloutSchedulerMixin, _RolloutLeafMixin, _RolloutLaunchMixin):
    """Method dispatch context holding captured locals for a rollout invocation."""

    def __init__(
        self,
        adapter: Any,
        *,
        active_slots: Any,
        base_s: Any,
        bf16_dtype: Any,
        compact_active_lanes: Any,
        count_nonhero_fn: Any,
        count_steppable_fn: Any,
        dama_slot_mask: Any,
        deep_mask: Any,
        g_cnt: Any,
        h2d_exec: Any,
        has_pack_boot: Any,
        has_pack_boot_idx: Any,
        has_pack_pub: Any,
        has_pack_pub_idx: Any,
        in_flight: Any,
        k_worlds: Any,
        kw_style_map: Any,
        leaf_latched: Any,
        oo_depth: Any,
        open_leaf_mode: Any,
        pending_ragged: Any,
        pending_rect: Any,
        prefetched_wave: Any,
        prep_exec: Any,
        ragged_wave_seq: Any,
        rollout_depth: Any,
        sl_m: Any,
        slots: Any,
        u_leaf: Any,
        vgrp_oracle: Any,
        use_all_seats_root_style: bool,
    ) -> None:
        object.__setattr__(self, "_a", adapter)
        self.active_slots = active_slots
        self.base_s = base_s
        self.bf16_dtype = bf16_dtype
        self.compact_active_lanes = compact_active_lanes
        self.count_nonhero_fn = count_nonhero_fn
        self.count_steppable_fn = count_steppable_fn
        self.dama_slot_mask = dama_slot_mask
        self.deep_mask = deep_mask
        self.g_cnt = g_cnt
        self.h2d_exec = h2d_exec
        self.has_pack_boot = has_pack_boot
        self.has_pack_boot_idx = has_pack_boot_idx
        self.has_pack_pub = has_pack_pub
        self.has_pack_pub_idx = has_pack_pub_idx
        self.in_flight = in_flight
        self.k_worlds = k_worlds
        self.kw_style_map = kw_style_map
        self.leaf_latched = leaf_latched
        self.oo_depth = oo_depth
        self.open_leaf_mode = open_leaf_mode
        self.pending_ragged = pending_ragged
        self.pending_rect = pending_rect
        self.prefetched_wave = prefetched_wave
        self.prep_exec = prep_exec
        self.ragged_wave_seq = ragged_wave_seq
        self.rollout_depth = rollout_depth
        self.sl_m = sl_m
        self.slots = slots
        self.u_leaf = u_leaf
        self.vgrp_oracle = vgrp_oracle
        self.use_all_seats_root_style = use_all_seats_root_style

    def __getattr__(self, name: str) -> Any:
        return getattr(self._a, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in _ROLLOUT_ADAPTER_FORWARD_ATTRS and "_a" in self.__dict__:
            setattr(self._a, name, value)
            return
        object.__setattr__(self, name, value)
