"""JIT getters for actor/critic step and optimizer kernels."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ..model import ParamsDict
from .exposure_helpers import (
    _wait_all_futures,
)
from .packets import (
    TrainState,
)


class _JitStepGettersMixin:
    def _get_actor_mb_step_fn(self, pion_active: bool, hb_active: bool) -> Any:
        if not self._use_opt_phase_switch:
            return self._actor_mb_step
        key = (bool(pion_active), bool(hb_active))
        fn = self._actor_mb_step_by_phase.get(key)
        if fn is None:
            fn = self._make_actor_mb_step_phase(key[0], key[1])
            self._actor_mb_step_by_phase[key] = fn
        return fn

    def _get_actor_apply_accum_opt_fn(self, pion_active: bool, hb_active: bool) -> Any:
        if not self._use_opt_phase_switch:
            return self._actor_apply_accum_opt
        key = (bool(pion_active), bool(hb_active))
        fn = self._actor_apply_accum_opt_by_phase.get(key)
        if fn is None:
            fn = self._make_actor_apply_accum_opt_phase(key[0], key[1])
            self._actor_apply_accum_opt_by_phase[key] = fn
        return fn

    def _get_sweep_noslab_fn(self, run_actor_ema: bool, ema_compact_groups: int = 0) -> Any:
        key = (bool(run_actor_ema), int(ema_compact_groups))
        fn = self._sweep_noslab_cache.get(key)
        if fn is None:
            fn = self._make_sweep_and_gae_fn(
                run_actor_ema=key[0],
                ema_compact_groups=key[1],
                skip_crit_slab=True,
            )
            self._sweep_noslab_cache[key] = fn
        return fn

    def _get_critic_mb_step_fn(self, pion_active: bool, hb_active: bool) -> Any:
        if not self._use_opt_phase_switch:
            return self._critic_mb_step
        key = (bool(pion_active), bool(hb_active))
        fn = self._critic_mb_step_by_phase.get(key)
        if fn is None:
            fn = self._make_critic_mb_step_phase(key[0], key[1])
            self._critic_mb_step_by_phase[key] = fn
        return fn

    def _get_actor_opd_buf_step_fn(self, pion_active: bool, hb_active: bool) -> Any:
        if not self._has_opd_buffer:
            return None
        if not self._use_opt_phase_switch:
            return self._actor_opd_buf_step
        key = (bool(pion_active), bool(hb_active))
        fn = self._opd_buf_step_by_phase.get(key)
        if fn is None:
            assert self._make_actor_opd_buf_step_phase is not None
            fn = self._make_actor_opd_buf_step_phase(key[0], key[1])
            self._opd_buf_step_by_phase[key] = fn
        return fn

    def run_generation(
        self,
        state: TrainState,
        pool: Any,
        gen: int,
        *,
        league_opp: ParamsDict | None = None,
        league_pool: list[ParamsDict] | None = None,
        league_opp_weights: np.ndarray | None = None,
        league_slot_deficit: np.ndarray | None = None,
        pre_actor_audit_fn: Callable[[Any, Any], Any] | None = None,
    ) -> tuple[TrainState, dict[str, float]]:
        tv_cap_fut_c: list[Any] = [None] * self.rl_cfg.num_cohorts
        tv_cap_futs: list[Any] = []
        tv_commit_futs: list[Any] = []
        try:
            return self._run_generation_body(
                state,
                pool,
                gen,
                league_opp=league_opp,
                league_pool=league_pool,
                league_opp_weights=league_opp_weights,
                league_slot_deficit=league_slot_deficit,
                tv_cap_fut_c=tv_cap_fut_c,
                tv_cap_futs=tv_cap_futs,
                tv_commit_futs=tv_commit_futs,
                pre_actor_audit_fn=pre_actor_audit_fn,
            )
        finally:
            rem_tv = (
                [f for f in tv_cap_fut_c if f is not None and not f.done()]
                + [f for f in tv_cap_futs if not f.done()]
                + [f for f in tv_commit_futs if not f.done()]
            )
            if rem_tv:
                _wait_all_futures(rem_tv)
            for c_i in range(len(tv_cap_fut_c)):
                tv_cap_fut_c[c_i] = None
            tv_cap_futs.clear()
            tv_commit_futs.clear()
