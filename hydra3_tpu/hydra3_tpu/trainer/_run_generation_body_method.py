"""Per-generation sequential rollout, sweep, update, and telemetry stages."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np

from ..model import ParamsDict
from .generation.actor_setup import setup_actor_update
from .generation.actor_update import run_actor_update
from .generation.async_h2d import configure_async_h2d
from .generation.boot_dispatch import configure_boot_dispatch
from .generation.critic_setup import prepare_critic_update
from .generation.critic_update import run_critic_update
from .generation.ema_vr2_finalize import finalize_ema_and_vr2
from .generation.forks_opd import run_forks_and_opd
from .generation.rollout_buffers import configure_rollout_buffers
from .generation.rollout_dispatch import configure_rollout_dispatch
from .generation.rollout_host_helpers import configure_rollout_host_helpers
from .generation.rollout_kernels import configure_rollout_kernels
from .generation.rollout_loop import run_rollout_loop
from .generation.rollout_pack import pack_rollout_groups
from .generation.rollout_pipeline import configure_rollout_pipeline
from .generation.rollout_setup import setup_rollout_state
from .generation.rollout_submit import configure_rollout_submit
from .generation.state import GenerationState
from .generation.sweep_gae import run_sweep_and_gae
from .generation.telemetry_finalize import finalize_generation_telemetry
from .generation.telemetry_metrics import build_generation_metrics
from .generation.vr2_apply import apply_vr2_and_imag_deals
from .packets import TrainState


class _RunGenerationBodyMethodMixin:
    def _run_generation_body(
        self,
        state: TrainState,
        pool: Any,
        gen: int,
        *,
        league_opp: ParamsDict | None = None,
        league_pool: list[ParamsDict] | None = None,
        league_opp_weights: np.ndarray | None = None,
        league_slot_deficit: np.ndarray | None = None,
        tv_cap_fut_c: list[Any],
        tv_cap_futs: list[Any],
        tv_commit_futs: list[Any],
        pre_actor_audit_fn: Callable[[Any, Any], Any] | None = None,
    ) -> tuple[TrainState, dict[str, float]]:
        ctx = GenerationState(
            state=state,
            pool=pool,
            gen=gen,
            league_opp=league_opp,
            league_pool=league_pool,
            league_opp_weights=league_opp_weights,
            league_slot_deficit=league_slot_deficit,
            tv_cap_fut_c=tv_cap_fut_c,
            tv_cap_futs=tv_cap_futs,
            tv_commit_futs=tv_commit_futs,
        )
        try:
            setup_rollout_state(self, ctx)
            configure_rollout_kernels(self, ctx)
            configure_rollout_buffers(self, ctx)
            configure_rollout_host_helpers(self, ctx)
            configure_async_h2d(self, ctx)
            configure_rollout_dispatch(self, ctx)
            configure_rollout_submit(self, ctx)
            configure_rollout_pipeline(self, ctx)
            configure_boot_dispatch(self, ctx)
            run_rollout_loop(self, ctx)
            pack_rollout_groups(self, ctx)
            run_sweep_and_gae(self, ctx)
            apply_vr2_and_imag_deals(self, ctx)
            run_forks_and_opd(self, ctx)
            if pre_actor_audit_fn is not None:
                t_aud0 = time.perf_counter()
                ctx.pre_actor_audit_result = pre_actor_audit_fn(self, ctx)
                t_audit_s = time.perf_counter() - t_aud0
                ctx.t_gen0 += t_audit_s
                ctx.t_r12_audit_s = t_audit_s
                self._last_pre_actor_audit = ctx.pre_actor_audit_result
                self._last_r12_audit_s = t_audit_s
            else:
                self._last_pre_actor_audit = None
                self._last_r12_audit_s = 0.0
            setup_actor_update(self, ctx)
            run_actor_update(self, ctx)
            prepare_critic_update(self, ctx)
            run_critic_update(self, ctx)
            finalize_ema_and_vr2(self, ctx)
            build_generation_metrics(self, ctx)
            return finalize_generation_telemetry(self, ctx)
        finally:
            # Break all self-referential ctx <-> closure cycles deterministically so ctx
            # is freed by refcounting on exit instead of being promoted into CPython Gen-2
            # and trapping per-generation JAX/TPU HBM buffers. Safe here because
            # run_rollout_loop's finally joins every worker touching ctx, TV futures only
            # receive copied arguments, and finalize_generation_telemetry returns standalone
            # (TrainState, metrics) objects before this finally runs.
            ctx.__dict__.clear()
