"""Trainer initialization mixin."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import jax
import numpy as np

from ..config import V72ModelConfig, V72RlConfig
from ..model import ParamsDict
from .init.basic_setup import init_basic_setup
from .init.model_flags import init_model_flags
from .init.resources import init_runtime_resources
from .init.runtime_state import init_runtime_state


class _InitMethodMixin:
    def __init__(
        self,
        actor_cfg: V72ModelConfig,
        privq_cfg: V72ModelConfig,
        rl_cfg: V72RlConfig,
        *,
        pack_steps: int = 4,
        kernel_ops: dict[str, Any] | None = None,
        rollout_kernel_ops: dict[str, Any] | None = None,
        device: jax.Device | None = None,
        seed: int = 2026,
        auto_warmup_compile: bool = True,
        tables_dir: str = "",
        bnet_params: ParamsDict | None = None,
        core_muon_lr_mult: float | None = None,
        loop_kd_weight: float | None = None,
        init_actor_kl_ref: ParamsDict | None = None,
        league_opp_weights: Sequence[float] | np.ndarray | None = None,
    ) -> None:
        opd_mode_norm = init_basic_setup(
            self,
            actor_cfg,
            privq_cfg,
            rl_cfg,
            pack_steps=pack_steps,
            kernel_ops=kernel_ops,
            rollout_kernel_ops=rollout_kernel_ops,
            device=device,
            seed=seed,
            auto_warmup_compile=auto_warmup_compile,
            core_muon_lr_mult=core_muon_lr_mult,
            loop_kd_weight=loop_kd_weight,
            league_opp_weights=league_opp_weights,
        )
        B_micro_init = init_runtime_state(self, rl_cfg, pack_steps=pack_steps)
        ks_ckpt_str = init_model_flags(
            self,
            actor_cfg,
            privq_cfg,
            rl_cfg,
            init_actor_kl_ref=init_actor_kl_ref,
            B_micro_init=B_micro_init,
        )
        init_runtime_resources(
            self,
            privq_cfg,
            rl_cfg,
            opd_mode_norm=opd_mode_norm,
            bnet_params=bnet_params,
            tables_dir=tables_dir,
            ks_ckpt_str=ks_ckpt_str,
            B_micro_init=B_micro_init,
        )
        self._compile_fns()
