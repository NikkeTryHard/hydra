from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ...config import (
    WIRE_VERSION_V8,
    WIRE_VERSION_V72,
    WIRE_VERSION_V73,
    V72ModelConfig,
    V72RlConfig,
    parse_multi_utility_mix,
    payoff_vector,
)
from ...model import ParamsDict


def init_basic_setup(
    self: Any,
    actor_cfg: V72ModelConfig,
    privq_cfg: V72ModelConfig,
    rl_cfg: V72RlConfig,
    *,
    pack_steps: int,
    kernel_ops: dict[str, Any] | None,
    rollout_kernel_ops: dict[str, Any] | None,
    device: jax.Device | None,
    seed: int,
    auto_warmup_compile: bool,
    core_muon_lr_mult: float | None,
    loop_kd_weight: float | None,
    league_opp_weights: Sequence[float] | np.ndarray | None,
) -> str:
    self.actor_cfg = actor_cfg
    self.privq_cfg = privq_cfg
    self.rl_cfg = rl_cfg
    if league_opp_weights is not None:
        w_init = np.maximum(np.asarray(league_opp_weights, dtype=np.float64).reshape(-1), 0.0)
        ws_init = float(np.sum(w_init))
        self._static_league_opp_weights: np.ndarray | None = (
            (w_init / ws_init) if (w_init.size > 0 and ws_init > 0.0) else None
        )
    else:
        self._static_league_opp_weights = None
    eff_core_muon_lr_mult = (
        float(core_muon_lr_mult)
        if core_muon_lr_mult is not None
        else float(getattr(rl_cfg, "core_muon_lr_mult", 0.0))
    )
    eff_loop_kd_weight = (
        float(loop_kd_weight)
        if loop_kd_weight is not None
        else float(getattr(rl_cfg, "loop_kd_weight", 0.0))
    )
    if (not math.isfinite(eff_core_muon_lr_mult)) or eff_core_muon_lr_mult < 0.0:
        raise ValueError(
            f"core_muon_lr_mult must be finite and >= 0.0, got {eff_core_muon_lr_mult!r}"
        )
    if (not math.isfinite(eff_loop_kd_weight)) or eff_loop_kd_weight < 0.0:
        raise ValueError(f"loop_kd_weight must be finite and >= 0.0, got {eff_loop_kd_weight!r}")
    self._core_muon_lr_mult: float = eff_core_muon_lr_mult
    self._loop_kd_weight: float = eff_loop_kd_weight
    if int(actor_cfg.wire_version) != int(privq_cfg.wire_version):
        raise ValueError(
            f"actor_cfg.wire_version={actor_cfg.wire_version} != "
            f"privq_cfg.wire_version={privq_cfg.wire_version}"
        )
    if bool(actor_cfg.directed_graph_bias) != bool(privq_cfg.directed_graph_bias):
        raise ValueError(
            f"actor_cfg.directed_graph_bias={actor_cfg.directed_graph_bias} != "
            f"privq_cfg.directed_graph_bias={privq_cfg.directed_graph_bias}: "
            "Hydra3TpuTrainer shares compiled kernel_ops across Actor and PrivQ, "
            "so both must match directed_graph_bias."
        )
    if rl_cfg.enable_hyperball and int(actor_cfg.wire_version) >= WIRE_VERSION_V73:
        raise ValueError(
            "enable_hyperball=True is forbidden with wire_version >= 7 (v7.3 zero-init "
            "new layers have ||W_0|| = 0 and cannot be normalized onto a non-zero hypersphere)."
        )
    self._wire_version: int = int(actor_cfg.wire_version)
    self._packed_tok_pub: bool = bool(getattr(rl_cfg, "packed_tok_pub", False))
    if self._packed_tok_pub:
        if self._wire_version not in (WIRE_VERSION_V72, WIRE_VERSION_V8):
            raise ValueError(
                f"packed_tok_pub=True requires wire_version in (6, 8), got {self._wire_version!r}"
            )
        if float(rl_cfg.frozen_league_frac) > 0.0 or (
            rl_cfg.league_table_mix is not None
            and sum(max(float(x), 0.0) for x in rl_cfg.league_table_mix[1:4]) > 0.0
        ):
            raise ValueError(
                "packed_tok_pub=True does not support frozen league "
                "(set frozen_league_frac=0.0 and league_table_mix=None)"
            )
        if int(rl_cfg.fork_max_count) > 0:
            raise ValueError(
                "packed_tok_pub=True does not support fork_max_count > 0 "
                f"(got fork_max_count={rl_cfg.fork_max_count})"
            )
        if rl_cfg.aivat_in_rl and int(rl_cfg.imag_deal_m) > 0:
            raise ValueError(
                "packed_tok_pub=True does not support aivat_in_rl=True with imag_deal_m > 0 "
                f"(got imag_deal_m={rl_cfg.imag_deal_m}; set imag_deal_m=0)"
            )
        if str(rl_cfg.opd_mode).strip().lower() == "hybrid_4ply":
            raise ValueError("packed_tok_pub=True does not support opd_mode='hybrid_4ply'")
    self._max_events: int = int(actor_cfg.max_events)
    self._has_tok_ext: bool = bool(actor_cfg.has_tok_ext)
    self._has_cand_feat: bool = bool(actor_cfg.has_cand_feat)
    self._is_v73: bool = bool(actor_cfg.is_v73_wire)
    self._use_v73_lr_mult: bool = bool(
        (self._has_tok_ext or bool(getattr(actor_cfg, "retro_event_residual", False)))
        and abs(float(getattr(rl_cfg, "v73_new_layer_lr_mult", 1.0)) - 1.0) > 1e-7
    )
    if rl_cfg.adv_spread_filter_q > 0.0:
        raise ValueError(
            "adv_spread_filter_q > 0 violates Strategy Fusion (Theorem G6/CF1): "
            "filtering policy gradients on privileged hidden-world Q-spread biases "
            "the public-state actor objective and is disabled."
        )
    if rl_cfg.fork_stop_at_kyoku and not (rl_cfg.use_vgrp or rl_cfg.vgrp_for_forks):
        raise ValueError(
            "fork_stop_at_kyoku=True requires use_vgrp=True or vgrp_for_forks=True (P1-16): "
            "scrubbed kyoku-stop fork leaves must be valued by public V_GRP, not PrivQ."
        )
    opd_mode_norm = str(rl_cfg.opd_mode).strip().lower()
    if opd_mode_norm == "1ply" and not rl_cfg.allow_biased_1ply_opd:
        raise ValueError(
            "opd_mode='1ply' has provable Clairvoyance / Strategy-Fusion bias (P0-07); "
            "use 'hybrid_4ply' or set allow_biased_1ply_opd=True strictly for unit "
            "tests/debugging."
        )
    self.pack_steps = pack_steps
    self.kernel_ops = kernel_ops or {}
    self.rollout_kernel_ops = (
        rollout_kernel_ops if rollout_kernel_ops is not None else self.kernel_ops
    )
    self.device = device or jax.devices()[0]
    self._sharding = jax.sharding.SingleDeviceSharding(self.device)
    self._is_cpu: bool = self.device.platform == "cpu"
    self.seed = int(seed)
    self.auto_warmup_compile = bool(auto_warmup_compile)
    self._warmed_up = False
    self.last_warmup_timings: dict[str, float] = {}
    self.u4_np = np.asarray(
        payoff_vector(
            rl_cfg.utility_mode,
            rl_cfg.lambda_4th,
            entropic_risk_beta=rl_cfg.entropic_risk_beta,
        ),
        dtype=np.float32,
    )
    self.u4 = jax.device_put(jnp.asarray(self.u4_np, dtype=jnp.float32), self._sharding)
    mu_spec = str(getattr(rl_cfg, "multi_utility_mix", "") or "").strip()
    self._use_multi_utility: bool = bool(mu_spec)
    if self._use_multi_utility:
        mu_names, mu_probs, mu_u4_tbl = parse_multi_utility_mix(mu_spec)
        self._mu_names: list[str] = list(mu_names)
        self._mu_probs_np: np.ndarray = np.asarray(mu_probs, dtype=np.float64)
        self._mu_u4_table_np: np.ndarray | None = np.asarray(mu_u4_tbl, dtype=np.float32)
        self._mu_k: int = len(self._mu_names)
        self._mu_u4_table_d: jax.Array | None = jax.device_put(
            jnp.asarray(self._mu_u4_table_np, dtype=jnp.float32), self._sharding
        )
        u4_arena_f32 = np.asarray(payoff_vector("arena"), dtype=np.float32)
        du4_bf16 = (self._mu_u4_table_np - u4_arena_f32[None, :]).astype(np.dtype(jnp.bfloat16))
        self._mu_delta_u4_u16: np.ndarray | None = np.ascontiguousarray(du4_bf16.view(np.uint16))
        self._mu_ctde_du3_u16: np.ndarray | None = np.ascontiguousarray(
            du4_bf16[:, [0, 1, 3]].view(np.uint16)
        )
        self._ctde_priv_u4: bool = bool(getattr(rl_cfg, "ctde_priv_u4", True))
        self._mu_rng: np.random.Generator = np.random.default_rng(self.seed + 51517)
        self._u4_seat_prof_id: list[np.ndarray] | None = [
            self._mu_rng.choice(
                self._mu_k,
                size=(rl_cfg.batch_per_cohort, 4),
                p=self._mu_probs_np,
            ).astype(np.int32)
            for _ in range(rl_cfg.num_cohorts)
        ]
    else:
        self._mu_names = []
        self._mu_probs_np = np.zeros((0,), dtype=np.float64)
        self._mu_u4_table_np = None
        self._mu_k = 0
        self._mu_u4_table_d = None
        self._mu_delta_u4_u16 = None
        self._mu_ctde_du3_u16 = None
        self._ctde_priv_u4 = False
        self._mu_rng = np.random.default_rng(self.seed + 51517)
        self._u4_seat_prof_id = None
    self._critic_l2_init_wd: float = float(getattr(rl_cfg, "critic_l2_init_wd", 0.0))
    self._actor_l2_init_wd: float = float(getattr(rl_cfg, "actor_l2_init_wd", 0.0))
    self.privq_init_params: ParamsDict | None = None
    self.actor_init_params: ParamsDict | None = None
    self._actor_nap_init_norms: dict[str, jax.Array] | None = None
    self._privq_nap_init_norms: dict[str, jax.Array] | None = None
    self._nap_project_actor_fn: Any = None
    self._nap_project_privq_fn: Any = None
    self._singular_clip_actor_fn: Any = None
    self._singular_clip_privq_fn: Any = None
    self._cstar_opp: float = 0.0
    self._ema_cstar_opp_cov: float = 0.0
    self._ema_cstar_opp_var: float = 0.0
    self._ema_cstar_opp_inited: bool = False
    self._true_d = jax.device_put(np.bool_(True), self._sharding)
    self._false_d = jax.device_put(np.bool_(False), self._sharding)
    self._zero_i32_d = jax.device_put(np.int32(0), self._sharding)
    self._neg1_i32_d = jax.device_put(np.int32(-1), self._sharding)
    self._ones_bc_bool_d = jax.device_put(
        np.ones((rl_cfg.batch_per_cohort,), dtype=np.bool_), self._sharding
    )
    self._temp_one_d = jax.device_put(np.float32(1.0), self._sharding)
    self._zero_f32_d = jax.device_put(np.float32(0.0), self._sharding)
    self._part_unused_tail_dev: tuple[jax.Array, ...] | None = None
    self._host_stage_bufs: list[list[tuple[np.ndarray, ...]]] | None = None
    self._flat_rollout_jit_cache: dict[tuple[Any, ...], Any] = {}
    self._flat_fork_actor_jit_cache: dict[tuple[Any, ...], Any] = {}
    self._flat_pack_jit_cache: dict[tuple[Any, ...], Any] = {}
    self._eog_finalize_cache: dict[tuple[bool, ...], Any] = {}
    return opd_mode_norm
