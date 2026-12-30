from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ...config import VR2_AIVAT_CHANNELS, V72ModelConfig, V72RlConfig
from ...model import ParamsDict
from ...optim import (
    edm2_sigma_rel_to_gamma,
    resolve_opt_mode,
)
from ...rl_loss import (
    compute_vr2_trace_and_gram,
)
from ...s3_symmetry import (
    project_s3_equiv_params,
)
from ...tpu_buffers import Vr2AivatEstimator
from ..constants_sampling import _fn_accepts_kwarg
from ..replay_archive import S34OorasuReplayArchive


def init_model_flags(
    self: Any,
    actor_cfg: V72ModelConfig,
    privq_cfg: V72ModelConfig,
    rl_cfg: V72RlConfig,
    *,
    init_actor_kl_ref: ParamsDict | None,
    B_micro_init: int,
) -> str:
    self._cstar_cat_np = np.ones((4,), dtype=np.float32)
    # TETHER Empirical-Bayes ratio-of-EMAs accumulators (per-category has_ema matching CUDA!)
    self._ema_cstar_num = np.zeros((4,), dtype=np.float64)
    self._ema_cstar_den = np.zeros((4,), dtype=np.float64)
    self._ema_cstar_has = np.zeros((4,), dtype=np.bool_)
    self._ema_cstar_inited = False
    # P0-07: Strictly lagged F_{g-1} CRN-4 LOO beta in [-3.0, 1.0] (never in-sample!)
    self._crn_loo_beta_lag: float = 0.0
    self._ema_crn_num: float = 0.0
    self._ema_crn_den: float = 0.0
    self._ema_crn_inited: bool = False
    # Optional decoupled slow evaluation EMA (eval_ema_beta > 0, e.g. 0.996 on 65k dec/gen)
    self._actor_eval_ema: ParamsDict | None = None
    self._eval_ema_steps: int = 0
    # Optional fused EDM2 dual power-function EMA (arXiv:2312.02696, zero extra JITs/recompiles)
    self._enable_edm2_ema: bool = bool(getattr(rl_cfg, "enable_edm2_ema", False))
    raw_edm2_sigmas = getattr(rl_cfg, "edm2_sigmas", (0.05, 0.10))
    self._edm2_sigmas: tuple[float, float] = (
        float(raw_edm2_sigmas[0]),
        float(raw_edm2_sigmas[1]),
    )
    self._edm2_gammas: tuple[float, float] = (
        (
            edm2_sigma_rel_to_gamma(self._edm2_sigmas[0]),
            edm2_sigma_rel_to_gamma(self._edm2_sigmas[1]),
        )
        if self._enable_edm2_ema
        else (0.0, 0.0)
    )
    self._actor_edm2_emas: list[ParamsDict] | None = None
    self._edm2_step: int = 0
    # Optional frozen BC Reverse-KL anchor (kl_ref_frozen_bc) or periodic NashPG snapshot
    if rl_cfg.kl_ref_frozen_bc and init_actor_kl_ref is None:
        raise ValueError(
            "kl_ref_frozen_bc=True requires init_actor_kl_ref to be provided at trainer init"
        )
    if init_actor_kl_ref is not None:
        kl_ref_in = (
            project_s3_equiv_params(init_actor_kl_ref)
            if self.actor_cfg.enable_s3_equiv
            else init_actor_kl_ref
        )
        self._actor_kl_ref: ParamsDict | None = jax.tree.map(
            lambda x: jax.device_put(jnp.array(x, copy=True), self._sharding),
            kl_ref_in,
        )
    else:
        self._actor_kl_ref = None
    self._last_kl_ref_gen: int = int(rl_cfg.stage_start_gen)
    # v7.2.1 dynamic Decoupled-GAE, dynamic kl_ema cosine anneal, Pion/Hyperball phase switches,
    # and Event-GRU Gen-0/stage-init snapshot for dw1_cos_init / dw2_cos_init telemetry.
    self._use_decoupled_gae_inter: bool = (not rl_cfg.use_vgrp) and (
        min(float(rl_cfg.gae_lam_inter_start), float(rl_cfg.gae_lam_inter_end))
        < float(rl_cfg.gae_lambda) - 1.0e-6
    )
    self._use_dynamic_clip: bool = bool(
        rl_cfg.decay_clip or float(getattr(rl_cfg, "clip_power", 0.0)) > 0.0
    )
    ks_ckpt_str = str(getattr(rl_cfg, "kickstart_teacher_ckpt", "") or "").strip()
    ks_beta_start_f = float(getattr(rl_cfg, "kickstart_beta_start", 0.0))
    ks_decay_gens_i = int(getattr(rl_cfg, "kickstart_decay_gens", 0))
    self._has_kickstart: bool = bool(
        ks_ckpt_str and (ks_beta_start_f > 0.0) and (ks_decay_gens_i > 0)
    )
    self._kickstart_temp: float = float(getattr(rl_cfg, "kickstart_temp", 1.75))
    self._ks_teacher_calls: int = 0
    kl_ema_pow = float(getattr(rl_cfg, "kl_ema_power", 0.0))
    self._use_dynamic_kl_ema: bool = bool(
        (
            (float(rl_cfg.kl_ema_beta) > 0.0)
            if kl_ema_pow > 0.0
            else (float(rl_cfg.kl_ema_end) >= 0.0)
        )
        or (
            self._has_kickstart
            and bool(getattr(rl_cfg, "kickstart_suppress_kl_ema", True))
            and (float(rl_cfg.kl_ema_beta) > 0.0)
        )
    )
    self._use_dynamic_fwd_kl_scale: bool = bool(
        any(float(w) > 0.0 for w in rl_cfg.kl_unif_fwd_cat_weights)
        and abs(float(getattr(rl_cfg, "kl_unif_fwd_scale_end", 1.0)) - 1.0) > 1.0e-12
    )
    self._resolved_opt_mode: str = resolve_opt_mode(rl_cfg)
    self._use_pion_warmup: bool = (
        self._resolved_opt_mode == "pion" and int(rl_cfg.pion_start_gen) > 0
    )
    self._use_opt_phase_switch: bool = self._use_pion_warmup or (
        bool(rl_cfg.enable_hyperball) and int(rl_cfg.hyperball_start_gen) > 0
    )
    self._actor_pion_inited: bool = False
    self._critic_pion_inited: bool = False
    self._init_dw1_np: np.ndarray | None = None
    self._init_dw2_np: np.ndarray | None = None
    self._init_dw1_d: jax.Array | None = None
    self._init_dw2_d: jax.Array | None = None
    self._actor_mb_step_by_phase: dict[tuple[bool, bool], Any] = {}
    self._actor_apply_accum_opt_by_phase: dict[tuple[bool, bool], Any] = {}
    self._critic_mb_step_by_phase: dict[tuple[bool, bool], Any] = {}
    # VR-2 / VR-3 Correlation-Cholesky AIVAT + Opening-Deal Reshuffle + DrawCV-37 + Opp4Cat + OTB
    self._use_actor_qpub: bool = bool(float(getattr(rl_cfg, "actor_qpub_rank4_weight", 0.0)) > 0.0)
    self._use_actor_vh_priv: bool = bool(float(getattr(rl_cfg, "actor_vh_priv_blend", 0.0)) > 0.0)
    self._use_draw_cv37: bool = bool(float(getattr(rl_cfg, "draw_cv37_weight", 0.0)) > 0.0)
    if self._use_draw_cv37 and (not bool(getattr(rl_cfg, "privq_factorization_a", False))):
        raise ValueError(
            "DrawCV-37 (draw_cv37_weight > 0) requires privq_factorization_a=True "
            "to prevent future-wall leakage in PrivQ features."
        )
    _eff_ce_init = rl_cfg.critic_epochs if rl_cfg.critic_epochs > 0 else rl_cfg.ppo_epochs
    _all_crit_steps_have_tv = (
        (not self._has_fork_feature)
        or bool(getattr(rl_cfg, "tv_every_mb", False))
        or (_eff_ce_init == 1 and rl_cfg.num_minibatches == 1)
    )
    self._can_skip_crit_slab_pure_tv: bool = bool(
        self._has_tv_feature
        and (float(getattr(rl_cfg, "critic_rollout_weight", 1.0)) <= 0.0)
        and (int(rl_cfg.critic_replay_gens) == 0)
        and (not self._use_draw_cv37)
        and _all_crit_steps_have_tv
    )
    self._use_actor_gpa: bool = bool(
        (not actor_cfg.is_priv_qcritic)
        and float(getattr(rl_cfg, "actor_gpa_mu_x", 0.0)) > 0.0
        and float(getattr(rl_cfg, "actor_gpa_mu_y", 0.0)) > 0.0
    )
    if self._use_actor_gpa and rl_cfg.enable_hyperball:
        raise ValueError("Smooth GPA incompatible with Soft-Hyperball")
    self._actor_gpa_synced_after_warmup: bool = int(rl_cfg.critic_warmup_gens) <= 0
    self._s34_reset_prob: float = float(getattr(rl_cfg, "s34_reset_prob", 0.0))
    if self._s34_reset_prob > 0.0 and int(rl_cfg.crn_group) != 1:
        raise ValueError(
            f"D3 South-3/4 Oorasu replay (s34_reset_prob={self._s34_reset_prob}) "
            f"requires crn_group == 1 (got crn_group={rl_cfg.crn_group})"
        )
    self._s34_archive: S34OorasuReplayArchive | None = (
        S34OorasuReplayArchive(
            cap=int(getattr(rl_cfg, "s34_archive_cap", 8192)),
            seed=self.seed + 34034,
        )
        if self._s34_reset_prob > 0.0
        else None
    )
    self._configured_pool_ids: set[int] = set()
    _has_qb4_init = bool(
        privq_cfg.is_priv_qcritic
        and privq_cfg.enable_dist_q_rank4
        and privq_cfg.enable_qboost_4seat
    )
    self._use_vr2: bool = bool(rl_cfg.aivat_in_rl)
    self._use_vr2_by_profile: bool = bool(
        self._use_vr2 and self._use_multi_utility and self._mu_k > 1
    )
    self._use_imag_deal: bool = bool(rl_cfg.aivat_in_rl and rl_cfg.imag_deal_m > 0)
    self._aivat_base_ch: int = (
        28 if bool(getattr(rl_cfg, "aivat_v28", False)) else VR2_AIVAT_CHANNELS
    )
    self._use_vr3_opp_cv4: bool = bool(
        self._use_vr2
        and getattr(rl_cfg, "vr3_opp_cv_4cat", False)
        and _has_qb4_init
        and _fn_accepts_kwarg(compute_vr2_trace_and_gram, "opp_cv4_cat_tb")
    )
    self._use_vr3_draw_cv37: bool = bool(
        self._use_vr2
        and self._use_draw_cv37
        and _fn_accepts_kwarg(compute_vr2_trace_and_gram, "draw_cv37_tb")
    )
    self._use_vr3_otb: bool = bool(
        self._use_vr2
        and getattr(rl_cfg, "vr3_otb_baseline", False)
        and _fn_accepts_kwarg(compute_vr2_trace_and_gram, "otb_phi_state_tb")
    )
    self._use_vr3_oos_shrink: bool = bool(
        self._use_vr2
        and getattr(rl_cfg, "aivat_oos_shrink", False)
        and _fn_accepts_kwarg(compute_vr2_trace_and_gram, "aivat_oos_shrink")
    )
    self._use_vr3_aux: bool = bool(
        (self._use_vr3_otb or self._use_vr3_oos_shrink)
        and _fn_accepts_kwarg(compute_vr2_trace_and_gram, "return_vr3_aux")
    )
    # Note: OTB 11-col state baseline lives in separate Vr2AivatEstimator.G_state / w_state_lag
    self._vr2_dim: int = (
        self._aivat_base_ch
        + 1
        + (4 if self._use_vr3_opp_cv4 else 0)
        + (2 if self._use_vr3_draw_cv37 else 0)
    )
    _vr2_est_kw: dict[str, Any] = {}
    if _fn_accepts_kwarg(Vr2AivatEstimator.__init__, "aivat_cols"):
        _vr2_est_kw.update(
            aivat_cols=self._aivat_base_ch,
            opp_cv4_cat=self._use_vr3_opp_cv4,
            draw_cv37_cols=(2 if self._use_vr3_draw_cv37 else 0),
            otb_state_dim=(11 if self._use_vr3_otb else 0),
            aivat_oos_shrink=self._use_vr3_oos_shrink,
        )
    self._vr2_estimator: Vr2AivatEstimator | None = (
        Vr2AivatEstimator(
            imag_deal_m=rl_cfg.imag_deal_m,
            corr_ridge=rl_cfg.aivat_ridge,
            ema_beta=rl_cfg.aivat_ema_beta,
            max_abs_w=rl_cfg.aivat_max_abs_w,
            dim=self._vr2_dim,
            **_vr2_est_kw,
        )
        if self._use_vr2
        else None
    )
    if (
        self._vr2_estimator is not None
        and self._aivat_base_ch != VR2_AIVAT_CHANNELS
        and rl_cfg.imag_deal_m > 0
    ):
        self._vr2_estimator.w_lag[:] = 0.0
        self._vr2_estimator.w_lag[self._aivat_base_ch] = np.float32(self._vr2_estimator.init_w_ch20)
    if self._use_vr2_by_profile:
        init_w20_p = (
            float(rl_cfg.imag_deal_m) / float(rl_cfg.imag_deal_m + 1)
            if rl_cfg.imag_deal_m > 0
            else 0.0
        )
        self._vr2_G_k: np.ndarray | None = np.zeros(
            (self._mu_k, self._vr2_dim, self._vr2_dim), dtype=np.float64
        )
        self._vr2_b_k: np.ndarray | None = np.zeros((self._mu_k, self._vr2_dim), dtype=np.float64)
        self._vr2_n_k: np.ndarray | None = np.zeros((self._mu_k,), dtype=np.float64)
        self._vr2_has_k: np.ndarray | None = np.zeros((self._mu_k,), dtype=np.bool_)
        self._vr2_w_lag_k: np.ndarray | None = np.zeros(
            (self._mu_k, self._vr2_dim), dtype=np.float32
        )
        if init_w20_p > 0.0:
            self._vr2_w_lag_k[:, self._aivat_base_ch] = np.float32(init_w20_p)
    else:
        self._vr2_G_k = None
        self._vr2_b_k = None
        self._vr2_n_k = None
        self._vr2_has_k = None
        self._vr2_w_lag_k = None
    self._imag_chunk_b: int = B_micro_init
    self._imag_pad_bufs: tuple[np.ndarray, ...] | None = None
    self._zero_ch20_d: jax.Array | None = None
    self._aivat_delta20_host: np.ndarray | None = None
    self._draw_obs_tile37_host: np.ndarray | None = None
    self._draw_u37_host: np.ndarray | None = None
    self._draw_is_new_host: np.ndarray | None = None
    self._draw_seat_host: np.ndarray | None = None
    if self._has_fork_feature:
        self._fork_actual_pairs = self._fork_shapes(use_2c=True)[0]
    else:
        self._fork_actual_pairs = 0
    return ks_ckpt_str
