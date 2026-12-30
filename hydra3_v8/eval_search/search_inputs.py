"""Typed input bundles for wide eval-search host and JIT entry points."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class Stage1PassesInputs:
    runner: Any
    b1_np: Any
    b2_bias: Any
    b2d_np: Any
    b2w_l_np: Any
    b2w_l_on_dev: Any
    b2w_logits_all: Any
    b2w_p_np: Any
    best_hard: Any
    can_async_prefetch: Any
    cand_feat_u16: Any
    cb_np: Any
    compute_dealin_fn: Any
    ct_np: Any
    dedup_gate: Any
    def_count: Any
    desc_np: Any
    do_stage2_esc: Any
    enc_all: Any
    enc_on_dev: Any
    eq_lg_hard_np: Any
    esc_h_list: Any
    ess_hard: Any
    event_lens: Any
    events_u32: Any
    fallback_di: Any
    g_idx: Any
    g_wave: Any
    gather_enc_b2w_jit: Any
    gather_enc_jit: Any
    guard_kw: Any
    hard_ids: Any
    has_bnet_sp_all: Any
    has_infonce_sp_all: Any
    has_v73_in: Any
    jen_hard: Any
    k1_s1: Any
    k2_w: Any
    lc_np: Any
    lg_np: Any
    lw3_fn: Any
    lw_exact_np: Any
    lw_h_list: Any
    n_waves: Any
    need_p2_state: Any
    obscuro_k: Any
    obscuro_min_p: Any
    oo_np: Any
    oo_tau: Any
    oracle_s1_k1: Any
    ov_hard: Any
    p2_records: Any
    pur_hard: Any
    q_bar_0_hard: Any
    rii_np: Any
    s1_h_ids: Any
    safe_prior: Any
    search_pool: Any
    skip_s2_mask: Any
    sparta_kw: Any
    stage1_post_jit: Any
    starts: Any
    tact_high_np: Any
    tok_ext_u16: Any
    tok_pub_128: Any
    use_rb_ply0: Any
    use_s1_tail16: Any
    use_s1_tail32: Any
    use_unique_pps_sp: Any
    z_hard: Any


@dataclass
class Stage2PostInputs:
    actor_logits: Any
    legal_counts: Any
    q_priv_0: Any
    w_norm: Any
    ess_ratio: Any
    valid_frac: Any
    shortlist_mask: Any = None
    u_leaf: Any = None
    q_1ply: Any = None
    eq_logits: Any = None
    cert_bottom_mask: Any = None
    cert_top_mask: Any = None
    desc_bk: Any = None
    leaf_latched: Any = None
    w_norm_s2: Any = None
    dealin_probs_bk: Any = None
    hero_top2_south: Any = None
    is_sashikomi: Any = None
    is_tactical_high: Any = None
    tau_opd: Any = 0.10
    beta_eq: float = 0.02
    c_q: float = 0.45
    valid_min_frac: float = 0.50
    ess_min_ratio: float = 0.25
    jensen_thresh: float = 0.15
    jensen_scale: float = 0.20
    welch_z0: float = 1.50
    sigma_epi: float = 0.015
    surp_floor: float = 0.25
    surp_cap: float = 3.0
    stage2_rollout_blend: float = 1.0
    mfmc_gamma_min: float = 0.60
    mfmc_gamma_max: float = 0.90
    allow_self_eq: bool = False
    enable_safety_guard: bool = True
    use_safety_guard: bool = True
    use_split_half_guard: bool = True
    guard_z_min: float = 1.50
    guard_min_pi: float = 0.08
    guard_exempt_min_pi: float = 0.01
    di_drop_exempt_delta: float = 0.04
    guard_kan_min_pi: float = 0.30
    guard_kan_z_min: float = 2.0
    guard_blueprint_veto_pi: float = 0.85
    guard_blueprint_veto_z: float = 2.20
    di_guard_delta: float = 0.015
    di_guard_z_min: float = 2.00
    sparta_ev_mode: bool = False
    sparta_dq_min: float = 0.015
    sparta_dq_min_tactical: float = 0.010
    sparta_z_min: float = 0.0
    sparta_risky_di_dq_min: float = 0.0
    sparta_risky_di_z_min: float = 0.0
    obscuro_k: int = 0
    obscuro_min_p: float = 0.05
    skip_stage1_privq: bool = False


@dataclass
class Stage2PostJitInputs:
    esc_pad: Any
    lg_w: Any
    eq_lg_w: Any
    lc_w: Any
    desc_w: Any
    q_priv: Any
    w_norm: Any
    ess_j: Any
    vfrac_j: Any
    cb_w: Any
    ct_w: Any
    tau_w: Any
    sl_m_pad: Any
    u_leaf_pad: Any
    leaf_latched_pad: Any
    ct_raw_pad: Any
    q1_raw_pad: Any
    dealin_bk_pad: Any = None
    hero_top2_south_pad: Any = None
    sashikomi_mask_pad: Any = None
    is_tactical_high_pad: Any = None
    beta_mag: float = 0.0
    c_q: float = 0.45
    sigma_epi: float = 0.015
    welch_z0: float = 1.50
    obscuro_k: int = 0
    obscuro_min_p: float = 0.05
    stage2_rollout_blend: float = 1.0
    mfmc_gamma_max: float = 0.90
    allow_self_eq: bool = False
    enable_safety_guard: bool = True
    use_split_half_guard: bool = True
    guard_z_min: float = 1.50
    guard_min_pi: float = 0.08
    guard_kan_min_pi: float = 0.30
    guard_kan_z_min: float = 2.00
    guard_blueprint_veto_pi: float = 0.85
    guard_blueprint_veto_z: float = 2.20
    di_guard_delta: float = 0.015
    di_guard_z_min: float = 2.00
    sparta_ev_mode: bool = False
    sparta_dq_min: float = 0.015
    sparta_dq_min_tactical: float = 0.010
    sparta_z_min: float = 0.0
    sparta_risky_di_dq_min: float = 0.0
    sparta_risky_di_z_min: float = 0.0
    skip_stage1_privq: bool = False
    return_extra: bool = False


STAGE2_POST_JIT_DATA_FIELDS = (
    "esc_pad",
    "lg_w",
    "eq_lg_w",
    "lc_w",
    "desc_w",
    "q_priv",
    "w_norm",
    "ess_j",
    "vfrac_j",
    "cb_w",
    "ct_w",
    "tau_w",
    "sl_m_pad",
    "u_leaf_pad",
    "leaf_latched_pad",
    "ct_raw_pad",
    "q1_raw_pad",
    "dealin_bk_pad",
    "hero_top2_south_pad",
    "sashikomi_mask_pad",
    "is_tactical_high_pad",
)

STAGE2_POST_JIT_META_FIELDS = (
    "beta_mag",
    "c_q",
    "sigma_epi",
    "welch_z0",
    "obscuro_k",
    "obscuro_min_p",
    "stage2_rollout_blend",
    "mfmc_gamma_max",
    "allow_self_eq",
    "enable_safety_guard",
    "use_split_half_guard",
    "guard_z_min",
    "guard_min_pi",
    "guard_kan_min_pi",
    "guard_kan_z_min",
    "guard_blueprint_veto_pi",
    "guard_blueprint_veto_z",
    "di_guard_delta",
    "di_guard_z_min",
    "sparta_ev_mode",
    "sparta_dq_min",
    "sparta_dq_min_tactical",
    "sparta_z_min",
    "sparta_risky_di_dq_min",
    "sparta_risky_di_z_min",
    "skip_stage1_privq",
    "return_extra",
)


@dataclass
class AdapterBootInputs:
    cfg: Any
    is_v73: Any
    wire_v: Any
    max_ev: Any
    hero_cfg: Any
    sh: Any
    is_cpu: Any
    need_privq_boot: Any
    s2_cap: Any
    s2_buckets: Any
    s2_actor_inf: Any
    style_infs: Any
    vpub_boot: Any
    privq_boot: Any
    u4_np: Any
    pool_obj: Any
    sp_cpp: Any
    vgrp_mlp: Any
    s2_actor_flat_words: Any
    s2_boot_flat_words: Any
    s2_actor_flat_jits: Any
    s2_boot_flat_jits: Any
    s2_vpub_flat_jits: Any
    s2_pub_split_specs: Any
    s2_boot_split_specs: Any
    s2_actor_cfg: Any
    s2_boot_jit: Any
    s2_vpub_jit: Any
    bnet_sample_jit: Any
    bnet_params: Any
    infonce_score_jit: Any
    infonce_params: Any
    use_infonce: Any
    ic_use_physics: Any
    s2_actor_jit: Any
    mext: Any
    fbs_fn: Any
    privq_cfg: Any
    privq_rkops: Any
    vpub_cfg: Any
    vpub_rkops: Any
    rkops: Any
    u4_d: Any
