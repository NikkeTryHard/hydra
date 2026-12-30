"""Bit-exact Hydra3 v7.2 RL losses, Semi-MDP GAE/Q-Boosting, and static-shape segment ops.

Matches all_actions_qpriv.cu, v72_rl_ops.cu, v72_model_bwd.cu, v72_heads.cu,
and v8_simbav2_hlgauss.cu.
"""

from __future__ import annotations

import dataclasses
import math
import struct
from functools import partial
from pathlib import Path
from typing import Any, Literal, NamedTuple, overload

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.scipy.special import erf

from ..config import (
    HL_GAUSS_MAX,
    HL_GAUSS_MIN,
    HL_GAUSS_SIGMA,
    SEQ_LEN,
    V72ModelConfig,
    V72RlConfig,
    hlgauss_bin_edges,
    supports_vertical_vmem_backbone,
)
from ..model import (
    ParamsDict,
    _apply_cand_direct_post_vmem,
    _apply_chi_geom_emb,
    _decode_chi_geom_onehot,
    _decode_edit_desc,
    _fn_accepts_kwarg,
    _gemm_bf16,
    _gemm_bf16_to_f32,
    _pack_shared_scorer_table,
    _per_tile_readout_dispatch,
    assignment4x4_perm24_and_marginals,
    b1_cd1_fused_kl_loss,
    backbone_forward,
    cand_target_head_forward,
    draw_cv37_forward,
    edit_scorer_chosen_forward,
    edit_scorer_forward,
    extract_chosen_sc_mid_act,
    forward_model,
    privq_tql_attn_entropy_probe,
    reading_target_heads_forward,
    reading_target_heads_forward_sb,
    softmax_rank4_st,
)
from ..s3_symmetry import sanitize_tok_pub_s3
from ..single_interv import compute_balanced_gate_delta_hat, compute_rb_gate_surrogate
from ..tpu_buffers import solve_vr2_ridge_by_profile
from ..vgrp_h3grp2 import ranks4_to_perm_index
from .actor_mb import (
    actor_minibatch_loss,
)
from .common import (
    _GRP2_MAGIC,
    _GRP_MAGIC,
    _GRP_PERM_MARG,
    _GRP_PERMS24,
    PERM24_LOSS_SCALE,
    SingleIntervActorBatch,
)
from .fork_pair import (
    privq_fork_pair_loss,
)
from .gae import (
    GaeOutputs,
    compute_semimdp_gae,
)
from .h3grp import (
    H3GrpOracle,
    apply_crn_group_loo,
)
from .kl_cov import (
    _extract_packed_col112_f32,
    _score_tapped_loop_logits,
    _TapBackboneVertProxy,
    compute_kl_cov_penalty,
    kl_cov_selection_mask,
)
from .opd_chosen import (
    _chosen_q_rank4_opp_ce_loss,
    opd_buffer_minibatch_loss,
)
from .ppo_aux import (
    _bce_elem_with_logits,
    _classify_decisions,
    _conditional_riichi_dama_fkl_dense,
    _conditional_riichi_dama_fkl_ragged,
    _eval_hbspo_surr,
    _eval_ppo_surr,
    _huber_loss,
    kl_cov_selection_weights,
    privq_tql_attn_entropy_loss,
    reading_target_aux_loss,
)
from .privq import (
    privq_minibatch_loss,
    privq_tv_loss,
)
from .rank4_distill_losses import (
    _barrel_left_roll_axis1_4,
    _barrel_right_roll_last4,
    _gather_seat4_f32,
    actor_qpub_rank4_distill_loss,
    bce_with_logits_mean,
    build_otb_phi_state_11,
    compute_draw_cv37_trace,
    critic_assign4x4_ce_loss,
    draw_cv37_centered_mse_loss,
    rank4_soft_blend_ce_loss,
    split_draw_cv37_own_opp,
    unpack_b2_bits,
)
from .segment_ops import (
    _assign4x4_ds_nll_per_row,
    _assign4x4_ds_nll_per_row_bwd,
    _assign4x4_ds_nll_per_row_fwd,
    _decode_probs_f32_sg,
    critic_perm24_ce_loss,
    hlgauss_ce_loss,
    hlgauss_open_tail_10k_probs,
    hlgauss_soft_blend_ce_loss,
    hlgauss_target_probs,
    rank4_soft_ce_loss,
    sample_gumbel_actions,
    sample_gumbel_actions_dense_bk,
    segment_log_softmax,
)
from .vr2 import (
    compute_vr2_trace_and_gram,
    estimate_opp_cv_cstar,
)

__all__ = (
    "HL_GAUSS_MAX",
    "HL_GAUSS_MIN",
    "HL_GAUSS_SIGMA",
    "PERM24_LOSS_SCALE",
    "SEQ_LEN",
    "_GRP2_MAGIC",
    "_GRP_MAGIC",
    "_GRP_PERMS24",
    "_GRP_PERM_MARG",
    "Any",
    "GaeOutputs",
    "H3GrpOracle",
    "Literal",
    "NamedTuple",
    "ParamsDict",
    "Path",
    "SingleIntervActorBatch",
    "V72ModelConfig",
    "V72RlConfig",
    "_TapBackboneVertProxy",
    "_apply_cand_direct_post_vmem",
    "_apply_chi_geom_emb",
    "_assign4x4_ds_nll_per_row",
    "_assign4x4_ds_nll_per_row_bwd",
    "_assign4x4_ds_nll_per_row_fwd",
    "_barrel_left_roll_axis1_4",
    "_barrel_right_roll_last4",
    "_bce_elem_with_logits",
    "_chosen_q_rank4_opp_ce_loss",
    "_classify_decisions",
    "_conditional_riichi_dama_fkl_dense",
    "_conditional_riichi_dama_fkl_ragged",
    "_decode_chi_geom_onehot",
    "_decode_edit_desc",
    "_decode_probs_f32_sg",
    "_eval_hbspo_surr",
    "_eval_ppo_surr",
    "_extract_packed_col112_f32",
    "_fn_accepts_kwarg",
    "_gather_seat4_f32",
    "_gemm_bf16",
    "_gemm_bf16_to_f32",
    "_huber_loss",
    "_pack_shared_scorer_table",
    "_per_tile_readout_dispatch",
    "_score_tapped_loop_logits",
    "actor_minibatch_loss",
    "actor_qpub_rank4_distill_loss",
    "annotations",
    "apply_crn_group_loo",
    "assignment4x4_perm24_and_marginals",
    "b1_cd1_fused_kl_loss",
    "backbone_forward",
    "bce_with_logits_mean",
    "build_otb_phi_state_11",
    "cand_target_head_forward",
    "compute_balanced_gate_delta_hat",
    "compute_draw_cv37_trace",
    "compute_kl_cov_penalty",
    "compute_rb_gate_surrogate",
    "compute_semimdp_gae",
    "compute_vr2_trace_and_gram",
    "critic_assign4x4_ce_loss",
    "critic_perm24_ce_loss",
    "dataclasses",
    "draw_cv37_centered_mse_loss",
    "draw_cv37_forward",
    "edit_scorer_chosen_forward",
    "edit_scorer_forward",
    "erf",
    "estimate_opp_cv_cstar",
    "extract_chosen_sc_mid_act",
    "forward_model",
    "hlgauss_bin_edges",
    "hlgauss_ce_loss",
    "hlgauss_open_tail_10k_probs",
    "hlgauss_soft_blend_ce_loss",
    "hlgauss_target_probs",
    "jax",
    "jnp",
    "kl_cov_selection_mask",
    "kl_cov_selection_weights",
    "lax",
    "math",
    "np",
    "opd_buffer_minibatch_loss",
    "overload",
    "partial",
    "privq_fork_pair_loss",
    "privq_minibatch_loss",
    "privq_tql_attn_entropy_loss",
    "privq_tql_attn_entropy_probe",
    "privq_tv_loss",
    "rank4_soft_blend_ce_loss",
    "rank4_soft_ce_loss",
    "ranks4_to_perm_index",
    "reading_target_aux_loss",
    "reading_target_heads_forward",
    "reading_target_heads_forward_sb",
    "sample_gumbel_actions",
    "sample_gumbel_actions_dense_bk",
    "sanitize_tok_pub_s3",
    "segment_log_softmax",
    "softmax_rank4_st",
    "solve_vr2_ridge_by_profile",
    "split_draw_cv37_own_opp",
    "struct",
    "supports_vertical_vmem_backbone",
    "unpack_b2_bits",
)
