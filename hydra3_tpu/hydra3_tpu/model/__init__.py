"""100%-bit-faithful JAX implementation of Hydra3 v7.2 Actor & PrivQCritic.

Matches the verified CUDA reference equations across Event-GRU, Stem/Block-AttnRes, EditScorer,
ValueHead, and BeliefHeads. Re-exports the former `hydra3_tpu.model` module namespace.
"""

from __future__ import annotations

from importlib import import_module
from re import findall
from typing import Any

_LAZY_EXPORTS = {
    ".stem": findall(
        r"\S+",
        "ModelOutputs ParamsDict _EDGE_TYPE_39X39 _EDGE_TYPE_39X39_DIRECTED "
        "_S4_MARG_IDX_6X4X4 _S4_PERMS_NP _S4_PERMS_SEAT_TO_RANK _S4_R0_NP "
        "_S4_R1_NP _S4_R2_NP _S4_R3_NP _arr _bf16 "
        "_block_attnres _bmm_nn_bf16 _bmm_nn_bf16_bwd _bmm_nn_bf16_fwd "
        "_bmm_nt_bf16_to_f32 _bmm_nt_bf16_to_f32_bwd _bmm_nt_bf16_to_f32_fwd "
        "_compute_stem_r0 _f32 "
        "_fn_accepts_kwarg _gemm_bf16 _gemm_bf16_to_f32 _gemm_bf16_to_f32_bwd "
        "_gemm_bf16_to_f32_fwd _red5_proj_bf16 _red5_proj_bf16_bwd "
        "_red5_proj_bf16_fwd _rmsnorm_bf16 _tile37_to_face _unpack_desc_u32_to_bk "
        "assignment4x4_perm24_and_marginals boardmix_stem_forward",
    ),
    ".scorer_post": findall(
        r"\S+",
        "_apply_cand_direct_post_vmem _cand_direct_delta "
        "_center_valid_logits_bk_fp32 _center_valid_logits_tc_fp32 "
        "_extract_kind_from_desc_u32",
    ),
    ".value_critic": findall(
        r"\S+",
        "_PMA4_VALID_12X128_LIST _align_u4_to_q_rank4 "
        "_build_pma4_mask_12x128_list _has_qboost_4seat_head "
        "_is_tpu_lowering_target _pma4_pool_sb_xla _pma4_pool_sb_xla_bwd "
        "_pma4_pool_sb_xla_fwd _reprice_q_rank4_from_logits "
        "_reprice_q_rank4_st_bwd _reprice_q_rank4_st_fwd _reprice_q_rank4_st_impl "
        "_softmax_rank4_st_bwd _softmax_rank4_st_fwd _softmax_rank4_st_impl "
        "_value_head_mlp_tail reprice_q4_rel_from_rank4 reprice_q_rank4_st "
        "softmax_rank4_st value_head_forward value_head_forward_sb",
    ),
    ".event_gru": findall(
        r"\S+",
        "_select_event_gru_fused_40_op _unpack_reading_sb _unpack_reading_sb_bwd "
        "_unpack_reading_sb_fwd event_gru_forward reading_target_heads_forward "
        "reading_target_heads_forward_sb",
    ),
    ".backbone": findall(r"\S+", "backbone_forward"),
    ".scorer_dispatch": findall(r"\S+", "privq_tql_attn_entropy_probe"),
    ".per_tile_readout": findall(
        r"\S+",
        "_per_tile_flat_logits _per_tile_readout_dispatch "
        "_unpack_per_tile_sb _unpack_per_tile_sb_bwd _unpack_per_tile_sb_fwd "
        "cand_target_head_forward desc_bk_to_readout_idx draw_cv37_forward "
        "edit_scorer_chosen_forward per_tile_readout_forward",
    ),
    ".edit_scorer": findall(
        r"\S+",
        "_apply_chi_geom_emb _decode_chi_geom_onehot _decode_edit_desc "
        "_edit_scorer_chosen_mid_act _edit_scorer_head_from_mid_act "
        "_edit_scorer_mid_act _edit_scorer_mlp_tail _ensure_enc_b39 "
        "_fast_silu_bf16 _fast_silu_f32 _pack_shared_scorer_table extract_all_k_sc_mid_act "
        "extract_chosen_sc_mid_act",
    ),
    ".forward_privq": findall(r"\S+", "edit_scorer_forward"),
    ".belief_cd1": findall(
        r"\S+",
        "_BELIEF_G_ZR_21_LIST _b1_cd1_fused_kl_loss_impl _b1_fused_kl_bwd "
        "_b1_fused_kl_fwd _b1_sinkhorn_bwd _b1_sinkhorn_fwd _b1_sinkhorn_fwd_impl "
        "_belief_heads_proj_sb_xla _build_belief_g_zr_21_list "
        "_extract_belief_zr_sb _extract_belief_zr_sb_bwd "
        "_extract_belief_zr_sb_fwd _schur_4x4_backward _split_belief_tokens "
        "_split_belief_tokens_bwd _split_belief_tokens_fwd _split_belief_zr_sb "
        "_split_belief_zr_sb_bwd _split_belief_zr_sb_fwd _unpack_belief_tiles_sb "
        "_unpack_belief_tiles_sb_bwd _unpack_belief_tiles_sb_fwd "
        "b1_cd1_fused_kl_loss b1_sinkhorn belief_heads_forward "
        "belief_heads_forward_sb",
    ),
    ".forward_actor": findall(r"\S+", "forward_model"),
    "..config": findall(
        r"\S+",
        "BELIEF_RANK HEAD_DIM MAX_ATTNRES_SOURCES READOUT_GLOB_SLOTS RED5_FACES "
        "SEQ_LEN V72ModelConfig attnres_source_slots build_edge_type_39x39 "
        "build_edge_type_39x39_directed supports_vertical_vmem_backbone",
    ),
    "..kernels.event_gru_vmem": findall(r"\S+", "compute_next_info"),
    "..kernels.stem_pack_3g_packed_vmem": findall(r"\S+", "unpack_tok_pub_packed_jax"),
    "..s3_symmetry": findall(r"\S+", "sanitize_tok_pub_s3 sanitize_tok_pub_s3_packed"),
    "..vgrp_h3grp2": findall(r"\S+", "perms24_to_marginals4x4"),
}


_EXPORTS_BY_NAME = {name: mod for mod, group in _LAZY_EXPORTS.items() for name in group}


def __getattr__(name: str) -> Any:
    mod = _EXPORTS_BY_NAME.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(mod, __name__), name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS_BY_NAME))
