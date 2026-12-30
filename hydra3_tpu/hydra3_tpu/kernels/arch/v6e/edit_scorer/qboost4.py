from __future__ import annotations

import jax

from hydra3_tpu.config import V72ModelConfig
from hydra3_tpu.kernels.arch.v6e.edit_scorer.ops import edit_scorer_all_k_vmem
from hydra3_tpu.model import ParamsDict


def edit_scorer_all_k_qboost4_vmem(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array | None = None,
    desc_i8: jax.Array | None = None,
    cand_game_id: jax.Array | None = None,
    *,
    desc_bk: jax.Array | None = None,
    desc_u32: jax.Array | None = None,
    cand_feat_bf16: jax.Array | None = None,
    cand_offsets: jax.Array | None = None,
    legal_counts: jax.Array | None = None,
    legal_mask: jax.Array | None = None,
    return_dense_bk: bool = False,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_rank4: bool | None = None,
    w_q_rank4_opp: jax.Array | None = None,
    b_q_rank4_opp: jax.Array | None = None,
    fp32_matmul: bool = False,
    interpret: bool = False,
    sb_per_tile: int | None = None,
    enc_sb: jax.Array | None = None,
    orig_B: int | None = None,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None]:
    """Forward-only 24-ch (`_HEAD_CH_PAD_QB4 = 24`) VMEM Pallas All-K helper for 4-seat QBoost sweeps."""
    return edit_scorer_all_k_vmem(
        params,
        cfg,
        encoded,
        desc_i8,
        cand_game_id,
        desc_bk=desc_bk,
        desc_u32=desc_u32,
        cand_feat_bf16=cand_feat_bf16,
        cand_offsets=cand_offsets,
        legal_counts=legal_counts,
        legal_mask=legal_mask,
        return_dense_bk=return_dense_bk,
        u4=u4,
        emit_regret_head=emit_regret_head,
        fix_qmse_jacobian=fix_qmse_jacobian,
        return_q_rank4=return_q_rank4,
        return_q_opp_rank4=True,
        w_q_rank4_opp=w_q_rank4_opp,
        b_q_rank4_opp=b_q_rank4_opp,
        fp32_matmul=fp32_matmul,
        interpret=interpret,
        sb_per_tile=sb_per_tile,
        enc_sb=enc_sb,
        orig_B=orig_B,
    )
