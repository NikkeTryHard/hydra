"""Bit-exact Hydra 7.1.1 (27.9M, 8L W=512 F=1408 H=8, [39, 64] wire) JAX/TPU Inference Engine.

Matches CUDA `hydra3::v71::V71PolicyRunner` (`hydra3_cpp/cuda/v71/runtime/model_fwd.cu`,
`attnres_fwd.cu`, `attn_g1_fp32.cu`, `gelu_erff.cu`, `rmsnorm.cu`, `scorer_softcap.cu`) verbatim:
- Stem linear `[W, 64]` + bias + `[39, W]` role embeddings + Peri-LN stem RMSNorm.
- 8 Transformer blocks (vertically fused VMEM Pallas kernel on TPU BF16 via `hydra711_rollout_vmem`,
  or Python-unrolled zero-dynamic-slice XLA fallback for FP32/TF32/CPU):
  Full 16-sublayer AttnRes (`1 / sqrt(W)` key scaling), Peri-LN RMSNorm, fused `[4W, W]` QGKV
  projection (`[Q | G | K | V]` slice order), per-head QK-RMSNorm, unmasked SDPA + post-SDPA
  sigmoid G1 gate, post-attn RMSNorm, exact `erff` GELU FFN (`ff.0` with bias, `ff.2` no bias),
  and post-FFN RMSNorm.
- Cleaned v7.1 Edit Scorer (no `edit2_b`, no `score3_b`, no `null_seat`; 14-bit scalar flags;
  deduplicated unique removed-tile counts/reds; parameter-free RMSNorm; Gemma-2 `softcap=18.0`).
- Zero-gather dense MXU scorer factorization (`factored_scorer=True`) for TPU v6e-1 SOL alongside
  an explicit direct-gather reference path (`factored_scorer=False`) for bit-parity verification.
"""

from __future__ import annotations

from .infer import hydra711_forward_batch, hydra711_forward_pallas, make_hydra711_jit
from .weights import (
    V71_ACTION_KIND_COUNT,
    V71_ACTION_WIDTH,
    V71_LOGIT_SOFTCAP,
    V71_MATCH_TOKEN,
    V71_MAX_LEGAL_CANDS,
    V71_RMS_EPS,
    V71_SCALAR_FLAG_COUNT,
    V71_SEAT_TOKENS,
    V71_SELF_SEAT_TOKEN,
    V71_SEQ_LEN,
    V71_TILE_FACES,
    V71_TOKEN_WIDTH,
    Hydra711Config,
    Hydra711Params,
    expected_v71_safetensors_specs,
    init_synthetic_hydra711_params,
    load_hydra711_config,
    load_hydra711_params,
    load_hydra711_params_and_config,
    pack_hydra711_params,
)

__all__ = [
    "V71_ACTION_KIND_COUNT",
    "V71_ACTION_WIDTH",
    "V71_LOGIT_SOFTCAP",
    "V71_MATCH_TOKEN",
    "V71_MAX_LEGAL_CANDS",
    "V71_RMS_EPS",
    "V71_SCALAR_FLAG_COUNT",
    "V71_SEAT_TOKENS",
    "V71_SELF_SEAT_TOKEN",
    "V71_SEQ_LEN",
    "V71_TILE_FACES",
    "V71_TOKEN_WIDTH",
    "Hydra711Config",
    "Hydra711Params",
    "expected_v71_safetensors_specs",
    "hydra711_forward_batch",
    "hydra711_forward_pallas",
    "init_synthetic_hydra711_params",
    "load_hydra711_config",
    "load_hydra711_params",
    "load_hydra711_params_and_config",
    "make_hydra711_jit",
    "pack_hydra711_params",
]
