"""Wait-Conditioned 13-Step Autoregressive B-Net v7.3 (JAX / TPU XLA).

Architecture (~4.73M params = ~9.5 MiB BF16):
- Step 0 (Joint Opponent Wait Head, ~36K params): sequential 3-seat conditional head
  predicting `(u_0, u_1, u_2) in {0..34}^3` (`34 = not_tenpai`) over detached `enc_final`
  zone/tile tokens + optional detached Actor `b2_wait_logits [B, 3, 34]` residual.
  Hard-masks `u_z = 34` and genbutsu/exhausted faces to `-inf` whenever opponent `z` is in Riichi.
- Steps 1..12 (12 Suit-Block Causal Transformer, D=384, L=3, H=6, F=768):
  Conditions on `ctx_in` (`148` prefix counts + `4` remaining row caps + `105` `one_hot(u_{0:2})`
  = `257` cols) + pooled `enc_final` + Seat x Tile-Face rank-16 bilinear skip (`0.25 * <s_z, t_f> + b_red`)
  matching `hydra3_cpp/cuda/v72/common/v72_bnet.cu:58-194`.
- Exact Conserved Multivariate-Hypergeometric Face Kernel (`<= 35` compositions per face)
  with 14-subset Hall marriage lookahead: guarantees 100% exact `row_sum`, `col_sum`, `aka5` caps,
  and 1:1 bit-consistent `log q_phi(w, u | enc)` between `bnet_v73_sample_worlds` and
  `bnet_v73_log_prob` (fixing P1-24 Residual Bayes & P1-25 metadata auditing).
"""

from __future__ import annotations

from importlib import import_module
from re import findall
from typing import Any

_LAZY_EXPORTS = {
    "._core": findall(
        r"\S+",
        "BLOCK_LENS BLOCK_STARTS BNET_BLOCKS BNET_CTX_DIM BNET_FACES37 BNET_INV_MAX_REM "
        "BNET_MAX_COMPS BNET_MAX_FACES_PER_BLOCK BNET_MAX_REM BNET_NOT_TENPAI "
        "BNET_PREFIX_DIM BNET_TOTAL_COMPS BNET_WAIT_CLASSES BNET_WAIT_OH_DIM BNET_ZONES "
        "BNetLogProbOutput BNetSampleOutput BNetV73Config BNetV73TrainState "
        "FACE37_TO_TOK34 NamedTuple ParamsDict _BLK_FACE_IDS_NP _BLK_SLOT_VALID_NP "
        "_BLOCK_PREFIX_MASK_NP _COMP175_INC_T_NP _COMP175_K_T_NP _COMP175_SUB14_FLAT_NP "
        "_COMP70_INC_T_NP _COMP70_K_T_NP _COMP70_SUB14_NP _COMP70_TOTAL_NP "
        "_COMP_IDX_LUT_NP _COMP_TABLE_NP _COMP_VALID_NP _COMP_VALID_T_NP "
        "_FACE37_IS_RED_NP _FACE37_TO_TOK34_NP _FACE_TO_BLK_NP _FACE_TO_SLOT_NP "
        "_LOG_COMB_NP _SB_MEAN_ZONE_15X128_NP _SUBSET_MASK_14_NP _bf16 "
        "_build_sb_mean_zone_15x128 _build_static_tables _f32 _linear_bf16 "
        "_linear_bf16_f32 _linear_bf16_f32_bwd _linear_bf16_f32_fwd _masked_log_softmax "
        "_masked_softmax_bf16 _masked_softmax_bf16_bwd _masked_softmax_bf16_fwd "
        "_rmsnorm _rmsnorm_bwd _rmsnorm_fwd _rmsnorm_linear_bf16 "
        "_rmsnorm_linear_bf16_f32 _rmsnorm_linear_bf16_f32_bwd "
        "_rmsnorm_linear_bf16_f32_fwd _swiglu_bf16 _swiglu_bf16_bwd _swiglu_bf16_fwd "
        "dataclass jax jnp lax math np partial",
    ),
    "._conditioning": findall(
        r"\S+",
        "_apply_cond_dropout _compute_sf_residual _encode_bnet_conditioning "
        "_prepare_wait_cond _project_tiles_sb_f32 _project_tiles_sb_f32_bwd "
        "_project_tiles_sb_f32_fwd _riichi_wait_valid_mask _riichi_wait_valid_mask_3_bminor "
        "_wait_log_probs_from_cond_bminor _wait_seat_logits _wait_seat_raw35 "
        "bnet_v73_wait_log_probs expected_bnet_v73_specs init_bnet_v73_params "
        "init_bnet_v73_train_state",
    ),
    "._scoring": findall(
        r"\S+",
        "_analytical_log_comb_20n _compute_future_supply_14 _face_composition_log_probs "
        "_face_log_z_70 _face_log_z_70_bwd _face_log_z_70_fwd _face_log_z_70_impl "
        "_face_target_log_probs_70 _ffn_residual _target_log_comb_n "
        "_transformer_parallel _transformer_step_kv bnet_ffn_residual_selremat "
        "bnet_s12_causal_attn",
    ),
    "._api": findall(
        r"\S+",
        "Any Path _block_logits_to_4x37 _bnet_param_allows_wd _build_teacher_ctx_in "
        "bnet_v73_log_prob bnet_v73_loss bnet_v73_sample_worlds bnet_v73_train_step "
        "get_git_sha load_bnet_v73_safetensors load_safetensors_metadata "
        "params_to_numpy_f32 sample_wait_targets_from_mask save_bnet_v73_safetensors "
        "save_safetensors_numpy st_load_numpy",
    ),
}


_EXPORTS_BY_NAME = {name: mod for mod, group in _LAZY_EXPORTS.items() for name in group}


def __getattr__(name: str) -> Any:
    mod = _EXPORTS_BY_NAME.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(mod, __name__), name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS_BY_NAME))
