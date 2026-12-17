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

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from safetensors import safe_open as st_safe_open
from safetensors.numpy import load_file as st_load_numpy

from .hydra711_rollout_vmem import (
    V711_DEPTH,
    V711_FF,
    V711_HEADS,
    V711_SEQ_LEN,
    V711_WIDTH,
    Hydra711ScorerVmemWeights,
    Hydra711VmemWeights,
    hydra711_edit_scorer_vmem_pallas,
    hydra711_rollout_pallas,
    hydra711_rollout_pallas_tiled,
    hydra711_stem_pack_3g_pallas,
    pack_hydra711_scorer_vmem_weights,
    pack_hydra711_vmem_weights,
)

V71_SEQ_LEN: int = 39
V71_TILE_FACES: int = 34
V71_SEAT_TOKENS: int = 4
V71_SELF_SEAT_TOKEN: int = 34
V71_MATCH_TOKEN: int = 38
V71_TOKEN_WIDTH: int = 64
V71_ACTION_WIDTH: int = 16
V71_ACTION_KIND_COUNT: int = 13
V71_MAX_LEGAL_CANDS: int = 40
V71_SCALAR_FLAG_COUNT: int = 14
V71_LOGIT_SOFTCAP: float = 18.0
V71_RMS_EPS: float = 1.0e-6

_VALID_PRECS: frozenset[str] = frozenset({"bf16", "tf32", "fp32"})


@dataclass(frozen=True)
class Hydra711Config:
    """Hydra 7.1.1 architecture dimensions matching `hydra3::v71::V71ModelConfig`."""

    width: int = 512
    depth: int = 8
    heads: int = 8
    ff: int = 1408
    token_width: int = V71_TOKEN_WIDTH
    num_actions: int = 125
    critic_classes: int = 4
    pma_seeds: int = 4
    hl_gauss_bins: int = 21
    belief_rank: int = 128
    b3_outcome_classes: int = 4
    logit_softcap: float = V71_LOGIT_SOFTCAP
    rms_eps: float = V71_RMS_EPS
    enable_belief_heads: bool = True

    @property
    def head_dim(self) -> int:
        return self.width // self.heads

    @property
    def sublayer_count(self) -> int:
        return 2 * self.depth

    @property
    def attnres_queries(self) -> int:
        return 2 * self.depth + 1


class Hydra711Params(NamedTuple):
    """Slim 27-leaf stacked JAX PyTree for Hydra 7.1.1 policy inference (`jax.lax.scan`-ready)."""

    # Stem (4 leaves)
    feat_w: jax.Array  # [W, 64]
    feat_b: jax.Array  # [W]
    roles: jax.Array  # [39, W]
    stem_norm: jax.Array  # [W]

    # Stacked Transformer blocks along axis 0: [D, ...] (11 leaves)
    blk_norm_attn: jax.Array  # [D, W]
    blk_qgkv_w: jax.Array  # [D, 4*W, W]
    blk_q_norm: jax.Array  # [D, H, HD]
    blk_k_norm: jax.Array  # [D, H, HD]
    blk_attn_out_w: jax.Array  # [D, W, W]
    blk_post_attn_norm: jax.Array  # [D, W]
    blk_norm_ff: jax.Array  # [D, W]
    blk_ff0_w: jax.Array  # [D, F, W]
    blk_ff0_b: jax.Array  # [D, F]
    blk_ff2_w: jax.Array  # [D, W, F]
    blk_post_ff_norm: jax.Array  # [D, W]

    # Full AttnRes queries + final encoder RMSNorm (2 leaves)
    attnres_q: jax.Array  # [2*D + 1, W]
    final_norm: jax.Array  # [W]

    # Cleaned v7.1 Edit Scorer (10 leaves)
    kind_emb: jax.Array  # [13, W]
    null_tile: jax.Array  # [W]
    edit0_w: jax.Array  # [W, 6*W]
    edit0_b: jax.Array  # [W]
    edit2_w: jax.Array  # [W, W]
    desc_w: jax.Array  # [W, 4*W]
    desc_b: jax.Array  # [W]
    score1_w: jax.Array  # [W, W]
    score1_b: jax.Array  # [W]
    score3_w: jax.Array  # [W] (squeezed from [1, W])


def expected_v71_safetensors_specs(cfg: Hydra711Config) -> dict[str, tuple[int, ...]]:
    """Return all expected safetensors keys and shapes (130 tensors for default 27.9M v7.1.1)."""
    W = cfg.width
    H = cfg.heads
    HD = cfg.head_dim
    F = cfg.ff
    TW = cfg.token_width
    D = cfg.depth
    R = cfg.belief_rank
    C = cfg.critic_classes
    PS = cfg.pma_seeds
    HB = cfg.hl_gauss_bins
    BO = cfg.b3_outcome_classes

    specs: dict[str, tuple[int, ...]] = {
        "encoder.features.weight": (W, TW),
        "encoder.features.bias": (W,),
        "encoder.roles.weight": (V71_SEQ_LEN, W),
        "encoder.stem_norm.weight": (W,),
        "encoder.attn_res.query": (cfg.attnres_queries, W),
        "encoder.final_norm.weight": (W,),
        "scorer.descriptor.kind.weight": (V71_ACTION_KIND_COUNT, W),
        "scorer.descriptor.null_tile": (W,),
        "scorer.edit.0.weight": (W, 6 * W),
        "scorer.edit.0.bias": (W,),
        "scorer.edit.2.weight": (W, W),
        "scorer.desc.weight": (W, 4 * W),
        "scorer.desc.bias": (W,),
        "score.net.1.weight": (W, W),
        "score.net.1.bias": (W,),
        "score.net.3.weight": (1, W),
        "critic.pma.queries": (PS, W),
        "critic.pma.k.weight": (W, W),
        "critic.pma.v.weight": (W, W),
        "critic.pma.out.weight": (W, PS * W),
        "critic.pma.out.bias": (W,),
        "critic.simba.w1.weight": (W, W),
        "critic.simba.w2.weight": (W, W),
        "critic.simba.alpha": (W,),
        "critic.out_4c.weight": (C, W),
        "critic.out_4c.bias": (C,),
        "critic.out_hl.weight": (HB, W),
        "critic.out_hl.bias": (HB,),
    }
    for l in range(D):
        p = f"encoder.blocks.{l}."
        specs[p + "norm_attention.weight"] = (W,)
        specs[p + "qgkv.weight"] = (4 * W, W)
        specs[p + "q_norm.weight"] = (H, HD)
        specs[p + "k_norm.weight"] = (H, HD)
        specs[p + "attention_out.weight"] = (W, W)
        specs[p + "post_attn_norm.weight"] = (W,)
        specs[p + "norm_ff.weight"] = (W,)
        specs[p + "ff.0.weight"] = (F, W)
        specs[p + "ff.0.bias"] = (F,)
        specs[p + "ff.2.weight"] = (W, F)
        specs[p + "post_ff_norm.weight"] = (W,)
    if cfg.enable_belief_heads:
        specs.update(
            {
                "belief.b1.tile.weight": (R, W),
                "belief.b1.seat.weight": (R, W),
                "belief.b1.bias": (4,),
                "belief.b2a.tenpai.weight": (1, W),
                "belief.b2a.tenpai.bias": (1,),
                "belief.b2b.tile.weight": (R, W),
                "belief.b2b.seat.weight": (R, W),
                "belief.b2b.wait.bias": (1,),
                "belief.b3.in.weight": (256, 2 * W),
                "belief.b3.in.bias": (256,),
                "belief.b3.hl.weight": (HB, 256),
                "belief.b3.hl.bias": (HB,),
                "belief.b3.cls.weight": (BO, 256),
                "belief.b3.cls.bias": (BO,),
            }
        )
    return specs


def _validate_v71_config(cfg: Hydra711Config, path: Path) -> Hydra711Config:
    if cfg.width <= 0 or cfg.depth <= 0 or cfg.heads <= 0 or cfg.width % cfg.heads != 0:
        raise ValueError(
            f"Invalid Hydra 7.1.1 architecture dimensions in {path}: "
            f"width={cfg.width}, depth={cfg.depth}, heads={cfg.heads}"
        )
    if cfg.ff <= 0:
        raise ValueError(f"Invalid Hydra 7.1.1 ff={cfg.ff} in {path}")
    if cfg.token_width != V71_TOKEN_WIDTH:
        raise ValueError(
            f"Unsupported Hydra 7.1.1 token_width={cfg.token_width} in {path} "
            f"(expected {V71_TOKEN_WIDTH})"
        )
    if (
        cfg.num_actions <= 0
        or cfg.critic_classes <= 0
        or cfg.pma_seeds <= 0
        or cfg.hl_gauss_bins <= 0
        or cfg.belief_rank <= 0
        or cfg.b3_outcome_classes <= 0
    ):
        raise ValueError(f"Invalid non-positive Hydra 7.1.1 head dimensions in {path}: {cfg}")
    if not math.isfinite(cfg.logit_softcap) or cfg.logit_softcap < 0.0:
        raise ValueError(
            f"Invalid Hydra 7.1.1 logit_softcap={cfg.logit_softcap!r} in {path} (must be >= 0)"
        )
    if not math.isfinite(cfg.rms_eps) or cfg.rms_eps <= 0.0:
        raise ValueError(f"Invalid Hydra 7.1.1 rms_eps={cfg.rms_eps!r} in {path} (must be > 0)")
    return cfg


def _parse_v71_metadata_config(path: Path) -> Hydra711Config:
    with st_safe_open(str(path), framework="numpy") as f:
        meta = f.metadata() or {}
    fmt = meta.get("format")
    if fmt is not None and str(fmt).strip() != "hydra3.policy.v71":
        raise ValueError(
            f"Unexpected Hydra 7.1.1 safetensors format={fmt!r} in {path} "
            "(expected 'hydra3.policy.v71')"
        )
    arch_ver = meta.get("arch_version")
    if arch_ver is not None and str(arch_ver).strip() != "v7.1":
        raise ValueError(
            f"Unexpected Hydra 7.1.1 arch_version={arch_ver!r} in {path} (expected 'v7.1')"
        )
    for wire_key in ("wire_version", "wire"):
        wire_val = meta.get(wire_key)
        if wire_val is not None and str(wire_val).strip() != "4":
            raise ValueError(
                f"Unexpected Hydra 7.1.1 {wire_key}={wire_val!r} in {path} (expected '4')"
            )
    raw_cfg = meta.get("config")
    if not raw_cfg:
        return Hydra711Config()
    d = json.loads(raw_cfg)
    if not isinstance(d, dict):
        raise TypeError(f"Hydra 7.1.1 safetensors metadata 'config' must be a JSON object: {path}")
    if bool(d.get("is_priv_critic", False)):
        raise ValueError(
            f"Hydra 7.1.1 checkpoint {path} has is_priv_critic=true and cannot run as a policy"
        )
    cfg = Hydra711Config(
        width=int(d.get("width", 512)),
        depth=int(d.get("depth", 8)),
        heads=int(d.get("heads", 8)),
        ff=int(d.get("ff", 1408)),
        token_width=int(d.get("token_width", V71_TOKEN_WIDTH)),
        num_actions=int(d.get("num_actions", 125)),
        critic_classes=int(d.get("critic_classes", 4)),
        pma_seeds=int(d.get("pma_seeds", 4)),
        hl_gauss_bins=int(d.get("hl_gauss_bins", 21)),
        belief_rank=int(d.get("belief_rank", 128)),
        b3_outcome_classes=int(d.get("b3_outcome_classes", 4)),
        logit_softcap=float(d.get("logit_softcap", V71_LOGIT_SOFTCAP)),
        rms_eps=float(d.get("rms_eps", V71_RMS_EPS)),
        enable_belief_heads=bool(d.get("enable_belief_heads", True)),
    )
    return _validate_v71_config(cfg, path)


def load_hydra711_config(path: str | Path) -> Hydra711Config:
    """Parse and validate `Hydra711Config` from a Hydra 7.1.1 safetensors checkpoint header."""
    if str(path) == "__synthetic__":
        return Hydra711Config()
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Hydra 7.1.1 checkpoint not found: {p}")
    return _parse_v71_metadata_config(p)


def pack_hydra711_params(
    params: Hydra711Params,
    precision: str = "bf16",
    *,
    device: jax.Device | None = None,
) -> Hydra711Params:
    """Cast 2D GEMM weight matrices to BF16 (when `precision=='bf16'`) while keeping norms/biases FP32."""
    prec = _normalize_precision(precision)
    mat_dt = jnp.bfloat16 if prec == "bf16" else jnp.float32
    packed = Hydra711Params(
        feat_w=params.feat_w.astype(mat_dt),
        feat_b=params.feat_b.astype(jnp.float32),
        roles=params.roles.astype(jnp.float32),
        stem_norm=params.stem_norm.astype(jnp.float32),
        blk_norm_attn=params.blk_norm_attn.astype(jnp.float32),
        blk_qgkv_w=params.blk_qgkv_w.astype(mat_dt),
        blk_q_norm=params.blk_q_norm.astype(jnp.float32),
        blk_k_norm=params.blk_k_norm.astype(jnp.float32),
        blk_attn_out_w=params.blk_attn_out_w.astype(mat_dt),
        blk_post_attn_norm=params.blk_post_attn_norm.astype(jnp.float32),
        blk_norm_ff=params.blk_norm_ff.astype(jnp.float32),
        blk_ff0_w=params.blk_ff0_w.astype(mat_dt),
        blk_ff0_b=params.blk_ff0_b.astype(jnp.float32),
        blk_ff2_w=params.blk_ff2_w.astype(mat_dt),
        blk_post_ff_norm=params.blk_post_ff_norm.astype(jnp.float32),
        attnres_q=params.attnres_q.astype(jnp.float32),
        final_norm=params.final_norm.astype(jnp.float32),
        kind_emb=params.kind_emb.astype(jnp.float32),
        null_tile=params.null_tile.astype(jnp.float32),
        edit0_w=params.edit0_w.astype(mat_dt),
        edit0_b=params.edit0_b.astype(jnp.float32),
        edit2_w=params.edit2_w.astype(mat_dt),
        desc_w=params.desc_w.astype(mat_dt),
        desc_b=params.desc_b.astype(jnp.float32),
        score1_w=params.score1_w.astype(mat_dt),
        score1_b=params.score1_b.astype(jnp.float32),
        score3_w=params.score3_w.astype(jnp.float32),
    )
    if device is not None:
        sh = jax.sharding.SingleDeviceSharding(device)
        return jax.device_put(packed, sh)
    return packed


def init_synthetic_hydra711_params(
    cfg: Hydra711Config | None = None,
    *,
    seed: int = 42,
    precision: str = "fp32",
    device: jax.Device | None = None,
) -> Hydra711Params:
    """Create deterministic finite synthetic Hydra 7.1.1 parameters for smoke & unit tests."""
    c = cfg or Hydra711Config()
    rng = np.random.default_rng(seed)
    W, D, H, HD, F, TW = c.width, c.depth, c.heads, c.head_dim, c.ff, c.token_width

    def _rn(shape: tuple[int, ...], std: float = 0.02) -> jax.Array:
        return jnp.asarray(rng.normal(0.0, std, size=shape).astype(np.float32), dtype=jnp.float32)

    res_std = 0.02 / math.sqrt(2.0 * float(D))
    params = Hydra711Params(
        feat_w=_rn((W, TW)),
        feat_b=jnp.zeros((W,), dtype=jnp.float32),
        roles=_rn((V71_SEQ_LEN, W)),
        stem_norm=jnp.ones((W,), dtype=jnp.float32),
        blk_norm_attn=jnp.ones((D, W), dtype=jnp.float32),
        blk_qgkv_w=_rn((D, 4 * W, W)),
        blk_q_norm=jnp.ones((D, H, HD), dtype=jnp.float32),
        blk_k_norm=jnp.ones((D, H, HD), dtype=jnp.float32),
        blk_attn_out_w=_rn((D, W, W), res_std),
        blk_post_attn_norm=jnp.ones((D, W), dtype=jnp.float32),
        blk_norm_ff=jnp.ones((D, W), dtype=jnp.float32),
        blk_ff0_w=_rn((D, F, W)),
        blk_ff0_b=jnp.zeros((D, F), dtype=jnp.float32),
        blk_ff2_w=_rn((D, W, F), res_std),
        blk_post_ff_norm=jnp.ones((D, W), dtype=jnp.float32),
        attnres_q=jnp.zeros((c.attnres_queries, W), dtype=jnp.float32),
        final_norm=jnp.ones((W,), dtype=jnp.float32),
        kind_emb=_rn((V71_ACTION_KIND_COUNT, W)),
        null_tile=_rn((W,)),
        edit0_w=_rn((W, 6 * W)),
        edit0_b=jnp.zeros((W,), dtype=jnp.float32),
        edit2_w=_rn((W, W)),
        desc_w=_rn((W, 4 * W)),
        desc_b=jnp.zeros((W,), dtype=jnp.float32),
        score1_w=_rn((W, W)),
        score1_b=jnp.zeros((W,), dtype=jnp.float32),
        score3_w=_rn((W,)),
    )
    return pack_hydra711_params(params, precision, device=device)


def load_hydra711_params_and_config(
    path: str | Path,
    *,
    precision: str = "fp32",
    verify_all_tensors: bool = True,
    device: jax.Device | None = None,
) -> tuple[Hydra711Params, Hydra711Config]:
    """Load Hydra 7.1.1 safetensors checkpoint and its validated metadata `Hydra711Config`.

    Validates all non-optimizer model tensors in the checkpoint (exact key inventory ignoring
    `opt.*` optimizer tensors, shapes, float32 dtype, and finiteness) when `verify_all_tensors=True`,
    then packs the 104 policy tensors into the 27-leaf `Hydra711Params` PyTree.
    """
    p = Path(path)
    if str(path) == "__synthetic__":
        cfg = Hydra711Config()
        return init_synthetic_hydra711_params(cfg, precision=precision, device=device), cfg
    if not p.is_file():
        raise FileNotFoundError(f"Hydra 7.1.1 checkpoint not found: {p}")

    cfg = _parse_v71_metadata_config(p)
    raw = st_load_numpy(str(p))

    if verify_all_tensors:
        specs = expected_v71_safetensors_specs(cfg)
        missing = [k for k in specs if k not in raw]
        extra = [k for k in raw if k not in specs and not k.startswith("opt.")]
        if missing or extra:
            raise KeyError(
                f"Hydra 7.1.1 safetensors key mismatch for {p}: "
                f"missing={missing[:8]} ({len(missing)}), extra={extra[:8]} ({len(extra)})"
            )
        for key, exp_shape in specs.items():
            arr = raw[key]
            if arr.dtype != np.float32:
                raise ValueError(f"Hydra 7.1.1 tensor {key!r} dtype={arr.dtype}, expected float32")
            if tuple(arr.shape) != exp_shape:
                raise ValueError(
                    f"Hydra 7.1.1 tensor {key!r} shape={arr.shape}, expected {exp_shape}"
                )
            if not bool(np.all(np.isfinite(arr))):
                raise ValueError(f"Non-finite weights in Hydra 7.1.1 tensor {key!r}")

    def _get(key: str) -> jax.Array:
        arr = np.ascontiguousarray(raw[key], dtype=np.float32)
        return jnp.asarray(arr, dtype=jnp.float32)

    def _stack(suffix: str) -> jax.Array:
        stacked = np.stack(
            [
                np.ascontiguousarray(raw[f"encoder.blocks.{l}.{suffix}"], dtype=np.float32)
                for l in range(cfg.depth)
            ],
            axis=0,
        )
        return jnp.asarray(np.ascontiguousarray(stacked, dtype=np.float32), dtype=jnp.float32)

    params = Hydra711Params(
        feat_w=_get("encoder.features.weight"),
        feat_b=_get("encoder.features.bias"),
        roles=_get("encoder.roles.weight"),
        stem_norm=_get("encoder.stem_norm.weight"),
        blk_norm_attn=_stack("norm_attention.weight"),
        blk_qgkv_w=_stack("qgkv.weight"),
        blk_q_norm=_stack("q_norm.weight"),
        blk_k_norm=_stack("k_norm.weight"),
        blk_attn_out_w=_stack("attention_out.weight"),
        blk_post_attn_norm=_stack("post_attn_norm.weight"),
        blk_norm_ff=_stack("norm_ff.weight"),
        blk_ff0_w=_stack("ff.0.weight"),
        blk_ff0_b=_stack("ff.0.bias"),
        blk_ff2_w=_stack("ff.2.weight"),
        blk_post_ff_norm=_stack("post_ff_norm.weight"),
        attnres_q=_get("encoder.attn_res.query"),
        final_norm=_get("encoder.final_norm.weight"),
        kind_emb=_get("scorer.descriptor.kind.weight"),
        null_tile=_get("scorer.descriptor.null_tile"),
        edit0_w=_get("scorer.edit.0.weight"),
        edit0_b=_get("scorer.edit.0.bias"),
        edit2_w=_get("scorer.edit.2.weight"),
        desc_w=_get("scorer.desc.weight"),
        desc_b=_get("scorer.desc.bias"),
        score1_w=_get("score.net.1.weight"),
        score1_b=_get("score.net.1.bias"),
        score3_w=_get("score.net.3.weight").reshape(-1),
    )
    return pack_hydra711_params(params, precision, device=device), cfg


def load_hydra711_params(
    path: str | Path,
    *,
    precision: str = "fp32",
    verify_all_tensors: bool = True,
    device: jax.Device | None = None,
) -> Hydra711Params:
    """Load Hydra 7.1.1 safetensors checkpoint into stacked `[depth, ...]` JAX arrays."""
    params, _ = load_hydra711_params_and_config(
        path,
        precision=precision,
        verify_all_tensors=verify_all_tensors,
        device=device,
    )
    return params


def _normalize_precision(precision: str) -> str:
    p = str(precision).strip().lower()
    if p in ("auto", "bf16_sr"):
        return "bf16"
    if p not in _VALID_PRECS:
        raise ValueError(
            f"Unsupported Hydra 7.1.1 precision {precision!r}; valid={sorted(_VALID_PRECS)}"
        )
    return p


def _linear(x: jax.Array, w: jax.Array, bias: jax.Array | None, prec: str) -> jax.Array:
    """Row-major linear `x @ w^T + bias` returning FP32 in exact CUDA BF16 / TF32 / FP32 mode."""
    if prec == "bf16":
        y = lax.dot_general(
            x.astype(jnp.bfloat16),
            w.astype(jnp.bfloat16),
            dimension_numbers=(((x.ndim - 1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
    elif prec == "tf32":
        y = lax.dot_general(
            x.astype(jnp.float32),
            w.astype(jnp.float32),
            dimension_numbers=(((x.ndim - 1,), (1,)), ((), ())),
            precision=lax.Precision.HIGH,
            preferred_element_type=jnp.float32,
        )
    else:
        y = lax.dot_general(
            x.astype(jnp.float32),
            w.astype(jnp.float32),
            dimension_numbers=(((x.ndim - 1,), (1,)), ((), ())),
            precision=lax.Precision.HIGHEST,
            preferred_element_type=jnp.float32,
        )
    if bias is not None:
        y = y + bias.astype(jnp.float32)
    return y


def _bmm_nn(a: jax.Array, b: jax.Array, prec: str) -> jax.Array:
    """Batched `[B, M, K] @ [B, K, N] -> [B, M, N]` FP32 matching active precision."""
    if prec == "bf16":
        return lax.dot_general(
            a.astype(jnp.bfloat16),
            b.astype(jnp.bfloat16),
            dimension_numbers=(((2,), (1,)), ((0,), (0,))),
            preferred_element_type=jnp.float32,
        )
    lax_p = lax.Precision.HIGH if prec == "tf32" else lax.Precision.HIGHEST
    return lax.dot_general(
        a.astype(jnp.float32),
        b.astype(jnp.float32),
        dimension_numbers=(((2,), (1,)), ((0,), (0,))),
        precision=lax_p,
        preferred_element_type=jnp.float32,
    )


def _rmsnorm(x: jax.Array, gamma: jax.Array | None, eps: float) -> jax.Array:
    x_f32 = x.astype(jnp.float32)
    rstd = lax.rsqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + jnp.float32(eps))
    y = x_f32 * rstd
    if gamma is not None:
        y = y * gamma.astype(jnp.float32)
    return y


def _source_rstd(v: jax.Array, rms_eps: float) -> jax.Array:
    """Compute per-token RMS reciprocal std `[B, T]` for one AttnRes source stream."""
    v_f32 = v.astype(jnp.float32)
    return lax.rsqrt(jnp.mean(v_f32 * v_f32, axis=-1) + jnp.float32(rms_eps))


def _attnres_rmsnorm_list(
    sources: list[jax.Array],
    rstds: list[jax.Array],
    query: jax.Array,
    norm_gamma: jax.Array,
    rms_eps: float,
    inv_sqrt_w: float,
) -> jax.Array:
    """Full sublayer AttnRes over a Python list of `[B, T, W]` sources (zero dynamic-slice)."""
    if len(sources) == 1:
        return _rmsnorm(sources[0], norm_gamma, rms_eps)
    v_stack = jnp.stack(sources, axis=0).astype(jnp.float32)  # [S_cur, B, T, W]
    rstd_stack = jnp.stack(rstds, axis=0)  # [S_cur, B, T]
    qdot = jnp.einsum(
        "w,sbtw->sbt",
        query.astype(jnp.float32),
        v_stack,
        precision=lax.Precision.HIGHEST,
    )
    scores = (qdot * rstd_stack) * jnp.float32(inv_sqrt_w)
    alpha = jax.nn.softmax(scores, axis=0)
    h_mix = jnp.einsum("sbt,sbtw->btw", alpha, v_stack, precision=lax.Precision.HIGHEST)
    return _rmsnorm(h_mix, norm_gamma, rms_eps)


def _attnres_rmsnorm(
    v_bank: jax.Array,
    query: jax.Array,
    norm_gamma: jax.Array,
    s_idx: jax.Array | int,
    rms_eps: float,
    inv_sqrt_w: float,
) -> jax.Array:
    """Full sublayer AttnRes with `1 / sqrt(W)` scaling followed by pre-sublayer RMSNorm."""
    s_max = v_bank.shape[0]
    v_f32 = v_bank.astype(jnp.float32)
    rstd = lax.rsqrt(jnp.mean(v_f32 * v_f32, axis=-1) + jnp.float32(rms_eps))  # [S_max, B, T]
    qdot = jnp.einsum(
        "w,sbtw->sbt",
        query.astype(jnp.float32),
        v_f32,
        precision=lax.Precision.HIGHEST,
    )  # [S_max, B, T]
    scores = (qdot * rstd) * jnp.float32(inv_sqrt_w)
    valid = jnp.arange(s_max, dtype=jnp.int32) <= jnp.asarray(s_idx, dtype=jnp.int32)
    scores = jnp.where(valid[:, None, None], scores, jnp.float32(-1.0e30))
    alpha = jax.nn.softmax(scores, axis=0)
    h_mix = jnp.einsum("sbt,sbtw->btw", alpha, v_f32, precision=lax.Precision.HIGHEST)
    return _rmsnorm(h_mix, norm_gamma, rms_eps)


def _decode_v71_descriptors(
    cands_i32: jax.Array,
    own_cnt: jax.Array,
    own_red: jax.Array,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
]:
    """Decode `[B, K, 16]` i32 v7.1 descriptors matching `scorer_softcap.cu:48-124` bit-for-bit."""
    kind = jnp.clip(cands_i32[:, :, 1], 0, V71_ACTION_KIND_COUNT - 1)
    src_raw = cands_i32[:, :, 2]
    src_ok = (src_raw >= 0) & (src_raw < V71_SEAT_TOKENS)
    src_safe = jnp.clip(src_raw, 0, V71_SEAT_TOKENS - 1)

    pri_raw = cands_i32[:, :, 3]
    pri_ok = (pri_raw >= 0) & (pri_raw < V71_TILE_FACES)
    pri_safe = jnp.clip(pri_raw, 0, V71_TILE_FACES - 1)

    rem = cands_i32[:, :, 7:11]  # [B, K, 4]
    rem_ok = (rem >= 0) & (rem < V71_TILE_FACES)
    rem_safe = jnp.clip(rem, 0, V71_TILE_FACES - 1)
    rem_red = (cands_i32[:, :, 11:15] > 0) & rem_ok

    # 14 scalar flags (scorer_softcap.cu:57-76)
    f0 = (pri_ok & (cands_i32[:, :, 4] > 0)).astype(jnp.float32)
    f1 = (cands_i32[:, :, 5] > 0).astype(jnp.float32)
    f2 = (cands_i32[:, :, 6] > 0).astype(jnp.float32)
    f3 = (cands_i32[:, :, 15] > 0).astype(jnp.float32)
    f4 = src_ok.astype(jnp.float32)
    f5 = pri_ok.astype(jnp.float32)
    flags_14 = jnp.concatenate(
        [
            jnp.stack([f0, f1, f2, f3, f4, f5], axis=-1),
            rem_ok.astype(jnp.float32),
            rem_red.astype(jnp.float32),
        ],
        axis=-1,
    )  # [B, K, 14]

    # Unique removed tile face deduplication matching next_unique_edit_face_v71
    eq_ij = (
        rem_ok[:, :, :, None] & rem_ok[:, :, None, :] & (rem[:, :, :, None] == rem[:, :, None, :])
    )
    earlier = jnp.tril(jnp.ones((4, 4), dtype=jnp.bool_), k=-1)
    is_dup = jnp.any(eq_ij & earlier[None, None, :, :], axis=-1)
    is_first = (rem_ok & (~is_dup)).astype(jnp.float32)  # [B, K, 4]

    cnt = jnp.sum(eq_ij.astype(jnp.float32), axis=-1)
    rsum = jnp.sum((eq_ij & rem_red[:, :, None, :]).astype(jnp.float32), axis=-1)

    # Zero-gather one-hot lookup replaces TPU gather_fusion on own_cnt/own_red bit-for-bit.
    oh_rem = jax.nn.one_hot(rem_safe, V71_TILE_FACES, dtype=jnp.float32)  # [B, K, 4, 34]
    own_cr = jnp.stack([own_cnt, own_red], axis=-1)  # [B, 34, 2]
    bcr = lax.dot_general(
        oh_rem,
        own_cr,
        dimension_numbers=(((3,), (1,)), ((0,), (0,))),
        precision=lax.Precision.HIGHEST,
        preferred_element_type=jnp.float32,
    )  # [B, K, 4, 2]
    bc = bcr[:, :, :, 0]
    br = bcr[:, :, :, 1]
    ac = jnp.clip(bc - cnt, 0.0, 4.0)
    ar = jnp.clip(br - rsum, 0.0, 1.0)

    w0 = (cnt * jnp.float32(0.25)) * is_first
    w1 = (bc * jnp.float32(0.25)) * is_first
    w2 = (ac * jnp.float32(0.25)) * is_first
    w3 = br * is_first
    w4 = ar * is_first
    return (
        kind,
        src_safe,
        src_ok,
        pri_safe,
        pri_ok,
        rem_safe,
        oh_rem,
        flags_14,
        (w0, w1, w2, w3, w4),
    )


def _score_candidates_factored(
    params: Hydra711Params,
    enc_final: jax.Array,
    tokens_f32: jax.Array,
    cands_i32: jax.Array,
    prec: str,
    logit_softcap: float,
    rms_eps: float,
) -> jax.Array:
    """Zero-gather dense MXU Cleaned v7.1 Edit Scorer (`<= 10%` SOL on TPU v6e-1)."""
    W = enc_final.shape[-1]
    own_cnt = jnp.clip(tokens_f32[:, :V71_TILE_FACES, 0], 0.0, 4.0)
    own_red = jnp.clip(tokens_f32[:, :V71_TILE_FACES, 1], 0.0, 1.0)

    kind, src_safe, src_ok, pri_safe, pri_ok, _rem_safe, oh_rem, flags_14, edit_ws = (
        _decode_v71_descriptors(cands_i32, own_cnt, own_red)
    )

    tiles = enc_final[:, :V71_TILE_FACES, :]  # [B, 34, W]
    seats = enc_final[
        :, V71_SELF_SEAT_TOKEN : V71_SELF_SEAT_TOKEN + V71_SEAT_TOKENS, :
    ]  # [B, 4, W]
    h_self = enc_final[:, V71_SELF_SEAT_TOKEN, :]  # [B, W]
    h_match = enc_final[:, V71_MATCH_TOKEN, :]  # [B, W]

    # Split edit0_w [W, 6W] -> 5 tile blocks + 1 self/flag block; desc_w [W, 4W] -> 4 blocks.
    ew_0_4 = params.edit0_w[:, : 5 * W].reshape(W, 5, W).transpose(1, 0, 2).reshape(5 * W, W)
    ew5 = params.edit0_w[:, 5 * W :]  # [W, W]
    dw0 = params.desc_w[:, 0:W]
    dw1 = params.desc_w[:, W : 2 * W]
    dw2 = params.desc_w[:, 2 * W : 3 * W]
    dw3 = params.desc_w[:, 3 * W : 4 * W]

    # Zero-transpose row-major tile projections: [B, 34, 5*W] -> [B, 170, W] (no 356 MiB transpose!).
    tiles_ew_170 = _linear(tiles, ew_0_4, None, prec).reshape(tiles.shape[0], 5 * V71_TILE_FACES, W)
    tiles_dw1 = _linear(tiles, dw1, None, prec)  # [B, 34, W]

    w_edit_stack = jnp.stack(edit_ws, axis=2)  # [B, K, 5, 4]
    w_edit_170 = jnp.einsum(
        "bkmi,bkif->bkfm",
        w_edit_stack,
        oh_rem,
        precision=lax.Precision.HIGHEST,
    ).reshape(tiles.shape[0], cands_i32.shape[1], 5 * V71_TILE_FACES)  # [B, K, 170]
    edit0_tiles = _bmm_nn(w_edit_170, tiles_ew_170, prec)
    h_self_ew5 = _linear(h_self, ew5, None, prec)  # [B, W]
    flags_ew5 = _linear(flags_14, ew5[:, :V71_SCALAR_FLAG_COUNT], None, prec)  # [B, K, W]
    edit0_out = (
        edit0_tiles + h_self_ew5[:, None, :] + flags_ew5 + params.edit0_b.astype(jnp.float32)
    )
    edit_h = jax.nn.gelu(edit0_out, approximate=False)
    edit_out = _linear(edit_h, params.edit2_w, None, prec)

    # Zero-gather desc projection: kind_emb (13) + tiles (34) + seats (4) + null_tile + h_match
    kind_dw0 = _linear(params.kind_emb, dw0, None, prec)  # [13, W]
    d0_out = _linear(
        jax.nn.one_hot(kind, V71_ACTION_KIND_COUNT, dtype=jnp.float32), kind_dw0.T, None, prec
    )
    seats_dw2 = _linear(seats, dw2, None, prec)  # [B, 4, W]
    state_38 = jnp.concatenate([tiles_dw1, seats_dw2], axis=1)  # [B, 38, W]
    m_pri = (
        jax.nn.one_hot(pri_safe, V71_TILE_FACES, dtype=jnp.float32)
        * pri_ok.astype(jnp.float32)[..., None]
    )
    m_src = (
        jax.nn.one_hot(src_safe, V71_SEAT_TOKENS, dtype=jnp.float32)
        * src_ok.astype(jnp.float32)[..., None]
    )
    d12_out = _bmm_nn(jnp.concatenate([m_pri, m_src], axis=-1), state_38, prec)
    null_dw1 = _linear(params.null_tile[None, :], dw1, None, prec)[0]  # [W]
    h_match_dw3 = _linear(h_match, dw3, None, prec)  # [B, W]
    desc_out = (
        d0_out
        + d12_out
        + (~pri_ok).astype(jnp.float32)[..., None] * null_dw1[None, None, :]
        + h_match_dw3[:, None, :]
        + params.desc_b.astype(jnp.float32)
    )

    score_n0 = _rmsnorm(desc_out + edit_out, None, rms_eps)
    score_h1 = jax.nn.gelu(
        _linear(score_n0, params.score1_w, params.score1_b, prec), approximate=False
    )
    h1_rstd = lax.rsqrt(jnp.mean(score_h1 * score_h1, axis=-1) + jnp.float32(rms_eps))
    z_raw = (
        jnp.einsum(
            "bkw,w->bk",
            score_h1,
            params.score3_w.astype(jnp.float32),
            precision=lax.Precision.HIGHEST,
        )
        * h1_rstd
    )
    if logit_softcap > 0.0:
        cap = jnp.float32(logit_softcap)
        return cap * jnp.tanh(z_raw / cap)
    return z_raw


def _score_candidates_direct(
    params: Hydra711Params,
    enc_final: jax.Array,
    tokens_f32: jax.Array,
    cands_i32: jax.Array,
    prec: str,
    logit_softcap: float,
    rms_eps: float,
) -> jax.Array:
    """Direct-gather reference Cleaned v7.1 Edit Scorer matching `scorer_softcap.cu` literally."""
    B, K, _ = cands_i32.shape
    W = enc_final.shape[-1]
    own_cnt = jnp.clip(tokens_f32[:, :V71_TILE_FACES, 0], 0.0, 4.0)
    own_red = jnp.clip(tokens_f32[:, :V71_TILE_FACES, 1], 0.0, 1.0)

    kind, src_safe, src_ok, pri_safe, pri_ok, rem_safe, _oh_rem, flags_14, edit_ws = (
        _decode_v71_descriptors(cands_i32, own_cnt, own_red)
    )

    tiles = enc_final[:, :V71_TILE_FACES, :]
    seats = enc_final[:, V71_SELF_SEAT_TOKEN : V71_SELF_SEAT_TOKEN + V71_SEAT_TOKENS, :]
    h_self = enc_final[:, V71_SELF_SEAT_TOKEN, :]
    h_match = enc_final[:, V71_MATCH_TOKEN, :]

    b_idx = jnp.arange(B, dtype=jnp.int32)[:, None]
    d0 = params.kind_emb.astype(jnp.float32)[kind]
    d1_tok = tiles[b_idx, pri_safe]
    d1 = jnp.where(pri_ok[..., None], d1_tok, params.null_tile.astype(jnp.float32)[None, None, :])
    d2 = jnp.where(src_ok[..., None], seats[b_idx, src_safe], jnp.float32(0.0))
    d3 = jnp.broadcast_to(h_match[:, None, :], (B, K, W))
    desc_in = jnp.concatenate([d0, d1, d2, d3], axis=-1)

    b_idx4 = jnp.arange(B, dtype=jnp.int32)[:, None, None]
    rem_h = tiles[b_idx4, rem_safe]  # [B, K, 4, W]
    e_list = [
        jnp.einsum("bki,bkiw->bkw", wm, rem_h, precision=lax.Precision.HIGHEST) for wm in edit_ws
    ]
    flags_pad = jnp.pad(flags_14, ((0, 0), (0, 0), (0, W - V71_SCALAR_FLAG_COUNT)))
    e5 = h_self[:, None, :] + flags_pad
    edit_in = jnp.concatenate([*e_list, e5], axis=-1)

    edit_h = jax.nn.gelu(_linear(edit_in, params.edit0_w, params.edit0_b, prec), approximate=False)
    edit_out = _linear(edit_h, params.edit2_w, None, prec)
    desc_out = _linear(desc_in, params.desc_w, params.desc_b, prec)

    score_n0 = _rmsnorm(desc_out + edit_out, None, rms_eps)
    score_h1 = jax.nn.gelu(
        _linear(score_n0, params.score1_w, params.score1_b, prec), approximate=False
    )
    h1_rstd = lax.rsqrt(jnp.mean(score_h1 * score_h1, axis=-1) + jnp.float32(rms_eps))
    z_raw = (
        jnp.einsum(
            "bkw,w->bk",
            score_h1,
            params.score3_w.astype(jnp.float32),
            precision=lax.Precision.HIGHEST,
        )
        * h1_rstd
    )
    if logit_softcap > 0.0:
        cap = jnp.float32(logit_softcap)
        return cap * jnp.tanh(z_raw / cap)
    return z_raw


def _is_tpu_target(arr: jax.Array) -> bool:
    """Return True if `arr` resides on (or is tracing for) a TPU backend."""
    if not isinstance(arr, jax.core.Tracer):
        try:
            devs = arr.devices()
            if devs:
                return next(iter(devs)).platform == "tpu"
        except (AttributeError, RuntimeError):
            pass
    return jax.default_backend() == "tpu"


def _hydra711_encoder_xla(
    params: Hydra711Params,
    v0: jax.Array,
    *,
    prec: str,
    rms_eps: float,
) -> jax.Array:
    """Python-unrolled 8-layer Full-AttnRes encoder (zero `lax.scan` / `dynamic_update_slice`)."""
    B, T, W = v0.shape
    D = int(params.blk_qgkv_w.shape[0])
    H = int(params.blk_q_norm.shape[1])
    HD = int(params.blk_q_norm.shape[2])
    inv_sqrt_w = 1.0 / math.sqrt(float(W))
    inv_sqrt_hd = jnp.float32(1.0 / math.sqrt(float(HD)))
    bank_dt = jnp.bfloat16 if prec == "bf16" else jnp.float32

    sources: list[jax.Array] = [v0]
    rstds: list[jax.Array] = [_source_rstd(v0, rms_eps)]

    for l in range(D):
        s_attn = 2 * l
        s_ff = s_attn + 1

        x_attn = _attnres_rmsnorm_list(
            sources, rstds, params.attnres_q[s_attn], params.blk_norm_attn[l], rms_eps, inv_sqrt_w
        )
        qgkv = _linear(x_attn, params.blk_qgkv_w[l], None, prec).reshape(B, T, 4, H, HD)
        q = _rmsnorm(qgkv[:, :, 0], params.blk_q_norm[l][None, None, :, :], rms_eps)
        g = qgkv[:, :, 1]
        k = _rmsnorm(qgkv[:, :, 2], params.blk_k_norm[l][None, None, :, :], rms_eps)
        v = qgkv[:, :, 3]

        if prec == "bf16":
            attn_scores = (
                lax.dot_general(
                    q.astype(jnp.bfloat16),
                    k.astype(jnp.bfloat16),
                    dimension_numbers=(((3,), (3,)), ((0, 2), (0, 2))),
                    preferred_element_type=jnp.float32,
                )
                * inv_sqrt_hd
            )  # [B, H, T, T]
            attn_probs = jax.nn.softmax(attn_scores, axis=-1)
            attn_raw = lax.dot_general(
                attn_probs.astype(jnp.bfloat16),
                v.astype(jnp.bfloat16),
                dimension_numbers=(((3,), (1,)), ((0, 1), (0, 2))),
                preferred_element_type=jnp.float32,
            ).transpose(0, 2, 1, 3)  # [B, T, H, HD]
        else:
            lax_p = lax.Precision.HIGH if prec == "tf32" else lax.Precision.HIGHEST
            attn_scores = (
                lax.dot_general(
                    q,
                    k,
                    dimension_numbers=(((3,), (3,)), ((0, 2), (0, 2))),
                    precision=lax_p,
                    preferred_element_type=jnp.float32,
                )
                * inv_sqrt_hd
            )
            attn_probs = jax.nn.softmax(attn_scores, axis=-1)
            attn_raw = lax.dot_general(
                attn_probs,
                v,
                dimension_numbers=(((3,), (1,)), ((0, 1), (0, 2))),
                precision=lax_p,
                preferred_element_type=jnp.float32,
            ).transpose(0, 2, 1, 3)

        attn_gated = (attn_raw * jax.nn.sigmoid(g)).reshape(B, T, W)
        attn_out = _linear(attn_gated, params.blk_attn_out_w[l], None, prec)
        v_attn = _rmsnorm(attn_out, params.blk_post_attn_norm[l], rms_eps).astype(bank_dt)
        sources.append(v_attn)
        rstds.append(_source_rstd(v_attn, rms_eps))

        x_ff = _attnres_rmsnorm_list(
            sources, rstds, params.attnres_q[s_ff], params.blk_norm_ff[l], rms_eps, inv_sqrt_w
        )
        ff_h = jax.nn.gelu(
            _linear(x_ff, params.blk_ff0_w[l], params.blk_ff0_b[l], prec), approximate=False
        )
        ff_out = _linear(ff_h, params.blk_ff2_w[l], None, prec)
        v_ff = _rmsnorm(ff_out, params.blk_post_ff_norm[l], rms_eps).astype(bank_dt)
        sources.append(v_ff)
        rstds.append(_source_rstd(v_ff, rms_eps))

    return _attnres_rmsnorm_list(
        sources, rstds, params.attnres_q[2 * D], params.final_norm, rms_eps, inv_sqrt_w
    )


def hydra711_forward_batch(
    params: Hydra711Params,
    tokens: jax.Array,
    cands: jax.Array | None,
    n_legal: jax.Array | None,
    *,
    precision: str = "bf16",
    logit_softcap: float = V71_LOGIT_SOFTCAP,
    rms_eps: float = V71_RMS_EPS,
    factored_scorer: bool = True,
    use_pallas: bool = True,
    vmem_weights: Hydra711VmemWeights | None = None,
    scorer_weights: Hydra711ScorerVmemWeights | None = None,
    packed_vmem_weights: Hydra711VmemWeights | None = None,
    packed_scorer_weights: Hydra711ScorerVmemWeights | None = None,
    cand_words_u32: jax.Array | None = None,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Run Hydra 7.1.1 policy forward on a static batch `[B, 39, 64]` + `[B, 40, 16]`.

    Args:
        params: Stacked `Hydra711Params` loaded via `load_hydra711_params`.
        tokens: `[B, 39, 64]` tokens (`float32`, `bfloat16`, or raw BF16 `uint16` bit patterns).
        cands: `[B, K, 16]` compact legal action descriptors (`float32`, `int8`, or `int32`), or
            `None` when `cand_words_u32` is supplied on the Pallas VMEM path.
        n_legal: `[B]` legal candidate counts (`int32` / `uint8`), or `None` when encoded in
            bit 0 of `cand_words_u32[0]`.
        precision: `"bf16"` (default, native TPU MXU), `"tf32"` (`HIGH`), or `"fp32"` (`HIGHEST`).
        logit_softcap: Gemma-2 logit softcap (default `18.0`).
        rms_eps: RMSNorm epsilon (default `1e-6`).
        factored_scorer: Use zero-gather dense MXU Edit Scorer (True) or direct gather (False).
        use_pallas: Dispatch 8L BF16 encoder to vertically fused VMEM Pallas on TPU when eligible.
        vmem_weights: Optional pre-packed `Hydra711VmemWeights` (alias for `packed_vmem_weights`).
        scorer_weights: Optional pre-packed `Hydra711ScorerVmemWeights`.
        packed_vmem_weights: Optional pre-packed `Hydra711VmemWeights` (overrides `vmem_weights`).
        packed_scorer_weights: Optional pre-packed `Hydra711ScorerVmemWeights`.
        cand_words_u32: Optional pre-packed `[4, B, 40]` `uint32` candidate descriptor words
            bypassing XLA bit-packing on the Pallas Edit Scorer path.
        interpret: Run Pallas TPU CPU interpreter with race detection (`detect_races=True`).
        lp_scheduler: Optional Mosaic LP LLO scheduler flag override.

    Returns:
        `(logits [B, K] float32 with -1e30 on illegal slots, best_idx [B] int32 greedy argmax)`.
    """
    prec = _normalize_precision(precision)
    if not math.isfinite(logit_softcap) or logit_softcap < 0.0:
        raise ValueError(f"Hydra 7.1.1 logit_softcap must be finite and >= 0, got {logit_softcap}")
    if not math.isfinite(rms_eps) or rms_eps <= 0.0:
        raise ValueError(f"Hydra 7.1.1 rms_eps must be finite and > 0, got {rms_eps}")
    if tokens.dtype == jnp.uint16:
        tokens_wire = lax.bitcast_convert_type(tokens, jnp.bfloat16)
        tokens_stem = tokens_wire if prec == "bf16" else tokens_wire.astype(jnp.float32)
        tokens_f32 = tokens_wire[:, :V71_TILE_FACES, :2].astype(jnp.float32)
    else:
        tokens_stem = tokens.astype(jnp.bfloat16) if prec == "bf16" else tokens.astype(jnp.float32)
        tokens_f32 = tokens[:, :V71_TILE_FACES, :2].astype(jnp.float32)

    B, T, _ = tokens_stem.shape
    if cand_words_u32 is not None:
        K = int(cand_words_u32.shape[2])
    elif cands is not None:
        K = int(cands.shape[1])
    else:
        raise ValueError("hydra711_forward_batch requires either `cands` or `cand_words_u32`")

    D = int(params.blk_qgkv_w.shape[0])
    H = int(params.blk_q_norm.shape[1])
    HD = int(params.blk_q_norm.shape[2])
    W = H * HD
    F = int(params.blk_ff0_w.shape[1])
    bank_dt = jnp.bfloat16 if prec == "bf16" else jnp.float32

    run_pallas = (
        use_pallas
        and prec == "bf16"
        and D == V711_DEPTH
        and W == V711_WIDTH
        and H == V711_HEADS
        and F == V711_FF
        and T == V711_SEQ_LEN
        and ((_is_tpu_target(tokens_stem) and B % 16 == 0) or (interpret and B >= 1))
    )

    eff_vmem_w = packed_vmem_weights if packed_vmem_weights is not None else vmem_weights
    eff_scorer_w = packed_scorer_weights if packed_scorer_weights is not None else scorer_weights

    if run_pallas and factored_scorer and K == V71_MAX_LEGAL_CANDS:
        # Zero-copy 4-kernel VMEM pipeline: Stem+3gPack -> 2x4L Backbone -> Dual-Subblock Scorer.
        w_arg = eff_vmem_w if eff_vmem_w is not None else params
        sw_arg = eff_scorer_w if eff_scorer_w is not None else params
        x_tiled, _n_sb, _eff_sb_c = hydra711_stem_pack_3g_pallas(
            tokens_stem,
            params,
            rms_eps=rms_eps,
            interpret=interpret,
            lp_scheduler=lp_scheduler,
        )
        y_tiled = hydra711_rollout_pallas_tiled(
            x_tiled,
            w_arg,
            rms_eps=rms_eps,
            interpret=interpret,
            lp_scheduler=lp_scheduler,
        )
        if cand_words_u32 is not None:
            raw_logits = hydra711_edit_scorer_vmem_pallas(
                y_tiled,
                tokens_f32,
                None,
                None,
                sw_arg,
                cand_words_u32=cand_words_u32,
                logit_softcap=logit_softcap,
                rms_eps=rms_eps,
                interpret=interpret,
                lp_scheduler=lp_scheduler,
            )
        else:
            if cands is None or n_legal is None:
                raise ValueError("Expected cands and n_legal when cand_words_u32 is None")
            cands_i32 = (
                jnp.rint(cands).astype(jnp.int32)
                if jnp.issubdtype(cands.dtype, jnp.floating)
                else cands.astype(jnp.int32)
            )
            n_legal_i32 = n_legal.astype(jnp.int32)
            raw_logits = hydra711_edit_scorer_vmem_pallas(
                y_tiled,
                tokens_f32,
                cands_i32,
                n_legal_i32,
                sw_arg,
                logit_softcap=logit_softcap,
                rms_eps=rms_eps,
                interpret=interpret,
                lp_scheduler=lp_scheduler,
            )
    else:
        if cands is None:
            raise ValueError("Non-Pallas Hydra 7.1.1 path requires raw `cands` [B, K, 16]")
        cands_i32 = (
            jnp.rint(cands).astype(jnp.int32)
            if jnp.issubdtype(cands.dtype, jnp.floating)
            else cands.astype(jnp.int32)
        )
        # 1. Stem: linear + roles + Peri-LN stem RMSNorm -> v0
        stem = (
            _linear(tokens_stem, params.feat_w, params.feat_b, prec)
            + params.roles.astype(jnp.float32)[None, :, :]
        )
        v0 = _rmsnorm(stem, params.stem_norm, rms_eps).astype(bank_dt)

        # 2. 8-layer Full-AttnRes encoder + final RMSNorm
        if run_pallas:
            w_arg = eff_vmem_w if eff_vmem_w is not None else params
            enc_bf16 = hydra711_rollout_pallas(
                v0,
                w_arg,
                rms_eps=rms_eps,
                interpret=interpret,
                lp_scheduler=lp_scheduler,
            )
            enc_final = enc_bf16 if factored_scorer else enc_bf16.astype(jnp.float32)
        else:
            enc_final = _hydra711_encoder_xla(params, v0, prec=prec, rms_eps=rms_eps)

        # 3. Cleaned v7.1 Edit Scorer
        if factored_scorer:
            raw_logits = _score_candidates_factored(
                params, enc_final, tokens_f32, cands_i32, prec, logit_softcap, rms_eps
            )
        else:
            raw_logits = _score_candidates_direct(
                params, enc_final, tokens_f32, cands_i32, prec, logit_softcap, rms_eps
            )

    if n_legal is not None:
        n_legal_i32 = n_legal.astype(jnp.int32)
        valid = jnp.arange(K, dtype=jnp.int32)[None, :] < n_legal_i32[:, None]
    elif cand_words_u32 is not None:
        valid = (cand_words_u32[0] & jnp.uint32(1)) != jnp.uint32(0)
    else:
        raise ValueError("hydra711_forward_batch requires `n_legal` or `cand_words_u32`")
    logits_masked = jnp.where(valid, raw_logits, jnp.float32(-1.0e30))
    best_idx = jnp.argmax(logits_masked, axis=-1).astype(jnp.int32)
    return logits_masked, best_idx


hydra711_forward_pallas = hydra711_forward_batch


def make_hydra711_jit(
    *,
    precision: str = "bf16",
    logit_softcap: float = V71_LOGIT_SOFTCAP,
    rms_eps: float = V71_RMS_EPS,
    factored_scorer: bool = True,
    use_pallas: bool = True,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> Any:
    """Build a reusable `jax.jit`-compiled Hydra 7.1.1 forward function returning `(logits, best_idx)`."""
    prec = _normalize_precision(precision)
    if not math.isfinite(logit_softcap) or logit_softcap < 0.0:
        raise ValueError(f"Hydra 7.1.1 logit_softcap must be finite and >= 0, got {logit_softcap}")
    if not math.isfinite(rms_eps) or rms_eps <= 0.0:
        raise ValueError(f"Hydra 7.1.1 rms_eps must be finite and > 0, got {rms_eps}")

    @jax.jit
    def _fwd(
        params: Hydra711Params,
        tokens: jax.Array,
        cands: jax.Array,
        n_legal: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return hydra711_forward_batch(
            params,
            tokens,
            cands,
            n_legal,
            precision=prec,
            logit_softcap=logit_softcap,
            rms_eps=rms_eps,
            factored_scorer=factored_scorer,
            use_pallas=use_pallas,
            interpret=interpret,
            lp_scheduler=lp_scheduler,
        )

    return _fwd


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
    "Hydra711ScorerVmemWeights",
    "Hydra711VmemWeights",
    "expected_v71_safetensors_specs",
    "hydra711_forward_batch",
    "hydra711_forward_pallas",
    "init_synthetic_hydra711_params",
    "load_hydra711_config",
    "load_hydra711_params",
    "load_hydra711_params_and_config",
    "make_hydra711_jit",
    "pack_hydra711_params",
    "pack_hydra711_scorer_vmem_weights",
    "pack_hydra711_vmem_weights",
]
