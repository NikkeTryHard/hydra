"""Hydra 7.1.1 configuration, parameter packing and safetensors loading."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from safetensors import safe_open as st_safe_open
from safetensors.numpy import load_file as st_load_numpy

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
