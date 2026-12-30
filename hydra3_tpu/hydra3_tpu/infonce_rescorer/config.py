"""Path C1 3M-param InfoNCE World-Plausibility Rescorer (JAX / TPU v6e).

Scores `K` proposed conserved hidden worlds `[G, K, 4, 37]` conditioned on frozen Actor
public representations `encoded_hero [G, 39, actor_width]` in `< 1.5 ms/tick` at
`G=32, K_prop=192` on TPU `v6e-1`:
- Public context `[G, 39, actor_width]` is projected & refined ONCE per root `G`, and
  cross-attention `K_ctx, V_ctx` tensors are pre-projected ONCE per root `G` (never
  repeated `K` times across candidate worlds).
- Opponent hidden hands + wall + cross-opponent complement + structural hand summaries
  form a 128-wide MXU-aligned per-seat descriptor `[G, K, 3, 128]`.
- `depth=2` Pre-RMSNorm blocks alternate cross-attention into public `K_ctx, V_ctx`,
  3-seat opponent interaction self-attention (`[G*K, 3, 256]`) capturing joint 4-copy and
  cross-opponent coherence, and SwiGLU FFN (`256 -> 768 -> 256`), regularized with
  `dropout=0.2` (Ataraxos Table S11) during training for OOD opponent robustness.
- Mean-pooling the 3 opponent seat tokens yields scalar FP32 log-plausibility `[G, K]`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from ..config import SEQ_LEN

RESCORER_VERSION: str = "v7.2.2_c1"
WORLD_FEAT_DIM: int = 128
NUM_OPP_SEATS: int = 3
_TERM_HONOR_IDX: tuple[int, ...] = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)


@dataclass(frozen=True)
class InfoNCERescorerConfig:
    """Configuration for the Path C1 ~3.1M-param InfoNCE World-Plausibility Rescorer."""

    actor_width: int = 512
    width: int = 256
    depth: int = 2
    heads: int = 4
    ff_dim: int = 768
    dropout: float = 0.2
    rms_eps: float = 1.0e-6
    use_physics_feats: bool = False

    def __post_init__(self) -> None:
        if self.width <= 0 or self.heads <= 0 or (self.width % self.heads) != 0:
            raise ValueError(
                f"width ({self.width}) must be positive and divisible by heads ({self.heads})"
            )
        if self.depth <= 0 or self.ff_dim <= 0 or self.actor_width <= 0:
            raise ValueError(
                f"actor_width={self.actor_width}, depth={self.depth}, ff_dim={self.ff_dim} "
                "must all be positive"
            )
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must lie in [0.0, 1.0), got {self.dropout}")

    @property
    def head_dim(self) -> int:
        return self.width // self.heads


def expected_infonce_rescorer_specs(cfg: InfoNCERescorerConfig) -> dict[str, tuple[int, ...]]:
    """Return ordered `{key: shape}` parameter specification for the InfoNCE rescorer."""
    W = cfg.width
    F = cfg.ff_dim
    specs: dict[str, tuple[int, ...]] = {
        "ctx.w_in": (W, cfg.actor_width),
        "ctx.b_in": (W,),
        "ctx.pos_emb": (SEQ_LEN, W),
        "ctx.gamma_in": (W,),
        "ctx.gamma_ffn": (W,),
        "ctx.w_gate_up": (2 * F, W),
        "ctx.w_down": (W, F),
        "ctx.gamma_out": (W,),
        "world.w_in": (W, WORLD_FEAT_DIM),
        "world.b_in": (W,),
        "world.w_in2": (W, W),
        "world.b_in2": (W,),
        "world.seat_emb": (NUM_OPP_SEATS, W),
    }
    for l in range(cfg.depth):
        specs[f"layers.{l}.gamma_xattn_q"] = (W,)
        specs[f"layers.{l}.w_q"] = (W, W)
        specs[f"layers.{l}.w_kv"] = (2 * W, W)
        specs[f"layers.{l}.w_xattn_o"] = (W, W)
        specs[f"layers.{l}.gamma_sattn"] = (W,)
        specs[f"layers.{l}.w_qkv_seat"] = (3 * W, W)
        specs[f"layers.{l}.w_sattn_o"] = (W, W)
        specs[f"layers.{l}.gamma_ffn"] = (W,)
        specs[f"layers.{l}.w_gate_up"] = (2 * F, W)
        specs[f"layers.{l}.w_down"] = (W, F)
    specs["head.gamma"] = (W,)
    specs["head.w_mid"] = (W, W)
    specs["head.b_mid"] = (W,)
    specs["head.w_out"] = (W,)
    specs["head.b_out"] = (1,)
    return specs


def init_infonce_rescorer_params(
    cfg: InfoNCERescorerConfig, key: jax.Array
) -> dict[str, jax.Array]:
    """Initialize FP32 master parameters for the Path C1 InfoNCE world rescorer."""
    specs = expected_infonce_rescorer_specs(cfg)
    keys_list = list(specs)
    subkeys = jax.random.split(key, len(keys_list))
    res_scale = 1.0 / math.sqrt(2.0 * float(max(1, 3 * cfg.depth)))

    params: dict[str, jax.Array] = {}
    for k, sk in zip(keys_list, subkeys):
        shape = specs[k]
        leaf = k.rsplit(".", 1)[-1]
        if leaf == "gamma" or leaf.startswith("gamma_"):
            arr = jnp.ones(shape, dtype=jnp.float32)
        elif leaf.startswith("b_"):
            arr = jnp.zeros(shape, dtype=jnp.float32)
        elif leaf in ("pos_emb", "seat_emb") or k == "head.w_out":
            arr = jax.random.normal(sk, shape, dtype=jnp.float32) * jnp.float32(0.02)
        elif leaf in ("w_xattn_o", "w_sattn_o", "w_down"):
            std = res_scale / math.sqrt(float(shape[1]))
            arr = jax.random.normal(sk, shape, dtype=jnp.float32) * jnp.float32(std)
        else:
            fan_in = float(shape[1]) if len(shape) == 2 else float(shape[0])
            std = 1.0 / math.sqrt(fan_in)
            arr = jax.random.normal(sk, shape, dtype=jnp.float32) * jnp.float32(std)
        params[k] = arr
    return params


def infonce_param_allows_wd(key: str) -> bool:
    """Return True for 2D weight matrices; False for norms, biases, embeddings, and 1D readout."""
    leaf = key.rsplit(".", 1)[-1]
    if leaf == "gamma" or leaf.startswith("gamma_"):
        return False
    if leaf.startswith("b_"):
        return False
    return leaf not in ("pos_emb", "seat_emb", "w_out")
