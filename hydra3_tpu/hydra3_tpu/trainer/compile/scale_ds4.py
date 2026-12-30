from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from ...config import SCORE_UNIT_PTS


@dataclass
class ScaleDs4Fns:
    scale_ds4_pts: Any


def build_scale_ds4() -> ScaleDs4Fns:
    @jax.jit
    def scale_ds4_pts_fn(ds4_raw: jax.Array) -> jax.Array:
        return ds4_raw * jnp.float32(SCORE_UNIT_PTS)

    return ScaleDs4Fns(scale_ds4_pts=scale_ds4_pts_fn)
