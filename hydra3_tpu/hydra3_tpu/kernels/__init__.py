"""Low-level Pallas Mosaic TPU v6e kernels for Hydra3 v7.2 (Tier 1.5 -> Tier 2 SOL).

Compatible with jax 0.11.2 (`jax.experimental.pallas`) and jax 0.12+ (`jax.pallas`).
"""

from __future__ import annotations

try:
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.experimental.pallas import tpu_sc as plsc
except ImportError:
    from jax import pallas as pl
    from jax.pallas import tpu as pltpu
    from jax.pallas import tpu_sc as plsc

__all__ = ["pl", "pltpu", "plsc"]
