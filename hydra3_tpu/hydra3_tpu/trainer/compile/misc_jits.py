from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax

from ...optim import update_ema


@dataclass
class EmaFns:
    ema_fn: Any


def build_ema_fn() -> EmaFns:
    return EmaFns(ema_fn=jax.jit(lambda e, m, b: update_ema(e, m, b), donate_argnums=(0,)))
