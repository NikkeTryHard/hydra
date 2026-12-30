"""Bit-exact Hydra3 v7.2 RL losses, Semi-MDP GAE/Q-Boosting, and static-shape segment ops.

Matches all_actions_qpriv.cu, v72_rl_ops.cu, v72_model_bwd.cu, v72_heads.cu,
and v8_simbav2_hlgauss.cu.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import numpy as np


class SingleIntervActorBatch(NamedTuple):
    """Per-microbatch Single-Intervention Pure-V PPO tensors (Report #5 §§3.3, 5.4)."""

    w_traj: jax.Array  # [B] f32 segment importance weight W_T
    w_prefix: jax.Array  # [B] f32 prefix importance weight W_{t-1}
    psi_rb: jax.Array  # [B] f32 Rao-Blackwellized gate responsibility psi_t
    gate_g01_u8: jax.Array  # [B, 32] u8 semantic gate map (0=OUT, 1=G0, 2=G1)
    ret_term: jax.Array  # [B] f32 return target for delta_hat_term = ret_term - v_state
    v_state: jax.Array  # [B] f32 action-independent state baseline V(s_t)
    cat_id_i8: jax.Array  # [B] i8 semantic gate category (-1 or 0..3)


PERM24_LOSS_SCALE: float = math.log(4.0) / math.log(24.0)

_GRP_MAGIC: bytes = b"H3GRP1\x00\x00"

_GRP2_MAGIC: bytes = b"H3GRP2\x00\x00"

_GRP_PERMS24: np.ndarray = np.array(
    [
        (0, 1, 2, 3),
        (0, 1, 3, 2),
        (0, 2, 1, 3),
        (0, 2, 3, 1),
        (0, 3, 1, 2),
        (0, 3, 2, 1),
        (1, 0, 2, 3),
        (1, 0, 3, 2),
        (1, 2, 0, 3),
        (1, 2, 3, 0),
        (1, 3, 0, 2),
        (1, 3, 2, 0),
        (2, 0, 1, 3),
        (2, 0, 3, 1),
        (2, 1, 0, 3),
        (2, 1, 3, 0),
        (2, 3, 0, 1),
        (2, 3, 1, 0),
        (3, 0, 1, 2),
        (3, 0, 2, 1),
        (3, 1, 0, 2),
        (3, 1, 2, 0),
        (3, 2, 0, 1),
        (3, 2, 1, 0),
    ],
    dtype=np.int32,
)

_GRP_PERM_MARG: np.ndarray = np.zeros((24, 4, 4), dtype=np.float32)

for _pi in range(24):
    for _rk in range(4):
        _GRP_PERM_MARG[_pi, int(_GRP_PERMS24[_pi, _rk]), _rk] = 1.0
