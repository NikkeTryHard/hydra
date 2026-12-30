from __future__ import annotations

import contextlib
import io
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import SEQ_LEN, V72ModelConfig
from hydra3_tpu.kernels import event_gru_stem_packed_vmem as fused_mod
from hydra3_tpu.kernels.event_gru_stem_packed_vmem import (
    estimate_event_gru_stem_packed_vmem_mib,
    event_gru_stem_packed_vmem,
    supports_event_gru_stem_packed,
)
from hydra3_tpu.kernels.event_gru_vmem import event_gru_fused_vmem
from hydra3_tpu.kernels.stem_pack_3g_packed_vmem import (
    TOK_META_ROWS,
    TOK_TILE_U32_COLS,
    stem_pack_3g_packed_vmem,
    unpack_tok_pub_packed_jax,
)
from hydra3_tpu.model import event_gru_forward
from jax import export, lax
from jax._src import mesh as jax_mesh
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractMesh, AxisType

__all__ = [
    "SEQ_LEN",
    "TOK_META_ROWS",
    "TOK_TILE_U32_COLS",
    "AbstractMesh",
    "Any",
    "AxisType",
    "Path",
    "V72ModelConfig",
    "contextlib",
    "estimate_event_gru_stem_packed_vmem_mib",
    "event_gru_forward",
    "event_gru_fused_vmem",
    "event_gru_stem_packed_vmem",
    "export",
    "fused_mod",
    "io",
    "jax",
    "jax_mesh",
    "jnp",
    "lax",
    "np",
    "os",
    "pltpu",
    "re",
    "stem_pack_3g_packed_vmem",
    "supports_event_gru_stem_packed",
    "sys",
    "time",
    "unpack_tok_pub_packed_jax",
]
