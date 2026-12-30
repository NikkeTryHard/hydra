from __future__ import annotations

import contextlib
import io
import itertools
import os
import re
import struct
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import hydra3_tpu.kernels.stem_pack_3g_packed_vmem as sp_packed
import hydra3_tpu.kernels.stem_pack_3g_vmem as sp_unpacked
import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import V72ModelConfig
from hydra3_tpu.kernels.dispatch import make_kernel_ops
from hydra3_tpu.kernels.stem_pack_3g_packed_vmem import (
    _W1_BINARY_COLS,
    _W2_BINARY_COLS,
    estimate_stem_pack_3g_packed_vmem_mib,
    stem_pack_3g_packed_vmem,
    unpack_tok_pub_packed_jax,
)
from hydra3_tpu.model import backbone_forward, forward_model, privq_tql_attn_entropy_probe
from hydra3_tpu.s3_symmetry import (
    GREEN_FACES,
    S3_NUM_PERMS,
    compose_perm_id,
    invert_perm_id,
    permute_tok_pub,
    permute_tok_pub_packed,
    sanitize_tok_pub_s3,
    sanitize_tok_pub_s3_packed,
)
from hydra3_tpu.safetensors_io import init_model_params
from jax import export, lax
from jax._src import mesh as jax_mesh

__all__ = [
    "GREEN_FACES",
    "S3_NUM_PERMS",
    "_W1_BINARY_COLS",
    "_W2_BINARY_COLS",
    "Any",
    "Counter",
    "Path",
    "V72ModelConfig",
    "backbone_forward",
    "compose_perm_id",
    "contextlib",
    "estimate_stem_pack_3g_packed_vmem_mib",
    "export",
    "forward_model",
    "init_model_params",
    "invert_perm_id",
    "io",
    "itertools",
    "jax",
    "jax_mesh",
    "jnp",
    "lax",
    "make_kernel_ops",
    "np",
    "os",
    "permute_tok_pub",
    "permute_tok_pub_packed",
    "privq_tql_attn_entropy_probe",
    "re",
    "sanitize_tok_pub_s3",
    "sanitize_tok_pub_s3_packed",
    "sp_packed",
    "sp_unpacked",
    "stem_pack_3g_packed_vmem",
    "struct",
    "sys",
    "time",
    "unpack_tok_pub_packed_jax",
]
