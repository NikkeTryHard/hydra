"""Vertically fused VMEM-resident Pallas Mosaic TPU v6e-1 kernel for Mortal v4."""

from __future__ import annotations

from typing import Any as Any
from typing import NamedTuple as NamedTuple

import jax as jax
import jax.numpy as jnp
import numpy as np
from jax import lax as lax

from hydra3_tpu.ext.arch.v6e.mortal_vmem import kernel as kernel
from hydra3_tpu.ext.arch.v6e.mortal_vmem import op as op
from hydra3_tpu.ext.arch.v6e.mortal_vmem import pack as pack
from hydra3_tpu.ext.arch.v6e.mortal_vmem.kernel import _CohortBufs as _CohortBufs
from hydra3_tpu.ext.arch.v6e.mortal_vmem.kernel import (
    _fast_sigmoid_tanh as _fast_sigmoid_tanh,
)
from hydra3_tpu.ext.arch.v6e.mortal_vmem.kernel import _lp_kw as _lp_kw
from hydra3_tpu.ext.arch.v6e.mortal_vmem.kernel import _mish_vpu as _mish_vpu
from hydra3_tpu.ext.arch.v6e.mortal_vmem.kernel import (
    _run_mortal_b54_pallas_kernel as _run_mortal_b54_pallas_kernel,
)
from hydra3_tpu.ext.arch.v6e.mortal_vmem.op import choose_mortal_bt_c as choose_mortal_bt_c
from hydra3_tpu.ext.arch.v6e.mortal_vmem.op import (
    estimate_mortal_vmem_mib as estimate_mortal_vmem_mib,
)
from hydra3_tpu.ext.arch.v6e.mortal_vmem.op import mortal_b54_pallas as mortal_b54_pallas
from hydra3_tpu.ext.arch.v6e.mortal_vmem.op import (
    mortal_b54_pallas_tiled as mortal_b54_pallas_tiled,
)
from hydra3_tpu.ext.arch.v6e.mortal_vmem.pack import _INV_SEQ_LEN as _INV_SEQ_LEN
from hydra3_tpu.ext.arch.v6e.mortal_vmem.pack import _LOG2E as _LOG2E
from hydra3_tpu.ext.arch.v6e.mortal_vmem.pack import (
    _PACKED_BIN_IDX_NP as _PACKED_BIN_IDX_NP,
)
from hydra3_tpu.ext.arch.v6e.mortal_vmem.pack import (
    _PACKED_CONT_IDX_NP as _PACKED_CONT_IDX_NP,
)
from hydra3_tpu.ext.arch.v6e.mortal_vmem.pack import MORTAL_CA_HIDDEN as MORTAL_CA_HIDDEN
from hydra3_tpu.ext.arch.v6e.mortal_vmem.pack import MORTAL_CA_PAD as MORTAL_CA_PAD
from hydra3_tpu.ext.arch.v6e.mortal_vmem.pack import MORTAL_CONV_CH as MORTAL_CONV_CH
from hydra3_tpu.ext.arch.v6e.mortal_vmem.pack import MORTAL_IN_CH as MORTAL_IN_CH
from hydra3_tpu.ext.arch.v6e.mortal_vmem.pack import MORTAL_NUM_BLOCKS as MORTAL_NUM_BLOCKS
from hydra3_tpu.ext.arch.v6e.mortal_vmem.pack import (
    MORTAL_PACKED_BIN_BITS as MORTAL_PACKED_BIN_BITS,
)
from hydra3_tpu.ext.arch.v6e.mortal_vmem.pack import (
    MORTAL_PACKED_BIN_CH as MORTAL_PACKED_BIN_CH,
)
from hydra3_tpu.ext.arch.v6e.mortal_vmem.pack import (
    MORTAL_PACKED_BIN_WORDS as MORTAL_PACKED_BIN_WORDS,
)
from hydra3_tpu.ext.arch.v6e.mortal_vmem.pack import (
    MORTAL_PACKED_CONT_CH as MORTAL_PACKED_CONT_CH,
)
from hydra3_tpu.ext.arch.v6e.mortal_vmem.pack import (
    MORTAL_PACKED_SEGMENTS as MORTAL_PACKED_SEGMENTS,
)
from hydra3_tpu.ext.arch.v6e.mortal_vmem.pack import MORTAL_SEQ_LEN as MORTAL_SEQ_LEN
from hydra3_tpu.ext.arch.v6e.mortal_vmem.pack import (
    MortalB54VmemWeights as MortalB54VmemWeights,
)
from hydra3_tpu.ext.arch.v6e.mortal_vmem.pack import (
    _build_packed_channel_indices as _build_packed_channel_indices,
)
from hydra3_tpu.ext.arch.v6e.mortal_vmem.pack import (
    _dot_kwargs_for_precision as _dot_kwargs_for_precision,
)
from hydra3_tpu.ext.arch.v6e.mortal_vmem.pack import (
    _split_f32_bf16x3 as _split_f32_bf16x3,
)
from hydra3_tpu.ext.arch.v6e.mortal_vmem.pack import (
    pack_mortal_b54_vmem_weights as pack_mortal_b54_vmem_weights,
)
from hydra3_tpu.ext.arch.v6e.mortal_vmem.pack import (
    pack_mortal_stem_split_weights as pack_mortal_stem_split_weights,
)
from hydra3_tpu.kernels import make_tpu_compiler_params as make_tpu_compiler_params
from hydra3_tpu.kernels import pl as pl
from hydra3_tpu.kernels import pltpu as pltpu

_SUBMODULES = (pack, kernel, op)
_REEXPORTED = (jnp, np)

__all__ = [
    "MORTAL_CA_HIDDEN",
    "MORTAL_CA_PAD",
    "MORTAL_CONV_CH",
    "MORTAL_IN_CH",
    "MORTAL_NUM_BLOCKS",
    "MORTAL_PACKED_BIN_BITS",
    "MORTAL_PACKED_BIN_CH",
    "MORTAL_PACKED_BIN_WORDS",
    "MORTAL_PACKED_CONT_CH",
    "MORTAL_PACKED_SEGMENTS",
    "MORTAL_SEQ_LEN",
    "MortalB54VmemWeights",
    "choose_mortal_bt_c",
    "estimate_mortal_vmem_mib",
    "mortal_b54_pallas",
    "mortal_b54_pallas_tiled",
    "pack_mortal_b54_vmem_weights",
    "pack_mortal_stem_split_weights",
]
