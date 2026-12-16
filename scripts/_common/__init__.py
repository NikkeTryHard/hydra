"""Shared stdlib-first helpers for Hydra3 maintenance, evaluation, and monitoring scripts."""

from __future__ import annotations

from .gpu_telemetry import (
    NVIDIA_SMI_QUERY,
    gpu_index,
    gpu_throttle_hex,
    normalize_gpu_entry,
    parse_throttle_bits,
    sample_nvidia_smi_gpus,
)
from .jsonl_io import (
    align_jsonl_chunk,
    as_float,
    as_float_or,
    as_int,
    atomic_write_json,
    iter_jsonl_dicts,
)
from .safetensors_io import (
    read_ckpt_updates,
    read_safetensors_header,
    read_safetensors_meta,
    read_tensor_f32,
    sha256_file,
    write_safetensors_atomic,
    write_safetensors_raw_atomic,
)

__all__ = [
    "NVIDIA_SMI_QUERY",
    "align_jsonl_chunk",
    "as_float",
    "as_float_or",
    "as_int",
    "atomic_write_json",
    "gpu_index",
    "gpu_throttle_hex",
    "iter_jsonl_dicts",
    "normalize_gpu_entry",
    "parse_throttle_bits",
    "read_ckpt_updates",
    "read_safetensors_header",
    "read_safetensors_meta",
    "read_tensor_f32",
    "sample_nvidia_smi_gpus",
    "sha256_file",
    "write_safetensors_atomic",
    "write_safetensors_raw_atomic",
]
