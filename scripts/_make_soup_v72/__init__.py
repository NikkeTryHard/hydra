"""Internal package for the Hydra3 v7.2 model-soup builder."""

from __future__ import annotations

from .checks import compute_basin_diagnostics as compute_basin_diagnostics
from .cli import _parse_args as _parse_args
from .cli import main as main
from .make_soup import _has_nonzero_simbav2_rows as _has_nonzero_simbav2_rows
from .make_soup import _renorm_simbav2_rows_f64 as _renorm_simbav2_rows_f64
from .make_soup import _run_eval_cmd as _run_eval_cmd
from .make_soup import average_v72_checkpoints as average_v72_checkpoints
from .make_soup import run_greedy_soup as run_greedy_soup
from .soup_io import BOOL_META_KEYS as BOOL_META_KEYS
from .soup_io import COMPAT_META_KEYS as COMPAT_META_KEYS
from .soup_io import DEFAULT_BASIN_STEP_COS_MAX as DEFAULT_BASIN_STEP_COS_MAX
from .soup_io import DEFAULT_MIN_GAIN as DEFAULT_MIN_GAIN
from .soup_io import DEFAULT_SNAPSHOT_GLOB as DEFAULT_SNAPSHOT_GLOB
from .soup_io import EMA_META_KEYS as EMA_META_KEYS
from .soup_io import INCOMPATIBLE_FORMATS as INCOMPATIBLE_FORMATS
from .soup_io import PRESERVE_META_KEYS as PRESERVE_META_KEYS
from .soup_io import REQUIRED_COMPAT_META_KEYS as REQUIRED_COMPAT_META_KEYS
from .soup_io import SIMBAV2_RMS_EPS as SIMBAV2_RMS_EPS
from .soup_io import SIMBAV2_ROW_UNIT_KEYS as SIMBAV2_ROW_UNIT_KEYS
from .soup_io import STRIP_META_KEYS as STRIP_META_KEYS
from .soup_io import _extract_gen as _extract_gen
from .soup_io import _inspect_checkpoint as _inspect_checkpoint
from .soup_io import _load_f32_tensors as _load_f32_tensors
from .soup_io import _natural_sort_key as _natural_sort_key
from .soup_io import _norm_meta_val as _norm_meta_val
from .soup_io import discover_snapshots as discover_snapshots
from .soup_io import read_safetensors_header as read_safetensors_header
from .soup_io import read_tensor_f32 as read_tensor_f32
from .soup_io import sha256_file as sha256_file
from .soup_io import validate_v72_candidates as validate_v72_candidates
from .soup_io import write_safetensors_atomic as write_safetensors_atomic
