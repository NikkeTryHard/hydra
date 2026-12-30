from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import json
import math
import os
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]

_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"

_EVAL_EXT_MOD_PATH = _TPU_PKG_ROOT / "hydra3_tpu" / "ext" / "eval_ext_tpu.py"

_EVAL_EXT_PKG_DIR = _TPU_PKG_ROOT / "hydra3_tpu" / "ext" / "eval_ext"

_EVAL_EXT_CLI_PATH = _TPU_PKG_ROOT / "scripts" / "eval_ext_tpu.py"

_V8_PL120_PATH = _REPO_ROOT / "hydra3_v8" / "pl120_decomp.py"

__all__ = [
    "_EVAL_EXT_CLI_PATH",
    "_EVAL_EXT_MOD_PATH",
    "_EVAL_EXT_PKG_DIR",
    "_REPO_ROOT",
    "_TPU_PKG_ROOT",
    "_V8_PL120_PATH",
    "Any",
    "Callable",
    "Path",
    "ast",
    "contextlib",
    "importlib",
    "io",
    "json",
    "math",
    "np",
    "os",
    "sys",
    "types",
]
