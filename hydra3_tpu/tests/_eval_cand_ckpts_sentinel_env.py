from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
_REPO_ROOT = Path(__file__).resolve().parents[2]
_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
_EVAL_EXT_PKG_DIR = _TPU_PKG_ROOT / "hydra3_tpu" / "ext" / "eval_ext"
_EVAL_EXT_CLI_PATH = _TPU_PKG_ROOT / "scripts" / "eval_ext_tpu.py"
_EVAL_SEARCH_CLI_PATH = _TPU_PKG_ROOT / "scripts" / "eval_search_tpu.py"
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))


_ENV_SETUP_DONE = True
