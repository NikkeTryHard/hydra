from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
_REPO_TPU_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_TPU_ROOT not in sys.path:
    sys.path.insert(0, _REPO_TPU_ROOT)
