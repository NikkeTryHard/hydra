"""Locate the compiled ``mahcu`` Python bindings for the test scripts.

An installed module, or one already reachable through ``PYTHONPATH``, always
wins. The local build trees are only appended as a development fallback, so a
checked-out build never shadows a properly installed package.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

BUILD = pathlib.Path.home() / "tmp" / "mahcu-py315-build"


def ensure_importable(module_dir: str | pathlib.Path | None = None) -> None:
    """Make ``mahcu_core`` and ``mahcu_cuda`` importable if they are not yet."""
    missing = [
        name
        for name in ("mahcu_core", "mahcu_cuda")
        if importlib.util.find_spec(name) is None
    ]
    if not missing:
        return
    for candidate in (module_dir, BUILD, BUILD / "cuda"):
        if candidate is None:
            continue
        path = str(candidate)
        if pathlib.Path(path).is_dir() and path not in sys.path:
            sys.path.append(path)
