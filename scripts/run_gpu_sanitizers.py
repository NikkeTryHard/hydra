#!/usr/bin/env python3
"""Thin facade forwarding to the `_gpu_sanitizers` package."""

from __future__ import annotations

import sys

import _gpu_sanitizers as _impl

if __name__ == "__main__":
    raise SystemExit(_impl.main())

sys.modules[__name__] = _impl
