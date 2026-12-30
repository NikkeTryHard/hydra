"""Thin facade forwarding to the `_affected` package."""

from __future__ import annotations

import sys

import _affected as _impl

if __name__ == "__main__":
    raise SystemExit(_impl._cli_main())

sys.modules[__name__] = _impl
