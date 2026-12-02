#!/usr/bin/env python3
"""Convert MahJax's packed npz caches into flat binary tables for the simulator.

Run once after checking out the repo, or whenever the vendored engine pin
changes::

    python mahcu/tools/prepare_tables.py

The simulator deliberately consumes the pinned engine's tables instead of
recomputing hand shapes, so parity does not depend on two independent
implementations of the same normal form agreeing.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"


def load(name: str) -> np.ndarray:
    with np.load(ASSETS / f"{name}.npz", allow_pickle=False) as data:
        return np.ascontiguousarray(data["data"])


def write(name: str, array: np.ndarray) -> None:
    path = ASSETS / f"{name}.bin"
    array.tofile(path)
    print(f"{path.name}: {array.shape} {array.dtype} {path.stat().st_size} bytes")


def main() -> int:
    hand = load("hand_cache")
    yaku = load("yaku_cache")
    shanten = load("shanten_cache")
    if hand.dtype != np.uint32 or yaku.dtype != np.uint32 or shanten.dtype != np.uint32:
        print("unexpected table dtype", hand.dtype, yaku.dtype, shanten.dtype, file=sys.stderr)
        return 1
    write("hand_cache", hand)
    write("yaku_cache", yaku)
    write("shanten_cache", shanten)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
