"""Shared constants for the Design-C TPU search evaluator."""

from __future__ import annotations

from typing import Literal

import numpy as np

SearchMode = Literal["0ply", "stage1_privq", "design_c_2stage", "path_b"]
_ORPHAN_FACES: tuple[int, ...] = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)
_ORPHAN_BITS: int = sum(1 << f for f in _ORPHAN_FACES)
_GENBUTSU_COLS: tuple[int, ...] = (28, 34, 40, 96, 97, 98)
_BIT_POWERS_34: np.ndarray = np.uint64(1) << np.arange(34, dtype=np.uint64)
_DESC_COL_KIND: int = 1
_DESC_COL_PRIMARY_FACE: int = 3
_DESC_COL_DECLARE_RIICHI: int = 6
_KIND_DISCARD: int = 1
_KIND_TSUMOGIRI: int = 2
_KIND_RIICHI_DISCARD: int = 3
_TOK_MATCH_COL_LIVE_WALL: int = 15
_EQ_BUCKETS: tuple[int, ...] = (64, 128, 256, 512)
_INFONCE_G_BUCKETS: tuple[int, ...] = (16, 32, 64, 128)
_DEFAULT_SEARCH_POOL_MAX_THREADS: int = 16
_DEFENSIVE_WORLD_TEMP: float = 1.35
_DEFENSIVE_WAIT_TEMP: float = 1.15
_FURITEN_RIICHI_LL_PENALTY: float = -2.5

_OPP_TYPE_TO_EXT: dict[str, str] = {
    "mortal0308": "mortal0308",
    "epsilon760": "epsilon760",
    "hydra711": "v71",
    "v71": "v71",
    "v72": "v72",
}
