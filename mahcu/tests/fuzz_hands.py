#!/usr/bin/env python3
"""Fuzz the hand predicates, shanten and yaku judge against MahJax.

The game-level parity harness exercises ordinary play; this target is the long
tail: unusual hand shapes, every yaku decomposition, fu rounding and yakuman
patterns. Random cases need not be reachable from a real deal; agreement on
them is a stronger check of the port.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys

import numpy as np

os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR", str(pathlib.Path(__file__).resolve().parents[2] / ".jax-cache")
)
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")

SIM = pathlib.Path(__file__).resolve().parents[1]
REPO = SIM.parent


def engine_path() -> pathlib.Path:
    override = os.environ.get("HYDRA3_MAHJAX")
    if override:
        return pathlib.Path(override)
    sibling = REPO.parent / "hydra3" / "vendor" / "mahjax"
    if (sibling / "mahjax" / "common" / "hand.py").is_file():
        return sibling
    return REPO / "vendor" / "mahjax"


sys.path.insert(0, str(engine_path()))
sys.path.insert(0, str(SIM / "tests"))

from build_paths import ensure_importable  # noqa: E402

ensure_importable()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from mahjax.common.hand import Hand  # noqa: E402
from mahjax.common.shanten import Shanten  # noqa: E402
from mahjax.common.yaku import Yaku  # noqa: E402


def tile_faces(physical_ids: np.ndarray) -> np.ndarray:
    ids = np.asarray(physical_ids, dtype=np.int64)
    faces = ids // 4
    for red_id, red_face in ((16, 34), (52, 35), (88, 36)):
        faces = np.where(ids == red_id, red_face, faces)
    return faces.astype(np.int64)


def random_hands(rng: np.random.Generator, batch: int) -> np.ndarray:
    hands = np.zeros((batch, 37), dtype=np.int8)
    for row in range(batch):
        size = 13 if rng.random() < 0.6 else 14
        ids = rng.permutation(136)[:size]
        faces = tile_faces(ids)
        np.add.at(hands[row], faces, 1)
    return hands


def encode_meld(action: int, target: int, src: int) -> int:
    target_red = int(target >= 34)
    target_type = target if target < 34 else {34: 4, 35: 13, 36: 22}[target]
    return (target_red << 15) | (src << 13) | (target_type << 7) | action


def random_melds(rng: np.random.Generator, batch: int) -> tuple[np.ndarray, np.ndarray]:
    """Valid meld encodings, since the judge is only meaningful on reachable shapes."""
    melds = np.full((batch, 4), 0xFFFF, dtype=np.uint16)
    counts = rng.integers(0, 5, size=batch)
    for row in range(batch):
        for slot in range(int(counts[row])):
            kind = int(rng.integers(0, 5))
            if kind in (0, 1):
                tile_type = int(rng.integers(0, 34))
                is_five = tile_type in (4, 13, 22)
                red = is_five and rng.random() < 0.3
                target = {4: 34, 13: 35, 22: 36}[tile_type] if red else tile_type
                action = 76 if (kind == 0 and red) else (75 if kind == 0 else 77)
                src = int(rng.integers(1, 4))
            elif kind in (2, 3):
                tile_type = int(rng.integers(0, 34))
                is_five = tile_type in (4, 13, 22)
                red = is_five and rng.random() < 0.3
                target = {4: 34, 13: 35, 22: 36}[tile_type] if red else tile_type
                action = 37 + tile_type
                src = 0 if kind == 2 else int(rng.integers(1, 4))
            else:
                suit = int(rng.integers(0, 3))
                start = int(rng.integers(0, 7))
                index = int(rng.integers(0, 3))
                tile_type = suit * 9 + start + index
                is_five = (start + index) == 4
                red = is_five and rng.random() < 0.3
                target = {4: 34, 13: 35, 22: 36}[tile_type] if (red and is_five) else tile_type
                action = 78 + 2 * index + (1 if (red and is_five) else 0)
                src = 3
            melds[row, slot] = encode_meld(action, target, src)
    return melds, counts.astype(np.int8)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tables", default=str(SIM / "assets"))
    args = parser.parse_args()

    ensure_importable()
    import mahcu_core as core

    rng = np.random.default_rng(args.seed)
    context = core.Context(args.tables)

    # Hand predicates and shanten on random count vectors.
    hands = random_hands(rng, args.cases)
    counts34 = np.asarray(jax.vmap(Hand.to_34)(jnp.asarray(hands)))

    @jax.jit
    def predicates(batch):
        return (
            jax.vmap(Hand.can_win_all)(batch),
            jax.vmap(Hand.discard_tenpai_all)(batch),
            jax.vmap(Hand.is_tenpai)(batch),
            jax.vmap(Hand.can_tsumo)(batch),
            jax.vmap(Shanten.number, in_axes=(0,))(jnp.asarray(counts34, dtype=jnp.int8)),
            jax.vmap(Shanten.detailed_discard_shanten, in_axes=(0,))(
                jnp.asarray(counts34, dtype=jnp.int8)
            ),
        )

    (
        expected_can_win,
        expected_tenpai_discards,
        expected_is_tenpai,
        expected_tsumo,
        expected_shanten,
        expected_detailed,
    ) = predicates(jnp.asarray(hands))
    expected_can_win = np.asarray(expected_can_win)
    expected_tenpai_discards = np.asarray(expected_tenpai_discards)
    expected_is_tenpai = np.asarray(expected_is_tenpai)
    expected_tsumo = np.asarray(expected_tsumo)
    expected_shanten = np.asarray(expected_shanten)
    expected_detailed = np.asarray(expected_detailed)

    for row in range(args.cases):
        actual_can_win = np.asarray(core.can_win_all(context, hands[row]))
        if not np.array_equal(actual_can_win, expected_can_win[row]):
            print("can_win_all mismatch", row)
            print("expected", expected_can_win[row])
            print("actual  ", actual_can_win)
            return 1
        actual_discards = np.asarray(core.discard_tenpai_all(context, hands[row]))
        if not np.array_equal(actual_discards, expected_tenpai_discards[row]):
            print("discard_tenpai_all mismatch", row)
            print("expected", expected_tenpai_discards[row])
            print("actual  ", actual_discards)
            return 1
        if bool(core.is_tenpai(context, hands[row])) != bool(expected_is_tenpai[row]):
            print(
                "is_tenpai mismatch",
                row,
                core.is_tenpai(context, hands[row]),
                expected_is_tenpai[row],
            )
            return 1
        if bool(core.can_tsumo(context, hands[row])) != bool(expected_tsumo[row]):
            print("can_tsumo mismatch", row)
            return 1
        if int(core.shanten(context, hands[row])) != int(expected_shanten[row]):
            print("shanten mismatch", row, core.shanten(context, hands[row]), expected_shanten[row])
            return 1
        actual_detailed = np.asarray(core.shanten_detailed(context, hands[row]))
        if not np.array_equal(actual_detailed, expected_detailed[row]):
            print("detailed shanten mismatch", row)
            print("expected", expected_detailed[row])
            print("actual  ", actual_detailed)
            return 1
    print(f"OK: hand predicates and shanten agree on {args.cases} cases")

    # Yaku judge on random hands, melds and dora.
    melds, n_meld = random_melds(rng, args.cases)
    last_tile = rng.integers(0, 37, size=args.cases).astype(np.int8)
    riichi = rng.random(args.cases) < 0.5
    is_ron = rng.random(args.cases) < 0.5
    prevalent = rng.integers(0, 4, size=args.cases).astype(np.int8)
    seat = rng.integers(0, 4, size=args.cases).astype(np.int8)
    dora = rng.integers(0, 3, size=(args.cases, 2, 34)).astype(np.int8)
    use_red = rng.random(args.cases) < 0.5

    @jax.jit
    def judge_batch(
        hands, melds, n_meld, last_tile, riichi, is_ron, prevalent, seat, dora, use_red
    ):
        return jax.vmap(Yaku.judge_hand_related)(
            hands, melds, n_meld, last_tile, riichi, is_ron, prevalent, seat, dora, use_red
        )

    yaku, fan, fu = judge_batch(
        jnp.asarray(hands),
        jnp.asarray(melds),
        jnp.asarray(n_meld),
        jnp.asarray(last_tile),
        jnp.asarray(riichi),
        jnp.asarray(is_ron),
        jnp.asarray(prevalent),
        jnp.asarray(seat),
        jnp.asarray(dora),
        jnp.asarray(use_red),
    )
    expected_has_yaku = np.asarray(yaku.any(axis=-1))
    expected_fan = np.asarray(fan)
    expected_fu = np.asarray(fu)

    for row in range(args.cases):
        combined_dora = dora[row, 0].astype(np.int32) + (
            dora[row, 1].astype(np.int32) if riichi[row] else 0
        )
        has_yaku, actual_fan, actual_fu = core.judge(
            context,
            hands[row],
            melds[row],
            int(n_meld[row]),
            int(last_tile[row]),
            bool(riichi[row]),
            bool(is_ron[row]),
            int(prevalent[row]),
            int(seat[row]),
            combined_dora,
            bool(use_red[row]),
        )
        if (
            bool(has_yaku) != bool(expected_has_yaku[row])
            or int(actual_fan) != int(expected_fan[row])
            or int(actual_fu) != int(expected_fu[row])
        ):
            print(
                "judge mismatch",
                row,
                "has_yaku",
                bool(has_yaku),
                bool(expected_has_yaku[row]),
                "fan",
                actual_fan,
                expected_fan[row],
                "fu",
                actual_fu,
                expected_fu[row],
            )
            print("hand", hands[row])
            print("melds", melds[row], "n_meld", n_meld[row], "last", last_tile[row])
            print("riichi", riichi[row], "ron", is_ron[row], "winds", prevalent[row], seat[row])
            return 1
    print(f"OK: yaku judge agrees on {args.cases} cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
