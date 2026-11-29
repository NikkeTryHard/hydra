#!/usr/bin/env python3
"""Reproduce one fuzz case and print both engines' yaku breakdown."""

from __future__ import annotations

import os
import pathlib
import sys

import numpy as np

os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(pathlib.Path(__file__).resolve().parents[2] / ".jax-cache"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")

SIM = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM.parent.parent / "hydra3" / "vendor" / "mahjax"))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from mahjax.common.hand import Hand  # noqa: E402
from mahjax.common.yaku import Yaku  # noqa: E402

sys.path.insert(0, str(pathlib.Path.home() / "tmp/hydra3-sim-build"))
import h3sim_core as core  # noqa: E402

sys.path.insert(0, str(SIM / "tests"))
import fuzz_hands  # noqa: E402


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=int, default=512)
    parser.add_argument("--row", type=int, default=47)
    args = parser.parse_args()
    cases = args.cases
    rng = np.random.default_rng(7)
    hands = fuzz_hands.random_hands(rng, cases)
    melds, n_meld = fuzz_hands.random_melds(rng, cases)
    last_tile = rng.integers(0, 37, size=cases).astype(np.int8)
    riichi = rng.random(cases) < 0.5
    is_ron = rng.random(cases) < 0.5
    prevalent = rng.integers(0, 4, size=cases).astype(np.int8)
    seat = rng.integers(0, 4, size=cases).astype(np.int8)
    dora = rng.integers(0, 3, size=(cases, 2, 34)).astype(np.int8)
    use_red = rng.random(cases) < 0.5

    row = args.row
    hand = jnp.asarray(hands[row])
    meld_row = jnp.asarray(melds[row])
    dora_row = jnp.asarray(dora[row])
    yaku, fan, fu = Yaku.judge_hand_related(
        hand,
        meld_row,
        jnp.int8(n_meld[row]),
        jnp.int8(last_tile[row]),
        jnp.bool_(riichi[row]),
        jnp.bool_(is_ron[row]),
        jnp.int8(prevalent[row]),
        jnp.int8(seat[row]),
        dora_row,
        jnp.bool_(use_red[row]),
    )
    print("use_red", bool(use_red[row]), "riichi", bool(riichi[row]))
    print("jax fan", int(fan), "fu", int(fu), "has", bool(yaku.any()))
    hand_after = Hand.add(hand, jnp.int8(last_tile[row]))
    red_fan_jax = 0
    if use_red[row]:
        red_fan_jax = int(hand_after[34:].sum())
        red_fan_jax += sum(int(m) for m in jax.vmap(__import__("mahjax.common.meld", fromlist=["Meld"]).Meld.contains_red)(meld_row))
    fan_row = __import__("mahjax.common.yaku", fromlist=["_Internal"])._Internal.FAN[int(1 if not is_ron[row] else 0)]
    flatten_jax = Yaku.flatten(hand_after, meld_row, jnp.int8(n_meld[row]))
    dora_sel = dora_row.sum(axis=0) if riichi[row] else dora_row[0]
    print("jax red_fan", red_fan_jax, "fan_yaku", int((fan_row * yaku.astype(jnp.int32)).sum()), "fan_dora", int((flatten_jax.astype(jnp.int32) * dora_sel.astype(jnp.int32)).sum()))
    names = [name for name in dir(Yaku) if not name.startswith("_")]
    active = [index for index in range(52) if bool(yaku[index])]
    print("jax yaku indices", active)
    combined = dora[row, 0].astype(np.int32) + (dora[row, 1].astype(np.int32) if riichi[row] else 0)
    print("combined dora sum", int(combined.sum()))
    details = core.judge_debug(
        core.Context(str(SIM / "assets")),
        hands[row],
        melds[row],
        int(n_meld[row]),
        int(last_tile[row]),
        bool(riichi[row]),
        bool(is_ron[row]),
        int(prevalent[row]),
        int(seat[row]),
        combined,
        bool(use_red[row]),
    )
    print({key: details[key] for key in ("fan", "fu", "fan_yaku", "fan_dora", "red_fan", "tile_count")})
    print("pattern_fu", details["pattern_fu"], "best", details["best_pattern"], "meld_fu", details["meld_fu"], "base_fu", details["base_fu"], "concealed", details["hand_concealed"])
    print("cpp yaku", np.flatnonzero(np.asarray(details["yaku"])))
    flatten = Yaku.flatten(Hand.add(hand, jnp.int8(last_tile[row])), meld_row, jnp.int8(n_meld[row]))
    dora_selected = dora_row.sum(axis=0) if riichi[row] else dora_row[0]
    contributions = np.asarray(flatten.astype(jnp.int32) * dora_selected.astype(jnp.int32))
    print("jax dora contributions", contributions.sum(), np.flatnonzero(contributions))
    print("jax flatten", np.asarray(flatten))
    print("hand", hands[row])
    print("last", last_tile[row], "riichi", riichi[row], "ron", is_ron[row])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
