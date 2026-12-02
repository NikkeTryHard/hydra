#!/usr/bin/env python3
"""Differential parity harness: C++ core vs the vendored MahJax engine.

Both engines receive the same injected wall for the first round and for every
subsequent round transition, so any difference in legal actions, observations,
state transitions or scoring is attributable to the rules, not to RNG.

Run with the project's pixi interpreter after building the module::

    PYTHONPATH=$HOME/tmp/mahcu-py315-build \\
    /path/to/.pixi/envs/default/bin/python mahcu/tests/parity_mahjax.py
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys

import numpy as np

os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(pathlib.Path(__file__).resolve().parents[2] / ".jax-cache"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")

SIM = pathlib.Path(__file__).resolve().parents[1]
REPO = SIM.parent


def engine_path() -> pathlib.Path:
    """The MahJax tree to compare against.

    Hydra3 may carry uncommitted vendored-engine work in the main checkout;
    point HYDRA3_MAHJAX at it so parity tests the engine that actually trains.
    """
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

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import mahjax  # noqa: E402
from mahjax.common import logic as mjlogic  # noqa: E402
from mahjax.common.hand import Hand  # noqa: E402
from mahjax.common.tile import Tile  # noqa: E402
from mahjax.mahjong_4p import observation as mj_observation  # noqa: E402
from mahjax.mahjong_4p.state import EnvState  # noqa: E402

PLAYER_FIELDS = (
    "hand",
    "hand_with_red",
    "legal_action_mask",
    "can_win",
    "has_yaku",
    "fan",
    "fu",
    "melds",
    "meld_counts",
    "river",
    "discard_counts",
    "riichi",
    "riichi_declared",
    "double_riichi",
    "ippatsu",
    "furiten_by_discard",
    "furiten_by_pass",
    "is_hand_concealed",
    "pon",
    "has_won",
    "n_kan",
    "has_nagashi_mangan",
)

ROUND_FIELDS = (
    "action_history",
    "round_step",
    "history_overflow",
    "round",
    "round_limit",
    "terminated_round",
    "honba",
    "kyotaku",
    "init_wind",
    "seat_wind",
    "dealer",
    "order_points",
    "score",
    "deck",
    "next_deck_ix",
    "last_deck_ix",
    "draw_next",
    "last_draw",
    "last_player",
    "dora_indicators",
    "ura_dora_indicators",
    "is_abortive_draw_normal",
    "dummy_count",
    "is_haitei",
    "target",
    "n_kan_doras",
    "kan_declared",
    "can_after_kan",
    "can_robbing_kan",
)

ENV_FIELDS = (
    "current_player",
    "legal_action_mask",
    "step_count",
    "rewards",
    "pending_rewards",
    "pending_winners",
    "terminated",
    "truncated",
)

OBS_FIELDS = (
    "hand",
    "is_red",
    "last_draw",
    "shanten_count",
    "discard_shanten",
    "can_win",
    "discard_can_win",
    "furiten",
    "is_discard_node",
    "melds",
    "action_history",
    "scores",
    "round",
    "round_limit",
    "honba",
    "kyotaku",
    "prevalent_wind",
    "seat_wind",
    "dora_indicators",
    "ippatsu",
    "riichi",
    "is_hand_concealed",
    "wall_remaining",
    "tiles_seen",
    "target",
    "last_player",
)


def tile_faces(physical_ids: np.ndarray) -> np.ndarray:
    """Physical wall ids to red-aware faces, matching Tile.from_tile_id_to_tile."""
    ids = np.asarray(physical_ids, dtype=np.int64)
    faces = ids // 4
    for red_id, red_face in ((16, 34), (52, 35), (88, 36)):
        faces = np.where(ids == red_id, red_face, faces)
    return faces.astype(np.int8)


def prepared_from_ids(physical_ids: np.ndarray):
    deck = jnp.asarray(tile_faces(physical_ids), dtype=jnp.int8)
    dora = jnp.full((5,), -1, dtype=jnp.int8).at[0].set(deck[9])
    ura = jnp.full((5,), -1, dtype=jnp.int8).at[0].set(deck[8])
    hands = jnp.zeros((4, 37), dtype=jnp.int8)
    deal = deck[-52:].reshape(4, 13)
    for player in range(4):
        hands = hands.at[player].add(
            jnp.zeros((37,), dtype=jnp.int8).at[deal[player]].add(1)
        )
    can_win = jax.vmap(Hand.can_win_all)(hands)
    return (deck, dora, ura, hands, can_win)


def initial_state(physical_ids: np.ndarray, dealer: int):
    prepared = prepared_from_ids(physical_ids)
    state = mjlogic._make_state(
        EnvState,
        current_player=jnp.int8(dealer),
        dealer=jnp.int8(dealer),
        init_wind=((jnp.arange(4) - dealer) % 4).astype(jnp.int8),
        seat_wind=((jnp.arange(4) - dealer) % 4).astype(jnp.int8),
        round_limit=jnp.int8(7),
        order_points=jnp.zeros((4,), dtype=jnp.int32),
    )
    return mjlogic._init_for_next_round_from_prepared(state, prepared)


def as_array(value) -> np.ndarray:
    return np.asarray(value)


def fail(step: int, label: str, expected, actual) -> None:
    expected_array = as_array(expected)
    actual_array = as_array(actual)
    print(f"MISMATCH step {step} {label}")
    print("  jax  dtype", expected_array.dtype, "shape", expected_array.shape)
    print("  cpp  dtype", actual_array.dtype, "shape", actual_array.shape)
    if expected_array.shape == actual_array.shape:
        flat_expected = expected_array.reshape(-1)
        flat_actual = actual_array.reshape(-1)
        differences = np.flatnonzero(flat_expected != flat_actual)
        print(f"  differing entries: {differences.size}/{differences.size + np.count_nonzero(flat_expected == flat_actual)}")
        for index in differences[:12]:
            print(f"  index {index}: jax={flat_expected[index]!r} cpp={flat_actual[index]!r}")
    else:
        print("  expected", expected_array)
        print("  actual  ", actual_array)
    raise SystemExit(1)


def compare_state(step: int, mj, cpp) -> None:
    for field in ENV_FIELDS:
        expected = getattr(mj, field)
        actual = cpp[field]
        if not np.array_equal(as_array(expected), as_array(actual)):
            fail(step, f"env.{field}", expected, actual)
    for field in PLAYER_FIELDS:
        expected = getattr(mj.players, field)
        actual = cpp["players"][field]
        if not np.array_equal(as_array(expected), as_array(actual)):
            fail(step, f"players.{field}", expected, actual)
    for field in ROUND_FIELDS:
        expected = getattr(mj.round_state, field)
        actual = cpp["round_state"][field]
        if not np.array_equal(as_array(expected), as_array(actual)):
            fail(step, f"round_state.{field}", expected, actual)


def compare_observation(step: int, mj, cpp) -> None:
    expected = mj_observation._observe_dict(mj)
    for field in OBS_FIELDS:
        left = expected[field]
        right = cpp[field]
        if not np.array_equal(as_array(left), as_array(right)):
            fail(step, f"obs.{field}", left, right)


def choose_action(mask: np.ndarray, rng: np.random.Generator) -> int:
    legal = np.flatnonzero(mask)
    if legal.size == 0:
        raise RuntimeError("no legal action")
    # Bias toward decisive actions so calls, kans and wins are exercised;
    # otherwise random play mostly discards.
    for action in (74, 73, 72, 77, 75, 76, 78, 79, 80, 81, 82, 83):
        if mask[action] and rng.random() < 0.5:
            return action
    return int(rng.choice(legal))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=4)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261123)
    parser.add_argument("--tables", default=str(SIM / "assets"))
    parser.add_argument("--module", default=str(pathlib.Path.home() / "tmp/mahcu-py315-build"))
    args = parser.parse_args()

    ensure_importable(args.module)
    import mahcu_core as core  # noqa: F811

    env = mahjax.make("red_4p", round_mode="half", order_points=[0, 0, 0, 0])
    step_key = jax.random.key(0)
    step_fn = jax.jit(
        lambda state, action, prepared: env.step_with_prepared(
            state, action, step_key, prepared
        )
    )
    context = core.Context(args.tables)
    wall_rng = np.random.default_rng(args.seed)
    action_rng = np.random.default_rng(args.seed + 1)

    for game in range(args.games):
        ids = wall_rng.permutation(136).astype(np.uint8)
        dealer = int(wall_rng.integers(0, 4))
        mj = initial_state(ids, dealer)
        cpp = core.Game(context, 7, False)
        cpp.reset(ids, dealer)
        for step in range(args.steps):
            compare_state(step, mj, cpp.state())
            compare_observation(step, mj, cpp.observe())
            mask = np.asarray(mj.legal_action_mask)
            action = choose_action(mask, action_rng)
            next_ids = wall_rng.permutation(136).astype(np.uint8)
            mj = step_fn(mj, action, prepared_from_ids(next_ids))
            cpp.step(int(action), next_ids)
            if bool(mj.terminated) or bool(mj.truncated):
                compare_state(step + 1, mj, cpp.state())
                print(f"game {game}: terminated after {step + 1} steps")
                break
        else:
            print(f"game {game}: reached step limit")
        if bool(mj.terminated) or bool(mj.truncated):
            continue
    print("OK: states and observations match")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
