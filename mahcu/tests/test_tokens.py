#!/usr/bin/env python3
"""Differential test: C++ actor token wire vs the MahJax Python producer.

Runs a real MahJax 0.3.3 ``red_4p`` game and compares every decision against
``hydra3.mahjax_tokens.actor_tokens`` and
``hydra3.mahjax_actions.action_descriptors``.

The C++ encoder must be exposed by one of these optional pybind surfaces:

* ``mahcu_tokens.encode_actor_tokens(state_dict)`` and
  ``mahcu_tokens.encode_action_descriptors(state_dict)`` (plus optional
  ``encode_actor_tokens_bf16(state_dict)``); or
* ``mahcu_core.encode_actor_tokens(state_dict)`` and
  ``mahcu_core.encode_action_descriptors(state_dict)``; or
* ``mahcu_core.Game.encode_tokens()`` and
  ``mahcu_core.Game.encode_action_descriptors()`` for the lock-step fallback.

``state_dict`` has the same keys as ``Game.state()`` (see
``mahcu/src/bindings.cpp:state_dict``), which are also the MahJax field names.
Run with the project's pixi interpreter after building::

    PYTHONPATH=$HOME/tmp/mahcu-py315-build \\
    /path/to/.pixi/envs/default/bin/python mahcu/tests/test_tokens.py
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys

import numpy as np

os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR",
    str(pathlib.Path(__file__).resolve().parents[2] / ".jax-cache"),
)
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")

SIM = pathlib.Path(__file__).resolve().parents[1]
REPO = SIM.parent
sys.path.insert(0, str(SIM / "tests"))

from build_paths import ensure_importable  # noqa: E402


class EncoderUnavailable(RuntimeError):
    """No C++ token binding was importable."""


def engine_path() -> pathlib.Path:
    """The MahJax tree to compare against (same rule as parity_mahjax.py)."""
    override = os.environ.get("HYDRA3_MAHJAX")
    if override:
        return pathlib.Path(override)
    sibling = REPO.parent / "hydra3" / "vendor" / "mahjax"
    if (sibling / "mahjax" / "common" / "hand.py").is_file():
        return sibling
    return REPO / "vendor" / "mahjax"


def hydra3_python_path() -> pathlib.Path:
    override = os.environ.get("HYDRA3_PYTHON")
    if override:
        return pathlib.Path(override)
    sibling = REPO.parent / "hydra3" / "python"
    if (sibling / "hydra3" / "mahjax_tokens.py").is_file():
        return sibling
    return Path(__file__).resolve().parent


sys.path.insert(0, str(engine_path()))
sys.path.insert(0, str(hydra3_python_path()))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import mahjax  # noqa: E402
from mahjax.common import logic as mjlogic  # noqa: E402
from mahjax.common.hand import Hand  # noqa: E402
from mahjax.mahjong_4p.players import rule_based_player  # noqa: E402
from mahjax.mahjong_4p.state import EnvState  # noqa: E402

import mahjax_actions  # noqa: E402
import mahjax_tokens  # noqa: E402

TOKEN_SHAPE = (39, 48)
ACTION_SHAPE = (87, 16)

PLAYER_FIELDS = (
    "hand",
    "hand_with_red",
    "hand_ids",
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


def state_dict(state) -> dict:
    """The Game.state()-shaped dict the C++ binding is expected to accept."""
    return {
        "current_player": int(state.current_player),
        "legal_action_mask": np.asarray(state.legal_action_mask, dtype=np.uint8),
        "step_count": int(state.step_count),
        "rewards": np.asarray(state.rewards),
        "pending_rewards": np.asarray(state.pending_rewards),
        "pending_winners": np.asarray(state.pending_winners),
        "terminated": int(state.terminated),
        "truncated": int(state.truncated),
        "players": {
            name: np.asarray(getattr(state.players, name)) for name in PLAYER_FIELDS
        },
        "round_state": {
            name: np.asarray(getattr(state.round_state, name)) for name in ROUND_FIELDS
        },
    }


def tile_faces(physical_ids: np.ndarray) -> np.ndarray:
    """Physical wall ids to 37-space tile ids, as the pinned engine does."""
    ids = np.asarray(physical_ids, dtype=np.int64)
    faces = ids // 4
    for red_id, red_face in ((16, 34), (52, 35), (88, 36)):
        faces = np.where(ids == red_id, red_face, faces)
    return faces.astype(np.int8)


def prepared_round(physical_ids: np.ndarray):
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
    return deck, dora, ura, hands, can_win


def initial_state(physical_ids: np.ndarray, dealer: int):
    prepared = prepared_round(physical_ids)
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


class DirectEncoder:
    """Free functions taking the Game.state()-shaped dict."""

    def __init__(self, module) -> None:
        self.module = module

    def tokens(self, state: dict) -> np.ndarray:
        return np.asarray(self.module.encode_actor_tokens(state))

    def descriptors(self, state: dict) -> np.ndarray:
        return np.asarray(self.module.encode_action_descriptors(state))

    def tokens_bf16(self, state: dict):
        function = getattr(self.module, "encode_actor_tokens_bf16", None)
        return None if function is None else np.asarray(function(state))


class GameEncoder:
    """Game methods encoding the engine's own State."""

    def __init__(self, core, tables: pathlib.Path) -> None:
        self.core = core
        self.tables = tables
        self.context = None

    def new_game(self, ids: np.ndarray, dealer: int):
        if self.context is None:
            self.context = self.core.Context(str(self.tables))
        game = self.core.Game(self.context, 7, False)
        game.reset(ids, dealer)
        return game

    @staticmethod
    def tokens(game) -> np.ndarray:
        return np.asarray(game.encode_tokens())

    @staticmethod
    def descriptors(game) -> np.ndarray:
        return np.asarray(game.encode_action_descriptors())

    @staticmethod
    def tokens_bf16(game):
        function = getattr(game, "encode_tokens_bf16", None)
        return None if function is None else np.asarray(function())


def load_encoder(module_dir: pathlib.Path, tables: pathlib.Path):
    ensure_importable(module_dir)
    direct_modules = []
    core = None
    for module_name in ("mahcu_tokens", "mahcu_core"):
        try:
            module = __import__(module_name)
        except ImportError:
            continue
        if module_name == "mahcu_core":
            core = module
        if hasattr(module, "encode_actor_tokens") and hasattr(
            module, "encode_action_descriptors"
        ):
            direct_modules.append(module)
    if direct_modules:
        return DirectEncoder(direct_modules[0])
    if (
        core is not None
        and hasattr(core, "Game")
        and hasattr(core.Game, "encode_tokens")
        and hasattr(core.Game, "encode_action_descriptors")
    ):
        return GameEncoder(core, tables)
    raise EncoderUnavailable(
        "no token binding found; add mahcu_core.Game.encode_tokens() and "
        "mahcu_core.Game.encode_action_descriptors(), or the stateless "
        "mahcu_core.encode_actor_tokens(state: dict) / "
        "encode_action_descriptors(state: dict), or build an mahcu_tokens "
        "module with those two functions"
    )


def report_mismatch(
    label: str,
    decision: int,
    expected: np.ndarray,
    actual: np.ndarray,
    row_name: str,
) -> None:
    differences = np.argwhere(expected != actual)
    lines = [
        f"{label} mismatch at decision {decision}: {len(differences)} entries",
        f"  expected shape {expected.shape}, actual shape {actual.shape}",
    ]
    for row, column in differences[:20]:
        lines.append(
            f"  {row_name} {int(row)} column {int(column)}: "
            f"mahjax={expected[row, column]!r} cpp={actual[row, column]!r}"
        )
    if len(differences) > 20:
        lines.append(f"  ... {len(differences) - 20} more")
    raise AssertionError("\n".join(lines))


def select_action(
    state, player_fn, player_key, rng: np.random.Generator, bias_calls: bool
) -> int:
    mask = np.asarray(state.legal_action_mask)
    legal = np.flatnonzero(mask)
    if legal.size == 0:
        raise RuntimeError("legal_action_mask is empty at a live decision")
    action = int(np.asarray(player_fn(state, player_key)))
    if not 0 <= action < 87 or not mask[action]:
        action = int(rng.choice(legal))
    # The rule player calls and closed-kans sparsely.  On call-biased games,
    # prefer a legal meld/kan half the time so copy records, call positions,
    # kakan reuse and red slots are exercised within the decision budget.
    if bias_calls and rng.random() < 0.5:
        calls = [
            value
            for value in (*range(37, 71), 75, 76, 77, 78, 79, 80, 81, 82, 83)
            if mask[value]
        ]
        kans = [value for value in range(37, 71) if mask[value]]
        if kans and rng.random() < 0.5:
            action = int(rng.choice(kans))
        elif calls:
            action = int(rng.choice(calls))
    return action


def run(
    module_dir: pathlib.Path,
    tables: pathlib.Path,
    decisions_target: int = 500,
    games_cap: int = 32,
    steps_cap: int = 400,
    seed: int = 20261129,
    check_bf16: bool = True,
) -> int:
    encoder = load_encoder(module_dir, tables)
    env = mahjax.make("red_4p", round_mode="half", order_points=[0, 0, 0, 0])
    step_key = jax.random.key(0)
    step_fn = jax.jit(
        lambda state, action, prepared: env.step_with_prepared(
            state, action, step_key, prepared
        )
    )
    tokens_fn = jax.jit(mahjax_tokens.actor_tokens)
    descriptors_fn = jax.jit(mahjax_actions.action_descriptors)
    player_fn = jax.jit(rule_based_player)
    player_key = jax.random.key(seed)
    rng = np.random.default_rng(seed)

    decisions = 0
    games = 0
    bf16_checks = 0
    coverage = {"meld": 0, "riichi": 0, "kan": 0, "red": 0}

    while decisions < decisions_target and games < games_cap:
        ids = rng.permutation(136).astype(np.uint8)
        dealer = int(rng.integers(0, 4))
        mahjax_state = initial_state(ids, dealer)
        game = None
        if isinstance(encoder, GameEncoder):
            game = encoder.new_game(ids, dealer)
        # Alternate pure rule play (riichi-heavy) and call-biased play
        # (meld/kan-heavy) so a 500-decision budget covers both paths.
        bias_calls = games % 2 == 1

        for _ in range(steps_cap):
            if bool(mahjax_state.terminated) or bool(mahjax_state.truncated):
                break
            decisions += 1

            expected_tokens = np.asarray(tokens_fn(mahjax_state))
            expected_descriptors = np.asarray(descriptors_fn(mahjax_state))
            if isinstance(encoder, DirectEncoder):
                state = state_dict(mahjax_state)
                actual_tokens = encoder.tokens(state)
                actual_descriptors = encoder.descriptors(state)
            else:
                actual_tokens = encoder.tokens(game)
                actual_descriptors = encoder.descriptors(game)

            if expected_tokens.shape != TOKEN_SHAPE or actual_tokens.shape != TOKEN_SHAPE:
                raise AssertionError(
                    f"token shape at decision {decisions}: "
                    f"mahjax={expected_tokens.shape} cpp={actual_tokens.shape}"
                )
            if (
                expected_descriptors.shape != ACTION_SHAPE
                or actual_descriptors.shape != ACTION_SHAPE
            ):
                raise AssertionError(
                    f"descriptor shape at decision {decisions}: "
                    f"mahjax={expected_descriptors.shape} cpp={actual_descriptors.shape}"
                )
            if not np.array_equal(expected_tokens, actual_tokens):
                report_mismatch(
                    "token", decisions, expected_tokens, actual_tokens, "row"
                )
            if not np.array_equal(expected_descriptors, actual_descriptors):
                report_mismatch(
                    "descriptor",
                    decisions,
                    expected_descriptors,
                    actual_descriptors,
                    "action",
                )

            if check_bf16 and decisions % 97 == 0:
                if isinstance(encoder, DirectEncoder):
                    actual_bf16 = encoder.tokens_bf16(state)
                else:
                    actual_bf16 = encoder.tokens_bf16(game)
                if actual_bf16 is not None:
                    expected_bf16 = np.asarray(
                        jnp.asarray(expected_tokens).astype(jnp.bfloat16)
                    ).view(np.uint16)
                    if not np.array_equal(expected_bf16, actual_bf16):
                        report_mismatch(
                            "bf16",
                            decisions,
                            expected_bf16,
                            actual_bf16,
                            "row",
                        )
                    bf16_checks += 1

            coverage["meld"] += int(
                np.asarray(mahjax_state.players.meld_counts).sum() > 0
            )
            coverage["riichi"] += int(
                np.asarray(mahjax_state.players.riichi).any()
                or np.asarray(mahjax_state.players.riichi_declared).any()
            )
            history_action = np.asarray(mahjax_state.round_state.action_history[1])
            history_player = np.asarray(mahjax_state.round_state.action_history[0])
            coverage["kan"] += int(
                np.any(
                    (history_player >= 0)
                    & ((history_action >= 37) & (history_action < 71))
                )
            )
            coverage["red"] += int(
                np.asarray(mahjax_state.players.hand_with_red[:, 34:37]).sum() > 0
            )

            if decisions >= decisions_target:
                break

            player_key, subkey = jax.random.split(player_key)
            action = select_action(mahjax_state, player_fn, subkey, rng, bias_calls)
            next_ids = rng.permutation(136).astype(np.uint8)
            prepared = prepared_round(next_ids)
            mahjax_state = step_fn(mahjax_state, action, prepared)
            if game is not None:
                game.step(action, next_ids)

        games += 1

    if decisions < decisions_target:
        raise AssertionError(
            f"only {decisions} decisions from {games} games, "
            f"target {decisions_target}; increase --games/--steps"
        )
    print(
        f"OK: {decisions} decisions, {decisions * 1872} token entries and "
        f"{decisions * 1392} descriptor entries match"
    )
    print(f"coverage decisions: {coverage}; bf16 spot checks: {bf16_checks}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--decisions", type=int, default=500)
    parser.add_argument("--games", type=int, default=32)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--tables", default=str(SIM / "assets"))
    parser.add_argument(
        "--module", default=str(pathlib.Path.home() / "tmp/mahcu-py315-build")
    )
    parser.add_argument("--no-bf16", action="store_true")
    args = parser.parse_args(argv)
    try:
        return run(
            pathlib.Path(args.module),
            pathlib.Path(args.tables),
            decisions_target=args.decisions,
            games_cap=args.games,
            steps_cap=args.steps,
            seed=args.seed,
            check_bf16=not args.no_bf16,
        )
    except EncoderUnavailable as error:
        print(f"SKIP: {error}", file=sys.stderr)
        return 2


def test_tokens_against_mahjax() -> None:
    """pytest entry point; skipped until the binding is wired."""
    try:
        result = run(
            pathlib.Path.home() / "tmp/mahcu-py315-build",
            SIM / "assets",
        )
    except EncoderUnavailable as error:
        try:
            import pytest
        except ImportError:
            print(f"SKIP: {error}")
            return
        pytest.skip(str(error))
    assert result == 0


if __name__ == "__main__":
    raise SystemExit(main())
