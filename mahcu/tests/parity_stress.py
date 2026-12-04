#!/usr/bin/env python3
"""Differential stress test: C++ core vs MahJax over rare rule paths.

``parity_mahjax.py`` walks opening traces with random actions. This harness
keeps the same differential comparison -- state field by field, observation
field by field, first-diff reporting from the pinned encoder -- but drives the
decision points toward the branches that a random opening trace almost never
reaches:

  calls (pon / chi / open kan), closed and added kans, riichi (ordinary,
  double, and kan during riichi), ron windows (single, double and triple ron),
  tsumo, exhaustive draws with tenpai payments, nagashi mangan, special
  abortive draws, honba and kyotaku carry-over, round transitions, and a
  hanchan played through to game end and final scores.

Two mechanisms force the branches deterministically:

* an adaptive policy that, whenever a still-uncovered action class is legal,
  takes it, and otherwise samples classes with a seeded RNG;
* a small set of crafted walls (dealt through the same ``prepared_from_ids``
  injection the opening-trace harness uses) that make one closed kan, one
  open kan, one added kan, a four-wind draw, a double ron, a triple ron, or a
  nagashi mangan reachable on the first round of a game.

Every wall, random or crafted, is injected into both engines identically, so a
difference is a rule difference, not an RNG difference.

Run with the project's pixi interpreter after building the module::

    PYTHONPATH=$HOME/tmp/mahcu-py315-build \\
    XLA_PYTHON_CLIENT_PREALLOCATE=false \\
    /path/to/.pixi/envs/default/bin/python mahcu/tests/parity_stress.py

Exit status is 0 only when every compared state and observation agrees and
every required coverage counter fired.  A mismatch abandons the divergent game
(its first-diff report names the game, step, field, last action and seed), but
the harness continues through the remaining games so one run reports every
mismatch and the coverage reached; it then exits 1.  The crafted scenarios are
first-round only: the long ``hanchan`` game keeps playing passive rounds to a
natural game end and final scores, and a yakuman opening covers the early
game-end path.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import pathlib
import sys
import time

import numpy as np

os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR", str(pathlib.Path(__file__).resolve().parents[2] / ".jax-cache")
)
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")

HERE = pathlib.Path(__file__).resolve().parent
SIM = HERE.parent

# Import the pinned harness for its field lists, prepared-asset construction,
# comparison and first-diff reporter.  Do not rebuild MahJax states here.
sys.path.insert(0, str(HERE))
import parity_mahjax as pj  # noqa: E402
from build_paths import ensure_importable  # noqa: E402

jax = pj.jax
jnp = pj.jnp
mahjax = pj.mahjax
mj_observation = pj.mj_observation
mjlogic = pj.mjlogic

# ---------------------------------------------------------------------------
# Wire constants (mahjax.common.action.Action)

TSUMOGIRI = 71
RIICHI = 72
TSUMO = 73
RON = 74
PON = 75
PON_RED = 76
OPEN_KAN = 77
CHI_ACTIONS = (78, 79, 80, 81, 82, 83)
PASS = 84
KYUUSHU = 85
DUMMY = 86
SELF_KAN_LO = 37
SELF_KAN_HI = 71
NUM_FACE_ACTIONS = 37
NUM_TILE_TYPES = 34
NUM_PLAYERS = 4
WALL_SIZE = 136
FIRST_DRAW_INDEX = 83
LAST_LIVE_INDEX = 14
HAND_BASE = 84  # deck[84:136] is dealt, 13 tiles per player

RED_FACE = {4: 34, 13: 35, 22: 36}
RED_BASE = {34: 4, 35: 13, 36: 22}
WIND_TYPES = (27, 28, 29, 30)
YAOCHU_TYPES = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)
TERMINAL_TYPES = (0, 8, 9, 17, 18, 26)
YAOCHU_SET = frozenset(YAOCHU_TYPES)

FIVE_PIN = 13  # 5p, the shared wait in the double/triple ron walls


def face_to_type(face: int) -> int:
    face = int(face)
    if face < 34:
        return face
    return RED_BASE[face]


def is_yaochu_type(tile_type: int) -> bool:
    return int(tile_type) in YAOCHU_SET


# ---------------------------------------------------------------------------
# Mismatch context: parity_mahjax.fail prints the field, dtype/shape and the
# first differing indices; wrap it so a failure also names the game, seed,
# decision and scenario needed to reproduce it.

_CONTEXT = {"game": -1, "seed": -1, "step": -1, "scenario": "-", "action": -1}
_ORIGINAL_FAIL = pj.fail


class StressMismatch(Exception):
    """Raised after the pinned first-diff reporter has printed a mismatch."""

    def __init__(self, summary: str):
        super().__init__(summary)
        self.summary = summary


def _fail_with_context(step: int, label: str, expected, actual) -> None:
    summary = (
        f"game={_CONTEXT['game']} step={step} field={label} "
        f"scenario={_CONTEXT['scenario']} last_action={_CONTEXT['action']} "
        f"seed={_CONTEXT['seed']}"
    )
    print(
        f"MISMATCH game={_CONTEXT['game']} master_seed={_CONTEXT['seed']} "
        f"scenario={_CONTEXT['scenario']} step={step} "
        f"last_action={_CONTEXT['action']}"
    )
    print(
        f"REPRO: --seed {_CONTEXT['seed']} --only-game {_CONTEXT['game']} "
        "(same --steps as this run)"
    )
    if os.environ.get("PARITY_STRESS_DUMP") and "pre" in _CONTEXT:
        pre = _CONTEXT["pre"]
        print("  current_player", pre["current_player"])
        print("  hand_with_red\n", np.asarray(pre["players"]["hand_with_red"]))
        print("  melds\n", np.asarray(pre["players"]["melds"]))
        print("  riichi", np.asarray(pre["players"]["riichi"]))
        print("  can_win\n", np.asarray(pre["players"]["can_win"]))
        print("  has_yaku\n", np.asarray(pre["players"]["has_yaku"]))
        print("  fan\n", np.asarray(pre["players"]["fan"]))
        print("  fu\n", np.asarray(pre["players"]["fu"]))
        print("  dora", np.asarray(pre["round_state"]["dora_indicators"]))
        print("  ura", np.asarray(pre["round_state"]["ura_dora_indicators"]))
        print("  last_draw", pre["round_state"]["last_draw"])
        print("  next_deck_ix", pre["round_state"]["next_deck_ix"])
        deck = np.asarray(pre["round_state"]["deck"])
        next_ix = int(pre["round_state"]["next_deck_ix"])
        print("  next_tile", int(deck[next_ix]) if 0 <= next_ix < len(deck) else None)
        print("  lookahead_tile", _CONTEXT.get("lookahead_tile"))
        print("  round", pre["round_state"]["round"], "dealer", pre["round_state"]["dealer"])
        print("  seat_wind", np.asarray(pre["round_state"]["seat_wind"]))
        print("  init_wind", np.asarray(pre["round_state"]["init_wind"]))
        print("  riichi_declared", np.asarray(pre["players"]["riichi_declared"]))
        print("  double_riichi", np.asarray(pre["players"]["double_riichi"]))
        print("  ippatsu", np.asarray(pre["players"]["ippatsu"]))
        print("  is_hand_concealed", np.asarray(pre["players"]["is_hand_concealed"]))
        print("  meld_counts", np.asarray(pre["players"]["meld_counts"]))
        print("  pon\n", np.asarray(pre["players"]["pon"]))
        print("  is_haitei", pre["round_state"]["is_haitei"])
        print("  kan_declared", pre["round_state"]["kan_declared"])
        print("  can_after_kan", pre["round_state"]["can_after_kan"])
        print("  n_kan_doras", pre["round_state"]["n_kan_doras"])
        print("  last_deck_ix", pre["round_state"]["last_deck_ix"])
        print("  last_player", pre["round_state"]["last_player"])
        print("  target", pre["round_state"]["target"])
        print("  n_kan", np.asarray(pre["players"]["n_kan"]))
    # The pinned reporter prints the field, dtypes/shapes and first differing
    # indices, then raises SystemExit(1).  Swallow that here so this harness can
    # abandon only the divergent game and keep covering the remaining games.
    with contextlib.suppress(SystemExit):
        _ORIGINAL_FAIL(step, label, expected, actual)
    raise StressMismatch(summary)


pj.fail = _fail_with_context


# ---------------------------------------------------------------------------
# Coverage bookkeeping


COVERAGE_KEYS = (
    "decisions",
    "discards",
    "tsumogiri",
    "passes",
    "riichi",
    "double_riichi",
    "pon",
    "chi",
    "open_kan",
    "closed_kan",
    "added_kan",
    "kan_in_riichi",
    "ron",
    "tsumo",
    "ron_window_second",
    "chankan",
    "rinshan",
    "haitei",
    "houtei",
    "exhaustive_draws",
    "abortive_draws",
    "nagashi_mangan",
    "tenpai_payments",
    "double_ron",
    "triple_ron",
    "rounds_completed",
    "round_transitions",
    "game_ends",
    "winning_rounds",
    "kyotaku_seen",
    "kyotaku_paid",
    "honba_seen",
)

# Categories the run must exercise.  The crafted walls make the rare action
# classes deterministic; wins/draws/transitions/game ends come from the normal
# rounds that follow them.
REQUIRED_COVERAGE = (
    "decisions",
    "riichi",
    "pon",
    "chi",
    "open_kan",
    "closed_kan",
    "added_kan",
    "ron",
    "tsumo",
    "exhaustive_draws",
    "abortive_draws",
    "round_transitions",
    "game_ends",
)

# Extra paths this harness targets; reported (and required once exercised).
TARGETED_COVERAGE = (
    "double_riichi",
    "kan_in_riichi",
    "double_ron",
    "triple_ron",
    "nagashi_mangan",
    "tenpai_payments",
    "kyotaku_seen",
    "honba_seen",
)


def new_coverage() -> dict[str, int]:
    return {key: 0 for key in COVERAGE_KEYS}


# ---------------------------------------------------------------------------
# Crafted walls


class WallBuilder:
    """Assign physical tile ids to wall slots, preserving MahJax's red fives.

    ``pools`` starts as the 136 physical ids grouped by the face they encode:
    the three black copies of a five and its red copy live in different pools,
    so a hand asking for a five can take either.  Slots left unassigned are
    filled from whatever remains, and the result is still a permutation.
    """

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.pools: dict[int, list[int]] = {}
        for tile_type in range(NUM_TILE_TYPES):
            base = 4 * tile_type
            if tile_type in RED_FACE:
                self.pools[tile_type] = [base + 1, base + 2, base + 3]
                self.pools[RED_FACE[tile_type]] = [base]
            else:
                self.pools[tile_type] = [base, base + 1, base + 2, base + 3]
        for ids in self.pools.values():
            self.rng.shuffle(ids)
        self.slots: list[int | None] = [None] * WALL_SIZE

    def _faces_for(self, tile_type: int) -> list[int]:
        faces = [tile_type]
        red = RED_FACE.get(tile_type)
        if red is not None:
            faces.append(red)
        return [face for face in faces if self.pools[face]]

    def take_base(self, tile_type: int) -> int:
        faces = self._faces_for(tile_type)
        if not faces:
            raise RuntimeError(f"no physical copies left for tile type {tile_type}")
        face = faces[int(self.rng.integers(0, len(faces)))]
        return self.pools[face].pop()

    def take_yaochu(self) -> int:
        faces = [face for face in YAOCHU_SET if self.pools[face]]
        if not faces:
            raise RuntimeError("no yaochu copies left")
        face = faces[int(self.rng.integers(0, len(faces)))]
        return self.pools[face].pop()

    def take_terminal(self) -> int:
        faces = [face for face in TERMINAL_TYPES if self.pools[face]]
        if not faces:
            return self.take_yaochu()
        face = faces[int(self.rng.integers(0, len(faces)))]
        return self.pools[face].pop()

    def take_any(self) -> int:
        faces = [face for face, ids in self.pools.items() if ids]
        if not faces:
            raise RuntimeError("wall exhausted")
        face = faces[int(self.rng.integers(0, len(faces)))]
        return self.pools[face].pop()

    def assign(self, index: int, physical_id: int) -> None:
        if not 0 <= index < WALL_SIZE:
            raise IndexError(index)
        if self.slots[index] is not None:
            raise RuntimeError(f"slot {index} already assigned")
        self.slots[index] = int(physical_id)

    def assign_any(self, index: int) -> None:
        self.assign(index, self.take_any())

    def wall(self) -> np.ndarray:
        remaining = [physical_id for ids in self.pools.values() for physical_id in ids]
        empty = [index for index, value in enumerate(self.slots) if value is None]
        if len(remaining) != len(empty):
            raise RuntimeError("wall builder lost track of tiles")
        self.rng.shuffle(remaining)
        for index, physical_id in zip(empty, remaining):
            self.slots[index] = int(physical_id)
        return np.asarray(self.slots, dtype=np.uint8)


def hand_slots(player: int) -> list[int]:
    start = HAND_BASE + 13 * player
    return list(range(start, start + 13))


def draw_index(player: int, dealer: int, ordinal: int) -> int | None:
    """Wall index of ``player``'s ``ordinal``-th live draw (0-based), if any."""
    offset = (player - dealer) % NUM_PLAYERS
    index = FIRST_DRAW_INDEX - offset - 4 * ordinal
    return index if index >= LAST_LIVE_INDEX else None


# 13-tile hands waiting on 5p, each with tanyao when the second 5p arrives:
#   A = 234m 345m 456m 678m + 5p
#   B = 234p 678p 234s 678s + 5p
#   C = 678m 345s 456s 234p + 5p
# Across A, B, C and the dealer's 5p the four copies are used exactly.
HAND_A = (1, 2, 3, 2, 3, 4, 3, 4, 5, 5, 6, 7, FIVE_PIN)
HAND_B = (10, 11, 12, 14, 15, 16, 19, 20, 21, 23, 24, 25, FIVE_PIN)
HAND_C = (5, 6, 7, 20, 21, 22, 21, 22, 23, 10, 11, 12, FIVE_PIN)
# 111m 234m 567m 789m + 5p: waits only on 5p, and a fourth 1m can be kanned
# without changing that wait.
DOUBLE_RIICHI_HAND = (0, 0, 0, 1, 2, 3, 4, 5, 6, 6, 7, 8, FIVE_PIN)
# A deliberately non-tenpai hand with no 5p: four terminal pairs plus five
# single honours.  It cannot be waiting on 5p.
HAND_JUNK = (0, 0, 8, 8, 9, 9, 17, 17, 27, 28, 29, 30, 31)


def craft_four_wind(rng: np.random.Generator, dealer: int, wind_type: int):
    builder = WallBuilder(rng)
    # Reserve all four copies before any filler can take one: each player needs
    # exactly one to discard on their first turn.
    reserved = [builder.take_base(wind_type) for _ in range(NUM_PLAYERS)]
    for player in range(NUM_PLAYERS):
        builder.assign(hand_slots(player)[0], reserved[player])
    for player in range(NUM_PLAYERS):
        for index in hand_slots(player)[1:]:
            builder.assign_any(index)
    builder.assign_any(FIRST_DRAW_INDEX)
    return builder.wall(), {"kind": "four_wind", "wind": wind_type, "dealer": dealer}


def craft_multi_ron(rng: np.random.Generator, dealer: int, triple: bool):
    builder = WallBuilder(rng)
    non_dealers = [(dealer + offset) % NUM_PLAYERS for offset in (1, 2, 3)]
    patterns = [HAND_A, HAND_B, HAND_C] if triple else [HAND_A, HAND_B, HAND_JUNK]
    # A, B (and C for triple) each hold one 5p; the dealer holds the tile they
    # discard.  Reserve the fives first, then fill the rest of each hand.
    five_ids = [builder.take_base(FIVE_PIN) for _ in range(4 if triple else 3)]
    for pattern_index, (player, pattern) in enumerate(zip(non_dealers, patterns)):
        slots = hand_slots(player)
        for index, tile_type in zip(slots, pattern):
            if tile_type == FIVE_PIN:
                builder.assign(index, five_ids[pattern_index])
            else:
                builder.assign(index, builder.take_base(tile_type))
    dealer_slots = hand_slots(dealer)
    builder.assign(dealer_slots[0], five_ids[-1])
    for index in dealer_slots[1:]:
        builder.assign_any(index)
    builder.assign_any(FIRST_DRAW_INDEX)
    return builder.wall(), {
        "kind": "triple_ron" if triple else "double_ron",
        "dealer": dealer,
        "wait": FIVE_PIN,
    }


def craft_nagashi(rng: np.random.Generator, dealer: int, target: int):
    builder = WallBuilder(rng)
    # Reserve a terminal for each player's first discard before filling any
    # hand, so the four-wind draw cannot pre-empt the nagashi.
    reserved_terminals = [builder.take_terminal() for _ in range(NUM_PLAYERS)]
    target_slots = hand_slots(target)
    builder.assign(target_slots[0], reserved_terminals[0])
    other_players = [player for player in range(NUM_PLAYERS) if player != target]
    for offset, player in enumerate(other_players):
        builder.assign(hand_slots(player)[0], reserved_terminals[offset + 1])
    # The target starts with 13 yaochu and draws only yaochu; every discard of
    # theirs is therefore a terminal or honour.
    for index in target_slots[1:]:
        builder.assign(index, builder.take_yaochu())
    for ordinal in range(18):
        index = draw_index(target, dealer, ordinal)
        if index is not None:
            builder.assign(index, builder.take_yaochu())
    for player in other_players:
        for index in hand_slots(player)[1:]:
            builder.assign_any(index)
    if builder.slots[FIRST_DRAW_INDEX] is None:
        builder.assign_any(FIRST_DRAW_INDEX)
    return builder.wall(), {"kind": "nagashi", "dealer": dealer, "target": target}


def craft_closed_kan(rng: np.random.Generator, dealer: int, kan_type: int):
    builder = WallBuilder(rng)
    slots = hand_slots(dealer)
    for index in slots[:4]:
        builder.assign(index, builder.take_base(kan_type))
    for index in slots[4:]:
        builder.assign_any(index)
    builder.assign_any(FIRST_DRAW_INDEX)
    return builder.wall(), {
        "kind": "closed_kan",
        "dealer": dealer,
        "kan_type": kan_type,
        "kan_player": dealer,
    }


def craft_open_kan(rng: np.random.Generator, dealer: int, kan_type: int):
    builder = WallBuilder(rng)
    kan_player = (dealer + 1) % NUM_PLAYERS
    # Three copies in the caller's hand, the fourth in the dealer's, all
    # reserved before either hand is padded.
    reserved = [builder.take_base(kan_type) for _ in range(NUM_PLAYERS)]
    slots = hand_slots(kan_player)
    for index, physical_id in zip(slots[:3], reserved[:3]):
        builder.assign(index, physical_id)
    dealer_slots = hand_slots(dealer)
    builder.assign(dealer_slots[0], reserved[3])
    for index in slots[3:]:
        builder.assign_any(index)
    for index in dealer_slots[1:]:
        builder.assign_any(index)
    for player in range(NUM_PLAYERS):
        if player in (dealer, kan_player):
            continue
        for index in hand_slots(player):
            builder.assign_any(index)
    builder.assign_any(FIRST_DRAW_INDEX)
    return builder.wall(), {
        "kind": "open_kan",
        "dealer": dealer,
        "kan_type": kan_type,
        "kan_player": kan_player,
    }


def craft_added_kan(rng: np.random.Generator, dealer: int, kan_type: int):
    builder = WallBuilder(rng)
    left = (dealer + 1) % NUM_PLAYERS
    # Dealer holds two copies, the left player the third, and the dealer's
    # second draw the fourth.  Reserve all four before any hand is padded.
    reserved = [builder.take_base(kan_type) for _ in range(NUM_PLAYERS)]
    dealer_slots = hand_slots(dealer)
    builder.assign(dealer_slots[0], reserved[0])
    builder.assign(dealer_slots[1], reserved[1])
    left_slots = hand_slots(left)
    builder.assign(left_slots[0], reserved[2])
    # The left player draws 82 first and discards the kan tile; the dealer pons,
    # then the left player draws again at 81, then the other two at 80/79, so
    # the dealer's next draw (the fourth copy) is at 78.
    builder.assign(FIRST_DRAW_INDEX - 5, reserved[3])
    for index in dealer_slots[2:]:
        builder.assign_any(index)
    for index in left_slots[1:]:
        builder.assign_any(index)
    for player in range(NUM_PLAYERS):
        if player in (dealer, left):
            continue
        for index in hand_slots(player):
            builder.assign_any(index)
    builder.assign_any(FIRST_DRAW_INDEX)
    builder.assign_any(FIRST_DRAW_INDEX - 1)  # left's first draw
    return builder.wall(), {
        "kind": "added_kan",
        "dealer": dealer,
        "left": left,
        "kan_type": kan_type,
    }


def craft_double_riichi(rng: np.random.Generator, dealer: int, extra_type: int = 17):
    """Dealer declares riichi on the opening discard, then kans during riichi.

    The 13-tile hand is 111m 234m 567m 789m + 5p, waiting only on 5p.  The first
    draw is an unrelated 9p (discarded to tenpai); the next turn's draw is the
    fourth 1m, and kanning it leaves 234m 567m 789m + 5p, the same 5p wait, so
    the closed kan is legal after riichi.  Accepting the riichi at the next
    uninterrupted draw also sets double_riichi.
    """
    builder = WallBuilder(rng)
    man_ones = [builder.take_base(0) for _ in range(4)]
    five = builder.take_base(FIVE_PIN)
    extra = builder.take_base(extra_type)
    at_hand_one = 0
    slots = hand_slots(dealer)
    for index, tile_type in zip(slots, DOUBLE_RIICHI_HAND):
        if tile_type == 0:
            builder.assign(index, man_ones[at_hand_one])
            at_hand_one += 1
        elif tile_type == FIVE_PIN:
            builder.assign(index, five)
        else:
            builder.assign(index, builder.take_base(tile_type))
    builder.assign(FIRST_DRAW_INDEX, extra)
    builder.assign(FIRST_DRAW_INDEX - 4, man_ones[3])  # dealer's next draw
    for player in range(NUM_PLAYERS):
        if player == dealer:
            continue
        for index in hand_slots(player):
            builder.assign_any(index)
    return builder.wall(), {
        "kind": "double_riichi",
        "dealer": dealer,
        "extra": extra_type,
        "kan_type": 0,
    }


def craft_yakuman_game_end(rng: np.random.Generator, dealer: int):
    """Dealer tenhou on a suuankou tanki: a double yakuman, paid by every non-dealer.

    The dealer starts with four concealed triplets 111m 222m 333m 444m and
    draws the second 5p for the pair.  Every non-dealer goes negative in one
    round, so the hanchan ends immediately and the final-score path is
    exercised.
    """
    builder = WallBuilder(rng)
    five_ids = [builder.take_base(FIVE_PIN) for _ in range(2)]
    pattern = (0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, FIVE_PIN)
    slots = hand_slots(dealer)
    for index, tile_type in zip(slots, pattern):
        builder.assign(
            index, five_ids[0] if tile_type == FIVE_PIN else builder.take_base(tile_type)
        )
    builder.assign(FIRST_DRAW_INDEX, five_ids[1])
    for player in range(NUM_PLAYERS):
        if player == dealer:
            continue
        for index in hand_slots(player):
            builder.assign_any(index)
    return builder.wall(), {"kind": "yakuman_game_end", "dealer": dealer}


SCENARIOS = (
    "closed_kan",
    "open_kan",
    "added_kan",
    "four_wind",
    "double_ron",
    "triple_ron",
    "nagashi",
    "yakuman_game_end",
    "hanchan",
)


def craft_scenario(kind: str, rng: np.random.Generator, dealer: int):
    if kind == "closed_kan":
        return craft_closed_kan(rng, dealer, 0)  # 1m
    if kind == "open_kan":
        return craft_open_kan(rng, dealer, 27)  # East, no chi
    if kind == "added_kan":
        return craft_added_kan(rng, dealer, 30)  # North, no chi
    if kind == "four_wind":
        return craft_four_wind(rng, dealer, WIND_TYPES[int(rng.integers(0, len(WIND_TYPES)))])
    if kind == "double_ron":
        return craft_multi_ron(rng, dealer, triple=False)
    if kind == "triple_ron":
        return craft_multi_ron(rng, dealer, triple=True)
    if kind == "nagashi":
        return craft_nagashi(rng, dealer, (dealer + 1) % NUM_PLAYERS)
    if kind == "yakuman_game_end":
        return craft_yakuman_game_end(rng, dealer)
    raise ValueError(kind)


# ---------------------------------------------------------------------------
# Policies


def _legal_actions(mask: np.ndarray) -> list[int]:
    return [int(action) for action in np.flatnonzero(mask)]


def _discard_actions(mask: np.ndarray) -> list[int]:
    return [
        action
        for action in _legal_actions(mask)
        if action < NUM_FACE_ACTIONS or action == TSUMOGIRI
    ]


def _self_kan_actions(mask: np.ndarray) -> list[int]:
    return [action for action in _legal_actions(mask) if SELF_KAN_LO <= action < SELF_KAN_HI]


def _pick_discard(
    actions: list[int],
    obs: dict,
    rng: np.random.Generator,
    greedy_probability: float,
) -> int:
    if not actions:
        raise RuntimeError("no discard action")
    if rng.random() >= greedy_probability or not bool(obs["is_discard_node"]):
        return int(rng.choice(actions))
    shanten = np.asarray(obs["discard_shanten"])
    last_draw = int(obs["last_draw"])
    scores = []
    for action in actions:
        if action == TSUMOGIRI:
            face = last_draw
        else:
            face = action
        if face < 0:
            scores.append(99)
            continue
        scores.append(int(shanten[face_to_type(face)].min()))
    best = min(scores)
    best_actions = [action for action, score in zip(actions, scores) if score == best]
    return int(rng.choice(best_actions))


def _weighted_choice(
    rng: np.random.Generator,
    entries: list[tuple[str, list[int], float]],
) -> int | None:
    entries = [
        (name, actions, weight) for name, actions, weight in entries if actions and weight > 0
    ]
    if not entries:
        return None
    total = sum(weight for _, _, weight in entries)
    sample = rng.random() * total
    for _, actions, weight in entries:
        sample -= weight
        if sample <= 0:
            return int(rng.choice(actions))
    return int(rng.choice(entries[-1][1]))


def _only_special_abort(mask: np.ndarray) -> bool:
    return bool(mask[KYUUSHU]) and all(action == KYUUSHU for action in _legal_actions(mask))


def generic_action(
    pre: dict,
    mask: np.ndarray,
    obs: dict,
    rng: np.random.Generator,
    coverage: dict[str, int],
    passive: bool,
) -> int:
    """Choose one legal action, forcing still-unseen classes when offered."""
    legal = _legal_actions(mask)
    if not legal:
        raise RuntimeError("no legal action")
    if _only_special_abort(mask):
        return KYUUSHU

    current = int(pre["current_player"])
    players = pre["players"]

    if bool(mask[RON]):
        pending = int(np.asarray(pre["pending_winners"]).sum())
        if passive and pending == 0 and coverage["ron"] > 0:
            return PASS
        # Aggressive rounds (and any multi-ron window) take every ron; winners
        # are the branch under test, and winning rounds reach game end sooner.
        return RON

    if bool(mask[TSUMO]) and (coverage["tsumo"] == 0 or not passive):
        return TSUMO

    discards = _discard_actions(mask)
    riichi = [RIICHI] if bool(mask[RIICHI]) else []
    pon = [action for action in (PON, PON_RED) if bool(mask[action])]
    chi = [action for action in CHI_ACTIONS if bool(mask[action])]
    open_kan = [OPEN_KAN] if bool(mask[OPEN_KAN]) else []
    self_kans = _self_kan_actions(mask)
    added_kan = [action for action in self_kans if int(players["pon"][current][action - 37]) != 0]
    closed_kan = [action for action in self_kans if action not in added_kan]
    passes = [PASS] if bool(mask[PASS]) else []
    kyuushu = [KYUUSHU] if bool(mask[KYUUSHU]) else []

    classes: dict[str, list[int]] = {
        "riichi": riichi,
        "pon": pon,
        "chi": chi,
        "open_kan": open_kan,
        "closed_kan": closed_kan,
        "added_kan": added_kan,
    }

    # Cover a class the moment it becomes legal.  Open/added/closed kan and
    # pon come before chi only when they are all still unseen; any order would
    # eventually reach them because each is retried at every decision.
    for name in ("added_kan", "open_kan", "closed_kan", "pon", "chi", "riichi"):
        if coverage[name] == 0 and classes[name]:
            return int(rng.choice(classes[name]))

    if kyuushu and not discards:
        # Nine terminals offered beside nothing else (a special-abort mask was
        # handled above): declare it.
        return KYUUSHU

    if discards:
        entries = [
            ("discard", discards, 0.72),
            ("riichi", riichi, 0.14),
            ("closed_kan", closed_kan, 0.04),
            ("added_kan", added_kan, 0.04),
            ("open_kan", open_kan, 0.03),
            ("pon", pon, 0.02),
            ("chi", chi, 0.01),
        ]
        pick = _weighted_choice(rng, entries)
        if pick is not None:
            if pick in discards:
                return _pick_discard(discards, obs, rng, 0.82)
            return pick

    entries = [
        ("pon", pon, 0.24),
        ("chi", chi, 0.20),
        ("open_kan", open_kan, 0.12),
        ("pass", passes, 0.44),
    ]
    pick = _weighted_choice(rng, entries)
    if pick is not None:
        return pick

    if added_kan or closed_kan:
        return int(rng.choice(added_kan or closed_kan))
    if riichi:
        return RIICHI
    if kyuushu:
        return KYUUSHU
    return int(rng.choice(legal))


def scenario_action(
    pre: dict,
    mask: np.ndarray,
    obs: dict,
    rng: np.random.Generator,
    coverage: dict[str, int],
    scenario: dict,
) -> int | None:
    """A forced action for the crafted first round, or None to fall through."""
    kind = scenario["kind"]
    current = int(pre["current_player"])
    players = pre["players"]
    round_state = pre["round_state"]

    if _only_special_abort(mask):
        return KYUUSHU

    if kind == "yakuman_game_end":
        if bool(mask[TSUMO]):
            scenario["done"] = True
            return TSUMO
        return None

    if kind == "double_riichi":
        if bool(mask[RIICHI]) and not bool(players["riichi_declared"][current]):
            return RIICHI
        if bool(mask[PASS]):
            return PASS
        if bool(players["riichi_declared"][current]) and not bool(players["riichi"][current]):
            extra = scenario["extra"]
            if bool(mask[extra]):
                return extra
        return None

    if kind == "four_wind":
        if bool(mask[PASS]):
            return PASS
        wind = scenario["wind"]
        discarded = scenario.setdefault("discarded", set())
        if current not in discarded and bool(mask[wind]):
            discarded.add(current)
            return wind
        discards = _discard_actions(mask)
        if discards:
            non_wind = [
                action
                for action in discards
                if not (
                    27 <= face_to_type(action if action != TSUMOGIRI else obs["last_draw"]) <= 30
                )
            ]
            return _pick_discard(non_wind or discards, obs, rng, 0.9)
        return None

    if kind == "nagashi":
        if bool(mask[PASS]):
            return PASS
        if _legal_actions(mask) == [KYUUSHU]:
            return KYUUSHU
        discards = _discard_actions(mask)
        if not discards:
            return None
        if int(players["discard_counts"][current]) == 0:
            non_wind = [
                action
                for action in discards
                if not (
                    27
                    <= face_to_type(action if action != TSUMOGIRI else round_state["last_draw"])
                    <= 30
                )
            ]
            if non_wind:
                return _pick_discard(non_wind, obs, rng, 0.9)
        return _pick_discard(discards, obs, rng, 0.9)

    if kind in ("double_ron", "triple_ron"):
        if bool(mask[RON]):
            return RON
        if bool(mask[PASS]):
            return PASS
        discards = _discard_actions(mask)
        if discards:
            wait = scenario["wait"]
            if current == scenario["dealer"] and int(players["discard_counts"][current]) == 0:
                matching = [
                    action
                    for action in discards
                    if action != TSUMOGIRI and face_to_type(action) == wait
                ]
                if matching:
                    return matching[0]
            return _pick_discard(discards, obs, rng, 0.8)
        return None

    if kind == "closed_kan":
        action = SELF_KAN_LO + scenario["kan_type"]
        if bool(mask[action]):
            scenario["done"] = True
            return action
        return None

    if kind == "open_kan":
        if current == scenario["kan_player"] and bool(mask[OPEN_KAN]):
            scenario["done"] = True
            return OPEN_KAN
        if bool(mask[RON]):
            return PASS
        if bool(mask[PASS]):
            return PASS
        if current == scenario["dealer"] and int(players["discard_counts"][current]) == 0:
            discards = _discard_actions(mask)
            if discards:
                matching = [
                    action
                    for action in discards
                    if action != TSUMOGIRI and face_to_type(action) == scenario["kan_type"]
                ]
                return (matching or discards)[0]
        return None

    if kind == "added_kan":
        kan_action = SELF_KAN_LO + scenario["kan_type"]
        if bool(mask[kan_action]):
            scenario["done"] = True
            return kan_action
        dealer = scenario["dealer"]
        if current == dealer and bool(mask[PON]):
            return PON
        if bool(mask[RON]):
            return PASS
        if bool(mask[PASS]):
            return PASS
        discards = _discard_actions(mask)
        if not discards:
            return None
        if current == scenario["left"] and int(players["discard_counts"][current]) == 0:
            matching = [
                action
                for action in discards
                if action != TSUMOGIRI and face_to_type(action) == scenario["kan_type"]
            ]
            if matching:
                return matching[0]
        if current == dealer:
            non_kan = [
                action
                for action in discards
                if action == TSUMOGIRI or face_to_type(action) != scenario["kan_type"]
            ]
            return _pick_discard(non_kan or discards, obs, rng, 0.8)
        return None

    return None


def choose_action(
    pre: dict,
    mask: np.ndarray,
    obs: dict,
    rng: np.random.Generator,
    coverage: dict[str, int],
    scenario: dict | None,
    passive: bool,
) -> int:
    if scenario is not None and not scenario.get("done", False):
        forced = scenario_action(pre, mask, obs, rng, coverage, scenario)
        if forced is not None:
            return int(forced)
    return generic_action(pre, mask, obs, rng, coverage, passive)


# ---------------------------------------------------------------------------
# Coverage recording


def note_action(action: int, pre: dict, post: dict, coverage: dict[str, int]) -> None:
    current = int(pre["current_player"])
    players = pre["players"]
    round_state = pre["round_state"]
    coverage["decisions"] += 1

    if action < NUM_FACE_ACTIONS:
        coverage["discards"] += 1
    elif action == TSUMOGIRI:
        coverage["tsumogiri"] += 1
    elif SELF_KAN_LO <= action < SELF_KAN_HI:
        tile_type = action - SELF_KAN_LO
        if int(players["pon"][current][tile_type]) != 0:
            coverage["added_kan"] += 1
        else:
            coverage["closed_kan"] += 1
        if bool(players["riichi"][current]):
            coverage["kan_in_riichi"] += 1
    elif action == RIICHI:
        coverage["riichi"] += 1
    elif action == TSUMO:
        coverage["tsumo"] += 1
        if bool(round_state["can_after_kan"]):
            coverage["rinshan"] += 1
        if bool(round_state["is_haitei"]):
            coverage["haitei"] += 1
    elif action == RON:
        coverage["ron"] += 1
        if int(np.asarray(pre["pending_winners"]).sum()) >= 1:
            coverage["ron_window_second"] += 1
        if int(np.asarray(pre["pending_winners"]).sum()) >= 2:
            coverage["triple_ron"] += 1
        if bool(round_state["kan_declared"]):
            coverage["chankan"] += 1
    elif action in (PON, PON_RED):
        coverage["pon"] += 1
    elif action == OPEN_KAN:
        coverage["open_kan"] += 1
    elif action in CHI_ACTIONS:
        coverage["chi"] += 1
    elif action == PASS:
        coverage["passes"] += 1

    if (action < NUM_FACE_ACTIONS or action == TSUMOGIRI) and bool(round_state["is_haitei"]):
        coverage["houtei"] += 1

    if bool(np.asarray(post["players"]["double_riichi"]).any()) and not bool(
        np.asarray(players["double_riichi"]).any()
    ):
        coverage["double_riichi"] += 1


def note_transition(pre: dict, post: dict, action: int, coverage: dict[str, int]) -> bool:
    """Record a round end / game end.  Returns True when a new round started."""
    pre_key = (
        int(pre["round_state"]["round"]),
        int(pre["round_state"]["dealer"]),
        int(pre["round_state"]["honba"]),
    )
    post_key = (
        int(post["round_state"]["round"]),
        int(post["round_state"]["dealer"]),
        int(post["round_state"]["honba"]),
    )
    terminated = bool(post["terminated"])
    if not terminated and pre_key == post_key:
        return False

    coverage["rounds_completed"] += 1
    pending = int(np.asarray(pre["pending_winners"]).sum())
    has_won = bool(np.asarray(pre["players"]["has_won"]).any())
    win_settled = has_won or pending > 0 or action in (TSUMO, RON)

    if action == KYUUSHU:
        coverage["abortive_draws"] += 1
    elif win_settled:
        if action == RON:
            winners = pending + 1
        elif action == TSUMO:
            winners = 1
        else:
            winners = pending
        if winners == 2:
            coverage["double_ron"] += 1
        elif winners >= 3:
            coverage["triple_ron"] += 1
        coverage["winning_rounds"] += 1
        if int(pre["round_state"]["kyotaku"]) > 0:
            coverage["kyotaku_paid"] += 1
    else:
        coverage["exhaustive_draws"] += 1
        flags = np.asarray(pre["players"]["has_nagashi_mangan"]).astype(bool).copy()
        if action < NUM_FACE_ACTIONS or action == TSUMOGIRI:
            face = int(pre["round_state"]["last_draw"]) if action == TSUMOGIRI else action
            if not is_yaochu_type(face_to_type(face)):
                flags[int(pre["current_player"])] = False
        if flags.any():
            coverage["nagashi_mangan"] += 1
        else:
            rewards = np.asarray(post["rewards"])
            if (rewards > 0).any() and (rewards < 0).any():
                coverage["tenpai_payments"] += 1

    if terminated:
        coverage["game_ends"] += 1
        return False

    coverage["round_transitions"] += 1
    if int(post["round_state"]["honba"]) > 0:
        coverage["honba_seen"] += 1
    return True


# ---------------------------------------------------------------------------
# Main


def per_game_rngs(master_seed: int, game: int):
    sequence = np.random.SeedSequence([master_seed, game])
    wall_sequence, action_sequence = sequence.spawn(2)
    return np.random.default_rng(wall_sequence), np.random.default_rng(action_sequence)


def print_coverage(coverage: dict[str, int]) -> None:
    print("coverage:")
    width = max(len(key) for key in coverage)
    for key in COVERAGE_KEYS:
        print(f"  {key:<{width}} {coverage[key]}")


def run_game(game: int, args, core, context, step_fn, coverage: dict[str, int]) -> dict:
    wall_rng, action_rng = per_game_rngs(args.seed, game)
    dealer = int(wall_rng.integers(0, NUM_PLAYERS))
    kind = SCENARIOS[game % len(SCENARIOS)]
    force_passive = kind == "hanchan"
    if kind == "hanchan":
        ids, scenario = craft_double_riichi(wall_rng, dealer)
        scenario["discarded"] = set()
    elif kind is None:
        ids = wall_rng.permutation(WALL_SIZE).astype(np.uint8)
        scenario = None
    else:
        ids, scenario = craft_scenario(kind, wall_rng, dealer)
        scenario["discarded"] = set()

    budget = args.hanchan_steps if force_passive else args.steps
    # Policy forcing uses a per-game view so `--only-game N` replays game N
    # exactly; the global coverage passed in is only the report accumulator.
    policy_coverage = new_coverage()
    if force_passive:
        policy_coverage["ron"] = 1
        policy_coverage["tsumo"] = 1

    _CONTEXT.update(game=game, seed=args.seed, scenario=kind or "normal", step=-1, action=-1)

    mj = pj.initial_state(ids, dealer)
    cpp = core.Game(context, 7, False)
    cpp.reset(ids, dealer)
    pre = cpp.state()
    pre_obs = cpp.observe()
    last_action = -1
    round_serial = 0
    passive = force_passive
    steps_done = 0
    terminated = False

    for step in range(budget):
        _CONTEXT.update(step=step, action=last_action, pre=pre)
        pj.compare_state(step, mj, pre)
        pj.compare_observation(step, mj, pre_obs)
        if bool(mj.terminated) or bool(mj.truncated):
            terminated = True
            steps_done = step
            break

        mask = np.asarray(pre["legal_action_mask"], dtype=bool)
        action = choose_action(pre, mask, pre_obs, action_rng, policy_coverage, scenario, passive)
        if not bool(mask[action]):
            raise RuntimeError(f"policy chose illegal action {action} at game {game} step {step}")
        last_action = action

        # The fan cache written by this action judges the tile the next draw
        # will bring: deck[next_deck_ix] before the advance draws it.
        action_deck = np.asarray(pre["round_state"]["deck"])
        action_next_ix = int(pre["round_state"]["next_deck_ix"])
        _CONTEXT["lookahead_tile"] = (
            int(action_deck[action_next_ix]) if 0 <= action_next_ix < len(action_deck) else None
        )

        next_ids = wall_rng.permutation(WALL_SIZE).astype(np.uint8)
        mj = step_fn(mj, action, pj.prepared_from_ids(next_ids))
        cpp.step(action, next_ids)
        post = cpp.state()
        note_action(action, pre, post, coverage)
        note_action(action, pre, post, policy_coverage)
        started_round = note_transition(pre, post, action, coverage)
        if int(post["round_state"]["kyotaku"]) > 0 and int(pre["round_state"]["kyotaku"]) == 0:
            coverage["kyotaku_seen"] += 1
        game_ended = bool(post["terminated"])
        pre = post
        pre_obs = cpp.observe()
        steps_done = step + 1

        if started_round:
            round_serial += 1
            passive = force_passive or (round_serial % 3 == 2)
            scenario = None  # every crafted wall is a first-round scenario

        if game_ended:
            terminated = True
            _CONTEXT.update(step=steps_done, action=last_action)
            pj.compare_state(steps_done, mj, pre)
            pj.compare_observation(steps_done, mj, pre_obs)
            break

    else:
        # Step limit: compare the very last state once.
        _CONTEXT.update(step=budget, action=last_action)
        pj.compare_state(budget, mj, pre)
        pj.compare_observation(budget, mj, pre_obs)

    return {
        "game": game,
        "kind": kind,
        "terminated": terminated,
        "steps": steps_done,
        "budget": budget,
        "scores": np.asarray(pre["round_state"]["score"]).tolist(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=9)
    parser.add_argument("--steps", type=int, default=400, help="decisions per scenario game")
    parser.add_argument(
        "--hanchan-steps", type=int, default=1100, help="decisions for the long hanchan game"
    )
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--tables", default=str(SIM / "assets"))
    parser.add_argument("--module", default=str(pathlib.Path.home() / "tmp/mahcu-py315-build"))
    parser.add_argument("--only-game", type=int, default=-1, help="run one game index (repro)")
    args = parser.parse_args()

    ensure_importable(args.module)
    import mahcu_core as core

    env = mahjax.make("red_4p", round_mode="half", order_points=[0, 0, 0, 0])
    step_key = jax.random.key(0)
    step_fn = jax.jit(
        lambda state, action, prepared: env.step_with_prepared(state, action, step_key, prepared)
    )
    context = core.Context(args.tables)
    coverage = new_coverage()
    mismatches: list[str] = []

    game_indices = range(args.games) if args.only_game < 0 else [args.only_game]
    started = time.perf_counter()
    for game in game_indices:
        try:
            result = run_game(game, args, core, context, step_fn, coverage)
        except StressMismatch as mismatch:
            mismatches.append(mismatch.summary)
            print(f"game {game}: aborted on mismatch; continuing with the next game")
            continue
        kind = result["kind"] or "normal"
        if result["terminated"]:
            print(
                f"game {game}: scenario={kind} terminated "
                f"after {result['steps']} decisions; final score={result['scores']}"
            )
        else:
            print(
                f"game {game}: scenario={kind} step limit "
                f"({result['budget']} decisions), not terminated"
            )

    elapsed = time.perf_counter() - started
    print_coverage(coverage)
    missing = [key for key in REQUIRED_COVERAGE if coverage[key] == 0]
    targeted_missing = [key for key in TARGETED_COVERAGE if coverage[key] == 0]
    if missing:
        print("COVERAGE FAILURE: never occurred: " + ", ".join(missing))
    if targeted_missing:
        print("targeted paths not reached: " + ", ".join(targeted_missing))
    if mismatches:
        print(f"MISMATCHES ({len(mismatches)}); each printed with a repro above:")
        for summary in mismatches:
            print(f"  {summary}")
        print(f"runtime: {elapsed:.1f}s")
        return 1
    if missing:
        print(f"runtime: {elapsed:.1f}s")
        return 1
    print(f"OK: states and observations match over {coverage['decisions']} decisions")
    print(f"runtime: {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
