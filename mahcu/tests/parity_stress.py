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

import importlib
import os
import pathlib
import sys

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
from parity_scenarios import (  # noqa: E402
    CHI_ACTIONS,
    DOUBLE_RIICHI_HAND,
    DUMMY,
    FIRST_DRAW_INDEX,
    FIVE_PIN,
    HAND_A,
    HAND_B,
    HAND_BASE,
    HAND_C,
    HAND_JUNK,
    KYUUSHU,
    LAST_LIVE_INDEX,
    NUM_FACE_ACTIONS,
    NUM_PLAYERS,
    NUM_TILE_TYPES,
    OPEN_KAN,
    PASS,
    PON,
    PON_RED,
    RED_BASE,
    RED_FACE,
    RIICHI,
    RON,
    SCENARIOS,
    SELF_KAN_HI,
    SELF_KAN_LO,
    TERMINAL_TYPES,
    TSUMO,
    TSUMOGIRI,
    WALL_SIZE,
    WIND_TYPES,
    YAOCHU_SET,
    YAOCHU_TYPES,
    WallBuilder,
    craft_added_kan,
    craft_closed_kan,
    craft_double_riichi,
    craft_four_wind,
    craft_multi_ron,
    craft_nagashi,
    craft_open_kan,
    craft_scenario,
    craft_yakuman_game_end,
    draw_index,
    face_to_type,
    hand_slots,
    is_yaochu_type,
)

__all__ = [
    "CHI_ACTIONS",
    "DOUBLE_RIICHI_HAND",
    "DUMMY",
    "FIRST_DRAW_INDEX",
    "FIVE_PIN",
    "HAND_A",
    "HAND_B",
    "HAND_BASE",
    "HAND_C",
    "HAND_JUNK",
    "KYUUSHU",
    "LAST_LIVE_INDEX",
    "NUM_FACE_ACTIONS",
    "NUM_PLAYERS",
    "NUM_TILE_TYPES",
    "OPEN_KAN",
    "PASS",
    "PON",
    "PON_RED",
    "RED_BASE",
    "RED_FACE",
    "RIICHI",
    "RON",
    "SCENARIOS",
    "SELF_KAN_HI",
    "SELF_KAN_LO",
    "TERMINAL_TYPES",
    "TSUMO",
    "TSUMOGIRI",
    "WALL_SIZE",
    "WIND_TYPES",
    "YAOCHU_SET",
    "YAOCHU_TYPES",
    "WallBuilder",
    "craft_added_kan",
    "craft_closed_kan",
    "craft_double_riichi",
    "craft_four_wind",
    "craft_multi_ron",
    "craft_nagashi",
    "craft_open_kan",
    "craft_scenario",
    "craft_yakuman_game_end",
    "draw_index",
    "face_to_type",
    "hand_slots",
    "is_yaochu_type",
]

jax = pj.jax
jnp = pj.jnp
mahjax = pj.mahjax
mj_observation = pj.mj_observation
mjlogic = pj.mjlogic


def __getattr__(name: str):
    for module_name in ("_parity_stress_policies", "_parity_stress_runner"):
        module = importlib.import_module(module_name)
        if hasattr(module, name):
            return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if __name__ == "__main__":
    from _parity_stress_runner import main

    raise SystemExit(main())
