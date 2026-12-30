from __future__ import annotations

import argparse
import contextlib
import os
import pathlib
import time

import numpy as np
import parity_mahjax as pj
from _parity_stress_policies import (
    COVERAGE_KEYS,
    REQUIRED_COVERAGE,
    TARGETED_COVERAGE,
    choose_action,
    new_coverage,
)
from build_paths import ensure_importable
from parity_scenarios import (
    CHI_ACTIONS,
    KYUUSHU,
    NUM_FACE_ACTIONS,
    NUM_PLAYERS,
    OPEN_KAN,
    PASS,
    PON,
    PON_RED,
    RIICHI,
    RON,
    SCENARIOS,
    SELF_KAN_HI,
    SELF_KAN_LO,
    TSUMO,
    TSUMOGIRI,
    WALL_SIZE,
    craft_double_riichi,
    craft_scenario,
    face_to_type,
    is_yaochu_type,
)

jax = pj.jax
mahjax = pj.mahjax
SIM = pathlib.Path(__file__).resolve().parents[1]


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
