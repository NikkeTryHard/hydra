from __future__ import annotations

import numpy as np
from parity_scenarios import (
    CHI_ACTIONS,
    KYUUSHU,
    NUM_FACE_ACTIONS,
    OPEN_KAN,
    PASS,
    PON,
    PON_RED,
    RIICHI,
    RON,
    SELF_KAN_HI,
    SELF_KAN_LO,
    TSUMO,
    TSUMOGIRI,
    face_to_type,
)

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
    return dict.fromkeys(COVERAGE_KEYS, 0)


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
