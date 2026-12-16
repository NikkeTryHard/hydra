"""Crafted wall builders and rare-branch scenarios for ``parity_stress.py``."""

from __future__ import annotations

import numpy as np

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
