"""Actor-visible MahJax wire: one 39 x 48 float32 token block per decision.

``WIRE_ID == "mahjax.red_4p.v1"`` is deliberately distinct from the native
``hydra3`` wire.  It reuses the native row geometry and tile/seat/match column
semantics, but it is fed by a MahJax 0.3.3 ``State`` and therefore cannot make
the native wire's provenance claims.  In particular, MahJax has no physical
copy ids, no canonical action ids in the actor observation, and no recorded
draw or dora-reveal events.  Nothing here treats a MahJax action-history index,
a river slot, or a meld slot as a native event ordinal.

Rows: 0..33 are tile types; 34..37 are seats relative to the actor in turn
order (0 self, 1 next, 2 opposite, 3 previous); 38 is the match token.

Tile row columns follow ``model_schema``: 0 own count including the current
draw, 1 own red held, 2 guarded own drawn face, 3 guarded own drawn red,
4 public visible copies excluding own concealed copies, 5 public visible red
copies, 6..10 one-hot revealed indicator slots 0..4, 11..46 four nine-field
copy records, and 47 reserved zero.

Copy records use the native field order: present, origin (1 own concealed,
2 own drawn, 3 public discard, 4 public meld, 5 dora indicator), owner relative
to the actor (4 table), source relative to the actor (4 absent), exposure
position, call position, red, drawn, exposing kind.  Records are sorted by the
native provenance key.  Exposing kind is the frozen ``ActionKind`` ordinal
where MahJax's action has the same meaning: 1 discard, 2 tsumogiri,
3 riichi discard, 4 chi, 5 pon, 6 daiminkan, 7 ankan, 8 kakan, 13 indicator,
and 0 for private own-copy records.  This is a semantic kind, not an event id.

Position semantics in this wire:
- A discard or call position is a 1-based index in
  ``round_state.action_history`` divided by 201.  That is the true public
  action-history order for this wire.  MahJax omits PASS and delays RONs until
  every ron answer is queued; action-history entries are therefore not the
  native event stream and not absolute arena sequence numbers.
- Own concealed copies have exposure 0.  MahJax does not record draw events in
  ``action_history``, so an own drawn copy also has exposure 0 even though its
  origin and drawn flag are set.
- A dora indicator's exposure is its reveal-slot ordinal (slot + 1) divided by
  201, because MahJax records only the revealed indicator array, not a reveal
  event.
- A called copy's exposure is the action-history position of its source river
  discard when that discard can be identified.  MahJax stores the caller only
  indirectly through the meld and leaves the called discard gray in the
  discarder's river.  When one source's identical discard and meld type are
  ambiguous, the latest matching source-local discard before the call is used.
  If no match exists the exposure is 0.
- A kakan reuses the pon's meld slot.  MahJax does not retain the old pon call
  position or per-copy provenance, so the consumed and added copies use the
  kakan call position and the called copy uses its river discard position.
  Native kakan records preserve the pre-kakan exposures.  Ankan's four copies
  all use the call position, matching native.

Guarded own draw: ``last_draw`` is round-level, so it is exposed only when the
actor is not terminated and is at a discard node or may tsumo, exactly the
``env.observe`` gate but without constructing waits or shanten.  Response and
robbing-kan windows, and terminal states, therefore never reveal a stale draw.

Visible counts exclude called-away (gray) river slots and count every meld tile
once, including own melds; a called tile is counted only in its meld.  Own
concealed copies are excluded.  Revealed indicators are included.  Visible red
uses the same rule: river reds only for unclaimed discards, meld reds inferred
from ``Meld.contains_red`` (called red, red chi, red pon, or a kan of fives),
and red indicators.  MahJax meld encoding does not retain every consumed
tile's red identity, so a meld contributes at most one red copy, on its five
face.

Seat columns 0..19 use the native meaning.  Seat 15 furiten is actor-only:
0 none, 1 any furiten while not in riichi, 2 furiten while in riichi.  Seat
16/17 are the actor's current TSUMO/RIICHI legality and are zero when inactive.
Seats 20..47 are reserved zero.  ``riichi_accepted`` (seat column 13) is zero:
MahJax accepts riichi implicitly on the next draw and records no acceptance
action.  ``last_public``, ``last_discard``, ``last_call`` and
``riichi_declared`` are public action-history positions divided by 201.

Match columns 0..15 use the native meaning: 0 present, 1 round wind / 3,
2 hand number / 16, 3 honba / 8, 4 riichi sticks / 4, 5 dealer offset / 3,
6 live wall / 70, 7 kan count / 4, 8 phase / 5, 9 actor dealer, 10 actor wind
/ 3, 11 round index / 16, 12 score spread / 100000, 13 actor score / 100000,
14 actor rank minus one / 3, 15 turn-actor offset / 3.  Columns 16..47 are
reserved zero.  MahJax stores scores in 100-point units, so scores are
multiplied by 100 before the native 100000-point normalization.  Round wind is
``round // 4``, hand number is ``round % 4 + 1``, and round index is the
0-based ``round``.  Rank ties use the native rule: one plus the number of
strictly higher scores, with no seat-wind tiebreak.  Phase is 0 inactive,
1 actor's own decision (draw or post-call discard), 2 discard response, and
3 kan response; 4 and 5 are not produced.

Only actor-visible or public state is read: the actor's hand and red flags, the
actor's legal mask for the draw gate and can-flags, public rivers, melds,
indicators, riichi/ippatsu/meld/kan flags, action history, wall counters, score,
round fields, and the guarded round-level draw.  This function never reads the
deck, opponent concealed hands, opponent waits/yaku, ``pending_winners`` or
``pending_rewards``, and never calls ``env.observe``.
"""

from __future__ import annotations

import _mahjax_tokens_helpers as _helpers
from _mahjax_tokens_helpers import (
    MAHJAX_WIRE_VERSION,
    TOKEN_SHAPE,
    WIRE_ID,
)
from _mahjax_tokens_wire import actor_tokens

__all__ = ["MAHJAX_WIRE_VERSION", "TOKEN_SHAPE", "WIRE_ID", "actor_tokens"]


def __getattr__(name: str):
    return getattr(_helpers, name)
