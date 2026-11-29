# Actor token wire: `mahjax.red_4p.v1`

Status: the C++ implementation lives in `sim/include/h3sim/token_wire.hpp`
(`h3sim::encode_actor_tokens`, `h3sim::encode_action_descriptors`, and the
bf16 variants).  It is a literal port of the Python producer, not the Rust
native encoder.  This note is the contract for both and records every place the
two producers differ.

Sources:

| role | file |
| --- | --- |
| authoritative token producer | `python/hydra3/mahjax_tokens.py` |
| authoritative descriptor producer | `python/hydra3/mahjax_actions.py` |
| geometry and column ids | `python/hydra3/model_schema.py` |
| token consumer | `python/hydra3/model_encoder.py:242-271` |
| descriptor consumer | `python/hydra3/model_action.py:48-91` |
| native cross-check (different wire) | `native/src/features.rs`, `native/src/features/*.rs` |
| simulator state | `sim/include/h3sim/state.hpp`, `action.hpp`, `meld.hpp`, `river.hpp` |

Wire id and version: `WIRE_ID = "mahjax.red_4p.v1"`,
`MAHJAX_WIRE_VERSION = 1` (`mahjax_tokens.py:110-112`); action wire version 1 and
87 actions (`mahjax_actions.py:64-65`).  The C++ header exposes
`h3sim::kTokenWireVersion` and `h3sim::kActionWireVersion`.

Dtypes:

* tokens: one `float32[39, 48]` block per decision, row-major; the host bf16
  variant stores the same values as `uint16` bit patterns (round-to-nearest-even),
  and the nvcc build can write `__nv_bfloat16` directly.
* descriptors: one `int32[87, 16]` block per decision, row-major.  Illegal rows
  are entirely `-1`; no bf16 descriptor variant exists because the consumer
  converts every field to `long` (`model_action.py:49-50`).

Every element of both outputs is written; unused record slots and reserved
columns are zero, and illegal descriptor rows are `-1`.  The Python producer
does the same with `jnp.zeros`/`jnp.full(..., -1)` (`mahjax_tokens.py:649-773`,
`mahjax_actions.py:366-379`).

---

## 1. Rows

| rows | meaning |
| --- | --- |
| `0..33` | tile faces in MahJax 34-space order: 0-8 man, 9-17 pin, 18-26 sou, 27-30 winds E,S,W,N, 31-34 dragons white,green,red (`model_schema.py:5-11`) |
| `34..37` | seats relative to the actor in turn order: 0 self, 1 next, 2 opposite, 3 previous.  Row `34 + relative`, absolute seat `(actor + relative) % 4` (`mahjax_tokens.py:672-676`) |
| `38` | match token (`model_schema.py:13-15`) |

The row identities are also the positional embeddings consumed by
`TokenEncoder.roles` (`model_encoder.py:211-240,242-251`).  Red fives do **not**
get a separate row: MahJax's 34-count `players.hand` folds them into faces
4/13/22, and the red copy is a flag on the tile row.

---

## 2. Tile row columns (rows `0..33`)

Column ids: `OWN_COUNT=0`, `OWN_RED=1`, `DRAWN_FACE=2`, `DRAWN_RED=3`,
`VISIBLE_COUNT=4`, `VISIBLE_RED=5`, indicators `6..10`, copy records
`11..46`, reserved 47 (`model_schema.py:20-32`).

| col | value |
| --- | --- |
| 0 | `players.hand[actor][face]` as float, raw 0..4.  MahJax's 34-count includes red copies and the current draw.  No clamp is applied here (`mahjax_tokens.py:300,650-656`). |
| 1 | 1 iff `face` is a five and `players.hand_with_red[actor][34 + face/9] > 0` (`mahjax_tokens.py:301-306`).  This is red presence, not a count. |
| 2 | 1 iff the guarded draw exists and `to_tile_type(last_draw) == face` (`mahjax_tokens.py:308-314,650-656`). |
| 3 | 1 iff col 2 is 1 and `last_draw >= 34` (`mahjax_tokens.py:314,650-656`). |
| 4 | number of public visible copies of `face`: unclaimed river entries, all meld tiles, revealed indicators.  Own concealed and called-away river entries are excluded (`mahjax_tokens.py:335-346,534-611`; docstring 17-23). |
| 5 | number of those public copies that are red (`mahjax_tokens.py:335-346,585-611`). |
| 6..10 | one-hot revealed indicator slots 0..4: 1 iff `dora_indicators[s] >= 0` and `to_tile_type(dora_indicators[s]) == face` (`mahjax_tokens.py:523-532,650-656`).  Multiple slots can be 1 on the same face. |
| 11..46 | four copy records of nine fields, in slot order (`mahjax_tokens.py:626-647`). |
| 47 | reserved, always 0 (`model_schema.py:31-32`; `mahjax_tokens.py:661-668`). |

`to_tile_type` maps 34/35/36 to 4/13/22 and leaves every other value unchanged
(`mahjax_tokens.py:156-162`).  `to_red` is the inverse on 4/13/22
(`mahjax_tokens.py:165-171`).

### 2.1 Guarded own draw

```
active          = not (terminated or truncated)
is_discard_node = active and (any legal action in 0..36 or legal 71)
holds_draw      = active and (is_discard_node or legal 73)
drawn_present   = holds_draw and 0 <= last_draw < 37
drawn_face      = drawn_present ? to_tile_type(last_draw) : -1
drawn_red       = drawn_present and last_draw >= 34
```

(`mahjax_tokens.py:307-314`; action ids `mahjax_actions.py:79-89`.)

This gate is why a stale round-level `last_draw` is never shown during a
discard-response, kan-response or terminal window.  MahJax also resets
`last_draw` to -1 when a discard is applied (`vendor/mahjax/mahjax/common/logic.py:760`),
so there is no stale draw after a call either.

### 2.2 Own copy records

For each face with `h = min(players.hand[actor][face], 4)`, slots 0..h-1 are
present.  Their fields are (`mahjax_tokens.py:317-333,626-640`):

| field | value |
| --- | --- |
| present | 1 |
| origin | 2 for the drawn copy, otherwise 1 |
| owner | 0 (relative self) |
| source | 4 (absent) |
| exposure | 0 |
| call | 0 |
| red | see below |
| drawn | 1 only for the drawn copy |
| kind | 0 (private/own) |

The drawn copy is slot `h - 1` iff the face is the drawn face.  Red placement is
inferred from the 34-count and the red count, not from copy identity:

```
is_drawn_face       = drawn_present and drawn_face == face
has_concealed_red   = own_red and (is_drawn_face ? (not drawn_red and h >= 2) : h >= 1)
concealed_red_slot  = is_drawn_face ? h - 2 : h - 1
red = (drawn_slot and own_red and drawn_red)
      or (has_concealed_red and slot == concealed_red_slot)
```

(`mahjax_tokens.py:326-333`.)  In words: a red five is assumed to be the last
concealed copy; if the same face was drawn black, the concealed red is
second-to-last and the drawn black copy is last.  If the drawn copy is red, only
the drawn slot is red.  A face with no red count has no red flags.

### 2.3 Public copy records

Only the first `4 - own_count` public copies of a face are emitted, because the
four record slots are filled as own copies first, then the sorted public list
(`mahjax_tokens.py:614-647`).  `visible_count`/`visible_red` still count every
present public candidate, not just the emitted four.

Public candidates, in index order (`mahjax_tokens.py:534-597`):

1. 96 discards: seat 0..3, river slot 0..23.
2. 64 meld tiles: seat 0..3, meld slot 0..3, tile slot 0..3.
3. 5 indicators: slot 0..4.

Present rules:

* discard: river entry `!= 0xFFFF` and the called-away (`0x80`) bit clear
  (`mahjax_tokens.py:336-345,535-548`).
* meld: non-empty word, tile slot `<` meld count, and computed face in 0..33
  (`mahjax_tokens.py:404-426,546-552`).
* indicator: `dora_indicators[slot] >= 0` and computed face in 0..33
  (`mahjax_tokens.py:523-532,593-597`).

The sort key is the lexicographic tuple

```
(exposure_raw, call_raw, origin, owner_abs, source_abs, kind, drawn, red,
 candidate_index)
```

which is the expanded form of the chained integer key
`(((exposure*202 + call)*6 + origin)*5 + owner)*5 + source)*14 + kind)*2 + drawn)*2 + red`
with the candidate index as the final tie-break (`mahjax_tokens.py:601-611,
173-257`).  Ascending.  Own records are not part of this sort; they occupy the
leading slots unconditionally.

Public record fields (`mahjax_tokens.py:535-597,614-647`):

| field | discard | meld | indicator |
| --- | --- | --- | --- |
| origin | 3 | 4 | 5 |
| owner_abs | discarding seat | meld owner seat | 4 (table) |
| source_abs | 4 | called copy: `(owner + src) % 4`; other copies: 4 | 4 |
| exposure | `discard_position[seat][slot]` | called copy: matched source discard position, else 0; other copies: call position | `slot + 1` |
| call | 0 | call position for every copy | 0 |
| red | river tile id `>= 34` | at most one per meld, see below | indicator id `>= 34` |
| drawn | river tsumogiri bit | called copy: source discard's tsumogiri bit; other copies 0 | 0 |
| kind | 3 riichi, 2 tsumogiri, 1 discard (riichi wins over tsumogiri) | 4 chi, 5 pon, 6 open kan, 7 ankan, 8 kakan, 0 otherwise | 13 |

Owner and source are converted to relative seats with `(seat - actor) mod 4`,
and 4 means absent (`mahjax_tokens.py:148-154,618-624`).  Exposure and call are
emitted as `raw / 201` when raw `> 0`, else 0 (`mahjax_tokens.py:634-635`).
`raw` is a one-based index in `round_state.action_history`; it is **not** a
river slot, an event ordinal or an arena sequence.

### 2.4 History positions

The producer scans `round_state.action_history[0]` (player) and `[1]` (action)
for all 200 steps; the third channel is not read.  `history_one = step + 1`
(`mahjax_tokens.py:347-365`).

* Every valid discard entry (action 0..36) advances that player's local
  discard ordinal.  `_event_positions(..., 24)` maps ordinal `s` to the history
  index; entries beyond 24 are dropped (`mahjax_tokens.py:264-274,364`).
* Every valid creation entry (chi 78..83, pon 75/76, open kan 77, self kan
  37..70) advances that player's local meld ordinal, except that a self-kan
  whose player/action matches a kakan meld word is excluded.  `_event_positions(
  ..., 4)` maps the meld slot ordinal to the history index
  (`mahjax_tokens.py:428-450`).
* A kakan's `call_raw` is the latest matching history index for that
  player/action, if any; otherwise the pon creation position
  (`mahjax_tokens.py:438-460`).
* For a called copy, the producer searches the source seat's river for a gray
  entry whose tile id equals the meld's target tile (red target included) and
  whose meld-type bits equal chi index 3/4/5, pon 1, or open kan 2.  It requires
  `position > 0` and `position < call_raw` when a call exists, and takes the
  maximum such position.  No match means exposure 0 (`mahjax_tokens.py:462-500`).
  This is a heuristic: MahJax stores the caller and meld family in the gray
  river entry but not the copy identity.

### 2.5 Meld words

`u16` layout in both MahJax and the simulator (`sim/include/h3sim/meld.hpp:1-18`,
`vendor/mahjax/mahjax/common/meld.py:60-95`): bits 0..6 action, bits 7..12
target tile type, bits 13..14 source distance, bit 15 target is red.  Empty is
`0xFFFF`.  The producer decodes (`mahjax_tokens.py:366-421`):

```
action = word & 0x7f
target = (word >> 7) & 0x3f
src    = (word >> 13) & 0x3
target_red = (word >> 15) & 1

chi       = 78 <= action <= 83
pon       = action in {75,76}
open_kan  = action == 77
self_kan  = 37 <= action < 71
ankan     = self_kan and src == 0
kakan     = self_kan and src != 0
kan       = open_kan or self_kan
count     = 3 for chi/pon, 4 for a kan, 0 otherwise
kind      = 4 chi, 5 pon, 6 open kan, 7 ankan, 8 kakan, else 0
chi_index = 0 for 78/79, 1 for 80/81, 2 for 82/83
low       = target - chi_index
face[t]   = chi ? low + t : target
```

Tile slots are present when `t < count` and `face[t]` is in 0..33.  The called
slot is `t == chi_index` for chi and `t == 0` for pon/open kan/kakan; ankan has
no called slot (`mahjax_tokens.py:417-426`).  `target_tile` for matching the
source river is `target_red ? to_red(target) : target`
(`mahjax_tokens.py:426`).

Red meld tile (`mahjax_tokens.py:502-521`):

```
contains_red = target_red or action == 76 or action in {79,81,83}
               or (kan and target is a five)
red_face     = chi ? low + 1 : target
for each present tile slot t:
  red_slot = chi      ? face[t] == red_face
           : ankan    ? t == 0
           : target_red ? t == 0
           : t == 1
  red[t]   = contains_red and red_slot
```

Consequences to reproduce exactly:

* only one red flag per meld can be set, even if the real meld contains a red
  called tile and another red five in a different slot;
* a chi with a red action marks the **middle** tile (`low + 1`), which for
  `CHI_M_RED` is the called tile but for `CHI_R_RED` can be a black tile; the
  hand red is actually `low` in that case.  This is a producer quirk, not a
  claim about physical copies;
* ankan puts the red flag on tile slot 0; a black-target pon/open kan/kakan
  puts it on slot 1; a red-target pon/kakan/kan puts it on slot 0.

---

## 3. Seat rows (rows `34..37`)

Columns 0..19 are the native meanings, 20..47 are zero
(`mahjax_tokens.py:668-735`; native docs `native/src/features.rs:48-72`).

| col | value |
| --- | --- |
| 0 | 1 |
| 1 | `relative / 3` |
| 2 | `round_state.seat_wind[absolute] / 3` |
| 3 | 1 iff `dealer == absolute` |
| 4 | `score[absolute] * 100 / 100000`, i.e. score in 100-point units times `1e-3` (see §5) |
| 5 | `(rank[absolute] - 1) / 3`; rank = 1 + number of strictly higher scores, no wind tie-break (`mahjax_tokens.py:259-262`) |
| 6 | riichi state: `players.riichi` -> 2, else `players.riichi_declared` -> 1, else 0; divided by 2 |
| 7 | `players.ippatsu[absolute]` |
| 8 | `players.meld_counts[absolute] / 4`, raw count, not clamped |
| 9 | latest valid action-history position by this seat / 201 |
| 10 | latest discard history position by this seat / 201 |
| 11 | latest call/kan history position by this seat / 201 |
| 12 | latest riichi-declaration history position by this seat / 201 |
| 13 | **always 0** (`riichi_accepted` is not representable; `mahjax_tokens.py:722`) |
| 14 | 1 iff `current_player == absolute` (always 1 on relative 0) |
| 15 | actor-only furiten: `(furiten_by_discard or furiten_by_pass) ? (riichi ? 2 : 1) : 0`, divided by 3; zero on other seats |
| 16 | actor-only `active and legal[73]` (`TSUMO`) |
| 17 | actor-only `active and legal[72]` (`RIICHI`) |
| 18 | `(dealer - absolute) mod 4 / 3` |
| 19 | `(seat_wind[absolute] - round_wind) mod 4 / 3` |
| 20..47 | 0 |

`last_public` is the latest history entry for the seat whose action is any valid
action, including riichi, pass-less calls and kan entries; it is not limited to
discards (`mahjax_tokens.py:677-704`).  Direct calls to `position(raw)` emit 0
when `raw == 0` and `raw / 201` otherwise (`mahjax_tokens.py:697-700`).

---

## 4. Match row (row `38`)

Columns 0..15 (`mahjax_tokens.py:736-771`), 16..47 zero:

| col | value |
| --- | --- |
| 0 | 1 |
| 1 | `round_wind = round // 4`, divided by 3 |
| 2 | `(round % 4 + 1) / 16` |
| 3 | `honba / 8` |
| 4 | `kyotaku / 4` |
| 5 | `(dealer - actor) mod 4 / 3` |
| 6 | `max(next_deck_ix - last_deck_ix + 1, 0) / 70` |
| 7 | `sum(players.n_kan) / 4` |
| 8 | phase: 0 terminated/truncated; 1 actor draw or post-call discard (`is_discard_node or legal[73]`); 3 `kan_declared`; 2 otherwise; divided by 5 |
| 9 | 1 iff `dealer == actor` |
| 10 | `seat_wind[actor] / 3` |
| 11 | `round / 16` |
| 12 | `(max(score) - min(score)) * 100 / 100000` |
| 13 | `score[actor] * 100 / 100000` |
| 14 | `(rank[actor] - 1) / 3` |
| 15 | `(current_player - actor) mod 4 / 3`; always 0 because actor is current_player |

Phase values 4 and 5 are not produced by this wire (`mahjax_tokens.py:736-745`).
The score arithmetic is in 100-point units and is folded exactly as described
in §5.

---

## 5. Normalization and float lowering

All token values are `float32`.  The producer uses these scales:

| value | producer | C++ |
| --- | --- | --- |
| history position | `raw / 201`, raw = one-based history index, 0 means absent | `raw * (1.0f/201.0f)` |
| score (hundreds) | `score * 100.0 / 100000.0` | `score * (100.0f * (1.0f/100000.0f))` |
| `/3` fields | `x / 3.0` | `x * (1.0f/3.0f)` |
| `/4`, `/8`, `/16`, `/2` | exact binary scales | multiply by the exact reciprocal |
| `/5` phase | `x / 5.0` | `x * (1.0f/5.0f)` |
| `/70` live wall | `x / 70.0` | `x * (1.0f/70.0f)` |

Why the reciprocal forms: under `jax.jit`, XLA lowers `x / constant` to
multiplication by the round-to-nearest `float32` reciprocal.  For example,
`69/70` becomes `69 * 0.014285714...f` = `0x3f7c57c6`, not the correctly rounded
division result `0x3f7c57c5`.  The score expression is additionally reassociated
into `score * (100 * (1/100000))`, whose folded constant is `0x3a83126e`
(`0.0009999999f`), so `250 -> 0.24999999`, not `0.25`.  The C++ header uses the
same folded constants.  Direct float divisions would be one ulp off on some
values and are deliberately avoided.

The bf16 variant is only a storage cast of the same `float32` values:
round-to-nearest-even, with infinities/NaNs keeping their high 16 bits
(`token_wire.hpp`, `float_to_bfloat16_bits`).  No value is pre-rounded in the
wire.

---

## 6. Action descriptor (`87 x 16 int32`)

Geometry: `ACTION_WIDTH = 16`, `ACTION_KIND_COUNT = 13`
(`model_schema.py:34-50`).  Row `i` is about MahJax action `i` (0..86), not a
canonical arena action id.  An illegal row is all `-1`; a legal row is filled
in every column and may still contain `-1` in the primary-face and removal
columns (`mahjax_actions.py:364-379`).

| col | name | value |
| --- | --- | --- |
| 0 | `ACTION_ID` | `action` (0..86) |
| 1 | `ACTION_KIND` | frozen native kind ordinal, see below |
| 2 | `ACTION_SOURCE` | relative source seat 0..3 for a claim, else 4 (absent) |
| 3 | `ACTION_PRIMARY_FACE` | tile face, or `-1` |
| 4 | `ACTION_PRIMARY_RED` | 0/1 |
| 5 | `ACTION_DRAWN_DISCARD` | 0/1 |
| 6 | `ACTION_DECLARE_RIICHI` | 0/1 |
| 7..10 | removals 0..3 | tile face, or `-1` |
| 11..14 | removal red flags 0..3 | 0/1 |
| 15 | `ACTION_CLAIM_INTENT` | 0/1 |

### 6.1 Kind

Start at `12` (`AcceptAbortiveDraw`) and apply, in this order, so later masks
win (`mahjax_actions.py:222-248`):

| action(s) | kind |
| --- | --- |
| 85 kyuushu | 11 `AbortNineTerminals` |
| 84 pass | 0 `Pass` |
| 78..83 chi | 4 `Chi` |
| 77 open kan | 6 `Daiminkan` |
| 75/76 pon | 5 `Pon` |
| 74 ron | 9 `Ron` |
| 73 tsumo | 10 `Tsumo` |
| 72 riichi | 3 `RiichiDiscard` |
| 37..70 self kan | 8 `Kakan` if `players.pon[actor][face] > 0`, else 7 `Ankan` |
| 0..36 or 71 discard family | 3 `RiichiDiscard` if `players.riichi_declared[actor]`, else 2 `Tsumogiri` for 71, else 1 `Discard` |
| 86 dummy | stays 12 |

The `riichi_discard_phase` override is important: it is driven by
`players.riichi_declared[actor]`, so **every** discard action offered during the
forced discard after a declaration (including action 71) has kind 3, and
therefore column 6 is 1 (`mahjax_actions.py:187-189,230-247,357`).

### 6.2 Source, primary tile, red

`claim = pon or open_kan or chi or ron`.  `source = claim ? (last_player - actor) mod 4
: 4` (`mahjax_actions.py:250-257`).  The producer does not validate that
`last_player` is a legal source.

Primary face (`mahjax_actions.py:259-283`), initialized `-1` and overwritten in
this order:

| mask | primary |
| --- | --- |
| hand discard `action < 37` | `action` (red ids 34..36 map to 4/13/22) |
| 71 tsumogiri | `last_draw` |
| kakan | `action - 37` |
| claim | `round_state.target` |
| 73 tsumo | `last_draw` |

Ankan, riichi (72), pass, kyuushu and dummy keep `-1`.  Note that the riichi
action itself carries no tile; the declaration discard is a separate discard
action in the forced phase.

Primary red (`mahjax_actions.py:274-286`), initialized 0 and overwritten in the
same mask order:

| mask | red |
| --- | --- |
| hand discard | `action >= 34` |
| tsumogiri | `last_draw >= 34` |
| kakan | `is_five(kan_face) and own_red_count(hand, kan_face) > 0 and own_black_count(hand, kan_face) == 0` |
| claim | `target >= 34` |
| tsumo | `last_draw >= 34` |

`own_red_count` reads `hand_with_red[34 + face/9]`; `own_black_count` reads
`hand_with_red[face]` (`mahjax_actions.py:148-161`).  The 37-slot
`hand_with_red` keeps red copies in 34..36 and black copies in 0..33.

### 6.3 Removals

Initialized `-1`/0 and overwritten in this order (`mahjax_actions.py:288-348`):

| slot | hand discard | tsumogiri | self kan | chi | pon or open kan |
| --- | --- | --- | --- | --- | --- |
| face 0 | `tile_face(action)` | `tile_face(last_draw)` | kan face | `chi_first` | `target_face` |
| face 1 | | | ankan: kan face | `chi_second` | `target_face` |
| face 2 | | | ankan: kan face | | open kan: `target_face` |
| face 3 | | | ankan: kan face | | |

Red flags (`mahjax_actions.py:335-348`):

| slot | hand discard | tsumogiri | kakan | ankan | chi | pon | open kan |
| --- | --- | --- | --- | --- | --- | --- | --- |
| red 0 | `action >= 34` | `last_draw >= 34` | `kakan_red` | `angkan_red` | `chi_red_first` | `pon_red` | `open_kan_red` |
| red 1 | | | | | `chi_red_second` | | |
| red 2/3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

with (`mahjax_actions.py:297-309`):

```
chi_first       = target_face + (1,1,-1,-1,-2,-2)[action - 78]
chi_second      = target_face + (2,2,1,1,-1,-1)[action - 78]
chi_red_action  = (False,True,False,True,False,True)[action - 78]
chi_red_first   = chi_red_action and is_five(chi_first)  and own_red_count(hand, chi_first)  > 0
chi_red_second  = chi_red_action and is_five(chi_second) and own_red_count(hand, chi_second) > 0
pon_red         = action == 76 and is_five(target_face) and own_red_count(hand, target_face) > 0
open_kan_red    = is_five(target_face) and not target_red and own_red_count(hand, target_face) > 0
ankan_red       = is_five(kan_face) and own_red_count(hand, kan_face) > 0
```

The fixed offset order is ascending for every legal chi, so removal faces are
usually ascending; unlike the native encoder, the Python producer does not sort
physical tiles.  It also never consults the claim's actual consumed copies.

### 6.4 Drawn-discard flag and claim intent

`offered_drawn` is computed once from the source seat's **last** river entry:
`last_player >= 0`, `discard_counts[source] > 0`, entry `!= 0xFFFF`, tsumogiri
bit set, riichi bit clear (`mahjax_actions.py:191-207`).  Then
(`mahjax_actions.py:350-355`):

```
claim_drawn = ron and kan_declared ? 0 : offered_drawn
from_draw   = tsumogiri ? 1 : claim ? claim_drawn : 0
```

So action 71 is always 1; a claimed discard is 1 only for a plain tsumogiri
(not a riichi declaration discard); a robbed-kan ron is 0.  The producer never
checks that the source's last river tile is actually the claim target.

`claim_intent = kind in {Chi, Pon, Daiminkan, Ron}` (`mahjax_actions.py:358-361`).

The consumer sanitizes all of these fields with clamp/presence tests
(`model_action.py:48-91`): kind clamps to 0..12; source present is 0..3, else
`SOURCE_ABSENT=4`; primary/removal present are 0..33, else 0 with red forced to
0; red/drawn/riichi/claim flags clamp to [0,1].  A malformed `-1` source or face
must therefore be written exactly as specified here rather than silently
dropped.

---

## 7. Forced-decision and terminal handling

* `active = not (terminated or truncated)`.  Terminal states still produce
  tokens: `active` false makes cols 2/3 zero, cols 16/17 zero, and match phase
  0.  Counts, melds, rivers and indicators are still encoded
  (`mahjax_tokens.py:296-298,736-745`).
* A discard-response window has no legal action in 0..36 and no legal tsumo, so
  `is_discard_node` and `holds_draw` are false and no drawn face/red is exposed.
  Its actor-only furiten column is still encoded, because furiten is a property
  of the responding actor (`mahjax_tokens.py:307-314,705,724-726`).
* A kan-response window is phase 3 iff `kan_declared` is true; the same draw
  gate suppresses the drawn flag (`mahjax_tokens.py:736-745`).
* The forced discard after `RIICHI` has `riichi_declared[actor]` true and
  `last_draw` set by the declaration draw.  Tsumogiri (71) is from-draw 1,
  kind 3, declare-riichi 1; hand discards are from-draw 0, kind 3, declare-riichi
  1 (`mahjax_actions.py:187-189,230-247,354-357`).
* During a post-call discard MahJax has already reset `last_draw` to -1, so the
  draw columns are zero even though the actor is at a discard node
  (`vendor/mahjax/mahjax/common/logic.py:760`).
* On termination the simulator mirrors MahJax and sets every action in the
  top-level mask to 1 (`sim/include/h3sim/engine.hpp:102-108`); the descriptor
  encoder then produces 87 legal rows, not an empty set.

---

## 8. Python producer vs Rust native encoder

The native encoder is a different wire (`native/src/features.rs:1-135`) fed by
`Snapshot` events.  Geometry and column names match, but almost every
provenance value differs.  Reproduce the Python column, not the native one.

| # | subject | Python `mahjax_tokens.py` / `mahjax_actions.py` | Rust `native/src/features/*` |
| --- | --- | --- | --- |
| 1 | input | MahJax `EnvState`, pure JAX | `Snapshot` observation plus visible event arena |
| 2 | history window | 200 `action_history` steps | `HISTORY_EVENT_CAP = 256` visible events (`view.rs:3`) |
| 3 | position basis | one-based action-history index / 201 (`_POSITION_SCALE`, `mahjax_tokens.py:138,364,448`) | visible-event ordinal `(v+1)/257` (`features/layout.rs:31-35`) |
| 4 | own count | raw `players.hand[actor][face]` (`mahjax_tokens.py:300,650`) | ledger count of visible own copies, with `current_drawn`/`kept_draw` rules (`features/ledger.rs:83-93`, `draw.rs:50-72`) |
| 5 | own drawn exposure | always 0 (`mahjax_tokens.py:626-640`) | draw event position (`ledger.rs:88-91`, `records.rs:225`) |
| 6 | own red identity | inferred red-last slot from `hand_with_red[34..36]` (`mahjax_tokens.py:326-333`) | physical copy red flag (`records.rs:22-29,117-133`) |
| 7 | own record order | fixed slot order, own copies before every public copy (`mahjax_tokens.py:614-647`) | global sort by exposure, call, origin, ... (`records.rs:136-147,196-230`) |
| 8 | public count/red | count every present public candidate (`mahjax_tokens.py:173-257,534-611`) | count ledger records with origin >= discard (`records.rs:123-133`) |
| 9 | indicator exposure | `slot + 1` / 201 (`mahjax_tokens.py:528`) | dora-reveal event position (`features/ledger/apply.rs:106-110`, `records.rs:225`) |
| 10 | called exposure | latest matching gray source river discard before the call; fallback 0 (`mahjax_tokens.py:462-500`) | exact physical-copy claim record, keeps the original discard event position (`features/ledger/copies.rs:98-120`) |
| 11 | non-called meld exposure | call/kakan history position / 201 (`mahjax_tokens.py:494`) | meld event position (`copies.rs:122-142`) |
| 12 | kakan provenance | all four copies use the kakan call position, except the called copy uses its river discard position (`mahjax_tokens.py:450-500`; docstring 50-56) | the three pon copies keep pre-kakan exposures; only `call` is updated (`copies.rs:144-165`; `features.rs:124-135`) |
| 13 | meld source | only the called copy has a relative source; all others are 4 (`mahjax_tokens.py:496-500`) | per-record source; non-called meld copies are absent (`copies.rs:122-142`) |
| 14 | meld red | at most one per meld, deterministic slot, chi `low+1` quirk (`mahjax_tokens.py:502-521`) | per physical copy red flag (`copies.rs:122-142`) |
| 15 | public record cap | own copies first, then at most `4 - own_count` public copies (`mahjax_tokens.py:614-647`) | first four records after a global sort (`records.rs:196-230`) |
| 16 | public candidate order | discards, meld tiles, indicators; top-4 per face with candidate-index tie-break (`mahjax_tokens.py:534-611`) | face ledger insertion order then sort (`records.rs:75-109,196-230`) |
| 17 | `riichi_accepted` seat col 13 | always 0 (`mahjax_tokens.py:722`) | event position (`features/seats.rs:89`, `ledger/apply.rs:113-119`) |
| 18 | `last_public` | latest valid action-history action by seat (`mahjax_tokens.py:677-704`) | every visible event including `turn_advance`, `riichi_accepted`, tsumo/ron (`ledger/apply.rs:32-150`) |
| 19 | phase | 0/1/2/3 derived from `active`, mask and `kan_declared` (`mahjax_tokens.py:736-745`); 4/5 never produced | observation phase string 1/2/3 (`features/seats.rs:171-178`) |
| 20 | descriptor rows | fixed 87 rows, illegal rows all `-1`, id = MahJax action index (`mahjax_actions.py:366-379`) | variable row count = number of legal canonical actions, id = external canonical id (`features/candidates.rs:23-70`) |
| 21 | descriptor kind | default 12, frozen ordinals, discard-phase quirks (`mahjax_actions.py:222-248,357`) | `frozen_census` kind from the canonical action (`candidates.rs:43`, `event_payload.rs:39-48`) |
| 22 | descriptor source | `last_player` for claims, absent 4 (`mahjax_actions.py:250-257`) | canonical `action.source`, validated `!= actor` (`candidates.rs:172-178`) |
| 23 | descriptor primary | action index / `last_draw` / `kan_face` / `target` per action family (`mahjax_actions.py:259-283`) | canonical action tile/called tile (`candidates.rs:42-56,72-92`) |
| 24 | descriptor removals | fixed family offsets, no physical sorting; red flags by deterministic slot (`mahjax_actions.py:288-348`) | consumed physical tiles sorted before face extraction (`candidates.rs:106-144`) |
| 25 | descriptor `from_draw` | tsumogiri 1; claim from the source's last river's tsumogiri bit; riichi-discard nuance for action 72 only (`mahjax_actions.py:191-207,350-355`) | ledger record's drawn flag; for a riichi discard checks the observer's current draw (`candidates.rs:146-163`, `features/draw.rs:82-97`) |
| 26 | descriptor `declare_riichi` | `kind == 3`, so every discard in the riichi-declared phase is 1 (`mahjax_actions.py:357`) | `action.declares_riichi or kind == RiichiDiscard` (`candidates.rs:45-47`) |
| 27 | history overflow | reads the fixed 200 entries; `history_overflow` is ignored | rejects a visible history above 256 (`ledger.rs:53-58`) |
| 28 | validation | none beyond the MahJax mask; sentinels are written as produced | rejects invalid actors, sources, tiles, copies and duplicate envelopes (`records.rs:84-101`, `event_payload.rs:8-61`) |

Shared semantics (not differences): tile row ids, seat row ids, match row ids,
column meanings, red/tile row one-hots, 4-record width, 9-field record order,
`SOURCE_ABSENT=4`, `ACTION_WIDTH=16`, `ACTION_KIND_COUNT=13`, and the
"own before public" record capacity rule.

---

## 9. Derived helper in `token_wire.hpp`

No shanten, yaku, tables or observation construction is used.  `encode_actor_tokens`
calls one internal `prepare_context` pass which derives only what the Python
producer derives:

* `discard_position[4][24]` — per-seat discard ordinal to one-based history
  position;
* `creation_position[4][4]` and `kakan_position[4][4]` — per-seat meld creation
  ordinal and latest kakan history position;
* `call_raw[4][4]` — `kakan_position` when a kakan matched, else
  `creation_position`;
* per-meld `exposure`, `source`, `drawn`, `red` flags, including the gray-river
  match and the chi `low+1` red quirk;
* `public_top[34][4]`, `public_top_length[34]`, `public_count[34]`,
  `public_red_count[34]` — one pass over the 96 + 64 + 5 public candidates,
  preserving candidate order for ties.

This is exactly the set of values the producer computes at
`mahjax_tokens.py:264-274,347-611`.  Nothing is read from the deck, other
players' concealed hands, waits or pending winners.  The Python producer's
runtime assumptions still hold: only actor-visible fields are read, and
`pending_winners`/`pending_rewards` are never touched (`mahjax_tokens.py:1-112`).

`encode_action_descriptors` reads only the top-level `legal_action_mask`, the
actor's 37-slot hand, `round.target/last_player/last_draw/kan_declared`,
`players.riichi_declared/pon`, `players.discard_counts/river`, and the actor's
`legal_action_mask` through the shared `action_legal` helper.

---

## 10. Verification

`sim/tests/test_tokens.py` drives the real MahJax 0.3.3 environment, takes a
rule-based action stream, and compares every decision against
`mahjax_tokens.actor_tokens` and `mahjax_actions.action_descriptors`.  The
development check covered 1760 decisions over 8 games with 1760 token blocks and
1760 descriptor blocks, 551 decisions with a riichi state, 511 with melds, 119
with kan history, 1678 with red fives in hand, and 18 spot checks of the bf16
bit patterns.  All 1872 token entries and all 1392 descriptor entries matched
bit-for-bit at every decision.  The same test then passed 500 decisions through
the wired pybind `Game.encode_tokens`/`encode_tokens_bf16`/
`encode_action_descriptors` surface (936,000 token entries, 696,000 descriptor
entries, 5 bf16 spot checks, 252 meld decisions, 206 riichi decisions).

The header compiles standalone with

```
clang++ -std=c++20 -Wall -Wextra -Wconversion -Wsign-conversion -Wshadow \
  -Wold-style-cast -Wdouble-promotion -Wpedantic -fsyntax-only \
  -I sim/include <tiny-TU>.cpp
```

and also with the CUDA `__nv_bfloat16` overload when compiled by nvcc.
