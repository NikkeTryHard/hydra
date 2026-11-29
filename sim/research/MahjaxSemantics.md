# MahJax 4p (red_4p) — implementation-level specification

Scope: `vendor/mahjax/mahjax` at the vendored pin (package `__version__ = "0.3.3"`, `vendor/mahjax/mahjax/__init__.py:20`), preset `red_4p`, `round_mode="half"`, `order_points=[0,0,0,0]`, `round_end="auto"`, `observe_type="dict"`.

Notation: `MJ/` = `vendor/mahjax/mahjax/`. Every claim below was read out of the cited lines; claims marked **[INFERENCE]** are deductions, and **[UNKNOWN]** marks things the repo cannot answer. Nothing here was executed.

---

## 0. Constants quick reference (all verified)

| Name | Value | Where |
|---|---|---|
| tile types / with red / physical ids | 34 / 37 / 136 | `MJ/common/tile.py:31-33` |
| black five types; red five local ids | 4,13,22; 34,35,36 | `MJ/common/tile.py:34-35` |
| red five **physical ids** | 16, 52, 88 (`= 4*type`) | `MJ/common/constants.py:17`, `MJ/mahjong_4p/constants.py:13` |
| copies per type | 4 | `MJ/common/constants.py:11` |
| initial hand / max hand | 13 / 14 | `MJ/common/constants.py:10-12` |
| max melds / max kans per round | 4 / 4 | `MJ/common/constants.py:13-14` |
| max discards per player (river width) | 24 | `MJ/mahjong_4p/constants.py:21` |
| max dora indicators | 5 | `MJ/mahjong_4p/constants.py:22` |
| dead wall tiles | 14 | `MJ/mahjong_4p/constants.py:23` |
| `FIRST_DRAW_IDX` | **83** (`136-1-52`) | `MJ/mahjong_4p/constants.py:55` |
| `RINSHAN_IX` / `FIRST_DORA_INDICATOR_IX` | 10 / 9 | `MJ/mahjong_4p/constants.py:56-57` |
| starting points → `score` | 25000 → 250 | `MJ/mahjong_4p/constants.py:25,34`; `MJ/mahjong_4p/state.py:86` |
| target points → `TARGET_SCORE` | 30000 → 300 | `MJ/mahjong_4p/constants.py:26,34` |
| honba bonus → `HONBA_SCORE` | 300 → 3 | `MJ/mahjong_4p/constants.py:27,36` |
| `HONBA_PER_PAYER` | 1 (`3 // 3`) | `MJ/mahjong_4p/constants.py:38` |
| riichi bet → `RIICHI_BET_SCORE` | 1000 → 10 | `MJ/mahjong_4p/constants.py:28,35` |
| noten penalty pool | 30 (3000 pts) | `MJ/mahjong_4p/constants.py:40` |
| `MIN_LIVE_DRAWS_FOR_RIICHI` | 4 | `MJ/mahjong_4p/constants.py:42` |
| `SUDDEN_DEATH_ROUNDS` | 4 | `MJ/mahjong_4p/constants.py:44` |
| action space size | 87 | `MJ/common/action.py:37` |

The score unit **everywhere in state and rewards is 100 points** (`score` int32, start 250). Rewards are float32 in the same unit (`MJ/mahjong_4p/state.py:86,116`).

---

## 1. Full game state struct

`EnvState` (`MJ/mahjong_4p/state.py:105-122`):

| Field | Shape | dtype | Owner | Meaning |
|---|---|---|---|---|
| `constants` | — | `ClassVar[ModuleType]` | shared | table module (`mahjong_4p.constants`); **not** a pytree leaf (`state.py:109`) |
| `current_player` | `()` | int8 | shared | seat to act (0-3, absolute) |
| `legal_action_mask` | `(87,)` | bool | shared | the *acting* player's mask, pre-narrowed by `_claims_open_to` |
| `players` | — | `PlayerStateArrays` | per-seat arrays | see below |
| `round_state` | — | `RoundState` | shared | see below |
| `step_count` | `()` | int32 | shared | hanchan-global step counter (carried across rounds) |
| `rewards` | `(4,)` | float32 | per-player | **this step's** deltas in 100-pt units |
| `pending_rewards` | `(4,)` | float32 | per-player | ron chain staged payments, not yet public (`logic.py:1419-1432`) |
| `pending_winners` | `(4,)` | bool | per-player | ron chain staged winners |
| `terminated` | `()` | bool | shared | hanchan over |
| `truncated` | `()` | bool | shared | never set by MahJax itself; only wrappers/Hydra |

`PlayerStateArrays` (`state.py:35-60`) — every row is indexed by **absolute** seat:

| Field | Shape | dtype | Meaning |
|---|---|---|---|
| `hand` | (4,34) | int8 | per-type counts of the concealed hand, reds folded into type 4/13/22 (0-4) |
| `hand_with_red` | (4,37) | int8 | same but index 34/35/36 = count of the red 5m/5p/5s |
| `hand_ids` | (4,14) | int16 | **never written** (all `SENTINEL_TILE_ID=-1`); dead field (`state.py:38-40`) |
| `legal_action_mask` | (4,87) | bool | per-seat masks; the authoritative claim bookkeeping |
| `can_win` | (4,34) | bool | "tile t completes my 13-tile hand" (wait table) |
| `has_yaku` | (4,2) | bool | cached yaku existence; cols [CURRENT_TILE, NEXT_DRAW] |
| `fan` | (4,2) | int32 | cached han; for a yakuman this holds the **yakuman count** |
| `fu` | (4,2) | int32 | cached fu; **0 means yakuman** |
| `melds` | (4,4) | uint16 | 4 meld slots/seat, `EMPTY_MELD=0xFFFF` |
| `meld_counts` | (4,) | int8 | number of filled meld slots |
| `river` | (4,24) | uint16 | 24 discard slots/seat, `EMPTY_RIVER=0xFFFF`, packed (see §5.10) |
| `discard_counts` | (4,) | int8 | river write cursor / count |
| `riichi` | (4,) | bool | riichi **accepted** (stick paid) |
| `riichi_declared` | (4,) | bool | riichi declared this turn, awaiting acceptance |
| `double_riichi` | (4,) | bool | declared on an uninterrupted first go-round |
| `ippatsu` | (4,) | bool | ippatsu window open |
| `furiten_by_discard` | (4,) | bool | own river contains a wait |
| `furiten_by_pass` | (4,) | bool | declined (or was denied) a win |
| `is_hand_concealed` | (4,) | bool | init TRUE; a pon/chi/open kan clears it, closed kan keeps it |
| `pon` | (4,34) | int32 | pon bookkeeping: `src<<2 | meld_slot` (0 = no pon) |
| `has_won` | (4,) | bool | won **this round** (drives renchan + uma) |
| `n_kan` | (4,) | int8 | kans made this round by this seat |
| `has_nagashi_mangan` | (4,) | bool | init TRUE; cleared by a non-yaochu discard or when one's discard is called |

`RoundState` (`state.py:64-102`):

| Field | Shape | dtype | Meaning |
|---|---|---|---|
| `action_history` | (3,200) | int8 | per-round `[player, action, tsumogiri]` history, -1 filler |
| `round_step` | `()` | int32 | write cursor; reset each round (`state.py:66-72`) |
| `history_overflow` | `()` | bool | set if >200 recorded actions |
| `round` | `()` | int8 | 0-based kyoku counter; >=4 is South, >=8 is West (sudden death) |
| `round_limit` | `()` | int8 | index of last regular kyoku: 3 (`east`), 7 (`half` **and** `single`) |
| `terminated_round` | `()` | bool | a kyoku just ended |
| `honba` | `()` | int32 | honba counter (int32 so it cannot wrap) |
| `kyotaku` | `()` | int8 | riichi sticks on the table (each = 10 score) |
| `init_wind` | (4,) | int8 | seat wind at **game** start (tie-break key for ranking) |
| `seat_wind` | (4,) | int8 | `(p - dealer) % 4`: 0=E,1=S,2=W,3=N |
| `dealer` | `()` | int8 | dealer seat (0-based player id) |
| `order_points` | (4,) | int32 | uma by **final rank** (index 0 = 1st place) |
| `score` | (4,) | int32 | scores in 100-pt units, start 250 each |
| `deck` | (136,) | int8 | the whole wall as **37-space tile ids** |
| `next_deck_ix` | `()` | int32 | index of the next live-wall tile to draw (starts 83, descends) |
| `last_deck_ix` | `()` | int8 | haitei line: lowest drawable index (14, +1 per kan) |
| `draw_next` | `()` | bool | pending draw for `current_player` |
| `last_draw` | `()` | int8 | tile just drawn (37-space id), -1 if none |
| `last_player` | `()` | int8 | seat that acted last (discarder / kanner), -1 at round start |
| `dora_indicators` | (5,) | int8 | revealed dora indicators (37-space ids), -1 = face down |
| `ura_dora_indicators` | (5,) | int8 | same for ura |
| `is_abortive_draw_normal` | `()` | bool | live wall exhausted; end the round on the next advance |
| `dummy_count` | `()` | int8 | DUMMY-sharing rotations (only `round_end="confirm"`) |
| `is_haitei` | `()` | bool | last live-wall draw happened (also used as houtei flag) |
| `target` | `()` | int8 | tile a claim/ron window is about (37-space id), -1 if none |
| `n_kan_doras` | `()` | int8 | how many kan indicators are due/flipped |
| `kan_declared` | `()` | bool | a kan was declared; rinshan (or chankan window) pending |
| `can_after_kan` | `()` | bool | current player drew from the dead wall (rinshan yaku eligible) |
| `can_robbing_kan` | `()` | bool | **never read or written**; dead field (`state.py:102`) |

---

## 2. Phase / state machine

### 2.1 There is no phase enum

The phase is encoded implicitly by `(current_player, legal_action_mask, draw_next, kan_declared, round_state.target, terminated_round, round_state.is_abortive_draw_normal)` (`state.py:91,95,98,100-101,111-112,116-122`). All transitions run through `_step` = `_append_action_history` → `_apply_action` → `_advance_to_next_decision` (`logic.py:468-494`).

### 2.2 Node types (what the acting player is asked)

| # | Node | Mask producer | Legal bits |
|---|---|---|---|
| N1 | self turn, after a normal draw, not in riichi | `_mask_after_draw`, `logic.py:625-708` | discards `0..36` (see caveat), `71` TSUMOGIRI, `37+t` closed/added kan per type, `72` RIICHI, `73` TSUMO, `85` KYUUSHU |
| N2 | self turn, after a draw, in riichi | `_mask_after_draw_in_riichi`, `logic.py:710-732` | `71` TSUMOGIRI, `37+new_tile_type` closed kan only, `73` TSUMO |
| N3 | riichi declaration follow-up (discard after RIICHI) | `_riichi`, `logic.py:1612-1633` | `0..36` tenpai-preserving discards + `71` |
| N4 | discard-claim window | `_discard` masks (`logic.py:735-800`) + `_claims_open_to` (`logic.py:1032-1052`) | RON `74`, PON `75`/`76`, OPEN_KAN `77`, CHI `78..83`, PASS `84` — per seat, gated |
| N5 | post-call discard (after PON/CHI) | `_pon` `logic.py:1435-1473`; `_mask_after_chi` `logic.py:1512-1525` | `0..36` (no TSUMOGIRI); chi also forbids kuikae |
| N6 | chankan window (added kan only) | `_kan` `logic.py:1290-1320` | RON for every eligible seat, PASS for the current |
| N7 | abortive-draw acknowledgement | `_trigger_special_abortive_draw` `logic.py:204-212` | **KYUUSHU `85` only, for all 4 rows** |
| N8 | round over (DUMMY) | `_tsumo` `logic.py:1836-1843`; `_settle_ron` `logic.py:1755`; `_abortive_draw_normal` `logic.py:1862` | DUMMY `86` only |
| N9 | terminal | `common/env.py:182-187` | every bit TRUE for `current_player` |

Caveat for N1 discards: a discard **id** `t` is legal iff `hand[t] > 0`, and for the freshly drawn id `t == last_draw` additionally `hand[t] >= 2` — otherwise the drawn tile can only be discarded as TSUMOGIRI (`logic.py:645-648`). Note `t` is an index in the **37**-space, so `34/35/36` mean "the red five"; discarding a red five by id requires holding the red five.

### 2.3 Transitions

**Draw** (`_advance_to_next_decision`, `logic.py:546-572`). If `draw_next & ~is_abortive_draw_normal` → `_draw`:
1. `_accept_riichi` (`logic.py:1063-1111`) — accept the previous discarder's riichi: `riichi[l_p]=TRUE`, `score[l_p]-=10`, `kyotaku+=1`, `rewards[l_p]=-10`, `ippatsu` on, `double_riichi` if `_is_uninterrupted_first_turn`.
2. special-draw test: four-wind (`_is_four_wind_draw`, `logic.py:214-224`) or four-riichi (`riichi.all()`, `logic.py:589`); if `enable_special_abortive_draw` and either holds → `_trigger_special_abortive_draw` (N7), no draw at all (`logic.py:588-591,617-622`).
3. `is_haitei = next_deck_ix == last_deck_ix` (`logic.py:593`).
4. `new_tile = deck[next_deck_ix]`, `next_deck_ix -= 1`, hand += tile, mask = N1 or N2, `draw_next=FALSE`, `target=-1`, `is_haitei` set, `_promote_next_draw_yaku` and `_clear_furiten_by_pass` (`logic.py:592-620`).

**Discard** (`_discard`, `logic.py:734-863`), in this exact order:
1. `_reveal_pending_kan_dora` (turn over a previous open/added kan's indicator) (`logic.py:748`).
2. TSUMOGIRI resolves to `last_draw` (`logic.py:753`); write the river slot with `(tile, is_tsumogiri, is_riichi=riichi_declared[c_p])` (`logic.py:755-758`).
3. hand -= tile; `last_draw=-1`; `has_nagashi_mangan[c_p] &= is_yaochu(tile)` (`logic.py:760-771`).
4. `_yaku_lookahead(state, tile, next_tile)` for **all four** players: column 0 = ron on `tile`, column 1 = tsumo on `deck[next_deck_ix]` (`logic.py:237-281,772-774`).
5. `can_win[c_p] = Hand.can_win_all(hand[c_p])`; `furiten_by_discard[c_p]` recomputed from own river; `ippatsu[c_p]=FALSE` (`logic.py:775-789`).
6. Per-seat masks `_mask_after_discard_no_chi`; CHI added only for `left_p = (c_p+1)%4` (`logic.py:786-796`); discarder's row zeroed (`logic.py:800-802`).
7. `furiten_by_pass |= missed_win` where `missed_win = (seat != c_p) & can_win[:,t] & ~ron_legal` — i.e. a completed hand with no yaku also becomes furiten (`logic.py:804-811`).
8. four-kan test uses `had_after_kan` (the `can_after_kan` value *before* this discard) (`logic.py:812-819`).
9. branch (`logic.py:826-862`):
   * four-kan & nobody can ron → `_trigger_special_abortive_draw(_accept_riichi(...))` (N7);
   * else if no claim, or (wall empty & no ron) → `current_player = (c_p+1)%4`, `last_player=c_p`, `target=-1`, `draw_next=TRUE`, `is_abortive_draw_normal = wall_empty`;
   * else → `current_player = next_meld_player`, `last_player=c_p`, `target=tile`, PASS added to that row, `draw_next=FALSE`.

**Claim resolution** is *sequential and information-hiding*, not a single argmax:
* `_next_meld_player` picks the first seat to be asked with priority RON > OPEN_KAN > PON > CHI, multi-ron broken by seat distance from the discarder (`logic.py:994-1030`).
* `_claims_open_to` (`logic.py:1032-1052`) then hides from the current seat everything above which another seat has a pending claim: PON/OPEN_KAN removed while **another** seat can RON; CHI removed while another seat can RON **or** PON/OPEN_KAN; a seat that can RON is offered **only RON and PASS**.
* On PASS (`_pass`, `logic.py:1527-1610`): `furiten_by_pass |= was_offered_ron`; the offered subset is stripped from the passer's row; if a declared ron is pending and another ron candidate exists, hand over to them, else `_settle_ron`; otherwise recompute `_next_meld_player` on the raw rows (so a gated PON becomes offerable once the RON is declined); if nobody remains → next seat draws (`draw_next=TRUE`), or, if a chankan window was open, the kanner gets the turn back with `draw_next=FALSE` (`logic.py:1580-1600`).
* RON is not recorded in history until the window closes (`_append_action_history` skips PASS and RON, `logic.py:416-438`; `_record_rons` writes them in seat order from the discarder, `logic.py:1763-1770`).

**Ron** (`_ron`, `logic.py:1635-1733`): computes and stages the reward in `pending_rewards`; pays nothing yet; if `allow_double_ron` and another ron candidate exists, `current_player` = that candidate (`logic.py:1701-1712`); if `pending_winners.sum() >= 3` → triple ron: zero out pending, abort the round (N7) (`logic.py:1697-1706`); else `_settle_ron`.

`_settle_ron` (`logic.py:1735-1761`): `score += pending_rewards`, `rewards = pending_rewards`, `terminated_round=TRUE`, `kyotaku=0`, `has_won |= winners`, mask = DUMMY-only, `current_player` = the *farthest* winner (so the closed state does not reveal who declined).

**Pon / Chi / Open kan** (`logic.py:1407-1525`): accept riichi, clear furiten-by-pass, append meld, `is_hand_concealed=FALSE`, rewrite the called river slot with the meld tag, `has_nagashi_mangan[discarder]=FALSE`, clear **everyone's** ippatsu, `draw_next=FALSE`. PON/CHI leave the caller at N5; OPEN_KAN sets `target=-1` and leaves `kan_declared=TRUE`, so `_advance_to_next_decision` immediately performs `_draw_rinshan` in the same step.

**Kan** (`_kan`, `logic.py:1247-1343`): `_reveal_pending_kan_dora`; resolve the red identity of the kan tile for chankan (`logic.py:1256-1265`); apply closed/added/open kan; a **closed** kan flips its kan indicator at once and advances `last_deck_ix` (`logic.py:1281-1287`); recompute the yaku lookahead with the **pre-kan** indicator set (`face_down`) so a robbed added kan is scored/knows the old dora (`logic.py:1288-1296`); set `legal_action_mask[:,RON] = can_win[:,t] & ~furiten`, clear own; if it was an **added** kan and anybody can ron → chankan window (N6) with `kan_declared=TRUE`, `target=tile`, `last_player=c_p`, and the indicators restored to `face_down` (`logic.py:1297-1322`); otherwise mask all-false, `kan_declared=TRUE`, `target=-1` (`logic.py:1323-1338`).

**Rinshan** (`_draw_rinshan`, `logic.py:1158-1205`): flip a pending open/added kan indicator, `ippatsu` all-false, `can_after_kan=TRUE`, `n_kan[c_p]+=1`, `kan_declared=FALSE`, `last_deck_ix+=1` (unless the indicator had already been flipped by a closed kan), then `_draw_replacement` (N1/N2 mask, `is_haitei=FALSE`, `can_win` recomputed on the post-kan 13-tile hand, `_promote_next_draw_yaku`) (`logic.py:1207-1245`).

**Round end** produces `terminated_round=TRUE` and a DUMMY-only mask from `_tsumo` (`logic.py:1836-1843`), `_settle_ron`, or `_abortive_draw_normal` (`logic.py:1845-1869`). In `round_end="auto"`, `env.step` then immediately deals the next kyoku (or ends the hanchan) in the same step (`common/env.py:166-176`, `logic.py:2140-2178`).

```text
round start ──deal──> dealer draws ──> N1/N2
  N1 --discard--> _discard --no claim--> next seat draws --> N1/N2
                --claim------> N4 --PASS--> next claimant / next seat draw
                                 --RON---> ron chain --> settle --> N8 --> next kyoku / game end
                                 --PON/CHI--> N5 --discard--> _discard ...
                                 --OPEN_KAN--> rinshan --> N1/N2
  N1 --self-kan--> _kan --chankan?--> N6 --RON--> ron chain
                             --else--> rinshan --> N1/N2
  N1 --RIICHI--> N3 --discard--> _discard ...
  N1 --TSUMO--> N8
  N1 --KYUUSHU--> immediately re-deal same dealer, honba+1 (logic.py:1902-1915)
  _discard --wall empty & no ron--> _abortive_draw_normal --> N8
  draw with 4 winds / 4 riichi --> N7 --KYUUSHU--> re-deal same dealer, honba+1
```

---

## 3. Action space

IDs (`MJ/common/action.py:22-35`), dispatch kinds (`logic.py:43-58`):

| Range | Kind | Meaning |
|---|---|---|
| `0..36` | 0 discard | 37-space tile id: `0..33` = type, `34/35/36` = red 5m/5p/5s (`tile.py:34-35`) |
| `37..70` | 1 kan | `37 + tile_type` for a closed kan or an added kan (the engine decides which from `pon[c_p][type] != 0`, `logic.py:1267-1276`); no red variant — the red is inferred from hand contents (`logic.py:1258-1264`) |
| `71` | 0 discard | TSUMOGIRI: discards `round_state.last_draw` verbatim (`logic.py:751-753`) |
| `72` | 2 | RIICHI declaration |
| `73` | 4 | TSUMO |
| `74` | 3 | RON |
| `75` / `76` | 5 | PON (black fives only) / PON using the red five |
| `77` | 1 | OPEN_KAN of `round_state.target` |
| `78..80` | 6 | CHI with the called tile **lowest/middle/highest** of the run (`[4]56`, `4[5]6`, `45[6]`) |
| `81..83` | 6 | same three positions but consuming the red five in hand |
| `84` | 7 | PASS (decline the currently offered claim) |
| `85` | 8 | KYUUSHU (nine terminals) **and** the universal "acknowledge abortive draw" button |
| `86` | 9 | DUMMY (round-end acknowledgement, `round_end="confirm"` only) |

Semantics that matter:
* `is_selfkan(a) = 37 <= a < 71` (`action.py:39-41`).
* CHI position is `target - chi_index` = lowest type of the run (`meld.py:72-86`); the `_RED` variants are only legal when the hand holds the red five of a non-called member of the run (`Hand.can_red_chi`, `hand.py:153-168`), and they remove the red copy for every five in the run that is not the called tile (`Hand.chi_red`, `hand.py:453-462`).
* PON_RED requires `hand[type] > 0 and hand[red] > 0` (`hand.py:180-185`) — i.e. both a black and the red five.
* Masks: per-seat `(4,87)` bool in state; the env-level `(87,)` bool is the acting seat's row, further narrowed by `_claims_open_to` (`logic.py:1032`, applied at `logic.py:569-571`). The mask is **not** part of `observe()` — it is a state leaf.
* Masks start from `ZERO_MASK_1D`/`ZERO_MASK_2D` (`mahjong_4p/constants.py:48-49`), so anything not explicitly set is illegal.
* "No call" = action `84` (PASS); it is never written into `action_history` (`logic.py:436`).
* Illegal action (bit not set, or out of range) is not clamped by MahJax: `is_illegal = ~state.legal_action_mask[action]` → `_step_with_illegal_action` gives the loser `-1` and every other seat `+3` and sets `terminated=TRUE` (`common/env.py:239-247`), replacing the whole post-step state.

---

## 4. Observation encoding (the compatibility surface)

`_observe_dict` (`MJ/mahjong_4p/observation.py:47-371`) returns **26 keys** (lines 341-369). All seat-indexed arrays are rotated so row 0 = the observer: `c_p_based_order = (arange(4) + c_p) % 4` (`observation.py:160`), i.e. row r = player `(c_p + r) % 4` (successive seats in turn order; the docstring calls this `(me, right, across, left)`).

| Key | Shape | dtype | Range / meaning | Computation |
|---|---|---|---|---|
| `hand` | (34,) | int8 | 0-4 | `state.players.hand[c_p]` — concealed counts only, reds folded (`observation.py:162,341`) |
| `is_red` | (34,) | bool | only idx 4,13,22 | `zeros(34).at[[4,13,22]].set(hand37[34:37] > 0)` (`observation.py:166-170`) |
| `last_draw` | () | int8 | 0-36 or -1 | `last_draw` if `~terminated & (is_discard_node | mask[TSUMO])`, else -1 (`observation.py:223-228`) |
| `shanten_count` | () | int8 | -1..6 | `Shanten.number(players.hand[c_p])` — **concealed part only**, melds excluded (`observation.py:185`) |
| `discard_shanten` | (34,3) | int8 | [0,8]/[0,13]/[0,13], 14 = not in hand | `Shanten.detailed_discard_shanten` = `min(normal,7-pairs,kokushi)-1` per candidate discard (`shanten.py:74-114`) |
| `can_win` | (34,) | bool | — | `state.players.can_win[c_p]`; **stale after pon/chi** (`observation.py:300-307`) |
| `discard_can_win` | (34,34) | int8 | -1, 0, 1 | row t = `Hand.can_ron(hand - e_t, u)` for all u; -1 if not a discard node or `hand[t]==0` (`observation.py:195-215`) |
| `furiten` | () | bool | — | `furiten_by_discard | furiten_by_pass` (`observation.py:229`) |
| `is_discard_node` | () | bool | — | `~terminated & (mask[:37].any() | mask[71])` (`observation.py:204-208`) |
| `melds` | (3,4,4) | int8 | -1 / ids | channel 0 = raw action id, 1 = `Meld.target_tile` (red-aware 0-36), 2 = `Meld.src`; rows rotated by seat (`observation.py:248-253`) |
| `action_history` | (3,200) | int8 | -1 filler | channel 0 = player **relative** to `c_p`, 1 = tile id for discards else raw action, 2 = 0/1 tsumogiri or -1 (`observation.py:172-180`; writer `logic.py:440-466`) |
| `scores` | (4,) | int32 | 100-pt units | `score[c_p_based_order]` (`observation.py:317`) |
| `round` | () | int8 | 0..11 | kyoku counter (`observation.py:318`) |
| `round_limit` | () | int8 | 3 or 7 | last regular kyoku index (`observation.py:319`) |
| `honba` | () | int32 | >=0 | (`observation.py:320`) |
| `kyotaku` | () | int8 | >=0 | (`observation.py:321`) |
| `prevalent_wind` | () | int8 | 0..2 | `round // 4` (`observation.py:333`) |
| `seat_wind` | () | int8 | 0..3 | `seat_wind[c_p]`, 0 = dealer (`observation.py:334`) |
| `dora_indicators` | (5,) | int8 | -1/0-36 | `round_state.dora_indicators[:5]` — **tile ids, not types**; red-aware (`observation.py:338`) |
| `ippatsu` | (4,) | bool | — | rotated (`observation.py:315`) |
| `riichi` | (4,) | bool | — | rotated (`observation.py:314`) |
| `is_hand_concealed` | (4,) | bool | — | rotated (`observation.py:316`) |
| `wall_remaining` | () | int32 | 0..70 | `max(next_deck_ix - last_deck_ix + 1, 0)` (`observation.py:327-331`) |
| `tiles_seen` | (34,) | int8 | 0..4 | own hand + river tiles **excluding called-away slots** + all melds (3 per pon, 4 per kan, 3 consecutive for chi) + revealed dora indicators (`observation.py:262-299`) |
| `target` | () | int8 | -1/0-36 | `round_state.target` (`observation.py:232`) |
| `last_player` | () | int8 | -1/0-3 | `(last_player - c_p) % 4` or -1 (`observation.py:233-237`) |

Privileged variant (`_observe_privileged_dict`, `observation.py:380-405`) adds `others_hand` (3,34) int8 and `others_is_red` (3,34) bool for rows 1..3. `_observe_2D` / `_observe_privileged_2D` are stubs returning `None` (`observation.py:373-378,407-411`); `observe_type="2D"` is rejected at construction (`common/env.py:60-61`).

Normalization: **none**. Every field is a raw integer/bool in its natural unit; `scores` are 100-pt units, `wall_remaining` is a tile count, history uses absolute ids.

Exactness traps in this encoder:
* `melds` channel 2 is `Meld.src = (discarder - owner) mod 4` (`meld.py:52-55`, written at `logic.py:1445-1456`), and the **river** channel uses the *same* value (see §10).
* `tiles_seen` uses the gray/called-away bit so a called tile is counted once (`observation.py:266-277`, encoder `tile.py:134-166`).
* `discard_can_win` costs 34×34 hand-completion checks **per observation**, unconditional (`observation.py:195-199`).

---

## 5. Rules

### 5.1 Wall composition and layout

* Deck is a permutation of all 136 physical ids, converted to 37-space ids: `id // 4`, with ids `16,52,88` replaced by `34,35,36` (`tile.py:37-43`). So the red five is the **first** copy of each five's block, and the other three copies are black.
* `deck[0..13]` = dead wall (`DEAD_WALL_TILES=14`): `deck[10+n]` = replacement tile of the (n+1)-th kan (`RINSHAN_IX=10`), `deck[9-2k]` = k-th dora indicator, `deck[8-2k]` = its ura (`constants.py:50-57`, `logic.py:131-152`). With 4 kans that consumes exactly 14 tiles: rinshan 10-13, dora 9,7,5,3,1, ura 8,6,4,2,0.
* `deck[14..83]` = live wall (70 tiles), drawn **descending** from 83 (`FIRST_DRAW_IDX=83`, `logic.py:594`). `last_deck_ix` starts at 14 and increases by 1 per kan, so the haitei line moves up and rinshan draws never come from the live wall.
* Dealing: `deck[84:136].reshape(4,13)`, i.e. **contiguous blocks** of 13: seat 0 gets 84-96, seat 1 97-109, seat 2 110-122, seat 3 123-135 (`logic.py:154-162`). Not round-robin.

### 5.2 Draws, kans, rinshan

* Normal draw: `deck[next_deck_ix]`, then `next_deck_ix -= 1` (`logic.py:594,612`).
* Haitei: `is_haitei` iff the drawn tile was the last live one (`next_deck_ix == last_deck_ix` before the decrement), `logic.py:593`.
* Rinshan tile index = `deck[10 + (n_kan.sum() + kita.sum())]` evaluated **before** this kan increments `n_kan` → 10,11,12,13 for kans 1-4 (`logic.py:136-142,1166-1167,1300`).
* Rinshan draws are never haitei (`logic.py:1211`), and after the live wall is exhausted a rinshan tile cannot be kanned (`logic.py:1227-1229`).
* Kan limit: at most 4 kans per round; `_kan_limit_reached = n_kan.sum() >= 4` blocks a 5th (`logic.py:226-229`, used at `logic.py:659`, `logic.py:953`, `logic.py:719`).

### 5.3 Dora / ura / kan dora timing

* First indicator revealed at deal: `deck[9]`, ura `deck[8]` (`logic.py:338-347`).
* k-th kan indicator: `deck[9-2k]`, ura `deck[8-2k]` (`logic.py:144-152`), max 5 indicators.
* **Closed kan** flips its indicator immediately in `_kan` (`logic.py:1281-1287`). **Open/added kan** flips at the kanner's *discard* or the *next kan* (`_reveal_pending_kan_dora`, `logic.py:1126-1138`, called at `logic.py:748`, `1160`, `1255`); `n_kan_doras` counts indicators owed even when `enable_kan_dora=False` (in which case the slot stays -1, `logic.py:1140-1156`).
* A robbed added kan is scored with the pre-kan indicator set (`logic.py:1288-1296`).
* Dora counts: `_dora_array_from_state` builds `(2,34)` [dora, ura] counts by mapping each indicator through `DORA_ARRAY` (`yaku.py:46-63`, table at `mahjong_4p/constants.py:60-95`); ura is only added when `riichi` (`yaku.py:398`). `DORA_ARRAY`: `1..8→2..9`, `9s→1s`, winds E→S→W→N→E (27→28→29→30→27), dragons 白→發→中→白 (31→32→33→31).
* Red fives: +1 han each, count of reds in the concealed hand after adding the win tile, plus melds containing red (`yaku.py:391-397`, `meld.py:175-182`).
* Each north set aside is a dora (3p only; `HAS_KITA=False` in 4p, `logic.py:1419`).

### 5.4 Yaku / fu / han

* 52 yaku ids 0..51 (`yaku.py:66-117`, exposed as `Yaku.<Name>` at `yaku.py:750-756`). Han table per id, open/closed columns (`yaku.py:120-152`): OutsideHand 1/2, TerminalsInAllSets 2/3, PureStraight 1/2, MixedTripleChis 1/2, TriplePons 2/2, AllPons 2/2, ThreeConcealedPons 2/2, ThreeKans 2/2, SevenPairs 2/2, AllSimples 1/1, HalfFlush 2/3, FullFlush 5/6, AllTerminalsAndHonors 2/2, LittleThreeDragons 2/2, dragons 1/1, seat/round winds 1/1, FullyConcealedHand 0/1, Riichi 0/1, Pinfu 0/1, PureDoubleChis 0/1, TwicePureDoubleChis 0/3. All others 0. The row is chosen by `is_hand_concealed = all(is_closed_kan | empty)` (`yaku.py:404`, i.e. meld-based: an added kan opens the hand, a closed kan does not).
* Yakuman vector (`yaku.py:154-168`): BigThreeDragons, FourConcealedPons, CompletedFourConcealedPons, AllHonors, AllGreen, AllTerminals, NineGates, PureNineGates, ThirteenOrphans, CompletedThirteenOrphans, BigFourWinds, LittleFourWinds, FourKans, each 1. `yakuman_num = sum(yakuman)`; storage convention: `fan := yakuman_num`, `fu := 0` (`yaku.py:722-729`).
* Fu, base (`yaku.py:437-446`): `2*(tsumo)` + Σ`Meld.fu` + wind-pair fu (2 per distinct seat/round wind pair, 4 if both are the same tile) + 2 per dragon pair + `4*(2 - ron_penalty)` per concealed honor triplet (8 normally, 4 when the ron tile completed it) + 2 for an honor tanki.
  Per suit (`Yaku.update`, `yaku.py:290-332`): `+4*n_pung +4*n_outside_pung -2*ron_completed_pung -2*ron_completed_outside +2*wait_bonus` (closed simple 4, open simple 2, closed terminal 8, open terminal 4, +2 for pair/closed/edge wait).
  `Meld.fu` (`meld.py:163-173`): open pon 2, open pon of terminals/honors 4, open kan 8/16, added kan 8/16, closed kan 16/32.
  Then: `fu *= (not pinfu)`; `fu += 20 + 10*(concealed & ron)`; `fu += 10*(open & fu==20)`; round **up** to the next 10 (`fu + (-fu % 10)`, `yaku.py:518-522`); seven pairs forced to 25 fu (`yaku.py:526-534`).
* Pinfu is pre-filtered (concealed, no melds, non-honor win, no wind/dragon triplets or pairs) and then validated by the wait shape (`yaku.py:405-418`, `yaku.py:296-301`).
* Best pattern: `argmax(Σ fan_row*yaku * 200 + fu)` — han dominates, fu breaks ties (`yaku.py:514-515`).

### 5.5 Score conversion and caps

`Yaku.score(fan, fu)` (`yaku.py:366-374`):
```
fu == 0            -> 8000 * fan                      # yakuman count in `fan`
raw = fu << (min(fan,5)+2)
raw < 2000         -> raw                              # basic points
else               -> SCORES[clip(fan-4, 0, 11)]
SCORES = [2000,2000,3000,3000,4000,4000,4000,6000,6000,8000,8000,8000]
```
So: mangan at 5 han (or 4 han + fu where raw>=2000), haneman 6-7, baiman 8-10, sanbaiman 11-12, **kazoe yakuman at 13+** (single yakuman, `SCORES[9..11]=8000`).

Ron value: `_win_score = ceil((dealer?6:4)*basic / 100)` (`logic.py:1948-1952`). Tsumo: `s1=ceil(basic/100)`, `s2=ceil(2*basic/100)`; dealer winner collects `3*(s2+honba)`; non-dealer collects `2*s1+s2+3*honba` with the dealer paying `s2+honba` (`logic.py:1954-1969`).

Han added at settle time (not by the hand judge): ippatsu +1, double riichi +1 (on top of Riichi's +1), robbing kan +1, houtei +1 for ron, rinshan +1, haitei +1 for tsumo — all suppressed when the hand is a yakuman (`logic.py:1656-1671` ron, `logic.py:1786-1810` tsumo).

Tenhou/chiihou is implemented **without** the yaku table: if `_is_uninterrupted_first_turn` holds, `fu` is forced to 0 and `fan` to 1 (`fan+1` if the hand is already yakuman) → `Yaku.score` returns 8000 (or 8000*(n+1)) (`logic.py:1785-1806`). `Yaku.judge_other`/`judge_yakuman` exist but are **unused** (`yaku.py:646-756`).

### 5.6 Honba, kyotaku, riichi stick

* Riichi costs 10 score (1000 pts) and increments `kyotaku`; it is charged in `_accept_riichi`, i.e. on the step *after* the RIICHI action (`logic.py:1082-1097`).
* Ron honba = `honba * 3` (300/honba) from the discarder; tsumo honba = `honba * 1` per payer (300 total) (`mahjong_4p/constants.py:36-38`, `logic.py:1673-1676,1818`).
* Kyotaku is paid to the winner as `10 * kyotaku`, only on the **first** ron of a multi-ron (`logic.py:1687-1692,1718-1721`), then zeroed (`logic.py:1752`).
* Honba increments when nobody won or the dealer continues; resets when the deal passes (`logic.py:2048-2052`).
* Kyotaku survives exhaustive draws and abortive draws; it is cleared only by a win.

### 5.7 Exhaustive draw (tenpai payments) and nagashi mangan

* Tenpai = `can_win.any(axis=-1)` per seat (`logic.py:1854`).
* `_noten_payments`: pool 30; tenpai seats get `30 // n_tenpai`, noten seats pay `-30 // n_noten`; **all zeros if 0 or 4 tenpai** (`logic.py:1872-1886`).
* If **any** seat has nagashi mangan, the noten payments are replaced entirely by per-seat mangan-tsumo payments, honba 0 (`logic.py:1849-1858`, `1888-1900`, `1971-1979`). Nagashi is lost by discarding any non-terminal/honor, or by having one's discard called (`logic.py:765-769`, `1454`, `1489`, `1428`).

### 5.8 Abortive draws — all implemented, all as a *player action*

| Case | Trigger | Detection | Result |
|---|---|---|---|
| nine terminals (九種九牌) | player picks `85` | `Hand.can_kyuushu` (≥9 distinct terminal/honor types) & uninterrupted first go-round, offered in N1 (`logic.py:691-696`, `hand.py:409-412`) | `_special_next_round`: same dealer, honba+1, no payments |
| four riichi | automatic at a draw | `players.riichi.all()` after `_accept_riichi` (`logic.py:588-591`) | mask → KYUUSHU only (N7) |
| four winds | automatic at a draw | `_is_four_wind_draw` (`logic.py:214-224`) | N7 |
| four kans | automatic on the discard after the 4th kan | `can_after_kan` before the discard & `n_kan.sum()>=4` & ≥2 players (`logic.py:231-235,812,813`) | N7 (only if nobody rons) |
| triple ron | 3rd RON declared | `pending_winners.sum() >= 3` (`logic.py:1697`) | pending payments refunded, N7 |

`_trigger_special_abortive_draw` sets every row to `{KYUUSHU}` and clears `draw_next/kan_declared/is_abortive_draw_normal` (`logic.py:200-212`). The round only actually ends when someone sends `85`, which dispatches `_special_next_round` = `_init_for_next_round_from_prepared(_carry_over(state, will_dealer_continue=TRUE))` (`logic.py:1902-1915`). Consequence: **`terminated_round` is never set for an abortive draw**, no rewards are paid, and the redeal happens inside the KYUUSHU action's step.

### 5.9 Round / hanchan progression and game end

* `_will_dealer_continue`: dealer continues iff (dealer tenpai and nobody else won) or the dealer won (`logic.py:2019-2026`).
* `_carry_over` (`logic.py:2028-2058`): new dealer = same or next seat; `round += 0/1`; `honba = old+1` if no winner or dealer continues else 0; carries `kyotaku`, `score`, `init_wind`, `order_points`, `round_limit`; **everything else resets to the dataclass defaults** because it rebuilds via `_make_state` (`logic.py:2028-2045`).
* `_is_game_end` (`logic.py:1995-2017`): ends if `(score < 0).any()` (tobi), or at `round >= round_limit` when the deal leaves the dealer (or the dealer is rank 1) and `score.max() >= 300`, or at `round >= round_limit + 4` when the dealer does not continue.
* `_final_score` (`logic.py:1986-1993`): `score + order_points[rank]` plus `10*kyotaku` to rank 1. Rank = lexsort by `-score`, ties by `init_wind` (`logic.py:1981-1984`).
* `MahjongEnv.__init__` sets `round_limit = 3` for `east`, else `7` (so `single` also reports 7), and `one_round = (round_mode == "single")` (`common/env.py:49-77`).

### 5.10 Encodings a reimplementation must match exactly

* Meld uint16 (`meld.py:29-38`): bit15 `target_is_red`, bits13-14 `src`, bits7-12 `target_type`, bits0-6 `action`. `EMPTY_MELD = 0xFFFF` (`meld.py:24`).
* River uint16 (`tile.py:104-112,117-165`): bits0-5 tile (0-36), bit6 riichi declaration, bit7 gray (called away), bit8 tsumogiri, bits9-10 `src`, bits11-13 meld type (1 pon, 2 open kan, 3-5 chi L/M/R). `EMPTY_RIVER = 0xFFFF`. `add_discard` rebuilds the word from scratch; `add_meld` only sets gray+src+meld type on the *discarder's* slot.
* `players.pon[seat][type] = src<<2 | meld_slot` (`logic.py:1450`), cleared when the pon is upgraded to an added kan (`logic.py:1392`).

---

## 6. RNG / wall stream / reproducibility

* `init(key)` splits the key: `dealer_key, wall_key = split(key)`; dealer = `randint(dealer_key, (), 0, 4)`; the wall is dealt from `wall_key` (`logic.py:295-314`). So the dealer is **not** a function of the wall.
* One wall per *deal*: `_prepare_next_round_assets(state, rng, cfg)` = `Tile.from_tile_id_to_tile(jax.random.permutation(rng, TILE_IDS))` then `_apply_red_five_config`, the hand deal, `dora_indicators[0]=deck[9]`, `ura[0]=deck[8]` (if enabled), and `can_ron = v_can_win(init_hand)` (`logic.py:328-347`). It returns `(deck(136) int8, dora(5) int8, ura(5) int8, hands(4,37) int8, can_win(4,34) bool)`.
* It is a **pure function of the key** (only `state.constants` and the constant indicator index are read), which is why Hydra can pre-deal one deal ahead (`python/hydra3/mahjax_runtime.py:68-77,96-99`).
* `step(state, action, key)` requires a key and re-deals the next round from it on the step that ends a round (`common/env.py:96-108,141-142`). `env.step` computes the prepared assets on *every* step (even when not needed) but only the branching paths consume them; the state carries no RNG (`logic.py:295-302`).
* Hydra's contract: `root = fold_in(random.key(word0), word1)`, `state = init(fold_in(root, deal))`, `prepared = prepare(fold_in(root, deal+1))`, and `deal` increments exactly when `(round, honba)` changes without termination (`python/hydra3/mahjax_runtime.py:79-99,136-180`). "Wall stream" therefore means the sequence `permutation(fold_in(root, d))` for d = 0,1,2,…; `docs/NOTES.md:5` states walls are keyed by deal number, not by action count.
* **[INFERENCE]** `jax.random.permutation(key, arange(136))` is JAX's default threefry2x32-based permutation (argsort of uniform variates); bit-identical reproduction of a wall from a 64-bit key requires reimplementing that exact PRNG/permutation, not just any Fisher-Yates. **[UNKNOWN]** cross-JAX-version stability of `jax.random` (not documented in this repo).

---

## 7. `red_4p` half-game defaults used by Hydra

* Construction: `mahjax.make("red_4p", round_mode="half", order_points=[0, 0, 0, 0])` (`python/hydra3/mahjax_runtime.py:71`; same in `tests/engine_parity.py:45`, `tests/test_bc_stream.py:243`).
* `red_4p` ⇒ `game_config = RED = GameConfig()` = **all flags True**: `use_red_fives, allow_double_ron, enable_special_abortive_draw, enable_pao, enable_ippatsu, enable_kan_dora, enable_ura_dora` (`MJ/common/config.py:14-20`, `MJ/mahjong_4p/config.py:7`, `core.py:239-241`).
* `round_mode="half"` ⇒ `round_limit = 7` (South-4 is the last regular kyoku), `one_round=False`, `SUDDEN_DEATH_ROUNDS=4` ⇒ rounds 8-11 are the 西入 extra wind (`common/env.py:72-77`, `mahjong_4p/constants.py:44`).
* `order_points=[0,0,0,0]` ⇒ **no uma / no placement bonus**; final-score ranking still exists but adds 0 (`docs/NOTES.md:5`, `logic.py:1986-1993`).
* `round_end="auto"` default ⇒ no DUMMY phase, next kyoku is dealt inside the round-ending step (`common/env.py:78-79`, `logic.py:496-543`).
* `observe_type="dict"` default (`common/env.py:53`); `"2D"` raises (`common/env.py:60-61`).
* Starting scores 250 each (25,000), target 300 (30,000), 3 red fives, 136-tile wall, 14-tile dead wall, 4-kans-per-round cap.
* Env identity/version: `id` = `"red_4p"` unless `game_config == NO_RED` (`common/env.py:208-210`), `version` = `"beta"` (`common/env.py:212-213`), `num_actions` = 87 (`common/env.py:220-224`).

---

## 8. Termination, rewards, auto-reset

* `rewards` is **zeroed at the start of every step** (`jnp.where(step_count<0, state.rewards, zeros)`, `common/env.py:131-139`) and then whatever the action/transition paid is returned: riichi −10, ron/tsumo payments, noten/nagashi payments. The hanchan-end step additionally adds `final_score - round_state.score` (uma + kyotaku), (`logic.py:2140-2178`, `2170-2173`).
* `terminated` is set by: game end in `_start_next_round_or_end_game` (`logic.py:2170-2173`) or `_next_round`'s DUMMY path (`logic.py:2060-2138`), `one_round` mode (`common/env.py:161-165`), or an illegal action (`common/env.py:243-247`). `truncated` is never produced by MahJax; Hydra sets it for out-of-range/illegal actions (`python/hydra3/mahjax_runtime.py:137-145`).
* Stepping an already-terminal state is a no-op: the returned state is the **input** state with zeroed rewards (step_count is *not* incremented) (`common/env.py:156-160`).
* On the terminal state the acting seat's row is set all-TRUE (`common/env.py:182-187`), so "legal" means nothing at termination — consumers must gate on `terminated`.
* `auto_reset(step_fn, init_fn)` (`MJ/wrappers/auto_reset_wrapper.py:31-58`): on entry, if `terminated|truncated` → clear the flags and zero rewards, then step; on exit, if the new state is done → replace with a fresh `init(key2)` while **preserving** the new `terminated/truncated/rewards`. Key is split into `(key1=step, key2=init)`.
* A batch of N games is `jax.vmap` over the same functions; nothing in the engine is batch-shaped, and `init`/`step` take one key at a time (`common/env.py:80-108`).

---

## 9. Top 10 subtle behaviors a reimplementation is most likely to get wrong

1. **Riichi is two-phase.** `72` RIICHI only sets `riichi_declared` and replaces the mask with tenpai-preserving discards (`logic.py:1612-1633`, incl. the quirk that the drawn id is offered only if a duplicate remains). The stick is deducted, `riichi[]` set, ippatsu/double-riichi armed at the **next** transition via `_accept_riichi`, and the −1000 reward lands on that later step (`logic.py:1063-1111`).
2. **Kan-dora timing differs by kan type.** Closed kan flips immediately and advances the haitei line in `_kan`; open/added kan flips at the kanner's discard (or next kan). A robbed added kan must be scored *and reported* with the old indicators (`logic.py:1281-1296,1126-1138,747-748`).
3. **The haitei line moves.** `last_deck_ix` increases by one per kan, so `wall_remaining`, haitei and the exhaustive-draw point all shift; rinshan draws are never haitei and a rinshan tile is un-kannable once the live wall is empty (`logic.py:121-129,1227-1229`).
4. **The call window is sequential and deliberately hides information.** A seat that can ron is offered *only* RON/PASS; PON/kan is withheld while any other seat can ron; CHI additionally waits for any PON/kan. PASS is never written to `action_history`; RONs are written only after the window closes, in seat order from the discarder (`logic.py:1032-1052,436,1763-1770`).
5. **Two independent furiten sources with different lifetimes.** By own discard: recomputed on every own discard from own river. By pass: set on PASS *and* on a completed hand with no yaku that was never offered; cleared at the player's next draw/call **unless in riichi** (`logic.py:804-811,775-781,1395-1405,1063-1075`).
6. **`has_yaku/fan/fu` are a one-discard look-ahead cache.** At each discard the engine judges every seat's ron on the discard (column 0) and tsumo on `deck[next_deck_ix]` (column 1); the draw promotes column 1→0. The round-initial draw zeroes fan/fu because only tenhou/chiihou can happen (`logic.py:237-292,625-708,349-397`).
7. **Tenhou/chiihou is `fu == 0`.** Not a yaku id: fu=0 with fan=1 → `8000*fan`. Yakuman storage is `fan = count, fu = 0`, and yakuman suppresses ippatsu/double-riichi/rinshan/haitei/houtei/robbing-kan (`logic.py:1785-1810,1656-1671`, `yaku.py:366-374`).
8. **Abortive draws are player actions.** All five cases end with the mask `{85}` for every seat; the round only redeals when `85` is played, and it redeals with the *same dealer and honba+1* without setting `terminated_round` or paying anything (`logic.py:200-212,1902-1915`).
9. **Multi-ron accounting.** Payments are staged in `pending_rewards/pending_winners`; honba and kyotaku are paid once (first ron only); a third ron refunds everything and aborts; the final `current_player` is the farthest winner so the closed state doesn't leak who declined (`logic.py:1635-1761`).
10. **A single `step` can transition several events.** draw→abort, call→meld→discard mask, kan→chankan or rinshan, round-end→*next round already dealt with a fresh wall and the dealer's first draw applied* — so the returned state may be a different kyoku. Any port that models "one step = one event" will diverge on the very first round end (`logic.py:546-572`, `common/env.py:166-176`).

Honorable mentions: score unit is 100 points everywhere (`_win_score` uses `ceil`, `_noten_payments` uses floor division, `HONBA_PER_PAYER = 3//3 = 1`); dealing is contiguous 13-tile blocks from the wall tail; the red five is the *first* physical copy of each five; `_next_meld_player` breaks ties by lowest index except multi-ron (closest seat); the observation is fully seat-rotated and omits the mask.

---

## 10. Ambiguities, dead code, and places the preset is not self-consistent

1. **`melds` vs river `src` frame.** The observation docstring claims the meld `src` is "the OPPOSITE frame from the river channel" (`observation.py:96-101`), but the code passes the *same* value `_seats_after(last_player, caller) = (discarder − caller) mod 4` to both `Meld.init` and `River.add_meld` (`logic.py:1445-1456`, `meld.py:29-38`, `tile.py:134-166`). Treat the docstring as wrong; the encoding is identical.
2. **CHI comments in `action.py` are garbled** — `CHI_L_RED` is annotated `[4]5r6` and `CHI_M`/`CHI_M_RED` both `4[5r]6` (`action.py:28-33`). Trust the code: position = which member of the run is the called tile, `_RED` = consume the red five in hand (`hand.py:153-168,453-462`).
3. **Dead state fields:** `PlayerStateArrays.hand_ids` is never written (`state.py:38-40`; the `hand_ids` name at `logic.py:157` is a local); `RoundState.can_robbing_kan` is never read or written (`state.py:102`, `logic.py` uses the local `kan_declared` instead).
4. **Dead functions:** `_mask_after_discard` (`logic.py:880-910`) is not called anywhere (only `_mask_after_discard_no_chi` is, at `logic.py:786`); `Yaku.judge_other` (`yaku.py:646-684`) and `Yaku.judge_yakuman` (`yaku.py:687-748`) are unused by the env; `hand_counts_to_idx` (`observation.py:25-45`) is unused by the encoder.
5. **`_trigger_special_abortive_draw` sets `is_abortive_draw_normal=FALSE`** (`logic.py:204-212`) — a state in which the round is aborted but the similarly-named flag is false. Naming trap only; the KYUUSHU dispatch is the real transition.
6. **`round_mode="single"` reports `round_limit=7`** even though only one kyoku is played and no uma/final-score adjustment is ever applied (single-mode termination bypasses `_start_next_round_or_end_game`, `common/env.py:72-77,161-165`). Any consumer reading `round_limit` will see a half-game value.
7. **`_accept_riichi` sets rather than ORs** `riichi[l_p] = has_l_p_riichi_declared`, and re-sets `rewards` to only the riichi cost; this is safe only because the `already_riichi` branch returns the state untouched (`logic.py:1082-1111`). A port that calls it twice per step must keep that guard.
8. **`_kan` overwrites `last_player` with the kanner even when nobody can rob**, explicitly so the closed state cannot reveal whether a chankan was possible (`logic.py:1325-1332`). Consumers must not read `last_player` as "who discarded".
9. **`_discard`'s furiten-by-pass write happens before the four-kan mask reduction**, so a seat denied a ron only because of the four-kan rule is *not* made furiten by that path (it is by `missed_win` only when the hand had no yaku) (`logic.py:802-819`).
10. **`Yaku.score` overflows int32 for large fan** (`left_shift` of `min(fan,5)+2`, noted at `yaku.py:367-369`); the 13+-han cap path is safe, but a hand with `fu=0` and an absurd `fan` (not reachable in a real game) would wrap.
11. **`_prepare_next_round_assets` runs on every `env.step`**, not just round ends (`common/env.py:141-142`), so the "cost per step" in MahJax includes a wasted 136-element permutation; semantically it is dead work but it means the step key is consumed unconditionally (harmless: keys are pure inputs).
12. **`is_haitei` is overloaded**: it is the haitei/houtei flag but is also ORed with `is_abortive_draw_normal` at discard time (`logic.py:823`), so after the last discard it stays true; observation does not expose it, but masks and `_ron`'s `is_houtei` depend on it.
13. **Binary ground-truth tables are not in source.** `hand_cache.npz` (61036 uint32), `shanten_cache.npz` (2031250×9 uint32), `yaku_cache.npz` (1953125×3 uint32) under `MJ/_src/cache/` define the hand-completion, shanten and yaku-decomposition semantics. A reimplementation must either vendor these exact tables or prove its own algorithm matches, including the `argmax(han*200+fu)` pattern tie-break (`yaku.py:514-515`) and the base-5 packed-code layout (`hand.py:34-43`, `yaku.py:335-345`).
14. **`docs/NOTES.md:5` explicitly disclaims parity** between `red_4p` and RiichiEnv's Tenhou preset; the differences visible in code are: contiguous 13-block dealing, `MIN_LIVE_DRAWS_FOR_RIICHI=4` counted *after* the current draw (`logic.py:683-687`), 3000-point noten pool split by floor division, kan limit 4/round with a 4-kan abort only across ≥2 players, single yakuman for kazoe, and 3-han-equivalent double riichi only as riichi+1.

---

## 11. Files read (complete list)

`MJ/core.py`, `MJ/__init__.py`, `MJ/_src/struct.py`, `MJ/_src/types.py`, `MJ/common/{env,logic,hand,yaku,tile,meld,shanten,action,config,constants}.py`, `MJ/mahjong_4p/{env,state,observation,players,config,constants}.py`, `MJ/wrappers/auto_reset_wrapper.py`, `MJ/_src/cache/*` (sizes/keys), plus `python/hydra3/mahjax_runtime.py:39-213` and `docs/NOTES.md` for the Hydra-side preset/wall-stream contract. `mahjong_3p/*` and `ui/*` were only grepped (out of scope).
