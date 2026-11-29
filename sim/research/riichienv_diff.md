# MahJax `red_4p` vs `riichienv-core` 0.4.11 — rule and wire diff

**Scope.** The two engines hydra3 actually depends on:

- **MJ** = `/home/cachybtw/dev/hydra3/vendor/mahjax/mahjax` (MahJax 0.3.3 pinned at `d4ca79a`, env `red_4p`, `round_mode="half"`, `order_points=[0,0,0,0]` — `H3/tests/engine_parity.py:45`, `H3/python/hydra3/mahjax_runtime.py:71`).
- **RC** = `/home/cachybtw/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/riichienv-core-0.4.11`, driven as `GameState::new(2 /* Half */, false, Some(seed), 0, GameRule::default_tenhou())` — `H3/native/src/arena/game.rs:32`, `RC/src/rule.rs:34-46`.
- **H3** = `/home/cachybtw/dev/hydra3`, **SIM** = `/home/cachybtw/dev/hydra3-gpu-sim/sim`.

Citations are `path:line` relative to those roots. Every rule row in §1 was read from the cited lines. The `riichienv` **Python** wrapper (`riichienv-python/src/env.rs`) is **not** in the published crate and is not on this machine; the only such claims are flagged `[W]` in §8 and kept out of the verified tables. All rule claims below are from the Rust crate itself.

---

## 0. Bottom line

1. **Under Tenhou + half + red, the rule outcomes agree on almost everything users notice**: 25k/30k, E+S+W sudden death, honba 300, riichi 1000, kan-dora timing for scoring, five abortive draws, double ron with honba/kyotaku to the first winner, triple ron as a draw, nagashi as a mangan tsumo replacing noten, pao 50/50 ron and full-payer tsumo, kazoe capped at one yakuman, 3000 noten pool, kuikae forbidden, no ankan chankan except kokushi (disabled).
2. **The differences that remain are decision-tree and wire differences**, not table rules: simultaneous claim windows vs one-responder-at-a-time; an extra acknowledgement step after a special abortive draw in MJ; riichi as one action in RC vs two nodes in MJ; illegal actions penalised in RC vs terminating the episode in MJ; random initial dealer in MJ vs fixed seat 0 in RC; 82-id / per-seat-`Observation` / 74×34 wire vs 87-scalar / dict wire.
3. **Two genuine rule deltas exist** even under the Tenhou preset: (a) MJ lets a **closed, yaku-less hand declare tsumo** and scores it from fan 0, while RC requires a real yaku; (b) RC attributes **pao for an ankan** of a dragon/wind (its meld filter is `meld_type != Chi`), which MJ deliberately excludes. Both are rare but reachable.
4. **“Behaves the same as both” cannot mean one byte-compatible environment.** It means one canonical rule/state core parameterised by a `RuleConfig`, plus two schedulers (sequential vs simultaneous claim protocol) and two encoders. Section 4.3 gives the concrete exposure plan; Section 10 is the final recommendation.

---

## 1. Rule table (the requested dimensions)

Legend: **equal** = same user-visible outcome under the two pinned configs; **config** = expressible as a rule flag on a shared core; **adapter** = differs only in wire/scheduling; **real** = a genuine behavioural difference.

| Dimension | MahJax `red_4p` half | RiichiEnv 0.4.11 half + `default_tenhou` | Verdict |
|---|---|---|---|
| **Game length** | East+South, then 4 sudden-death rounds (西1–西4), early stop at 30 000. `round_limit = 2*4-1 = 7` (`MJ:common/env.py:70`), `SUDDEN_DEATH_ROUNDS = 4` (`MJ:mahjong_4p/constants.py:44`); end test `_is_game_end` (`MJ:common/logic.py:1995-2017`): tobi, or `round>=7 && (deal passes \|\| dealer top) && max>=300`, or last extra round and dealer does not continue. | Same rotation. `GameSubMode::Half = 2` (`RC:src/state/game_mode.rs:5-8`); `_advance_round` (`RC:src/state/mod.rs:1611-1690`): tobi at `:1619`; agari-yame at `:1634-1645`; after S4 (`next_round_wind>=2`) end if `max>=30000 \|\| next_round_wind>2` (`:1680-1687`). | **equal** |
| **Starting score** | 25 000 (`MJ:mahjong_4p/constants.py:25`), carried in hundreds (`score=250`, `MJ:mahjong_4p/state.py:86`) | 25 000 (`RC:src/state/game_mode.rs:34-36`, asserted `:69-72`) | **equal**, unit ×100 |
| **Return / target** | 30 000 (`MJ:mahjong_4p/constants.py:26,34`; used `MJ:common/logic.py:2015`) | 30 000 hard-coded in the end test (`RC:src/state/mod.rs:1640,1673,1684`) | **equal** |
| **Red fives** | On by default (`use_red_fives=True`, `MJ:common/config.py:14`); wall ids 16/52/88 mapped to faces 34/35/36 (`MJ:common/logic.py:115-119`; ids `MJ:common/constants.py:9-11`), 37-face hand (`:8`) | Always on: wall is `0..136` (`RC:src/state/wall.rs:36-42`, `RC:src/types.rs:7`); evaluator counts 16/52/88 (`RC:src/hand_evaluator.rs:24-30`); **no flag** in `GameRule` (`RC:src/rule.rs:10-25`) | **config** (MJ can disable; RC can only via injected wall) |
| **Uma / placement** | `order_points` default `[0,0,0,0]` (`MJ:common/env.py:76`), added only at game end (`_final_score`, `MJ:common/logic.py:1986-1992`); units are 100 pts | No uma anywhere in `GameState` (`RC:src/state/mod.rs:31-90`); only raw `score`; end game awards the riichi pot, not placement (`:2129-2146`); tests assert raw scores only (`RC:tests/match_end.rs:20-40`) | **config / adapter** (apply outside the core; hydra3 does not) |
| **Rank tie-break** | Sort by `(-score, init_wind)` (`_rank_order`, `MJ:common/logic.py:1981-1983`) — the seat that **started as dealer** wins ties | Sort by `(score, Reverse(seat))` (`RC:src/state/mod.rs:2136-2141`); tests assert the earlier absolute seat wins (`RC:tests/match_end.rs:163-174`) | **equal in a game that starts at seat 0**; in MJ the initial dealer is random, so the portable rule is “initial dealer wins ties” |
| **Honba** | 300/honba (`MJ:mahjong_4p/constants.py:27,36-38`); ron +300 winner (`MJ:common/logic.py:1663-1664`), tsumo +100 per payer (`:1815-1818`, `:1954-1969`); incremented on any draw or dealer continuation (`:2054`) | Same amounts (`RC:src/score.rs:57-67`); incremented on renchan and non-renchan draws (`RC:src/state/mod.rs:1651-1658`); abortive draws pass `is_renchan=true` through the same path (`:2004-2012`) | **equal** |
| **Riichi stick** | 1000 (`MJ:mahjong_4p/constants.py:28,35`), deducted at acceptance (`MJ:common/logic.py:1063-1105`); pool to the first ron (`:1676-1678`) or the tsumo winner (`:1830-1831`); leftover to top at game end (`:1992`) | 1000 deducted in `_accept_riichi` (`RC:src/state/mod.rs:1561-1576`); pool to first ron / tsumo winner (`:1030-1036`, `:850-853`); leftover to top at end (`:2132-2143`) | **equal** |
| **Kan-dora timing** | Closed kan flips the indicator **before** the rinshan draw (`MJ:common/logic.py:1291-1295`); open/added kan defers to the kanner's discard or next kan (`:1126-1157`, `:734-748`); ura is the tile below (`:139-152`); indices `deck[9-2k]`, `deck[10+n]` (`MJ:mahjong_4p/constants.py:52-58`) | Rinshan tile is popped **first**, then pending doras, then the ankan indicator (`RC:src/state/mod.rs:1494→1524-1528→1542-1543`); daiminkan/kakan increments `pending_kan_dora_count` and reveals at the kanner's discard (`:1352-1356`) or next kan; indices `tiles[4+2k-rinshan]` / ura `tiles[5+2k-rinshan]` (`:2079-2105`) | **equal for scoring**; **adapter** for MJAI/event order (see §3.4) |
| **Abortive draws** | Kyuushu (action 85) **is** gated by `enable_special_abortive_draw` (`MJ:common/logic.py:701-706`); four winds at the dealer's second draw (`:214-224`, `:584-590`); four riichi when all `riichi` (`:585-589`); four kans when total≥4 and ≥2 players (`:226-234`, `:812-822`); triple ron on the 3rd declared RON (`:1700-1703`) | Kyuushu as `KyushuKyuhai` gated by first turn / no calls / ≥9 terminal types (`RC:src/state/legal_actions.rs:225-250`; trigger `RC:src/state/mod.rs:441`); four winds/four riichi/four kans in `abortive_draw_reason` (`:2043-2078`); triple ron in the ron branch (`:947-950`) | **equal outcomes**; **adapter** for the extra MJ acknowledgement node (see §3.3) |
| **Double ron** | Sequential RON/PASS in seat-distance order (`MJ:common/logic.py:973-991`, `:1032-1061`); both rons paid, honba+kyotaku only to the first (`:1663-1678`); settlement `:1735-1763` | Simultaneous claims; all rons paid after sorting by distance (`RC:src/state/mod.rs:947-1010`); honba/kyotaku only first (`:970-978`, `:1030-1036`) | **equal payouts**, **adapter** protocol |
| **Triple ron** | Draw + renchan; requires three actual RON declarations (`MJ:common/logic.py:1700-1703`), gated by `enable_special_abortive_draw` | Draw + renchan iff `sanchaho_is_draw` (Tenhou `true`, `RC:src/rule.rs:43`), triggered by `ron_claims.len() >= NP-1` (`RC:src/state/mod.rs:947-950`) | **equal under Tenhou**; RC can also pay all three (`sanchaho_is_draw=false`) |
| **Nagashi mangan** | Flag starts true (`MJ:mahjong_4p/state.py:62`), cleared on a non-terminal discard (`MJ:common/logic.py:757-762`) and when a discard is called (`:1407-1473`, `:1475-1505`); on exhaustive draw replaces noten payments with a mangan tsumo, no honba (`:1845-1868`, `:1888-1900`); renchan still by dealer tenpai (`:2019-2025`) | `nagashi_eligible` starts true (`RC:src/state/player.rs:57,78`), cleared on a non-terminal discard (`RC:src/state/mod.rs:1385`) and on a called discard (`:1150`); pays each winner a mangan tsumo, no honba, replaces noten (`:1909-1940`); renchan by dealer tenpai (`:1987-1991`); exact deltas in `RC:tests/exhaustive_draw_deltas.rs:186-210` | **equal** |
| **Pao** | Derived at win time from **open** sets only: pon/open-kan, or added kan with `src != 0`; closed kan excluded (`MJ:common/logic.py:1917-1949`); ron: liable pays `score/2 + honba` (`:1672-1673`); tsumo: liable pays the winner's whole collection (`:1826-1827`); gated by `enable_pao` (`:1675,1829`) | Stored per yaku at call time: pon/daiminkan of 3rd dragon / 4th wind (`RC:src/state/mod.rs:1236-1255`), also in `_resolve_kan` (`:1462-1481`); ron `total_yakuman_val*unit/2 + honba` when `yakuman_pao_is_liability_only=false` (Tenhou, `RC:src/rule.rs:41`; `RC:src/state/mod.rs:1074-1082`); tsumo full amount (`:812-818`) | **equal Tenhou payments**; **real residual** on ankan (see row below) |
| **Pao + ankan** | Closed kans never create liability (`is_open_set` requires `srcs != 0`, `MJ:common/logic.py:1925-1931`) | Meld filter is `meld_type != Chi`, which **includes Ankan** (`RC:src/state/mod.rs:1236-1242`, `:1462-1468`) | **real** (rare): RC can assign pao when one dragon/wind set is a closed kan |
| **Kazoe yakuman** | Any fan ≥13 scores 8000 base (`SCORES`, `MJ:common/yaku.py:32-35`, `:365-374`) — single yakuman; multiple yakuman stack because yakuman uses `8000*fan` with `fu==0` | Kazoe explicitly capped at 13 han for scoring (`RC:src/hand_evaluator.rs:143-147`); `calculate_score` then gives 8000 (`RC:src/score.rs:18-32`); yakuman stack as `13*yakuman_count` (`RC:src/yaku.rs:1066-1069`) | **equal** (single kazoe, stacked true yakuman) |
| **Double-yakuman patterns** | Always single: “pure” variants are separate mutually-exclusive flags (`MJ:common/yaku.py:596-614`), each worth 1 (`:154-167`) | Pattern is counted double, then capped back to 13 han in `step` unless the rule flag is set; Tenhou sets all four false (`RC:src/rule.rs:37-40`; cap `RC:src/state/mod.rs:776-806`, `:1005-1035`) | **equal under Tenhou**; RC can enable doubles (MjSoul), MJ cannot |
| **Noten penalty** | 3000 pool, integer split, nothing when 0 or 4 tenpai (`MJ:common/logic.py:1872-1886`; `MJ:mahjong_4p/constants.py:40`) | 3000 pool, integer split, same zero cases (`RC:src/state/mod.rs:1942-1952`) | **equal** (3000 divides by 1..3) |
| **Dealing order** | 13 contiguous tiles per player from the **end** of the shuffled deck, `deck[-52:].reshape(4,13)` (`MJ:common/logic.py:154-163`); dealer's 14th is `deck[83]` (`:349-397`, `MJ:mahjong_4p/constants.py:55`) | 4-4-4 round-robin starting at the dealer, then 1 each, then the dealer's 14th (`RC:src/state/mod.rs:1779-1800`, `:1856-1861`) | **different physical mapping of the same uniform shuffle**, same distribution |
| **Dead-wall layout** | Dead wall is `deck[0..14)`; rinshan `deck[10+n]`; dora `deck[9-2k]`, ura `deck[8-2k]`; live draws walk down 83→14 (`MJ:mahjong_4p/constants.py:52-58`; `MJ:common/logic.py:131-152`) | `tiles` is the reversed shuffle; dead wall is the **tail** `tiles[0..14]` = `shuffle[122..136)`; rinshan `tiles.remove(0..3)`; dora `tiles[4+2k-rinshan]`, ura `tiles[5+2k-rinshan]`; live draws pop the tail (`RC:src/state/wall.rs:22-66`; `RC:src/state/mod.rs:1494,1801,2079-2105`) | **structurally the same 4+5-pair dead wall**, **mirrored position and different pairing offsets**; matters only for injected walls/replays |
| **Initial dealer** | Random: `jax.random.randint(dealer_key, (), 0, 4)`, `init_wind`/`seat_wind` rotated (`MJ:common/logic.py:295-312`, `:399-403`) | Fixed seat 0: `GameState::new` calls `_initialize_round(0, round_wind, …)` (`RC:src/state/mod.rs:98-170`) | **real** for seat-indexed policies |
| **Illegal action** | `is_illegal = ~legal_action_mask[action]`; episode terminates, actor −1, others +1 (`MJ:common/env.py:139-141`, `:225-247`) | Each action validated; failure sets `last_error` and triggers `ryukyoku` with a mangan penalty, then the round advances (`RC:src/state/mod.rs:331-400`, `:1954-1985`) | **real and fundamental** |
| **Kuikae** | Forbidden: pon forbids the called type; chi forbids called type and the `t±3` suji (`MJ:common/logic.py:912-928`, `:1455-1473`, `:1510-1525`; `MJ:common/meld.py:184-202`) | Forbidden (`RC:src/rule.rs:45`): same pon rule; chi `t±3` with edge guards (`RC:src/state/legal_actions.rs:329-420`; `RC:src/state/mod.rs:1258-1285`) | **equal under Tenhou**; RC can disable |
| **Chankan on ankan** | Only added kan opens a robbing window; closed/open kans are not ronnable (`MJ:common/logic.py:1300-1320`) | Kakan always robbable; ankan only for kokushi if `allows_ron_on_ankan_for_kokushi_musou` (Tenhou `false`, `RC:src/rule.rs:36`; `RC:src/state/mod.rs:470-540`) | **equal under Tenhou** |
| **Kan limit** | 4 per round (`MJ:common/constants.py:14`; `MJ:common/logic.py:226-229`) | 4 per round (`RC:src/state/legal_actions.rs:150-200`); four-kan draw needs ≥2 players (`RC:src/state/mod.rs:2062-2068`) | **equal** |
| **Yaku gate** | Ron: `has_yaku \| haitei` (`MJ:common/logic.py:876,905`). Tsumo: `can_tsumo & (is_hand_concealed \| can_after_kan \| is_haitei \| has_yaku)` (`:697-699`); `_tsumo` never re-checks a yaku (`:1772-1843`) — **a closed yaku-less hand can tsumo and is scored from fan 0** | `is_win = (has_yaku \|\| yakuman_count>0) && han>=1`, with dora/aka/ura excluded from `has_yaku` (`RC:src/hand_evaluator.rs:157-165`); used for both tsumo and ron legals (`RC:src/state/legal_actions.rs:38-66`, `:281-300`) | **real** |
| **Furiten** | By discard and by pass; by-pass cleared on own draw **or call**, kept under riichi (`MJ:common/logic.py:1063-1075`, `:574-610`, `:1527-1560`); set even for a shape-only missed win (`:803-808`) | `missed_agari_doujun` cleared on own **discard** (`RC:src/state/mod.rs:1390`), `missed_agari_riichi` permanent (`:907-910`); shape-only missed win sets it (`:1396-1402`, `:324-326`) | **equivalent**, one-node timing difference |
| **Score units** | Hundreds (`MJ:mahjong_4p/state.py:86`; `MJ:mahjong_4p/constants.py:33-38`) | Points (`RC:src/state/game_mode.rs:34-36`) | **adapter** (×100) |

---

## 2. Wire and API shapes

### 2.1 Action spaces

| | MahJax | RiichiEnv 0.4.11 |
|---|---|---|
| Size | **87** (`Action.NUM_ACTION`, `MJ:common/action.py:39`) | **82** (`RC:src/action.rs:11`), but ids 34–36 are unused by `encode()` |
| Discard | 0–36: 37 red-aware faces; `TSUMOGIRI=71` discards `last_draw` (`MJ:common/action.py:19-23`; `MJ:common/logic.py:748-750`) | `tile/4` → 0–33; red vs plain collapses to the same id (`RC:src/action.rs:174-180`); tsumogiri is not an action, it is the `tsumogiri` bool on a discard (`RC:src/action.rs:96-106`) |
| Self kan | 37–70 (`37 + tile_type`) | 42–78 (`42 + tile_type`), shared by ankan/kakan/daiminkan (`RC:src/action.rs:217-231`) |
| Riichi | 72 (separate node) | 37 (one action; may or may not carry the discard tile — `RC:src/action.rs:185`, `RC:src/state/mod.rs:420-460`) |
| Tsumo / ron | 73 / 74 | 79 (shared) (`RC:src/action.rs:236`) |
| Pon | 75 (plain) / 76 (red) | 41 (`:217`) |
| Open kan | 77 | 42–78 (`:220`) |
| Chi | 78–83, six red-aware variants | 38–40 (low/mid/high), red not distinguished (`:186-215`) |
| Pass / kyuushu / dummy | 84 / 85 / 86 | 81 / 80 / — (`:236-238`) |

**Legality is represented differently.** MJ materialises a boolean mask of all 87 actions for the seat to act (`EnvState.legal_action_mask`, `MJ:mahjong_4p/state.py:112`), plus all four rows in `players.legal_action_mask` (`:41`). RC materialises a `Vec<Action>` per seat on demand (`_get_legal_actions_internal`, `RC:src/state/legal_actions.rs:11`), returns it inside the `Observation`, and has no packed mask in the crate. The 82-id view is produced by `Action::encode`/`Observation::find_action` (`RC:src/action.rs:174-240`; `RC:src/observation/mod.rs:118-148`).

### 2.2 Step contract

**MJ** (`MJ:common/env.py:100-140`): `step(state, action:int, key)`. One scalar action for `state.current_player`; `key` is mandatory because a step that ends a round deals the next wall from it. Claim resolution is **sequential**: after a discard the mask is narrowed by `_claims_open_to` (`MJ:common/logic.py:1032-1061`) so that

- a player who can RON is offered **only RON/PASS**;
- PON is withheld while any other player can RON;
- CHI is withheld while any other player can RON or PON;
- the tile is passed to the next claimer only after a PASS (`_pass`, `:1527-1560`).

**RC** (`RC:src/state/mod.rs:331`): `step(&HashMap<u8, Action>)`. Every responder in `active_players` submits its answer **in the same call**; an absent responder is a pass; priority is applied at resolution (ron > pon/daiminkan > chi, ties by ascending seat in `active_players`) (`:922-1010`, `:1145-1260`). `Phase::WaitAct` vs `WaitResponse` is the only phase state (`RC:src/action.rs:33-36`).

Consequences that matter for a shared core:

1. RC produces **more decision nodes**: a seat that can PON but not RON is asked for an answer even when another seat can RON; the pon is then discarded at resolution (`:936-1000`). MJ never asks that seat.
2. RC can express “all responders answered” as one transition; MJ needs one transition per responder.
3. MJ's `PASS` is public in the step count but not in `action_history` (`MJ:common/logic.py:416-438`); RC has no per-round action history in the crate, only MJAI events.

### 2.3 Observations

| Feature | MahJax (`MJ:mahjong_4p/observation.py:47-372`) | RiichiEnv (`RC:src/observation/mod.rs:24-63`, `RC:src/state/mod.rs:189-260`) |
|---|---|---|
| Frame | self-relative `[self, +1, +2, +3]` (`:160`) | fields carry absolute player ids; `rel_order()` = `[self, +1, +2, +3]` (`RC:src/observation/mod.rs:135-140`) |
| Own hand | 34 counts + `is_red` (`:166-174`) | physical 136-ids, `hands[self]` only (`RC:src/state/mod.rs:191-198`) |
| Opponent hands | absent | masked to empty vectors (`:191-198`) |
| Melds | `(3,4,4)` `[action, called_tile, src]`, all seats (doc `:108-120`) | `[Vec<Meld>;4]` with `tiles/opened/from_who/called_tile` (`RC:src/types.rs:98-105`) |
| Discards | not a dict key (recoverable from `action_history` only) | `discards[4]` + last-4 channels in the encoder |
| Dora | 5 slots, `-1` hidden (`:333`) | `Vec<u8>` of revealed indicators |
| Scores | self-rotated, hundreds (`:317`) | absolute, points (`RC:src/state/mod.rs:236-238`) |
| Wall | `wall_remaining` (`:327-332`) | no direct field; encoder channel 30 estimates from visible tiles (`RC:src/observation/encode.rs:88-105`) |
| Shanten | `shanten_count`, `discard_shanten`, `discard_can_win` (`:186-208`) | not exposed; `waits`, `is_tenpai` instead (`RC:src/state/mod.rs:220-228`) |
| Furiten | `furiten` bool (`:226`) | **not in `Observation`**; hydra3 derives it from `missed_agari_*` (`H3/native/src/arena/game/history/observation.rs:56-66`) |
| Action history | `(3,200)` per round (`MJ:common/logic.py:416-466`) | none in the crate; per-seat incremental MJAI JSON (`new_events`, `RC:src/observation/mod.rs:150`) |
| Last draw | masked unless the observer can act on it (`:210-224`) | `drawn_tile` is passed to **every** seat's observation (`RC:src/state/mod.rs:249-256`); during a chankan window this can expose the declarer's draw |
| Legal actions | 87-bit mask | `Vec<Action>` only for the seat that must act (`RC:src/state/mod.rs:200-208`) |
| Tensor form | dict of arrays (26 keys) | optional 74×34 f32 `encode()` (`RC:src/observation/python.rs:461-493`; channel list `RC:src/observation/encode.rs:13-289`), plus extended encoders |

Two observation hazards worth recording:

- **MJ's `can_win` is stale after pon/chi** (not refreshed in `_pon`/`_chi`; documented at `MJ:mahjong_4p/observation.py:94-97`). RC recomputes waits on every `get_observation` (`RC:src/state/mod.rs:220-227`), so the two disagree at post-call discard nodes.
- **RC's `get_observation` mutates state**: it advances `player_event_counts[pid]` and drains the per-seat event log (`RC:src/state/mod.rs:209-219`). Snapshotting twice for the same seat gives different `new_events`. Do not copy this side effect into a batched GPU observation path.

### 2.4 Round transition and terminal surface

- MJ with `round_end="auto"` deals the next round inside `step` (`MJ:common/env.py:196-210`); `step_count` is hanchan-global. RC sets `needs_initialize_next_round` and requires a follow-up `step({})` to initialise (`RC:src/state/mod.rs:336-339`, `:1581-1606`; hydra3's `advance_rounds`, `H3/native/src/arena/game.rs:143-155`). This is a scheduler detail, but it changes the number of native calls per round.
- MJ termination: `terminated` plus `rewards`; final `score` includes uma and the riichi pot (`MJ:common/logic.py:1986-1992`, `:2140-2182`). RC termination: `is_done`, raw `players[*].score`, `round_end_scores` (`RC:src/state/mod.rs:2129-2160`).

### 2.5 MJAI log

RC emits a full MJAI event stream (`mjai_log`, `_push_mjai_event`, `RC:src/state/mod.rs:2166+`), including `start_game/start_kyoku/tsumo/dahai/reach/reach_accepted/chi/pon/daiminkan/ankan/kakan/dora/hora/ryukyoku/end_kyoku/end_game`. MJ has no MJAI stream in the env; hydra3's bridge re-synthesises events from the log and the applied canonical actions (`H3/native/src/arena/game/history.rs:45-140`). Any log-order parity claim must account for the ankan order difference in §3.4.

---

## 3. Decision-tree differences (not table rules)

These are the places where “same rules” still yields different trajectories, masks, or step counts. They are the real adapter boundary.

### 3.1 Claim protocol

MJ serialises claims with an information-hiding gate: a RON candidate is prompted RON/PASS and nothing else; lower calls wait (`MJ:common/logic.py:1032-1061`). RC collects every responder's full legal set simultaneously and applies priority afterwards (`RC:src/state/mod.rs:922-1010`). Same final outcome for a fixed policy *if* the policy is deterministic given the observation, but the decision nodes, the legal sets, and therefore the learned policy differ.

### 3.2 Riichi

MJ: `RIICHI` (72) is a node, then a second node offers only tenpai-preserving discards (`_riichi`, `MJ:common/logic.py:1612-1633`). RC: `Riichi` is one action; with `tile=None` it enters `riichi_stage` and the following discard node is restricted to tenpai-maintaining tiles (`RC:src/state/legal_actions.rs:68-90`); with `tile=Some` it commits the discard in the same step (`RC:src/state/mod.rs:420-460`). The hydra3 adapter deliberately uses the two-step form (`H3/native/src/arena/game/actions.rs:100-160`).

### 3.3 Special abortive draw acknowledgement

MJ sets every player's mask to `KYUUSHU` only and requires one more action to deal the next round (`_trigger_special_abortive_draw`, `MJ:common/logic.py:200-206`; dispatch `:516-543`; `_special_next_round`, `:1902-1911`). RC settles and advances the round inside the same `step` (`RC:src/state/mod.rs:1876-2015`). This is **+1 decision per special abortive draw** in MJ, including player-initiated kyuushu. A shared core should leave the round ended and let the MJ scheduler insert the acknowledgement node.

### 3.4 Ankan dora vs rinshan ordering

MJ flips the ankan indicator inside `_kan` before the rinshan draw (`MJ:common/logic.py:1291-1295`), so its MJAI/observation order is `dora → tsumo`. RC draws the rinshan tile first (`RC:src/state/mod.rs:1494`) and reveals immediately after (`:1542-1543`), so its log order is `tsumo → dora`. Scoring is identical because the win decision follows both. Only event-stream and mid-window observation parity are affected.

### 3.5 Illegal actions

MJ terminates the episode (`MJ:common/env.py:225-247`). RC penalises and continues: offender dealer pays 12 000 (others +4 000 each) or offender non-dealer pays 8 000 (dealer +4 000, other non-offenders +2 000 each), then renchan (`RC:src/state/mod.rs:1954-1985`). RC also lets an illegal action end the *round* rather than the game. This cannot be a single shared transition without a rule switch; hydra3 avoids it by validating before stepping (`H3/native/src/arena/step.rs:20-55`).

### 3.6 Kan-dora pending state

MJ tracks pending open/added-kan doras by comparing `n_kan_doras` with the kan count and re-flips on the next kan or discard (`MJ:common/logic.py:1126-1157`, `:734-737`). RC uses an explicit counter (`pending_kan_dora_count`) with the same observable timing (`RC:src/state/mod.rs:1524-1528`, `:1544-1545`, `:1352-1356`). Equivalent, but the intermediate state representation differs; do not compare it field-by-field across engines.

### 3.7 Ryukyoku and noten/nagashi ordering

Both compute nagashi first and replace noten payments (`MJ:common/logic.py:1845-1868`; `RC:src/state/mod.rs:1909-1952`), and both decide renchan from dealer tenpai regardless of nagashi (`MJ:common/logic.py:2019-2025`; `RC:src/state/mod.rs:1987-1991`). RC additionally suppresses the noten loop when any nagashi winner exists (`:1915-1940`), which is what MJ's `where(any nagashi, nagashi_payments, noten_payments)` does (`:1852-1857`). Equal.

---

## 4. What “behaves the same as both” can concretely mean

### 4.1 The three layers

**L0 — table/state law (share 100%).** Wall, draws, hands, melds, discards, riichi/furiten, yaku/fu/score, honba/kyotaku, round and game progression. Every rule in §1 marked *equal* lives here.

**L1 — rule configuration (share with flags).** A single struct can express both presets and the MjSoul preset:

```cpp
struct RuleConfig {
  // length and payments
  GameLength length;            // Single | East | Half
  int starting_score;           // 25000
  int target_score;             // 30000
  int noten_pool;               // 3000
  int honba_bonus;              // 300
  int riichi_bet;               // 1000
  std::array<int,4> uma;        // MJ order_points, applied at end only
  // tiles and dora
  bool red_fives;               // MJ true; RC effectively true
  bool kan_dora, ura_dora;      // both true
  // claims and special hands
  bool allow_double_ron;        // MJ gates all multi-ron; RC has no such flag
  enum { Draw, PayAll } sanchaho;
  bool kuikae_forbidden;        // true
  enum { Off, TenhouSplit, LiabilityOnly } pao;
  bool chankan_on_ankan_kokushi; // RC false under Tenhou, true under MjSoul; MJ always false
  struct { bool chuuren, suuankou_tanki, kokushi13, daisuushii; } double_yakuman;
  bool special_abortive_draw;   // MJ also gates kyuushu with this
  bool ippatsu;
  bool dealer_first_discard_is_tedashi;
  bool allow_yakuless_closed_tsumo; // MJ true; RC false  <-- real delta
  // end conditions
  bool tobi, agari_yame;
  enum { InitialDealer, SeatIndex } rank_tiebreak;
};
```

**L2 — wire/scheduler (irreducibly per-engine).**

| Concern | MahJax adapter | RiichiEnv adapter |
|---|---|---|
| Action encoding | 87-id scalar | 82-id `Action`/JSON map |
| Claim scheduling | one responder, priority-gated | simultaneous window |
| Riichi | two nodes | one action (two-step optional) |
| Special abortive draw | +1 `KYUUSHU` node | no extra node |
| Illegal action | terminate episode | penalty + ryukyoku (or pre-validated) |
| Observation | 26-key dict, self-relative | `Observation` object or 74×34 tensor, absolute ids |
| Initial dealer | random, `init_wind` rotates | fixed seat 0 |
| Wall mapping | dead wall at low indices, hands at high | dead wall at high indices, hands at low |
| MJAI | none in env | full log |
| Units | hundreds | points |

### 4.2 Which differences cannot be “one core, no adapters”

- **Claim protocol** is not a rule; it is an interaction protocol. A single core can expose `phase`, `pending_claims[4]`, and a `claim_priority`; each scheduler then either prompts one seat (MJ) or collects a map (RC). Trying to force one protocol makes one engine's observations lie about which calls are available.
- **Abortive-draw acknowledgement** is a scheduler node, not a rule. A core that auto-advances cannot present MJ's `KYUUSHU`-only mask.
- **Illegal-action policy** changes who pays and whether the game continues; it must be explicit, not implicit in the transition function.
- **Observation shapes** cannot be unified: MJ's dict is a self-relative feature set with shanten; RC's is an absolute-id object with waits and an optional 74-channel tensor.
- **Wall assignment** can be unified only by storing a canonical wall and applying each engine's dealing/dead-wall map in the adapter; otherwise a shared RNG can never reproduce both.

### 4.3 Recommended exposure for the C++/CUDA core

1. **Keep the MahJax-shaped state as the canonical core.** It is already the GPU-friendly layout (`SIM/include/h3sim/state.hpp`, `round.hpp`) and matches MJ bit-for-bit (`SIM/tests/parity_mahjax.py:214-303`). Do not reshape it into RC's `Vec`-heavy `GameState`.
2. **Make the rule set a compile-time template parameter**, not a per-game runtime struct, on the hot path: `template <RuleSet R> struct Engine`. Rules change masks and transitions; a uniform branch per rule would tax every decision. Instantiate `MahjaxTenhou` and `RiichienvTenhou` (and optionally `MjSoul`) at build time; the Python binding selects one.
3. **Keep a canonical `Action` struct in the core** (`kind`, physical tile, consumed ids, source seat) and derive both wire ids as pure functions: `to_mahjax_id()` and `to_riichienv_id()`. Never store the wire id in the state.
4. **Split the claim window into data + scheduler.** Core exposes `claim_mask[4]`, `claim_source`, `claim_target`, `claim_priority`. Scheduler A reproduces `_claims_open_to` exactly (MJ); scheduler B collects one action per responder and applies RC's resolution. The CUDA batch already implements A; B is a host-side loop or a second kernel variant.
5. **Two observation encoders, one canonical view.** Keep a `PublicView`/`SeatView` struct with everything both wires need (including furiten and legal actions), then `encode_mahjax_dict()` and `encode_riichienv_tensor()`.
6. **Illegal-action policy as an explicit `RuleSet` member.** `Terminate` for MJ, `PenaltyRyukyoku` for RC, `Prevalidated` for hydra3-style harnesses.
7. **Abortive-draw ack only in the MJ scheduler**, not in the core transition.
8. **Wall as a first-class object** with `deal_mahjax()` / `deal_riichienv()` and a documented index map, so oracle fixtures can inject the same 136-tile sequence into either engine.
9. **Units at the boundary**: the core should use points (or a documented fixed unit); MJ's encoder divides by 100, RC's uses points directly. Keep the internal unit unambiguous — hydra3 already chose hundreds to match MJ; RC's adapter must multiply.

---

## 5. What hydra3's Rust adapter already normalises (and what is left)

### 5.1 Normalisations present

| Normalisation | Where |
|---|---|
| Buffers a simultaneous claim window into one answer per responder, then one engine `step` | `H3/native/src/arena/game/window.rs:1-10`, `:22-110` (`sync_window`, `apply_window`) |
| Queries responders in ascending seat order and dedups | `window.rs:36-48` |
| Expands RC's single `Riichi` action into declaration + discard, matching MJ's two nodes | `H3/native/src/arena/game/actions.rs:91-148` |
| Duplicates a discard equal to the drawn tile into `Discard` + `Tsumogiri` | `H3/vendor/hydra2/crates/bridge/src/rl/actions.rs:264-290` (`expand_engine_legals`) |
| Kakan carries a mandatory prior-pon reference and checks the missing tile | `H3/vendor/hydra2/crates/bridge/src/rl/actions.rs:226-262` |
| Canonical ids preserve red identity (physical 16 vs 17), recovering what RC's 82-encoder loses | `H3/vendor/hydra2/crates/bridge/src/rl/actions.rs:431-450` (`red_and_plain_fives_hold_distinct_ids`) |
| Legal-view id sort + duplicate rejection (arena); census dedup/mask + phase gate (bridge) | `H3/native/src/arena/game/actions.rs:150-165`; `H3/vendor/hydra2/crates/bridge/src/rl/actions.rs:296-310`, `:389-410` |
| Terminal outcome with RC's absolute-seat tie-break | `H3/native/src/arena/game.rs:117-140` |
| Advances `needs_initialize_next_round` with an empty `step` | `game.rs:143-155` |
| Pre-validates every chosen id against the stored legal view, so RC's penalty path is never exercised | `H3/native/src/arena/step.rs:20-55` |

### 5.2 Residual differences

1. **Claim windows still ask too much.** `sync_window` builds responders from `active_players` and `legal_view` returns the full engine legal set (`window.rs:36-48`; `actions.rs:20-52`). A seat that can pon but not ron is therefore asked even when another seat can ron — MJ would hide the pon behind the ron candidate (`MJ:common/logic.py:1032-1061`). This yields extra decision nodes and a different action distribution; the engine silently drops the pon at resolution (`RC:src/state/mod.rs:936-1000`).
2. **No abortive-draw acknowledgement node.** RC advances inside the step (`RC:src/state/mod.rs:2010-2015`), and the census kind `AcceptAbortiveDraw` is never produced by the bridge: it exists in `canonical_from_engine` and `phase_allows`, but `engine_matches_canonical` ends in `_ => false` (`H3/vendor/hydra2/crates/bridge/src/rl/actions.rs:194-200`, `:307-310`, `:315-355`). MJ expects one (`MJ:common/logic.py:516-543`).
3. **Fixed dealer.** `GameState::new(2, …, 0, …)` always starts at seat 0 (`H3/native/src/arena/game.rs:32`); MJ samples the dealer (`MJ:common/logic.py:303-324`). The adapter's rank tie-break is absolute-seat, which is equivalent to “initial dealer” only because RC never rotates the start.
4. **No uma.** `outcome_row` returns raw scores and solved ranks (`game.rs:117-140`); MJ's `_final_score` adds `order_points` (`MJ:common/logic.py:1986-1992`).
5. **RC's stricter yaku gate.** The adapter inherits RC's `is_win` check (`RC:src/hand_evaluator.rs:157-165`), so MJ's closed yaku-less tsumo is impossible through the adapter.
6. **RC's pao-on-ankan.** The adapter inherits the `meld_type != Chi` filter (`RC:src/state/mod.rs:1236-1242`), so a closed dragon/wind kan can create liability that MJ would not.
7. **Observations are a third format.** The arena emits the hydra2 feature encoder (`H3/native/src/arena/batch.rs:60-110`), not MJ's 26-key dict and not RC's `Observation`/74-channel tensor.
8. **Furiten is derived, not exposed.** The arena's `actor_furiten` comes from `missed_agari_*` (`history/observation.rs:56-66`), while RC's `Observation` has no furiten field; MJ exposes it (`MJ:mahjong_4p/observation.py:226`).
9. **Event order for ankan.** The adapter replays RC's log order (`history.rs:100-140`), i.e. `tsumo` before `dora`, opposite to MJ (§3.4).
10. **No MJAI stream.** The arena emits structured `TypedEvent`s; MJ has no log at all. Only hydra3's BC path reconstructs MJAI-shaped corpora (`H3/native/src/bc/replay.rs:1-5`).

---

## 6. Test oracle plan (Q5): can `riichienv-core` be called from a small Rust binary?

**Yes, without touching hydra3.** The crate is a normal `rlib` with no default Python feature (`RC:Cargo.toml:9-17,41-44`), and all its dependencies are already resolved in hydra3's lockfile (`H3/native/Cargo.lock:442-500`: `rand 0.10.1`, `ndarray 0.17`, `derive_more 2.0`, `hex 0.4`, `sha2 0.10`, `thiserror 2.0`, `base64 0.22`, `serde`, `serde_json`). Because hydra3 builds `riichienv-core` already, the exact `.crate` sources and dependency versions are in the shared `~/.cargo` registry cache, so an offline build works.

### 6.1 Layout

```
~/tmp/riichienv-oracle/
  Cargo.toml          # riichienv-core = "=0.4.11"; serde_json = "1"
  src/main.rs         # scenario driver, JSONL emitter
  fixtures/*.json     # optional injected walls/hands
```

Build with `cargo build --release --offline` and `CARGO_TARGET_DIR=~/tmp/riichienv-oracle/target`. Nothing writes into `/home/cachybtw/dev/hydra3` or the gpu-sim worktree.

### 6.2 Public surface to drive

- `GameState::new(mode, skip_mjai_logging, seed, round_wind, GameRule::default_tenhou())` (`RC:src/state/mod.rs:98-170`).
- `state.phase`, `state.current_player`, `state.active_players`, `state.is_done`, `state.last_error`.
- `state._get_legal_actions_internal(pid)` via `use riichienv_core::state::legal_actions::GameStateLegalActions` (`RC:src/state/legal_actions.rs:6-11`).
- `state.step(&HashMap<u8, Action>)` (`RC:src/state/mod.rs:331`).
- `state.players[i].hand/melds/discards/score/riichi_*`, `state.wall.dora_indicators/digest`, `state.mjai_log`.
- Deterministic fixtures: `state.wall.load_wall(Vec<u8>)` expects the **reversed** order (`RC:src/state/wall.rs:69-81`), then set `state.wall.drawable_count = state.wall.tiles.len() - 14`; mutate hands/melds and set `phase/current_player/drawn_tile/active_players` exactly as the crate's own tests do (`RC:tests/claim_lifecycle.rs:18-90`, `RC:tests/nagashi_mangan.rs:15-50`).
- Whole-game fixtures: `state._initialize_round(dealer, wind, honba, pot, None, Some(scores))` (`RC:src/state/mod.rs:1725-1760`) and the `match_end`/`exhaustive_draw_deltas` patterns (`RC:tests/match_end.rs:15-40`, `RC:tests/exhaustive_draw_deltas.rs:18-70`).

### 6.3 What to generate

Emit one JSONL record per decision:

```
{scenario, step, phase, seat, legal:[{kind,tile,consumed,source,id82}],
 chosen, scores:[4], honba, kyotaku, round_wind, oya,
 dora, hand:[ids], discards:[[ids];4], wall_digest}
```

plus a terminal record with `{scores, is_done, mjai_log}`. Also emit the `wall_digest` (`RC:src/state/wall.rs:60-66`) so a fixture can be audited.

Policies: (a) seeded random over the legal set; (b) scripted `ron > kan > pon > chi > riichi > discard` to reach rare branches; (c) hand-built fixtures per row of §1 — the crate's own tests already cover most of them (match end, exhaustive draw, nagashi, abortive draws, claims, kakan normalization, special yakuman).

### 6.4 Comparing with our core

The C++ core already accepts an injected wall and dealer (`cpp.reset(ids, dealer)`, `SIM/tests/parity_mahjax.py:270-280`). Two comparison modes:

1. **Rule fixtures**: drive both engines with the same forced state (wall, hands, melds, scores, honba, oya) and compare legal *sets* (translated through the canonical `Action`), scores, and next state. This avoids decision-count differences.
2. **Game traces**: drive the oracle with a deterministic policy, project its simultaneous windows into MJ's sequential order (ron candidates first, then pon/kan, then chi), and replay that action sequence through our core. Compare per-decision masks and final scores. Expect mismatches exactly at the rows marked *adapter* or *real*; anything else is a bug.

Pitfalls to encode in the oracle:

- RC's `step` is simultaneous; do not call it once per responder.
- `needs_initialize_next_round` requires an extra `step({})` (`RC:src/state/mod.rs:336-339`).
- `get_observation` mutates per-seat event cursors (`:209-219`); snapshot once per seat per decision.
- `load_wall` reverses; a fixture recorded in shuffle order must be reversed before loading (`RC:src/state/wall.rs:69-81`).
- RC's wall shuffle is version-pinned (`splitmix64(seed + hand_index)`, `StdRng` — `RC:src/state/wall.rs:22-66`), but do not rely on cross-version RNG stability: inject walls, or record the digest.

---

## 7. Highest-risk mismatches, ordered

1. **Claim-window protocol / decision tree** — simultaneous vs one-responder-at-a-time, priority-gated prompts, extra pon decisions. Highest risk for policy parity, value parity, step counts, and BC labels. (§3.1, §5.2-1)
2. **Illegal-action semantics** — episode termination vs mangan penalty + round continuation. Changes episode length, rewards, and scores. (§3.5)
3. **Dealer / seat frame / ranking** — MJ samples the initial dealer and ranks ties by `init_wind`; RC fixes seat 0 and ranks ties by absolute seat; MJ adds uma, RC does not. Any policy or baseline keyed on seat index will see different data. (§1 rows “Initial dealer”, “Uma”, “Rank tie-break”)
4. **Closed yaku-less tsumo** — MJ offers and scores it; RC rejects it as not a win. A rollout can take an action that RC considers illegal. (§1 “Yaku gate”)
5. **Special-abortive-draw acknowledgement step** — MJ requires a `KYUUSHU` step; RC advances in the same step. Breaks step-count and action-history parity, and hydra3's adapter does not insert it. (§3.3)
6. **Pao on a closed kan** — RC's `meld_type != Chi` includes ankan, so a closed dragon/wind kan can create liability MJ would not. Also both engines collapse multi-yakuman pao to one payer, potentially different ones. (§1 “Pao + ankan”)
7. **Ankan dora vs rinshan event order** — scoring equal, log/observation order opposite. Breaks MJAI-stream and mid-window observation parity. (§3.4)
8. **Wall dealing / dead-wall mapping** — different physical mapping of the same uniform shuffle; only injected-wall and replay parity are affected, but there the mismatch is total. (§1 rows, §6.4)
9. **Observation feature semantics** — MJ's `can_win` is stale after pon/chi; RC has no furiten field; RC's `drawn_tile` is unmasked per seat. These are wire-level but directly affect learned policies. (§2.3)
10. **Red-five identity on the 82-id wire** — `Action::encode()` collapses red and plain fives, while MJ's 37-face ids and hydra3's 6792 census preserve them. Any policy acting through 82 ids cannot express the distinction. (§2.1)
11. **Furiten clearing node** — MJ clears temporary furiten on the player's own draw **or call**; RC clears on the player's own discard. One-node observation difference after a call. (§1 “Furiten”)
12. **Nagashi / noten cross-payments** — verified equal, but the loops are easy to get wrong; pin them with RC's exact test deltas (`RC:tests/exhaustive_draw_deltas.rs:186-210`). (§1 “Nagashi mangan”)

---

## 8. Corrections to `RiichiEnvResearch.md`

The existing first pass is largely right; these points need fixing or tightening:

1. **Kyuushu gating (wrong).** It says MahJax's kyuushu is “not gated by that flag”. `can_kyuushu` includes `config.enable_special_abortive_draw` (`MJ:common/logic.py:701-706`).
2. **Ankan dora order (wrong).** It says RiichiEnv is `ankan → dora → tsumo`. The code pops the rinshan tile first (`RC:src/state/mod.rs:1494`), then reveals (`:1542-1543`), i.e. `ankan → rinshan tsumo → dora`. Scoring is unaffected; the MJAI order is not.
3. **Kazoe (right, but cite the cap).** The cap is in `hand_evaluator.rs:143-147`, not only in `score.rs`. Add it so the claim is auditable.
4. **Pao (overstated as identical).** Add the ankan-meld-filter difference (`RC:src/state/mod.rs:1236-1242` vs `MJ:common/logic.py:1925-1931`).
5. **Python-wrapper citations (unverifiable).** The report cites `riichienv-python/src/env.rs:673-730` for `points()`/`ranks()`. That file is not in the published crate and is not on this machine. Mark those claims `[W]` or drop the line numbers.
6. **82-action description (imprecise).** Discards encode `tile/4` → ids 0–33; 34–36 are unused (`RC:src/action.rs:174-180`, `:11`). The report currently says “0-36 discard by tile type”.
7. **“74×34 tensor” (incomplete).** 74 is the base encoder; the crate exposes extended encoders up to 215 channels (`RC:src/observation/python.rs:199-1276`, `RC:src/observation/encode.rs`).
8. **Dealing order and dead-wall layout were missing.** Add the rows from §1; they are the only place where a shared wall can silently diverge.
9. **Yaku gate was missing.** Add the closed yaku-less tsumo delta (§1); it is a reachable illegal-action difference, not a curiosity.
10. **“Pao: same” and “- Score units” rows** should note that MJ applies uma only at the end and RC applies none in the core.

---

## 9. Source index

| File | What it establishes |
|---|---|
| `RC/src/rule.rs:10-25,34-46` | `GameRule` fields; Tenhou preset values (sanchaho draw, kuikae, pao liability mode, no ankan kokushi ron, all double-yakuman false) |
| `RC/src/state/game_mode.rs:5-40` | sub-modes, 25 000 start, 3 000 noten pool |
| `RC/src/state/mod.rs:98-170` | `GameState::new`, fixed dealer 0 |
| `RC/src/state/mod.rs:189-260` | observation masking, waits/tenpai, mutating per-seat event cursor |
| `RC/src/state/mod.rs:331-420` | step validation, illegal-action ryukyoku |
| `RC/src/state/mod.rs:470-540` | ankan/kakan chankan windows |
| `RC/src/state/mod.rs:750-860` | tsumo settlement, pao full-payer, riichi stick |
| `RC/src/state/mod.rs:907-1010` | missed agari, ron priority, sanchaho, double-ron ordering |
| `RC/src/state/mod.rs:1030-1082` | first-winner honba/kyotaku, pao ron split |
| `RC/src/state/mod.rs:1145-1285` | call resolution, pao capture, kuikae |
| `RC/src/state/mod.rs:1325-1420` | discard, furiten, pending kan-dora reveal |
| `RC/src/state/mod.rs:1427-1550` | kan resolution, rinshan, ankan dora ordering |
| `RC/src/state/mod.rs:1561-1690` | riichi acceptance, deal next, round advance/end |
| `RC/src/state/mod.rs:1725-1875` | round init, 4-4-4-1 deal, dead wall, first draw |
| `RC/src/state/mod.rs:1876-1985` | ryukyoku, noten, nagashi, illegal penalty |
| `RC/src/state/mod.rs:2020-2105` | abortive-draw predicate, kan-dora indices |
| `RC/src/state/mod.rs:2129-2160` | game end, pot to top |
| `RC/src/state/wall.rs:22-81` | shuffle, reverse, dora[4], `load_wall` |
| `RC/src/state/legal_actions.rs:11-500` | riichi/kan/kyuushu legality, claims, kuikae |
| `RC/src/action.rs:11,33-36,96-106,174-240` | phases, `Action` fields, 82-id encoding |
| `RC/src/hand_evaluator.rs:24-30,143-165` | red ids, kazoe cap, yaku gate |
| `RC/src/score.rs:18-75` | score table, honba, rounding |
| `RC/src/yaku.rs:907-1075` | yakuman counting, double patterns |
| `RC/src/observation/mod.rs:24-150` | `Observation` fields, legal actions, events |
| `RC/src/observation/encode.rs:13-289` | 74-channel tensor layout |
| `RC/tests/match_end.rs`, `exhaustive_draw_deltas.rs`, `nagashi_mangan.rs`, `claim_lifecycle.rs` | executable oracles for the corresponding rows |
| `MJ/common/action.py:19-39` | 87-action ids |
| `MJ/common/config.py:7-22` | `GameConfig` switches |
| `MJ/common/constants.py:7-17` | 34/37 faces, 13-tile hands, 4-kan limit |
| `MJ/common/env.py:47-78,100-140,225-247` | env construction, scalar step, illegal termination |
| `MJ/common/logic.py:115-166` | red-five mapping, wall helpers |
| `MJ/common/logic.py:200-234` | special abortive mask, four-wind/four-kan predicates |
| `MJ/common/logic.py:295-397` | random dealer, wall prep, first draw |
| `MJ/common/logic.py:416-466` | action history |
| `MJ/common/logic.py:496-623` | dispatch, advance, draw |
| `MJ/common/logic.py:625-732` | draw mask, riichi preconditions, kyuushu |
| `MJ/common/logic.py:734-928` | discard, furiten, claim masks, kuikae |
| `MJ/common/logic.py:973-1061` | ron/meld priority, `_claims_open_to` |
| `MJ/common/logic.py:1063-1157` | riichi acceptance, furiten-by-pass, kan-dora helpers |
| `MJ/common/logic.py:1247-1340` | kan, ankan dora before rinshan |
| `MJ/common/logic.py:1407-1560` | open kan, pon, chi, pass |
| `MJ/common/logic.py:1612-1763` | riichi, ron, settlement |
| `MJ/common/logic.py:1772-1900` | tsumo, abuse draws, noten/nagashi |
| `MJ/common/logic.py:1902-2058` | special next round, pao, payments, game end |
| `MJ/common/logic.py:2060-2182` | next round and terminal state |
| `MJ/common/yaku.py:32-35,365-374,596-614` | score table, yakuman value, double-pattern exclusivity |
| `MJ/mahjong_4p/constants.py:23-58` | game constants, deal/dead-wall indices |
| `MJ/mahjong_4p/state.py:41,62,80-112` | masks, nagashi flag, score units, deck indices |
| `MJ/mahjong_4p/observation.py:47-372` | observation dict, staleness, masking |
| `H3/native/src/arena/game.rs`, `game/window.rs`, `game/actions.rs` | hydra3's normalisations and residuals |
| `H3/vendor/hydra2/crates/bridge/src/rl/actions.rs` | 6792 census bridge, tsumogiri twin, red identity |
| `SIM/include/h3sim/{common,rules,action,state}.hpp` | our core's current MahJax-shaped contract |
| `SIM/tests/parity_mahjax.py` | the existing whole-state differential harness |

---

## 10. Recommendation (final)

1. **Keep the MahJax-shaped core as the single source of truth.** It already reproduces MJ bit-for-bit on state and observation (`SIM/tests/parity_mahjax.py`), and its SoA layout is what the CUDA batch needs. Do not refactor toward `riichienv-core`'s `Vec`-based `GameState`.
2. **Add a compile-time `RuleSet`, defaulting to `MahjaxTenhou`.** Populate it with the flags in §4.1 that are real rule switches: `allow_yakuless_closed_tsumo` (true for MJ), `pao` mode, `sanchaho`, `double_yakuman`, `kuikae_forbidden`, `red_fives`, `kan_dora`/`ura_dora`, `ippatsu`, `special_abortive_draw`, `dealer_first_discard_is_tedashi`, `rank_tiebreak`, `uma`, `starting_score`/`target_score`/`noten_pool`/`honba_bonus`/`riichi_bet`. Keep runtime config out of the per-decision kernel path.
3. **Store a canonical `Action` in the core and derive wire ids with pure functions.** `to_mahjax_id()` (87) and `to_riichienv_id()` (82) must be encoders, never state. This is the only way to keep red fives lossless across both wires.
4. **Make the claim window a data structure plus two schedulers.** Keep MJ's `_claims_open_to` gate exactly (it is part of MJ's observation semantics). Add a `SimultaneousWindow` path for RC oracle/validation runs: collect one answer per responder, apply RC priority, then step once. This path can stay on the host; it does not need to enter the training kernel.
5. **Do not port RC's observation side effects.** `get_observation` mutates per-seat event cursors and exposes `drawn_tile` unmasked. Build a pure `SeatView` and, if a RiichiEnv-format consumer ever appears, a separate 74-channel encoder over it.
6. **Keep MJ's illegal-action semantics in the kernel** (`Terminate`). Use host-side pre-validation for oracle runs and for hydra3-style callers; do not implement RC's mangan-penalty path in the hot loop.
7. **Compute ranks and uma at the boundary from `init_wind`.** That single rule makes the tie-break correct for both engines and removes the fixed-seat assumption that hydra3's adapter currently relies on.
8. **Build the RC oracle binary before the next parity milestone** (Section 6). It is cheap (offline, `~/.cargo` cache, `~/tmp` target) and it is the only way to generate reference games for pao-on-ankan, nagashi cross-payments, kazoe, and the end-of-game pot without touching hydra3.
9. **Encode the known deltas as expected-difference tests, not failures.** The 12 items in Section 7 should each have a fixture that asserts the *documented* behaviour on both engines; anything outside that list is an unexplained mismatch and should fail.
10. **Order of work**: (a) claim-window and abortive-ack schedulers, (b) illegal-action policy split, (c) initial-dealer/rank/uma boundary, (d) yaku-less-tsumo flag, (e) pao filter, (f) ankan event order, (g) wall/dead-wall translation for the oracle. Items (a)–(d) dominate trajectory parity; (e)–(g) are correctness polish.

