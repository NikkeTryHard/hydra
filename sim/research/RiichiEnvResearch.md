# RiichiEnv vs MahJax — reference report for the C++/CUDA simulator

**Method.** Read-only. Local source first, then web. Every claim is tagged:

- **[V] verified by reading local code** (line references below)
- **[W] verified from published repo/docs/PyPI/arXiv**
- **[I] inference** from the evidence
- **[U] unknown / not verified**

**Local roots**

- `RC` = `/home/cachybtw/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/riichienv-core-0.4.11`
- `MJ` = `/home/cachybtw/dev/hydra3/vendor/mahjax/mahjax`
- `H3` = `/home/cachybtw/dev/hydra3`

No RiichiEnv checkout exists under `~/dev` or `~`; the exact 0.4.11 crate source is in the local Cargo registry (it is the version hydra3 pins). The Python `riichienv` package is **not installed** in the pixi env, and is absent from `pyproject.toml`/`pixi.lock`.

---

## 0. Bottom line

1. **RiichiEnv is `smly/RiichiEnv`**, a Rust Riichi engine (`riichienv-core`) with a Gym-style PyO3 wrapper (`riichienv`). Version **0.4.11**, Apache-2.0, maintainer **Kohei Ozaki (smly)**. It is **actually used by hydra3**, but only as the Rust crate `riichienv-core = "=0.4.11"` inside `hydra3._arena` and the BC corpus tooling — not as the Python package, and not in the JAX training rollouts.
2. **Training rollouts are MahJax 0.3.3**, pinned at `d4ca79a49676232f48d275d746d7b26dc50a534d`, `red_4p`, `round_mode="half"`, `order_points=[0,0,0,0]` (`H3/tests/engine_parity.py:45`, `H3/python/hydra3/mahjax_runtime.py:71`).
3. Both target **Tenhou 4-player red hanchan**: 25,000 start, 30,000 return, East+South plus West sudden death, red fives, honba 300, riichi 1000, noten pool 3000, kuikae forbidden, pao, double ron, triple-ron draw, the five abortive draws, nagashi mangan, Tenhou kan-dora timing.
4. The engines differ **not primarily in rules but in wire contracts**: 82 vs 87 actions, 74×34 tensor vs structured dict, dict-of-actions simultaneous step vs one-scalar-action sequential step, fixed seat-0 dealer vs random dealer, different RNG/wall layouts, different illegal-action behavior. “Behaves the same as both” can only mean *a canonical rule/state core with two incompatible adapters*, not one byte-compatible environment.

---

## 1. What RiichiEnv is, and how hydra3 uses it

### 1.1 Identity

| Item | Value | Evidence |
|---|---|---|
| Repository | `https://github.com/smly/RiichiEnv` | [W] GitHub API, crate manifest |
| Python package | `riichienv` **0.4.11** (PyPI, uploaded 2026-10-27) | [W] `https://pypi.org/pypi/riichienv/json`; release `v0.4.11` published 2026-10-27 |
| Rust crate | `riichienv-core` **0.4.11**, library name `riichienv_core` | [V] `RC/Cargo.toml:14-15,47` |
| Description | “Japanese Mahjong (Riichi) game engine with MJAI protocol support” | [V] `RC/Cargo.toml:22` |
| License | Apache-2.0 | [V] `RC/Cargo.toml:34`; [W] GitHub license |
| Maintainer | Kohei Ozaki (`smly`), `19337+smly@users.noreply.github.com` | [W] PyPI metadata |
| Created / popularity | 2025-12-19; 104★, 24 forks at time of writing | [W] GitHub API |
| Languages | Rust core + PyO3 Python bindings; MJAI protocol; 4P and 3P | [W] README; [V] `RC/src/lib.rs:1-24` |
| Python constraint | `>=3.10,<3.15` | [W] PyPI JSON; v0.4.11 `pyproject.toml` |
| Default rule | `GameRule::default()` → `default_tenhou()` | [V] `RC/src/rule.rs:28-30,34-46` |
| Default game mode | `game_mode=None` → numeric 0 → `"4p-red-single"` (single kyoku) | [V] `riichienv-python/src/env.rs:83-118` (v0.4.11) |

The crate is modular: `action`, `state`, `observation`, `hand_evaluator`, `score`, `shanten`, `rule`, `replay`, plus `_3p` variants (`RC/src/lib.rs:1-24`). The Python wheel binds `riichienv._riichienv` and exposes `RiichiEnv`, `Observation`, `Action`, `GameRule`, `HandEvaluator`, replays, and score helpers (`src/riichienv/__init__.py` at v0.4.11).

### 1.2 Is it used by hydra3? Yes — the Rust core, not the Python wheel

Verified uses:

- **Dependency pin**: `riichienv-core = { version = "=0.4.11", default-features = false }` — `H3/native/Cargo.toml:22`, and the same in `H3/native/reference/Cargo.toml:11`.
- **The native extension is explicitly a RiichiEnv arena**: `H3/native/src/lib.rs:1-5` says:
  > “The extension module exposes one class, `Arena`, which owns full red four-player hanchan simulations from riichienv-core.”
- **Exact construction**: `H3/native/src/arena/game.rs:32`:
  ```rust
  let state = GameState::new(2, false, Some(seed), 0, GameRule::default_tenhou());
  ```
  Mode `2` is `GameSubMode::Half` (`RC/src/state/game_mode.rs:5-8`); rule is Tenhou; `round_wind=0`.
- **Claim-window adapter**: `H3/native/src/arena/game/window.rs:1-5`:
  > “riichienv-core treats an absent responder as a pass, so staging one responder at a time requires this buffer.”
- **Outcome/rank adapter**: `H3/native/src/arena/game.rs:117-140` returns raw engine scores and ranks, sorted by score with seat-index tie-break (`sort_unstable_by_key(|&seat| (Reverse(scores[seat]), seat))` at line 135). **No uma is applied.**
- **BC tooling uses it too**: `H3/native/src/bc/replay.rs:1` — “Fast MJAI replay into MahJax-wire BC decisions using `riichienv-core` hand evaluation”; imports `riichienv_core::agari`, `HandEvaluator`, `types` at lines 3-5. `H3/python/hydra3/learn_bc.py:25,275` calls `_arena.index_mjai_corpus`; `:585` uses `_arena.MjaiStream`.
- **Tests**: `H3/tests/test_arena.py:5` imports `Arena` from `hydra3._arena`.

What is **not** used:

- The Python package `riichienv` is not in `pyproject.toml` (`H3/pyproject.toml:11` lists only torch/numpy), not in `pixi.lock`, and not in `.pixi/envs/default/lib/python3.15/site-packages`. [V]
- The PyPI package requires Python `<3.15` while hydra3 pins `python = "==3.15.2"` (`H3/pyproject.toml:10,28`). [W][V] Therefore only the Rust crate can be used. [I]
- Training and evaluation rollouts use **MahJax**, not RiichiEnv: `H3/python/hydra3/learn_collect.py:345-347`, `H3/python/hydra3/evaluate.py:8,68`. [V]

Hydra3’s own doc already states the relationship precisely — `H3/docs/NOTES.md:5`:

> “This preset is not certified as interchangeable with RiichiEnv’s Tenhou preset.”

Also `H3/docs/NOTES.md:30` describes the vendored MahJax copy and the whole-state digest parity fixture against the pinned distribution.

**So the architecture is**: MahJax is the training/rollout engine; `riichienv-core` drives the separate native reference arena and BC replay. The native arena is a **hybrid**: it runs RiichiEnv rules but emits MahJax-wire tokens/actions (`H3/native/src/bc/mahjax_wire.rs:1-45`: `ACTION_COUNT = 87`, `TOKEN_COUNT = 39`, `TOKEN_WIDTH = 48`, MahJax action IDs 71-85).

---

## 2. Rules: RiichiEnv Tenhou vs MahJax `red_4p` half

### 2.1 What exactly is being compared

- **RiichiEnv**: `game_mode="4p-red-half"` (numeric 2) + `GameRule::default_tenhou()`. This is exactly what the hydra3 arena constructs (`H3/native/src/arena/game.rs:32`). The Python default is `4p-red-single`, so the mode must be passed explicitly (`riichienv-python/src/env.rs:94-98`).
- **MahJax**: env id `red_4p` (`GameConfig()` = all defaults, `MJ/mahjong_4p/config.py:7-13`) + `round_mode="half"` + `order_points=[0,0,0,0]` (hydra3’s exact config, `H3/tests/engine_parity.py:45`).

### 2.2 Comparison table (the requested dimensions)

| Dimension | RiichiEnv 0.4.11, 4p half + Tenhou | MahJax 0.3.3, `red_4p` half | Evidence |
|---|---|---|---|
| **Game length** | East + South (8 regular kyoku), then West sudden death; ends early on tobi or agari-yame | East + South (`round_limit=7`), then up to 4 extra rounds (`SUDDEN_DEATH_ROUNDS=4`); ends on tobi or target | [V] `RC/src/state/mod.rs:1611-1690`; `MJ/common/env.py:70`; `MJ/mahjong_4p/constants.py:42-43` |
| **Starting score** | 25,000 | 25,000 | [V] `RC/src/state/game_mode.rs:34-36`; `MJ/mahjong_4p/constants.py:25`; `MJ/mahjong_4p/state.py:96` (`score=250` in 100s) |
| **Return / target** | 30,000 | 30,000 | [V] `RC/src/state/mod.rs:1673,1684` (`max_score >= 30000`); `MJ/mahjong_4p/constants.py:26` |
| **Red fives** | Always in the default 136-tile wall: physical IDs 16/52/88; **no `GameRule` toggle**; a caller can supply a custom wall via `reset(wall=...)` | Yes; `use_red_fives=True`; `NO_RED` preset disables them | [V] `RC/src/types.rs:7`; `RC/src/state/wall.rs:35-75`; `RC/src/observation/encode.rs:13-22`; `MJ/common/config.py:14`; `MJ/mahjong_4p/config.py:7-13` |
| **Uma / placement** | None in the core engine. `env.points(name)` is a post-hoc helper: `basic` = `(score-25000)/1000 + [50,10,-10,-50]`; `ouza-tyoujyo` = `[100,40,-40,-100]` with no soten; `ouza-normal` = `[50,20,-20,-50]`. `env.ranks()` only orders by score, tie by lower seat index | `order_points` default `[0,0,0,0]`, configurable in units of 100 points; added only to the final score | [V] `riichienv-python/src/env.rs:673-730`; `MJ/common/env.py:51-78`; `MJ/common/logic.py:1981-1991,2004-2020` |
| **Abortive draws** | Kyuushu kyuuhai, four winds, four riichi, four kans, triple ron; renchan; no scoring | Same five. Four winds / four riichi / four kans / triple ron are gated by `enable_special_abortive_draw=True`; kyuushu is an action (85) not gated by that flag | [V] `RC/src/state/mod.rs:441,946-948,2020-2078`; `MJ/common/logic.py:201-233,701-706,1700-1703`; `MJ/common/action.py:37` |
| **Scoring** | Standard Tenhou han/fu table; kazoe capped as single yakuman; all double-yakuman pattern flags false; honba 300; riichi 1000; noten pool 3000; nagashi mangan | Same table (`SCORES=[2000,2000,3000,3000,4000,4000,4000,6000,6000,8000,8000,8000]`); all yakuman values 1; honba 300; riichi 1000; noten 3000; nagashi mangan | [V] `RC/src/score.rs:18-70`; `RC/src/rule.rs:36-46`; `RC/src/state/mod.rs:1912-1945`; `MJ/common/yaku.py:32-35,154-167,367-374`; `MJ/mahjong_4p/constants.py:25-40`; `MJ/common/logic.py:1854-1900` |
| **Double ron** | Allowed; winners sorted by distance from discarder; honba/kyotaku only first winner | Allowed via `allow_double_ron=True`; sequential RON/PASS confirmation | [V] `RC/src/state/mod.rs:949-1010`; `MJ/common/config.py:15`; `MJ/common/logic.py:1699-1703` |
| **Triple ron** | Draw + renchan (`sanchaho_is_draw=true`) | Draw + renchan (`enable_special_abortive_draw=True`, `pending_winners.sum() >= 3`) | [V] `RC/src/rule.rs:43`; `RC/src/state/mod.rs:946-948`; `MJ/common/logic.py:1700-1703` |
| **Kuikae** | Forbidden (`kuikae_forbidden=true`) | Prohibited (code comment “Tile-type discard mask after CHI with kuikae (swap-calling) prohibited”) | [V] `RC/src/rule.rs:45`; `MJ/common/logic.py:914-932` |
| **Pao** | Tenhou: full liability. Single Pao yakuman: ron split 50/50, tsumo Pao pays all. Composite: total split 50/50, Pao pays all on tsumo | Same: ron `score/2` Pao, `score/2` discarder, honba to Pao; tsumo Pao pays the full collection | [W] RiichiEnv `docs/RULES.md`; [V] `MJ/common/logic.py:1668-1674,1823-1828,1917-1945` |
| **Kokushi ankan chankan** | Disabled (`allows_ron_on_ankan_for_kokushi_musou=false`) | Closed kan is not ronnable at all (“closed/open kan are not ronnable in default rules”) | [V] `RC/src/rule.rs:36`; `MJ/common/logic.py:1320` |
| **Kan dora timing** | Ankan: `ankan → dora → tsumo`; open/added kan: `kan → tsumo → dora → dahai` | Same: ankan turns the indicator before `_draw_rinshan`; open/added kan waits until the rinshan draw / next kan | [W] RiichiEnv `docs/RULES.md`; [V] `MJ/common/logic.py:1126-1202,1247-1296` |
| **Dealer at game start** | Fixed seat 0 (`oya=0`) | **Random** seat sampled from the PRNG key; `init_wind` rotates accordingly | [V] `RC/src/state/mod.rs:165`; `MJ/common/logic.py:303-324` |
| **Score units** | Integer points (25,000) | Integer hundreds (250) | [V] `RC/src/state/game_mode.rs:34-36`; `MJ/mahjong_4p/state.py:96` |
| **Illegal action** | Triggers ryukyoku + a mangan-style penalty and sets `last_error`; Python `step` returns `{}` | Terminates the episode immediately; loser gets `-1.0`, others `+1.0` | [V] `RC/src/state/mod.rs:393-400,1950-1985`; `riichienv-python/src/env.rs:858-874`; `MJ/common/env.py:232-247` |

### 2.3 Detailed evidence and caveats

**Game length / end.** RiichiEnv `_advance_round` (`RC/src/state/mod.rs:1611-1690`) implements:

- tobi: any score `< 0` → end (`:1617-1620`);
- agari-yame: at all-last-or-later, renchan, dealer top and `dealer_score >= 30000` → end (`:1636-1645`);
- half mode: after South 4 non-renchan, end if `max_score >= 30000`; otherwise enter West; in West, end at `>= 30000` or after West 4 (`:1681-1686`).

MahJax `_is_game_end` (`MJ/common/logic.py:2004-2020`) implements the same shape: any score `< 0`; final regular round + deal passes + `max >= TARGET_SCORE`; or last extra round and dealer does not continue. `_will_dealer_continue` is a win by the dealer or a tenpai draw with no other winner (`:2023-2029`). These are structurally equivalent; the difference is the **random initial dealer** (`logic.py:315-320`), which rotates the same schedule.

**Starting score.** RiichiEnv `GameModeConfig::starting_score()` returns 25,000 (`RC/src/state/game_mode.rs:34-36`); the crate’s own test asserts 25,000 and tenpai pool 3,000 (`:69-72`). MahJax `STARTING_POINTS = 25_000` (`MJ/mahjong_4p/constants.py:25`) and the state starts at `score=250` in 100s (`MJ/mahjong_4p/state.py:96`).

**Red fives.** RiichiEnv’s wall is built from `0..TILES_4P` with `TILES_4P = 136` (`RC/src/types.rs:7`, `RC/src/state/wall.rs:35-42`), so physical IDs 16/52/88 (the red 5m/5p/5s) are always in the default shuffle. There is no red-five flag in `GameRule` (the whole struct is `RC/src/rule.rs:10-25`). The encoder tracks red separately in channel 4 and by exact ID checks `t == 16 || t == 52 || t == 88` (`RC/src/observation/encode.rs:13-22`; `RC/src/observation/python.rs:488-500`). MahJax gates reds with `use_red_fives` (`MJ/common/config.py:14`), and `NO_RED` clears them plus double ron, special abortive draws, and pao (`MJ/mahjong_4p/config.py:8-13`).

**Uma.** Neither engine forces uma in the game state. RiichiEnv’s core `GameState` only has raw `score` (`RC/src/state/mod.rs:31-90`); the Python wrapper’s `points()` is a separate settlement helper with explicit presets (`riichienv-python/src/env.rs:691-730`). `ranks()` is score order only, tie by lower seat index (`:673-689`). MahJax’s `order_points` defaults to zeros and is only added by `_final_score` at game end (`MJ/common/env.py:76-78`; `MJ/common/logic.py:1981-1991`). Hydra3 passes zeros in every MahJax construction we found (`mahjax_runtime.py:71`, `engine_parity.py:45`, `test_bc_stream.py:243`) and the RiichiEnv arena returns raw scores/ranks (`arena/game.rs:117-140`). So hydra3 is **no-uma** on both sides.

**Abortive draws.** RiichiEnv’s `abortive_draw_reason` covers four winds (`sufuurenta`), four kans (`suukansansen`), and four riichi (`suucha_riichi`) at `RC/src/state/mod.rs:2043-2078`; kyuushu is triggered from the action handler (`:441`); sanchaho is handled in the multi-ron branch (`:946-948`). All abortive draws renchan (`_trigger_ryukyoku` passes `is_renchan=true` for any reason except exhaustive draw, `:2009-2023`). MahJax has the same five: kyuushu action 85 (`MJ/common/action.py:37`, legality `MJ/common/logic.py:701-706`), four winds/four riichi in the draw path (`:574-613`), four kans (`:226-233`), triple ron (`:1700-1703`), and special draw renchan via `_special_next_round` (`:1912-1918`).

**Scoring.** RiichiEnv `calculate_score` is the standard Tenhou table (`RC/src/score.rs:18-70`): `han>=5` → 2000/3000/4000/6000/8000·⌊han/13⌋ base; `han<5` → `fu·2^(2+han)`, capped at 2000; `ceil_100`; honba added per payer (300 total per honba on ron, 100 per payer on tsumo). Tenhou preset disables all double-yakuman pattern variants (`RC/src/rule.rs:36-46`). MahJax’s `Yaku.score` uses the same cutoffs (`MJ/common/yaku.py:367-374`) with `SCORES` (`:32-35`), all yakuman values 1 (`:154-167`), and the same honba/riichi constants (`MJ/mahjong_4p/constants.py:25-40`). Noten settlement is 3,000 split among tenpai (`RC/src/state/mod.rs:1942-1955`; `MJ/common/logic.py:1876-1888`), and nagashi mangan replaces it with a mangan tsumo without honba (`RC/src/state/mod.rs:1909-1940`; `MJ/common/logic.py:1854-1900`).

**Pao.** RiichiEnv’s Tenhou preset uses `yakuman_pao_is_liability_only=false` (`RC/src/rule.rs:41`), documented as “total Ron amount is split 50/50” and “Pao player pays the full Tsumo amount” (`docs/RULES.md`). MahJax’s `_ron` does exactly `score/2` to the Pao player, `score/2` to the discarder, honba to the Pao player (`MJ/common/logic.py:1668-1674`); `_tsumo` makes the Pao player pay the winner’s full collection (`:1823-1828`). `_pao` triggers on open sets for Daisangen/Daisuushii (`:1917-1945`). This matches Tenhou, not MJSoul. [V] + [W]

**Kan dora timing.** RiichiEnv documents the invariant: ankan reveals the indicator immediately after declaration, before the rinshan draw, so it applies to a rinshan tsumo; daiminkan/kakan reveal after the rinshan draw, before the next discard (`docs/RULES.md`). MahJax’s code comments and branches implement the same: ankan `_turn_over_kan_dora` inside `_kan` before `_draw_rinshan`; open/added kan deferred to `_draw_rinshan` / the next kan (`MJ/common/logic.py:1126-1202,1247-1296`). Match.

**Kuikae, furiten, riichi preconditions.** Kuikae is forbidden in both (`RC/src/rule.rs:45`; `MJ/common/logic.py:914-932`). Both track furiten-by-discard and furiten-by-pass (`RC/src/state/mod.rs:922-930`; `MJ/common/logic.py:1533-1555`). Riichi requires `score >= 1000`, at least 4 live draws, tenpai, and a closed hand (`RC/src/state/legal_actions.rs:112-113`); MahJax has the same constants (`MIN_LIVE_DRAWS_FOR_RIICHI = 4`, `MJ/mahjong_4p/constants.py:41`) and checks soundness/concealment in its mask.

**Triple ron / double ron.** In RiichiEnv, ron claims are collected from all active responders; if `>= 3` and `sanchaho_is_draw`, draw; otherwise all winners are paid in distance order, honba/kyotaku only once (`RC/src/state/mod.rs:946-1010`). MahJax confirms RONs sequentially in distance order (`_next_ron_player`, `MJ/common/logic.py:973-991`) and aborts on the third (`:1700-1703`). Match under the Tenhou preset.

---

## 3. API shapes side by side

### 3.1 RiichiEnv 0.4.11

Constructor (`riichienv-python/src/env.rs:83`):
```python
RiichiEnv(game_mode=None, skip_mjai_logging=False, seed=None, round_wind=None, rule=None)
```
`game_mode` strings map to numeric modes: `4p-red-single=0`, `4p-red-east=1`, `4p-red-half=2`, `3p-* = 3/4/5` (`:94-98`). `rule=None` → `GameRule::default()` → Tenhou (`RC/src/rule.rs:28-30`).

Reset (`env.rs:801-856`):
```python
obs_dict = env.reset(oya=None, wall=None, round_wind=None, scores=None,
                     honba=None, kyotaku=None, seed=None)
# -> dict[int, Observation] for the active players
```
Scores default to 25,000 for 4P (`:830-838`).

Step (`env.rs:858-874`):
```python
obs_dict = env.step({player_id: Action, ...})
# -> dict[int, Observation] for the new active players; {} on illegal action
```
All active responders for a window submit **one map together**; an absent responder is treated as a pass (`H3/native/src/arena/game/window.rs:1-5`). The engine resolves all claims in that single step.

Observation:
- Object fields: `player_id`, `hands` (own only; opponents empty), `melds`, `discards`, `dora_indicators`, `scores`, `riichi_declared`, legal actions, MJAI `events`, `honba`, `riichi_sticks`, `round_wind`, `oya`, `kyoku_index`, `waits`, `is_tenpai`, `tsumogiri_flags`, `riichi_sutehais`, `last_tedashis`, `last_discard`, `drawn_tile` (`RC/src/observation/mod.rs:24-63`; masking at `RC/src/state/mod.rs:192-198`).
- `obs.legal_actions() -> list[Action]` (`RC/src/observation/mod.rs:118`);
- `obs.new_events() -> list[str]` of incremental MJAI JSON (`:150`);
- `obs.select_action_from_mjai(dict) -> Action` (`RC/src/observation/python.rs:127`);
- `obs.encode() -> bytes` of a **float32 (74, 34)** array (`RC/src/observation/python.rs:461-493`).

The 74 channels are documented in `docs/FEATURE_ENCODING.md` and implemented in `RC/src/observation/encode.rs`: hand counts 0-3, red 4, self melds 5-8, dora indicator 9, self last 4 discards 10-13, opponents 14-25, discard counts 26-29, wall 30, riichi 31-34, winds 35-36, honba/sticks 37-38, scores 39-46, waits 47, tenpai 48, rank 49-52, kyoku 53, progress 54, dora counts 55-58, meld counts 59-62, tiles seen 63, extended discards 64-69, tsumogiri 70-73.

Extra encoders exist beyond the 74: exponential-decay discard history `(4,34)`, yaku possibility `(4,21,2)`, shanten efficiency, kawa overview `(4,7,34)`, fuuro overview `(4,4,5,34)`, ankan overview, action availability, riichi sutehais, last tedashis, pass context, discard candidates, and a combined 215-channel `encode_extended` (`RC/src/observation/python.rs:199,254,330,823,884,934,979,1015,1070,1120,1168,1211,1276`).

Action space 4P: **82** (`RC/src/action.rs:11`):
- 0-36 discard by tile type (`floor(tile_id/4)`), 37 riichi, 38-40 chi (low/mid/high), 41 pon, 42-78 kan (`42 + tile_type`, shared by ankan/kakan/daiminkan), 79 agari (ron and tsumo share), 80 kyuushu/ryukyoku, 81 pass (`RC/src/action.rs:174-240`; `docs/ENCODING.md`).

The encoding **does not distinguish** red-five vs normal-five consumption in chi/pon, and **does not distinguish tsumogiri from tedashi** (`docs/ENCODING.md`, “Limitations”). The engine works around red-five ambiguity in `Observation::find_action` by preferring the non-red candidate (`RC/src/observation/mod.rs:118-148`).

### 3.2 MahJax 0.3.3

Construction (`MJ/common/env.py:47-78`):
```python
env = mahjax.make("red_4p", round_mode="half", observe_type="dict",
                  order_points=None, game_config=None, round_end="auto")
state = env.init(key)
```
`round_mode` defaults to `"half"` (`:51`), `round_limit = 7` for half (`:70`). `order_points` defaults to zeros (`:76`).

Step (`MJ/common/env.py:100-140`):
```python
state = env.step(state, action_int, key)
```
**One scalar action per step**, for `state.current_player`. `key` is required because the state carries no RNG; a step that ends a round deals the next wall from it (`:100-120`).

Observation (`env.observe(state) -> dict`): `current_player`-centric, with the relative seat order `[self, +1, +2, +3]` (`c_p_based_order = (arange(4) + c_p) % 4`, `MJ/mahjong_4p/observation.py:157`), the same `[self, shimocha, toimen, kamicha]` frame as RiichiEnv’s `rel_order`.

Keys and shapes (from `MJ/mahjong_4p/observation.py:47-150,341-369`):

| Key | Shape | Meaning |
|---|---|---|
| `hand` | (34,) int8 | concealed counts per type; reds folded into type |
| `is_red` | (34,) bool | whether the concealed hand holds the red five of that type |
| `last_draw` | () int8 | own current draw, -1 if none |
| `shanten_count` | () int8 | concealed-hand shanten, -1..6 |
| `discard_shanten` | (34,3) int8 | after discarding each type: [normal, seven pairs, thirteen orphans] |
| `can_win` | (34,) bool | self wait table (stale after pon/chi, documented) |
| `discard_can_win` | (34,34) int8 | per-discard wait table; -1 for “not a discard node / not held” |
| `furiten` | () bool | discard- or pass-furiten |
| `is_discard_node` | () bool | whether a discard/tsumogiri is legal |
| `melds` | (3,4,4) int8 | channels [raw action id, called tile (red-aware), src]; rotated to observer |
| `action_history` | (3,200) int8 | [relative player, action, tsumogiri] per round |
| `scores` | (4,) int32 | seat-rotated; units of 100 points |
| `round` | () int8 | 0-based kyoku counter, 0..11 |
| `round_limit` | () int8 | 3 east, 7 half/single |
| `honba` | () int32 | |
| `kyotaku` | () int8 | riichi sticks |
| `prevalent_wind` | () int8 | `round // 4` |
| `seat_wind` | () int8 | 0 = dealer |
| `dora_indicators` | (5,) int8 | red-aware, -1 for unrevealed |
| `ippatsu` | (4,) bool | seat-rotated |
| `riichi` | (4,) bool | seat-rotated |
| `is_hand_concealed` | (4,) bool | not derivable from melds |
| `wall_remaining` | () int32 | live wall, 0..70 |
| `tiles_seen` | (34,) int8 | own hand + rivers + melds + dora |
| `target` | () int8 | pending call/ron tile, -1 if none |
| `last_player` | () int8 | relative seat of last actor, -1 if none |

`observe_privileged` adds `others_hand (3,34)` and `others_is_red (3,34)` — explicitly hidden information (`MJ/mahjong_4p/observation.py:386-411`). `observe_type="2D"` raises “not developed yet” (`MJ/common/env.py:59-61`).

Action space: **87** (`MJ/common/action.py:20-39`):
- 0-36 discard (red-aware tile type; 37 types), 37-70 self-kan (`37 + tile_type`), 71 tsumogiri, 72 riichi, 73 tsumo, 74 ron, 75 pon, 76 pon-red, 77 open kan, 78-83 chi variants (`CHI_L/L_RED/M/M_RED/R/R_RED`), 84 pass, 85 kyuushu, 86 dummy (round confirmation).

### 3.3 The critical step-model difference

- **RiichiEnv** consumes a whole decision window at once: `step({seat: action, ...})`. All responders answer simultaneously; the engine resolves. An omitted responder is a pass (`window.rs:1-5`). One `step` can therefore correspond to several players’ decisions.
- **MahJax** consumes exactly one player action: `step(state, action, key)`. Claim windows are serialized by `_claims_open_to` (`MJ/common/logic.py:1010-1042`): RON candidates in distance order, then OPEN_KAN/PON, then CHI; each responder acts in a separate step, including explicit `PASS`; `_pass` advances to the next eligible responder (`:1533-1605`).
- Consequence: **the same hand produces different decision counts in the two engines**. This is why hydra3’s paired evaluation keys wall streams by **deal number**, not action count (`H3/docs/NOTES.md:5`). [V] + [I]

Also different: MahJax’s `riichi` is a declaration action followed by a separate discard; RiichiEnv also models riichi and discard separately, but hydra3’s canonical vocabulary adds a combined `RiichiDiscard` (`H3/native/src/arcade/...` — actually `H3/native/src/arena/game.rs:100-104`, `ActionKind::RiichiDiscard` → `apply_riichi`).

---

## 4. MahJax published performance and implementation notes

### 4.1 Published numbers

- README: “Extremely fast (approx. **1M+ steps/sec** on 8x A100 GPUs)” and the rule table lists `red_4p` ~1M (`https://github.com/nissymori/mahjax`).
- Paper: “up to **2 million and 1 million steps per second** on eight NVIDIA A100 GPUs under the no-red and red rules, respectively” (arXiv:2605.20577, abstract/contributions).
- Baseline: “Mjx offers a fast C++ simulator with a throughput of roughly **40k games per hour**”; Libriichi is comparable; MahJax outperforms Libriichi by over 10×.
- Scaling: “On a single GPU, Mahjax reaches a throughput plateau around batch size **2^10**”; Libriichi plateaus around 2^3; 8 GPUs continue to scale.
- RL experiment: 1,024 parallel environments, **single-round** mode, BC on 500k samples from a heuristic agent, then PPO with KL regularization; average rank improves below the 2.5 neutral baseline. The paper’s limitations section says RL evaluation is still single-round and 3-player is future work (the repo now has 3p).

### 4.2 How it vectorizes / what is jitted

- Pure-functional state and pure `init/step`, Pgx-style API (`MJ/core.py:49-78`; paper §III.A).
- “We replaced control flow divergence (e.g., if-else statements) with matrix operations wherever feasible” and “We implemented caching for computationally intensive evaluations, such as Yaku” (paper §III.A).
- Internally: `jax.lax.switch` over action kinds, `jax.lax.cond` for state transitions, fixed-shape arrays with masks/legal-action bits, pre-dealt next-round assets (`MJ/common/logic.py:468-560`; `_prepare_next_round_assets` at `:330-345`).
- The wall is `jax.random.permutation(rng, TILE_IDS)` from a PRNG key; the state carries no RNG (`MJ/common/logic.py:331`; `MJ/common/env.py:100-120`).
- Hydra3’s wrapper is `jax.jit(jax.vmap(env.init))`, `jax.jit(jax.vmap(env.step_with_prepared))`, plus jitted packet/advance functions with `donate_argnums`, fixed-shape DLPack action buffers, and pre-dealing (`H3/python/hydra3/mahjax_runtime.py:72-132`).
- Practical bottleneck noted in the vendored code: an unconditional `lax.cond` around shanten “makes XLA materialize the ~70MiB shanten CACHE per lane (7x slower at batch 256, OOM at 1024)” (`MJ/mahjong_4p/observation.py:185-190`). This is a concrete warning for a CUDA port: avoid per-lane materialization of big lookup tables.

Hydra3’s own measured throughput on an RTX 5070 is **90.2k self-play decisions/s during collection** and 37.8k end-to-end (`H3/docs/NOTES.md:26`). That is hydra3’s MahJax pipeline, not a MahJax publication.

---

## 5. Existing GPU / CUDA MahJong simulators worth learning from

GitHub search (`mahjong+gpu`, `mahjong+cuda`, `riichi+gpu`, `mahjong+jax`) returns essentially one serious Riichi GPU simulator: **MahJax**. The rest are CPU engines, research workbenches, or toys.

| Project | Link | License | Stack | What it did / why it matters |
|---|---|---|---|---|
| **MahJax** | `https://github.com/nissymori/mahjax` | Apache-2.0 | JAX | Pgx-style fully vectorized Riichi, 1M/2M steps/s on 8×A100, Tenhou validation, Transformer dict observation. **Direct reference for hydra3.** |
| **TanyaoDojo** | `https://github.com/twu3202/TanyaoDojo` | NOASSERTION (unclear) | Python/JAX + Rust Mortal | Independent 4p riichi research project with a “GPU-vectorized JAX line”; BC/PPO; its MahJax line stopped at −4.66 ± 0.54 placement vs Mortal v4. Not a reusable simulator package; license unclear. |
| **CuMahjong** | `https://github.com/illava/CuMahjong` | MIT | (unspecified) | 2018 repo, ~1 KB, “Tests of GPU to play mahjong.” No implementation of value. |
| **Mjx** | `https://github.com/mjx-project/mjx` | MIT | C++ | CPU MahJong AI framework; paper cites ~40k games/hour. Useful as a CPU rule/oracle baseline. |
| **RiichiEnv** | `https://github.com/smly/RiichiEnv` | Apache-2.0 | Rust + PyO3 | CPU engine, MJAI protocol, 82-action space, 74×34 observation. **Rule oracle and reference arena**, not GPU. |
| **Mortal / Libriichi** | `https://github.com/Equim-chan/Mortal` | AGPL-3.0 | Rust | The Rust simulator behind Mortal; strong rule fidelity and MJAI. Useful as an oracle, but AGPL. |
| **Pgx** | `https://github.com/sotetsuk/pgx` | Apache-2.0 | JAX | Not MahJong, but the API/vectorization pattern MahJax follows (Shogi is the paper’s JAX baseline). Good design reference for fixed-shape `init/step`. |
| **Meowjong** | `https://github.com/VictorZXY/Meowjong` | MIT | Python/Notebook | 3-player riichi RL; relevant only if sanma is in scope. |

**Lesson for the CUDA simulator**: the only proven GPU design in this space is MahJax’s fixed-shape, branchless-ish, mask-driven state machine with cached yaku/shanten and pre-dealt walls. There is no public C++/CUDA riichi engine to copy; the C++ engines (Mjx, Libriichi, RiichiEnv) are rule oracles and throughput baselines, not GPU architecture references.

---

## 6. What “behaves the same as both” can and cannot mean

### 6.1 Can mean (achievable and testable)

- **Same Tenhou rule outcomes** for the same wall and the same abstract action sequence: same legal-action *sets* (modulo encoding), same yaku/fu/score, same honba/riichi/noten/nagashi settlement, same abortive draws, same kan-dora timing, same double/triple-ron behavior, same game-end conditions. The two implementations already appear to target exactly this ruleset; the tables above show no rule contradiction found by reading.
- **Same state semantics**: 136-tile wall, 34 tile types plus red identity, 4 seats, same seat-relative observation frame `[self, shimocha, toimen, kamicha]`.
- **Same per-game outcome distribution** if both are driven by equivalent policies and equivalent wall distributions (not necessarily the same wall stream).
- **Cross-validation**: use RiichiEnv and Mjx/Libriichi as rule oracles, and MahJax’s Tenhou-log validation as a scoring oracle.

### 6.2 Cannot mean (contradictory or requires deliberate duplication)

1. **Same observation tensor.** MahJax emits a dict of arrays; RiichiEnv emits a 74×34 float tensor plus object fields and a dozen alternative encoders. No single array is both.
2. **Same action IDs.** 82 vs 87; MahJax distinguishes tsumogiri, pon-red, and six chi variants; RiichiEnv explicitly does not (`docs/ENCODING.md` limitations).
3. **Same decision sequence / step count.** RiichiEnv consumes a whole claim window in one `step` with simultaneous answers and treats omissions as passes; MahJax consumes one action per step and serializes responders with explicit `PASS`.
4. **Same wall stream under the same seed.** RiichiEnv uses `StdRng` seeded by `splitmix64(seed + hand_index)` and reverses the shuffled vector (`RC/src/state/wall.rs:35-75`); MahJax uses `jax.random.permutation` from a threefry key (`MJ/common/logic.py:331`). Dead-wall layouts also differ (RiichiEnv dora at internal indices 4,6,8… and ura at 5,7,9…; MahJax `deck[9-2k]` dora and `deck[10+n]` rinshan, `MJ/mahjong_4p/constants.py:45-55`).
5. **Same initial dealer.** RiichiEnv always starts at seat 0 (`RC/src/state/mod.rs:165`); MahJax samples the dealer from the PRNG (`MJ/common/logic.py:315-320`). The hanchan is rotated by a random amount.
6. **Same default game length.** RiichiEnv’s Python default is single kyoku; MahJax defaults to half. A caller must pass `4p-red-half` / `round_mode="half"`.
7. **Same illegal-action behavior.** RiichiEnv continues with a penalty draw; MahJax terminates with −1.
8. **Same error/validation contract and same score units** (points vs hundreds).
9. **Same hidden-information boundary.** RiichiEnv exposes a full `state` clone getter (`riichienv-python/src/env.rs:123`) and the MJAI log; MahJax keeps `observe` honest and puts hidden hands behind `observe_privileged`.
10. **Byte-identical trajectories under a shared seed.** Even if the rules match, the RNG, dealer, action vocabulary, and decision granularity differ, so the same seed cannot produce the same trajectory in both.

### 6.3 Recommended contract

Treat “same” as **two layers**:

1. **Canonical rule/state core** (C++/CUDA): Tenhou 4P red hanchan, 25k/30k, no uma, exact scoring and draw rules, canonical action/observation structs, canonical wall provider. This is the layer that “behaves the same” in the meaningful sense.
2. **Per-engine wire adapters**:
   - **MahJax adapter**: 87 actions, 39×48 tokens (hydra3 wire, `mahjax_wire.rs:5-45`), ego dict observation, sequential claim windows, random dealer and JAX threefry wall if bit-exact seeds are required. This is the primary target, because hydra3’s checkpoints, corpus, PPO wire, and parity fixture are MahJax-shaped (`engine_parity.py:38-45`, `mahjax_wire.rs:1-5`).
   - **RiichiEnv adapter**: 82 actions, 74×34 `encode()`, dict-of-actions step with omission=pass, fixed dealer, `StdRng`/splitmix64 wall, MJAI event log. This is the reference-arena target (`native/src/arena/game.rs:32`).

Parity tests to keep:

- **MahJax whole-state digest** against `H3/tests/fixtures/engine_trace.json` via `H3/tests/engine_parity.py` (512 lanes × 24 turns, every 4 turns, all state leaves hashed; any rule, scoring, wall, or call difference fails).
- **RiichiEnv arena seeds** via `H3/tests/test_arena.py` and the native `Arena` (same seeds, same canonical action IDs, same tokens/descriptors).
- **Rule-oracle differential**: same wall + same canonical action sequence through the new core and RiichiEnv core / Mjx / Libriichi; compare scores and yaku sets. This is the only way to certify the scoring edge cases, because reading two implementations cannot prove fu/yaku parity.

### 6.4 Final verdict

- **Rule-level “same as both” is realistic**: both are Tenhou 4p red engines, and the differences found are representational, RNG/dealer, error handling, and configurability — not contradictory rules.
- **Wire-level “same as both” is impossible in one mode**: the observation shapes, action spaces, and step contracts are mutually exclusive. Build one canonical core with two adapters or you will silently break one consumer.
- **Trajectory-level “same as both” is impossible without reproducing each engine’s PRNG and dealer selection**, and even then the decision streams differ.
- Hydra3’s own `docs/NOTES.md:5` already refuses to certify MahJax’s `red_4p` as interchangeable with RiichiEnv’s Tenhou preset. The new simulator should make the same distinction explicit: **match MahJax for training, match RiichiEnv for the reference arena, and prove each separately** rather than claiming a single environment satisfies both.

---

## 7. Open questions / not verified

- **RiichiEnv throughput**: no published steps/s or games/s found; README only claims “High Performance”. `[U]`
- **Exact fu/yaku parity** between RiichiEnv’s `HandEvaluator` and MahJax’s table-based `Yaku`/`Hand` implementation is not established by reading. Both claim Tenhou, but edge cases (pair fu, kan fu, wait fu, pai renkou, chiitoitsu, kokushi variants) need differential fixtures. `[U]`
- **Composite Pao**: MahJax splits the whole ron payment 50/50 and has no notion of “Pao portion only”; RiichiEnv’s Tenhou preset documents the same, but the two implementations were not diff-tested on composite Daisangen + Tsuuiisou hands. `[I]`
- **Four-wind draw edge cases**: RiichiEnv checks each player has exactly one discard and no melds; MahJax additionally requires an uninterrupted first turn. These should agree, but were not tested against each other. `[I]`
- **TanyaoDojo’s JAX line**: only README-level review; license is `NOASSERTION`, implementation not audited. `[U]`
- **Whether `needs_initialize_next_round` is ever set** in 0.4.11: the field is only cleared, never set to true in the core source; round initialization happens directly in `_advance_round`. Hydra3’s empty-step loop (`arena/game.rs:144-153`) is therefore defensive/no-op in this version. `[V]` for the field usage; `[I]` for “no-op”.

---

## 8. Source index

**RiichiEnv**

- Repo: `https://github.com/smly/RiichiEnv`
- PyPI: `https://pypi.org/project/riichienv/` (0.4.11, 2026-10-27)
- Crate: `https://crates.io/crates/riichienv-core` (0.4.11, Apache-2.0)
- Rules doc: `https://github.com/smly/RiichiEnv/blob/v0.4.11/docs/RULES.md`
- Action encoding: `https://github.com/smly/RiichiEnv/blob/v0.4.11/docs/ENCODING.md`
- Feature encoding: `https://github.com/smly/RiichiEnv/blob/v0.4.11/docs/FEATURE_ENCODING.md`
- Python env: `https://github.com/smly/RiichiEnv/blob/v0.4.11/riichienv-python/src/env.rs`
- Local crate: `RC` as defined above.

**MahJax**

- Repo: `https://github.com/nissymori/mahjax`
- PyPI: `https://pypi.org/project/mahjax/` (0.3.3)
- Paper: `https://arxiv.org/abs/2605.20577` (HTML: `https://arxiv.org/html/2605.20577v1`)
- Local vendored source: `MJ` as defined above; pinned commit `d4ca79a49676232f48d275d746d7b26dc50a534d` (`v0.3.3`).

**Hydra3**

- `H3/native/Cargo.toml:22`, `H3/native/reference/Cargo.toml:11`
- `H3/native/src/lib.rs:1-25`
- `H3/native/src/arena/game.rs:32,117-153`
- `H3/native/src/arena/game/window.rs:1-5`
- `H3/native/src/bc/mahjax_wire.rs:5-45`, `H3/native/src/bc/replay.rs:1-5`
- `H3/docs/NOTES.md:5,30`
- `H3/pyproject.toml:10,28,42`
- `H3/python/hydra3/mahjax_runtime.py:71-132`
- `H3/tests/engine_parity.py:38-45`
- `H3/tests/test_arena.py:5`
- `H3/python/hydra3/learn_bc.py:25,275,585`
- `H3/python/hydra3/evaluate.py:8,68`

**Other engines**

- Mjx: `https://github.com/mjx-project/mjx` (MIT)
- Mortal/Libriichi: `https://github.com/Equim-chan/Mortal` (AGPL-3.0)
- Pgx: `https://github.com/sotetsuk/pgx` (Apache-2.0)
- TanyaoDojo: `https://github.com/twu3202/TanyaoDojo` (NOASSERTION)
- CuMahjong: `https://github.com/illava/CuMahjong` (MIT)
- Meowjong: `https://github.com/VictorZXY/Meowjong` (MIT)