# hydra3 parity and benchmark machinery — reference for a new C++/CUDA simulator

Legend: **[R]** verified by reading the cited code; **[V]** verified by executing the pinned engine read-only (commands and results in §8); **[I]** inference from cited code; **[U]** unknown/not determinable from the repo.

Target checkout: `/home/cachybtw/dev/hydra3` (branch `main`, HEAD `2636da20…`, dirty worktree from other agents; `tests/engine_parity.py`, `tests/fixtures/engine_trace.json`, `python/hydra3/engine.py` are unmodified since the initial commit `3bacb6d3`, per `git log`).

---

## 1. `tests/fixtures/engine_trace.json`: format, digest, seeds, replay

### 1.1 Top-level schema and provenance

The whole fixture is 695 bytes and has exactly three top-level keys **[R]** (`tests/fixtures/engine_trace.json:2,11,12`):

```json
{
  "checkpoints": { "0": "e468e5…4e93", "4": "91f612…bcd9", "8": "e2e461…4d05",
                   "12": "a21ba5…9b39", "16": "d89c8e…209c", "20": "70872f…c9d3",
                   "final": "8f5980…64a0" },
  "engine": "/home/cachybtw/dev/hydra3/.pixi/envs/default/lib/python3.15/site-packages/mahjax/__init__.py",
  "turns": 23
}
```

- `checkpoints`: 7 entries. Keys `"0","4","8","12","16","20"` are **turn indices after the step for that turn** (`step` happens before the digest is taken), `"final"` is after the last executed turn. Values are lowercase SHA-256 hex (64 chars).
- `engine`: the `mahjax.__file__` of the recording process (`tests/engine_parity.py:60` builds `{"engine": mahjax.__file__, ...}`). Machine-specific; **never compared** (only `current["checkpoints"] != expected["checkpoints"]`, `tests/engine_parity.py:95`).
- `turns`: the loop variable after `for turn in range(24)`; `23` means all 24 turns ran and none of the lanes made the `break` condition true (`tests/engine_parity.py:49,58`). It is not a count and is not compared.
- The fixture **does not store the seeds, LANES, TURNS, CHECK_EVERY, or the actions**. Those live only in the script: `LANES = 512`, `TURNS = 24`, `CHECK_EVERY = 4` (`tests/engine_parity.py:29-31`), seed constants inline at lines 47/51/54. This is a reproducibility weakness **[I]**: editing the script constants silently changes what the same fixture means. If you extend the fixture, add a `config` block.
- Recording command in the module docstring (`tests/engine_parity.py:5-11`):
  ```sh
  HYDRA3_ENGINE=installed pixi run python tests/engine_parity.py --record
  ```
  Record mode writes `json.dumps(current, indent=2, sort_keys=True) + "\n"` (`tests/engine_parity.py:88`).

### 1.2 Recording configuration (what the oracle actually ran)

- Environment **[R]** `tests/engine_parity.py:45`: `mahjax.make("red_4p", round_mode="half", order_points=[0, 0, 0, 0])`.
  - `red_4p` = `Mahjong4p` with `RED = GameConfig()` (`vendor/mahjax/mahjax/mahjong_4p/config.py:3-6`), i.e. red fives on, double ron on, special abortive draws on, pao on, ippatsu on, kan dora on, ura dora on (`vendor/mahjax/mahjax/common/config.py:8-16`).
  - `round_mode="half"` → `round_limit = 2*4-1 = 7` (`vendor/mahjax/mahjax/common/env.py:70`), i.e. East + South; `one_round=False`, `round_end="auto"` (no dummy-sharing phase) (`common/env.py:67-71,167`).
  - `order_points=[0,0,0,0]` means `_final_score` adds zero uma; only the riichi-stick bonus to first place remains (`vendor/mahjax/mahjax/common/logic.py:1986-1992`).
- Batch: 512 lanes from one root key, not 512 independent seeds **[R]** `tests/engine_parity.py:47`:
  ```python
  state = init(jax.random.split(jax.random.key(20261123), LANES))
  ```
  Lane *i* is the *i*-th output of `jax.random.split`, in order. `init = jax.vmap(env.init)`.
- 24 turns, checkpoint at `turn % 4 == 0`, plus `final` **[R]** lines 49-59.
- The fixture was recorded from the installed pin (engine path is site-packages), but my CPU rerun with the same installed pin reproduced it (see §8) **[V]**. Cross-platform JAX determinism for this trace holds at least CPU-vs-recording.

### 1.3 Action replay and step keys (actions are NOT stored)

**[R]** `tests/engine_parity.py:49-54`:

```python
for turn in range(TURNS):
    legal = state.legal_action_mask
    keys = jax.random.fold_in(jax.random.key(7), turn)
    scores = jax.random.uniform(keys, legal.shape)
    action = jnp.argmax(jnp.where(legal, scores, -1.0), axis=1)
    state = step(state, action, jax.random.split(jax.random.fold_in(keys, 1), LANES))
```

Consequences a new engine must internalize:

1. **There is no stored action trace.** Actions are re-derived every run from the engine's own `legal_action_mask` and a fixed JAX key stream. If the new engine's legal mask differs at any turn, that lane's action changes and all later digests diverge. A mismatch at checkpoint *k* therefore does not localize the first bad turn; the first divergence may be earlier **[I]**.
2. Action choice is `argmax` over 87 scores, masked with `-1.0`, so the selected action is always legal and ties are impossible in practice (float32 uniform); mask width is `LEGAL_ACTION_SIZE = Action.NUM_ACTION = 87` (`vendor/mahjax/mahjax/mahjong_4p/constants.py:46`, `common/action.py:39`).
3. Step keys are per-lane: `split(fold_in(fold_in(key(7), turn), 1), 512)`. JAX default PRNG is `threefry2x32` **[V]** (`jax.config.jax_default_prng_impl == 'threefry2x32'`, JAX 0.11.1).
4. In plain `env.step`, the step key is consumed **only when a round ends**, to deal the next wall: `_prepare_next_round_assets(rng, …)` does `jax.random.permutation(rng, TILE_IDS)` directly on that key (`vendor/mahjax/mahjax/common/logic.py:328-346,336`). Thus the trace's wall sequence is keyed by *step key per turn*, not by a stable deal ordinal. Production rollout uses the opposite keying (see §6.3).
5. The harness needs JAX even to drive a non-JAX engine. For bit-exact debugging, a new harness should additionally dump `(turn, lane, action)` rows so failures localize **[I]**.

### 1.4 The digest algorithm, exactly

**[R]** `tests/engine_parity.py:34-41` (complete function):

```python
def fold(state) -> str:
    digest = hashlib.sha256()
    for leaf in jax.tree.leaves(state):
        array = np.asarray(leaf)
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()
```

Rules, verified against the `JAX 0.11.1` state and reproduced **[V]**:

- **Leaf order** = `jax.tree.leaves` order = depth-first, dataclass field-declaration order. `mahjax._src.struct.dataclass` registers the pytree with `data_fields` in `dataclasses.fields` order and returns a tuple of attributes (`vendor/mahjax/mahjax/_src/struct.py:127-146`). The `constants` `ClassVar` on `EnvState` is not a pytree node (`vendor/mahjax/mahjax/mahjong_4p/state.py:108-115`). 60 leaves total.
- **Per leaf, in this exact order**: ASCII `str(numpy_dtype)` → ASCII `str(numpy_shape)` → raw C-order bytes (`array.tobytes()`, little-endian on this x86-64 host).
- **No separators, no length prefixes, no endianness marker.** The digest is order-sensitive; two serializations must match byte-for-byte.
- **Batching**: the state is `vmap`-ed, so every leaf has a leading lane dimension. E.g. `current_player` is shape `(512,)` (dtype `int8`), `players.hand` is `(512, 4, 34)`, `round_state.deck` is `(512, 136)`. The shape string includes the 512.
- **Dtype strings** are numpy names: `bool`, `int8`, `int16`, `int32`, `uint16`, `float32` (no bfloat16 anywhere in the state).
- **Shape strings** use numpy tuple formatting: `"()"`, `"(512,)"`, `"(512, 4, 34)"`, `"(512, 5)"`, and single-dimension `"(512, 136)"`; a 1-D unbatched shape would be `"(4,)"` with a trailing comma.
- **Payload size**: 2,027 bytes per lane (sum of `size × itemsize` over the 60 leaves, verified by summing the printed leaf sizes **[V]**), i.e. 512 × 2,027 = 1,037,824 raw bytes per checkpoint plus ~60 short ASCII dtype/shape strings. Each checkpoint is therefore a hash of ~1.04 MB.
- `np.asarray(leaf)` copies the JAX array to host; `tobytes()` is C-contiguous. No normalization, no transposition.

### 1.5 The 60 leaves in serialization order

**[V]** via `jax.tree_util.tree_flatten_with_path` on `env.init(key(1))` with the installed pin (unbatched shapes shown; prepend `512` to each shape in the parity batch):

```
 0 .current_player                        int8      ()
 1 .legal_action_mask                     bool      (87,)
 2 .players.hand                         int8      (4, 34)
 3 .players.hand_with_red                 int8      (4, 37)
 4 .players.hand_ids                      int16     (4, 14)
 5 .players.legal_action_mask             bool      (4, 87)
 6 .players.can_win                       bool      (4, 34)
 7 .players.has_yaku                      bool      (4, 2)
 8 .players.fan                           int32     (4, 2)
 9 .players.fu                            int32     (4, 2)
10 .players.melds                        uint16    (4, 4)
11 .players.meld_counts                   int8      (4,)
12 .players.river                        uint16    (4, 24)
13 .players.discard_counts                int8      (4,)
14 .players.riichi                        bool      (4,)
15 .players.riichi_declared               bool      (4,)
16 .players.double_riichi                 bool      (4,)
17 .players.ippatsu                       bool      (4,)
18 .players.furiten_by_discard            bool      (4,)
19 .players.furiten_by_pass               bool      (4,)
20 .players.is_hand_concealed             bool      (4,)
21 .players.pon                          int32     (4, 34)
22 .players.has_won                      bool      (4,)
23 .players.n_kan                        int8      (4,)
24 .players.has_nagashi_mangan           bool      (4,)
25 .round_state.action_history            int8      (3, 200)
26 .round_state.round_step                int32     ()
27 .round_state.history_overflow          bool      ()
28 .round_state.round                     int8      ()
29 .round_state.round_limit               int8      ()
30 .round_state.terminated_round          bool      ()
31 .round_state.honba                     int32     ()
32 .round_state.kyotaku                    int8      ()
33 .round_state.init_wind                 int8      (4,)
34 .round_state.seat_wind                 int8      (4,)
35 .round_state.dealer                    int8      ()
36 .round_state.order_points              int32     (4,)
37 .round_state.score                    int32     (4,)
38 .round_state.deck                     int8      (136,)
39 .round_state.next_deck_ix              int32     ()
40 .round_state.last_deck_ix              int8      ()
41 .round_state.draw_next                 bool      ()
42 .round_state.last_draw                 int8      ()
43 .round_state.last_player               int8      ()
44 .round_state.dora_indicators           int8      (5,)
45 .round_state.ura_dora_indicators       int8      (5,)
46 .round_state.is_abortive_draw_normal   bool      ()
47 .round_state.dummy_count               int8      ()
48 .round_state.is_haitei                 bool      ()
49 .round_state.target                     int8      ()
50 .round_state.n_kan_doras                int8      ()
51 .round_state.kan_declared              bool      ()
52 .round_state.can_after_kan             bool      ()
53 .round_state.can_robbing_kan            bool      ()
54 .step_count                            int32     ()
55 .rewards                              float32   (4,)
56 .pending_rewards                      float32   (4,)
57 .pending_winners                      bool      (4,)
58 .terminated                           bool      ()
59 .truncated                            bool      ()
```

This matches the runtime's own comment that `advance` donates "all 61 (deals, state) buffers" = 60 state leaves + `deals` (`vendor/mahjax/mahjax/common/env.py:132-140`).

Fields a naive reimplementation is most likely to get wrong (each changes the digest):

- `players.hand_ids` is **reserved**: it is initialized to `-1` and nothing fills it (`vendor/mahjax/mahjax/mahjong_4p/state.py:38-40`). A new engine that stores real physical tile ids there will mismatch.
- `melds` uses `EMPTY_MELD = 0xFFFF` sentinel (`vendor/mahjax/mahjax/common/meld.py:24`); `river` uses `EMPTY_RIVER = 0xFFFF` (`common/tile.py:112`).
- `action_history` is `(3, 200) int8` with a separate `round_step` cursor and `history_overflow` flag; cursor is per-round, not `EnvState.step_count` (`state.py:64-75`).
- `round_state.deck` is the full 136-tile wall **in tile encoding**, including the 14-tile dead wall and the shuffled order (`vendor/mahjax/mahjax/common/logic.py:328-346`). Red fives are encoded as tile ids ≥ 34 in the face-down wall when `use_red_fives` (walls are left as physical tiles because `_apply_red_five_config` is a no-op for RED, `logic.py:115-118`).
- `ura_dora_indicators`, `pending_rewards`, `pending_winners`, `rewards`, `step_count` are all hashed even when zero.
- Scores are in units of 100 points; `init_wind`/`seat_wind` are absolute starting winds; `dealer` is the absolute seat.
- Ranks are **not** in the state (see §6.6).

### 1.6 Checkpoint set and recorded values

**[V]** (fixture and reproduced):

| checkpoint | SHA-256 |
|---|---|
| turn 0 | `e468e514d0a72efba1347c75aabb2a1c9669fb0b26dc813009534574e16d4e93` |
| turn 4 | `91f612c26411fabc5f1f75bd9525c40d1f2e870cbe37a53807e18c345ab3bcd9` |
| turn 8 | `e2e461c3cc0e91431dba86a6a8fad6df0956d95aba5ca5bb4c9da766e9b44d05` |
| turn 12 | `a21ba5055c55e8538b7afc8c1f47336d8e374f41d6089adbcf0207d8672d9b39` |
| turn 16 | `d89c8e274a7bcbba347825a31f4ba8f6c35e520d3babd8a6cfa55d2d2ef9209c` |
| turn 20 | `70872f640ffd5d9b0474e367619f90b43dae51e647cf524df9e489e8a4b9c9d3` |
| final (turn 23) | `8f59800cf05cee6037e1cdcfc46237adc584606ee699732ed8637db1bab464a0` |

### 1.7 Golden values for a smoke test (derived on CPU from the installed pin) **[V]**

- Lane 0 after `init(split(key(20261123),512))`: `dealer=2`, `next_deck_ix=82` (the dealer's 14th tile was already drawn during init), `deck[:8] = [29, 9, 16, 3, 32, 12, 8, 19]`, `sha256(deck bytes) = 549367e6143a1c0b277020b161693727d647b2cdd344595c5f9c3e3d1a71f80f`.
- Lane 511: `dealer=2`, `next_deck_ix=82`, `deck[:8] = [10, 20, 0, 0, 6, 29, 16, 17]`, deck sha256 = `e1c1e8b39389e355f9ee1d6e84b1c5fc3a6d1c2d0360319cd26acde55bc2d2dd`.
- Turn 0: actions for lanes 0..7 = `[21, 10, 5, 27, 0, 12, 10, 3]`; legal counts = `[11, 13, 13, 14, 14, 13, 12, 12]`.
- Actions taken by lane 0 on turns 0..23:
  `[21, 8, 3, 78, 14, 19, 2, 71, 15, 27, 31, 75, 33, 30, 75, 33, 24, 33, 18, 27, 7, 18, 0, 71]`
- Actions taken by lane 511 on turns 0..23:
  `[18, 84, 19, 31, 84, 26, 71, 20, 32, 18, 33, 8, 84, 10, 75, 2, 75, 30, 12, 7, 82, 19, 71, 32]`
- After turn 23 (the `final` digest): all 512 lanes are still in `round_state.round == 0`; `terminated_round == 0` and `terminated == 0` for all lanes; `players.has_won == 0` everywhere; 2 lanes had their score reduced by a riichi stick (`kyotaku` total 2); total `n_kan = 9`; `history_overflow = 0` **[V]**.

Action ID meanings for the vectors: `<37` discard tile id 0..36; `37..70` closed/added kan; `71` tsumogiri; `72` riichi; `73` tsumo; `74` ron; `75/76` pon/pon-red; `77` open kan; `78..83` chi variants; `84` pass; `85` kyuushu; `86` dummy (`vendor/mahjax/mahjax/common/action.py:23-39`).

### 1.8 Coverage warning (critical for the validation plan)

The trace is **opening-only**: 512 lanes × 24 decisions, all inside round 0, no round transition, no win, no exhaustive draw, no game end, no terminal score, no `_final_score` uma/stick settlement path, and no deal-ordinal wall refill **[V]**. It does exercise: init (dealer + wall + 13-tile hands + first draw), legal-mask generation, discard/tsumogiri, riichi declaration (and the score deduction/kyotaku), pon, chi, ankan-type actions (9 kans), pass, furiten flags, action history and dora/ura buffers. It does **not** pin scoring, round transitions, wall re-deal RNG, exhaustive draw, pao, double ron, or rank computation. Those require additional traces (see §7, Phase 5).

---

## 2. `tests/engine_parity.py` mechanics

### 2.1 What it compares

- Runs `check_waits()` unconditionally (`tests/engine_parity.py:84`), then `trace()`.
- Default mode loads the fixture and compares the **entire checkpoint dict** with `!=` (`tests/engine_parity.py:94-95`). **Tolerance is zero**: SHA-256 hex string equality. There is no per-field, per-turn, or float tolerance.
- It does not compare `engine` or `turns`.
- `trace()` stops early only when **all** lanes are `terminated | truncated` (`tests/engine_parity.py:55-58`); otherwise it always runs 24 turns. `final` is always appended (`:59`).

### 2.2 Loading and failure reporting

- Fixture path is script-relative: `Path(__file__).with_name("fixtures") / "engine_trace.json"` (`:28`).
- Default mode: if missing → prints `FAIL: missing fixture <path>` and returns 1 (`:91-93`).
- On mismatch it iterates the **expected** dict in JSON file order and prints the first differing turn, then returns 1 (`:96-100`). Because the file was written with `sort_keys=True`, that order is lexicographic (`"0","12","16","20","4","8","final"`), not chronological. If the only difference is an *extra* checkpoint in `current`, the dict comparison fails but the loop prints nothing and returns 1 silently **[R]**: `:95-99`.
- Success prints `OK: N checkpoints reproduce the pinned trace (T turns)` and returns 0 (`:101-104`).
- `check_waits()` is a real assertion gate: it constructs six 13-tile hands as 37-wide counts (`np.bincount(..., minlength=37)`), feeds them as `int8` to `Hand.is_tenpai`, and asserts exact boolean arrays for both the 37-wide and `Hand.to_34`-flattened representations (`:63-80`). It covers a tenpai hand, a non-tenpai hand, an invalid 4-copy hand, a seven-pairs hand, thirteen orphans, and a dead-wait single-tile change. A failure here raises `AssertionError` (uncaught) and exits non-zero with a traceback.
- `--record` mode still runs `check_waits()` first, then writes the fixture and prints `recorded N checkpoints from <engine>` (`:84-90`).

### 2.3 Pytest integration

**There is none** **[R]**:
- `pyproject.toml:62` sets `testpaths = ["tests"]`; pytest's default `python_files = test_*.py` does not collect `engine_parity.py`, and the file has no `test_*` functions or fixtures.
- It is invoked manually, as a documented gate: `pixi run --locked python tests/engine_parity.py` (`python/hydra3/PERFORMANCE.md:28`), and `HYDRA3_ENGINE=installed pixi run python tests/engine_parity.py --record` to re-record (`tests/engine_parity.py:11`).
- `pixi run test` does **not** run it (`pyproject.toml:52-54` only runs pytest lanes).
- Its only signals are stdout and exit code (`raise SystemExit(main())`, `:109`).
- It imports `hydra3` and then `mahjax`; `hydra3` resolves through the editable install (`.pixi/envs/default/lib/python3.15/site-packages/hydra3.pth`), so `pixi run build`/`maturin develop` must have installed the package first **[I from env layout]**. It calls `engine.select()` (`:24`) before importing `mahjax`, so the default run tests the vendored tree and `HYDRA3_ENGINE=installed` tests the site-packages pin (`python/hydra3/engine.py:21-33`).
- Measured runtime: 81.2 s on CPU for the full 24-turn 512-lane trace including JAX compilation **[V]**.

---

## 3. Tests that constrain a new engine

Pytest lanes: `test` = `pytest -q -n 4 --dist loadscope -m "not gpu"` then `pytest -q -m "gpu"` (`pyproject.toml:52-54`); the only marker is `gpu` (`pyproject.toml:63-65`). GPU lane is serial. JAX caches are redirected to `.pixi/jax-cache`.

| File / test | Lane | What it pins for an engine |
|---|---|---|
| `tests/engine_parity.py` (whole file) | **not pytest** | Whole-state digests for 512 lanes × 24 turns; tenpai lookup in both 37- and 34-wide hands. Exact equality. |
| `tests/test_bc_stream.py::test_mahjax_rust_wire_parity` (`:232`) | CPU (no marker; sets `JAX_PLATFORMS=cpu` at `:233`) | MahJax state → actor wire: one 180-step game (`:292`), MahJax `actor_tokens` (39×48) and `action_descriptors` vs the Rust arena replaying the same MJAI events. Requires row/seat equality (`:450`), **exact** legal descriptor equality per decision (`:451`), and bf16 token equality except red-identity coordinates `(row<34, col in {5,17,26,35,44})` (`:452-456`). Column 5 = `VISIBLE_RED`; 17/26/35/44 = the `red` field of copy records 0..3 (`python/hydra3/mahjax_tokens.py:14-23`), tolerated because MahJax meld encoding cannot retain every red identity (`mahjax_tokens.py:60-64`). |
| `tests/test_bc_stream.py::test_replay_mjai_dialects_compression_and_riichi_pon_lookahead` (`:188`) | CPU | Rust MJAI replay only (raw/zstd/gzip/nested; scores; action IDs 72/75/74). Not MahJax, but pins the event dialect the wire test reuses. |
| `tests/test_bc_stream.py::test_index_mjai_corpus...` (`:135`), `test_streaming_bc_cpu_train_eval_and_resume` (`:459`), `test_bc_profile_is_opt_in...` (`:526`) | CPU | Corpus indexing/BC/resume; no engine rules. |
| `tests/test_bc_stream.py::test_streaming_bc_cuda_graphed_smoke` (`:540`), `test_bc_gather_replay_preserves_rows_and_schedule` (`:584`) | GPU | BC training/gather CUDA graphs; not rules. |
| `tests/test_evaluate.py::test_self_comparison_cancels_exactly_after_wall_rotation` (`:11`) | GPU (`@pytest.mark.gpu` `:10`, CPU fallback in code) | One block of four rotated lanes on one wall ⇒ `completed_hanchan == 4`, placements `[1,1,1,1]`, rank delta exactly 0.0, no bootstrap interval (`:16-20`). Pins wall-sharing + rank semantics. |
| `tests/test_arena.py` (all 6 tests, `:56-142`) | CPU (no marker) | **Rust** arena (`hydra3._arena`), seed `0x5EED_0001` (`:18`): empty batch, duplicate-seed/zero-worker rejection, invalid-id atomicity, only first dora indicator revealed (`:96`), stable slot rows (`:108`), and same seed → byte-identical batches until terminal with `term` ≤ 30,000 steps and a 1..4 rank permutation (`:120-142`). `Game::open(seed)` drives `riichienv_core` with Tenhou rules (`native/src/arena/game.rs:31-33`), so this is **not** MahJax bit-parity. |
| `tests/test_learn.py` (8 tests) | CPU except `test_cuda_smoke` (GPU `:205-207`) | Scripted-arena PPO/BC contract: per-seat credit, frozen snapshot, archive grouping, forced rows, record round-trip, deterministic minibatch stream, torch RNG untouched. Pins the collector's row/seat/decision semantics a new arena must feed. |
| `tests/test_learn_data.py` (3 tests) | CPU | Corpus flatten/padding, terminal rank validation, unpickling allowlist. |
| `tests/test_model.py` (6 tests) | CPU | Policy geometry/masking/candidate-order invariance; not engine behavior. |
| `tests/test_checkpoint.py` | CPU | Checkpoint round-trip exactness. |
| `tests/test_compiled_actor.py` | GPU (`pytestmark`, `:7`) | CUDA-graph actor replay keeps archived values and all legal moves, including 17-candidate width. |

Fixture inventory:

- `tests/fixtures/` contains **only** `engine_trace.json` **[V]**. There are no other fixture files.
- `tests/__init__.py` is a docstring; `tests/learn_support.py` is a test double (no data).
- MJAI corpora are synthesized inline (`_dialect_a_riichi_pon_game` `test_bc_stream.py:35`, `_dialect_b_jade_game` `:91`).
- `assets/` is only two webp images; `benchmarks/mahjax/*.json` are records, not test fixtures.

---

## 4. Benchmark records: schema, numbers, target

### 4.1 `benchmarks/mahjax/rtx-5070-self-play.json`

Metadata **[R]**:
- `device = "NVIDIA GeForce RTX 5070"` (`:2`), `driver = "620.73.04"` (`:3`), `initial_checkpoint_sha256 = 78d9fabcfede5debc7de27a95b63f8896f5650759e3f3a53cdc2b8227475ff9d` (`:4`).
- `invocation = "pixi run --locked agent ppo <default-init> <output> --generations N --telemetry"` (`:5`); the ignored local profile `ppo.local.args` adds `--device=cuda --torch-threads=1 --games=1024 --minibatch=1024 --epochs=1 --attention=auto --fused-adamw --compile-learner --graph-actor --no-compile-actor --telemetry`.
- `games = 1024`, `minibatch = 1024`, `epochs = 1`, `warmup_generations_excluded = 1` (`:6-9`).
- `timing = "from first included collect start through last included checkpoint end, including gaps and learning"` (`:10`).

Throughput blocks (all counts are complete hanchan / archived actor decisions):

| block | gens | hanchan | decisions | elapsed s | collect s | learn s | e2e /s | collection /s | learner /s |
|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 1–4 | 4,096 | 4,287,425 | 126.609 | 62.643 | 63.918 | 33,863.38 | 68,442.66 | 67,077.33 |
| `optimized_same_generation_window` | 1–4 | 4,096 | 4,294,859 | 112.289 | 46.223 | 66.014 | 38,248.34 | 92,916.64 | 65,059.44 |
| `optimized_sustained` | 1–8 | 8,192 | 8,474,414 | 224.215 | 93.990 | 130.121 | **37,795.92** | **90,163.26** | 65,127.40 |

`all_archives_on_gpu = true` in all three. `matched_percent_change`: collection **+35.76%**, e2e **+12.95%** (`:50-52`), measured on the matched gens 1–4.

Derived **[I]**: sustained average = 8,474,414 / 8,192 = **1,034.47 decisions per hanchan**; collection cost = 11.09 µs/decision; at 1,024 lanes that is **11.36 ms per turn**; collection is 41.9% of sustained wall time (learner 58.0%).

Also recorded:
- `fixed_input_parity` (`:54-73`): 1,024 complete hanchan, 1,090,939 decisions, `rollout_sha256 = d57cc38d…dd0f5`, `packet_count = 21,504`, `step_state_action_sha256 = 01e387c8…0372`, and tenpai wait cases width 34 and 37 over 46,848 hands each with 35,998 tenpai and **0 mismatches**. **No code in the repo produces these hashes** (grep only finds the JSON), so they are currently non-reproducible from source **[U]**; their field definitions are undocumented. They are, however, the strongest recorded full-hanchan replay evidence (`docs/NOTES.md:26`: observations, legal actions, sampled actions, behaviour probabilities, values and final scores matched across 1,024 hanchan).
- `microbenchmarks` (`:75-80`): `legal_rules_step_ms` 5.86836445 → 2.1767231; `packet_median_ms` 1.00801966 → 0.97594991. Unit is not stated; the names and magnitudes imply per 1,024-lane turn **[I]**. Combined optimized engine+packet ≈ 3.153 ms/turn ⇒ ≈324.8k decisions/s engine-side ceiling; engine is ~28% of the 11.36 ms collection turn.
- `input_files`: SHA-256 of the run logs (`before.log`, `final.log`, `full-installed.log`, `full-final.log`, `check.log`, `packet-ab.log`, `base.log`, `lookup.log`) (`:81-90`).

### 4.2 `benchmarks/mahjax/rtx-5070-move-scorer.json`

- `format = "hydra3.move-scorer-qualification.v1"` (`:2`), same device/driver/checkpoint (`:3-5`). `configuration` (`:6`) states both arms use the same default policy and direct tile lookup, bf16 autocast, full hanchan, 1,024 games, 1,024-decision minibatches, one epoch; compiled scorer changes execution shapes only and never removes legal actions.
- `training` (`:7-63`): 9 consecutive generations, first excluded, 1,024 games + 1 PPO epoch per generation; identical generation seeds and legal engine, trajectories may diverge from the first actor call.

| arm | games | decisions | updates | elapsed s | collect s | learn s | e2e /s | collection /s | learner /s |
|---|---|---|---|---|---|---|---|---|---|
| eager | 8,192 | 8,486,960 | 8,292 | 202.415 | 92.025 | 110.288 | 41,928.44 | 92,224.34 | 76,952.73 |
| compiled | 8,192 | 8,490,399 | 8,297 | 183.114 | 72.689 | 110.322 | 46,366.84 | **116,804.83** | 76,959.86 |

`percent_change`: e2e +10.586%, collection +26.653%, learner +0.009% (`:58-62`). Generation rates (8 values per arm) are 41.2–43.1k eager, 44.5–48.4k compiled (`:22-30`, `:47-55`).
- `legal_decisions` (`:65-106`): 16,905 decisions compared at same weights; 17 changed action IDs (0.1006%); 0 legal-id mismatches; 0 illegal choices in both; legal probability-mass TV mean 8.55e-5, max 2.064e-3, p95 5.26e-4; logits max abs error 0.03125; values max abs error 0.0078125.
- `legal_stress_cases`: 33 cases, 128 synthetic layout rows, 33 compiled hits, 3 fallbacks, 0 illegal choices.
- `placement` (`:108-153`): 16,384 games/arm, 4,096 wall blocks; mean rank eager-trained/eager-scorer 2.45111, eager-trained/compiled 2.45221, compiled-trained/compiled 2.64801; same-weights control estimate 0.00110 (95% CI −0.00562..0.00799); primary contrast estimate 0.19690 (95% CI 0.17346..0.22070); gate margin +0.03, `pass: false`, `training_wall_overlap: 0`. Design: same independent walls from every focal seat vs three copies of the same frozen opponent; greedy bf16 at evaluation; training keeps sampling.
- `inputs`/`evidence_sha256` (`:155-167`): checkpoint/corpus hashes and hashes of `training.json`, `legality.json`, `placement/*`, `protocol.txt`, `placement.py`, `legality.py` — those artifacts are **not** in the repo **[U]**.

### 4.3 Target for the new engine

- **North star**: `optimized_sustained.collection_per_s = 90,163.26 decisions/s` and `end_to_end_per_s = 37,795.92` under the §4.1 configuration. These are same-machine paired comparisons, not CI thresholds (`python/hydra3/PERFORMANCE.md:26`).
- The metric counts **every archived decision row**, including forced single-legal-action rows (archive stores any active row with `legal > 0`; `legal == 1` is flagged `forced`; `python/hydra3/learn_collect.py:438-455`, `learn_ppo.py:393-394`). It is not “non-forced decisions” or “actor forwards”.
- To match the record, a **1024-decision turn** (all lanes active) must complete in **≤ 11.36 ms** wall-clock including policy scoring, sampling, archiving and engine step. The recorded engine+packet microbench budget is **≤ ~3.15 ms/turn** (optimized) vs 6.88 ms (baseline), so an engine 2.2× faster than the baseline is the historical bar **[I from the microbench fields]**.
- Because the learner is 65.1k decisions/s and ~58% of sustained time, doubling engine speed alone yields e2e ≈ 1/(5.5 µs + 15.35 µs) ≈ 48k decisions/s, not 180k. A new engine cannot beat 37.8k e2e without also not regressing the learner.
- For an engine-only microbenchmark, report: lanes, active decisions, `batch()` + `step()` ns per turn, decisions/s = active rows / time, over the full hanchan length distribution (games end at different times), and separately at full 1,024 active lanes. A single fixed 24-turn opening benchmark is not comparable.

---

## 5. Reproducibility contract

### 5.1 Engine selection (`python/hydra3/engine.py`)

- `VENDOR_ROOT = <repo>/vendor/mahjax` (`:17`), `ENGINE_ENV = "HYDRA3_ENGINE"` (`:18`).
- `select()` (`:21-33`): reads the env var, default `"vendor"`; **rejects any value other than `vendor` or `installed`** (`:24-26`); if `installed`, returns without touching `sys.path`; if `vendor`, checks `<VENDOR_ROOT>/mahjax/__init__.py` exists and does `sys.path.insert(0, VENDOR_ROOT)` (`:28-32`).
- `loaded_from()` (`:36-40`) imports `mahjax` and returns its resolved `__file__` — the only reliable way to assert which engine is live.
- Because it prepends to `sys.path`, it only wins if called **before** the first `mahjax` import (docstring `:3-10`). All production entry points go through `mahjax_runtime._program()` which calls `engine.select()` then `import mahjax` (`python/hydra3/mahjax_runtime.py:64-70`).
- **Integration seam for a new engine**: `select()` currently has no third choice and `_program()` imports `mahjax` and calls `mahjax.make`, `env.init`, `env.step_with_prepared`, `_prepare_next_round_assets`, `actor_tokens`, `action_descriptors` (`mahjax_runtime.py:64-170`). To swap the simulator you must either (a) add a branch in `engine.py` + adapt `_program`, or (b) expose a MahJax-compatible module (same `State` pytree/attribute names and `init`/`step`/`step_with_prepared`/`_prepare_next_round_assets`) so the rest of the runtime is untouched.** **[I]**

### 5.2 Pin and AOT cache

- `pyproject.toml:42` pins `mahjax = { git = "https://github.com/nissymori/mahjax.git", rev = "d4ca79a49676232f48d275d746d7b26dc50a534d" }`; `docs/NOTES.md:5` states this is MahJax 0.3.3 and the `red_4p` half-game preset without placement bonuses, not certified interchangeable with RiichiEnv's Tenhou preset.
- JAX/JAXLIB pinned `==0.11.1` with `cuda13` extras (`pyproject.toml:40-41`). The default PRNG is `threefry2x32` **[V]**.
- The AOT fingerprint (`mahjax_runtime.py:189-215`) hashes: `v1|jax version|jaxlib version|machine|device platform|device kind|tokens_bf16|HYDRA3_ENGINE|sorted XLA_FLAGS`, then the bytes of `engine.py`, `mahjax_actions.py`, `mahjax_runtime.py`, `mahjax_tokens.py`, and every `*.py` under the imported `mahjax` package, named by basename. So editing the vendored engine invalidates cached executables automatically; `HYDRA3_ENGINE` changes the key. **A new engine supplied as a compiled `.so` would not be hashed unless you add it to this list** — stale `.jexec` reuse is a real hazard **[I]**.
- The fixture's `engine` field records the absolute import path but is not compared, so machine differences are harmless.

### 5.3 What requires re-recording the trace

Per `tests/engine_parity.py:5-11` and `docs/NOTES.md:30` ("Re-record it only when engine behaviour is expected to change"):

Required:
- Any deliberate change to rules, scoring, wall dealing, legal actions, call/meld handling, dora/ura, or state layout/dtypes/field order (the digest hashes all of them).
- Changing `LANES`, `TURNS`, `CHECK_EVERY`, or the seeds: the fixture does not record them, so the old fixture becomes semantically wrong **[I]**.
- Changing JAX such that `split`/`fold_in`/`permutation`/`randint` streams change (the trace's walls and dealer are PRNG-derived; the permutation implementation is a sort-based shuffle in `jax/_src/random/core.py:792-820`, not a stable API guarantee) **[I]**.

Not required:
- Performance-only changes.
- `mahjax_tokens.py`/`mahjax_actions.py` observation changes: tokens/descriptors are not part of the state digest. They are pinned separately by the wire parity test.
- `HYDRA3_ENGINE=installed` vs `vendor`: the trace is from `installed`; the default `vendor` run is expected to reproduce it. (I verified `installed` only; vendored-tree reproduction was not run — see §9.)
- Adding new tests/benchmarks.

Provenance: fixture, harness and engine selector are all unchanged since initial commit `3bacb6d3` (`git log -- tests/fixtures/engine_trace.json tests/engine_parity.py python/hydra3/engine.py`).

---

## 6. RNG and seed contract

### 6.1 The semantic seed primitive

**[R]** `python/hydra3/runtime.py:19-29`:

```python
entropy = [root & 0xFFFFFFFF, root >> 32, index & 0xFFFFFFFF, index >> 32]
encoded = purpose.encode("utf-8")
entropy.append(len(encoded))
entropy.extend(int.from_bytes(encoded[i:i+4], "little") for i in range(0, len(encoded), 4))
return int(np.random.SeedSequence(entropy).generate_state(1, dtype=np.uint64)[0])
```

- Coordinates are `(root u64, purpose string, index u64)`, with the purpose length and UTF-8 words as extra entropy. This avoids Python's process-randomized hash (`runtime.py:23-24`). Requires `numpy`'s `SeedSequence` (numpy 2.5.5 pinned).

Known purpose strings:

| Purpose | Site | Used for |
|---|---|---|
| `train/game` | `learn_collect.py:21`, `:318` | one unique u64 per self-play game, index 0,1,2,… skipping duplicates |
| `train/action-sampling` | `learn_collect.py:22`, `:425` | Torch generator seed for action sampling |
| `eval/wall` | `evaluate.py:61` | one u64 wall per evaluation block |
| `eval/block-bootstrap` | `evaluate.py:37` | numpy RNG for the descriptive interval |
| `model/init` | `cli.py:31` | `torch.manual_seed` for `init` |
| `<command>/generation` | `cli.py:127` | per-generation seed (`ppo/generation`, `bc/generation`) |
| `bc/epoch`, `bc/chunk` | `learn_bc.py:900,983,1082` | epoch/file-order and chunk sampling |

### 6.2 Rollout seeds (self-play)

- `cli.py:127`: `seed = derive_seed(args.seed, f"{args.command}/generation", generation)`; `generation` starts at the checkpoint's `updates` (`cli.py:118-127`).
- `collect_generation(model, games, seed, …)` requires `0 <= seed < 2**64` (`learn_collect.py:414-418`), derives `seeds = _game_seeds(seed, games)` (unique `derive_seed(root, "train/game", i)`, `:313-324`, `:423`), and a sampling seed `derive_seed(seed, "train/action-sampling", 0)` (`:425`).
- The **engine receives only the u64 game seeds**, one per lane, in list order (`MahJaxArena(seeds, device)`, `:345-348`). It does not receive the sampling seed; actions arrive from the host.
- `Rollout` requires unique seeds (`learn_collect.py:64-68`) and one decision count per game (`:77-83`).

### 6.3 Arena seed → wall mapping (production, deal-number keyed)

**[R]** `python/hydra3/mahjax_runtime.py:74-86,127-168,386`:

```python
words = np.asarray([(seed & 0xFFFFFFFF, seed >> 32) for seed in seeds], dtype=np.uint32)
roots = fold(jax.vmap(jax.random.key)(words[:, 0]), words[:, 1])   # vmap(jax.random.fold_in)
deals = jnp.zeros(n, dtype=jnp.uint32)
state = init(fold(roots, deals))                                    # round 0
prepared = prepare_batch(fold(roots, deals + 1))                    # assets for round 1
```

and on each step (`:135-158`):

```python
redealt = (before.round != after.round) | (before.honba != after.honba)
consumed = redealt & ~updated.terminated
new_deals = deals + consumed.astype(jnp.uint32)
...
refilled = prepare_batch(fold(roots[idx], new_deals[idx] + 1))
```

Therefore **wall for deal ordinal d is**:
- d = 0: `init(fold(root, 0))`, which internally does `dealer_key, wall_key = split(rng)`; dealer = `randint(dealer_key, 0, 4)`; wall = `permutation(wall_key, TILE_IDS)` (`vendor/mahjax/mahjax/common/logic.py:304-313,336`).
- d ≥ 1: `_prepare_next_round_assets(template_state, fold(root, d))` → wall = `permutation(fold(root, d), TILE_IDS)` **directly, with no split**, and no dealer draw. Dealer thereafter rotates by rule (`_carry_over`, `logic.py:2024-2060`), not RNG.
- The comment at `mahjax_runtime.py:141` states why: "Key walls by deal ordinal so policies taking different numbers of turns still share walls." `docs/NOTES.md:5` says the same ("walls are keyed by deal number rather than action count").
- `prepared` holds assets for the *next* deal and is refilled only for lanes that redealt; `_REFILL_WIDTH = 32` and a pending flag handle overflow (`mahjax_runtime.py:28-31,144-158`).
- Note the asymmetry: **round 0 uses the second half of `split(fold(root,0))`, later rounds use `fold(root,d)` unsplit**. A reimplementation that splits every deal will produce different hands from round 1 onward **[I]**.

**Contrast with the parity trace**: `tests/engine_parity.py:54` passes a per-turn step key to plain `env.step`; if a round ends, the next wall is `permutation(step_key)` (unsplit, `logic.py:328-336`). The trace never reaches a round transition, so it does not exercise this path. Production rollout and the trace therefore use two different wall-keying schemes; a new engine must support both if it wants to reproduce both the fixture and the PPO rollout.

### 6.4 Evaluation walls

**[R]** `python/hydra3/evaluate.py:43-90`:
- `blocks` wall blocks, `cohort` batches (default 32, CLI `--cohort`).
- `walls = [derive_seed(seed, "eval/wall", i) for i in range(first, min(first+cohort, blocks))]` (`:60-62`).
- `lanes = [wall for wall in walls for _ in range(4)]` (`:66`): **the same wall seed is repeated four times**, one per focal seat. Every lane plays independently from the same wall; the focal seat is `lane % 4` (`:75`). This means the simulator must accept duplicate seeds in one batch and keep states independent; the Rust arena rejects duplicates (`native/src/arena.rs:42-47`, `tests/test_arena.py:64`), the MahJax arena does not check (`mahjax_runtime.py:367-400`).
- Each step, `_select` picks `argmax` logits for candidate/ reference per seat (`evaluate.py:13-27`), so walls stay shared while actions diverge.
- Results: `completed_hanchan = 4*blocks`, `rank_by_focal_seat`, `placements_first_to_fourth`, `rank_delta_vs_mean_opponent_lower_is_better = fmean(contrasts)`, and a descriptive interval from 2,000 multinomial resamples (`:82-90`, `:30-38`). The contrast per block is `(4*fmean(focal ranks) - 10)/3` (`:81`).
- The self-vs-self test pins the rotation: one block ⇒ 4 hanchan, placements [1,1,1,1], delta 0.0, no interval (`tests/test_evaluate.py:16-20`).

### 6.5 Host-side sampling

- Self-play action sampling is Torch, not the engine: `torch.multinomial(log_probs.exp(), 1, generator=torch.Generator().manual_seed(derive_seed(seed, "train/action-sampling", 0)))` (`learn_collect.py:308-310,376-381`).
- Evaluation is greedy `argmax` (`evaluate.py:23`).
- Consequence: a new engine does not need to reproduce Torch sampling for rules parity; walls are shared by deal number regardless of how many turns policies take. `python/hydra3/PERFORMANCE.md:28` explicitly says numerical/sampling differences do not require bit-for-bit trajectories but do require a playing-strength check.

### 6.6 Outcome semantics (what “bit-identical” must include besides walls)

**[R]** `python/hydra3/mahjax_runtime.py:699-726`:
- `outcomes()` reads `round_state.score`, `round_state.init_wind`, `terminated`, `truncated` from every live lane, requires all `terminated` and none `truncated`, then:
  ```python
  order = np.lexsort((self._final_winds, -self._final_scores), axis=1)
  ranks = ...  # rank 1..4 in that order
  return torch.from_numpy(self._final_scores * 100), torch.from_numpy(ranks)
  ```
  i.e. scores are converted from 100-point units to points by `×100`; ranks sort by descending score, ties broken by **ascending `init_wind`** (the wind the player started the game with). `_rank_order` inside the engine does the same (`vendor/mahjax/mahjax/common/logic.py:1981-1992`).
- Game end: `_is_game_end` (`logic.py:1995-2021`): ends if any score < 0, after the last extra round with dealer not continuing, or at/after South-4 when the deal passes and someone has ≥30,000; otherwise sudden-death rounds extend. `round_limit` = 7 for half-game. `_final_score` adds uma (`order_points`, zero here) and gives all riichi sticks to first place.
- Truncation: MahJax's own `step` never sets `truncated` (only `terminated`); the arena sets `truncated` for an invalid action and raises after 4,096 decisions (`mahjax_runtime.py:127-140,644-652`; `common/env.py:122-184,243`). A new arena should mirror that contract.
- `batch()` emits one row per **active** lane (`active = playing.nonzero()`, `mahjax_runtime.py:644-660`), so terminal lanes stop producing decisions; `legal == 0` for an active row is an error (`:650-651`), and width is `counts.max()`.

### 6.7 What a new engine must accept to be bit-identical

Minimum interface (matches how hydra3 consumes the engine):

1. `init(seed_u64)` or `init(lane_key)`: u64 seed interpreted as `(seed & 0xFFFFFFFF, seed >> 32)` → `fold_in(key(low), high)`; then `init(fold(root, 0))`.
2. `step(state, action_id:int32, key)`: action IDs 0..86 with MahJax semantics; `key` only used when a round ends to deal the next wall (or ignored when pre-dealt assets are supplied).
3. Deal ordinal for production walls: `wall(d) = permutation(fold(root, d))` for d≥1, round 0 via init's split; both JAX `fold_in` and `permutation` must be reproduced, or the harness must inject per-deal decks/keys precomputed by JAX **[I; recommended parity path]**.
4. Per-seat legal masks (`bool[87]`, matching `players.legal_action_mask` and the top-level current-player mask) and the exact state buffers listed in §1.5, including reserved/sentinel fields.
5. Duplicate seeds in one batch (evaluation), independent states, no uniqueness check.
6. Terminated/truncated flags, final `score` in 100-point units, and the lexsort rank rule (`-score`, then `init_wind`).
7. For the actor wire: `actor_tokens` → 39×48 float32 (bf16 on device) and `action_descriptors` → 16-int32 rows (`python/hydra3/model_schema.py:3,15,32,46`; `python/hydra3/mahjax_tokens.py:276-277`), byte-compatible with the Rust wire except red-identity columns (§3).

If any of 1–6 cannot be made bit-identical, the documented fallback is a fixed-input replay (the `fixed_input_parity` concept): precompute the pin's walls/actions and feed them to the new engine, hash the same observations/legal actions/actions/scores, and compare. The repo has no committed implementation of those hashes (§4.1) **[U]**.

---

## 7. Validation plan for the new engine

Ordered from cheapest to strongest. Each step should be its own script or pytest test; all use the installed pin as oracle unless noted.

### Phase 0 — state schema conformance (seconds)
1. Serialize a freshly initialized lane through the §1.5 60-leaf schema; assert dtype, shape, and the 2,027-byte per-lane payload. Compare against the pinned `tree_flatten_with_path` dump (the table above).
2. Assert `hand_ids == -1` everywhere, `melds == 0xFFFF` in empty slots, `river == 0xFFFF`, `deck` length 136, `dora_indicators` length 5, `action_history` `(3,200)`.

### Phase 1 — one-lane init smoke (seconds)
3. `init(split(key(20261123),512)[0])`: `dealer == 2`, `next_deck_ix == 82`, `deck[:8] == [29,9,16,3,32,12,8,19]`, deck SHA-256 `549367e6…1f80f`; lane 511 deck SHA-256 `e1c1e8b3…c2d2dd`.
4. Repeat with the vendored engine selected (`engine.select()`, `HYDRA3_ENGINE` unset) and compare `loaded_from()` — this checks the fork, not the pin (not done here).

### Phase 2 — turn-0 digest (1 minute)
5. Build all 512 lanes from `split(key(20261123),512)`, derive turn-0 actions with `fold_in(key(7),0)`/uniform, step with `split(fold_in(fold_in(key(7),0),1),512)`, and assert digest `e468e514…4e93`. Also assert lanes 0..7 actions `[21,10,5,27,0,12,10,3]` and legal counts `[11,13,13,14,14,13,12,12]` (localizes legal-mask bugs before the hash).

### Phase 3 — full fixture (≈81 s CPU as measured)
6. Run the exact `tests/engine_parity.py` algorithm (24 turns, checkpoint every 4, all 7 digests). Require every digest exact. If it fails, add per-leaf digests at the earliest failing checkpoint to identify the buffer; the fixture alone cannot localize the first bad turn.
7. Run the new engine twice from the same seeds and require identical digests (determinism); run under `JAX_PLATFORMS=cpu` and the GPU platform and require the same digests (the fixture appears platform-independent, verified CPU vs the recorded pin).

### Phase 4 — actor wire parity (seconds)
8. Port/execute the equivalent of `tests/test_bc_stream.py::test_mahjax_rust_wire_parity`: one 180-step game, compare per-decision seat, legal descriptor rows exactly, and tokens after bf16 conversion except `(row<34, col in {5,17,26,35,44})`. Prefer comparing the new engine directly to the JAX pin rather than to the Rust replay; then optionally also to Rust to confirm the shared wire.
9. Assert `legal` counts and descriptor IDs exactly; any changed ID is a rules/legality bug, not an encoding nuance.

### Phase 5 — behavior the fixture does not cover (the real risk)
The current trace is opening-only (§1.8), so add a second oracle. Recommended shape **[I]**:
10. Record from the installed pin, for a small set of seeds (e.g. 16–64 lanes), digests every turn until `terminated` (or every 8 turns plus terminal), plus the action trace, `round`, `honba`, `terminated_round`, `score`, and `kyotaku`. This covers round transitions, deal-keyed walls, exhaustive draws, wins, riichi sticks, kans/dora, and game end.
11. Include targeted scoring cases: tsumo/ron with each yaku class, double ron (RED config allows), pao, nagashi mangan, four-wind/four-riichi aborts, negative-score end, South-4 target-score end, sudden-death extension. These are not in the current fixture or explicit tests.
12. Assert final scores/ranks from the arena contract: `score*100`, lexsort by `(-score, init_wind)`, settled riichi sticks.

### Phase 6 — production integration
13. Implement/expose the arena contract: `batch()` returns one row per active lane with stable slot ids, `legal_counts`, packed descriptors; `step()` accepts one action per active row; `outcomes()` returns scores and ranks; 4,096-decision cap; invalid action → `truncated`.
14. Duplicate-seed evaluation: `evaluate()` with 1 block ⇒ 4 hanchan, placements [1,1,1,1], delta 0.0 (mirror `tests/test_evaluate.py`). Then compare 1,024-wall paired evaluation stats against the JAX arena for the same checkpoint.
15. Deal-key sharing: verify that two policies taking different numbers of turns see the same wall for the same deal ordinal (this is the arena's stated contract, `mahjax_runtime.py:141`).

### Phase 7 — benchmark (the acceptance target)
16. Run the documented requalification (`python/hydra3/PERFORMANCE.md:19-26`): same device/driver/power limit/locked env/initial checkpoint (`78d9fab…`)/seed 1/settings, `--generations 9`, exclude generation 0, 1,024 games, 1,024-decision minibatch, one epoch; time from first included `collect_started_ns` through final `learn_started_ns + learn_ns + checkpoint_ns`; report total decisions (not averaged rates), collection and learner rates, `rollout_archive_on_device`, and e2e.
17. Pass criteria on the reference RTX 5070: `collection_per_s ≥ 90,163.26` and `end_to_end_per_s ≥ 37,795.92` with no truncated matches and all archives on GPU. Report the 8,474,414-decision sustained shape. Also report engine-only ns/turn and decisions/s at 1,024 active lanes; compare against the historical 3.15 ms optimized step+packet and 6.88 ms baseline microbenchmarks.
18. Re-run `pixi run --locked python tests/engine_parity.py` after any engine change; do not regenerate the oracle to make a performance patch pass (`PERFORMANCE.md:28`). If the engine intentionally changes behavior, re-record with `HYDRA3_ENGINE=installed … --record` and document why.
19. Keep `check_waits()` (both 34- and 37-wide tenpai, dead waits, orphans, seven pairs) in every parity run; it is the only hand-evaluation guard and is independent of the trace.

---

## 8. Verification performed (read-only)

All runs used `.pixi/envs/default/bin/python` with `JAX_PLATFORMS=cpu` (no GPU, no repo writes):

1. **Leaf inventory** — `jax.tree_util.tree_flatten_with_path(env.init(key(1)))`: 60 leaves, exact paths/dtypes/shapes in §1.5; `mahjax` imported from `.pixi/envs/default/lib/python3.15/site-packages/mahjax/__init__.py`; `jax 0.11.1`; `jax.config.jax_default_prng_impl == 'threefry2x32'`.
2. **Turn-0 reproduction** — 512 lanes, one turn: digest `e468e514d0a72efba1347c75aabb2a1c9669fb0b26dc813009534574e16d4e93` == fixture `checkpoints["0"]`; 31.1 s including compile. Lane 0 dealer/next_deck/deck hash and turn-0 actions captured.
3. **Full trace** — 24 turns, 512 lanes: all 7 digests equal to the fixture (`all_match True`), `turns == 23`, 81.2 s including compile. Captured lane-0/lane-511 action vectors.
4. **Coverage** — a rerun of the 24 turns reading aggregate fields: `round == 0` for all 512 lanes; `terminated_round == 0`; `has_won == 0`; `kyotaku` total 2; 2 lanes with changed score; `n_kan` total 9; `history_overflow == 0`; `next_deck_ix` range 58..72. 80.2 s.

Not run: `pixi run test`, `pixi run test-cpu/gpu`, the vendored-tree parity run, the Rust arena, or any benchmark (per instructions).

## 9. Unknowns and inferences

- **[U]** Whether the vendored `vendor/mahjax` currently reproduces the installed-pin fixture. The harness is designed for that, but I verified `installed` only. Run `pixi run --locked python tests/engine_parity.py` (default vendor) to confirm; expect `OK: 7 checkpoints…`.
- **[U]** The exact definition and producer of `rollout_sha256`, `step_state_action_sha256`, `packet_count`, and the wait-case pass in `benchmarks/mahjax/rtx-5070-self-play.json:54-73`. No code in the repo computes them.
- **[U]** The unit of `microbenchmarks.legal_rules_step_ms_*` and `packet_median_ms_*` (per 1,024-lane turn inferred from magnitude and surrounding text; the JSON has no unit/count field).
- **[U]** Hardware power limit, clocks, CUDA toolkit version, and XLA flags for the recorded runs. `PERFORMANCE.md:19` requires the same power limit; the JSON records only device and driver. For a comparable benchmark, record these.
- **[I]** A compiled new-engine `.so` is not covered by `_aot_fingerprint` (`mahjax_runtime.py:189-215`); stale JAX executables could be reused unless the binary hash is added.
- **[I]** Reproducing the fixture bit-exactly requires JAX `threefry2x32` `split`/`fold_in`/`permutation` semantics (or pre-dealt deck injection). JAX's permutation is a sort-based shuffle over 32-bit random keys with a heuristic round count (`jax/_src/random/core.py:792-820`), not a specified stable format; pinning JAX 0.11.1 or avoiding engine-side RNG are the two safe options.
