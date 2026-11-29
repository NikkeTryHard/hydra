# Runtime contract for a drop-in C++/CUDA MahJax replacement

Scope: `python/hydra3` as assigned, plus the vendored engine it calls. Legend: **[V]** verified by reading code at the cited line, **[I]** inferred from code/comments, **[M#]** hardcoded MahJax assumption (collected in §7.4).

All line numbers are from the working tree at `/home/cachybtw/dev/hydra3`.

---

## 1. Where the simulation happens

### 1.1 The only simulation object

There is exactly one class that runs rules: `MahJaxArena` (`python/hydra3/mahjax_runtime.py:362-726`). Its whole public surface is **[V]**

| member | line | signature |
|---|---|---|
| `_supports_tokens_bf16` | `mahjax_runtime.py:365` | class flag `True` |
| `__init__` | `mahjax_runtime.py:367` | `(seeds: list[int], device: torch.device, *, tokens_bf16: bool = False)` |
| `batch` | `mahjax_runtime.py:634` | `() -> ArenaBatch \| None` |
| `step` | `mahjax_runtime.py:668` | `(slots: Tensor, ids: Tensor, device_slot: Tensor \| None = None) -> None` |
| `outcomes` | `mahjax_runtime.py:699` | `() -> (scores int32 [N,4], ranks int32 [N,4])` |

`ArenaBatch` is a frozen dataclass with six fields (`python/hydra3/runtime.py:10-16`): `slot`, `seat`, `tokens`, `actions`, `legal_counts=None`, `device_slot=None`.

Two call sites construct it, both hardcoded to this class (`learn_collect.py:17` + `344-347`, `evaluate.py:8` + `68`). **[M1]**

### 1.2 (a) Collection / self-play

Call graph, outermost first **[V]**:

```
cli.main                         cli.py:24  (ppo branch cli.py:179-193)
 -> learn.ppo                    learn.py:63  (collect call learn.py:102-112)
  -> collect_generation          learn_collect.py:396
   -> _game_seeds                learn_collect.py:313  (derive_seed(root,"train/game",i))
   -> _play_cohort               learn_collect.py:335
    -> MahJaxArena(...)          learn_collect.py:344-347
    -> loop                      learn_collect.py:363-385
       arena.batch()             learn_collect.py:365
       score(model, toks, acts)  learn_collect.py:372
       multinomial -> choice     learn_collect.py:373-377
       arena.step(...)           learn_collect.py:380 / 382
       archive.add(...)          learn_collect.py:385
    -> arena.outcomes()          learn_collect.py:392
  -> DecisionTensors/Rollout     learn_collect.py:475-499
 -> update_ppo                   learn.py:139 -> learn_ppo.py:93
```

Inside `arena.batch()` **[V]**:

```
batch()                         mahjax_runtime.py:634
 -> _active_packet(state, pending_refill)      :638   == jit `packet`  :99-120
    -> jax.vmap(encode)(state, pending_refill) :120
       -> action_descriptors(row)              mahjax_actions.py:164
       -> actor_tokens(row)                    mahjax_tokens.py:276
 -> torch.from_dlpack(metadata)                :639
 -> maybe refill_all(...)                      :640-642   == jit :89-97
 -> active = playing.nonzero()                 :644
 -> width = int(counts.max())                  :653   (host sync)
 -> torch.from_dlpack(tokens/actions)          :654-655
```

Inside `arena.step()` **[V]**:

```
step(slots, ids, device_slot)    mahjax_runtime.py:668
 -> _action_buf.copy_ / index_copy_           :671-679
 -> jax.dlpack.from_dlpack(self._action_buf, copy=False)  :683
 -> _active_advance(roots, deals, state, prepared, pending, actions)  :684-691
    == jit `advance`                          :126-168
    -> jax.vmap(env.step_with_prepared)       :73  -> env.py:109
       -> logic._step                         logic.py:468
          -> _apply_action                    logic.py:496
          -> _advance_to_next_decision        logic.py:546
 -> _step_count += 1                          :692
 -> maybe _compact(active, target)            :693-696
```

`_compact` (`:587-632`) requeues live lanes into a smaller bucket and calls `_activate_bucket` (`:517-585`), which deserializes/compiles the `packet`/`advance` executables for that lane count. Buckets are `(512, 256, 64)` (`:34`), chosen by `_compact_target` (`:352-360`).

### 1.3 (b) Paired evaluation

```
cli.main  (eval branch)                cli.py:53-66
 -> evaluate(candidate, reference)     evaluate.py:43
    for first in range(0, blocks, cohort)          :56
      walls[i] = derive_seed(seed,"eval/wall",i)    :60-62
      lanes    = [wall for wall in walls for _ in range(4)]  :66
      arena    = MahJaxArena(lanes, device)         :68
      while (batch := arena.batch()) is not None:   :69
         arena.step(batch.slot, _select(batch, lane%4, cand, ref))  :70-72
      _, ranks = arena.outcomes()                   :73
```

`_select` (`evaluate.py:13-32`) runs `policy(tokens.index_select(...), actions.index_select(...))`, takes `argmax` over candidate logits, and gathers `actions[:,:,ACTION_ID]` (`:28-31`). No archive, no CUDA-graph actor, no bf16 shadow: this path uses the raw eager `Policy`.

### 1.4 (c) Tests

| test | what runs | citation |
|---|---|---|
| `tests/engine_parity.py` | drives `env.init` / `env.step` directly under `jax.vmap`, 512 lanes, 24 turns, SHA256 over every state leaf every 4 turns, compared to `tests/fixtures/engine_trace.json` | `engine_parity.py:44-64`, `:92-108` |
| `tests/engine_parity.py::check_waits` | `Hand.is_tenpai` on crafted hands | `:66-89` |
| `tests/test_evaluate.py` | real `MahJaxArena` via `evaluate`, 4 lanes, gpu-marked | `test_evaluate.py:13-20` |
| `tests/test_learn.py`, `test_learn_data.py`, `test_compiled_actor.py` | `MahJaxArena` replaced by `ScriptedArena` | `learn_support.py:169` |
| `tests/test_arena.py` | the Rust `hydra3._arena.Arena` (not MahJax) | `test_arena.py:1-142` |

So only `engine_parity.py` and `test_evaluate.py` exercise the engine; everything else defines the collector/learner contract with fakes.

### 1.5 JIT / vmap boundaries, donation, graphs

| boundary | lanes axis | donation | notes |
|---|---|---|---|
| `start` `:80-87` | 0, `words[L,2] uint32` | none | `roots = fold_in(key(lo), hi)`, `deals = 0`, `state = init(fold(roots,deals))`, `prepared = prepare_batch(fold(roots,deals+1))` (`:82-85`) |
| `refill_all` `:89-97` | 0 | `donate_argnums=(2,3)` | `jnp.where(pending_refill[:,None...], fresh, old)` |
| `packet` `:99-120` | 0 via `jax.vmap(encode)` | none | outputs `metadata[L,4] int32`, `tokens[L,39,48]`, `packed[L,87,16] int32` |
| `advance` `:126-168` | 0 via `vmap(step_with_prepared)` | `donate_argnums=(1,2,3,4)` = deals, state, prepared, pending_refill | comment `:122-125`: 1:1 aliasing + persistent static DLPack `actions` gives zero command-buffer parameter updates |

- Batch axis is lane-major everywhere; the whole `State` pytree is threaded through `packet`/`advance` (the env comment at `env.py:126` says “all 61 (deals, state) buffers”).
- `packet` is *pure* w.r.t. engine state: `batch()` may be called and the state re-packed without stepping; `refill_all` is the only mutation besides `advance` (`:640-642`).
- AOT caching is JAX-specific: `_abstract_specs` derives shapes from `jax.eval_shape(start, words_spec)` (`:256-262`), files are pickled `serialize()`ed executables named `<fingerprint>-{packet,advance}-n<lanes>.jexec` (`:218-233`, `:236-255`), fingerprint hashes jax/jaxlib versions, machine, device kind, `tokens_bf16`, `HYDRA3_ENGINE`, normalized `XLA_FLAGS`, and the bytes of `engine.py`, `mahjax_actions.py`, `mahjax_runtime.py`, `mahjax_tokens.py` plus every `*.py` under the imported `mahjax` root (`:184-215`). **[M2]**
- Background precompile subprocess protocol: `python -m hydra3.mahjax_runtime --precompile <lanes> <0|1> <device>`; entry point at `:729`, worker at `:282-316`, CLI at `:318-350`.
- CUDA graphs are **Torch-side**, not XLA-side: `ActorGraphs` captures per power-of-2 row bucket (`actor_graph.py:74-139`, capture at `:111-136`, replay at `:107-108`), `CompiledActor` does the same around `torch.compile` (`compiled_actor.py:88-99`), and the learner captures one full-step graph per candidate width (`learn_ppo.py:222-241`). The JAX side relies on XLA command buffers (`cache.py:60-63` sets `--xla_gpu_command_buffer_update_mode=SKIP_TEMP`) and the aliasing comment above — **[V] for the flag, [I] for XLA's use of it**.
- `XLA_PYTHON_CLIENT_PREALLOCATE=false` is set inside the arena ctor because JAX and Torch share VRAM (`mahjax_runtime.py:369`).

---

## 2. What is consumed from the engine each step

### 2.1 Wire objects produced per turn

| object | shape | dtype | produced |
|---|---|---|---|
| `metadata` = (current_player, legal_count, active, pending) | `[L, 4]` | int32 | `mahjax_runtime.py:107-114` |
| `tokens` | `[L, 39, 48]` | float32, or bfloat16 when `tokens_bf16` | `:115-117` |
| `packed` descriptors | `[L, 87, 16]` | int32, legal rows first, rest `-1` | `:106` |
| `ArenaBatch.slot` | `[rows]` | int64 | `:657` / `:660` (`_lane_to_slot`, `:377`) |
| `ArenaBatch.seat` | `[rows]` | int32 (from metadata) | `:639`, `:657-663` |
| `ArenaBatch.tokens` | `[rows, 39, 48]` | float32/bf16 | `:654`, `:657-663` |
| `ArenaBatch.actions` | `[rows, width, 16]` | int32 | `:653-655` |
| `ArenaBatch.legal_counts` | `[rows]` | int32 | `:639`, `:657` |
| `ArenaBatch.device_slot` | `[rows]` | int64 (lane index) | `:664` |

`width = int(counts.max())` over **all** lanes (`:653`); a host sync per turn. Rows of finished lanes are all `-1` (because `legal = (descriptors[:,0] >= 0) & active`, `:104`).

### 2.2 Terminal objects

- `outcomes()` reads exactly four state leaves: `round_state.score` int32 `[4]`, `round_state.init_wind` int8 `[4]`, `terminated`, `truncated` (`mahjax_runtime.py:705-712`; field definitions `state.py:86`, `:82`, `:121`, `:122`).
- Scores are converted to points by ×100 (`mahjax_runtime.py:726`); the engine stores 100-point units (`mahjong_4p/constants.py:35` comment, `state.py:86` default 250).
- Ranks are `np.lexsort((winds, -scores))` then `1..4` per row (`:723-725`) → descending score, tie broken by **initial** wind (`init_wind`, filled at `:719`, `:607-608`), with no seat-wind/final-order tiebreak.
- Hard failure conditions: a live lane that is not `terminated` or is `truncated` raises (`:715-716`, `:721-722`), and `_compact` asserts the same for retired lanes (`:602-605`).
- Rewards are **never read** anywhere in `python/hydra3` **[V]** (grep for `.rewards`, `pending_` in the package: only `mahjax_tokens.py:92-93` mentions excluding them). Neither `deck`, `ura_dora_indicators`, `step_count`, nor `pending_winners` is consumed by Python.

### 2.3 RNG / wall keys

- Seeds enter as Python ints; `words = [(seed & 0xFFFFFFFF, seed >> 32)]` uint32 `[N,2]` (`mahjax_runtime.py:386`).
- `roots = fold_in(key(words[:,0]), words[:,1])` — one JAX PRNG key per lane (`:82`).
- A lane carries a `deals: uint32` counter (`:83`). Round *r*'s wall is `fold_in(roots, r)`: round 0 via `init(fold(roots, 0))` (`:84`), and the next round's assets are pre-dealt as `prepare_batch(fold(roots, deals+1))` (`:85`, `:91-92`, `:153`).
- `roots` is also passed as the `key` argument to every `step_with_prepared` (`:137`) — used only if prepared assets were `None` (`env.py:143-144`, `logic.py:496-521`) or by `_special_next_round`; in this runtime they are always supplied. **[I]**
- Round end detection that advances the counter: `redealt = (round != round) | (honba != honba)` and `consumed = redealt & ~terminated` (`:139-145`).

### 2.4 The engine state fields the wire builders read

These are the *only* engine arrays that cross into the model **[V]** (`mahjax_tokens.py:276-773`, `mahjax_actions.py:164-379`):

| field | shape | dtype | state.py line | used by |
|---|---|---|---|---|
| `current_player` | scalar | int8 | `:111` | both |
| `legal_action_mask` | `[87]` | bool | `:112` | tokens (draw/tsumo/riichi gates), descriptors (mask) |
| `players.hand` | `[4,34]` | int8 | `:36` | own count column |
| `players.hand_with_red` | `[4,37]` | int8 | `:37` | own red flags, descriptors |
| `players.melds` | `[4,4]` | uint16 | `:46` | public meld records |
| `players.meld_counts` | `[4]` | int8 | `:47` | seat column 8 |
| `players.river` | `[4,24]` | uint16 | `:48` | public discards |
| `players.discard_counts` | `[4]` | int8 | `:49` | offered-discard lookup |
| `players.riichi`, `riichi_declared`, `ippatsu` | `[4]` | bool | `:50`, `:51`, `:53` | seat columns 6,7,13 |
| `players.furiten_by_discard`, `furiten_by_pass` | `[4]` | bool | `:54`, `:55` | seat column 15 |
| `players.pon` | `[4,34]` | int32 | `:57` | kakan vs ankan |
| `players.n_kan` | `[4]` | int8 | `:59` | match kan count |
| `round_state.action_history` | `[3,200]` | int8 | `:65` | all position columns; width must be 200 |
| `round_state.round`, `honba`, `kyotaku` | scalar | int8/int32/int8 | `:76`, `:80`, `:81` | match row |
| `round_state.init_wind`, `seat_wind`, `dealer` | `[4]`,`[4]`,scalar | int8 | `:82`, `:83`, `:84` | seat/match rows, outcomes |
| `round_state.score` | `[4]` | int32 | `:86` | seat/match score columns, outcomes |
| `round_state.dora_indicators` | `[5]` | int8 | `:93` | indicator columns |
| `round_state.last_draw`, `last_player`, `target` | scalar | int8 | `:91`, `:92`, `:98` | drawn tile, claim source/primary |
| `round_state.kan_declared` | scalar | bool | `:100` | robbing-kan guard |
| `round_state.next_deck_ix`, `last_deck_ix` | scalar | int32/int8 | `:88`, `:89` | live-wall column |
| `terminated`, `truncated` | scalar | bool | `:121`, `:122` | active/phase |

`actor_tokens` hard-fails if the action-history width is not 200 (`mahjax_tokens.py:285-289`). **[M3]**

---

## 3. The token pipeline

### 3.1 Geometry (single source of truth)

`python/hydra3/model_schema.py`:

- `WIRE_VERSION = 3` (`:3`).
- `TOKEN_COUNT = 39` (`:10-15`), `TOKEN_WIDTH = 48` (`:26-32`), `ACTION_WIDTH = 16` (`:35-46`), `ACTION_KIND_COUNT = 13` (`:48`).
- Token columns: `OWN_COUNT=0`, `OWN_RED=1`, `DRAWN_FACE=2`, `DRAWN_RED=3`, `VISIBLE_COUNT=4`, `VISIBLE_RED=5`, indicators `6..10`, four copy records `11..46` (9 fields each), reserved `47`.
- Descriptor columns: `ACTION_ID=0`, `KIND=1`, `SOURCE=2`, `PRIMARY_FACE=3`, `PRIMARY_RED=4`, `DRAWN_DISCARD=5`, `DECLARE_RIICHI=6`, removals `7..10`, removal reds `11..14`, `CLAIM_INTENT=15`.
- Row semantics: rows 0..33 tile faces, 34..37 relative seats (0 self,1 next,2 opposite,3 previous), 38 match row (`model_schema.py:13-15`, `mahjax_tokens.py:10-25`).

### 3.2 How tokens become model input

- `Policy.forward` (`model.py:99-126`) validates shapes, calls `TokenEncoder`, then the scorer, then masks `logits` with `candidates[..., ACTION_ID] >= 0` (`:123-124`) and returns `(logits, critic(encoded))`.
- `TokenEncoder.forward` (`model_encoder.py:249-271`) does `nn.Linear(TOKEN_WIDTH, width)` on **every** column (`:251`) plus a fixed role bias `concat(suit⊗rank 27, honors 7, seats 4, match 1)` (`model_encoder.py:234-247`) — i.e. all 48 columns are weighted features; “reserved” columns are only safe because they are constant 0.
- The critic reads tokens 38 and 34 only (`model.py:56-60`); the edit scorer reads `tokens[:, :34, OWN_COUNT]` and `[:, :34, OWN_RED]` clipped to 4 and 1 (`model.py:117-118`).
- Descriptor consumption: `action_view` (`model_action.py:37-79`) clamps `kind` to 0..12, resolves `source` to 0..3 or absent=4, faces to `-1`/0..33, reds/drawn/riichi/claim bits via `clamp(0,1)`, then `DescriptorEncoder` builds 6 vector terms + 14 scalar terms (`model_descriptor.py:21-24`, `:97-107`).

Consequence: the new sim must emit the wire **exactly**, including zeros in unused columns; there is no “unknown column is ignored” escape hatch.

### 3.3 MahJax-side production

**Tokens** (`mahjax_tokens.actor_tokens`, `:276-773`):

- own hand/red from `players.hand` + `hand_with_red[...,34:37]` (`:300-306`);
- guarded drawn tile: exposed only when `active & (is_discard_node | legal[TSUMO])` and `last_draw` in range (`:308-317`), reconstructing `env.observe`'s gate without waits/shanten (`:71-76` docstring);
- rivers decode tile/riichi/gray/tsumogiri/meld-type from the uint16 bits (`:322-331`; layout `tile.py:105-112`, `:134-167`);
- action-history positions are “1-based index in `round_state.action_history`” scaled by `_POSITION_SCALE=201` (`:138`, `_event_positions` `:264-274`);
- melds decode action/target/src/red from the uint16 (`:368-379`; layout `meld.py:29-37`), kakan reuses the pon slot, called-copy exposure resolved against the source's gray river discard (`:390-470`);
- indicators: `exposure = slot+1` (`:524-529`);
- public selection is a fused 4-min + count pass with a 9-field sort key `exposure→call→origin→owner→source→kind→drawn→red` (`:592-620`, `_select_public_min4_and_counts` `:173-257`);
- tile head 6 columns + 5 indicator + 36 record + 1 reserved (`:650-668`);
- seat block 20 columns + 28 zeros (`:707-733`);
- match block 16 columns + 32 zeros (`:751-771`);
- final `concat([tile_rows[34,48], seat_block[4,48], match_row[1,48]]) -> [39,48]` (`:773`).

Kind ordinals used in the exposing-kind field are the frozen native census values, hardcoded at `mahjax_actions.py:69-76` (1 discard, 2 tsumogiri, 3 riichi discard, 4 chi, 5 pon, 6 daiminkan, 7 ankan, 8 kakan, 9 ron, 10 tsumo, 11 abort-nine-terminals, 12 accept-abortive-draw, 0 pass).

**Descriptors** (`mahjax_actions.action_descriptors`, `:164-379`):

- one row per MahJax action, 87 rows (`:65`, `:366`), `row[ACTION_ID] = action` when legal else `-1` (`:367`), then `where(legal, row, -1)` (`:379`);
- kinds/primary/removals/reds derived from the acting hand, the called tile (`round_state.target`) and the offered discard's tsumogiri bit (`:203-215`, `:250-300`, `:302-364`);
- `from_draw`, `declare_riichi`, `claim_intent` at `:355-361`;
- riichi is two decisions: declaration (72, kind 3, no tile) then a forced discard (`:187-189`).

**Compaction** happens in the runtime, not the writer: `positions = where(legal, cumsum(legal)-1, 87)`; `packed = full(-1).at[positions].set(descriptors, mode='drop')` (`mahjax_runtime.py:104-106`) — legal rows end up in `[0, legal_count)` with no gaps.

An existing 1:1 native port of both writers lives at `native/src/bc/mahjax_wire.rs:1-13` (`encode_tokens` `:265`, `encode_actions` `:598`), which proves the wire can be produced without a MahJax state object and is the best template for the CUDA implementation.

### 3.4 Exact emission contract for a replacement sim

Per decision, per lane:

1. `tokens`: `float32` (or `bfloat16`) `[39, 48]`, finite, with columns exactly as `mahjax_tokens.py:1-96` and `model_schema.py:26-32`; all reserved columns 0.
2. `descriptors`: `int32 [K, 16]` **packed** so row `0..count-1` are the legal candidates and there are no holes; `ACTION_ID` must be the value the engine accepts in `step` (for MahJax it is literally the action index, `mahjax_actions.py:367`), and must be unique within a decision (`learn_schema.py:186-192`).
3. `legal_count` `int32`: exact `K`; `-1`-masked padding beyond `K`.
4. `seat` = absolute acting seat; `active` = 1 while the match is unfinished; `pending` = refill-needed flag (MahJax-specific, ignored by all consumers except `batch()` at `mahjax_runtime.py:640`).

---

## 4. Action application

**Answer: Python performs no rules post-processing at all.** No seat rotation, no auto-pass, no forced-action elision, no riichi bookkeeping. **[V]**

1. Selection produces a *candidate index*: `torch.multinomial(log_probs.exp(), 1, generator)` (`learn_collect.py:374`) or `argmax` in eval (`evaluate.py:29`).
2. Index → engine action id: `batch.actions[:, :, 0].gather(1, choice)` (`learn_collect.py:375-377`, `evaluate.py:28-31`). Because `ACTION_ID` is the MahJax action index, the map is the identity. **[M4]**
3. Ids are routed by slot into a persistent int32 device buffer: full-batch fast path `copy_` (`mahjax_runtime.py:671-672`), partial path `zero_()` + `index_copy_(0, slot_to_lane[slots], ids)` (`:673-679`). Non-active lanes therefore step with action 0 (harmless: terminated lanes are frozen by `env.py:168-173`).
4. Dispatch: `safe_actions` + `env.step_with_prepared` (`mahjax_runtime.py:137`), which internally is `lax.switch` over action kinds (`logic.py:531-543`), then `_advance_to_next_decision` (`:546-570`) which draws, handles rinshan, and narrows the env mask with `_claims_open_to` (`:1032`).

Guard rails instead of rules:

- Legality is re-checked in the jit: `in_range & allowed`, invalid → action 0 **and** `truncated |= invalid` (`mahjax_runtime.py:130-138`), so an illegal policy action poisons the lane and `outcomes()` raises later (`:715-716`).
- Forced nodes are still emitted, sampled and archived: `forced = legal == 1` (`learn_collect.py:482`), and PPO excludes them from the actor loss (`learn_ppo.py:126-127`), not from the value loss. So the engine must **not** auto-resolve one-legal-action decisions.
- `chosen < 0` (a padded pick) and `picked_ids != chosen` are hard errors (`learn_collect.py:441-461`).

---

## 5. Paired evaluation

Interface required by `evaluate` (`evaluate.py:43-90`):

- `MahJaxArena(lanes, device)` with **duplicate seeds allowed** — `lanes = [wall]*4` (`:66`). The JAX arena never checks uniqueness (`mahjax_runtime.py:367-405`); the Rust arena does reject duplicates (`native/src/arena.rs:42-50`), so copying that behaviour would break evaluation. **[M5]**
- `batch()` returns one row per still-active lane, `step(slots, ids)` takes the two-argument form only (`evaluate.py:70-72`) — `device_slot` may be `None`.
- `outcomes()` returns `(scores, ranks)` with **one row per original lane** (`:73-83`). Lane identity is `batch.slot`, not row position.
- Focal seat = `lane % 4` (`:75`), applied to `batch.seat` via `_select` (`:26`).

Why walls are shared and what “rotation” means:

- A wall is a pure function of the lane seed and the round ordinal (`mahjax_runtime.py:82-85`, `:91-92`, `:153`), so four lanes with the same seed see the same four walls.
- The dealer is also derived from the same seed (`logic.py:295-303`: `dealer_key, wall_key = split(rng)`), so all four rotated lanes share dealer and wall; only *which seat the candidate controls* changes. This matches the comment at `evaluate.py:64-65` (“lanes share only their wall seed … plays the same four rotated games”).
- Wall progression is keyed by deal ordinal so that different decision counts inside a round do not desynchronise the stream (`mahjax_runtime.py:141-144`); different policies can still end rounds at different times, so ordinal equality is per-round, not per-turn.
- Statistics: per block, the four focal ranks are averaged and mapped `(4*mean-10)/3` (`evaluate.py:82-83`); the interval resamples the ≤13 distinct contrasts (`:34-40`).

Requirements a replacement must satisfy for this to stay valid: all four lanes must be advanced in lockstep with one `step` per `batch`; no lane may be dropped from `outcomes`; ranks must be a tie-free permutation (guaranteed by the init-wind tiebreak, `mahjax_runtime.py:723`).

---

## 6. Checkpoint / corpus compatibility

- Checkpoint payload: `format="hydra3.policy.v1"`, `wire=WIRE_VERSION`, `utility="tenhou_4p_hanchan_centered_placement_v1"`, config, weights, optimizer, updates (`checkpoint.py:12-13`, `:31-46`); load rejects any other format/wire/utility (`:50-54`).
- Corpus payload: `format="hydra3.decisions"`, `version=1`, `wire=WIRE_VERSION`, `provenance`, `games[]{seed,tokens,actions,legal,chosen,seats,forced,scores,ranks}` (`learn_dataset.py:23-42`); strict field-set and version checks (`:55-70`).
- `WIRE_VERSION` is the **only** semantic version that gates both (`model_schema.py:3`, `checkpoint.py:53`, `learn_dataset.py:62`). `MAHJAX_WIRE_VERSION` (`mahjax_tokens.py:111`) and `MAHJAX_ACTION_WIRE_VERSION` (`mahjax_actions.py:64`) are declared but never persisted or checked. **[V]**
- Therefore: an engine swap is transparent to old artifacts **iff** it reproduces the same 39×48 token block and 16-column descriptors. Any column change requires `WIRE_VERSION → 4`, which invalidates every checkpoint and corpus, *and* requires updating the Rust wire port (`native/src/bc/mahjax_wire.rs:1-6` says it is a 1:1 port used to keep BC checkpoints transferable to MahJax PPO).
- bf16 is lossy by design: the archive is bf16 tokens (`learn_collect.py:190-194`) into which a CUDA batch is copied with implicit cast (`:267-268`), and corpora require float32 (`learn_schema.py:117`) after `Rollout.games` casts (`learn_collect.py:124-127`). An f32-emitting engine is fine (same RN rounding) but doubles token traffic.
- AOT `.jexec` cache keys hash the *vendored MahJax sources* (`mahjax_runtime.py:196-215`); a new engine must supply its own cache identity or none (`cache.py:22-40`, `:60-63`).
- Seeds/determinism: `derive_seed` uses `SeedSequence` over `[root_lo, root_hi, idx_lo, idx_hi, len(purpose), purpose words]` (`runtime.py:19-29`); stream names are `train/game`, `train/action-sampling` (`learn_collect.py:21-22`), `train/minibatch` (`learn_ppo.py:31`), `eval/wall`, `eval/block-bootstrap` (`evaluate.py:61`, `:37`), `model/init` (`cli.py:31`), `"<cmd>/generation"` (`cli.py:127`). Bit-for-bit reproducibility of a training run also requires the *same decision sequence and batch shapes*, because sampling draws from a device generator in turn order (`learn_collect.py:308-311`, `:374`). **[I]**
- If bit-identical walls to MahJax are required, the new engine must reproduce JAX PRNG: `key(lo)` → `fold_in(hi)` → `fold_in(deal)`; `split` for dealer/wall; `randint(dealer_key,(),0,4)` (two 32-bit words combined then mod, `jax/_src/random/core.py:665`, `:712`); `permutation(key, arange(136))` = one `_split` + 136 32-bit keys + stable `sort_key_val` (`core.py:792-818`, `num_rounds=ceil(3·ln136/ln(2³²−1))=1`). Otherwise walls differ and `tests/engine_parity.py`'s fixture must be re-recorded.

---

## 7. Minimal API for a C++/CUDA engine

### 7.1 The exact surface Python needs

Training path (`learn_collect.py:344-392`) needs: ctor with `tokens_bf16` kwarg, class attr `_supports_tokens_bf16`, `batch()`, `step(slots, ids, device_slot)`, `outcomes()`. Evaluation path (`evaluate.py:68-73`) needs the same minus `tokens_bf16`/`device_slot`. Nothing else is imported or inspected.

Mandatory behavioural invariants:

1. `batch()` returns `None` only when **all** matches are terminal; every unfinished lane appears exactly once.
2. `step` advances exactly the lanes present in the last batch, mapping rows back by `slot` (or `device_slot`); ids for absent/finished lanes must be ignored.
3. Descriptors are legal-first packed, padded with `-1`, and `legal_counts` is exact (or `legal_counts=None`, which forces the archive onto its slow path, `learn_collect.py:278-291`).
4. No live lane may ever be `truncated`; every lane must reach `terminated` with a 4-seat score and tie-free ranks.
5. One packet row per decision node, including forced nodes.
6. Duplicate seeds must be allowed.
7. Turn count per arena is capped at 4096 (`mahjax_runtime.py:648-649`), so a lane must finish in under ~4096 decisions.
8. Arrays must live on the torch device so `torch.from_dlpack`/`torch.frombuffer` stays zero-copy; the CPU path (`device.type=="cpu"`) must also work.

### 7.2 pybind11 sketch (signatures + shapes only)

```cpp
// hydra3_gpu_sim/_engine.cpp   (module: hydra3_gpu_sim._engine)
namespace py = pybind11;

struct BatchView {          // POD, no ownership
  int32_t rows;             // active lanes this turn
  int32_t width;            // max legal candidates, >= 1
  int32_t total;            // lanes in the arena (constant)
};

class Arena {
 public:
  // seeds: uint64 per lane, duplicates allowed; index into the CUDA device list
  Arena(const std::vector<uint64_t>& seeds, int device_index, bool tokens_bf16);

  // Pure read of current state -> buffers owned by the arena.
  // Returns rows==0 when every match is terminal (Python turns this into `None`).
  //   slots:          int64  [rows]        original lane ids
  //   seats:          int32  [rows]        absolute acting seat 0..3
  //   tokens:         bf16   [rows,39,48]  (f32 when !tokens_bf16)
  //   actions:        int32  [rows,width,16]
  //   legal_counts:   int32  [rows]        (may be null -> Python slow path)
  //   device_slot:    int64  [rows]        row -> lane (null when rows==total)
  BatchView packet(int64_t** slots, int32_t** seats, void** tokens,
                   int32_t** actions, int32_t** legal_counts,
                   int64_t** device_slot);

  // ids_cuda: int32 CUDA [rows] addressed by slot order of the last packet,
  //           or int32 CUDA [total] indexed by slot with zeros elsewhere.
  void step(py::object ids_cuda, py::object device_slot /*optional*/);

  // Terminal results, original slot order.
  //   scores: int32 [total,4] in points (score_100 x 100)
  //   ranks:  int32 [total,4] permutation 1..4, tie-break by init wind
  std::pair<py::object, py::object> outcomes();
};

// Optional but recommended: expose the same buffers as DLPack capsules so the
// Python side keeps using `torch.from_dlpack` exactly as today, e.g.
//   py::capsule __dlpack__(const char* name, int64_t stream, py::object max_version);
```

Minimum internal state the engine must keep per lane (mirrors what the wire writers read): hands 37/34, melds 4 × uint16, river 24 × uint16, discard counts, riichi/declared/ippatsu/furiten, pon counts, n_kan, action history 3 × 200 with `round_step`, round/honba/kyotaku/dealer/seat_wind/init_wind/score[4], dora[5], last_draw/last_player/target/kan_declared, next_deck_ix/last_deck_ix, terminated/truncated, plus the prepared next-round tuple `(deck[136] i8, dora[5] i8, ura[5] i8, hands[4,37] i8, can_ron[4,34] bool)` (`logic.py:328-346`).

### 7.3 Seams where MahJax is hardcoded

| seam | file:line | what a replacement must do |
|---|---|---|
| engine selection | `engine.py:17-32` (`HYDRA3_ENGINE=vendor\|installed`) | add a third engine value, or a sibling module plus an import switch |
| the arena itself | `mahjax_runtime.py:61-726` | replace wholesale; keep the five-member surface |
| jit/vmap/donation | `:80-168` | becomes plain kernel launches; the 4096-turn cap and truncation semantics must be preserved |
| AOT cache | `:184-350`, `cache.py:22-40` | new fingerprint or drop the `.jexec` path |
| precompile subprocess | `:282-316`, `:729` | new protocol or delete |
| DLPack action buffer | `:384`, `:683` | keep an int32 device buffer for ids |
| lane compaction | `:34`, `:352-360`, `:587-632` | optional; compaction is invisible as long as slots are preserved |
| token writer | `mahjax_tokens.py:276-773` | port or keep (port is cheaper: `native/src/bc/mahjax_wire.rs` exists) |
| descriptor writer | `mahjax_actions.py:164-379` | port; keep the 87-slot id space or carry own ids in `ACTION_ID` |
| collector import + bf16 probe | `learn_collect.py:17`, `:344-347` | one symbol; `_supports_tokens_bf16` flag |
| collector error text/checks | `learn_collect.py:439-461` | keeps working if contract holds |
| archive fast path | `learn_collect.py:247-276` | requires packed descriptors when `legal_counts` is set |
| evaluator import | `evaluate.py:8`, `:68` | same symbol |
| CLI | `cli.py`, `arguments.py` (whole) | no engine flag exists; a swap is only possible via the module symbol or a new flag |
| tests | `engine_parity.py:44-108`, `test_evaluate.py:13-20`, `learn_support.py:169` | parity fixture must be re-recorded or an equivalence harness written |

### 7.4 Hardcoded MahJax assumptions (checklist)

- **[M1]** `MahJaxArena` is imported by name in exactly two modules (`learn_collect.py:17`, `evaluate.py:8`).
- **[M2]** AOT executables are XLA-serialized pickles keyed on hashes of vendored MahJax sources.
- **[M3]** Token writer requires a 200-wide `action_history` (`mahjax_tokens.py:285`), 24 river slots, 4 melds, 5 indicators, 34/37 tiles.
- **[M4]** `ACTION_ID` is the MahJax action index, so the policy→engine map is the identity; ids 0..86 with 71=tsumogiri, 72=riichi, 73=tsumo, 74=ron, 75/76=pon, 77=open kan, 78..83=chi, 84=pass, 85=kyuushu, 86=dummy (`mahjax_actions.py:79-89`, `common/action.py:22-40`).
- **[M5]** Duplicate seeds are legal (evaluation depends on it).
- **[M6]** Seats are absolute; the token block alone is actor-relative; no seat rotation is applied anywhere.
- **[M7]** Position columns are `index/201` of the public action history, and `riichi_accepted` is permanently 0 (`mahjax_tokens.py:31-59`, `:712`).
- **[M8]** Phase ∈ {0 inactive, 1 own decision, 2 discard response, 3 kan response} only (`mahjax_tokens.py:718-725`).
- **[M9]** Scores are 100-point units ×100 → points (`mahjax_runtime.py:726`); uma is `order_points=[0,0,0,0]` (`mahjax_runtime.py:71`), so final score = raw + kyotaku to the top (`logic.py:1986-1993`).
- **[M10]** Hanchan = `round_mode="half"`, `round_limit=7`, plus 4 sudden-death rounds; game ends on any negative score or (final round + deal passes + max≥30000) (`logic.py:1995-2017`, `:2060-2138`, `:2140-2182`; `mahjong_4p/constants.py:33-46`).
- **[M11]** Round transition is automatic (`round_end="auto"`), so DUMMY (86) is never legal (`env.py:120-121`, `logic.py:528-530`).
- **[M12]** A red-five/triple-ron/pao/abortive-draw-enabled preset is required (`mahjax.make("red_4p")`, `mahjax_runtime.py:71`; `mahjong_4p/config.py:4-10`).
- **[M13]** Illegal actions are turned into lane truncation, not the engine's own penalty path (`mahjax_runtime.py:135-138` vs `env.py:122`, `:180-182`).
- **[M14]** Walls are `permutation(arange(136))` on a Threefry key, dealer from the sibling split key (`logic.py:295-303`, `:336`).
- **[M15]** A live lane must never exceed 4096 decisions and every game must yield ≥1 decision (`mahjax_runtime.py:648`, `learn_collect.py:452-453`).
- **[M16]** Archive capacity heuristics assume ~1180 decisions/game and ~8.6 candidates/decision (`learn_collect.py:188-196`).
- **[M17]** Actor CUDA graphs assume ≤16 candidates and ≤1024 rows, otherwise eager fallback (`actor_graph.py:16-19`, `compiled_actor.py:10-13`).
- **[M18]** `WIRE_VERSION=3` gates all artifacts; the Rust BC wire is a 1:1 port that must move with it (`native/src/bc/mahjax_wire.rs:1-6`).

### 7.5 Two decisions the implementation must make explicitly

1. **Wall identity.** Reusing JAX's Threefry chain keeps `tests/engine_parity.py` meaningful and lets old and new runs share walls for A/B comparison; anything else requires re-recording the fixture and losing cross-engine wall comparability. (§6 bullet 7.)
2. **Id space.** Keeping the 87-slot id space (and the 87-row descriptor block before compaction) makes `ACTION_ID` remain an identity map and lets `LEGAL_ACTION_SIZE` checks (`mahjax_actions.py:166-176`) survive; a native id space is fine only if `ACTION_ID` carries it and `step` accepts it, because that is the value the collector feeds back (`learn_collect.py:459-461`).
