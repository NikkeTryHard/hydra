# h3sim — a CUDA riichi simulator for Hydra v3

`h3sim` is a from-scratch C++20/CUDA implementation of the four-player riichi
rules that Hydra v3 trains on. It has two builds from the same headers:

- a host reference engine, used for differential testing against the pinned
  MahJax release;
- a CUDA batch engine that runs thousands of hanchan concurrently and keeps
  the whole rule step on the device.

The rule core targets MahJax's `red_4p` preset (`round_mode="half"`,
`order_points=[0, 0, 0, 0]`, red fives, no placement bonus). RiichiEnv's
Tenhou preset agrees on the major rules but differs on the action contract and
a few edges: RiichiEnv rejects a closed yaku-less tsumo that MahJax scores,
allows pao liability from an ankan of a dragon or wind, and uses an 82-id
simultaneous action map instead of MahJax's 87 sequential claim ids.
`research/riichienv_diff.md` records the full comparison with source anchors.
A RiichiEnv wire adapter is not part of this milestone; the engine is a
drop-in MahJax replacement.

## Semantics contract

The compatibility surface is the MahJax state and its 26-key observation, not
a re-invented wire. Both are reproduced field for field, including the parts
that look accidental but are observable:

- the 87-action id space, the red/black five split, and the sequential claim
  window with its information hiding;
- two-phase riichi, kan-dora timing per kan kind, the moving haitei line, and
  the one-discard `has_yaku`/`fan`/`fu` look-ahead;
- furiten by discard and by pass with their different lifetimes;
- double and triple ron, abortive draws, nagashi mangan, honba, kyotaku, and
  the sudden-death game-end conditions;
- seat-rotated observations and the exact stale-mask rows MahJax leaves behind.

The hand-completion, shanten, and yaku-decomposition tables are taken from the
pinned engine (`assets/NOTICE.md`), so parity does not depend on two independent
normal-form implementations agreeing.

## Build

Requirements: Clang 23, CMake 3.28+, Ninja, mold 3, ccache 4.14, and CUDA 13.5
for the device build. The CUDA build targets `sm_120` (RTX 50 series) by
default; change `CMAKE_CUDA_ARCHITECTURES` for another card. C++23 is the newest
dialect nvcc 13.5 accepts; both host and device code use it.

A host-only reference build does not need CUDA:

```sh
cmake -S sim -B "$HOME/tmp/hydra3-sim-build" -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CXX_COMPILER=clang++ \
  -DH3SIM_ENABLE_CUDA=OFF
cmake --build "$HOME/tmp/hydra3-sim-build"
```

The checked-in presets use Ninja, nvcc, C++23, warnings-as-errors, and the
ccache launcher. `default` is the best release configuration:

```sh
python sim/tools/prepare_tables.py

# Best/default: -O3, host ThinLTO, -march=native, CUDA -O3, all build cores.
cmake --preset default
cmake --build --preset default

# Explicit release profile (same flags; separate output directory).
cmake --preset release
cmake --build --preset release

# Debug: -O0 -g3, CUDA -G, ThinLTO off.
cmake --preset debug
cmake --build --preset debug --target h3sim_selftest
```

Presets write to `build/<preset>` and leave `H3SIM_BUILD_PYTHON=OFF` for a fast
core-only build; add `-DH3SIM_BUILD_PYTHON=ON` at configure time when the
Python modules are needed. If no build type is supplied, the CMakeLists
defaults to `Release`; CUDA, `-march=native`, ThinLTO, and warnings-as-errors
are also on by default and can be turned off with `-DH3SIM_ENABLE_CUDA=OFF`,
`-DH3SIM_NATIVE=OFF`, `-DH3SIM_THIN_LTO=OFF`, or `-DH3SIM_WERROR=OFF`. Ninja uses every available CPU for the host and nvcc
uses `--threads=0`; C++23 standard-library module scanning is disabled because
the project has no modules, removing the unused `std.cc` scans.

The ccache launcher (`sim/tools/ccache-wrapper.sh`) normalizes source paths with
`CCACHE_BASEDIR`, sets `CCACHE_NOHASHDIR`, compresses entries, and raises the
cache to 30 GB. A touch-only header rebuild is **0.56 s**; a cold clean build is
about **88 s** for nvcc. `ccache -s` reports direct hits after the first build.
A fresh build directory still pays the nvcc compile cost on this ccache setup;
the cache avoids recompiles within a build tree, not across every directory.

CUDA device code remains compiled by nvcc. Clang's CUDA frontend is supported
for comparison:

```sh
cmake -S sim -B "$HOME/tmp/hydra3-sim-clang-cuda" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_CUDA_COMPILER=clang++ -DH3SIM_ENABLE_CUDA=ON \
  -DH3SIM_BUILD_PYTHON=OFF -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DCMAKE_CUDA_FLAGS='--cuda-path=/opt/cuda'
```

Measured clean compile of the CUDA library and benchmark on this machine:
**nvcc 88.2 s** versus **clang 23.9 s**. The clang-built binary is much slower:
**19.9M rules decisions/s at 8,192 lanes and 24.5M at 131,072**, versus nvcc's
**40M and 49.9M**. nvcc stays the default; Clang is a fast syntax/debug
build, not a performance build.

Aggressive extra flags (`--extra-device-vectorization`,
`--allow-expensive-optimizations=true`, `-march=native`, host ThinLTO) were also
measured: **88.9 s** compile and no meaningful throughput gain, so they are not
defaults. Device LTO requires RDC and an `lto_120` gencode that conflicts with
the normal CMake architecture flags; it is not enabled.

## Tests

```sh
# C++ smoke test
"$HOME/tmp/hydra3-sim-build/h3sim_selftest" sim/assets

# Differential parity against the vendored MahJax (states + observations)
PYTHONPATH="$HOME/tmp/hydra3-sim-build" XLA_PYTHON_CLIENT_PREALLOCATE=false \
  /path/to/pixi/python sim/tests/parity_mahjax.py --games 2 --steps 300

# Hand predicates, shanten, and yaku fuzz
PYTHONPATH="$HOME/tmp/hydra3-sim-build" \
  /path/to/pixi/python sim/tests/fuzz_hands.py --cases 1024

# Device/host state and observation comparison with injected walls
"$HOME/tmp/hydra3-sim-cuda-build/cuda/h3sim_cuda_parity" sim/assets

# Token wire and CUDA packet cross-check (host encoder is the oracle)
PYTHONPATH="$HOME/tmp/hydra3-sim-build" \
  /path/to/pixi/python sim/tests/test_tokens.py --module "$HOME/tmp/hydra3-sim-build" --decisions 500
/path/to/pixi/python sim/tests/test_cuda_api.py --decisions 60

# Long differential stress: calls, kans, riichi, ron/tsumo, abortive draws,
# nagashi, honba/kyotaku, and game end
PYTHONPATH="$HOME/tmp/hydra3-sim-build" \
  /path/to/pixi/python sim/tests/parity_stress.py --games 8 --steps 400

# Illegal live action and stepping an already-terminal state
PYTHONPATH="$HOME/tmp/hydra3-sim-build" \
  /path/to/pixi/python sim/tests/parity_illegal.py --games 2 --legal-steps 12
```

`h3sim_cuda_parity` runs seven suites: full state/observation/packet parity
against the CPU reference, the fast and legacy observe/packet paths, per-decision
self-play with observe and packet, tail batch sizes `{1, 3, 5, 13}`, fast reset
with metadata reads, the fast external `step` with supplied actions, and
`lookahead` waits/yaku/claims. Every suite prints its own `OK:` line and the
process exits non-zero on the first mismatch.

`fuzz_hands.py` covers random hands, all yaku decompositions, fu rounding,
yakuman patterns, and random valid melds. `parity_mahjax.py` compares every
state field and every observation key after each action, with both engines fed
the same injected walls.

## Benchmark

Release build on the reference RTX 5070 (sm_120, 48 SMs, 48 MiB L2, CUDA 13.5).
The MahJax baseline is the vendored `red_4p` engine measured on the same machine
with 2,048 decisions per lane, three timed repeats, and an idle GPU. Both engines
run a built-in policy; the policies are not identical, and each row includes the
work named in the column (rules, full observation, or token/descriptor packet).

| lanes | h3sim rules | MahJax step | ratio | h3sim observe | MahJax observe | ratio | h3sim packet | MahJax packet | ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 55,911,216 | 757,357 | 73.82x | 17,796,161 | 445,287 | 39.97x | -- | -- | -- |
| 8,192 | 404,568,179 | 1,232,731 | 328.19x | 77,469,933 | 480,394 | 161.26x | 42,345,792 | 585,230 | 72.36x |

The full sweep, including the encoder and combined modes, is:

| lanes x decisions | rules | observe | packet | observe+packet |
|---:|---:|---:|---:|---:|
| 1,024 x 256 | 55,911,216 | 17,796,161 | 13,927,259 | -- |
| 8,192 x 256 | 404,568,179 | 77,469,933 | 42,345,792 | 35,766,248 |
| 8,192 x 1,024 | 424,924,517 | -- | -- | -- |
| 16,384 x 512 | 671,258,770 | -- | -- | -- |
| 32,768 x 256 | 968,021,195 | -- | -- | -- |
| 32,768 x 64 | -- | 158,776,994 | 51,910,196 | 43,196,215 |
| 65,536 x 128 | 925,522,239 | -- | -- | -- |
| 131,072 x 64 | 1,301,608,759 | -- | -- | -- |
| 262,144 x 32 | 1,831,663,459 | -- | -- | -- |
| 524,288 x 16 | 3,213,533,606 | -- | -- | -- |
| 524,288 x 32 | 2,864,773,992 | -- | -- | -- |
| 524,288 x 64 | 1,498,565,087 | -- | -- | -- |
| 524,288 x 1,024 | 2,062,622,059 | -- | -- | -- |
| 1,048,576 x 16 | 3,234,289,364 | -- | -- | -- |

Default rules-only self-play scales from **55.9M** decisions/s at 1,024 lanes
and **404.6M** at 8,192 lanes to **968.0M** at 32,768 lanes, **1.30B** at
131,072 lanes (64 decisions/lane), **1.83B** at 262,144 lanes (32 decisions/lane),
**3.21B** median (**3.47B** peak) at 524,288 lanes (16 decisions/lane), and
**3.23B** median (**3.31B** peak) at 1,048,576 lanes (16 decisions/lane). Over
longer horizons crossing full round boundaries for every lane, 524,288 lanes x
1,024 decisions sustains **2.06B** decisions/s (260 ms per wave). All values are
medians of three timed repeats after a warm-up on an idle GPU. Against the single-threaded CPU
reference (439,422 decisions/s at 1,024 lanes), the GPU self-play path runs
**127x** faster at 1,024 lanes and over **7,500x** faster at peak batch.

The observation encoder reaches **18.8M** decisions/s at 1,024 lanes, **82.1M**
at 8,192 lanes (**171x** MahJax), **158.8M** at 32,768 lanes, and **162.2M** at
131,072 lanes. The packet encoder reaches **14.8M**, **42.4M** (**72x** MahJax),
and **51.9M** (sustained **606 GB/s** streaming write bandwidth at 65,536 lanes).
Running both encoders on the same decisions costs **35.8M** at 8,192 lanes and
**43.2M** at 32,768 lanes.

The rules row is the cleanest comparison. The observe and packet rows differ in
harness work: MahJax's rows include a scalar sink reduction to keep their
outputs live, while h3sim writes arrays without one; h3sim's packet writes bf16
tokens and int32 descriptors, while the MahJax producer emits f32 tokens. h3sim
also generates walls lazily at round transitions, while MahJax prepares the
next wall on every step. Treat the observe and packet ratios as indicative,
not as identical-work throughput.

The default self-play path is an AoSoA-32 warp-interleaved fast state (160 B per
game) split across five kernels. `cuda/fast_hot.cu` holds the hot wavefront that
handles the common transitions (discards, draws, pon/chi calls, and passes) and
also instantiates the external-action template used by the RL `step` API.
`cuda/fast_yaku.cu` commits the discard decisions that need the yaku look-ahead,
including the full ron/pon/open-kan/chi claim window and the recommended-pass
bookkeeping, so a claim no longer has to replay the reference cold kernel.
`cuda/fast_kan.cu` resolves kans and rinshan draws natively across 768 blocks
over contiguous chunks, `cuda/fast_reset.cu` performs the initial reset and the
haitei round reset (80 registers, zero spills, 12.8 KB of shared memory), and
`cuda/fast_cold.cu` is hybrid: a 384-block warp-cooperative shared-memory cold
kernel for per-decision, small, and medium queues, plus a 144-block L2-sized
chunked cold kernel for massive long-horizon waves. Each queue is compacted
into its own device counter, so the yaku commit, the kan pass, and the round
reset never scan each other's lanes. All kernels keep the rule decisions on the
exact shared rule headers.

External inspection no longer materialises a `State` per decision by default.
The encoders run straight off `FastBatch` through warp-cooperative, 8-game
block-coalesced kernels: `cuda/observe.cu` (48 registers, zero spills, 83.3%
theoretical occupancy, single-pass init with the shanten prefetch overlapped
behind the L2 traffic and two block barriers) and `cuda/packet.cu` (48 registers,
zero spills, 83.3% occupancy, two lanes per output row for bf16 token encoding
and 1-action-per-lane stride-20 transposed descriptor emission at 100% store
coalescing). A per-mode CUDA Graph DAG is captured once and replayed for
the rest of the run, with observe forked onto the auxiliary stream and joined
after packet completes. The legacy thread-per-game `State` path remains for
`download_states` and for configurations the fast path does not cover, through
a native pack/unpack rather than a per-decision fallback.

`sim/bench/rtx-5070-cuda.json` records the exact commands, the repeat samples,
the MahJax baseline, and the Nsight Compute metrics.

## Profiling

Nsight Compute (2026.4.0) and Nsight Systems (2026.5.2) verify the RTX 5070
profile.

The default hot self-play kernel (`self_play_hot_kernel`) clears the 85%
speed-of-light target on compute throughput at every profiled batch while
running zero compiler spills:

| batch x decisions | Compute (SM) SOL | Memory (L2) SOL | L2 hit | Achieved / Theoretical Occ. | Duration | Registers | Shared memory | Local |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 524,288 x 16 | **85.72%** | 58.44% | 91.17% | 77.62% / 83.33% | 1.94 ms | 48 | 4,096 B | 0 |
| 524,288 x 32 | **86.07%** | 58.38% | 93.99% | 77.79% / 83.33% | 3.77 ms | 48 | 4,096 B | 0 |
| 1,048,576 x 16 | **87.48%** | 59.90% | 90.90% | 79.29% / 83.33% | 3.78 ms | 48 | 4,096 B | 0 |

The encoders, aux-reset, kan, cold, and look-ahead kernels are profiled
separately:

| kernel | batch x decisions | Duration | SM SOL | Mem SOL | L2 SOL | Achieved / Theoretical Occ. | Registers | Shared memory | Local |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `observe_warp_kernel` | 32,768 x 64 | 174.8 us | 71.0% | 69.5% | 28.5% | 76.2% / 83.3% | 48 | 19,840 B | 0 |
| `observe_warp_kernel` | 131,072 x 16 | 653.2 us | 72.9% | 70.1% | 30.1% | 78.5% / 83.3% | 48 | 19,840 B | 0 |
| `packet_warp_kernel` | 32,768 x 64 | 507.1 us | 72.2% | 79.2% | 35.4% | 77.8% / 83.3% | 48 | 18,304 B | 0 |
| `packet_warp_kernel` | 65,536 x 32 | 1,007.5 us | 72.3% | 80.7% | 39.7% | 78.3% / 83.3% | 48 | 18,304 B | 0 |
| `fast_init_reset_kernel` | 524,288 | 0.81 ms | 44.2% | 73.1% | 28.2% | 27.5% / 29.2% | 80 | 13,824 B | 0 |
| `fast_round_reset_kernel` | 524,288 x 512 | 1.26 ms | 24.2% | 45.3% | 45.3% | 12.1% / 29.2% | 112 | 13,824 B | 0 |
| `fast_yaku_discard_kernel` | 524,288 x 1,024 | 276–425 us | -- | -- | -- | -- | 163 | 12,544 B | 0 |
| `fast_kan_kernel` | 524,288 x 128 | 40.6 us | 8.0% | 38.6% | 15.4% | 23.7% / 66.7% | 64 | 0 | 0 |
| `fast_cold_warp_kernel` | 32,768 x 16 | 62.8 us | 2.0% | 2.6% | 1.4% | 2.3% / 16.7% | 214 | 3,952 B | 848 B stack |
| `self_play_cold_kernel` | 524,288 x 256 | 1.57 ms | 16.0% | 61.4% | 61.4% | 10.8% / 16.7% | 228 | 0 | 3,584 B stack |
| `lookahead_kernel` | 262,144 | 833.7 us | 58.4% | 29.6% | 20.3% | 41.7% / 41.7% | 96 | 5,632 B | 0 |

Key architectural choices behind the **62x** rules-only jump over the earlier
51.6M baseline (which ran 255 registers, 5.3 KiB local stack, 16.7% occupancy,
and 15.6% compute / 76.2% memory throughput):

- **48 registers, zero spills, 4 KB transposed shared memory:** Each game's 16
  packed 32-bit hand words live in `sh_h[16][64]`, where thread `t` always hits
  shared-memory bank `t % 32` under arbitrary warp divergence. At 64
  threads/block (2 warps/block), 20 blocks fit per SM (40 warps/SM, 83.3%
  theoretical occupancy, 80 KB + driver overhead within the 100 KB SM carveout).
- **Exact SWAR pruning and packed tables:** `suit_flags` is packed four bits
  per code (976 KB in memory) and removes 99.89% of riichi false positives;
  `shanten` packs 9 two-bit entries per `u32` (7.75 MiB vs 73.1 MiB). Branchless
  SWAR checks skip >93% of `hand_bits` probes on discard and >90% of
  `suit_flags` probes on concealed draws. The same device-safe SWAR header now
  backs `hand_can_win_all` and proves `hand_can_riichi` impossible for 99.89% of
  starting hands, so win settlement and round resets inside the cold kernel no
  longer walk the exact table path for every candidate.
- **Blackwell pipeline balance:** Action selection picks the active 32-bit mask
  word with branchless ALU-Lite selects so only one half-rate `ctz32` executes
  per decision; 3-suit pair counts merge into one `popcnt32`; tile-group and
  wait-loop arithmetic stay off half-rate `IMAD`; and loop-invariant kan counts
  and tenpai flags pack into the control word.
- **Compacted, hybrid cold path:** `self_play_cold_kernel` runs with
  template-specialized lazy yaku evaluation (skipping non-tenpai `judge_hand`
  calls), fuses consecutive cold transitions (such as haitei draw + exhaustive
  draw + round reset) in one unpack/repack, loads only the reachable 14-25 deck
  bytes instead of all 136, and caps its grid to 144 blocks (9,216 threads x
  4.5 KB = 41.5 MB) so resident cold stacks fit inside the 48 MiB L2 cache
  (45.4% memory SOL, 1.57 ms at 524,288 x 256). Queues that are small or
  per-decision go through the 384-block warp-cooperative
  `fast_cold_warp_kernel` (62.8 us at 32,768 lanes) instead of the chunked grid.
- **Concurrent maintenance passes:** kans plus rinshan draws run in
  `fast_kan_kernel` on the auxiliary stream while `fast_round_reset_kernel`
  resets the haitei round on the main stream, so a round boundary costs 47.4 us
  and a kan wave 40.6 us rather than a full cold pass. The yaku commit runs on a
  second side stream against its own queue, so its work is hidden behind the
  round reset instead of extending it, and a rare bounce is appended to the cold
  queue before the join. On 524,288 lanes x 1,024 decisions the commit removes
  most of the former cold-queue traffic: `self_play_cold_kernel` drops from
  133.7 ms to 44.8 ms (-66.5%) while the yaku pass overlaps the round reset,
  raising sustained long-horizon throughput from **1.69B** to **2.06B** decisions/s.

The encoders are store-bandwidth bound. `observe_warp_kernel` completes 32,768
games in **174.8 us** (down from 205.2 us) and 131,072 games in **653.2 us**
(against a 526.8 us zero-compute load/store ablation floor) with 48 registers
and zero local spills. `packet_warp_kernel` runs at 48 registers and zero spills,
writing 305 MB in **507.1 us** at 32,768 games and 610 MB in **1,007.5 us** at
65,536 games — **606 GB/s** of effective write bandwidth (**90.2%** of the
RTX 5070's 672 GB/s GDDR7 peak) at **100%** store coalescing.

The standalone look-ahead kernel (`--lookahead`) jumped over **12x** to
**368M–387M** decisions/s across 8,192, 262,144, and 524,288 games (833.7 us at
262,144 lanes, down from 8.37 ms): `yaku_evaluate` now packs tile counts into
five 4-bit nibble registers and yaku/yakuman flags into 64-bit bitmasks (zero
local stack frame), `lookahead_kernel` packs four games per warp (eight lanes
per game, 100% active lanes during all eight ron/tsumo evaluations, 27.6
threads/instruction), and it copies only the compact fields touched by the judge
rather than the untouched 1.4 KB of action history, rivers, and deck. Exact
counters and commands are in `sim/bench/rtx-5070-cuda.json`.

## Static analysis

The host sources must stay clean under the strict warning set in
`CMakeLists.txt` (`-Wall -Wextra -Wpedantic -Wshadow -Wconversion
-Wsign-conversion` and friends). The release and debug presets enable
`H3SIM_WERROR=ON`; nvcc passes the same host warning set with
`-Xcompiler=...` and turns them into errors through the same option.

```sh
clang-tidy -p "$HOME/tmp/hydra3-sim-build" sim/src/engine.cpp sim/src/bindings.cpp
cmake --build "$HOME/tmp/hydra3-sim-build" --target cppcheck
```

`sim/.clang-tidy` enables `bugprone`, `performance`, `portability`,
`readability`, `modernize`, `cppcoreguidelines`, `cert`, `clang-analyzer`, and
`misc` checks with `WarningsAsErrors: '*'`. The explicitly disabled checks are
documented wire-format and CUDA-layout exceptions: signed-byte counts, packed
melds/rivers, fixed arrays, rule constants, device-incompatible STL algorithms,
and public table aggregate members. Clang-tidy reports zero warnings on the
host translation units.

Cppcheck runs `warning,performance,portability,style` with `--inconclusive` and
`--check-level=normal`; only `shadowFunction` and `useStlAlgorithm` are
suppressed because rule functions and device code intentionally share those
names/algorithms. It finishes in about **14 s**. The CUDA build adds the strict
host warning set to nvcc, and the `.cu` files are warning-free.

## Design

The host and device builds share every rule file under `include/h3sim`. A
`H3SIM_HD` annotation is the only difference between a host function and one
compiled into a kernel, so a rule cannot drift between the reference and the
device path.

- **State**: a plain aggregate mirroring MahJax's `EnvState`, about 2.3 KB per
  game. The fast batch keeps a 160-byte AoSoA-32 record per game instead, and
  the legacy kernels still run one thread per game with thread-local state,
  which remains the fastest mapping for the single-lane rules kernel. The
  encoders use eight-game warp-cooperative blocks that share one transposed
  hand tile and write coalesced output.
- **Walls**: the parity paths inject physical wall ids. The self-play path
  uses a counter-based SplitMix64 stream and generates a round's wall only
  when the step actually transitions, removing MahJax's per-step dead shuffle.
- **Actions**: the device self-play policy takes a win when one is legal and
  otherwise scans the legal mask from a pseudo-random offset. The Python API
  also accepts host-supplied actions.
- **No per-step host work**: the lockstep kernels take actions and wall tapes
  from device-visible buffers; the benchmark loop never synchronises per
  decision.

The token/descriptor encoder lives in its own CUDA translation unit
(`cuda/packet.cu`), so rule changes do not recompile the large wire header and
wire changes do not recompile the rule kernel. The nvcc build uses
`--threads=0 --split-compile=0` and ccache; linking stays with mold.

## Repository map

- `include/h3sim/` — shared rule core, observation encoder, wall RNG, host API
- `src/` — table loader and host batch engine
- `cuda/` — batch kernels, benchmark, device/host parity test, Python module
- `tests/` — differential and fuzz tests
- `tools/prepare_tables.py` — cache conversion
- `bench/` — recorded benchmark results
- `research/` — design and engine-comparison notes
