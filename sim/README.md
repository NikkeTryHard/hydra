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

`fuzz_hands.py` covers random hands, all yaku decompositions, fu rounding,
yakuman patterns, and random valid melds. `parity_mahjax.py` compares every
state field and every observation key after each action, with both engines fed
the same injected walls.

## Benchmark

Release build on the reference RTX 5070. The MahJax baseline is the vendored
`red_4p` engine measured on the same machine with the same 2,048 decisions per
lane, three timed repeats, and an idle GPU. Both engines run a built-in policy;
the policies are not identical, and each row includes the work named in the
column (rules, full observation, or token/descriptor packet).

| lanes | h3sim rules | MahJax step | ratio | h3sim observe | MahJax observe | ratio | h3sim packet | MahJax packet | ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 2,791,710 | 757,357 | 3.69x | 1,105,939 | 445,287 | 2.48x | -- | -- | -- |
| 8,192 | 40,175,325 | 1,232,731 | 32.59x | 8,578,126 | 480,394 | 17.86x | 6,592,167 | 585,230 | 11.26x |

Rules-only throughput reaches 47.2M decisions/s at 32,768 lanes, 49.9M at
131,072, and 51.6M at 524,288. All values are medians of three timed repeats after a warm-up. The
host reference runs 439,422 decisions/s at 1,024 lanes, so the device path is
97x faster than a single-threaded CPU loop at 8,192 lanes before any
multi-core comparison. The timing sweep stopped the ambient miner with
`fish -c 'mining stop'` and restarted it afterwards, so every row had an idle
GPU.

The rules row is the cleanest comparison. The observe and packet rows differ in
harness work: MahJax's rows include a scalar sink reduction to keep their
outputs live, while h3sim writes arrays without one; h3sim's packet writes bf16
tokens and int32 descriptors, while the MahJax producer emits f32 tokens. h3sim
also generates walls lazily at round transitions, while MahJax prepares the
next wall on every step. Treat the observe and packet ratios as indicative,
not as identical-work throughput.

The device path keeps each game's whole state in thread-local memory for a
run. A warp-per-game experiment (one dedicated lane per game) was measured at
370,218 decisions/s at 1,024 lanes and rejected: 31 idle lanes cost more than
the extra occupancy buys. The observed rows materialise the full MahJax
observation, including shanten and the 34x34 wait matrix; the packet rows
materialise the 39x48 bf16 token block and the 87x16 int32 action descriptors.

`sim/bench/rtx-5070-cuda.json` records the exact commands, the repeat samples,
the MahJax baseline, and the comparison method. Ambient GPU mining was paused
for the sweep and resumed afterwards, so no timing row shares the GPU.

## Profiling

Nsight Compute and Nsight Systems are available for the device path. The rules
kernel is latency-bound: at 131,072 lanes it reports **68.3%** memory
throughput and **15.6%** compute throughput, with 255 registers/thread, a
**5.3 KiB** stack, and two resident 128-thread blocks per SM (16.7%
theoretical occupancy, 15.9% achieved). Nsight Systems attributes almost all
GPU time to `self_play_kernel` with negligible host work inside the timed
loop.

At larger batches the same rules kernel reaches **76.2%** memory throughput at
524,288 lanes and **76.1%** at 2,097,152, with throughput peaking at **51.6M**
decisions/s at 524,288 lanes and falling to 47.9M at 2,097,152. The
plateau is still register-limited occupancy, not a lack of launchable work.

The data-parallel kernels meet the 85% speed-of-light target at large batch.
The observation kernel reaches **87.7%** L2 throughput at 65,536 lanes and
**88.5%** at 131,072; the packet kernel reaches **83.4%** and **88.6%**. Both
have small stacks and enough register headroom to run many blocks per SM.

The phase-cooperative look-ahead kernel reaches **85.6% compute SOL** at
524,288 lanes (72 registers, 58.3% theoretical occupancy, 29.5 ms). It uses
eight lanes per game to judge ron/tsumo per seat, 32 lanes for the 34 waits,
and lanes 8–11 to build the four claim mask rows. It is exposed as
`--lookahead` and `h3sim_cuda.Batch.lookahead()`, and runs at 17.6M–18.7M
look-ahead decisions/s; it is not yet fused into the default self-play step.

The rules-only kernel used to carry 24.8 KiB of local stack and peak at
**52.6%** memory throughput. Terminal-entry, pass, and round-transition states
now mutate in place instead of copying the 2.2 KiB state: the stack fell to
**5.3 KiB** and rules throughput rose from 12.3M to **51.6M** decisions/s at
the peak (40.2M at 8,192 lanes, 49.9M at 131,072, 51.6M at 524,288). The
remaining gap is occupancy: 255 registers keep two blocks per SM, and a
168-register cap cut 131,072-lane throughput from 49.1M to 39.6M because the
extra spills raised local traffic.

A per-decision split of rules and observation was also measured: a CUDA graph
of one rules kernel plus the standalone observation kernel runs at 3.34M
decisions/s versus 7.29M fused at 8,192 lanes, because every step reloads the
state and the graph carries 512 nodes. A shared-state warp-per-game variant
runs at **0.70M** decisions/s at 8,192 lanes versus **11.9M** before the
in-place changes (40.2M now) for thread-per-game. Moving the state from local
to shared memory left 255 registers, so 31 idle lanes per game dominated. The
persisted L2 window for the yaku table, the 2,256-byte State, and the
restrict/L1 tuning are retained because they raise decisions/s and reduce DRAM
demand. Exact counters and commands are in `sim/bench/rtx-5070-cuda.json`.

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
  game. One thread runs one game and keeps its state in thread-local memory for
  a self-play run; the thread-per-game mapping measured faster than the
  warp-per-game alternative at every batch size tested.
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
