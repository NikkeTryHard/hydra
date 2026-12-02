# MahCu

MahCu is a CUDA and C++23 riichi mahjong engine. It implements the gameplay
rules, observation encoding and token packet of the pinned MahJax `red_4p`
table bit for bit, and runs the same rules on the CPU and on the GPU so either
side can be used as the reference for the other.

The engine is a library (`mahcu_rules`), a static CUDA library
(`mahcu_cuda`), two Python extensions (`mahcu_core`, `mahcu_cuda`) and a set
of parity, self-test and benchmark executables.

## Requirements

CMake 3.28+, Ninja, Clang with C++23, CUDA 13.5 with a GPU of compute
capability 12.0 (tuned for the RTX 5070), and Python 3.15 with pybind11 for the
optional bindings.

## Quick start

```sh
cmake -S mahcu --preset default     # configures build/default (Release, -Werror, CUDA)
cmake --build build/default -j

./build/default/mahcu_selftest mahcu/assets
./build/default/cuda/mahcu_cuda_parity mahcu/assets

# 524,288 concurrent games, 16 decisions each
./build/default/cuda/mahcu_cuda_bench --games 524288 --decisions 16 --repeats 5 --tables mahcu/assets
```

`mahcu/assets/*.bin` are generated once from the pinned MahJax caches:

```sh
.pixi/envs/default/bin/python mahcu/tools/prepare_tables.py
```

Python bindings:

```sh
cmake -S mahcu -B build/py -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DMAHCU_BUILD_PYTHON=ON -DMAHCU_ENABLE_CUDA=ON -DMAHCU_WERROR=ON \
  -DPython3_EXECUTABLE="$PWD/.pixi/envs/default/bin/python" \
  -Dpybind11_DIR=/opt/cuda/lib/cmake/pybind11
cmake --build build/py -j

PYTHONPATH="build/py:build/py/cuda" .pixi/envs/default/bin/python mahcu/tests/parity_mahjax.py
```

## Benchmarks

Measured on an RTX 5070 (`sm_120`, CUDA 13.5, driver `620.73.04`, 3- or
5-repeat medians). The MahJax baseline is unmodified public upstream
[`nissymori/mahjax` `v0.3.3`](https://github.com/nissymori/mahjax/tree/v0.3.3)
(commit `d4ca79a4`, latest public release, `red_4p` half-game preset, JAX
0.11.1, exclusive GPU)—not a custom fork. Full records and commands live in
`mahcu/bench/rtx-5070-cuda.json` and `mahcu/bench/rtx-5070-mahjax-sim.json`.

| Workload | Games | Decisions | MahCu (dec/s) | MahJax `v0.3.3` (dec/s) | Speedup | Hardware / Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Rules | 1,024 | 256 | **74.8M** | 184.4k | **406x** | 170x vs host CPU ref (439k) |
| Rules | 4,096 | 256 | **208.4M** | 124.1k | **1,679x** | — |
| Rules | 8,192 | 256 | **361.4M** | 118.6k | **3,047x** | — |
| Rules | 524,288 | 1,024 | **2.17B** | — | — | 247 ms/wave (full multi-round) |
| Rules | 524,288 | 16 | **3.39B** | — | — | 3.49B peak, 85.7% SM SOL |
| Rules | 1,048,576 | 16 | **3.62B** | — | — | 3.79B peak, 87.5% SM SOL |
| Observe | 1,024 | 256 | **19.0M** | 167.2k | **114x** | full obs + shanten + 34x34 waits |
| Observe | 4,096 | 256 | **52.9M** | 110.3k | **480x** | — |
| Observe | 8,192 | 256 | **80.0M** | 102.6k | **779x** | — |
| Observe | 32,768 | 64 | **159.6M** | — | — | 174.8 us kernel, 0 spills |
| Observe | 131,072 | 16 | **156.6M** | — | — | 653.2 us kernel, 79.8% SOL |
| Packet | 1,024 | 256 | **15.4M** | 167.0k | **92x** | bf16 tokens + int32 descriptors |
| Packet | 4,096 | 256 | **32.1M** | 108.1k | **297x** | — |
| Packet | 8,192 | 256 | **43.4M** | 107.2k | **405x** | — |
| Packet | 32,768 | 64 | **51.1M** | — | — | 594 GB/s (606 GB/s @ 65k, 100% coalesced) |
| Observe + packet | 8,192 | 256 | **37.4M** | — | — | observe forked onto aux stream |
| Observe + packet | 32,768 | 64 | **42.0M** | — | — | observe forked onto aux stream |
| Lookahead | 262,144 | 1 | **380.5M** | — | — | 833.7 us kernel, 0 spills |
| Lookahead | 524,288 | 1 | **382.7M** | — | — | 4 games/warp, 0 spills |

The MahJax harness runs 2,048 decisions/lane with a deterministic policy,
prepares the next wall on every step, and adds a scalar sink reduction on
observe/packet; MahCu deals walls lazily at round boundaries and writes bf16
tokens directly. Rules is the cleanest comparison.

## How it is fast

- **AoSoA-32 hot state & SWAR hands:** compacts live state from 2,256 B to
  **160 B/game** in warp-interleaved `[warp][field][lane32]` layout (single
  coalesced 128 B cache-line transactions). Each 37-face hand packs into four
  `u32` SWAR words (9x3-bit rank counts + 5-bit suit sum; honors, red fives,
  and meld/kan counts) with branchless trivial-suit pruning, single-`ctz`
  action select, and zero-stack 4-bit nibble + 64-bit bitmask `yaku_evaluate`.
- **Zero-spill hot/cold split with compacted queues:** `self_play_hot_kernel`
  runs at **48 registers, 0 compiler stack spills**, and 4 KB bank-conflict-free
  transposed shared-memory hands (`sh_h[16][64]`, 64 threads/block, 20
  blocks/SM = 83.3% theoretical occupancy, **85.7-87.5% SM compute SOL**). Rare
  transitions (~1.6% of steps) spill into compacted queues handled natively
  with zero spills by `fast_yaku_discard_kernel` (overlapped `yaku_queue`),
  `fast_kan_kernel` (768 blocks), and AoS-144 shared-staged
  `fast_init_reset_kernel` / `fast_round_reset_kernel`; residual edge cases go
  to hybrid `fast_cold.cu` (384-block warp-cooperative shared-memory kernel for
  small queues, 144-block L2-resident chunked grid keeping 9,216 stacks inside
  the 48 MiB L2).
- **Bit-packed `__ldg` lookup tables:** 1-bit `hand_bits` (238 KiB), 4-bit
  derived `suit_flags` (954 KiB, eliminating 99.89% of false-positive riichi
  checks), and 2-bit packed `shanten` (7.75 MiB vs 73.1 MiB uncompressed).
- **Warp-cooperative direct encoders & CUDA Graphs:** `observe_warp_kernel`
  (48 regs, 0 spills, 8 games/block, two-barrier single-pass init with
  overlapped shanten L2 prefetch), `packet_warp_kernel` (48 regs, 0 spills,
  1 action/lane stride-20 transposed layout, lockstep `bf16` + `int32` stores
  at **100% coalescing** and **606 GB/s**—90.2% of RTX 5070 GDDR7 peak), and
  4-games/warp compact `lookahead_kernel` (96 regs, 0 spills), replayed via
  cached per-mode **CUDA Graph DAGs** with `observe` forked onto an aux stream.

## Layout

- `include/mahcu/` — rule core, hand shanten and yaku evaluation, tables, encoders
- `src/` — host rule library, table loading, Python bindings
- `cuda/` — batch kernels, reset/kan/yaku/observe/packet paths, parity and benchmark drivers
- `tests/` — C++ self-test and the Python parity, fuzz and token suites
- `bench/` — recorded benchmark JSON and the MahJax baseline harness
- `assets/` — pinned table data and the MahJax attribution notice

## Verification

```sh
./build/default/mahcu_selftest mahcu/assets
./build/default/cuda/mahcu_cuda_parity mahcu/assets
cmake --build build/default --target cppcheck
clang-tidy -p build/default mahcu/src/engine.cpp mahcu/src/tables.cpp
/opt/cuda/bin/compute-sanitizer --tool memcheck ./build/default/cuda/mahcu_cuda_parity mahcu/assets
```

The parity suite covers whole-state, observation and packet equality, fast and
legacy encoders, reset metadata, external steps with illegal actions, and the
look-ahead yaku and claim caches. `mahcu/tests/` holds the differential suites
that compare against the pinned MahJax engine.
