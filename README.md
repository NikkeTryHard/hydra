<p align="center">
<img src="assets/hydra.webp" alt="Hydra banner" width="720">
</p>

<h1 align="center">Hydra v3</h1>

<p align="center">An attempt at making Mahjong reinforcement learning as fast as possible.</p>

Hydra v3 trains pure C++23 and CUDA tile-edit Transformers (including the v7.1
multi-head BC and PPO/league RL stack) on four-player red-five hanchan self-play
with zero Python, PyTorch, or cuDNN runtime dependencies. **MahCu** (`mahcu/`)
is the CUDA and C++23 riichi engine that reproduces the pinned MahJax `red_4p`
table bit for bit at GPU throughput. No trained weights or model-strength claim
are included.

## Quick start

```sh
cmake --preset default
cmake --build build/hydra3 -j
pixi run test
./build/hydra3/hydra3_cpp/hydra3 bench --precision fp8 --games 1024 --generations 5 --epochs 1 --minibatch 1024 --scorer edit --tables mahcu/assets
```

Requires CUDA 13+, CMake 3.28+, Ninja, Clang, mold, and GoogleTest (plus
optional Rust `native/bc` for direct MJAI directory streaming). Additional CMake
presets cover Hopper `sm_90a` (`cmake --preset h100`, with CUTLASS EVT), Ampere
`sm_80` (`cmake --preset a100`), dual-arch (`cmake --preset v8-dual`), and host
ASan/UBSan (`cmake --preset asan`). Full verification gates run via
`pixi run test`, `pixi run lint-cpp`, `pixi run sanitizer-full`,
`pixi run asan`, and `pixi run check-all`.

## Repo map

- `hydra3_cpp/` — pure C++23/CUDA Transformers, BC/PPO/league trainers, paired
  evaluator, CLI, modular `cmake/` build rules, and GoogleTest/CTest suites.
  v7.1 CUDA kernels are strictly isolated by GPU architecture under
  `cuda/v71/{common,runtime,rl,phase5}/` and
  `cuda/v71/arch/{g4,h100,sm120a_mxfp8}/`, routed through `GpuArchTier` and
  `V71KernelOps` with automated cross-GPU boundary enforcement.
- `mahcu/` — CUDA riichi engine: rule core, fast/cold/yaku/packet kernels, parity suites, benchmarks
- `native/bc/` — PyO3-free Rust static library for streaming MJAI replays into BC training
- `scripts/` — CUDA MPS parallel test/sanitizer runners and code/GPU-isolation hygiene checks
- `vendor/mahjax/` — pinned MahJax `red_4p` reference engine used for parity checks
- `tests/` — pinned `engine_parity.py` trace and `.safetensors` fixtures

## Key facts

- MahJax is pinned to 0.3.3 at `d4ca79a49676232f48d275d746d7b26dc50a534d` (`red_4p` half-game preset without placement bonuses).
- On the reference RTX 5070 (`sm_120a`), Hydra3 sustains **296.8k RL decisions/s end-to-end** in MXFP8 (**1.17M rollout**, **397.3k learner**, **7.08x** the retired PyTorch stack) and **209.6k BC decisions/s** at `depth=8`, with 16,384-hanchan paired eval matching or beating BF16 and PyTorch. Record: `mahcu/bench/rtx-5070-cuda.json`.
- MahCu reaches **2.05B–3.79B rules decisions/s**, **159.6M observe/s**, **606 GB/s** packet writes, and **382M lookahead/s** on the same card, matching the CPU rule core bit for bit. Details: [`mahcu/README.md`](mahcu/README.md).
- Engine and kernel changes are gated by `pixi run test` (121 parallel GoogleTest/CTest cases, `*_zero_spill` `STACK: 0` checks across `sm_120` and `sm_90a`, and format/GPU-isolation hygiene), `pixi run sanitizer-full` (CUDA MPS `memcheck`/`racecheck` including forced-G4 passes), `mahcu_cuda_parity`, and `tests/engine_parity.py`.

## Compute support

<p align="center">
<img src="assets/delta.webp" alt="Delta GPU node" width="720">
</p>

Hydra v3 remains sponsored with compute support from Delta advanced computing and data resources, supported by the National Science Foundation (award OAC 2005572) and the State of Illinois. Delta is a joint effort of the University of Illinois Urbana-Champaign and its National Center for Supercomputing Applications.
