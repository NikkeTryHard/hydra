<p align="center">
<img src="assets/hydra.webp" alt="Hydra banner" width="720">
</p>

<h1 align="center">Hydra v3</h1>

<p align="center">An attempt at making Mahjong reinforcement learning as fast as possible.</p>

Hydra v3 trains a pure C++23 and CUDA tile-edit Transformer on four-player
red-five hanchan self-play with zero Python, PyTorch, or cuDNN runtime
dependencies. **MahCu** (`mahcu/`) is the CUDA and C++23 riichi engine that
reproduces the pinned MahJax `red_4p` table bit for bit at GPU throughput. No
trained weights or model-strength claim are included.

## Quick start

```sh
cmake --preset default
cmake --build build/hydra3 -j
cmake --build build/hydra3 --target test-fast
./build/hydra3/hydra3_cpp/hydra3 bench --precision fp8 --games 1024 --generations 5 --epochs 1 --minibatch 1024 --scorer edit --tables mahcu/assets
```

Requires CUDA 13+, CMake 3.28+, Ninja, Clang, mold, and GoogleTest (plus
optional Rust `native/bc` for direct MJAI directory streaming). Use
`cmake --preset a100` for Ampere (`sm_80`) clusters.

## Repo map

- `hydra3_cpp/` — pure C++23/CUDA Transformer, Blackwell MXFP8 kernels, PPO/BC trainer, paired evaluator, CLI, and GoogleTest/CTest suites
- `mahcu/` — CUDA riichi engine: rule core, fast/cold/yaku/packet kernels, parity suites, benchmarks
- `native/bc/` — PyO3-free Rust static library for streaming MJAI replays into BC training
- `vendor/mahjax/` — pinned MahJax `red_4p` reference engine used for parity checks
- `tests/` — pinned `engine_parity.py` trace and `.safetensors` fixtures

## Key facts

- MahJax is pinned to 0.3.3 at `d4ca79a49676232f48d275d746d7b26dc50a534d` (`red_4p` half-game preset without placement bonuses).
- On the reference RTX 5070 (`sm_120a`), Hydra3 sustains **296.8k RL decisions/s end-to-end** in MXFP8 (**1.17M rollout**, **397.3k learner**, **7.08x** the retired PyTorch stack) and **209.6k BC decisions/s** at `depth=8`, with 16,384-hanchan paired eval matching or beating BF16 and PyTorch. Record: `mahcu/bench/rtx-5070-cuda.json`.
- MahCu reaches **2.05B–3.79B rules decisions/s**, **159.6M observe/s**, **606 GB/s** packet writes, and **382M lookahead/s** on the same card, matching the CPU rule core bit for bit. Details: [`mahcu/README.md`](mahcu/README.md).
- Engine and kernel changes are gated by `test-fast` (48 parallel GoogleTest/CTest cases, zero-spill checks, and file-size/format hygiene), `mahcu_cuda_parity`, and `tests/engine_parity.py`.

## Compute support

<p align="center">
<img src="assets/delta.webp" alt="Delta GPU node" width="720">
</p>

Hydra v3 remains sponsored with compute support from Delta advanced computing and data resources, supported by the National Science Foundation (award OAC 2005572) and the State of Illinois. Delta is a joint effort of the University of Illinois Urbana-Champaign and its National Center for Supercomputing Applications.
