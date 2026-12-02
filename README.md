<p align="center">
<img src="assets/hydra.webp" alt="Hydra banner" width="720">
</p>

<h1 align="center">Hydra v3</h1>

<p align="center">An attempt at making Mahjong reinforcement learning as fast as possible.</p>

Hydra v3 trains a PyTorch tile-edit Transformer on four-player red-five hanchan
self-play. Rollout and paired-evaluation rules run in MahJax; the Rust arena
remains a separate reference implementation. **MahCu** (`mahcu/`) is the CUDA
and C++23 riichi engine that reproduces the pinned MahJax table bit for bit at
GPU throughput. No trained weights or model-strength claim are included.

## Quick start

```sh
pixi run build        # native reference extension
pixi run test         # rebuilds it, then runs the suite
pixi run typecheck && pixi run lint
pixi run agent --help
```

Requires Pixi 0.84.2+, Git 2.49+ and stable Rust; on x86-64 Linux also Clang,
mold and sccache on `PATH`. PPO and paired evaluation default to CUDA, and
`--device cpu` is available for diagnostics.

MahCu builds separately with CMake and Ninja:

```sh
cmake -S mahcu --preset default        # configures build/default (Release, -Werror, CUDA)
cmake --build build/default -j
./build/default/mahcu_selftest mahcu/assets
./build/default/cuda/mahcu_cuda_parity mahcu/assets
./build/default/cuda/mahcu_cuda_bench --games 524288 --decisions 16 --repeats 5 --tables mahcu/assets
```

## Repo map

- `python/hydra3/` — actor graph, PPO learner, collector, evaluation, checkpoints
- `native/` — Rust arena, exposed as `hydra3._arena`
- `mahcu/` — CUDA riichi engine: rule core, kernels, parity suites, benchmarks
- `vendor/mahjax/` — pinned rules engine, worked on in-tree
- `tests/` — suite plus the pinned engine parity trace
- `benchmarks/mahjax/` — recorded RTX 5070 runs

## Key facts

- MahJax is pinned to 0.3.3 at `d4ca79a49676232f48d275d746d7b26dc50a534d` and used through its `red_4p` half-game preset without placement bonuses. That preset is not certified as interchangeable with RiichiEnv's Tenhou preset.
- On the reference RTX 5070 the default policy sustains **90.2k self-play decisions/s during collection** and **37.8k decisions/s end to end**, including learning and checkpoint writes. Record: `benchmarks/mahjax/rtx-5070-self-play.json`.
- MahCu reaches **2.17B-3.79B rules decisions/s**, **159.6M observe/s**, **606 GB/s** packet writes and **382M lookahead/s** on the same card (**406x-3,047x** faster than unmodified public MahJax `v0.3.3` at 1,024-8,192 games), with bit-for-bit agreement against the CPU reference. Details and commands: [`mahcu/README.md`](mahcu/README.md) and `mahcu/bench/rtx-5070-cuda.json`.
- Engine changes are gated by parity: `tests/engine_parity.py` replays fixed seeds and actions against a recorded trace, and MahCu's `mahcu_cuda_parity` compares the device engine against the host rule core.

## Compute support

<p align="center">
<img src="assets/delta.webp" alt="Delta GPU node" width="720">
</p>

Hydra v3 remains sponsored with compute support from Delta advanced computing and data resources, supported by the National Science Foundation (award OAC 2005572) and the State of Illinois. Delta is a joint effort of the University of Illinois Urbana-Champaign and its National Center for Supercomputing Applications.
