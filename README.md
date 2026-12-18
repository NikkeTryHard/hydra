<p align="center">
<img src="assets/hydra.webp" alt="Hydra banner" width="720">
</p>

<h1 align="center">Hydra v3</h1>

<p align="center">Because waiting for Python to check if a hand has pinfu was getting out of hand.</p>

Hydra v3 is a multi-backend reinforcement learning, search, and simulation stack for four-player red-five Riichi Mahjong (hanchan). The goal is simple: push neural Mahjong training, evaluation, and imperfect-information search as close to the silicon speed of light as possible, on both NVIDIA GPUs and Google TPUs, without dragging PyTorch or a slow Python simulator onto the hot path.

The primary GPU engine (`hydra3_cpp/`) runs in pure C++23 and CUDA with zero Python, PyTorch, or cuDNN at runtime. Its companion TPU backend (`hydra3_tpu/`) runs custom Pallas/Mosaic kernels on TPU v6e paired with a multithreaded C++23 host simulator. Both backends speak the exact same `[39, 128]` public / `[39, 144]` privileged wire (`wire_version=6`) and trade `.safetensors` checkpoints cleanly. No trained weights are shipped in this repo.

## What Hydra is actually good at

| Area | Verified numbers | Why it matters |
| --- | --- | --- |
| **Rule engine (`mahcu/`)** | **2.05B to 3.79B** rules dec/s, **159.6M** obs/s, **382M** lookahead/s (RTX 5070) | Bit-exact match with the pinned MahJax `red_4p` engine on both CPU and GPU. Simulation stops being the bottleneck. |
| **Pure C++23 / CUDA RL** | **296.8k dec/s** end-to-end (v7.1 MXFP8, RTX 5070); **99.1%** 4-GPU NVLink scaling (GH200) | Zero Python overhead, strict per-arch kernel isolation (`sm_120a` Blackwell and `sm_90a` Hopper CUTLASS EVT), `STACK: 0` across hot kernels. |
| **TPU v6e Mosaic RL** | **23.6k dec/s** end-to-end Pure Zero-RL (`98.7%` duty, `491 TFLOPS` Dual-MXU, `4.3%–6.8%` from roofline) | Vertically fused 6-layer Block-AttnRes, Event-GRU, and VMEM EditScorer kernels fed by a 44-core C++23 host pool (`373k+` dec/s). |
| **Fast external grading** | **8,192 full hanchans** vs Mortal FP32 in **65s** (`125.5 g/s`), Epsilon TF32 in **40s**, Hydra 7.1.1 in **43s** on 1x TPU v6e | Duplicate-deal paired AIVAT cuts evaluation variance without dropping opponent precision. |
| **Pure Zero-RL & search stack (v7.2)** | Zero human training data required | Exact on-policy `mb=1` Pion/AdamW, privileged 4-rank distributional critic + terminal-verified replay, 21-channel AIVAT-in-RL, draw-synced counterfactual forks, compact multi-anchor league, Wait-Conditioned `B-Net v7.3`, `H3GRP2` endgame value net, and mega-batched search + `K=1` online distillation (`OPD`). |

## How the repo is laid out

| Path | What lives there |
| --- | --- |
| `hydra3_cpp/` | Pure C++23/CUDA v7.1 and v7.2 models, RL/DDP/league trainers, B-Net, test-time search, GPU opponent adapters (`cuda/ext/`), MJAI CLI, and GTest suites. |
| `hydra3_tpu/` | JAX/Pallas Mosaic TPU v6e training, search, and external eval stack, plus the C++23 nanobind MahCu host pool (`hydra3_tpu/cpp/`). |
| `mahcu/` | Standalone C++23 and CUDA Riichi Mahjong engine (AoSoA-32/SWAR kernels, exact yaku/shanten/agari certification, AIVAT channels, benchmarks). See [`mahcu/README.md`](mahcu/README.md). |
| `native/bc/` | Small Rust library for streaming MJAI replays when working with legacy BC data. |
| `scripts/` | Parallel CUDA MPS test/sanitizer runners, Ninja `--affected` test narrowing, RAM-capped `systemd` memory guard (`_mem_guard.py`), and hygiene/spill/isolation checks. |
| `vendor/mahjax/` & `tests/` | Pinned MahJax `0.3.3` reference (`d4ca79a4`) and bit-exact parity traces. |

## Quick start

```sh
cmake --preset default
cmake --build build/hydra3 -j
pixi run test --affected
./build/hydra3/hydra3_cpp/hydra3 bench --precision fp8 --games 1024 --generations 5 --epochs 1 --minibatch 1024 --scorer edit --tables mahcu/assets
```

You will need CUDA 13+, CMake 3.30+ (`mahcu/` standalone builds with 3.28+), Ninja, Clang, mold, GoogleTest, and Pixi for the Python/test/lint runners (plus JAX/TPU if you are running `hydra3_tpu/`).

Common presets:
- `default` — native Blackwell `sm_120a` Release (`build/hydra3`)
- `dev-fast` — fast local iteration build (`--Ofast-compile=min`, ThinLTO off; skip for benchmarks)
- `san-memcheck` — CUDA cuCatch instrumented build (auto-refreshed by `pixi run sanitizer`)
- `h100` / `a100` / `v8-dual` — Hopper `sm_90a` (H100 / GH200 CUTLASS EVT), Ampere `sm_80`, and dual-arch builds
- `asan` / `debug` — host ASan+UBSan and device Debug builds

## Verification gates

All heavy local commands run inside `scripts/_mem_guard.py`, which checks live free RAM and puts the build or test runner in a capped user scope so a surprise compiler spike kills the job instead of your desktop.

```sh
pixi run test --affected       # git-diff affected tests (~2-10s via Ninja deps)
pixi run test                  # full parallel suite (246 CTest/GTest cases, incl. 43 STACK:0 checks)
pixi run lint-all              # 12 parallel static checks (ruff, pyrefly, cppcheck, clang-tidy, clippy, hygiene)
pixi run sanitizer --affected  # ELF64-cached CUDA MPS compute-sanitizer on affected suites
pixi run sanitizer-full        # full memcheck, initcheck, synccheck, racecheck + G4 pass
pixi run asan                  # host ASan + UBSan CPU suite
pixi run engine-parity         # pinned MahJax red_4p bit-exact parity check
```

## Compute support

<p align="center">
<img src="assets/delta.webp" alt="Delta GPU node" width="720">
</p>

Hydra v3 is supported with compute allocations on both the **DeltaAI** advanced
computing and data resource, supported by the National Science Foundation (award
OAC 2320345) and the State of Illinois, and the **Delta** advanced computing and
data resource, supported by the National Science Foundation (award OAC 2005572)
and the State of Illinois. Delta and DeltaAI are joint efforts of the University
of Illinois Urbana-Champaign and its National Center for Supercomputing
Applications (NCSA).
