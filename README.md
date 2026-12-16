<p align="center">
<img src="assets/hydra.webp" alt="Hydra banner" width="720">
</p>

<h1 align="center">Hydra v3</h1>

<p align="center">An attempt at making Mahjong reinforcement learning as fast as possible.</p>

Hydra v3 is a multi-backend reinforcement learning, search, and simulation stack
for four-player red-five Riichi Mahjong (hanchan). The primary GPU engine is
written in pure C++23 and CUDA with zero Python, PyTorch, or cuDNN runtime
dependencies, spanning the v7.1 multi-head BC/PPO/league stack and the v7.2
Block-AttnRes, Event-GRU, EditScorer, privileged DistQ-Rank4/PMA-4 critic,
belief/B-Net, test-time search, and multi-GPU NCCL DDP stack. A companion
JAX/Pallas Mosaic TPU v6e backend (`hydra3_tpu/`) shares bit-exact `[39, 112]`
public / `[39, 128]` privileged observation wires and `.safetensors` checkpoints
with CUDA. **MahCu** (`mahcu/`) is the CUDA and C++23 rule engine that
reproduces the pinned MahJax `red_4p` table bit for bit at GPU throughput. No
trained weights or model-strength claims are included.

## Architecture highlights

- **v7.2 model and RL engine (`hydra3_cpp/`):** 6-layer Block-AttnRes +
  QK-RMSNorm + graph-biased gated attention + SwiGLU backbone, Event-GRU
  sequence encoder, tile-edit policy head (`EditScorer`), privileged
  DistQ-Rank4 + PMA-4 critic, rank-128 bilinear Sinkhorn belief heads / B-Net,
  Per-Head Pion + Hyperball and AdamW optimizers, EMAgnet + VRPO v2 policy
  regularization, horizon-independent terminal-verified critic supervision,
  21x21 correlation-Cholesky AIVAT variance reduction (`--aivat-in-rl` with
  imaginary opening deals), Per-Seat Draw Queues CRN on counterfactual forks,
  Ataraxos-Core Rung-4 test-time search, GPU opponent evaluation adapters
  (`cuda/ext/`), and a standalone MJAI protocol CLI (`cli_mjai_v72`).
- **Per-architecture CUDA isolation:** architecture-specific kernels are
  strictly separated under `cuda/v71/arch/{g4,h100,sm120a_mxfp8}/` and
  `cuda/v72/arch/{sm120,gh200}/` (including Hopper `sm_90a` CUTLASS EVT / WGMMA
  paths and Blackwell `sm_120a` MXFP8/BF16 paths), with automated boundary
  checks in `scripts/check_code_hygiene.py`.
- **TPU v6e Mosaic backend (`hydra3_tpu/`):** vertically fused Dual-512
  (`m_tile=1024`) Pallas/Mosaic 6-layer Block-AttnRes forward, rollout, and
  backward kernels with VPU/MXU ping-pong, full-256 Event-GRU, VMEM EditScorer,
  and a C++23 nanobind MahCu host simulation pool (`hydra3_tpu/cpp/`).

## Quick start

```sh
cmake --preset default
cmake --build build/hydra3 -j
pixi run test
./build/hydra3/hydra3_cpp/hydra3 bench --precision fp8 --games 1024 --generations 5 --epochs 1 --minibatch 1024 --scorer edit --tables mahcu/assets
```

Requires CUDA 13+, CMake 3.30+ (for `WHOLE_ARCHIVE` link syntax; standalone
`mahcu/` builds with CMake 3.28+), Ninja, Clang, mold, GoogleTest, and Pixi for
the Python/lint/test runners (plus optional Rust for `native/bc` MJAI streaming
and JAX/TPU for `hydra3_tpu/`).

### CMake presets

- `default` — Blackwell `sm_120` Release build (`build/hydra3`)
- `dev-fast` — single-arch `sm_120a` SASS-only Release without ThinLTO for fast local iteration
- `san-memcheck` — CUDA 13.5 cuCatch (`-fdevice-sanitize=memcheck`), auto-detected by `pixi run sanitizer` when fresher than `build/hydra3`
- `h100` — Hopper `sm_90a` Release with CUTLASS EVT (H100 / GH200)
- `a100` — Ampere `sm_80` Release
- `v8-dual` — dual-arch `sm_90a;120a` Release
- `asan` / `debug` — host ASan+UBSan and device Debug builds

### Verification gates

```sh
pixi run test --affected       # build & run only git-diff affected tests (~2-10s via Ninja .ninja_deps)
pixi run test                  # full parallel CTest + GPU GTest suite (238 cases under CUDA MPS + mem-guard)
pixi run sanitizer --affected  # ELF64 hash-cached CUDA MPS compute-sanitizer on affected suites
pixi run sanitizer-full        # full compute-sanitizer pass (memcheck, initcheck, synccheck, racecheck + G4)
pixi run lint-all              # hygiene, banners, ruff (py312), pyrefly, shellcheck, taplo, cppcheck, clang-tidy, Rust
pixi run asan                  # host ASan + UBSan CPU suite
pixi run engine-parity         # pinned MahJax red_4p parity trace
pixi run check-all             # static analysis + full tests + GPU sanitizers
```

Heavy local builds, tests, and sanitizers are wrapped in
`scripts/_mem_guard.py`, which probes live `MemAvailable` and runs jobs inside a
`systemd` user scope reserving host RAM so memory spikes cannot evict the
desktop session.

## Repo map

- `hydra3_cpp/` — pure C++23/CUDA Transformers, BC/distillation/PPO/DDP/league
  trainers, B-Net and test-time search engines, paired AIVAT evaluator, CLI
  drivers (`cli_*`), modular `cmake/` build rules, GPU opponent adapters
  (`cuda/ext/`), and GoogleTest/CTest suites
- `hydra3_tpu/` — JAX/Pallas Mosaic TPU v6e training/evaluation stack and C++23
  nanobind MahCu host simulation pool (`hydra3_tpu/cpp/`)
- `mahcu/` — CUDA and C++23 riichi engine: rule core, AoSoA-32/SWAR hot/cold
  kernels, AIVAT and lookahead kernels, parity suites, and benchmarks
- `native/bc/` — PyO3-free Rust static library (`ffi/`, `replay/`, `reservoir/`)
  for streaming MJAI replays into BC training
- `scripts/` — CUDA MPS parallel test/sanitizer runners, `--affected` Ninja
  dependency resolver (`_affected_tests.py`), dynamic memory guard
  (`_mem_guard.py`), evaluation/monitoring helpers, and code/banner/GPU-isolation
  hygiene checks
- `vendor/mahjax/` — pinned MahJax `red_4p` reference engine used for parity checks
- `tests/` — pinned `engine_parity.py` trace and `.safetensors` fixtures

## Key facts

- The vendored MahJax reference (`vendor/mahjax/`) and cache tables are pinned
  to `0.3.3` at `d4ca79a49676232f48d275d746d7b26dc50a534d` (`red_4p` half-game
  preset without placement bonuses), while the Pixi test environment pins
  `mahjax==0.3.4`.
- On the reference RTX 5070 (`sm_120a`), Hydra3 v7.1 sustains **296.8k RL
  decisions/s end-to-end** in MXFP8 (**1.17M rollout**, **397.3k learner**,
  **7.08x** the retired PyTorch stack) and **209.6k BC decisions/s** at
  `depth=8`, with 16,384-hanchan paired eval matching or beating BF16 and
  PyTorch. Record: `mahcu/bench/rtx-5070-cuda.json`.
- MahCu reaches **2.05B–3.79B rules decisions/s**, **159.6M observe/s**,
  **606 GB/s** packet writes, and **382M lookahead/s** on the same card,
  matching the CPU rule core bit for bit. Details:
  [`mahcu/README.md`](mahcu/README.md).
- Engine and kernel changes are gated by `pixi run test` (**238** parallel
  GoogleTest/CTest cases: 107 CPU including **42** `*_zero_spill` `STACK: 0`
  checks across `sm_120` and `sm_90a`, plus 131 GPU), `pixi run sanitizer-full`,
  `pixi run lint-all`, `mahcu_cuda_parity`, and `tests/engine_parity.py`.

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
