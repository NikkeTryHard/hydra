# Agent notes

Working agreements for this repository. They apply to every contributor and to
automated agents alike.

## Documentation hygiene

- **Do not commit random Markdown files.** Keep scratch notes, research dumps,
  changelogs, and wave logs out of git (when a repo fact changes, edit the
  section that already owns it). Creating Markdown files for logging and
  decision records (under `~/tmp` or untracked) is fine.
- **Do not grow the existing Markdown files.** `README.md`, `mahcu/README.md`
  and this file stay short and scannable. Replace stale text instead of
  appending, and keep measurements in `mahcu/bench/*.json` or `benchmarks/`.
- Keep profiling output, temporary scripts and scratch work outside the
  repository, under `~/tmp`.

## Quick start

```sh
cmake --preset default
cmake --build build/hydra3 -j
cmake --build build/hydra3 --target test-fast
```

## Verification gates

Run the narrowest gate that covers the change, then the full set before
handing work back. Prefer the `pixi` tasks / `scripts/` CUDA MPS parallel
runners (`scripts/_mps.py`, `run_test_fast.py`, `run_gpu_sanitizers.py`,
`run_check_all.py`) over serial `ctest` or bare `compute-sanitizer` — they
saturate the GPU concurrently instead of crawling at ~50 W.

```sh
pixi run test            # parallel CTests + GPU GTests under CUDA MPS
pixi run lint-cpp        # hydra3_cppcheck, hydra3_clang_tidy, cppcheck
pixi run engine-parity
pixi run sanitizer       # parallel compute-sanitizer (memcheck/racecheck) under CUDA MPS
pixi run sanitizer-full  # adds forced-G4 sanitizer passes
pixi run check-all       # static analysis || test-fast, then MPS sanitizers
pixi run asan            # ASan CPU suite (includes hydra3_gtest_v71_host)
```

## Engineering invariants

- MahJax `red_4p` behaviour is the reference. Rule, observation and token
  changes must keep `mahcu_cuda_parity`, `mahcu/tests/parity_*.py` and
  `tests/engine_parity.py` passing; a deliberate engine change re-records the
  pinned trace instead of editing the expectations.
- Builds are warning-free: `-Werror` for host and CUDA code, zero `cppcheck`
  findings, and zero `.clang-tidy` diagnostics.
- Aim for `hydra3_cpp/` files around `<= 600` lines (advisory recommendation
  only — split naturally instead of code-golfing); new/edited kernel launches
  take `<= 10` params via named structs (`hydra3_code_hygiene`).
- Centralized FP8 scale and metric slot enums live in
  `hydra3_cpp/include/hydra3/slot_layout.hpp`.
- Hot kernels stay spill-free: all hot MahCu and `hydra3_nn` kernels keep
  `STACK: 0` in `cuobjdump --dump-resource-usage` (`*_zero_spill` CTests).
  Record register and occupancy changes in `mahcu/bench/rtx-5070-cuda.json`.
- Per-GPU kernel isolation: never overwrite tuned kernels for one GPU
  architecture, variant, or hardware setup (RTX 5070, RTX PRO 6000 G4, H100
  `sm_90a`, etc.) when optimizing another; place target-specific kernels and
  dispatch in separate isolated paths (`*_g4`, `*_h100`, etc.) gated by a
  numerical parity test, `*_zero_spill`, and `test-sanitizer`.
- Legacy narrow 128-wide (`mxfp8_k128*`, `mxfp8_add_ln`, `mxfp8_k384*`) and
  `plain` scorer paths are frozen (regression-only).
- A hand never holds a negative tile count. Illegal actions are applied and
  then penalised, so every count, table probe and SWAR field stays in range.
- ClearML scalar charts: keep scalars with different units or orders of
  magnitude on separate chart titles (never plot large values like throughput,
  steps, VRAM, or power on the same chart as small values like CE, KL, Brier,
  entropy, or LR, which flattens y-axis auto-scaling).
