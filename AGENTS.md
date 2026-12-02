# Agent notes

Working agreements for this repository. They apply to every contributor and to
automated agents alike.

## Documentation hygiene

- **Do not create new Markdown files.** No scratch notes, research dumps, design
  memos, changelogs, wave logs or subfolder READMEs. When a fact changes, edit
  the section that already owns it.
- **Do not grow the existing Markdown files.** `README.md`, `mahcu/README.md`
  and this file stay short and scannable. Replace stale text instead of
  appending, and keep measurements in `mahcu/bench/*.json` or `benchmarks/`.
- Keep profiling output, temporary scripts and scratch work outside the
  repository, under `~/tmp`.

## Quick start

```sh
pixi run build                      # Hydra3: Python, Rust, Pixi
pixi run test
pixi run typecheck && pixi run lint

cmake -S mahcu --preset default     # MahCu: C++23, CUDA, CMake + Ninja
cmake --build build/default -j
./build/default/mahcu_selftest mahcu/assets
```

## Verification gates

Run the narrowest gate that covers the change, then the full set before
handing work back.

```sh
pixi run test
pixi run typecheck
pixi run lint

./build/default/cuda/mahcu_cuda_parity mahcu/assets
cmake --build build/default --target cppcheck
clang-tidy -p build/default mahcu/src/engine.cpp mahcu/src/tables.cpp
/opt/cuda/bin/compute-sanitizer --tool memcheck ./build/default/cuda/mahcu_cuda_parity mahcu/assets
```

## Engineering invariants

- MahJax `red_4p` behaviour is the reference. Rule, observation and token
  changes must keep `mahcu_cuda_parity`, `mahcu/tests/parity_*.py` and
  `tests/engine_parity.py` passing; a deliberate engine change re-records the
  pinned trace instead of editing the expectations.
- Builds are warning-free: `-Werror` for host and CUDA code, zero `cppcheck`
  findings, zero user-visible `clang-tidy` diagnostics.
- Hot kernels stay spill-free: `self_play_hot`, `observe`, `packet`,
  `lookahead`, `fast_yaku`, `fast_init_reset` and `fast_round_reset` keep
  `STACK: 0` in `cuobjdump --dump-resource-usage`. Record register and
  occupancy changes in `mahcu/bench/rtx-5070-cuda.json`.
- A hand never holds a negative tile count. Illegal actions are applied and
  then penalised, so every count, table probe and SWAR field stays in range.
