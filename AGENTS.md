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
cmake --preset default
cmake --build build/hydra3 -j
cmake --build build/hydra3 --target test-fast
```

## Verification gates

Run the narrowest gate that covers the change, then the full set before
handing work back.

```sh
cmake --build build/hydra3 --target test-fast
cmake --build build/hydra3 --target hydra3_cppcheck
cmake --build build/hydra3 --target hydra3_clang_tidy
cmake --build build/hydra3 --target cppcheck
pixi run engine-parity
/opt/cuda/bin/compute-sanitizer --tool memcheck ./build/hydra3/mahcu/cuda/mahcu_cuda_parity mahcu/assets
```

## Engineering invariants

- MahJax `red_4p` behaviour is the reference. Rule, observation and token
  changes must keep `mahcu_cuda_parity`, `mahcu/tests/parity_*.py` and
  `tests/engine_parity.py` passing; a deliberate engine change re-records the
  pinned trace instead of editing the expectations.
- Builds are warning-free: `-Werror` for host and CUDA code, zero `cppcheck`
  findings, zero `.clang-tidy` diagnostics, and every `hydra3_cpp/` source or
  header stays at or below 900 lines (`hydra3_code_hygiene`).
- Hot kernels stay spill-free: all hot MahCu and `hydra3_nn` kernels keep
  `STACK: 0` in `cuobjdump --dump-resource-usage` (`*_zero_spill` CTests).
  Record register and occupancy changes in `mahcu/bench/rtx-5070-cuda.json`.
- A hand never holds a negative tile count. Illegal actions are applied and
  then penalised, so every count, table probe and SWAR field stays in range.
