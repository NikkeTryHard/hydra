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

RTX 5070 (sm_120, CUDA 13.5), three-repeat medians, three or five samples per
row. Full record and commands: `mahcu/bench/rtx-5070-cuda.json`.

| Workload | Shape | Throughput |
| --- | --- | --- |
| Rules | 524,288 games x 16 decisions | **3.21B** median / 3.47B peak dec/s (85.7-87.5% SM SOL) |
| Rules | 524,288 games x 1,024 decisions | **2.06B** dec/s (260 ms per wave) |
| Rules | 1,048,576 games x 16 decisions | **3.23B** median / 3.31B peak dec/s |
| Observe | 8,192 / 32,768 / 131,072 games | **82.1M / 158.8M / 162.2M** dec/s (174.8 us at 32,768) |
| Packet | 8,192 / 32,768 / 65,536 games | **42.4M / 51.9M** dec/s, **606 GB/s** written |
| Observe + packet | 8,192 / 32,768 games | **35.8M / 43.2M** dec/s |
| Lookahead | 8,192 / 262,144 / 524,288 games | **368.4M / 371.3M / 369.6M** dec/s (833.7 us at 262,144) |

Hot rules, observe, packet and lookahead kernels use 48, 48, 48 and 96
registers with zero compiler stack spills; packet writes at 100% store
coalescing.

Against the vendored MahJax `red_4p` engine on the same card, rules are
**73.8x** faster at 1,024 lanes and **328x** faster at 8,192 lanes; observe is
**40.0x** and **161x**; packet is **72.4x** at 8,192 lanes. These are
throughput ratios of different harnesses, not identical per-step work.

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
