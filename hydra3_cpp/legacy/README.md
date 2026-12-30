# hydra3_cpp legacy quarantine

This directory contains frozen v7.0/v7.1/v8-proto C++/CUDA sources, tests, and headers
that are kept for parity and compatibility but are no longer part of the active v7.2/v8
kernel surface. Active translation units must not `#include` paths under `legacy/`.

## Layout

- `legacy/cuda/v70/`, `legacy/cuda/v71/`, `legacy/cuda/v8_proto/` — legacy CUDA kernels.
- `legacy/cuda/detail/` — legacy-only device helpers, restored as single headers (no `.inc`
  chops or `*_parts/` directories).
- `legacy/include/hydra3/` — legacy-only, zero-active-caller headers (v7.0 league/G4
  headers and v7.1 zero-caller/shims), reachable through the `legacy/include` include
  directory. Headers with active callers remain in `include/hydra3/`.
- `legacy/src/` — legacy host sources (v7.1 BC/PPO/league/evaluator implementations).
- `legacy/tests/` — frozen parity/gradcheck/GTests compiled by the existing CTest targets.

## Quarantined CMake targets and link boundaries

- `hydra3_shared_kernels` (in `cmake/V8Kernels.cmake`) — active `cuda/shared/v8_*.cu`
  kernels. `hydra3_v72_kernels` links this target directly and does not link
  `hydra3_v8_kernels` / `legacy/cuda/v8_proto/`.
- `hydra3_v8_kernels` — legacy v8 prototype kernels only; it links
  `hydra3_shared_kernels` so existing v8 tests and `hydra3_nn` consumers keep resolving
  the shared kernels.
- `hydra3_legacy_v71_bc_parse` (in `cmake/HostLibs.cmake`) — isolates
  `legacy/src/v71_bc_parse.cpp` from the active `hydra3_host` library. The legacy BC CLI
  path (`hydra3`) and `hydra3_gtest_v71_host` link it explicitly.
- `hydra3_legacy_ppo_telemetry` (in `cmake/HostLibs.cmake`) — isolates
  `legacy/src/ppo_telemetry_json.cpp` from `hydra3_host`; linked by `hydra3`,
  `hydra3_v71_rl_host`, and `hydra3_gtest_v71_host`.
- `hydra3_nn` still compiles legacy v7.0/v7.1/v8-proto kernels required by the legacy
  targets, including the G4 fallback `legacy/cuda/v70/g4/mxfp8_gemm_sm120a_g4.cu`.

## Legacy-only headers moved in Phase 11C

- `include/hydra3/kernels/g4/*` → `legacy/include/hydra3/kernels/g4/*`
- `include/hydra3/kernels/nvfp4_opp.cuh` → `legacy/include/hydra3/kernels/nvfp4_opp.cuh`
- `include/hydra3/league.hpp` → `legacy/include/hydra3/league.hpp`
- zero-active-caller v7.1 headers (`vrpo_trainer.hpp`, `g4_opt.cuh`, `h100_ffn_evt.cuh`,
  `h100_opt.cuh`, `mxfp8_sm120a.cuh`, `arch/h100_phase5.cuh`) → mirrored under
  `legacy/include/hydra3/v71/`
- retained active headers with active callers: `include/hydra3/trainer.hpp` (+
  semantic subheaders `trainer_config.hpp`, `trainer_workspace.hpp`, `policy_trainer.hpp`,
  `graphed_minibatch_trainer.hpp`), `include/hydra3/v71/rl.hpp` (semantic headers
  `v71/rl_{archive,grp_markov,kernels,rollout,pfsp,eval,ppo}.hpp`),
  `include/hydra3/kernels/g4/{mxfp8_gemm_g4.cuh,trainer_bwd_g4.hpp}`,
  `include/hydra3/v71/{rl_state.hpp,arch/sm120a_mxfp8.cuh}`
- `cuda/detail/` legacy-only helpers (including restored `token_pack.cuh`, `v7_common.cuh`,
  `v8_mxfp8_sm120a_common.cuh`, `v8_swar_48b_common.cuh`) → `legacy/cuda/detail/`
- `cuda/g4/mxfp8_gemm_sm120a_g4.cu` → `legacy/cuda/v70/g4/`
- `tests/test_gradcheck_v71.cu` → `legacy/tests/`
- `src/ppo_{exploiters,exploiters_psro,league_pfsp,league_pfsp_io,telemetry_json}.cpp` →
  `legacy/src/`
