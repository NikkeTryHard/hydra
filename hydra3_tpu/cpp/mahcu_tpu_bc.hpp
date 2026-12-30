#pragma once
// CPU-maxxed, GIL-free, 3-slot double-buffered Human-BC prefetcher for Hydra3 TPU v6e-1.
// Bridges Rust `libhydra3_bc.a` (`H3BcV72RawDecision`) through `v72_bc_raw_to_mahcu_state`
// into the exact `-O3 -march=native` pure-CPU wire encoders in `mahcu_tpu_wire.hpp`,
// guaranteeing 100.0% bit-exact train-vs-RL-vs-Eval wire parity and zero-copy 4 KiB-aligned
// NumPy slabs for async `jax.device_put`.

#ifdef HYDRA3_HAS_BC_RUST
// clang-format off
#include "mahcu_tpu_bc/common.hpp"
#include "mahcu_tpu_bc/types.hpp"
#include "mahcu_tpu_bc/corpus_manifest.hpp"
#include "mahcu_tpu_bc/prefetcher_decl.hpp"
#include "mahcu_tpu_bc/prefetcher_slots.hpp"
#include "mahcu_tpu_bc/prefetcher_stream.hpp"
#include "mahcu_tpu_bc/prefetcher_encode.hpp"
#include "mahcu_tpu_bc/prefetcher_pad.hpp"
#include "mahcu_tpu_bc/prefetcher_produce.hpp"
// clang-format on
#endif  // HYDRA3_HAS_BC_RUST
