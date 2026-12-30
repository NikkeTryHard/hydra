#pragma once
// Standalone C++23 multi-threaded batched FP64 Stage-1 Sequential Halving & Final
// Anti-Gridlock (`god_eq` / `mp_pikl` / `margin_gate` / `ggse`) action selector for Hydra3 v8.
// Matches `search_v8_tpu.py`, `safe_adapt_mp_pikl.py`, and `grpd_sysrs_margin.py` to <= 1e-12
// with zero per-root heap allocations and bit-for-bit 1T == MT determinism.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <thread>
#include <vector>

// clang-format off
#include "v8_search_select_batch/search_select_types.hpp"
#include "v8_search_select_batch/search_select_core.hpp"
#include "v8_search_select_batch/search_select_halving.hpp"
#include "v8_search_select_batch/search_select_entrypoints.hpp"
// clang-format on
