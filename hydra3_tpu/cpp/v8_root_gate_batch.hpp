#pragma once
// Standalone C++23 batched root AgariOrder.CERTIFIED + twin/red5 collapse + threat/zero-risk
// gating + safe-shortlist injection + hard-root metadata extraction (Wave-148H).
// Bit-exact / <= 1e-6 C++ twin of hydra3_v8/_runtime.py + search_v8_tpu.py::_gate_cohort_hard_roots
// with single-pass deterministic multi-threading and zero wasted work on non-hard turns.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

// clang-format off
#include "v8_root_gate_batch/root_gate_types.hpp"
#include "v8_root_gate_batch/root_gate_rows.hpp"
#include "v8_root_gate_batch/build_shortlist_row.hpp"
#include "v8_root_gate_batch/gate_and_build_shortlists.hpp"
// clang-format on
