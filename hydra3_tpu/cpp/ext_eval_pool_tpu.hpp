#pragma once
// Native multi-threaded C++23 External Evaluation Pool for TPU v6e-1 (ADR-V72-054).
// Supports all 4 canonical opponents (`mortal0308`, `epsilon760`, `v71`, `v72`) against Hero v7.2
// with strictly disjoint 2-cohort ping/pong slabs, 4 KiB-aligned zero-copy NumPy views,
// deterministic continuous-refill duplicate-deal quads, 20-ch Tier-0++ AIVAT, and exact 31-slot
// 1v3/3v1 combat + Deep Report #6 §18.5 Avoid4 telemetry (slots 0..14 match `v72_eval.cu`).

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include "ext_epsilon_tpu.hpp"
#include "ext_mortal_tpu.hpp"
#include "ext_v71_tpu.hpp"
#include "mahcu/aivat.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu_tpu_belief_search/riichi_snap_slot.hpp"
#include "mahcu_tpu_pool.hpp"

// clang-format off
#include "ext_eval_pool_tpu/constants.hpp"
#include "ext_eval_pool_tpu/pool_detail_util.hpp"
#include "ext_eval_pool_tpu/pool_detail_combat.hpp"
#include "ext_eval_pool_tpu/pool_detail_encode.hpp"
#include "ext_eval_pool_tpu/pool_detail_work.hpp"
#include "ext_eval_pool_tpu/eps_layouts.hpp"
#include "ext_eval_pool_tpu/eps_2d_pack.hpp"
#include "ext_eval_pool_tpu/ext_cohort.hpp"
#include "ext_eval_pool_tpu/eval_pool_class.hpp"
#include "ext_eval_pool_tpu/parity_helper.hpp"
// clang-format on
