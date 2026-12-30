#pragma once
// Persistent dynamic work-stealing C++23 MahCu TPU host pool (Architecture 1B).
// Features:
//   - Independent splitmix64 per-game seeds (Commit-A wall correlation fix) +
//     crn_round_wall_key=true + fused_riichi=true.
//   - Cross-kyoku CRN fork cloning (Commit-E P0.1: identical pair_seed_base per pair).
//   - 2-cohort ping-pong slabs (page-aligned, compact 8,909 B/game Arch-1B layout,
//     static max_TC = 16 * B_cohort with zero silent truncation).
//   - Dynamic work-stealing across persistent adaptive spin-then-park atomic generation workers.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif
#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif

// clang-format off
#include "h3grp2_mlp.hpp"
#include "mahcu/aivat.hpp"
#include "mahcu/swar_hand.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu_tpu_wire.hpp"
#include "mahcu_tpu_wire_packed.hpp"
#include "mahcu_tpu_pool/core_seed.hpp"
#include "mahcu_tpu_pool/vr2_core_util.hpp"
#include "mahcu_tpu_pool/vr2_aivat_channels.hpp"
#include "mahcu_tpu_pool/vr2_aivat_helpers.hpp"
#include "mahcu_tpu_pool/vr2_shanten_imp.hpp"
#include "mahcu_tpu_pool/aivat_observer_state.hpp"
#include "mahcu_tpu_pool/aivat_observer_prepare.hpp"
#include "mahcu_tpu_pool/aivat_observer_draw_utility.hpp"
#include "mahcu_tpu_pool/aivat_observer_win_scoring.hpp"
#include "mahcu_tpu_pool/aivat_observer_post_step.hpp"
#include "mahcu_tpu_pool/vr2_misc.hpp"
#include "mahcu_tpu_pool/pool_common.hpp"
#include "mahcu_tpu_pool/flat_layouts.hpp"
#include "mahcu_tpu_pool/step_buffers.hpp"
#include "mahcu_tpu_pool/cohort_buffers.hpp"
#include "tpu_work_pool.hpp"
#include "mahcu_tpu_pool/pool_class.hpp"
#include "mahcu_tpu_pool/pack_flat_payload_impl.hpp"
#include "mahcu_tpu_pool/pack_flat4_payload_impl.hpp"
#include "mahcu_tpu_pool/tv_host_ring_bridge.hpp"
// clang-format on
