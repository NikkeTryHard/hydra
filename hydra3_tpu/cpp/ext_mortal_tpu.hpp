#pragma once
// Pure-CPU C++20/23 Mortal v4 (`0308`) observation encoder (1,012x34 + 46-action legal mask),
// Pass-4A pruned SWAR Shanten-Path (SP) table calculator, quick-eval bypass, rule_based_agari_guard,
// and Pass-1 / Step-2 Riichi / Pass-2 kan_select decoder operating directly on mahcu::State.
// Bit-parity reference: hydra3_cpp/cuda/ext/mortal_v4_{common.cuh,obs.cu,sp.cu,engine.cu}.

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(__SSSE3__) || defined(__SSE4_1__) || defined(__AVX2__)
#include <immintrin.h>
#define HYDRA3_MORTAL_SIMD_X86 1
#else
#define HYDRA3_MORTAL_SIMD_X86 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#define HYDRA3_MORTAL_ALWAYS_INLINE __attribute__((always_inline)) inline
#else
#define HYDRA3_MORTAL_ALWAYS_INLINE inline
#endif

#include "mahcu/action.hpp"
#include "mahcu/common.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/river.hpp"
#include "mahcu/state.hpp"
#include "mahcu/swar_hand.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/token_wire_v71.hpp"
#include "mahcu/yaku.hpp"

// clang-format off
#include "ext_mortal_tpu/constants.hpp"
#include "ext_mortal_tpu/obs_constants.hpp"
#include "ext_mortal_tpu/luts.hpp"
#include "ext_mortal_tpu/shanten_simd_x86_dp.hpp"
#include "ext_mortal_tpu/shanten_simd_x86_combine.hpp"
#include "ext_mortal_tpu/shanten_scalar_fallback.hpp"
#include "ext_mortal_tpu/shanten_core.hpp"
#include "ext_mortal_tpu/extract_state.hpp"
#include "ext_mortal_tpu/extract_state_tables.hpp"
#include "ext_mortal_tpu/obs_writer.hpp"
#include "ext_mortal_tpu/sp_yaku.hpp"
#include "ext_mortal_tpu/thread_cache.hpp"
#include "ext_mortal_tpu/sp_core.hpp"
#include "ext_mortal_tpu/sp_draw_miss_shanten0.hpp"
#include "ext_mortal_tpu/sp_draw_miss.hpp"
#include "ext_mortal_tpu/sp_discard_miss.hpp"
#include "ext_mortal_tpu/sp_eval.hpp"
#include "ext_mortal_tpu/mortal_encode.hpp"
#include "ext_mortal_tpu/mortal_entry.hpp"
#include "ext_mortal_tpu/mortal_sh3.hpp"
#include "ext_mortal_tpu/mortal_decode.hpp"
#include "ext_mortal_tpu/batch_encoder.hpp"
// clang-format on
