#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "fast_state.hpp"
#include "hydra3/ext/epsilon_prism_gpu.hpp"
#include "hydra3/ext/mortal_v4_gpu.hpp"
#include "hydra3/io_safetensors.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/model.hpp"
#include "hydra3/v72/v72_eval.hpp"
#include "hydra3/v72/v72_gpu_target.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_rl.hpp"
#include "hydra3/v72/v72_rng.hpp"
#include "hydra3/v72/v72_search_r34.hpp"
#include "mahcu/aivat.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/packet_v73.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/token_wire.hpp"
#include "mahcu/wall.hpp"

namespace hydra3::v72::eval_detail {

inline constexpr std::uint32_t kExplicitDepth = 1U << 0U;
inline constexpr std::uint32_t kExplicitTau = 1U << 1U;
inline constexpr std::uint32_t kExplicitOorasuTau = 1U << 2U;
inline constexpr std::uint32_t kExplicitSpartaGuard = 1U << 3U;
inline constexpr std::uint32_t kExplicitSpartaZ = 1U << 4U;
inline constexpr std::uint32_t kExplicitScreenWorlds = 1U << 5U;
inline constexpr std::uint32_t kExplicitConfirmWorlds = 1U << 6U;
inline constexpr std::uint32_t kExplicitPolicyPortfolio = 1U << 7U;

extern thread_local std::uint32_t g_cli_explicit_search_flags;

std::uint32_t swap_cli_explicit_search_flags(std::uint32_t mask) noexcept;

void launch_v72_eval_apply_agari_cert_0ply(
    const std::uint16_t* tok72_compact,
    const std::int8_t* desc_compact,
    const std::uint32_t* offsets,
    const std::uint8_t* lc,
    float* logits_io,
    int active_n,
    cudaStream_t stream
);
}  // namespace hydra3::v72::eval_detail

namespace hydra3::v72 {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;

inline constexpr U32 kFullMask = 0xFFFFFFFFU;
inline constexpr int kMaxActV71 = 125;

// Canonical per-slot RNG key (Audit E-01): binds each game to (base_seed, quad_1based,
// hero_seat, direction) so temp > 0 stochastic evals are strictly invariant to wave size,
// continuous refill scheduling, and active-lane compaction.
inline U64 eval_slot_rng_key(
    U64 base_seed,
    int quad_1based,
    int hero_seat,
    bool swap_seats
) noexcept {
    const U64 tag = (static_cast<U64>(static_cast<U32>(quad_1based)) << 3U) |
        (static_cast<U64>(hero_seat & 3) << 1U) | (swap_seats ? 1ULL : 0ULL);
    return mahcu::mix_u64(base_seed ^ mahcu::mix_u64(tag ^ 0xA511E9B372E01ULL));
}

enum EvalCombatSlot : int {
    kCombatKyokus = 0,
    kCombatWins = 1,
    kCombatTsumos = 2,
    kCombatDealins = 3,
    kCombatRiichis = 4,
    kCombatCalls = 5,
    kCombatDamaWins = 6,
    kCombatWinPtsSum = 7,
    kCombatDealinPtsSum = 8,
    kCombatOorasu4thWins = 9,
    kCombatCertBottomWins = 10,
    kCombatS1_2nd = 11,
    kCombatS1_2ndTo4th = 12,
    kCombatS4_4th = 13,
    kCombatS4_4thEscape = 14,
    kEvalCombatSlots = 15,
};

constexpr std::uint16_t kHfSeenS1 = 0x0010U;
constexpr std::uint16_t kHfSeenS4 = 0x1000U;

inline void ck(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

struct EvalAgariCert0PlyArgs {
    const std::uint16_t* tok72_compact = nullptr;  // [B, 39, 128] BF16 bit patterns
    const std::int8_t* desc_compact = nullptr;  // [TC, 16]
    const U32* offsets = nullptr;  // [B]
    const std::uint8_t* lc = nullptr;  // [B]
    float* logits_io = nullptr;  // [TC]
    int active_n = 0;
};

struct EvalCompactActiveArgs {
    const std::uint8_t* cand_lane_mask = nullptr;
    const std::uint8_t* opp_lane_mask = nullptr;
    int* cand_active_lanes = nullptr;
    U32* d_cand_active_cnt = nullptr;
    int* opp_active_lanes = nullptr;
    U32* d_opp_active_cnt = nullptr;
    int games = 0;
    int fuse_mirror = 0;  // 1 => merge cand+opp active lanes into cand_active_lanes (opp_cnt=0)
};

struct EvalCompactArgs {
    const std::int8_t* dense_desc = nullptr;
    std::int8_t* compact_desc = nullptr;
    const std::uint16_t* dense_cand_feat = nullptr;  // optional [B, kMaxActV71, 16] (wire v7)
    std::uint16_t* compact_cand_feat = nullptr;  // optional [cap_cands, 16] (wire v7)
    uint4* slot_masks = nullptr;
    U32* offsets_out = nullptr;
    std::uint8_t* lc_out = nullptr;
    std::uint8_t* lc_full_out = nullptr;
    const int* active_lanes = nullptr;
    const U32* d_active_count = nullptr;
    U32* d_total_cands = nullptr;
    int games = 0;
    int pad_slots = 0;
    U32 cap_cands = 0U;
};

struct EvalGatherTokArgs {
    const int* active_lanes = nullptr;
    int active_n = 0;
    int padded_n = 0;
    const std::uint16_t* tok71_bf16 = nullptr;
    float* tok71_f32_compact = nullptr;
    const std::uint16_t* tok72_bf16 = nullptr;
    std::uint16_t* tok72_compact = nullptr;
    const std::uint16_t* tok_ext_bf16 = nullptr;
    std::uint16_t* tok_ext_compact = nullptr;
    const U32* events_u32 = nullptr;
    U32* events_compact = nullptr;
    const std::int32_t* event_lens = nullptr;
    std::int32_t* event_lens_compact = nullptr;
    const U64* lane_rng_keys = nullptr;
    const mahcu::u32* fast_hot = nullptr;
    U64* slot_rng_keys_compact = nullptr;
    U32* slot_rng_steps_compact = nullptr;
    int max_events = kV72MaxEvents;
};

struct alignas(16) EvalCompletedRecord {
    int lane = 0;
    std::int32_t final_score = 0;
    std::uint8_t final_rank = 0U;
    std::uint8_t pad[3] = {0U, 0U, 0U};
    float aivat_accum[mahcu::kAivatChannels] = {};
};

struct EvalRefillArgs {
    const int* refill_lanes = nullptr;
    const U64* refill_seeds = nullptr;
    const U64* refill_rng_keys = nullptr;
    const std::uint8_t* refill_swap = nullptr;
    int n_refill = 0;
    U64* lane_seeds = nullptr;
    U64* lane_rng_keys = nullptr;
    std::uint8_t* lane_swap = nullptr;
    std::uint8_t* latched_done = nullptr;
    std::uint16_t* lane_hanchan_flags = nullptr;
    int* cold_queue = nullptr;
    U32* cold_count = nullptr;
    mahcu::AivatLaneState* aivat_states = nullptr;
};

struct EvalMergeLatchArgs {
    const mahcu::LaneRolloutMeta* meta = nullptr;
    const mahcu::u32* hot = nullptr;
    const std::uint8_t* lane_swap = nullptr;
    std::int32_t* cand_act = nullptr;
    std::int32_t* opp_act = nullptr;
    std::int32_t* merged_act = nullptr;
    std::uint8_t* latched_done = nullptr;
    std::uint8_t* final_rank = nullptr;
    std::int32_t* final_score = nullptr;
    U32* d_done_count = nullptr;
    const std::int32_t* event_lens = nullptr;
    U32* d_max_evlen = nullptr;
    std::uint8_t* cand_lane_mask = nullptr;
    std::uint8_t* opp_lane_mask = nullptr;
    std::uint8_t* lc_full_out = nullptr;
    const mahcu::AivatLaneState* aivat_states = nullptr;
    EvalCompletedRecord* done_records = nullptr;
    U32* d_pending_done_cnt = nullptr;
    uint2* pre_flags_out = nullptr;
    int games = 0;
    int swap_seats = 0;  // 0 => 1v3 (cand at g&3); 1 => 3v1 (opp at g&3, cand at other 3)
};

struct EvalCombatArgs {
    const mahcu::LaneRolloutMeta* pre_meta = nullptr;
    const uint2* pre_flags = nullptr;
    const std::int32_t* merged_act = nullptr;
    const std::uint8_t* latched_done = nullptr;
    const std::uint8_t* lane_swap = nullptr;
    const mahcu::u32* post_hot = nullptr;
    const mahcu::fast::ColdMeta* post_cold = nullptr;
    std::uint16_t* lane_hanchan_flags = nullptr;
    unsigned long long* combat_out = nullptr;
    int active_games = 0;
    int swap_seats = 0;
};

inline int bucket_hydra_batch_hopper(int n) noexcept {
    static constexpr int kB[] = {32, 64, 128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096};
    for (const int v : kB) {
        if (n <= v) {
            return v;
        }
    }
    return ((n + 31) / 32) * 32;
}

inline int bucket_hydra_evlen_hopper(int ev, int max_ev = kV72MaxEvents) noexcept {
    static constexpr int kE[] = {8, 16, 32, 48, 72, 96};
    for (const int v : kE) {
        if (v > max_ev) {
            break;
        }
        if (ev <= v) {
            return v;
        }
    }
    return max_ev;
}

inline int bucket_hydra_tc_hopper(int tc, int max_cands) noexcept {
    static constexpr int kTc[] = {
        256,
        512,
        768,
        1024,
        1536,
        2048,
        3072,
        4096,
        6144,
        8192,
        12288,
        16384,
        24576,
        32768,
        49152,
        65536,
        98304,
        131072
    };
    for (const int v : kTc) {
        if (tc <= v) {
            return std::min(v, max_cands);
        }
    }
    return std::min(((tc + 63) / 64) * 64, max_cands);
}

struct EvalInferSide {
    const std::uint8_t* lane_mask = nullptr;
    const int* active_lanes = nullptr;
    const std::int8_t* desc_compact = nullptr;
    const std::uint16_t* cand_feat_compact = nullptr;
    const U32* offsets = nullptr;
    const std::uint8_t* lc = nullptr;
    int active_n = 0;
    int tc = 0;
    int active_evlen = 1;
    float inv_t = 0.0F;
    U64 rng_step = 0ULL;
    U64 rng_seed = 0ULL;
    U32 rng_stream_id = 0U;
    float* v71_logits_buf = nullptr;
    std::int32_t* out_actions = nullptr;
    std::int32_t* out_actions_mirror = nullptr;
    const mahcu::u32* fast_hot = nullptr;
    bool apply_agari_cert_0ply = false;
};

__device__ __forceinline__ int eval_rank_of_meta(
    const mahcu::LaneRolloutMeta& m,
    int target
) noexcept {
    const int st = m.scores[target];
    const int wt = static_cast<int>(m.init_wind[target]);
    int rk = 0;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if (q != target &&
            (m.scores[q] > st || (m.scores[q] == st && static_cast<int>(m.init_wind[q]) < wt))) {
            ++rk;
        }
    }
    return rk;
}

__device__ __forceinline__ int eval_rank_of_cold(
    const mahcu::fast::ColdMeta& cm,
    int target
) noexcept {
    const int st = cm.score[target];
    const int wt = static_cast<int>(cm.init_wind[target]);
    int rk = 0;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if (q != target &&
            (cm.score[q] > st || (cm.score[q] == st && static_cast<int>(cm.init_wind[q]) < wt))) {
            ++rk;
        }
    }
    return rk;
}

__global__ void __launch_bounds__(128, 6) v72_eval_apply_agari_cert_0ply_kernel(
    EvalAgariCert0PlyArgs a
);
__global__ void __launch_bounds__(256, 1) v72_eval_compact_active_lanes_kernel(
    EvalCompactActiveArgs a
);
__global__ void __launch_bounds__(128, 6) v72_eval_count_desc_kernel(EvalCompactArgs a);
__global__ void __launch_bounds__(256, 1) v72_eval_scan_offsets_kernel(EvalCompactArgs a);
__global__ void __launch_bounds__(128, 6) v72_eval_compact_desc_kernel(EvalCompactArgs a);
__global__ void __launch_bounds__(256, 4) v72_eval_gather_hydra_tok_kernel(EvalGatherTokArgs a);
__global__ void __launch_bounds__(256, 4) v72_eval_scatter_actions_kernel(
    const int* active_lanes,
    const std::int32_t* compact_act,
    std::int32_t* full_act,
    std::int32_t* full_act_mirror,
    int active_n
);
__global__ void __launch_bounds__(256, 4) v72_eval_prepare_refill_kernel(EvalRefillArgs a);
__global__ void __launch_bounds__(256, 4) v72_eval_merge_actions_kernel(EvalMergeLatchArgs a);
__global__ void __launch_bounds__(256, 4) v72_eval_latch_outcomes_kernel(EvalMergeLatchArgs a);
__global__ void __launch_bounds__(256, 4) v72_eval_record_combat_kernel(EvalCombatArgs a);

void apply_v72_safetensors_meta(const std::string& ckpt, V72ModelConfig& cfg);
void validate_eval_config(const V72EvalConfig& cfg);
V72SearchR34Config resolve_eval_search_cfg(
    const V72EvalConfig& cfg,
    bool privq_fact_a_detected
) noexcept;
EvalCombatCounts sum_combat_counts(const EvalCombatCounts& a, const EvalCombatCounts& b) noexcept;
EvalCombatCounts extract_combat_counts(const unsigned long long* raw) noexcept;
void copy_block_to_summary(const EvalMetricsBlock& b, V72EvalSummary& s);
void write_eval_json(
    const std::string& path,
    const V72EvalConfig& cfg,
    const V72EvalSummary& s,
    const V72SearchR34Config& resolved_scfg,
    const EvalCombatCounts& cc_1v3,
    const EvalCombatCounts& cc_3v1,
    const EvalCombatCounts& cc_all,
    int eff_batch_games,
    bool fused_v72_mirror
);

}  // namespace hydra3::v72
