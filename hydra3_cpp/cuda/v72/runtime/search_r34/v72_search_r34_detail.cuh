#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/v72/agari_order_certified.hpp"
#include "hydra3/v72/v72_search_r34.hpp"
#include "mahcu/action.hpp"
#include "mahcu/mask.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/packet_v72.hpp"
#include "mahcu/rules.hpp"
#include "mahcu/shanten.hpp"
#include "mahcu/token_wire_v71.hpp"
#include "mahcu/yaku.hpp"

namespace hydra3::v72 {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;

inline constexpr U32 kFullMask = 0xFFFFFFFFU;
inline constexpr int kMaxAct = 125;

// model_cfg_has_fact_a_r34
template <typename T>
inline bool model_cfg_has_fact_a_r34(const T* p) noexcept {
    if constexpr (requires { p->cfg.privq_factorization_a; }) {
        return p != nullptr && p->cfg.privq_factorization_a;
    } else {
        (void)p;
        return false;
    }
}

// ck
inline void ck(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

// rank_util_hd
__device__ __host__ __forceinline__ float rank_util_hd(int rank, float uma_lambda) noexcept {
    if (rank == 0) {
        return 1.0F;
    }
    if (rank == 1) {
        return 0.5F;
    }
    if (rank == 2) {
        return 0.0F;
    }
    return -(uma_lambda / 6.0F);
}

// rank_util_payoff
__device__ __host__ __forceinline__ float rank_util_payoff(int rank, V72PayoffVec pv) noexcept {
    if (rank <= 0) {
        return pv.u[0];
    }
    if (rank == 1) {
        return pv.u[1];
    }
    if (rank == 2) {
        return pv.u[2];
    }
    return pv.u[3];
}

// Scores4
struct Scores4 {
    std::int32_t s0 = 0;
    std::int32_t s1 = 0;
    std::int32_t s2 = 0;
    std::int32_t s3 = 0;
};

// get_s4
__device__ __host__ __forceinline__ std::int32_t get_s4(Scores4 s, int idx) noexcept {
    return (idx == 0) ? s.s0 : ((idx == 1) ? s.s1 : ((idx == 2) ? s.s2 : s.s3));
}

// add_s4
__device__ __host__ __forceinline__ void add_s4(Scores4& s, int idx, std::int32_t dv) noexcept {
    if (idx == 0) {
        s.s0 += dv;
    } else if (idx == 1) {
        s.s1 += dv;
    } else if (idx == 2) {
        s.s2 += dv;
    } else {
        s.s3 += dv;
    }
}

// get_iw4
__device__ __host__ __forceinline__ int get_iw4(U32 iw_pack, int idx) noexcept {
    return static_cast<int>((iw_pack >> static_cast<U32>((idx & 3) * 8)) & 3U);
}

// compute_rank_s4
__device__ __host__ __forceinline__ int compute_rank_s4(
    Scores4 sc,
    U32 iw_pack,
    int target
) noexcept {
    const int st = get_s4(sc, target);
    const int wt = get_iw4(iw_pack, target);
    int rk = 0;
    if (target != 0 && (sc.s0 > st || (sc.s0 == st && get_iw4(iw_pack, 0) < wt))) {
        ++rk;
    }
    if (target != 1 && (sc.s1 > st || (sc.s1 == st && get_iw4(iw_pack, 1) < wt))) {
        ++rk;
    }
    if (target != 2 && (sc.s2 > st || (sc.s2 == st && get_iw4(iw_pack, 2) < wt))) {
        ++rk;
    }
    if (target != 3 && (sc.s3 > st || (sc.s3 == st && get_iw4(iw_pack, 3) < wt))) {
        ++rk;
    }
    return rk;
}

// ceil100_hd
__device__ __host__ __forceinline__ int ceil100_hd(int x) noexcept {
    return ((x + 99) / 100) * 100;
}

// oorasu_game_ends_s4
__device__ __host__ __forceinline__ bool oorasu_game_ends_s4(
    Scores4 sc,
    U32 iw_pack,
    int dealer,
    int round_num,
    bool dealer_continues
) noexcept {
    const bool tobi = (sc.s0 < 0 || sc.s1 < 0 || sc.s2 < 0 || sc.s3 < 0);
    if (tobi) {
        return true;
    }
    if (round_num < 7) {
        return false;
    }
    if (round_num >= 11 && !dealer_continues) {
        return true;  // West-4 hard end
    }
    if (dealer_continues) {
        // Agariyame: dealer wins / tenpais and is strictly 1st with >= 30,000
        return (compute_rank_s4(sc, iw_pack, dealer) == 0 && get_s4(sc, dealer) >= 30000);
    }
    const int mx01 = (sc.s0 > sc.s1) ? sc.s0 : sc.s1;
    const int mx23 = (sc.s2 > sc.s3) ? sc.s2 : sc.s3;
    const int mx = (mx01 > mx23) ? mx01 : mx23;
    // Non-dealer win or dealer noten in South-4 / West: ends iff someone >= 30,000
    return (mx >= 30000);
}

// r4_sm64
__device__ __forceinline__ U64 r4_sm64(U64 x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

// warp_reduce_sum_r34
__device__ __forceinline__ float warp_reduce_sum_r34(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

// warp_reduce_sum_i32_r34
__device__ __forceinline__ int warp_reduce_sum_i32_r34(int v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

// warp_reduce_max_r34
__device__ __forceinline__ float warp_reduce_max_r34(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(kFullMask, v, off));
    }
    return v;
}

// r4_tilt_bias
__device__ __forceinline__ float r4_tilt_bias(const std::int8_t* d_row, int tilt) noexcept {
    if (tilt == 0 || d_row == nullptr) {
        return 0.0F;
    }
    const int kind = static_cast<int>(d_row[mahcu::token_wire_detail::kActionKind]);
    const bool is_aggr = (kind == mahcu::token_wire_detail::kKindRiichiDiscard) ||
        (kind >= mahcu::token_wire_detail::kKindChi &&
         kind <= mahcu::token_wire_detail::kKindKakan);
    if (!is_aggr) {
        return 0.0F;
    }
    constexpr float kLog2 = 0.69314718F;
    return (tilt == 1) ? -kLog2 : kLog2;
}

// UnpackBNetWorldsArgs
struct UnpackBNetWorldsArgs {
    const std::uint8_t* worlds_4x37 = nullptr;  // [K, 4, 37]
    const int* perm_worlds = nullptr;  // optional [K] world permutation for stratified rollout
    std::uint8_t* opp_hands_3x34 = nullptr;  // [K, 3, 34] folded
    std::uint8_t* opp_aka_3x3 = nullptr;  // [K, 3, 3]
    std::uint8_t* wall_bag_34 = nullptr;  // [K, 34] folded
    std::uint8_t* wall_aka_3 = nullptr;  // [K, 3]
    U64* world_seeds = nullptr;  // [K]
    int num_worlds = 0;
    U64 base_seed = 0ULL;
};

// R3AdjustArgs
struct R3AdjustArgs {
    const V72OorasuState* oorasu = nullptr;
    const mahcu::DealInTable34* dealin = nullptr;
    const float* q_base = nullptr;  // [A]
    const float* actor_logits = nullptr;  // [A]
    const float* eq_logits_opt = nullptr;  // optional [A] equilibrium anchor for beta > 0
    const std::int8_t* desc_i8 = nullptr;  // [A, 16]
    float* q_r3_out = nullptr;  // [A]
    float* sigma_r3_out = nullptr;  // [A]
    float* meta4_out = nullptr;  // [4]: {best_idx, best_mahcu, v_god, oorasu_active}
    V72PayoffVec payoff{};
    int num_actions = 0;
    float dealin_blend = 0.35F;
    float tau = 0.25F;
    float beta = 0.0F;
    float oorasu_tau = -1.0F;
    bool enable_agari_certified = true;
};

// R4CompactArgs
struct R4CompactArgs {
    const std::int8_t* dense_desc = nullptr;
    const std::int32_t* ev_lens = nullptr;
    const std::uint8_t* latch_done = nullptr;  // [lanes]
    const std::uint8_t* roll_done = nullptr;  // [lanes]
    std::int8_t* compact_desc = nullptr;
    U32* offsets_out = nullptr;
    std::uint8_t* lc_out = nullptr;
    U32* d_tc2 = nullptr;
    int lanes = 0;
    U32 cap_cands = 0U;
};

// R4PickArgs
struct R4PickArgs {
    const float* logits = nullptr;
    const std::int8_t* desc_c = nullptr;
    const U32* offs = nullptr;
    const std::uint8_t* lc = nullptr;
    std::int32_t* acts_out = nullptr;
    const mahcu::LaneRolloutMeta* meta = nullptr;  // hero-only tilt guard + CRN seat key
    const int* world_idx_orig = nullptr;  // [k_worlds] canonical world indices for CRN RNG
    int lanes = 0;
    int k_worlds = 0;
    int ply_idx = 0;
    float inv_temp = 0.0F;
    U64 rng_seed = 0ULL;
    int policy_tilt = 0;
    int hero_seat = 0;
};

// R4LatchArgs
struct R4LatchArgs {
    const std::uint16_t* roll_priv = nullptr;  // [lanes, 39 * 144]
    const mahcu::LaneRolloutMeta* roll_meta = nullptr;  // [lanes]
    const U32* roll_ev = nullptr;  // optional [lanes, 72]
    const std::int32_t* roll_evl = nullptr;  // optional [lanes]
    std::uint16_t* latched_priv = nullptr;  // [lanes, 39 * 144]
    mahcu::LaneRolloutMeta* latched_meta = nullptr;  // [lanes]
    U32* latched_ev = nullptr;  // optional [lanes, 72]
    std::int32_t* latched_evl = nullptr;  // optional [lanes]
    std::uint8_t* lane_latched = nullptr;  // [lanes]
    U32* latch_stats2 = nullptr;  // [2]: {latched_cnt, max_latched_evlen}
    int lanes = 0;
    int root_round = 0;
    int root_honba = 0;
    int force_all = 0;
};

// R4LeafArgs
struct R4LeafArgs {
    const mahcu::LaneRolloutMeta* meta = nullptr;
    const float* rank4_logits = nullptr;  // [lanes, 4, 4]
    float* leaf_util_out = nullptr;  // [lanes]
    V72PayoffVec payoff{};
    int lanes = 0;
    int hero_seat = 0;
};

// BayesInitLlArgs
struct BayesInitLlArgs {
    const std::uint8_t* world_valid_opt = nullptr;  // [k_pool]
    const float* prior_delta_opt = nullptr;  // [k_pool]: -delta_log_q(w_k) for valid worlds
    float* ll_out = nullptr;  // [k_pool]
    int k_pool = 0;
};

// BayesAccumLlArgs
struct BayesAccumLlArgs {
    const float* logits = nullptr;  // [total_cands]
    const std::int8_t* desc_c = nullptr;  // [total_cands, 16]
    const U32* offs = nullptr;  // [rows]
    const std::uint8_t* lc = nullptr;  // [rows]
    const std::int32_t* target_act = nullptr;  // [rows]
    const int* world_idx = nullptr;  // [rows]
    float* ll_io = nullptr;  // [k_pool]
    int rows = 0;
    float eps_opp = 0.05F;
};

// BayesTemperArgs
struct BayesTemperArgs {
    const float* ll = nullptr;  // [k_pool]
    float* weights_out = nullptr;  // [k_pool]
    float* meta2_out = nullptr;  // [2]: {beta_star, ess_ratio}
    int k_pool = 0;
    float ess_floor = 0.45F;
};

// BayesCritEvent
struct BayesCritEvent {
    int opp = -1;
    int hist_idx = -1;  // rollback target index (i_r for Riichi, i_d for non-Riichi discard)
    int tile37 = -1;
    int target_mahcu_act = -1;
    bool is_riichi_decl = false;
    bool is_tsumogiri = false;
    int priority = 0;
    mahcu::State pre_state{};
};

// Kernel declarations
__global__ void __launch_bounds__(128, 6) v72_r3_unpack_bnet_worlds_kernel(UnpackBNetWorldsArgs a);
__global__ void __launch_bounds__(128, 2) v72_r3_apply_dealin_and_oorasu_kernel(R3AdjustArgs a);
__global__ void __launch_bounds__(256, 4) v72_r4_fill_root_actions_kernel(
    const std::int32_t* cand_mahcu,
    std::int32_t* actions_out,
    int m_actions,
    int k_worlds
);
__global__ void __launch_bounds__(256, 4) v72_r4_extract_roll_done_kernel(
    const mahcu::LaneRolloutMeta* meta,
    std::uint8_t* roll_done_out,
    int lanes
);
__global__ void __launch_bounds__(128, 6) v72_r4_compact_desc_kernel(R4CompactArgs a);
__global__ void __launch_bounds__(256, 4) v72_r4_pick_actions_kernel(R4PickArgs a);
__global__ void __launch_bounds__(128, 4) v72_r4_latch_kyoku_end_kernel(R4LatchArgs a);
__global__ void __launch_bounds__(256, 4) v72_r4_eval_leaf_utility_kernel(R4LeafArgs a);
__global__ void __launch_bounds__(256, 4) v72_r34_bayes_init_ll_kernel(BayesInitLlArgs a);
__global__ void __launch_bounds__(256, 4) v72_r34_bayes_accum_ll_kernel(BayesAccumLlArgs a);
__global__ void __launch_bounds__(32, 1) v72_r34_bayes_temper_kernel(BayesTemperArgs a);

// Host helper declarations
bool rollback_public_state_to(
    const mahcu::State& root_state,
    int rollback_idx,
    mahcu::State& out
) noexcept;
void build_bayes_post_event_state(
    const BayesCritEvent& ev,
    const mahcu::State& root_state,
    mahcu::State& post_out
) noexcept;
void prepare_bayes_hero_public_state(mahcu::State& st, int hero_seat) noexcept;
std::vector<BayesCritEvent> select_causal_bayes_events(
    const mahcu::State& root_state,
    int hero_seat,
    int max_events
);
void populate_bayes_pre_event_world_state(
    const BayesCritEvent& ev,
    const std::uint8_t* world_4x37,
    int hero_seat,
    const mahcu::Tables& tables,
    mahcu::State& st_out
) noexcept;

}  // namespace hydra3::v72
