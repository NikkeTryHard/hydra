#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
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
#include <vector>

#include "fast_state.hpp"
#include "hydra3/ext/epsilon_prism_gpu.hpp"
#include "hydra3/ext/mortal_v4_gpu.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/model.hpp"
#include "hydra3/v72/v72_eval.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_rl.hpp"
#include "hydra3/v72/v72_rng.hpp"
#include "hydra3/v72/v72_search_r34.hpp"
#include "mahcu/aivat.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/wall.hpp"

namespace hydra3::v72 {
namespace {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;

constexpr U32 kFullMask = 0xFFFFFFFFU;
constexpr int kMaxActV71 = 125;

void ck(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

struct EvalCompactArgs {
    const std::int8_t* dense_desc = nullptr;
    std::int8_t* compact_desc = nullptr;
    U32* offsets_out = nullptr;
    std::uint8_t* lc_out = nullptr;
    std::uint8_t* lc_full_out = nullptr;
    const int* active_lanes = nullptr;
    const U32* d_active_count = nullptr;
    U32* d_total_cands = nullptr;
    int games = 0;
    U32 cap_cands = 0U;
};

__global__ void __launch_bounds__(128, 6) v72_eval_compact_desc_kernel(EvalCompactArgs a) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slot = static_cast<int>(blockIdx.x) * 4 + warp;
    const int n_lim = (a.d_active_count != nullptr) ? static_cast<int>(*a.d_active_count) : a.games;
    if (slot >= n_lim) {
        return;
    }
    const int g = (a.active_lanes != nullptr) ? a.active_lanes[slot] : slot;

    const auto* src_u4 = reinterpret_cast<const uint4*>(
        a.dense_desc + static_cast<Sz>(g) * static_cast<Sz>(kMaxActV71) * 16U
    );
    const U32 lt_mask = (1U << static_cast<unsigned int>(lane)) - 1U;

    U32 m[4] = {0U, 0U, 0U, 0U};
    U32 c[4] = {0U, 0U, 0U, 0U};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int act = p * 32 + lane;
        const bool ok = (act < kMaxActV71) &&
            (a.dense_desc[(static_cast<Sz>(g) * kMaxActV71 + act) * 16U] >= 0);
        m[p] = __ballot_sync(kFullMask, ok);
        c[p] = static_cast<U32>(__popc(m[p]));
    }
    const U32 lc = c[0] + c[1] + c[2] + c[3];

    U32 base = 0U;
    if (lane == 0) {
        base = (lc > 0U) ? atomicAdd(a.d_total_cands, lc) : 0U;
        if (base + lc > a.cap_cands) {
            a.lc_out[slot] = 0U;
            a.offsets_out[slot] = 0U;
            if (a.lc_full_out != nullptr) {
                a.lc_full_out[g] = 0U;
            }
        } else {
            a.offsets_out[slot] = base;
            a.lc_out[slot] = static_cast<std::uint8_t>(lc);
            if (a.lc_full_out != nullptr) {
                a.lc_full_out[g] = static_cast<std::uint8_t>(lc);
            }
        }
    }
    base = __shfl_sync(kFullMask, base, 0);
    if (lc == 0U || base + lc > a.cap_cands) {
        return;
    }

    auto* dst_u4 = reinterpret_cast<uint4*>(a.compact_desc);
    U32 prefix = 0U;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int act = p * 32 + lane;
        if (((m[p] >> static_cast<unsigned int>(lane)) & 1U) != 0U) {
            const U32 idx = base + prefix + static_cast<U32>(__popc(m[p] & lt_mask));
            dst_u4[idx] = src_u4[act];
        }
        prefix += c[p];
    }
}

struct EvalGatherTokArgs {
    const int* active_lanes = nullptr;
    int active_n = 0;
    const std::uint16_t* tok71_bf16 = nullptr;
    float* tok71_f32_compact = nullptr;
    const std::uint16_t* tok72_bf16 = nullptr;
    std::uint16_t* tok72_compact = nullptr;
    const U32* events_u32 = nullptr;
    U32* events_compact = nullptr;
    const std::int32_t* event_lens = nullptr;
    std::int32_t* event_lens_compact = nullptr;
};

__global__ void __launch_bounds__(256, 4) v72_eval_gather_hydra_tok_kernel(EvalGatherTokArgs a) {
    const int slot = static_cast<int>(blockIdx.x);
    if (slot >= a.active_n) {
        return;
    }
    const int g = a.active_lanes[slot];
    const int tid = static_cast<int>(threadIdx.x);
    if (a.tok71_f32_compact != nullptr) {
        constexpr Sz kTok71Elems = 39U * 64U;
        const std::uint16_t* src = a.tok71_bf16 + static_cast<Sz>(g) * kTok71Elems;
        float* dst = a.tok71_f32_compact + static_cast<Sz>(slot) * kTok71Elems;
        for (Sz i = static_cast<Sz>(tid) * 8U; i < kTok71Elems; i += 256U * 8U) {
            const uint4 u = *reinterpret_cast<const uint4*>(src + i);
            __nv_bfloat162 b0, b1, b2, b3;
            *reinterpret_cast<U32*>(&b0) = u.x;
            *reinterpret_cast<U32*>(&b1) = u.y;
            *reinterpret_cast<U32*>(&b2) = u.z;
            *reinterpret_cast<U32*>(&b3) = u.w;
            const float2 f0 = __bfloat1622float2(b0);
            const float2 f1 = __bfloat1622float2(b1);
            const float2 f2 = __bfloat1622float2(b2);
            const float2 f3 = __bfloat1622float2(b3);
            *reinterpret_cast<float4*>(dst + i) = make_float4(f0.x, f0.y, f1.x, f1.y);
            *reinterpret_cast<float4*>(dst + i + 4U) = make_float4(f2.x, f2.y, f3.x, f3.y);
        }
    }
    if (a.tok72_compact != nullptr) {
        constexpr Sz kTok72U4 = (39U * 96U) / 8U;
        const auto* src =
            reinterpret_cast<const uint4*>(a.tok72_bf16) + static_cast<Sz>(g) * kTok72U4;
        auto* dst = reinterpret_cast<uint4*>(a.tok72_compact) + static_cast<Sz>(slot) * kTok72U4;
        for (Sz i = static_cast<Sz>(tid); i < kTok72U4; i += 256U) {
            dst[i] = src[i];
        }
    }
    if (a.events_compact != nullptr && tid < 72) {
        a.events_compact[static_cast<Sz>(slot) * 72U + static_cast<Sz>(tid)] =
            a.events_u32[static_cast<Sz>(g) * 72U + static_cast<Sz>(tid)];
    }
    if (a.event_lens_compact != nullptr && tid == 0) {
        a.event_lens_compact[slot] = a.event_lens[g];
    }
}

__global__ void __launch_bounds__(256, 4) v72_eval_scatter_actions_kernel(
    const int* active_lanes,
    const std::int32_t* compact_act,
    std::int32_t* full_act,
    int active_n
) {
    const int slot = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (slot < active_n) {
        full_act[active_lanes[slot]] = compact_act[slot];
    }
}

struct EvalMergeLatchArgs {
    const mahcu::LaneRolloutMeta* meta = nullptr;
    const mahcu::u32* hot = nullptr;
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
    int* cand_active_lanes = nullptr;
    U32* d_cand_active_cnt = nullptr;
    int* opp_active_lanes = nullptr;
    U32* d_opp_active_cnt = nullptr;
    std::uint8_t* lc_full_out = nullptr;
    int games = 0;
    int swap_seats = 0;  // 0 => 1v3 (cand at g&3); 1 => 3v1 (opp at g&3, cand at other 3)
};

__global__ void __launch_bounds__(256, 4) v72_eval_merge_actions_kernel(EvalMergeLatchArgs a) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.games) {
        return;
    }
    const int hero_seat = g & 3;
    const int cur = static_cast<int>(a.meta[g].current_player) & 3;
    const bool is_cand_turn = ((cur == hero_seat) != (a.swap_seats != 0));
    a.merged_act[g] = is_cand_turn ? a.cand_act[g] : a.opp_act[g];
}

__global__ void __launch_bounds__(256, 4) v72_eval_latch_outcomes_kernel(EvalMergeLatchArgs a) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.games) {
        return;
    }
    if (a.event_lens != nullptr && a.d_max_evlen != nullptr) {
        const int el = a.event_lens[g];
        if (el > 0) {
            atomicMax(a.d_max_evlen, static_cast<U32>(el));
        }
    }
    bool is_done = (a.latched_done[g] != 0U);
    const mahcu::LaneRolloutMeta& m = a.meta[g];
    if (!is_done && m.done != 0U) {
        const int hero = g & 3;
        const int hs = m.scores[hero];
        const int hw = static_cast<int>(m.init_wind[hero]);
        int rk = 0;
        for (int p = 0; p < 4; ++p) {
            if (p == hero) {
                continue;
            }
            if (m.scores[p] > hs || (m.scores[p] == hs && static_cast<int>(m.init_wind[p]) < hw)) {
                ++rk;
            }
        }
        a.final_rank[g] = static_cast<std::uint8_t>(rk);
        // MahCu scores are stored in hundreds of points (kStartingScore = 250 -> 25,000 pts).
        a.final_score[g] = hs * 100;
        a.latched_done[g] = 1U;
        is_done = true;
    }
    if (is_done) {
        atomicAdd(a.d_done_count, 1U);
        if (a.cand_lane_mask != nullptr) {
            a.cand_lane_mask[g] = 0U;
        }
        if (a.opp_lane_mask != nullptr) {
            a.opp_lane_mask[g] = 0U;
        }
        return;
    }
    // Zero-cost single-legal-action bypass (post-Riichi forced tsumogiri, kActionDummy, etc.):
    // skips feature extraction and neural inference on ~25-35% of turns with exact bit-parity!
    if (a.hot != nullptr && a.cand_act != nullptr && a.opp_act != nullptr) {
        const U32 em0 =
            a.hot[mahcu::fast::aosoa_idx(g, mahcu::fast::kHotWords, mahcu::fast::kEnvMask0)];
        const U32 em1 =
            a.hot[mahcu::fast::aosoa_idx(g, mahcu::fast::kHotWords, mahcu::fast::kEnvMask1)];
        const U32 em2 =
            a.hot[mahcu::fast::aosoa_idx(g, mahcu::fast::kHotWords, mahcu::fast::kEnvMask2)];
        const int n_leg = __popc(em0) + __popc(em1) + __popc(em2);
        // Guard against fused-riichi bit 72 (always has >=2 legal actions in practice).
        if (n_leg == 1 && ((em2 & (1U << 8U)) == 0U)) {
            int only_act = 0;
            if (em0 != 0U) {
                only_act = __ffs(static_cast<int>(em0)) - 1;
            } else if (em1 != 0U) {
                only_act = 32 + __ffs(static_cast<int>(em1)) - 1;
            } else {
                only_act = 64 + __ffs(static_cast<int>(em2)) - 1;
            }
            a.cand_act[g] = only_act;
            a.opp_act[g] = only_act;
            if (a.cand_lane_mask != nullptr) {
                a.cand_lane_mask[g] = 0U;
            }
            if (a.opp_lane_mask != nullptr) {
                a.opp_lane_mask[g] = 0U;
            }
            if (a.lc_full_out != nullptr) {
                a.lc_full_out[g] = 1U;
            }
            return;
        }
    }
    const int hero_seat = g & 3;
    const int cur = static_cast<int>(m.current_player) & 3;
    const bool is_cand_turn = ((cur == hero_seat) != (a.swap_seats != 0));
    if (a.cand_lane_mask != nullptr) {
        a.cand_lane_mask[g] = is_cand_turn ? 1U : 0U;
    }
    if (a.opp_lane_mask != nullptr) {
        a.opp_lane_mask[g] = is_cand_turn ? 0U : 1U;
    }
    if (is_cand_turn && a.cand_active_lanes != nullptr && a.d_cand_active_cnt != nullptr) {
        const U32 slot = atomicAdd(a.d_cand_active_cnt, 1U);
        a.cand_active_lanes[slot] = g;
    } else if (!is_cand_turn && a.opp_active_lanes != nullptr && a.d_opp_active_cnt != nullptr) {
        const U32 slot = atomicAdd(a.d_opp_active_cnt, 1U);
        a.opp_active_lanes[slot] = g;
    }
}

struct EvalBuffers {
    std::uint16_t* tok71_bf16 = nullptr;
    float* tok71_f32 = nullptr;
    std::uint16_t* tok72_pub_bf16 = nullptr;
    std::uint16_t* tok72_compact_bf16 = nullptr;
    std::int8_t* desc_dense = nullptr;
    std::int8_t* cand_desc_compact = nullptr;
    U32* cand_offsets = nullptr;
    std::uint8_t* cand_lc = nullptr;
    std::int8_t* opp_desc_compact = nullptr;
    U32* opp_offsets = nullptr;
    std::uint8_t* opp_lc = nullptr;
    std::uint8_t* lc = nullptr;  // full-indexed [B] for Rung 1..4 search
    U32* events_u32 = nullptr;
    U32* events_compact_u32 = nullptr;
    std::int32_t* event_lens = nullptr;
    std::int32_t* event_lens_compact = nullptr;
    float* cand_logits = nullptr;
    float* opp_logits = nullptr;
    std::int32_t* act_compact = nullptr;
    std::int32_t* cand_act = nullptr;
    std::int32_t* opp_act = nullptr;
    std::int32_t* merged_act = nullptr;
    mahcu::LaneRolloutMeta* meta = nullptr;
    mahcu::AivatLaneState* aivat_states = nullptr;
    std::uint8_t* latched_done = nullptr;
    std::uint8_t* final_rank = nullptr;
    std::int32_t* final_score = nullptr;
    // Consolidated 6 counters: [0]=done, [1]=max_ev, [2]=cand_act_n, [3]=opp_act_n, [4]=cand_tc, [5]=opp_tc
    U32* d_counters = nullptr;
    std::uint8_t* cand_lane_mask = nullptr;
    std::uint8_t* opp_lane_mask = nullptr;
    int* cand_active_lanes = nullptr;
    int* opp_active_lanes = nullptr;
    U64* lane_seeds = nullptr;
    U32* h_u32_pinned = nullptr;
    U32 cap_cands = 0U;

    void allocate(
        int B,
        bool need_v71,
        bool need_v72,
        bool cand_is_hydra,
        bool opp_is_hydra,
        bool need_aivat
    ) {
        const Sz b = static_cast<Sz>(B);
        const bool need_hydra_obs = need_v71 || need_v72;
        cap_cands = static_cast<U32>(B) * 64U;
        auto mal = [](auto*& p, Sz n) {
            ck(cudaMalloc(&p, n * sizeof(*p)), "eval malloc");
            ck(cudaMemset(p, 0, n * sizeof(*p)), "eval memset");
        };
        if (need_hydra_obs) {
            mal(tok71_bf16, b * 39U * 64U);
            mal(desc_dense, b * static_cast<Sz>(kMaxActV71) * 16U);
            mal(lc, b);
            mal(act_compact, b);
        }
        if (cand_is_hydra) {
            mal(cand_desc_compact, static_cast<Sz>(cap_cands) * 16U);
            mal(cand_offsets, b);
            mal(cand_lc, b);
        }
        if (opp_is_hydra) {
            mal(opp_desc_compact, static_cast<Sz>(cap_cands) * 16U);
            mal(opp_offsets, b);
            mal(opp_lc, b);
        }
        if (need_v71) {
            mal(tok71_f32, b * 39U * 64U);
            mal(cand_logits, static_cast<Sz>(cap_cands));
            mal(opp_logits, static_cast<Sz>(cap_cands));
        }
        if (need_v72) {
            mal(tok72_pub_bf16, b * 39U * 96U);
            mal(tok72_compact_bf16, b * 39U * 96U);
            mal(events_u32, b * 72U);
            mal(events_compact_u32, b * 72U);
            mal(event_lens, b);
            mal(event_lens_compact, b);
        }
        if (need_aivat) {
            mal(aivat_states, b);
        }
        mal(cand_act, b);
        mal(opp_act, b);
        mal(merged_act, b);
        mal(meta, b);
        mal(latched_done, b);
        mal(final_rank, b);
        mal(final_score, b);
        mal(d_counters, 6U);
        mal(cand_lane_mask, b);
        mal(opp_lane_mask, b);
        mal(cand_active_lanes, b);
        mal(opp_active_lanes, b);
        mal(lane_seeds, b);
        ck(cudaMallocHost(&h_u32_pinned, 6U * sizeof(U32)), "eval host u32");
    }

    ~EvalBuffers() {
        auto fr = [](auto*& p) {
            if (p != nullptr) {
                (void)cudaFree(p);
                p = nullptr;
            }
        };
        fr(tok71_bf16);
        fr(tok71_f32);
        fr(tok72_pub_bf16);
        fr(tok72_compact_bf16);
        fr(desc_dense);
        fr(cand_desc_compact);
        fr(cand_offsets);
        fr(cand_lc);
        fr(opp_desc_compact);
        fr(opp_offsets);
        fr(opp_lc);
        fr(lc);
        fr(events_u32);
        fr(events_compact_u32);
        fr(event_lens);
        fr(event_lens_compact);
        fr(cand_logits);
        fr(opp_logits);
        fr(act_compact);
        fr(cand_act);
        fr(opp_act);
        fr(merged_act);
        fr(meta);
        fr(aivat_states);
        fr(latched_done);
        fr(final_rank);
        fr(final_score);
        fr(d_counters);
        fr(cand_lane_mask);
        fr(opp_lane_mask);
        fr(cand_active_lanes);
        fr(opp_active_lanes);
        fr(lane_seeds);
        if (h_u32_pinned != nullptr) {
            (void)cudaFreeHost(h_u32_pinned);
            h_u32_pinned = nullptr;
        }
    }
};

struct EvalInferSide {
    const std::uint8_t* lane_mask = nullptr;
    const int* active_lanes = nullptr;
    const std::int8_t* desc_compact = nullptr;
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
};

struct EvalSlotModel {
    std::string family;
    V72ModelConfig v72_cfg{};
    std::unique_ptr<V72ModelParams> v72;
    std::unique_ptr<V72ModelWorkspace> ws_v72;
    std::unique_ptr<hydra3::v71::V71PolicyParams> v71;
    std::unique_ptr<hydra3::v71::V71ForwardWorkspace> ws_v71;
    std::unique_ptr<hydra3::v71::V71PolicyRunner> run_v71;
    std::unique_ptr<hydra3::ext::MortalV4GpuEngine> mortal;
    std::unique_ptr<hydra3::ext::EpsilonPrismGpuEngine> epsilon;

    void init(
        const std::string& type,
        const std::string& arch,
        const std::string& ckpt,
        bool fp32,
        const std::string& prec_str,
        int B,
        int cap_cands,
        U64 seed
    ) {
        family = type;
        if (type == "v72") {
            v72_cfg = v72_actor_config_from_name(arch);
            v72 = std::make_unique<V72ModelParams>();
            v72->allocate_and_init(v72_cfg, seed, false);
            if (!ckpt.empty() && ckpt != "__synthetic__") {
                v72->load_safetensors(ckpt, false);
            }
            ws_v72 = std::make_unique<V72ModelWorkspace>();
            ws_v72->allocate(v72_cfg, B, cap_cands, true);
        } else if (type == "v71") {
            hydra3::v71::PrecisionMode prec = hydra3::v71::PrecisionMode::Bf16Sr;
            if (fp32 || prec_str == "fp32") {
                prec = hydra3::v71::PrecisionMode::Fp32;
            } else if (prec_str == "tf32") {
                prec = hydra3::v71::PrecisionMode::Tf32;
            } else if (prec_str == "bf16" || prec_str == "auto") {
                prec = hydra3::v71::PrecisionMode::Bf16Sr;
            } else {
                throw std::invalid_argument(
                    "run_v72_paired_eval: unsupported v71 precision: " + prec_str
                );
            }
            if (ckpt.empty() || ckpt == "__synthetic__") {
                hydra3::v71::V71ModelConfig v71c{};
                v71 = std::make_unique<hydra3::v71::V71PolicyParams>(v71c, prec);
                v71->init_seeded(seed);
                if (prec == hydra3::v71::PrecisionMode::Bf16Sr) {
                    v71->sync_bf16_from_f32(false, 0ULL, 0U, nullptr);
                }
            } else {
                v71 = hydra3::v71::load_v71_checkpoint_new(ckpt, prec);
            }
            ws_v71 = std::make_unique<hydra3::v71::V71ForwardWorkspace>(
                v71->config(),
                B,
                cap_cands,
                prec,
                prec == hydra3::v71::PrecisionMode::Bf16Sr
            );
            run_v71 = std::make_unique<hydra3::v71::V71PolicyRunner>();
        } else if (type == "mortal0308") {
            if (ckpt.empty()) {
                throw std::invalid_argument(
                    "run_v72_paired_eval: mortal0308 requires exported safetensors path"
                );
            }
            hydra3::ext::MortalV4Config mcfg{};
            mcfg.weights_safetensors = ckpt;
            if (prec_str == "fp32" || (prec_str == "auto" && fp32)) {
                mcfg.precision = hydra3::ext::MortalPrecision::Fp32;
            } else if (prec_str == "tf32") {
                mcfg.precision = hydra3::ext::MortalPrecision::Tf32;
            } else if (prec_str == "bf16" || prec_str == "auto") {
                mcfg.precision = hydra3::ext::MortalPrecision::Bf16;
            } else {
                throw std::invalid_argument(
                    "run_v72_paired_eval: unsupported mortal0308 precision: " + prec_str
                );
            }
            mortal = std::make_unique<hydra3::ext::MortalV4GpuEngine>(mcfg, B);
        } else if (type == "epsilon760") {
            if (ckpt.empty()) {
                throw std::invalid_argument(
                    "run_v72_paired_eval: epsilon760 requires DJL weights.bin path"
                );
            }
            hydra3::ext::EpsilonPrismConfig ecfg{};
            ecfg.weights_bin = ckpt;
            if (prec_str == "bf16" && !fp32) {
                ecfg.precision = hydra3::ext::EpsilonPrecision::Bf16;
            } else if (prec_str == "fp32" || fp32) {
                ecfg.precision = hydra3::ext::EpsilonPrecision::Fp32;
            } else if (prec_str == "tf32" || prec_str == "auto") {
                // Default "auto" to TF32: 997/1000 (99.70%) exact FP32 parity at ~3.7x faster GEMM!
                ecfg.precision = hydra3::ext::EpsilonPrecision::Tf32;
            } else {
                throw std::invalid_argument(
                    "run_v72_paired_eval: unsupported epsilon760 precision: " + prec_str
                );
            }
            epsilon = std::make_unique<hydra3::ext::EpsilonPrismGpuEngine>(ecfg, B);
        } else {
            throw std::invalid_argument("run_v72_paired_eval: unsupported model type: " + type);
        }
    }

    void infer_actions(
        const mahcu::CudaBatch& batch,
        const EvalBuffers& buf,
        const EvalInferSide& s,
        cudaStream_t stream
    ) {
        if (s.active_n <= 0) {
            return;
        }
        if (family == "mortal0308") {
            mortal->infer_active_lanes_async(
                batch,
                s.active_lanes,
                s.active_n,
                s.out_actions,
                stream
            );
            return;
        }
        if (family == "epsilon760") {
            epsilon->infer_active_lanes_async(
                batch,
                s.active_lanes,
                s.active_n,
                s.out_actions,
                stream
            );
            return;
        }
        if (s.tc <= 0) {
            return;
        }
        const bool is_v72 = (family == "v72");
        const bool use_ev = is_v72 && v72_cfg.enable_event_gru;
        v72_eval_gather_hydra_tok_kernel<<<
            static_cast<unsigned int>(s.active_n),
            256U,
            0U,
            stream>>>(
            {s.active_lanes,
             s.active_n,
             is_v72 ? nullptr : buf.tok71_bf16,
             is_v72 ? nullptr : buf.tok71_f32,
             is_v72 ? buf.tok72_pub_bf16 : nullptr,
             is_v72 ? buf.tok72_compact_bf16 : nullptr,
             use_ev ? buf.events_u32 : nullptr,
             use_ev ? buf.events_compact_u32 : nullptr,
             use_ev ? buf.event_lens : nullptr,
             use_ev ? buf.event_lens_compact : nullptr}
        );

        const float* logits = s.v71_logits_buf;
        if (is_v72) {
            V72ForwardInput fin{};
            fin.batch = s.active_n;
            fin.total_cands = s.tc;
            fin.tokens_bf16 = reinterpret_cast<const Bf16*>(buf.tok72_compact_bf16);
            fin.desc_i8 = s.desc_compact;
            fin.offsets = s.offsets;
            fin.legal_count = s.lc;
            fin.events_u32 = use_ev ? buf.events_compact_u32 : nullptr;
            fin.event_lens = use_ev ? buf.event_lens_compact : nullptr;
            fin.event_seq_len = use_ev ? s.active_evlen : 0;
            fin.event_stride = use_ev ? kV72MaxEvents : 0;
            fin.skip_value_head = true;
            fin.skip_belief_heads = true;
            V72ForwardOutput fout{};
            v72_model_forward(*v72, *ws_v72, fin, fout, false, stream);
            logits = fout.action_logits;
        } else {
            hydra3::v71::V71ForwardInputs tin{};
            tin.tokens_f32 = buf.tok71_f32;
            tin.desc_i8 = s.desc_compact;
            tin.offsets = s.offsets;
            tin.legal_count = s.lc;
            tin.batch = s.active_n;
            tin.total_cands = s.tc;
            tin.cand_cap = s.tc;
            tin.run_value_hl = false;
            tin.run_belief_b12 = false;
            tin.run_belief_b3 = false;
            tin.expect_backward = false;
            tin.run_critic = false;
            hydra3::v71::V71ForwardOutputs tout{};
            tout.logits_out = s.v71_logits_buf;
            run_v71->forward(*v71, *ws_v71, tin, tout, stream);
        }
        launch_v72_logsoftmax_sample(
            {s.active_n, s.inv_t, s.rng_step, s.rng_seed, s.rng_stream_id},
            {logits, s.desc_compact, s.offsets, s.lc, nullptr, nullptr, buf.act_compact, nullptr},
            stream
        );
        const unsigned int s_blks = static_cast<unsigned int>((s.active_n + 255) / 256);
        v72_eval_scatter_actions_kernel<<<s_blks, 256U, 0U, stream>>>(
            s.active_lanes,
            buf.act_compact,
            s.out_actions,
            s.active_n
        );
    }
};

void copy_block_to_summary(const EvalMetricsBlock& b, V72EvalSummary& s) {
    s.games_completed = b.games_completed;
    s.quads_completed = b.quads_completed;
    s.mean_rank = b.mean_rank;
    s.mean_rank_se = b.mean_rank_se;
    s.mean_pt = b.mean_pt;
    s.mean_pt_se = b.mean_pt_se;
    s.pt_7d = b.pt_7d;
    s.pt_7d_se = b.pt_7d_se;
    s.pt_9d = b.pt_9d;
    s.pt_9d_rel = b.pt_9d_rel;
    s.pt_9d_se = b.pt_9d_se;
    s.stable_dan_houou = b.stable_dan_houou;
    s.stable_dan_houou_se = b.stable_dan_houou_se;
    s.stable_dan_tokujou = b.stable_dan_tokujou;
    s.stable_dan_tokujou_se = b.stable_dan_tokujou_se;
    s.arena_pl_norm = b.arena_pl_norm;
    s.arena_pl_norm_se = b.arena_pl_norm_se;
    s.arena_pl_raw = b.arena_pl_raw;
    s.arena_pl_raw_se = b.arena_pl_raw_se;
    s.mean_score = b.mean_score;
    s.arena_pl_raw_ci95_lo = b.arena_pl_raw_ci95_lo;
    s.arena_pl_raw_ci95_hi = b.arena_pl_raw_ci95_hi;
    s.arena_pl120_cs95_lo = b.arena_pl120_cs95_lo;
    s.arena_pl120_cs95_hi = b.arena_pl120_cs95_hi;
    s.arena_pl_raw_p05 = b.arena_pl_raw_p05;
    s.arena_pl_raw_p95 = b.arena_pl_raw_p95;
    s.pt_7d_ci95_lo = b.pt_7d_ci95_lo;
    s.pt_7d_ci95_hi = b.pt_7d_ci95_hi;
    s.pt_7d_p05 = b.pt_7d_p05;
    s.pt_7d_p95 = b.pt_7d_p95;
    s.pt_9d_rel_ci95_lo = b.pt_9d_rel_ci95_lo;
    s.pt_9d_rel_ci95_hi = b.pt_9d_rel_ci95_hi;
    s.mean_rank_ci95_lo = b.mean_rank_ci95_lo;
    s.mean_rank_ci95_hi = b.mean_rank_ci95_hi;
    s.mean_rank_p05 = b.mean_rank_p05;
    s.mean_rank_p95 = b.mean_rank_p95;
    for (int i = 0; i < 4; ++i) {
        s.rank_rates[i] = b.rank_rates[i];
    }
    s.aivat_applied = b.aivat_applied;
    s.aivat_k_folds = b.aivat_k_folds;
    s.aivat_active_channels = b.aivat_active_channels;
    s.aivat_worst_channel = b.aivat_worst_channel;
    s.aivat_max_abs_z = b.aivat_max_abs_z;
    for (int c = 0; c < mahcu::kAivatChannels; ++c) {
        s.aivat_channel_z[c] = b.aivat_channel_z[c];
    }
    s.aivat_hotelling_t2 = b.aivat_hotelling_t2;
    s.aivat_hotelling_p = b.aivat_hotelling_p;
    s.aivat_hausman_z = b.aivat_hausman_z;
    s.aivat_vr_factor = b.aivat_vr_factor;
    s.raw_mean_rank = b.raw_mean_rank;
    s.raw_mean_rank_se = b.raw_mean_rank_se;
    s.raw_pt_7d = b.raw_pt_7d;
    s.raw_pt_7d_se = b.raw_pt_7d_se;
    s.raw_arena_pl_raw = b.raw_arena_pl_raw;
    s.raw_arena_pl_raw_se = b.raw_arena_pl_raw_se;
}

void write_eval_json(const std::string& path, const V72EvalConfig& cfg, const V72EvalSummary& s) {
    std::ofstream f(path);
    if (!f) {
        throw std::runtime_error("run_v72_paired_eval: failed to open json_out: " + path);
    }
    auto json_escape = [](const std::string& in) -> std::string {
        std::string out;
        out.reserve(in.size());
        for (const char ch : in) {
            if (ch == '\\' || ch == '"') {
                out.push_back('\\');
            }
            out.push_back(ch);
        }
        return out;
    };
    f << std::fixed << std::setprecision(6);
    auto emit_block = [&](const EvalMetricsBlock& b) {
        f << "{"
          << "\"games\":" << b.games_completed << ",\"quads\":" << b.quads_completed
          << ",\"mean_rank\":" << b.mean_rank << ",\"mean_rank_se\":" << b.mean_rank_se
          << ",\"pt_7d\":" << b.pt_7d << ",\"pt_7d_se\":" << b.pt_7d_se << ",\"pt_9d\":" << b.pt_9d
          << ",\"pt_9d_rel\":" << b.pt_9d_rel << ",\"pt_9d_se\":" << b.pt_9d_se
          << ",\"stable_dan_houou\":" << b.stable_dan_houou
          << ",\"stable_dan_houou_se\":" << b.stable_dan_houou_se
          << ",\"stable_dan_tokujou\":" << b.stable_dan_tokujou
          << ",\"stable_dan_tokujou_se\":" << b.stable_dan_tokujou_se
          << ",\"arena_pl_norm\":" << b.arena_pl_norm
          << ",\"arena_pl_norm_se\":" << b.arena_pl_norm_se
          << ",\"arena_pl_raw\":" << b.arena_pl_raw << ",\"arena_pl_raw_se\":" << b.arena_pl_raw_se
          << ",\"arena_pl_raw_ci95_lo\":" << b.arena_pl_raw_ci95_lo
          << ",\"arena_pl_raw_ci95_hi\":" << b.arena_pl_raw_ci95_hi
          << ",\"arena_pl120_cs95_lo\":" << b.arena_pl120_cs95_lo
          << ",\"arena_pl120_cs95_hi\":" << b.arena_pl120_cs95_hi
          << ",\"arena_pl_raw_p05\":" << b.arena_pl_raw_p05
          << ",\"arena_pl_raw_p95\":" << b.arena_pl_raw_p95
          << ",\"pt_7d_ci95_lo\":" << b.pt_7d_ci95_lo << ",\"pt_7d_ci95_hi\":" << b.pt_7d_ci95_hi
          << ",\"pt_7d_p05\":" << b.pt_7d_p05 << ",\"pt_7d_p95\":" << b.pt_7d_p95
          << ",\"pt_9d_rel_ci95_lo\":" << b.pt_9d_rel_ci95_lo
          << ",\"pt_9d_rel_ci95_hi\":" << b.pt_9d_rel_ci95_hi
          << ",\"mean_rank_ci95_lo\":" << b.mean_rank_ci95_lo
          << ",\"mean_rank_ci95_hi\":" << b.mean_rank_ci95_hi
          << ",\"mean_rank_p05\":" << b.mean_rank_p05 << ",\"mean_rank_p95\":" << b.mean_rank_p95
          << ",\"mean_score\":" << b.mean_score << ",\"rank_rates\":[" << b.rank_rates[0] << ","
          << b.rank_rates[1] << "," << b.rank_rates[2] << "," << b.rank_rates[3] << "]"
          << ",\"aivat_applied\":" << (b.aivat_applied ? "true" : "false")
          << ",\"aivat_k_folds\":" << b.aivat_k_folds
          << ",\"aivat_active_channels\":" << b.aivat_active_channels
          << ",\"aivat_worst_channel\":" << b.aivat_worst_channel
          << ",\"aivat_max_abs_z\":" << b.aivat_max_abs_z
          << ",\"aivat_hotelling_t2\":" << b.aivat_hotelling_t2
          << ",\"aivat_hotelling_p\":" << b.aivat_hotelling_p
          << ",\"aivat_hausman_z\":" << b.aivat_hausman_z
          << ",\"aivat_vr_factor\":" << b.aivat_vr_factor
          << ",\"raw_mean_rank\":" << b.raw_mean_rank
          << ",\"raw_mean_rank_se\":" << b.raw_mean_rank_se << ",\"raw_pt_7d\":" << b.raw_pt_7d
          << ",\"raw_pt_7d_se\":" << b.raw_pt_7d_se
          << ",\"raw_arena_pl_raw\":" << b.raw_arena_pl_raw
          << ",\"raw_arena_pl_raw_se\":" << b.raw_arena_pl_raw_se << "}";
    };
    f << "{\n"
      << "  \"cand_type\": \"" << json_escape(cfg.cand_type) << "\",\n"
      << "  \"cand_arch\": \"" << json_escape(cfg.cand_arch) << "\",\n"
      << "  \"cand_ckpt\": \"" << json_escape(cfg.cand_ckpt) << "\",\n"
      << "  \"opp_type\": \"" << json_escape(cfg.opp_type) << "\",\n"
      << "  \"opp_prec\": \"" << json_escape(cfg.opp_prec) << "\",\n"
      << "  \"opp_ckpt\": \"" << json_escape(cfg.opp_ckpt) << "\",\n"
      << "  \"utility_mode\": \"" << v72_utility_mode_name(cfg.utility_mode) << "\",\n"
      << "  \"seed\": " << cfg.seed << ",\n"
      << "  \"search_rung\": " << cfg.search_rung << ",\n"
      << "  \"search_worlds\": " << cfg.search_worlds << ",\n"
      << "  \"search_depth\": " << cfg.search_depth << ",\n"
      << "  \"search_tau\": " << cfg.search_tau << ",\n"
      << "  \"bidirectional\": " << (s.bidirectional ? "true" : "false") << ",\n"
      << "  \"indep_dir_seeds\": " << (cfg.indep_dir_seeds ? "true" : "false") << ",\n"
      << "  \"use_aivat\": " << (cfg.use_aivat ? "true" : "false") << ",\n"
      << "  \"games_completed\": " << s.games_completed << ",\n"
      << "  \"quads_completed\": " << s.quads_completed << ",\n"
      << "  \"wall_sec\": " << s.wall_sec << ",\n"
      << "  \"games_per_sec\": " << s.games_per_sec << ",\n"
      << "  \"mean_rank\": " << s.mean_rank << ",\n"
      << "  \"mean_rank_se\": " << s.mean_rank_se << ",\n"
      << "  \"mean_pt\": " << s.mean_pt << ",\n"
      << "  \"mean_pt_se\": " << s.mean_pt_se << ",\n"
      << "  \"pt_7d\": " << s.pt_7d << ",\n"
      << "  \"pt_7d_se\": " << s.pt_7d_se << ",\n"
      << "  \"pt_9d\": " << s.pt_9d << ",\n"
      << "  \"pt_9d_rel\": " << s.pt_9d_rel << ",\n"
      << "  \"pt_9d_se\": " << s.pt_9d_se << ",\n"
      << "  \"stable_dan_houou\": " << s.stable_dan_houou << ",\n"
      << "  \"stable_dan_houou_se\": " << s.stable_dan_houou_se << ",\n"
      << "  \"stable_dan_tokujou\": " << s.stable_dan_tokujou << ",\n"
      << "  \"stable_dan_tokujou_se\": " << s.stable_dan_tokujou_se << ",\n"
      << "  \"arena_pl_norm\": " << s.arena_pl_norm << ",\n"
      << "  \"arena_pl_norm_se\": " << s.arena_pl_norm_se << ",\n"
      << "  \"arena_pl_raw\": " << s.arena_pl_raw << ",\n"
      << "  \"arena_pl_raw_se\": " << s.arena_pl_raw_se << ",\n"
      << "  \"arena_pl_raw_ci95_lo\": " << s.arena_pl_raw_ci95_lo << ",\n"
      << "  \"arena_pl_raw_ci95_hi\": " << s.arena_pl_raw_ci95_hi << ",\n"
      << "  \"arena_pl120_cs95_lo\": " << s.arena_pl120_cs95_lo << ",\n"
      << "  \"arena_pl120_cs95_hi\": " << s.arena_pl120_cs95_hi << ",\n"
      << "  \"arena_pl_raw_p05\": " << s.arena_pl_raw_p05 << ",\n"
      << "  \"arena_pl_raw_p95\": " << s.arena_pl_raw_p95 << ",\n"
      << "  \"pt_7d_ci95_lo\": " << s.pt_7d_ci95_lo << ",\n"
      << "  \"pt_7d_ci95_hi\": " << s.pt_7d_ci95_hi << ",\n"
      << "  \"pt_7d_p05\": " << s.pt_7d_p05 << ",\n"
      << "  \"pt_7d_p95\": " << s.pt_7d_p95 << ",\n"
      << "  \"pt_9d_rel_ci95_lo\": " << s.pt_9d_rel_ci95_lo << ",\n"
      << "  \"pt_9d_rel_ci95_hi\": " << s.pt_9d_rel_ci95_hi << ",\n"
      << "  \"mean_rank_ci95_lo\": " << s.mean_rank_ci95_lo << ",\n"
      << "  \"mean_rank_ci95_hi\": " << s.mean_rank_ci95_hi << ",\n"
      << "  \"mean_rank_p05\": " << s.mean_rank_p05 << ",\n"
      << "  \"mean_rank_p95\": " << s.mean_rank_p95 << ",\n"
      << "  \"mean_score\": " << s.mean_score << ",\n"
      << "  \"rank_rates\": [" << s.rank_rates[0] << "," << s.rank_rates[1] << ","
      << s.rank_rates[2] << "," << s.rank_rates[3] << "],\n"
      << "  \"aivat_applied\": " << (s.aivat_applied ? "true" : "false") << ",\n"
      << "  \"aivat_k_folds\": " << s.aivat_k_folds << ",\n"
      << "  \"aivat_active_channels\": " << s.aivat_active_channels << ",\n"
      << "  \"aivat_worst_channel\": " << s.aivat_worst_channel << ",\n"
      << "  \"aivat_max_abs_z\": " << s.aivat_max_abs_z << ",\n"
      << "  \"aivat_hotelling_t2\": " << s.aivat_hotelling_t2 << ",\n"
      << "  \"aivat_hotelling_p\": " << s.aivat_hotelling_p << ",\n"
      << "  \"aivat_hausman_z\": " << s.aivat_hausman_z << ",\n"
      << "  \"aivat_channel_z\": [";
    for (int c = 0; c < mahcu::kAivatChannels; ++c) {
        if (c > 0) {
            f << ",";
        }
        f << s.aivat_channel_z[c];
    }
    f << "],\n"
      << "  \"aivat_vr_factor\": " << s.aivat_vr_factor << ",\n"
      << "  \"search_calls\": " << s.search_calls << ",\n"
      << "  \"search_overrides\": " << s.search_overrides << ",\n"
      << "  \"search_override_rate\": " << s.search_override_rate << ",\n"
      << "  \"search_voi_skips\": " << s.search_voi_skips << ",\n"
      << "  \"search_voi_skip_rate\": " << s.search_voi_skip_rate << ",\n"
      << "  \"search_oorasu_calls\": " << s.search_oorasu_calls << ",\n"
      << "  \"search_oorasu_rate\": " << s.search_oorasu_rate << ",\n"
      << "  \"search_stratified_calls\": " << s.search_stratified_calls << ",\n"
      << "  \"search_stratified_rate\": " << s.search_stratified_rate << ",\n"
      << "  \"search_cont_policy_fracs\": [" << s.search_cont_policy_fracs[0] << ","
      << s.search_cont_policy_fracs[1] << "," << s.search_cont_policy_fracs[2] << "],\n"
      << "  \"search_ms_mean\": " << s.search_ms_mean << ",\n"
      << "  \"search_ms_p95\": " << s.search_ms_p95 << ",\n"
      << "  \"search_ms_max\": " << s.search_ms_max << ",\n"
      << "  \"search_confirm_eb_mean\": " << s.search_confirm_eb_mean << ",\n"
      << "  \"search_sparta_z_mean\": " << s.search_sparta_z_mean << ",\n"
      << "  \"raw_mean_rank\": " << s.raw_mean_rank << ",\n"
      << "  \"raw_mean_rank_se\": " << s.raw_mean_rank_se << ",\n"
      << "  \"raw_pt_7d\": " << s.raw_pt_7d << ",\n"
      << "  \"raw_pt_7d_se\": " << s.raw_pt_7d_se << ",\n"
      << "  \"raw_arena_pl_raw\": " << s.raw_arena_pl_raw << ",\n"
      << "  \"raw_arena_pl_raw_se\": " << s.raw_arena_pl_raw_se << ",\n"
      << "  \"dir_1v3\": ";
    emit_block(s.dir_1v3);
    f << ",\n  \"dir_3v1_opp\": ";
    emit_block(s.dir_3v1_opp);
    auto emit_dbl_vec = [&](const char* key, const std::vector<double>& vec) {
        f << ",\n  \"" << key << "\": [";
        for (Sz i = 0U; i < vec.size(); ++i) {
            if (i > 0U) {
                f << ",";
            }
            f << vec[i];
        }
        f << "]";
    };
    if (!s.quad_pl120_net.empty()) {
        emit_dbl_vec("quad_pl120_net", s.quad_pl120_net);
    }
    if (!s.quad_raw_pl120_net.empty()) {
        emit_dbl_vec("quad_raw_pl120_net", s.quad_raw_pl120_net);
    }
    f << "\n}\n";
}

}  // namespace

V72EvalSummary run_v72_paired_eval(const V72EvalConfig& cfg) {
    if (cfg.games <= 0 || cfg.batch_games <= 0) {
        throw std::invalid_argument("run_v72_paired_eval: games and batch_games must be > 0");
    }
    const int dir_games = cfg.bidirectional ? std::max(4, (cfg.games + 1) / 2) : cfg.games;
    const int dir_quads = std::max(1, (dir_games + 3) / 4);
    const int wave_quads = std::max(1, std::min(dir_quads, (cfg.batch_games + 3) / 4));
    const int B = wave_quads * 4;
    const bool need_v71 = (cfg.cand_type == "v71" || cfg.opp_type == "v71");
    const bool need_v72 = (cfg.cand_type == "v72" || cfg.opp_type == "v72");
    const bool cand_is_hydra = (cfg.cand_type == "v71" || cfg.cand_type == "v72");
    const bool opp_is_hydra = (cfg.opp_type == "v71" || cfg.opp_type == "v72");

    mahcu::TableSet tables_owner{};
    std::string tbl_err;
    if (!mahcu::load_tables(cfg.assets_dir, tables_owner, tbl_err)) {
        throw std::runtime_error("run_v72_paired_eval: load_tables failed: " + tbl_err);
    }
    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    ecfg.crn_round_wall_key = true;
    mahcu::CudaBatch batch(tables_owner.view, ecfg, B, cfg.seed, false);

    const int cap_cands = B * 64;
    EvalSlotModel cand_m, opp_m;
    cand_m.init(
        cfg.cand_type,
        cfg.cand_arch,
        cfg.cand_ckpt,
        cfg.cand_fp32,
        cfg.cand_prec,
        B,
        cap_cands,
        cfg.seed + 7ULL
    );
    opp_m.init(
        cfg.opp_type,
        cfg.opp_arch,
        cfg.opp_ckpt,
        cfg.opp_fp32,
        cfg.opp_prec,
        B,
        cap_cands,
        cfg.seed + 31ULL
    );
    const bool need_events = (cand_m.family == "v72" && cand_m.v72_cfg.enable_event_gru) ||
        (opp_m.family == "v72" && opp_m.v72_cfg.enable_event_gru);

    EvalBuffers buf;
    buf.allocate(B, need_v71, need_v72, cand_is_hydra, opp_is_hydra, cfg.use_aivat);
    cudaStream_t stream = nullptr;
    ck(cudaStreamCreate(&stream), "eval stream");

    // Optional Rung 1..4 candidate search engine (only allocated when cfg.search_rung > 0)
    std::unique_ptr<V72ModelParams> s_privq;
    std::unique_ptr<BNetV72Params> s_bnet;
    std::unique_ptr<V72ModelParams> s_fast;
    std::unique_ptr<V72SearchR34Engine> s_eng;
    std::vector<mahcu::LaneRolloutMeta> h_meta;
    std::vector<std::uint8_t> h_lc;
    std::vector<std::uint8_t> h_latched;
    std::vector<std::int32_t> h_merged_act;
    std::vector<mahcu::State> h_states;
    if (cfg.search_rung > 0) {
        if (cand_m.family != "v72") {
            throw std::invalid_argument(
                "run_v72_paired_eval: --search-rung >= 1 requires --cand-type v72"
            );
        }
        if (cfg.cand_privq_ckpt.empty()) {
            throw std::invalid_argument(
                "run_v72_paired_eval: --search-rung >= 1 requires --cand-privq <ckpt> (or "
                "__synthetic__)"
            );
        }
        if (cfg.search_rung >= 2 && cfg.cand_bnet_ckpt.empty()) {
            throw std::invalid_argument(
                "run_v72_paired_eval: --search-rung >= 2 requires --cand-bnet <ckpt> (or "
                "__synthetic__)"
            );
        }
        if (cfg.search_rung >= 4 && cfg.cand_fast_ckpt.empty()) {
            throw std::invalid_argument(
                "run_v72_paired_eval: --search-rung >= 4 requires --cand-fast <ckpt> (or "
                "__synthetic__)"
            );
        }
        V72ModelConfig q_cfg = v72_privq_config_from_names(cfg.cand_privq_arch, cfg.cand_arch);
        q_cfg.enable_dist_q_rank4 = cfg.dist_q_rank4;
        s_privq = std::make_unique<V72ModelParams>();
        s_privq->allocate_and_init(q_cfg, cfg.seed + 41ULL, false);
        if (cfg.cand_privq_ckpt != "__synthetic__") {
            s_privq->load_safetensors(cfg.cand_privq_ckpt, false);
        }
        BNetV72Config b_cfg{};
        b_cfg.enc_width = cand_m.v72_cfg.width;
        if (cfg.search_rung >= 2) {
            s_bnet = std::make_unique<BNetV72Params>();
            s_bnet->allocate_and_init(b_cfg, cfg.seed + 43ULL);
            if (cfg.cand_bnet_ckpt != "__synthetic__") {
                s_bnet->load_safetensors(cfg.cand_bnet_ckpt);
            }
        }
        const V72ModelConfig f_cfg = v72_fast_config_from_names(
            cfg.cand_fast_arch,
            cand_m.v72_cfg,
            !cfg.cand_fast_ckpt.empty() && cfg.cand_fast_ckpt == cfg.cand_ckpt
        );
        if (cfg.search_rung >= 4) {
            s_fast = std::make_unique<V72ModelParams>();
            s_fast->allocate_and_init(f_cfg, cfg.seed + 47ULL, false);
            if (cfg.cand_fast_ckpt != "__synthetic__") {
                s_fast->load_safetensors(cfg.cand_fast_ckpt, false);
            }
        }
        const int kw = std::max({1, cfg.search_worlds, cfg.search_screen_worlds});
        const int rl = std::max({kw, 256, 2 * cfg.search_confirm_worlds});
        s_eng = std::make_unique<V72SearchR34Engine>();
        s_eng->init(cand_m.v72_cfg, q_cfg, b_cfg, f_cfg, tables_owner, kw, rl);
        h_meta.resize(static_cast<Sz>(B));
        h_lc.resize(static_cast<Sz>(B));
        h_latched.resize(static_cast<Sz>(B));
        h_merged_act.resize(static_cast<Sz>(B));
        h_states.resize(static_cast<Sz>(B));
    }

    std::vector<U64> h_seeds(static_cast<Sz>(B));
    std::vector<std::uint8_t> h_ranks(static_cast<Sz>(B));
    std::vector<std::int32_t> h_scores(static_cast<Sz>(B));
    std::vector<mahcu::AivatLaneState> h_aivat(cfg.use_aivat ? static_cast<Sz>(B) : 0U);
    const float inv_t_c = (cfg.cand_temp > 1.0e-4F) ? (1.0F / cfg.cand_temp) : 0.0F;
    const float inv_t_o = (cfg.opp_temp > 1.0e-4F) ? (1.0F / cfg.opp_temp) : 0.0F;
    U64 rng_tick = 0ULL;

    struct SearchStatsAccum {
        std::uint64_t calls = 0ULL;
        std::uint64_t overrides = 0ULL;
        std::uint64_t voi_skips = 0ULL;
        std::uint64_t oorasu_calls = 0ULL;
        std::uint64_t stratified_calls = 0ULL;
        std::uint64_t cont_counts[3] = {0ULL, 0ULL, 0ULL};
        double ms_sum = 0.0;
        double ms_max = 0.0;
        double confirm_eb_sum = 0.0;
        double sparta_z_sum = 0.0;
        std::vector<double> ms_samples;
    } search_acc{};

    auto run_direction = [&](bool swap_seats) -> std::vector<QuadEvalRecord> {
        std::vector<QuadEvalRecord> out;
        out.reserve(static_cast<Sz>(dir_quads));
        int quads_done = 0;
        while (quads_done < dir_quads) {
            const int active_quads = std::min(wave_quads, dir_quads - quads_done);
            for (int q = 0; q < wave_quads; ++q) {
                const U64 qseed =
                    eval_quad_seed(cfg.seed, quads_done + q + 1, swap_seats, cfg.indep_dir_seeds);
                for (int s = 0; s < 4; ++s) {
                    h_seeds[static_cast<Sz>(q * 4 + s)] = qseed;
                }
            }
            ck(cudaMemcpyAsync(
                   buf.lane_seeds,
                   h_seeds.data(),
                   static_cast<Sz>(B) * sizeof(U64),
                   cudaMemcpyHostToDevice,
                   stream
               ),
               "eval h2d seeds");
            batch.reset_with_seeds_async(buf.lane_seeds, stream);
            mahcu::fast::DeviceBatch fast_fb{};
            mahcu::Tables fast_tbl{};
            batch.get_fast_device_handles(&fast_fb, &fast_tbl);
            ck(cudaMemsetAsync(buf.latched_done, 0, static_cast<Sz>(B), stream), "eval zero latch");
            if (cfg.use_aivat) {
                batch.aivat_reset_async(buf.aivat_states, nullptr, stream);
                batch.aivat_observe_post_step_async(buf.aivat_states, stream);
            }

            constexpr int kMaxEvalTicks = 4096;
            for (int tick = 0; tick < kMaxEvalTicks; ++tick) {
                batch.extract_lane_rollout_meta_async(buf.meta, B, stream);
                if (need_v72) {
                    mahcu::PacketV72DenseViews pv{};
                    pv.tok_v71_bf16 = buf.tok71_bf16;
                    pv.desc_i8 = buf.desc_dense;
                    pv.tok_v72_pub_bf16 = buf.tok72_pub_bf16;
                    pv.events_u32 = need_events ? buf.events_u32 : nullptr;
                    pv.event_lens = need_events ? buf.event_lens : nullptr;
                    batch.encode_packet_v72_dense_async(pv, stream);
                } else if (need_v71) {
                    mahcu::PacketV71DenseViews pv{};
                    pv.tokens_bf16 = buf.tok71_bf16;
                    pv.desc_i8 = buf.desc_dense;
                    batch.encode_packet_v71_dense_async(pv, stream);
                }

                ck(cudaMemsetAsync(buf.d_counters, 0, 6U * sizeof(U32), stream), "eval zero ctrs");
                const unsigned int blk_b = static_cast<unsigned int>((B + 255) / 256);
                v72_eval_latch_outcomes_kernel<<<blk_b, 256U, 0U, stream>>>(
                    {buf.meta,
                     fast_fb.hot,
                     buf.cand_act,
                     buf.opp_act,
                     nullptr,
                     buf.latched_done,
                     buf.final_rank,
                     buf.final_score,
                     buf.d_counters + 0,
                     need_events ? buf.event_lens : nullptr,
                     buf.d_counters + 1,
                     buf.cand_lane_mask,
                     buf.opp_lane_mask,
                     buf.cand_active_lanes,
                     buf.d_counters + 2,
                     buf.opp_active_lanes,
                     buf.d_counters + 3,
                     (s_eng != nullptr) ? buf.lc : nullptr,
                     B,
                     swap_seats ? 1 : 0}
                );

                const unsigned int cmp_blks = static_cast<unsigned int>((B + 3) / 4);
                if (cand_is_hydra) {
                    v72_eval_compact_desc_kernel<<<cmp_blks, 128U, 0U, stream>>>(
                        {buf.desc_dense,
                         buf.cand_desc_compact,
                         buf.cand_offsets,
                         buf.cand_lc,
                         (s_eng != nullptr) ? buf.lc : nullptr,
                         buf.cand_active_lanes,
                         buf.d_counters + 2,
                         buf.d_counters + 4,
                         B,
                         buf.cap_cands}
                    );
                }
                if (opp_is_hydra) {
                    v72_eval_compact_desc_kernel<<<cmp_blks, 128U, 0U, stream>>>(
                        {buf.desc_dense,
                         buf.opp_desc_compact,
                         buf.opp_offsets,
                         buf.opp_lc,
                         nullptr,
                         buf.opp_active_lanes,
                         buf.d_counters + 3,
                         buf.d_counters + 5,
                         B,
                         buf.cap_cands}
                    );
                }

                ck(cudaMemcpyAsync(
                       buf.h_u32_pinned,
                       buf.d_counters,
                       6U * sizeof(U32),
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "eval d2h ctrs");
                ck(cudaStreamSynchronize(stream), "eval sync tick");
                if (buf.h_u32_pinned[0] >= static_cast<U32>(B)) {
                    break;
                }
                const int active_evlen = std::max(
                    1,
                    std::min<int>(kV72MaxEvents, static_cast<int>(buf.h_u32_pinned[1]))
                );
                const int cand_act_n = static_cast<int>(buf.h_u32_pinned[2]);
                const int opp_act_n = static_cast<int>(buf.h_u32_pinned[3]);
                const int cand_tc =
                    static_cast<int>(std::min<U32>(buf.h_u32_pinned[4], buf.cap_cands));
                const int opp_tc =
                    static_cast<int>(std::min<U32>(buf.h_u32_pinned[5], buf.cap_cands));

                ++rng_tick;
                const U32 cand_stream =
                    make_v72_rng_stream(V72RngDomain::Eval, 0, swap_seats ? 2 : 0);
                const U32 opp_stream =
                    make_v72_rng_stream(V72RngDomain::Eval, 0, swap_seats ? 3 : 1);
                cand_m.infer_actions(
                    batch,
                    buf,
                    {buf.cand_lane_mask,
                     buf.cand_active_lanes,
                     buf.cand_desc_compact,
                     buf.cand_offsets,
                     buf.cand_lc,
                     cand_act_n,
                     cand_tc,
                     active_evlen,
                     inv_t_c,
                     rng_tick,
                     cfg.seed,
                     cand_stream,
                     buf.cand_logits,
                     buf.cand_act},
                    stream
                );
                opp_m.infer_actions(
                    batch,
                    buf,
                    {buf.opp_lane_mask,
                     buf.opp_active_lanes,
                     buf.opp_desc_compact,
                     buf.opp_offsets,
                     buf.opp_lc,
                     opp_act_n,
                     opp_tc,
                     active_evlen,
                     inv_t_o,
                     rng_tick,
                     cfg.seed,
                     opp_stream,
                     buf.opp_logits,
                     buf.opp_act},
                    stream
                );
                v72_eval_merge_actions_kernel<<<blk_b, 256U, 0U, stream>>>(
                    {buf.meta, nullptr, buf.cand_act, buf.opp_act, buf.merged_act,
                     nullptr,  nullptr, nullptr,      nullptr,     nullptr,
                     nullptr,  nullptr, nullptr,      nullptr,     nullptr,
                     nullptr,  nullptr, nullptr,      B,           swap_seats ? 1 : 0}
                );

                if (s_eng != nullptr) {
                    ck(cudaMemcpyAsync(
                           h_meta.data(),
                           buf.meta,
                           static_cast<Sz>(B) * sizeof(mahcu::LaneRolloutMeta),
                           cudaMemcpyDeviceToHost,
                           stream
                       ),
                       "eval s meta");
                    ck(cudaMemcpyAsync(
                           h_lc.data(),
                           buf.lc,
                           static_cast<Sz>(B),
                           cudaMemcpyDeviceToHost,
                           stream
                       ),
                       "eval s lc");
                    ck(cudaMemcpyAsync(
                           h_latched.data(),
                           buf.latched_done,
                           static_cast<Sz>(B),
                           cudaMemcpyDeviceToHost,
                           stream
                       ),
                       "eval s latch");
                    ck(cudaMemcpyAsync(
                           h_merged_act.data(),
                           buf.merged_act,
                           static_cast<Sz>(B) * sizeof(std::int32_t),
                           cudaMemcpyDeviceToHost,
                           stream
                       ),
                       "eval s act");
                    ck(cudaStreamSynchronize(stream), "eval s sync");
                    auto is_cand_lane = [&](int g) -> bool {
                        const bool eq =
                            (static_cast<int>(h_meta[static_cast<Sz>(g)].current_player) & 3) ==
                            (g & 3);
                        return eq != swap_seats;
                    };
                    bool any_cand = false;
                    for (int g = 0; g < B; ++g) {
                        if (h_latched[static_cast<Sz>(g)] == 0U && h_lc[static_cast<Sz>(g)] > 1U &&
                            is_cand_lane(g)) {
                            any_cand = true;
                            break;
                        }
                    }
                    if (any_cand) {
                        batch.download_states_on_stream(h_states.data(), stream);
                        ck(cudaStreamSynchronize(stream), "eval s dl");
                        for (int g = 0; g < B; ++g) {
                            if (h_latched[static_cast<Sz>(g)] == 0U &&
                                h_lc[static_cast<Sz>(g)] > 1U && is_cand_lane(g)) {
                                V72SearchR34Config scfg{};
                                scfg.rung = static_cast<V72Rung>(std::clamp(cfg.search_rung, 0, 4));
                                scfg.num_worlds = cfg.search_worlds;
                                scfg.rollout_depth = cfg.search_depth;
                                scfg.tau = cfg.search_tau;
                                if (cfg.search_oorasu_tau >= 0.0F) {
                                    scfg.oorasu_tau = cfg.search_oorasu_tau;
                                }
                                scfg.use_sparta_guard = cfg.search_sparta_guard;
                                scfg.sparta_z = cfg.search_sparta_z;
                                scfg.uma_lambda = cfg.uma_lambda;
                                scfg.utility_mode = cfg.utility_mode;
                                scfg.screen_worlds = cfg.search_screen_worlds;
                                scfg.confirm_worlds = cfg.search_confirm_worlds;
                                scfg.enable_policy_portfolio = cfg.search_policy_portfolio;
                                scfg.rng_seed = rng_tick ^
                                    (static_cast<U64>(g) * static_cast<U64>(0x9E3779B97F4A7C15ULL));
                                const auto t_s0 = std::chrono::steady_clock::now();
                                const auto sr = s_eng->search_state(
                                    *cand_m.v72,
                                    s_privq.get(),
                                    s_bnet.get(),
                                    s_fast.get(),
                                    h_states[static_cast<Sz>(g)],
                                    scfg,
                                    stream
                                );
                                const double s_ms = std::chrono::duration<double, std::milli>(
                                                        std::chrono::steady_clock::now() - t_s0
                                )
                                                        .count();
                                const std::int32_t prior_act = h_merged_act[static_cast<Sz>(g)];
                                h_merged_act[static_cast<Sz>(g)] = sr.base.best_mahcu_action;
                                ++search_acc.calls;
                                if (sr.base.best_mahcu_action != prior_act) {
                                    ++search_acc.overrides;
                                }
                                if (sr.voi_skipped) {
                                    ++search_acc.voi_skips;
                                }
                                if (sr.oorasu_active) {
                                    ++search_acc.oorasu_calls;
                                }
                                if (sr.stratified_used) {
                                    ++search_acc.stratified_calls;
                                }
                                const int cpol = std::clamp(sr.best_continuation_policy, 0, 2);
                                ++search_acc.cont_counts[cpol];
                                search_acc.ms_sum += s_ms;
                                search_acc.ms_max = std::max(search_acc.ms_max, s_ms);
                                search_acc.confirm_eb_sum +=
                                    static_cast<double>(sr.confirm_eb_lower);
                                search_acc.sparta_z_sum +=
                                    static_cast<double>(sr.sparta_z_vs_prior);
                                if (search_acc.ms_samples.size() < 262144U) {
                                    search_acc.ms_samples.push_back(s_ms);
                                }
                            }
                        }
                        ck(cudaMemcpyAsync(
                               buf.merged_act,
                               h_merged_act.data(),
                               static_cast<Sz>(B) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice,
                               stream
                           ),
                           "eval s h2d");
                    }
                }
                if (cfg.use_aivat) {
                    batch.aivat_pre_action_ura_async(buf.merged_act, buf.aivat_states, stream);
                }
                batch.step_cohort_async(buf.merged_act, stream, true);
                if (cfg.use_aivat) {
                    batch.aivat_observe_post_step_async(buf.aivat_states, stream);
                }
            }

            ck(cudaMemcpyAsync(
                   h_ranks.data(),
                   buf.final_rank,
                   static_cast<Sz>(B),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "eval d2h ranks");
            ck(cudaMemcpyAsync(
                   h_scores.data(),
                   buf.final_score,
                   static_cast<Sz>(B) * sizeof(std::int32_t),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "eval d2h scores");
            if (cfg.use_aivat) {
                ck(cudaMemcpyAsync(
                       h_aivat.data(),
                       buf.aivat_states,
                       static_cast<Sz>(B) * sizeof(mahcu::AivatLaneState),
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "eval d2h aivat");
            }
            ck(cudaStreamSynchronize(stream), "eval sync wave");

            for (int q = 0; q < active_quads; ++q) {
                QuadEvalRecord rec{};
                for (int r = 0; r < 4; ++r) {
                    rec.p[r] = 0.0;
                }
                double sc = 0.0;
                for (int s = 0; s < 4; ++s) {
                    const Sz idx = static_cast<Sz>(q * 4 + s);
                    const int rk = std::min(3, static_cast<int>(h_ranks[idx]));
                    rec.p[rk] += 0.25;
                    sc += static_cast<double>(h_scores[idx]);
                    if (cfg.use_aivat) {
                        for (int c = 0; c < mahcu::kAivatChannels; ++c) {
                            rec.cv[c] += 0.25 * static_cast<double>(h_aivat[idx].accum[c]);
                        }
                    }
                }
                rec.mean_score = sc * 0.25;
                out.push_back(rec);
            }
            quads_done += active_quads;
        }
        return out;
    };

    const auto t_start = std::chrono::steady_clock::now();
    const auto quads_1v3 = run_direction(false);
    std::vector<QuadEvalRecord> quads_3v1_opp;
    if (cfg.bidirectional) {
        quads_3v1_opp = run_direction(true);
    }
    (void)cudaStreamDestroy(stream);
    const double sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

    V72EvalSummary sum{};
    sum.bidirectional = cfg.bidirectional;
    auto rates_to_pl120 = [](const std::array<double, 4>& p) -> double {
        return 90.0 * p[0] + 50.0 * p[1] - 10.0 * p[2] - 130.0 * p[3];
    };
    if (cfg.bidirectional) {
        std::vector<std::array<double, 4>> adj_net_rates;
        std::vector<std::array<double, 4>> raw_net_rates;
        const EvalMetricsBlock net = combine_bidirectional_quads(
            quads_1v3,
            quads_3v1_opp,
            static_cast<double>(cfg.uma_lambda),
            cfg.use_aivat,
            &sum.dir_1v3,
            &sum.dir_3v1_opp,
            &adj_net_rates,
            &raw_net_rates,
            cfg.indep_dir_seeds
        );
        copy_block_to_summary(net, sum);
        sum.quad_pl120_net.reserve(adj_net_rates.size());
        for (const auto& p : adj_net_rates) {
            sum.quad_pl120_net.push_back(rates_to_pl120(p));
        }
        sum.quad_raw_pl120_net.reserve(raw_net_rates.size());
        for (const auto& p : raw_net_rates) {
            sum.quad_raw_pl120_net.push_back(rates_to_pl120(p));
        }
    } else {
        std::vector<std::array<double, 4>> adj_1v3_rates;
        const EvalMetricsBlock s1 = summarize_eval_quads(
            quads_1v3,
            static_cast<double>(cfg.uma_lambda),
            cfg.use_aivat,
            &adj_1v3_rates
        );
        sum.dir_1v3 = s1;
        copy_block_to_summary(s1, sum);
        sum.quad_pl120_net.reserve(adj_1v3_rates.size());
        for (const auto& p : adj_1v3_rates) {
            sum.quad_pl120_net.push_back(rates_to_pl120(p));
        }
        sum.quad_raw_pl120_net.reserve(quads_1v3.size());
        for (const auto& q : quads_1v3) {
            sum.quad_raw_pl120_net.push_back(
                90.0 * q.p[0] + 50.0 * q.p[1] - 10.0 * q.p[2] - 130.0 * q.p[3]
            );
        }
    }
    sum.wall_sec = sec;
    sum.games_per_sec = (sec > 1.0e-9) ? (static_cast<double>(sum.games_completed) / sec) : 0.0;
    if (search_acc.calls > 0ULL) {
        const double inv_c = 1.0 / static_cast<double>(search_acc.calls);
        sum.search_calls = search_acc.calls;
        sum.search_overrides = search_acc.overrides;
        sum.search_voi_skips = search_acc.voi_skips;
        sum.search_oorasu_calls = search_acc.oorasu_calls;
        sum.search_stratified_calls = search_acc.stratified_calls;
        for (int i = 0; i < 3; ++i) {
            sum.search_cont_policy_counts[i] = search_acc.cont_counts[i];
            sum.search_cont_policy_fracs[i] =
                static_cast<double>(search_acc.cont_counts[i]) * inv_c;
        }
        sum.search_override_rate = static_cast<double>(search_acc.overrides) * inv_c;
        sum.search_voi_skip_rate = static_cast<double>(search_acc.voi_skips) * inv_c;
        sum.search_oorasu_rate = static_cast<double>(search_acc.oorasu_calls) * inv_c;
        sum.search_stratified_rate = static_cast<double>(search_acc.stratified_calls) * inv_c;
        sum.search_ms_mean = search_acc.ms_sum * inv_c;
        sum.search_ms_max = search_acc.ms_max;
        sum.search_confirm_eb_mean = search_acc.confirm_eb_sum * inv_c;
        sum.search_sparta_z_mean = search_acc.sparta_z_sum * inv_c;
        if (!search_acc.ms_samples.empty()) {
            std::ranges::sort(search_acc.ms_samples);
            const Sz idx95 = std::min(
                search_acc.ms_samples.size() - 1U,
                static_cast<Sz>(
                    std::ceil(0.95 * static_cast<double>(search_acc.ms_samples.size())) - 1.0
                )
            );
            sum.search_ms_p95 = search_acc.ms_samples[idx95];
        }
    }
    if (!cfg.json_out.empty()) {
        write_eval_json(cfg.json_out, cfg, sum);
    }
    return sum;
}

}  // namespace hydra3::v72
