#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "detail/token_pack.cuh"
#include "hydra3/kernels.cuh"
#include "hydra3/league.hpp"

namespace hydra3 {

namespace {

constexpr unsigned int kFullMask = 0xFFFFFFFFU;
constexpr int kWarpsPerBlock = 4;
constexpr int kWarpBlockThreads = kWarpsPerBlock * 32;
constexpr std::size_t kTokenElems =
    static_cast<std::size_t>(kTokenCount) * static_cast<std::size_t>(kTokenWidth);

int next_pow2_clamped(int v, int lo, int hi) {
    int p = lo;
    while (p < v && p < hi) {
        p <<= 1;
    }
    return std::min(p, hi);
}

bool same_model_config(const ModelConfig& a, const ModelConfig& b) noexcept {
    return a.width == b.width && a.depth == b.depth && a.heads == b.heads && a.ff == b.ff &&
        a.scorer == b.scorer && a.critic_classes == b.critic_classes &&
        a.gated_attn == b.gated_attn && a.attn_res == b.attn_res;
}

__device__ __forceinline__ float uniform_open01(
    std::uint64_t seed,
    std::uint32_t step,
    std::uint32_t lane_id
) {
    std::uint64_t x = seed ^ (static_cast<std::uint64_t>(step) * 0x9E3779B97F4A7C15ULL) ^
        (static_cast<std::uint64_t>(lane_id) * 0xBF58476D1CE4E5B9ULL);
    x ^= x >> 30U;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27U;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31U;
    const std::uint32_t bits = static_cast<std::uint32_t>(x >> 40U);
    return (static_cast<float>(bits) + 0.5f) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ int warp_sample_or_argmax_logits(
    const float* __restrict__ sub_logits,
    std::uint32_t off,
    int lc,
    bool greedy,
    std::uint64_t rng_seed,
    std::uint32_t step,
    std::uint32_t slot_id,
    int lane,
    float& out_logp
) {
    float z0 = -INFINITY;
    float local_max = -INFINITY;
    int local_arg = lc;
    for (int k = lane; k < lc; k += 32) {
        const float z = sub_logits[off + static_cast<std::uint32_t>(k)];
        if (k == lane) {
            z0 = z;
        }
        if (z > local_max || (z == local_max && k < local_arg)) {
            local_max = z;
            local_arg = k;
        }
    }
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const float other_max = __shfl_xor_sync(kFullMask, local_max, stride);
        const int other_arg = __shfl_xor_sync(kFullMask, local_arg, stride);
        if (other_max > local_max || (other_max == local_max && other_arg < local_arg)) {
            local_max = other_max;
            local_arg = other_arg;
        }
    }
    const float mx = local_max;
    int chosen = local_arg;
    float total_sum = 0.0f;

    if (lc <= 32) {
        float cdf = (lane < lc) ? expf(z0 - mx) : 0.0f;
#pragma unroll
        for (int stride = 1; stride < 32; stride <<= 1) {
            const float prev = __shfl_up_sync(kFullMask, cdf, stride);
            if (lane >= stride) {
                cdf += prev;
            }
        }
        total_sum = __shfl_sync(kFullMask, cdf, 31);
        if (!greedy && lc > 1) {
            float target = 0.0f;
            if (lane == 0) {
                target = uniform_open01(rng_seed, step, slot_id) * total_sum;
            }
            target = __shfl_sync(kFullMask, target, 0);
            const unsigned int hit = __ballot_sync(kFullMask, (lane < lc) && (cdf >= target));
            chosen = (hit != 0U) ? (__ffs(static_cast<int>(hit)) - 1) : (lc - 1);
        }
    } else {
        float local_sum = 0.0f;
        for (int k = lane; k < lc; k += 32) {
            const float z = (k == lane) ? z0 : sub_logits[off + static_cast<std::uint32_t>(k)];
            local_sum += expf(z - mx);
        }
#pragma unroll
        for (int stride = 16; stride > 0; stride >>= 1) {
            local_sum += __shfl_xor_sync(kFullMask, local_sum, stride);
        }
        total_sum = local_sum;
        if (!greedy && lc > 1) {
            float target = 0.0f;
            if (lane == 0) {
                target = uniform_open01(rng_seed, step, slot_id) * total_sum;
            }
            target = __shfl_sync(kFullMask, target, 0);
            float prefix = 0.0f;
            chosen = lc - 1;
            for (int base = 0; base < lc; base += 32) {
                const int k = base + lane;
                float cdf = 0.0f;
                if (k < lc) {
                    const float z =
                        (k == lane) ? z0 : sub_logits[off + static_cast<std::uint32_t>(k)];
                    cdf = expf(z - mx);
                }
#pragma unroll
                for (int stride = 1; stride < 32; stride <<= 1) {
                    const float prev = __shfl_up_sync(kFullMask, cdf, stride);
                    if (lane >= stride) {
                        cdf += prev;
                    }
                }
                const float total_cdf = prefix + cdf;
                const unsigned int hit =
                    __ballot_sync(kFullMask, (k < lc) && (total_cdf >= target));
                if (hit != 0U) {
                    chosen = base + (__ffs(static_cast<int>(hit)) - 1);
                    break;
                }
                prefix += __shfl_sync(kFullMask, cdf, 31);
            }
        }
    }

    const float zc_shfl = __shfl_sync(kFullMask, z0, chosen & 31);
    const float zc = (chosen < 32) ? zc_shfl : sub_logits[off + static_cast<std::uint32_t>(chosen)];
    out_logp = zc - (mx + logf(total_sum));
    return chosen;
}

__global__ void __launch_bounds__(kWarpBlockThreads) league_sample_and_append_kernel(
    const float* __restrict__ sub_logits,
    const float* __restrict__ sub_values,
    const std::int8_t* __restrict__ sub_desc_i8,
    const std::int32_t* __restrict__ sub_dec_ids,
    const std::uint32_t* __restrict__ sub_offsets,
    const std::uint8_t* __restrict__ sub_legal,
    const std::uint16_t* __restrict__ turn_slot,
    std::int32_t* __restrict__ out_ext_actions,
    std::uint8_t* __restrict__ out_chosen,
    float* __restrict__ out_old_logp,
    float* __restrict__ out_old_value,
    std::uint64_t rng_seed,
    std::uint32_t step,
    int n_cand,
    int critic_classes,
    float ppo_lambda
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int i = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp;
    if (i >= n_cand) {
        return;
    }
    const std::uint32_t off = sub_offsets[i];
    const int lc = static_cast<int>(sub_legal[i]);
    if (lc <= 0) {
        return;
    }
    const int src_dec = sub_dec_ids[i];
    const std::uint16_t slot = turn_slot[src_dec];
    float old_logp = 0.0f;
    const int chosen = warp_sample_or_argmax_logits(
        sub_logits,
        off,
        lc,
        false,
        rng_seed,
        step,
        static_cast<std::uint32_t>(slot),
        lane,
        old_logp
    );
    if (lane == 0) {
        const std::size_t row = (static_cast<std::size_t>(off) + static_cast<std::size_t>(chosen)) *
            static_cast<std::size_t>(kActionWidth);
        out_ext_actions[slot] = static_cast<std::int32_t>(sub_desc_i8[row]);
        if (out_chosen != nullptr) {
            out_chosen[i] = static_cast<std::uint8_t>(chosen);
        }
        if (out_old_logp != nullptr) {
            out_old_logp[i] = old_logp;
        }
        if (out_old_value != nullptr && sub_values != nullptr) {
            if (critic_classes == 4) {
                const std::size_t base = static_cast<std::size_t>(i) * 4U;
                const float v0 = sub_values[base + 0U];
                const float v1 = sub_values[base + 1U];
                const float v2 = sub_values[base + 2U];
                const float v3 = sub_values[base + 3U];
                const float mx_v = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
                const float e0 = expf(v0 - mx_v);
                const float e1 = expf(v1 - mx_v);
                const float e2 = expf(v2 - mx_v);
                const float e3 = expf(v3 - mx_v);
                const float inv_sv = 1.0f / (e0 + e1 + e2 + e3);
                const float p0 = e0 * inv_sv;
                const float p1 = e1 * inv_sv;
                const float p3 = e3 * inv_sv;
                out_old_value[i] = (6.0f * p0 + 3.0f * p1 - ppo_lambda * p3) * (1.0f / 6.0f);
            } else {
                out_old_value[i] = sub_values[i];
            }
        }
    }
}

__global__ void reserve_league_span_kernel(
    std::uint32_t n_cand,
    std::uint32_t a_cand,
    std::uint32_t* __restrict__ d_ep_dec,
    std::uint32_t* __restrict__ d_ep_act,
    std::uint32_t* __restrict__ d_bases
) {
    d_bases[0] = (n_cand > 0U) ? atomicAdd(d_ep_dec, n_cand) : *d_ep_dec;
    d_bases[1] = (a_cand > 0U) ? atomicAdd(d_ep_act, a_cand) : *d_ep_act;
}

__global__ void league_append_cand_to_archive_kernel(
    const mahcu::CompactArchiveViews turn_src,
    const std::int32_t* __restrict__ cand_ids,
    const std::uint32_t* __restrict__ cand_off,
    const std::uint8_t* __restrict__ cand_lc,
    const std::int8_t* __restrict__ cand_desc_i8,
    const std::uint8_t* __restrict__ cand_chosen,
    const float* __restrict__ cand_old_logp,
    const float* __restrict__ cand_old_value,
    const kernels::EpisodeAppendViews dst,
    const std::uint32_t* __restrict__ d_bases,
    int n_cand
) {
    const int i = static_cast<int>(blockIdx.x);
    if (i >= n_cand) {
        return;
    }
    const std::uint32_t dst_dec = d_bases[0] + static_cast<std::uint32_t>(i);
    if (dst_dec >= dst.cap_dec) {
        return;
    }
    const std::uint32_t act_base = d_bases[1];
    const int src_dec = cand_ids[i];

    if (dst.tokens_packed != nullptr) {
        kernels::detail::pack_token_block_bf16_to_816b(
            turn_src.tokens + static_cast<std::size_t>(src_dec) * kTokenElems,
            dst.tokens_packed +
                static_cast<std::size_t>(dst_dec) * kernels::detail::kPackedTokenBytes
        );
    } else {
        constexpr std::size_t kTokenUint4s = (kTokenElems * sizeof(std::uint16_t)) / sizeof(uint4);
        const auto* src_tok = reinterpret_cast<const uint4*>(
            turn_src.tokens + static_cast<std::size_t>(src_dec) * kTokenElems
        );
        auto* dst_tok =
            reinterpret_cast<uint4*>(dst.tokens + static_cast<std::size_t>(dst_dec) * kTokenElems);
        for (std::size_t k = threadIdx.x; k < kTokenUint4s; k += blockDim.x) {
            dst_tok[k] = src_tok[k];
        }
    }

    const int lc = static_cast<int>(cand_lc[i]);
    const std::uint32_t c_off = cand_off[i];
    const std::uint32_t dst_off = act_base + c_off;
    const auto* src_d = reinterpret_cast<const uint4*>(cand_desc_i8);
    auto* dst_d = reinterpret_cast<uint4*>(dst.desc_i8);
    for (int k = static_cast<int>(threadIdx.x); k < lc; k += static_cast<int>(blockDim.x)) {
        const std::uint32_t out_row = dst_off + static_cast<std::uint32_t>(k);
        if (out_row < dst.cap_act) {
            dst_d[out_row] = src_d[c_off + static_cast<std::uint32_t>(k)];
        }
    }

    if (threadIdx.x == 0U) {
        const std::uint16_t out_slot =
            static_cast<std::uint16_t>(turn_src.slot[src_dec] + dst.slot_offset);
        const std::uint8_t seat = turn_src.seat[src_dec];
        dst.offsets[dst_dec] = dst_off;
        dst.legal_count[dst_dec] = cand_lc[i];
        dst.slot[dst_dec] = out_slot;
        dst.seat[dst_dec] = seat;
        if (dst.round_id != nullptr && turn_src.round_id != nullptr) {
            dst.round_id[dst_dec] = turn_src.round_id[src_dec];
        }
        if (dst.step_flags != nullptr && turn_src.step_flags != nullptr) {
            dst.step_flags[dst_dec] = turn_src.step_flags[src_dec];
        }
        if (dst.max_readout != nullptr && turn_src.max_readout != nullptr) {
            dst.max_readout[dst_dec] = turn_src.max_readout[src_dec];
        }
        if (dst.chosen_idx != nullptr && cand_chosen != nullptr) {
            dst.chosen_idx[dst_dec] = cand_chosen[i];
        }
        if (dst.old_logp != nullptr && cand_old_logp != nullptr) {
            dst.old_logp[dst_dec] = cand_old_logp[i];
        }
        if (dst.old_value != nullptr && cand_old_value != nullptr) {
            dst.old_value[dst_dec] = cand_old_value[i];
        }
        if (dst.prev_dec != nullptr && dst.d_traj_head != nullptr) {
            const std::uint32_t traj_id =
                static_cast<std::uint32_t>(out_slot) * 4U + static_cast<std::uint32_t>(seat);
            dst.prev_dec[dst_dec] = dst.d_traj_head[traj_id];
            dst.d_traj_head[traj_id] = static_cast<std::int32_t>(dst_dec);
        }
    }
}

__global__ void __launch_bounds__(kWarpBlockThreads) league_sample_scatter_kernel(
    const float* __restrict__ sub_logits,
    const std::int8_t* __restrict__ sub_desc_i8,
    const std::int32_t* __restrict__ sub_dec_ids,
    const std::uint32_t* __restrict__ sub_offsets,
    const std::uint8_t* __restrict__ sub_legal,
    const std::uint16_t* __restrict__ turn_slot,
    std::int32_t* __restrict__ out_ext_actions,
    std::uint64_t rng_seed,
    std::uint32_t step,
    bool greedy,
    int n_ref
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int i = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp;
    if (i >= n_ref) {
        return;
    }
    const std::uint32_t off = sub_offsets[i];
    const int lc = static_cast<int>(sub_legal[i]);
    if (lc <= 0) {
        return;
    }
    const int src_dec = sub_dec_ids[i];
    const std::uint16_t slot = turn_slot[src_dec];
    float unused_lp = 0.0f;
    const int chosen = warp_sample_or_argmax_logits(
        sub_logits,
        off,
        lc,
        greedy,
        rng_seed,
        step,
        static_cast<std::uint32_t>(slot),
        lane,
        unused_lp
    );
    if (lane == 0) {
        const std::size_t row = (static_cast<std::size_t>(off) + static_cast<std::size_t>(chosen)) *
            static_cast<std::size_t>(kActionWidth);
        out_ext_actions[slot] = static_cast<std::int32_t>(sub_desc_i8[row]);
    }
}

}  // namespace

LeagueRolloutCollector::LeagueRolloutCollector(
    const ModelConfig& cfg,
    int max_games,
    int max_turn_acts_per_game
)
    : cfg_(cfg),
      max_games_(max_games),
      ws_games_(std::max(max_games, 16)),
      ws_acts_(std::max(max_games * max_turn_acts_per_game, 128)),
      ws_cand_(cfg, ws_games_, ws_acts_, false) {
    if (max_games_ <= 0 || max_turn_acts_per_game <= 0) {
        throw std::invalid_argument("LeagueRolloutCollector requires positive capacity");
    }
    const auto wg = static_cast<std::size_t>(ws_games_);
    const auto wa = static_cast<std::size_t>(ws_acts_);
    ArenaPlanner p;
    const std::size_t o_tok = p.reserve<std::uint16_t>(wg * kTokenElems);
    const std::size_t o_desc = p.reserve<std::int8_t>(wa * static_cast<std::size_t>(kActionWidth));
    const std::size_t o_off = p.reserve<std::uint32_t>(wg);
    const std::size_t o_lc = p.reserve<std::uint8_t>(wg);
    const std::size_t o_slot = p.reserve<std::uint16_t>(wg);
    const std::size_t o_seat = p.reserve<std::uint8_t>(wg);
    const std::size_t o_rid = p.reserve<std::uint8_t>(wg);
    const std::size_t o_sf = p.reserve<std::uint8_t>(wg);
    const std::size_t o_mr = p.reserve<std::uint8_t>(wg);
    const std::size_t o_map = p.reserve<std::int32_t>(wg);
    const std::size_t o_cur = p.reserve<std::uint32_t>(8U);
    const std::size_t o_c_ids = p.reserve<std::int32_t>(wg);
    const std::size_t o_c_off = p.reserve<std::uint32_t>(wg);
    const std::size_t o_c_lc = p.reserve<std::uint8_t>(wg);
    const std::size_t o_r_ids = p.reserve<std::int32_t>(wg);
    const std::size_t o_r_off = p.reserve<std::uint32_t>(wg);
    const std::size_t o_r_lc = p.reserve<std::uint8_t>(wg);
    const std::size_t o_sub_tok = p.reserve<std::uint16_t>(wg * kTokenElems);
    const std::size_t o_sub_desc =
        p.reserve<std::int8_t>(wa * static_cast<std::size_t>(kActionWidth));
    const std::size_t o_sub_log = p.reserve<float>(wa);
    const std::size_t o_sub_val = p.reserve<float>(wg * 4U);
    const std::size_t o_c_ch = p.reserve<std::uint8_t>(wg);
    const std::size_t o_c_olp = p.reserve<float>(wg);
    const std::size_t o_c_oval = p.reserve<float>(wg);

    arena_.allocate(p.total_bytes(256U));
    arena_.zero_async(nullptr);

    turn_arch_.tokens = arena_.at<std::uint16_t>(o_tok);
    turn_arch_.desc_i8 = arena_.at<std::int8_t>(o_desc);
    turn_arch_.offsets = arena_.at<std::uint32_t>(o_off);
    turn_arch_.legal_count = arena_.at<std::uint8_t>(o_lc);
    turn_arch_.slot = arena_.at<std::uint16_t>(o_slot);
    turn_arch_.seat = arena_.at<std::uint8_t>(o_seat);
    turn_arch_.round_id = arena_.at<std::uint8_t>(o_rid);
    turn_arch_.step_flags = arena_.at<std::uint8_t>(o_sf);
    turn_arch_.max_readout = arena_.at<std::uint8_t>(o_mr);
    turn_arch_.turn_dec_map = arena_.at<std::int32_t>(o_map);
    auto* cur = arena_.at<std::uint32_t>(o_cur);
    turn_arch_.d_dec_cursor = cur + 0;
    turn_arch_.d_act_cursor = cur + 1;
    turn_arch_.d_turn_active = nullptr;
    d_cand_counts_ = cur + 2;
    d_ref_counts_ = cur + 4;
    d_span_bases_ = cur + 6;
    cand_ids_ = arena_.at<std::int32_t>(o_c_ids);
    cand_off_ = arena_.at<std::uint32_t>(o_c_off);
    cand_lc_ = arena_.at<std::uint8_t>(o_c_lc);
    ref_ids_ = arena_.at<std::int32_t>(o_r_ids);
    ref_off_ = arena_.at<std::uint32_t>(o_r_off);
    ref_lc_ = arena_.at<std::uint8_t>(o_r_lc);
    sub_tok_ = arena_.at<std::uint16_t>(o_sub_tok);
    sub_desc_ = arena_.at<std::int8_t>(o_sub_desc);
    sub_log_ = arena_.at<float>(o_sub_log);
    sub_val_ = arena_.at<float>(o_sub_val);
    cand_chosen_ = arena_.at<std::uint8_t>(o_c_ch);
    cand_old_logp_ = arena_.at<float>(o_c_olp);
    cand_old_value_ = arena_.at<float>(o_c_oval);
    cuda_check(
        cudaHostAlloc(
            reinterpret_cast<void**>(&h_counts_),
            4U * sizeof(std::uint32_t),
            cudaHostAllocDefault
        ),
        "league h_counts alloc"
    );
    cuda_check(cudaStreamSynchronize(nullptr), "league ws_cand init sync");
}

LeagueRolloutCollector::~LeagueRolloutCollector() {
    destroy_fwd_graphs();
    if (h_counts_ != nullptr) {
        (void)cudaFreeHost(h_counts_);
        h_counts_ = nullptr;
    }
}

void LeagueRolloutCollector::destroy_fwd_graphs() noexcept {
    for (const auto& entry : fwd_graphs_) {
        if (entry.exec != nullptr) {
            (void)cudaGraphExecDestroy(entry.exec);
        }
    }
    fwd_graphs_.clear();
    cap_cand_ = nullptr;
    cap_opp_ = nullptr;
    cap_ws_ref_ = nullptr;
}

void LeagueRolloutCollector::run_fwd_graphed(
    const PolicyParams& params,
    PolicyForwardWorkspace& ws,
    PolicyRunner& runner,
    const std::uint32_t* off,
    const std::uint8_t* lc,
    int b_buck,
    int a_buck,
    float* val_out,
    bool is_ref,
    cudaStream_t stream
) {
    const std::uint64_t key = (is_ref ? (std::uint64_t{1} << 40U) : std::uint64_t{0}) |
        (static_cast<std::uint64_t>(b_buck) << 20U) | static_cast<std::uint64_t>(a_buck);
    cudaGraphExec_t exec = nullptr;
    for (const auto& entry : fwd_graphs_) {
        if (entry.key == key) {
            exec = entry.exec;
            break;
        }
    }
    if (exec == nullptr) {
        runner.prepare_bf16(params.config(), b_buck, a_buck, stream);
        cudaGraph_t graph = nullptr;
        cuda_check(
            cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            "league fwd capture begin"
        );
        runner.forward_ragged_bf16(
            params,
            ws,
            reinterpret_cast<const __nv_bfloat16*>(sub_tok_),
            sub_desc_,
            off,
            lc,
            b_buck,
            a_buck,
            sub_log_,
            val_out,
            stream
        );
        cuda_check(cudaStreamEndCapture(stream, &graph), "league fwd capture end");
        cuda_check(cudaGraphInstantiate(&exec, graph, 0), "league fwd instantiate");
        (void)cudaGraphDestroy(graph);
        fwd_graphs_.push_back(FwdGraphEntry{key, exec});
    }
    cuda_check(cudaGraphLaunch(exec, stream), "league fwd launch");
}

LeagueRolloutStats LeagueRolloutCollector::collect_cohort(
    mahcu::CudaBatch& batch,
    const PolicyParams& candidate,
    const PolicyParams& opponent,
    PolicyRunner& runner,
    std::uint64_t rng_seed,
    const kernels::EpisodeAppendViews* archive,
    std::int32_t* d_scores4_dst,
    std::uint8_t* d_ranks4_dst,
    float ppo_lambda,
    bool opp_greedy
) {
    const int games = batch.games();
    if (games <= 0 || games > max_games_ || (games % 4) != 0) {
        throw std::invalid_argument(
            "LeagueRolloutCollector::collect_cohort requires 0 < games <= max_games and multiple "
            "of 4"
        );
    }
    if (!has_ws_ref_ || !same_model_config(ws_ref_cfg_, opponent.config())) {
        ws_ref_ =
            std::make_unique<PolicyForwardWorkspace>(opponent.config(), ws_games_, ws_acts_, false);
        cuda_check(cudaStreamSynchronize(nullptr), "league ws_ref init sync");
        ws_ref_cfg_ = opponent.config();
        has_ws_ref_ = true;
    }
    const bool has_arch = (archive != nullptr);
    if (cap_cand_ != candidate.bf16_base() || cap_opp_ != opponent.bf16_base() ||
        cap_ws_ref_ != ws_ref_.get() || cap_has_arch_ != has_arch || cap_fp8_ != runner.use_fp8()) {
        destroy_fwd_graphs();
        cap_cand_ = candidate.bf16_base();
        cap_opp_ = opponent.bf16_base();
        cap_ws_ref_ = ws_ref_.get();
        cap_has_arch_ = has_arch;
        cap_fp8_ = runner.use_fp8();
    }

    mahcu::DeviceViews views = batch.device_views();
    auto* stream = static_cast<cudaStream_t>(views.stream);
    turn_arch_.cap_dec = static_cast<std::uint32_t>(games);
    turn_arch_.cap_act = static_cast<std::uint32_t>(ws_acts_);
    cuda_check(
        cudaMemsetAsync(
            views.ext_actions,
            0,
            static_cast<std::size_t>(games) * sizeof(mahcu::i32),
            stream
        ),
        "league zero ext_actions"
    );

    const auto t0 = std::chrono::steady_clock::now();
    std::uint32_t dec_before = 0U;
    std::uint32_t act_before = 0U;
    if (archive != nullptr) {
        cuda_check(
            cudaMemcpyAsync(
                &dec_before,
                archive->d_dec_cursor,
                sizeof(dec_before),
                cudaMemcpyDeviceToHost,
                stream
            ),
            "league read pre dec"
        );
        cuda_check(
            cudaMemcpyAsync(
                &act_before,
                archive->d_act_cursor,
                sizeof(act_before),
                cudaMemcpyDeviceToHost,
                stream
            ),
            "league read pre act"
        );
        cuda_check(cudaStreamSynchronize(stream), "league sync pre cursors");
    }

    int turns = 0;
    for (int turn = 0; turn < 4096; ++turn) {
        kernels::launch_reset_turn_stage(
            turn_arch_.d_dec_cursor,
            turn_arch_.d_act_cursor,
            nullptr,
            turn_arch_.legal_count,
            games,
            stream
        );
        batch.encode_packet_compact_async(turn_arch_, stream);
        kernels::launch_eval_partition_turn(
            turn_arch_.slot,
            turn_arch_.seat,
            turn_arch_.legal_count,
            turn_arch_.d_dec_cursor,
            cand_ids_,
            cand_off_,
            cand_lc_,
            d_cand_counts_,
            ref_ids_,
            ref_off_,
            ref_lc_,
            d_ref_counts_,
            games,
            stream
        );

        cuda_check(
            cudaMemcpyAsync(
                h_counts_,
                d_cand_counts_,
                4U * sizeof(std::uint32_t),
                cudaMemcpyDeviceToHost,
                stream
            ),
            "league read counts"
        );
        cuda_check(cudaStreamSynchronize(stream), "league sync counts");

        const int n_cand = static_cast<int>(h_counts_[0]);
        const int a_cand = static_cast<int>(h_counts_[1]);
        const int n_ref = static_cast<int>(h_counts_[2]);
        const int a_ref = static_cast<int>(h_counts_[3]);
        if (n_cand == 0 && n_ref == 0) {
            break;
        }
        ++turns;

        auto prep_side = [&](int n_s,
                             int a_s,
                             const PolicyParams& pol,
                             PolicyForwardWorkspace& ws_s,
                             const std::int32_t* ids,
                             const std::uint32_t* off,
                             std::uint8_t* lc,
                             float* val_out,
                             bool is_ref) {
            const int b_buck = next_pow2_clamped(n_s, 16, ws_games_);
            const int a_buck = next_pow2_clamped(std::max(a_s, 1), 128, ws_acts_);
            if (b_buck > n_s) {
                cuda_check(
                    cudaMemsetAsync(lc + n_s, 0, static_cast<std::size_t>(b_buck - n_s), stream),
                    "league zero tail lc"
                );
            }
            kernels::launch_eval_gather_subset(
                turn_arch_.tokens,
                turn_arch_.desc_i8,
                turn_arch_.offsets,
                ids,
                off,
                lc,
                sub_tok_,
                sub_desc_,
                n_s,
                stream
            );
            run_fwd_graphed(pol, ws_s, runner, off, lc, b_buck, a_buck, val_out, is_ref, stream);
            return (static_cast<unsigned int>(n_s) + static_cast<unsigned int>(kWarpsPerBlock) -
                    1U) /
                static_cast<unsigned int>(kWarpsPerBlock);
        };

        if (n_cand > 0) {
            const unsigned int blocks = prep_side(
                n_cand,
                a_cand,
                candidate,
                ws_cand_,
                cand_ids_,
                cand_off_,
                cand_lc_,
                (archive != nullptr) ? sub_val_ : nullptr,
                false
            );
            league_sample_and_append_kernel<<<blocks, kWarpBlockThreads, 0, stream>>>(
                sub_log_,
                (archive != nullptr) ? sub_val_ : nullptr,
                sub_desc_,
                cand_ids_,
                cand_off_,
                cand_lc_,
                turn_arch_.slot,
                views.ext_actions,
                (archive != nullptr) ? cand_chosen_ : nullptr,
                (archive != nullptr) ? cand_old_logp_ : nullptr,
                (archive != nullptr) ? cand_old_value_ : nullptr,
                rng_seed,
                static_cast<std::uint32_t>(turn * 2),
                n_cand,
                candidate.config().critic_classes,
                ppo_lambda
            );
            if (archive != nullptr) {
                reserve_league_span_kernel<<<1U, 1U, 0, stream>>>(
                    static_cast<std::uint32_t>(n_cand),
                    static_cast<std::uint32_t>(a_cand),
                    archive->d_dec_cursor,
                    archive->d_act_cursor,
                    d_span_bases_
                );
                league_append_cand_to_archive_kernel<<<
                    static_cast<unsigned int>(n_cand),
                    256U,
                    0,
                    stream>>>(
                    turn_arch_,
                    cand_ids_,
                    cand_off_,
                    cand_lc_,
                    sub_desc_,
                    cand_chosen_,
                    cand_old_logp_,
                    cand_old_value_,
                    *archive,
                    d_span_bases_,
                    n_cand
                );
            }
        }

        if (n_ref > 0) {
            const unsigned int blocks = prep_side(
                n_ref,
                a_ref,
                opponent,
                *ws_ref_,
                ref_ids_,
                ref_off_,
                ref_lc_,
                nullptr,
                true
            );
            league_sample_scatter_kernel<<<blocks, kWarpBlockThreads, 0, stream>>>(
                sub_log_,
                sub_desc_,
                ref_ids_,
                ref_off_,
                ref_lc_,
                turn_arch_.slot,
                views.ext_actions,
                rng_seed,
                static_cast<std::uint32_t>(turn * 2 + 1),
                opp_greedy,
                n_ref
            );
        }

        batch.step_cohort_async(views.ext_actions, stream);
    }

    std::uint32_t dec_after = dec_before;
    std::uint32_t act_after = act_before;
    if (archive != nullptr) {
        cuda_check(
            cudaMemcpyAsync(
                &dec_after,
                archive->d_dec_cursor,
                sizeof(dec_after),
                cudaMemcpyDeviceToHost,
                stream
            ),
            "league read post dec"
        );
        cuda_check(
            cudaMemcpyAsync(
                &act_after,
                archive->d_act_cursor,
                sizeof(act_after),
                cudaMemcpyDeviceToHost,
                stream
            ),
            "league read post act"
        );
    }

    std::vector<mahcu::u8> h_ranks(static_cast<std::size_t>(games) * 4U);
    if (d_scores4_dst != nullptr && d_ranks4_dst != nullptr) {
        batch.extract_outcomes_async(d_scores4_dst, d_ranks4_dst, stream);
        cuda_check(
            cudaMemcpyAsync(
                h_ranks.data(),
                d_ranks4_dst,
                h_ranks.size(),
                cudaMemcpyDeviceToHost,
                stream
            ),
            "league copy ranks4"
        );
    } else {
        cuda_check(cudaStreamSynchronize(stream), "league sync end");
        std::vector<mahcu::i32> h_sc(static_cast<std::size_t>(games) * 4U);
        batch.download_outcomes(h_sc.data(), h_ranks.data());
    }
    cuda_check(cudaStreamSynchronize(stream), "league sync outcomes");
    const auto t1 = std::chrono::steady_clock::now();

    LeagueRolloutStats stats{};
    stats.turns_executed = turns;
    stats.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    stats.candidate_decisions = (dec_after >= dec_before) ? (dec_after - dec_before) : 0U;
    stats.candidate_candidates = (act_after >= act_before) ? (act_after - act_before) : 0U;
    int sum_rank = 0;
    for (int g = 0; g < games; ++g) {
        const int focal = g & 3;
        const int rk = static_cast<int>(
            h_ranks[static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(focal)]
        );
        if (rk >= 1 && rk <= 4) {
            stats.placements_first_to_fourth[static_cast<std::size_t>(rk - 1)] += 1;
            sum_rank += rk;
        }
    }
    const auto n1 = static_cast<double>(stats.placements_first_to_fourth[0]);
    const auto n2 = static_cast<double>(stats.placements_first_to_fourth[1]);
    const auto n4 = static_cast<double>(stats.placements_first_to_fourth[3]);
    const auto tot = static_cast<double>(
        stats.placements_first_to_fourth[0] + stats.placements_first_to_fourth[1] +
        stats.placements_first_to_fourth[2] + stats.placements_first_to_fourth[3]
    );
    if (tot > 0.0) {
        stats.candidate_mean_rank = static_cast<double>(sum_rank) / tot;
        stats.delta_pt_10d = (90.0 * n1 + 45.0 * n2 - 180.0 * n4) / tot;
    }
    if (stats.placements_first_to_fourth[3] > 0) {
        stats.has_d_star = true;
        stats.d_star_phoenix = (6.0 * n1 + 3.0 * n2) / n4 - 2.0;
    }
    return stats;
}

}  // namespace hydra3
