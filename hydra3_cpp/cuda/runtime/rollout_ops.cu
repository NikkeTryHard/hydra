#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/token_pack.cuh"
#include "hydra3/config.hpp"
#include "hydra3/kernels.cuh"
#include "hydra3/slot_layout.hpp"

namespace hydra3::kernels {

namespace {

constexpr unsigned int kFullMask = 0xFFFFFFFFU;
constexpr int kSampleWarpsPerBlock = 4;
constexpr int kSampleBlockThreads = kSampleWarpsPerBlock * 32;
constexpr std::size_t kTokenElems =
    static_cast<std::size_t>(kTokenCount) * static_cast<std::size_t>(kTokenWidth);  // 1872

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

__global__ void reset_turn_stage_kernel(
    std::uint32_t* __restrict__ d_turn_dec,
    std::uint32_t* __restrict__ d_turn_act,
    std::uint32_t* __restrict__ d_turn_active,
    std::uint8_t* __restrict__ turn_legal_count,
    int games
) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i == 0) {
        if (d_turn_dec != nullptr) {
            *d_turn_dec = 0U;
        }
        if (d_turn_act != nullptr) {
            *d_turn_act = 0U;
        }
        if (d_turn_active != nullptr) {
            *d_turn_active = 0U;
        }
    }
    if (i < games && turn_legal_count != nullptr) {
        turn_legal_count[i] = 0U;
    }
}

// One warp handles game lane g. It computes an exact softmax and argmax over the
// ragged FP32 logits, writes the external action id for mahcu::step_cohort_async,
// and records the per-turn behaviour outputs: chosen_idx, old_logp, and old_value.
__global__ void __launch_bounds__(kSampleBlockThreads) ragged_sample_or_argmax_f32_kernel(
    const float* __restrict__ logits_f32,
    const float* __restrict__ values_f32,
    const std::int8_t* __restrict__ desc_i8,
    const std::uint32_t* __restrict__ offsets,
    const std::uint8_t* __restrict__ legal_count,
    const std::int32_t* __restrict__ turn_dec_map,
    std::int32_t* __restrict__ out_ext_actions,
    std::uint8_t* __restrict__ out_chosen_idx,
    float* __restrict__ out_old_logp,
    float* __restrict__ out_old_value,
    const std::uint64_t* __restrict__ d_rng_seed,
    const std::uint32_t* __restrict__ d_step_counter,
    bool greedy,
    int games,
    int critic_classes,
    float ppo_lambda
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * kSampleWarpsPerBlock + warp;

    if (g >= games) {
        return;
    }
    const std::int32_t dec = turn_dec_map[g];
    if (dec < 0) {
        if (lane == 0) {
            out_ext_actions[g] = -1;
        }
        return;
    }
    const std::uint32_t off = offsets[dec];
    const int lc = static_cast<int>(legal_count[dec]);
    if (lc <= 0) {
        if (lane == 0) {
            out_ext_actions[g] = -1;
        }
        return;
    }

    float z0 = -INFINITY;
    float local_max = -INFINITY;
    int local_arg = lc;
    for (int k = lane; k < lc; k += 32) {
        const float z = logits_f32[off + static_cast<std::uint32_t>(k)];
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
    const int argmax_k = (local_arg < lc) ? local_arg : 0;

    float total_sum = 0.0f;
    int chosen = argmax_k;
    if (lc <= 32) {
        // Fast path (99.9%+ of Riichi turns): single warp-parallel inclusive scan
        // computes both the softmax normalizer and the sampling CDF with zero SMEM.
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
                const std::uint64_t rng_seed = (d_rng_seed != nullptr) ? *d_rng_seed : 0ULL;
                const std::uint32_t step = (d_step_counter != nullptr) ? *d_step_counter : 0U;
                target = uniform_open01(rng_seed, step, static_cast<std::uint32_t>(g)) * total_sum;
            }
            target = __shfl_sync(kFullMask, target, 0);
            const unsigned int hit = __ballot_sync(kFullMask, (lane < lc) && (cdf >= target));
            chosen = (hit != 0U) ? (__ffs(static_cast<int>(hit)) - 1) : (lc - 1);
        }
    } else {
        float local_sum = 0.0f;
        for (int k = lane; k < lc; k += 32) {
            const float z = (k == lane) ? z0 : logits_f32[off + static_cast<std::uint32_t>(k)];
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
                const std::uint64_t rng_seed = (d_rng_seed != nullptr) ? *d_rng_seed : 0ULL;
                const std::uint32_t step = (d_step_counter != nullptr) ? *d_step_counter : 0U;
                target = uniform_open01(rng_seed, step, static_cast<std::uint32_t>(g)) * total_sum;
            }
            target = __shfl_sync(kFullMask, target, 0);
            float prefix = 0.0f;
            chosen = lc - 1;
            for (int base = 0; base < lc; base += 32) {
                const int k = base + lane;
                float cdf = 0.0f;
                if (k < lc) {
                    const float z =
                        (k == lane) ? z0 : logits_f32[off + static_cast<std::uint32_t>(k)];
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
    if (lane == 0) {
        const std::size_t desc_row =
            (static_cast<std::size_t>(off) + static_cast<std::size_t>(chosen)) *
            static_cast<std::size_t>(kActionWidth);
        out_ext_actions[g] = static_cast<std::int32_t>(desc_i8[desc_row]);
        if (out_chosen_idx != nullptr) {
            out_chosen_idx[dec] = static_cast<std::uint8_t>(chosen);
        }
        if (out_old_logp != nullptr) {
            const float zc =
                (chosen < 32) ? zc_shfl : logits_f32[off + static_cast<std::uint32_t>(chosen)];
            out_old_logp[dec] = zc - (mx + logf(total_sum));
        }
        if (out_old_value != nullptr && values_f32 != nullptr) {
            if (critic_classes == 4) {
                const std::size_t base = static_cast<std::size_t>(dec) * 4U;
                const float v0 = values_f32[base + 0U];
                const float v1 = values_f32[base + 1U];
                const float v2 = values_f32[base + 2U];
                const float v3 = values_f32[base + 3U];
                const float mx_v = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
                const float e0 = expf(v0 - mx_v);
                const float e1 = expf(v1 - mx_v);
                const float e2 = expf(v2 - mx_v);
                const float e3 = expf(v3 - mx_v);
                const float inv_sv = 1.0f / (e0 + e1 + e2 + e3);
                const float p0 = e0 * inv_sv;
                const float p1 = e1 * inv_sv;
                const float p3 = e3 * inv_sv;
                out_old_value[dec] = (6.0f * p0 + 3.0f * p1 - ppo_lambda * p3) * (1.0f / 6.0f);
            } else {
                out_old_value[dec] = values_f32[dec];
            }
        }
    }
}

__global__ void increment_u32_kernel(std::uint32_t* __restrict__ ptr) {
    *ptr = *ptr + 1U;
}

__global__ void reserve_archive_span_kernel(
    const std::uint32_t* __restrict__ d_turn_dec,
    const std::uint32_t* __restrict__ d_turn_act,
    std::uint32_t* __restrict__ d_ep_dec,
    std::uint32_t* __restrict__ d_ep_act,
    std::uint32_t* __restrict__ d_bases
) {
    const std::uint32_t n_dec = *d_turn_dec;
    const std::uint32_t n_act = *d_turn_act;
    d_bases[0] = (n_dec > 0U) ? atomicAdd(d_ep_dec, n_dec) : *d_ep_dec;
    d_bases[1] = (n_act > 0U) ? atomicAdd(d_ep_act, n_act) : *d_ep_act;
}

// Copy turn tokens and per-decision metadata into EpisodeArchive in 16-byte vectors.
__global__ void copy_turn_decisions_to_archive_kernel(
    const TurnStageViews src,
    const EpisodeAppendViews dst
) {
    const std::uint32_t n_dec = *src.d_dec_count;
    const std::uint32_t dec_base = dst.d_scratch_bases[0];
    const std::uint32_t act_base = dst.d_scratch_bases[1];
    const std::uint32_t b = blockIdx.x;
    if (b >= n_dec) {
        return;
    }
    const std::uint32_t dst_dec = dec_base + b;
    if (dst_dec >= dst.cap_dec) {
        return;
    }
    if (dst.tokens_packed != nullptr) {
        detail::pack_token_block_bf16_to_816b(
            src.tokens + static_cast<std::size_t>(b) * kTokenElems,
            dst.tokens_packed + static_cast<std::size_t>(dst_dec) * detail::kPackedTokenBytes
        );
    } else {
        // The 1,872 u16 values come to 3,744 bytes, which is exactly 234 uint4 vectors.
        constexpr std::size_t kTokenUint4s = (kTokenElems * sizeof(std::uint16_t)) / sizeof(uint4);
        const auto* src_tok =
            reinterpret_cast<const uint4*>(src.tokens + static_cast<std::size_t>(b) * kTokenElems);
        auto* dst_tok =
            reinterpret_cast<uint4*>(dst.tokens + static_cast<std::size_t>(dst_dec) * kTokenElems);
        for (std::size_t i = threadIdx.x; i < kTokenUint4s; i += blockDim.x) {
            dst_tok[i] = src_tok[i];
        }
    }
    if (threadIdx.x == 0) {
        const std::uint16_t out_slot = static_cast<std::uint16_t>(src.slot[b] + dst.slot_offset);
        dst.offsets[dst_dec] = act_base + src.offsets[b];
        dst.legal_count[dst_dec] = src.legal_count[b];
        dst.slot[dst_dec] = out_slot;
        dst.seat[dst_dec] = src.seat[b];
        if (dst.prev_dec != nullptr && dst.d_traj_head != nullptr) {
            const std::uint32_t traj_id =
                static_cast<std::uint32_t>(out_slot) * 4U + static_cast<std::uint32_t>(src.seat[b]);
            dst.prev_dec[dst_dec] = dst.d_traj_head[traj_id];
            dst.d_traj_head[traj_id] = static_cast<std::int32_t>(dst_dec);
        }
        if (dst.round_id != nullptr && src.round_id != nullptr) {
            dst.round_id[dst_dec] = src.round_id[b];
        }
        if (dst.step_flags != nullptr && src.step_flags != nullptr) {
            dst.step_flags[dst_dec] = src.step_flags[b];
        }
        if (dst.max_readout != nullptr && src.max_readout != nullptr) {
            dst.max_readout[dst_dec] = src.max_readout[b];
        }
        if (dst.chosen_idx != nullptr && src.chosen_idx != nullptr) {
            dst.chosen_idx[dst_dec] = src.chosen_idx[b];
        }
        if (dst.old_logp != nullptr && src.old_logp != nullptr) {
            dst.old_logp[dst_dec] = src.old_logp[b];
        }
        if (dst.old_value != nullptr && src.old_value != nullptr) {
            dst.old_value[dst_dec] = src.old_value[b];
        }
    }
}

__global__ void copy_turn_descs_to_archive_kernel(
    const TurnStageViews src,
    const EpisodeAppendViews dst
) {
    const std::uint32_t n_act = *src.d_act_count;
    const std::uint32_t act_base = dst.d_scratch_bases[1];
    const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_act) {
        return;
    }
    const std::uint32_t dst_row = act_base + idx;
    if (dst_row >= dst.cap_act) {
        return;
    }
    const auto* src_v = reinterpret_cast<const uint4*>(src.desc_i8);
    auto* dst_v = reinterpret_cast<uint4*>(dst.desc_i8);
    dst_v[dst_row] = src_v[idx];
}

// Paired evaluation partition: split the active turn decisions by focal seat,
// where the seat is the slot number modulo four. Both count buffers have shape
// [n_dec, n_act]: d_cand_counts for the candidate side and d_ref_counts for the
// reference side. Optional forced-move bypass (bypass_flags bit 0 = cand,
// bit 1 = ref) writes the single legal external action id directly into
// out_ext_actions[slot] when legal_count == 1, skipping the neural net cleanly.
__global__ void eval_partition_turn_kernel(
    const std::uint16_t* __restrict__ turn_slot,
    const std::uint8_t* __restrict__ turn_seat,
    const std::uint8_t* __restrict__ turn_legal,
    const std::uint32_t* __restrict__ turn_offsets,
    const std::int8_t* __restrict__ turn_desc_i8,
    const std::uint32_t* __restrict__ d_turn_dec,
    std::int32_t* __restrict__ cand_dec_ids,
    std::uint32_t* __restrict__ cand_offsets,
    std::uint8_t* __restrict__ cand_legal,
    std::uint32_t* __restrict__ d_cand_counts,
    std::int32_t* __restrict__ ref_dec_ids,
    std::uint32_t* __restrict__ ref_offsets,
    std::uint8_t* __restrict__ ref_legal,
    std::uint32_t* __restrict__ d_ref_counts,
    std::int32_t* __restrict__ out_ext_actions,
    std::uint32_t bypass_flags,
    std::uint32_t* __restrict__ d_cand_stats,
    std::uint32_t* __restrict__ d_ref_stats
) {
    const std::uint32_t n_dec = *d_turn_dec;
    const std::uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_dec) {
        return;
    }
    const std::uint16_t slot = turn_slot[d];
    const std::uint8_t seat = turn_seat[d];
    const std::uint8_t lc = turn_legal[d];
    const bool is_cand = (seat == static_cast<std::uint8_t>(slot & 3U));
    const bool bypass = is_cand ? ((bypass_flags & 1U) != 0U) : ((bypass_flags & 2U) != 0U);
    if (bypass && lc == 1U && out_ext_actions != nullptr && turn_offsets != nullptr &&
        turn_desc_i8 != nullptr) {
        const std::size_t row =
            static_cast<std::size_t>(turn_offsets[d]) * static_cast<std::size_t>(kActionWidth);
        out_ext_actions[slot] = static_cast<std::int32_t>(turn_desc_i8[row]);
        std::uint32_t* st = is_cand ? d_cand_stats : d_ref_stats;
        if (st != nullptr) {
            using E = EvalSideStatSlot;
            const int kind = static_cast<int>(turn_desc_i8[row + 1U]);
            if (kind == 9) {
                atomicAdd(&st[slot_idx(E::Ron)], 1U);
            } else if (kind == 10) {
                atomicAdd(&st[slot_idx(E::Tsumo)], 1U);
            }
        }
        return;
    }
    if (is_cand) {
        const std::uint32_t out_i = atomicAdd(&d_cand_counts[0], 1U);
        const std::uint32_t out_a = atomicAdd(&d_cand_counts[1], static_cast<std::uint32_t>(lc));
        cand_dec_ids[out_i] = static_cast<std::int32_t>(d);
        cand_offsets[out_i] = out_a;
        cand_legal[out_i] = lc;
    } else {
        const std::uint32_t out_i = atomicAdd(&d_ref_counts[0], 1U);
        const std::uint32_t out_a = atomicAdd(&d_ref_counts[1], static_cast<std::uint32_t>(lc));
        ref_dec_ids[out_i] = static_cast<std::int32_t>(d);
        ref_offsets[out_i] = out_a;
        ref_legal[out_i] = lc;
    }
}

__global__ void eval_gather_subset_kernel(
    const std::uint16_t* __restrict__ turn_tokens,
    const std::int8_t* __restrict__ turn_desc_i8,
    const std::uint32_t* __restrict__ turn_offsets,
    const std::int32_t* __restrict__ sub_dec_ids,
    const std::uint32_t* sub_offsets,
    const std::uint8_t* sub_legal,
    std::uint32_t* pad_offsets_out,
    std::uint8_t* pad_legal_out,
    const std::uint32_t* __restrict__ d_sub_count,
    std::uint16_t* __restrict__ sub_tokens,
    std::int8_t* __restrict__ sub_desc_i8,
    int sub_n_or_buck,
    int max_acts
) {
    const int i = static_cast<int>(blockIdx.x);
    if (i >= sub_n_or_buck) {
        return;
    }
    const int sub_n = (d_sub_count != nullptr) ? static_cast<int>(*d_sub_count) : sub_n_or_buck;
    constexpr std::size_t kTokenUint4s = (kTokenElems * sizeof(std::uint16_t)) / sizeof(uint4);
    auto* dst_t = reinterpret_cast<uint4*>(sub_tokens + static_cast<std::size_t>(i) * kTokenElems);
    if (i >= sub_n) {
        const uint4 z = make_uint4(0U, 0U, 0U, 0U);
        for (std::size_t k = threadIdx.x; k < kTokenUint4s; k += blockDim.x) {
            dst_t[k] = z;
        }
        if (threadIdx.x == 0U && pad_legal_out != nullptr && pad_offsets_out != nullptr) {
            pad_legal_out[i] = 0U;
            pad_offsets_out[i] = 0U;
        }
        return;
    }
    const int src_dec = sub_dec_ids[i];
    const auto* src_t = reinterpret_cast<const uint4*>(
        turn_tokens + static_cast<std::size_t>(src_dec) * kTokenElems
    );
    for (std::size_t k = threadIdx.x; k < kTokenUint4s; k += blockDim.x) {
        dst_t[k] = src_t[k];
    }
    const std::uint32_t src_off = turn_offsets[src_dec];
    const std::uint32_t dst_off = sub_offsets[i];
    const int lc = static_cast<int>(sub_legal[i]);
    const auto* src_d = reinterpret_cast<const uint4*>(turn_desc_i8);
    auto* dst_d = reinterpret_cast<uint4*>(sub_desc_i8);
    const std::uint32_t cap_act =
        (max_acts > 0) ? static_cast<std::uint32_t>(max_acts) : 0xFFFFFFFFU;
    for (int k = static_cast<int>(threadIdx.x); k < lc; k += static_cast<int>(blockDim.x)) {
        const std::uint32_t dst_row = dst_off + static_cast<std::uint32_t>(k);
        if (dst_row < cap_act) {
            dst_d[dst_row] = src_d[src_off + static_cast<std::uint32_t>(k)];
        }
    }
}

__global__ void __launch_bounds__(kSampleBlockThreads) eval_argmax_scatter_kernel(
    const float* __restrict__ sub_logits,
    const std::int8_t* __restrict__ sub_desc_i8,
    const std::int32_t* __restrict__ sub_dec_ids,
    const std::uint32_t* __restrict__ sub_offsets,
    const std::uint8_t* __restrict__ sub_legal,
    const std::uint16_t* __restrict__ turn_slot,
    const std::uint32_t* __restrict__ d_sub_count,
    std::int32_t* __restrict__ out_ext_actions,
    std::uint32_t* __restrict__ d_side_stats,
    int sub_n_or_buck
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int i = static_cast<int>(blockIdx.x) * kSampleWarpsPerBlock + warp;
    const int sub_n = (d_sub_count != nullptr) ? static_cast<int>(*d_sub_count) : sub_n_or_buck;
    if (i >= sub_n || i >= sub_n_or_buck) {
        return;
    }
    const std::uint32_t off = sub_offsets[i];
    const int lc = static_cast<int>(sub_legal[i]);
    if (lc <= 0) {
        return;
    }
    float best_v = -INFINITY;
    int best_k = lc;
    int best_kind = -1;
    unsigned int lf = 0U;
    for (int k = lane; k < lc; k += 32) {
        const float z = sub_logits[off + static_cast<std::uint32_t>(k)];
        const int kind =
            static_cast<int>(sub_desc_i8
                                 [(static_cast<std::size_t>(off) + static_cast<std::size_t>(k)) *
                                      static_cast<std::size_t>(kActionWidth) +
                                  1U]);
        if (z > best_v || (z == best_v && k < best_k)) {
            best_v = z;
            best_k = k;
            best_kind = kind;
        }
        if (kind == 1 || kind == 2) {
            lf |= 1U;
        } else if (kind == 3) {
            lf |= 2U;
        } else if (kind == 4 || kind == 5 || kind == 6) {
            lf |= 4U;
        } else if (kind == 0) {
            lf |= 8U;
        }
    }
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const float ov = __shfl_xor_sync(kFullMask, best_v, stride);
        const int ok = __shfl_xor_sync(kFullMask, best_k, stride);
        const int okind = __shfl_xor_sync(kFullMask, best_kind, stride);
        if (ov > best_v || (ov == best_v && ok < best_k)) {
            best_v = ov;
            best_k = ok;
            best_kind = okind;
        }
        lf |= __shfl_xor_sync(kFullMask, lf, stride);
    }
    if (lane == 0) {
        if (best_k >= lc) {
            best_k = 0;
        }
        const int src_dec = sub_dec_ids[i];
        const int g = static_cast<int>(turn_slot[src_dec]);
        const std::size_t row = (static_cast<std::size_t>(off) + static_cast<std::size_t>(best_k)) *
            static_cast<std::size_t>(kActionWidth);
        out_ext_actions[g] = static_cast<std::int32_t>(sub_desc_i8[row]);
        if (d_side_stats != nullptr) {
            using E = EvalSideStatSlot;
            const int chosen_kind =
                (best_kind >= 0) ? best_kind : static_cast<int>(sub_desc_i8[row + 1U]);
            if (chosen_kind == 9) {
                atomicAdd(&d_side_stats[slot_idx(E::Ron)], 1U);
            } else if (chosen_kind == 10) {
                atomicAdd(&d_side_stats[slot_idx(E::Tsumo)], 1U);
            }
            if (lc > 1) {
                atomicAdd(&d_side_stats[slot_idx(E::DecNonForced)], 1U);
                if (chosen_kind == 1) {
                    atomicAdd(&d_side_stats[slot_idx(E::Tedashi)], 1U);
                } else if (chosen_kind == 2) {
                    atomicAdd(&d_side_stats[slot_idx(E::Tsumogiri)], 1U);
                } else if (chosen_kind == 0) {
                    atomicAdd(&d_side_stats[slot_idx(E::Pass)], 1U);
                }
                if ((lf & 4U) != 0U && (lf & 8U) != 0U) {
                    atomicAdd(&d_side_stats[slot_idx(E::CallOpp)], 1U);
                    if (chosen_kind >= 4 && chosen_kind <= 6) {
                        atomicAdd(&d_side_stats[slot_idx(E::CallTake)], 1U);
                    }
                }
                if ((lf & 1U) != 0U && (lf & 2U) != 0U) {
                    atomicAdd(&d_side_stats[slot_idx(E::RiichiOpp)], 1U);
                    if (chosen_kind == 3) {
                        atomicAdd(&d_side_stats[slot_idx(E::RiichiTake)], 1U);
                    }
                }
            }
        }
    }
}

}  // namespace

void launch_reset_turn_stage(
    std::uint32_t* d_turn_dec,
    std::uint32_t* d_turn_act,
    std::uint32_t* d_turn_active,
    std::uint8_t* turn_legal_count,
    int games,
    cudaStream_t stream
) {
    const int n = (games > 0) ? games : 1;
    constexpr unsigned int kThreads = 256U;
    reset_turn_stage_kernel<<<static_cast<unsigned int>((n + 255) / 256), kThreads, 0, stream>>>(
        d_turn_dec,
        d_turn_act,
        d_turn_active,
        turn_legal_count,
        games
    );
}

void launch_ragged_sample_or_argmax_f32(
    const float* logits_f32,
    const float* values_f32,
    const std::int8_t* desc_i8,
    const std::uint32_t* offsets,
    const std::uint8_t* legal_count,
    const std::int32_t* turn_dec_map,
    std::int32_t* out_ext_actions,
    std::uint8_t* out_chosen_idx,
    float* out_old_logp,
    float* out_old_value,
    const std::uint64_t* d_rng_seed,
    std::uint32_t* d_step_counter,
    bool greedy,
    int games,
    cudaStream_t stream,
    int critic_classes,
    float ppo_lambda
) {
    if (games <= 0) {
        return;
    }
    const unsigned int blocks =
        (static_cast<unsigned int>(games) + static_cast<unsigned int>(kSampleWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kSampleWarpsPerBlock);
    ragged_sample_or_argmax_f32_kernel<<<blocks, kSampleBlockThreads, 0, stream>>>(
        logits_f32,
        values_f32,
        desc_i8,
        offsets,
        legal_count,
        turn_dec_map,
        out_ext_actions,
        out_chosen_idx,
        out_old_logp,
        out_old_value,
        d_rng_seed,
        d_step_counter,
        greedy,
        games,
        critic_classes,
        ppo_lambda
    );
    if (d_step_counter != nullptr) {
        increment_u32_kernel<<<1, 1, 0, stream>>>(d_step_counter);
    }
}

void launch_append_turn_to_archive(
    const TurnStageViews& src,
    const EpisodeAppendViews& dst,
    int max_games,
    int max_turn_acts,
    cudaStream_t stream
) {
    if (max_games <= 0 || max_turn_acts <= 0) {
        return;
    }
    reserve_archive_span_kernel<<<1, 1, 0, stream>>>(
        src.d_dec_count,
        src.d_act_count,
        dst.d_dec_cursor,
        dst.d_act_cursor,
        dst.d_scratch_bases
    );
    copy_turn_decisions_to_archive_kernel<<<
        static_cast<unsigned int>(max_games),
        256U,
        0,
        stream>>>(src, dst);
    constexpr unsigned int kThreads = 256U;
    copy_turn_descs_to_archive_kernel<<<
        static_cast<unsigned int>((max_turn_acts + 255) / 256),
        kThreads,
        0,
        stream>>>(src, dst);
}

void launch_eval_partition_turn_bypass_forced(
    const std::uint16_t* turn_slot,
    const std::uint8_t* turn_seat,
    const std::uint8_t* turn_legal,
    const std::uint32_t* turn_offsets,
    const std::int8_t* turn_desc_i8,
    const std::uint32_t* d_turn_dec,
    std::int32_t* cand_dec_ids,
    std::uint32_t* cand_offsets,
    std::uint8_t* cand_legal,
    std::uint32_t* d_cand_counts,
    std::int32_t* ref_dec_ids,
    std::uint32_t* ref_offsets,
    std::uint8_t* ref_legal,
    std::uint32_t* d_ref_counts,
    std::int32_t* out_ext_actions,
    std::uint32_t bypass_flags,
    int max_games,
    cudaStream_t stream,
    std::uint32_t* d_cand_stats,
    std::uint32_t* d_ref_stats
) {
    if (max_games <= 0) {
        return;
    }
    (void)cudaMemsetAsync(d_cand_counts, 0, 2U * sizeof(std::uint32_t), stream);
    (void)cudaMemsetAsync(d_ref_counts, 0, 2U * sizeof(std::uint32_t), stream);
    constexpr unsigned int kThreads = 256U;
    eval_partition_turn_kernel<<<
        static_cast<unsigned int>((max_games + 255) / 256),
        kThreads,
        0,
        stream>>>(
        turn_slot,
        turn_seat,
        turn_legal,
        turn_offsets,
        turn_desc_i8,
        d_turn_dec,
        cand_dec_ids,
        cand_offsets,
        cand_legal,
        d_cand_counts,
        ref_dec_ids,
        ref_offsets,
        ref_legal,
        d_ref_counts,
        out_ext_actions,
        bypass_flags,
        d_cand_stats,
        d_ref_stats
    );
}

void launch_eval_partition_turn(
    const std::uint16_t* turn_slot,
    const std::uint8_t* turn_seat,
    const std::uint8_t* turn_legal,
    const std::uint32_t* d_turn_dec,
    std::int32_t* cand_dec_ids,
    std::uint32_t* cand_offsets,
    std::uint8_t* cand_legal,
    std::uint32_t* d_cand_counts,
    std::int32_t* ref_dec_ids,
    std::uint32_t* ref_offsets,
    std::uint8_t* ref_legal,
    std::uint32_t* d_ref_counts,
    int max_games,
    cudaStream_t stream
) {
    launch_eval_partition_turn_bypass_forced(
        turn_slot,
        turn_seat,
        turn_legal,
        nullptr,
        nullptr,
        d_turn_dec,
        cand_dec_ids,
        cand_offsets,
        cand_legal,
        d_cand_counts,
        ref_dec_ids,
        ref_offsets,
        ref_legal,
        d_ref_counts,
        nullptr,
        0U,
        max_games,
        stream
    );
}

void launch_eval_gather_subset_device(
    const std::uint16_t* turn_tokens,
    const std::int8_t* turn_desc_i8,
    const std::uint32_t* turn_offsets,
    const std::int32_t* sub_dec_ids,
    std::uint32_t* sub_offsets,
    std::uint8_t* sub_legal,
    const std::uint32_t* d_sub_count,
    std::uint16_t* sub_tokens,
    std::int8_t* sub_desc_i8,
    int b_buck,
    int max_acts,
    cudaStream_t stream
) {
    if (b_buck <= 0) {
        return;
    }
    eval_gather_subset_kernel<<<static_cast<unsigned int>(b_buck), 128U, 0, stream>>>(
        turn_tokens,
        turn_desc_i8,
        turn_offsets,
        sub_dec_ids,
        sub_offsets,
        sub_legal,
        sub_offsets,
        sub_legal,
        d_sub_count,
        sub_tokens,
        sub_desc_i8,
        b_buck,
        max_acts
    );
}

void launch_eval_gather_subset(
    const std::uint16_t* turn_tokens,
    const std::int8_t* turn_desc_i8,
    const std::uint32_t* turn_offsets,
    const std::int32_t* sub_dec_ids,
    const std::uint32_t* sub_offsets,
    const std::uint8_t* sub_legal,
    std::uint16_t* sub_tokens,
    std::int8_t* sub_desc_i8,
    int sub_n,
    cudaStream_t stream
) {
    if (sub_n <= 0) {
        return;
    }
    eval_gather_subset_kernel<<<static_cast<unsigned int>(sub_n), 128U, 0, stream>>>(
        turn_tokens,
        turn_desc_i8,
        turn_offsets,
        sub_dec_ids,
        sub_offsets,
        sub_legal,
        nullptr,
        nullptr,
        nullptr,
        sub_tokens,
        sub_desc_i8,
        sub_n,
        0
    );
}

void launch_eval_argmax_scatter_device(
    const float* sub_logits,
    const std::int8_t* sub_desc_i8,
    const std::int32_t* sub_dec_ids,
    const std::uint32_t* sub_offsets,
    const std::uint8_t* sub_legal,
    const std::uint16_t* turn_slot,
    const std::uint32_t* d_sub_count,
    std::int32_t* out_ext_actions,
    int b_buck,
    cudaStream_t stream,
    std::uint32_t* d_side_stats
) {
    if (b_buck <= 0) {
        return;
    }
    const unsigned int blocks =
        (static_cast<unsigned int>(b_buck) + static_cast<unsigned int>(kSampleWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kSampleWarpsPerBlock);
    eval_argmax_scatter_kernel<<<blocks, kSampleBlockThreads, 0, stream>>>(
        sub_logits,
        sub_desc_i8,
        sub_dec_ids,
        sub_offsets,
        sub_legal,
        turn_slot,
        d_sub_count,
        out_ext_actions,
        d_side_stats,
        b_buck
    );
}

void launch_eval_argmax_scatter(
    const float* sub_logits,
    const std::int8_t* sub_desc_i8,
    const std::int32_t* sub_dec_ids,
    const std::uint32_t* sub_offsets,
    const std::uint8_t* sub_legal,
    const std::uint16_t* turn_slot,
    std::int32_t* out_ext_actions,
    int sub_n,
    cudaStream_t stream
) {
    launch_eval_argmax_scatter_device(
        sub_logits,
        sub_desc_i8,
        sub_dec_ids,
        sub_offsets,
        sub_legal,
        turn_slot,
        nullptr,
        out_ext_actions,
        sub_n,
        stream
    );
}

}  // namespace hydra3::kernels
