#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hydra3/config.hpp"
#include "hydra3/kernels/v7_rl.cuh"
#include "hydra3/slot_layout.hpp"

namespace hydra3::kernels {

namespace {

constexpr unsigned int kFullMask = 0xFFFFFFFFU;
constexpr int kBlockThreads = 128;
constexpr int kWarpsPerBlock = kBlockThreads / 32;

__global__ __launch_bounds__(kBlockThreads) void bc_eval_metrics_rich_kernel(
    const float* __restrict__ logits_f32,
    const float* __restrict__ value_f32,
    const std::int8_t* __restrict__ desc_i8,
    const std::uint32_t* __restrict__ offsets,
    const std::uint8_t* __restrict__ legal_count,
    const std::uint8_t* __restrict__ chosen_idx,
    const float* __restrict__ target,
    int batch,
    int critic_classes,
    double* __restrict__ d_metrics29
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int b = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp;

    __shared__ double sm_m[kWarpsPerBlock][kBcRichMetricsCount];
    if (lane < static_cast<int>(kBcRichMetricsCount)) {
        sm_m[warp][lane] = 0.0;
    }
    __syncwarp();

    if (b < batch) {
        const int lc = static_cast<int>(legal_count[b]);
        const int chosen = static_cast<int>(chosen_idx[b]);
        const bool is_actor = (lc > 1) && (chosen >= 0) && (chosen < lc);

        double ce = 0.0;
        double top1 = 0.0;
        double top3 = 0.0;
        double ent = 0.0;
        int pred_kind = -1;
        int ck = -1;
        unsigned int legal_flags = 0U;

        if (is_actor) {
            const std::uint32_t off = offsets[b];
            float mx = -INFINITY;
            float mn = INFINITY;
            float sum_z = 0.0f;
            float sum_z2 = 0.0f;
            int local_arg = lc;
            int local_pk = -1;
            float z_chosen = 0.0f;
            int chosen_kind = -1;

            for (int k = lane; k < lc; k += 32) {
                const std::uint32_t row = off + static_cast<std::uint32_t>(k);
                const float z = logits_f32[row];
                mn = fminf(mn, z);
                sum_z += z;
                sum_z2 += z * z;
                const int kind = static_cast<int>(
                    desc_i8
                        [static_cast<std::size_t>(row) * static_cast<std::size_t>(kActionWidth) +
                         1U]
                );
                if (z > mx || (z == mx && k < local_arg)) {
                    mx = z;
                    local_arg = k;
                    local_pk = kind;
                }
                if (k == chosen) {
                    z_chosen = z;
                    chosen_kind = kind;
                }
                if (kind == 1 || kind == 2) {
                    legal_flags |= 1U;
                } else if (kind == 3) {
                    legal_flags |= 2U;
                } else if (kind == 4 || kind == 5 || kind == 6) {
                    legal_flags |= 4U;
                } else if (kind == 0) {
                    legal_flags |= 8U;
                }
            }

#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                const float omx = __shfl_xor_sync(kFullMask, mx, s);
                const int oarg = __shfl_xor_sync(kFullMask, local_arg, s);
                const int opk = __shfl_xor_sync(kFullMask, local_pk, s);
                if (omx > mx || (omx == mx && oarg < local_arg)) {
                    mx = omx;
                    local_arg = oarg;
                    local_pk = opk;
                }
                mn = fminf(mn, __shfl_xor_sync(kFullMask, mn, s));
                sum_z += __shfl_xor_sync(kFullMask, sum_z, s);
                sum_z2 += __shfl_xor_sync(kFullMask, sum_z2, s);
                legal_flags |= __shfl_xor_sync(kFullMask, legal_flags, s);
            }

            const float zc = __shfl_sync(kFullMask, z_chosen, chosen & 31);
            ck = __shfl_sync(kFullMask, chosen_kind, chosen & 31);
            pred_kind = local_pk;

            float sum_exp = 0.0f;
            float sum_ex_dz = 0.0f;
            int better_cnt = 0;
            for (int k = lane; k < lc; k += 32) {
                const float z = logits_f32[off + static_cast<std::uint32_t>(k)];
                const float dz = z - mx;
                const float ex = expf(dz);
                sum_exp += ex;
                sum_ex_dz += (ex > 0.0f) ? (ex * dz) : 0.0f;
                if (z > zc || (z == zc && k < chosen)) {
                    ++better_cnt;
                }
            }

#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                sum_exp += __shfl_xor_sync(kFullMask, sum_exp, s);
                sum_ex_dz += __shfl_xor_sync(kFullMask, sum_ex_dz, s);
                better_cnt += __shfl_xor_sync(kFullMask, better_cnt, s);
            }

            const float lse = mx + logf(sum_exp);
            const float inv_lc = 1.0f / static_cast<float>(lc);
            const float z_mean = sum_z * inv_lc;
            const float z_std = sqrtf(fmaxf(sum_z2 * inv_lc - z_mean * z_mean, 0.0f));
            const float z_range = mx - mn;
            const float max_prob = 1.0f / sum_exp;
            ce = static_cast<double>(lse - zc);
            top1 = (better_cnt == 0) ? 1.0 : 0.0;
            top3 = (better_cnt < 3) ? 1.0 : 0.0;
            ent = static_cast<double>(logf(sum_exp) - (sum_ex_dz / sum_exp));
            if (lane == 0) {
                sm_m[warp][slot_idx(BcRichMetricSlot::LogitMaxProb)] =
                    static_cast<double>(max_prob);
                sm_m[warp][slot_idx(BcRichMetricSlot::LogitStd)] = static_cast<double>(z_std);
                sm_m[warp][slot_idx(BcRichMetricSlot::LogitRange)] = static_cast<double>(z_range);
            }
        }

        if (lane == 0) {
            if (is_actor) {
                sm_m[warp][slot_idx(BcRichMetricSlot::AllCe)] = ce;
                sm_m[warp][slot_idx(BcRichMetricSlot::AllTop1)] = top1;
                sm_m[warp][slot_idx(BcRichMetricSlot::AllTop3)] = top3;
                sm_m[warp][slot_idx(BcRichMetricSlot::AllEntropy)] = ent;
                sm_m[warp][slot_idx(BcRichMetricSlot::AllCount)] = 1.0;

                if ((legal_flags & 3U) != 0U) {
                    sm_m[warp][slot_idx(BcRichMetricSlot::DiscardCe)] = ce;
                    sm_m[warp][slot_idx(BcRichMetricSlot::DiscardTop1)] = top1;
                    sm_m[warp][slot_idx(BcRichMetricSlot::DiscardTop3)] = top3;
                    sm_m[warp][slot_idx(BcRichMetricSlot::DiscardCount)] = 1.0;
                }
                if ((legal_flags & 4U) != 0U && (legal_flags & 8U) != 0U) {
                    const bool t_call = (ck >= 4 && ck <= 6);
                    const bool p_call = (pred_kind >= 4 && pred_kind <= 6);
                    sm_m[warp][slot_idx(BcRichMetricSlot::CallCe)] = ce;
                    sm_m[warp][slot_idx(BcRichMetricSlot::CallTop1)] = top1;
                    sm_m[warp][slot_idx(BcRichMetricSlot::CallTp)] = (t_call && p_call) ? 1.0 : 0.0;
                    sm_m[warp][slot_idx(BcRichMetricSlot::CallFp)] =
                        (!t_call && p_call) ? 1.0 : 0.0;
                    sm_m[warp][slot_idx(BcRichMetricSlot::CallFn)] =
                        (t_call && !p_call) ? 1.0 : 0.0;
                    sm_m[warp][slot_idx(BcRichMetricSlot::CallCount)] = 1.0;
                }
                if ((legal_flags & 1U) != 0U && (legal_flags & 2U) != 0U) {
                    const bool t_riichi = (ck == 3);
                    const bool p_riichi = (pred_kind == 3);
                    sm_m[warp][slot_idx(BcRichMetricSlot::RiichiCe)] = ce;
                    sm_m[warp][slot_idx(BcRichMetricSlot::RiichiTop1)] = top1;
                    sm_m[warp][slot_idx(BcRichMetricSlot::RiichiTp)] =
                        (t_riichi && p_riichi) ? 1.0 : 0.0;
                    sm_m[warp][slot_idx(BcRichMetricSlot::RiichiFp)] =
                        (!t_riichi && p_riichi) ? 1.0 : 0.0;
                    sm_m[warp][slot_idx(BcRichMetricSlot::RiichiFn)] =
                        (t_riichi && !p_riichi) ? 1.0 : 0.0;
                    sm_m[warp][slot_idx(BcRichMetricSlot::RiichiCount)] = 1.0;
                }
            }

            if (value_f32 != nullptr && target != nullptr) {
                const float t = target[b];
                if (critic_classes == 4) {
                    const int raw_cls = static_cast<int>(lroundf(1.5f - t));
                    const int cls = (raw_cls < 0) ? 0 : ((raw_cls > 3) ? 3 : raw_cls);
                    const std::size_t vb = static_cast<std::size_t>(b) * 4U;
                    const float z0 = value_f32[vb + 0U];
                    const float z1 = value_f32[vb + 1U];
                    const float z2 = value_f32[vb + 2U];
                    const float z3 = value_f32[vb + 3U];
                    const float m = fmaxf(fmaxf(z0, z1), fmaxf(z2, z3));
                    const float e0 = expf(z0 - m);
                    const float e1 = expf(z1 - m);
                    const float e2 = expf(z2 - m);
                    const float e3 = expf(z3 - m);
                    const float se = e0 + e1 + e2 + e3;
                    const float inv_se = 1.0f / se;
                    const float p0 = e0 * inv_se;
                    const float p1 = e1 * inv_se;
                    const float p2 = e2 * inv_se;
                    const float p3 = e3 * inv_se;
                    const float d0 = p0 - ((cls == 0) ? 1.0f : 0.0f);
                    const float d1 = p1 - ((cls == 1) ? 1.0f : 0.0f);
                    const float d2 = p2 - ((cls == 2) ? 1.0f : 0.0f);
                    const float d3 = p3 - ((cls == 3) ? 1.0f : 0.0f);
                    const float zc = (cls == 0) ? z0 : ((cls == 1) ? z1 : ((cls == 2) ? z2 : z3));
                    const int arg_v = (z0 >= z1 && z0 >= z2 && z0 >= z3)
                        ? 0
                        : ((z1 >= z2 && z1 >= z3) ? 1 : ((z2 >= z3) ? 2 : 3));
                    sm_m[warp][slot_idx(BcRichMetricSlot::ValLoss)] =
                        static_cast<double>((m + logf(se)) - zc);
                    sm_m[warp][slot_idx(BcRichMetricSlot::ValBrier)] =
                        static_cast<double>(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3);
                    sm_m[warp][slot_idx(BcRichMetricSlot::ValTop1)] = (arg_v == cls) ? 1.0 : 0.0;
                    sm_m[warp][slot_idx(BcRichMetricSlot::ValP1)] = static_cast<double>(p0);
                    sm_m[warp][slot_idx(BcRichMetricSlot::ValP2)] = static_cast<double>(p1);
                    sm_m[warp][slot_idx(BcRichMetricSlot::ValP3)] = static_cast<double>(p2);
                    sm_m[warp][slot_idx(BcRichMetricSlot::ValP4)] = static_cast<double>(p3);
                } else {
                    const float diff = value_f32[b] - t;
                    sm_m[warp][slot_idx(BcRichMetricSlot::ValLoss)] =
                        0.5 * static_cast<double>(diff) * static_cast<double>(diff);
                    sm_m[warp][slot_idx(BcRichMetricSlot::ValBrier)] =
                        static_cast<double>(diff) * static_cast<double>(diff);
                }
            }
            sm_m[warp][slot_idx(BcRichMetricSlot::ValCount)] = 1.0;
        }
    }

    __syncthreads();
    if (threadIdx.x < static_cast<unsigned int>(kBcRichMetricsCount) && d_metrics29 != nullptr) {
        double tot = 0.0;
#pragma unroll
        for (int w = 0; w < kWarpsPerBlock; ++w) {
            tot += sm_m[w][threadIdx.x];
        }
        if (tot != 0.0) {
            atomicAdd(&d_metrics29[threadIdx.x], tot);
        }
    }
}

}  // namespace

void launch_bc_eval_metrics_rich(
    const float* logits_f32,
    const float* value_f32,
    const std::int8_t* desc_i8,
    const std::uint32_t* offsets,
    const std::uint8_t* legal_count,
    const std::uint8_t* chosen_idx,
    const float* target,
    int batch,
    int critic_classes,
    double* d_metrics29,
    cudaStream_t stream
) {
    if (batch <= 0 || logits_f32 == nullptr || desc_i8 == nullptr || offsets == nullptr ||
        legal_count == nullptr || chosen_idx == nullptr || d_metrics29 == nullptr) {
        return;
    }
    const unsigned int blocks =
        (static_cast<unsigned int>(batch) + static_cast<unsigned int>(kWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kWarpsPerBlock);
    bc_eval_metrics_rich_kernel<<<blocks, kBlockThreads, 0, stream>>>(
        logits_f32,
        value_f32,
        desc_i8,
        offsets,
        legal_count,
        chosen_idx,
        target,
        batch,
        critic_classes,
        d_metrics29
    );
}

}  // namespace hydra3::kernels
