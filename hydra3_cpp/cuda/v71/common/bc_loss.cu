#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/config.hpp"

namespace hydra3::v71 {

namespace detail {

namespace {

constexpr int kScaleThreads = 256;

__global__ void __launch_bounds__(
    kScaleThreads,
    4
) v71_bc_scale_f32_kernel(float* __restrict__ data, std::size_t numel, float scale) {
    const auto stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < numel;
         i += stride) {
        data[i] *= scale;
    }
}

}  // namespace

void v71_bc_scale_f32_inplace(float* data, std::size_t numel, float scale, cudaStream_t s) {
    if (data == nullptr || numel == 0U || scale == 1.0F) {
        return;
    }
    const auto grid =
        static_cast<unsigned int>(std::min<std::size_t>((numel + 255U) / 256U, 1024U));
    v71_bc_scale_f32_kernel<<<grid, kScaleThreads, 0U, s>>>(data, numel, scale);
}

}  // namespace detail

namespace kernels {

namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;
using sz = std::size_t;

constexpr unsigned int kFullMask = 0xFFFFFFFFU;
constexpr int kLossThreads = 256;
constexpr int kLossWarps = kLossThreads / 32;
constexpr unsigned int kLossMaxCtas = 64U;

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, s);
    }
    return v;
}

__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(kFullMask, v, s));
    }
    return v;
}

struct Softmax4 {
    float lse;
    float p0;
    float p1;
    float p2;
    float p3;
};

__device__ __forceinline__ Softmax4 softmax4(const float* z) {
    const float m = fmaxf(fmaxf(z[0], z[1]), fmaxf(z[2], z[3]));
    const float e0 = expf(z[0] - m);
    const float e1 = expf(z[1] - m);
    const float e2 = expf(z[2] - m);
    const float e3 = expf(z[3] - m);
    const float se = fmaxf(e0 + e1 + e2 + e3, 1.0e-30F);
    const float inv = 1.0F / se;
    return {m + logf(se), e0 * inv, e1 * inv, e2 * inv, e3 * inv};
}

__device__ __forceinline__ void actor_row_bwd(
    const BcV71LossConfig& cfg,
    const BcV71LossViews& v,
    int b,
    int lane,
    float inv_aw,
    float ls_eff,
    float& a_ce,
    float& a_ent
) {
    const int lc = static_cast<int>(v.legal_cnt[b]);
    const int ch = static_cast<int>(v.chosen[b]);
    const u32 off = v.offsets[b];
    const float aw = (v.actor_weight != nullptr) ? fmaxf(v.actor_weight[b], 0.0F) : 1.0F;
    if (!(lc > 1 && ch < lc && aw > 0.0F &&
          static_cast<u64>(off) + static_cast<u64>(lc) <= static_cast<u64>(cfg.cand_cap))) {
        return;
    }

    float mx = -INFINITY;
    float zcl = 0.0F;
    for (int k = lane; k < lc; k += 32) {
        const float z = v.logits[off + static_cast<u32>(k)];
        mx = fmaxf(mx, z);
        if (k == ch) {
            zcl = z;
        }
    }
    mx = wmax(mx);
    const float z_ch = __shfl_sync(kFullMask, zcl, ch & 31);

    float se = 0.0F;
    float sedz = 0.0F;
    for (int k = lane; k < lc; k += 32) {
        const float dz = v.logits[off + static_cast<u32>(k)] - mx;
        const float ex = expf(dz);
        se += ex;
        sedz += (ex > 0.0F) ? (ex * dz) : 0.0F;
    }
    se = fmaxf(wsum(se), 1.0e-30F);
    sedz = wsum(sedz);
    const float inv_se = 1.0F / se;
    const float lse_o = logf(se);
    if (lane == 0) {
        a_ce += aw * ((mx + lse_o) - z_ch);
        a_ent += aw * (lse_o - sedz * inv_se);
    }
    if (v.d_logits == nullptr) {
        return;
    }

    // Win-masked label smoothing: Ron (kind 9) and Tsumo (kind 10) always use eps_eff = 0.
    const sz cr = static_cast<sz>(off) + static_cast<sz>(ch);
    const int kd =
        (v.desc_i8 != nullptr) ? static_cast<int>(v.desc_i8[cr * kActionWidth + 1U]) : -1;
    const float eps = (ls_eff > 0.0F && lc > 2 && kd != 9 && kd != 10) ? ls_eff : 0.0F;
    const float eu = eps / static_cast<float>(lc);
    const float gsc = aw * inv_aw;
    for (int k = lane; k < lc; k += 32) {
        const u32 idx = off + static_cast<u32>(k);
        const float pk = expf(v.logits[idx] - mx) * inv_se;
        const float qk = ((k == ch) ? (1.0F - eps) : 0.0F) + eu;
        v.d_logits[idx] = gsc * (pk - qk);
    }
}

__global__ void __launch_bounds__(kLossThreads, 4) v71_bc_loss_bwd_kernel(
    BcV71LossConfig cfg,
    BcV71LossViews v
) {
    __shared__ float s_red[kLossWarps][4];
    __shared__ float s_inv[4];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool has_act = v.logits && v.offsets && v.legal_cnt && v.chosen && cfg.cand_cap > 0;
    const bool has_val = v.value_4c && v.soft_target4;
    const bool has_b3 =
        v.b3_cls_logits && v.b3_outcome && cfg.b3_classes > 0 && cfg.b3_classes <= 32;

    // Pass 1: exact per-minibatch active actor-weight sum and valid B3/critic counts (zero host sync).
    float loc_aw = 0.0F;
    float loc_b3 = 0.0F;
    float loc_val = 0.0F;
    for (int i = tid; i < cfg.batch; i += kLossThreads) {
        if (has_act) {
            const int lc = static_cast<int>(v.legal_cnt[i]);
            const int ch = static_cast<int>(v.chosen[i]);
            const u64 end = static_cast<u64>(v.offsets[i]) + static_cast<u64>(lc);
            const float aw = (v.actor_weight != nullptr) ? fmaxf(v.actor_weight[i], 0.0F) : 1.0F;
            loc_aw += (lc > 1 && ch < lc && aw > 0.0F && end <= static_cast<u64>(cfg.cand_cap))
                ? aw
                : 0.0F;
        }
        loc_b3 += (has_b3 && static_cast<int>(v.b3_outcome[i]) < cfg.b3_classes) ? 1.0F : 0.0F;
        loc_val += (has_val && v.soft_target4[static_cast<sz>(i) * 4U] >= 0.0F) ? 1.0F : 0.0F;
    }
    loc_aw = wsum(loc_aw);
    loc_b3 = wsum(loc_b3);
    loc_val = wsum(loc_val);
    if (lane == 0) {
        s_red[warp][0] = loc_aw;
        s_red[warp][1] = loc_b3;
        s_red[warp][2] = loc_val;
    }
    __syncthreads();
    if (warp == 0 && lane < 3) {
        float tot = 0.0F;
#pragma unroll
        for (int w = 0; w < kLossWarps; ++w) {
            tot += s_red[w][lane];
        }
        s_inv[lane] = (tot > 0.0F) ? (1.0F / tot) : 0.0F;
        if (lane == 0 && blockIdx.x == 0U && v.d_losses_out != nullptr) {
            v.d_losses_out[4] = tot;
            v.d_losses_out[5] = static_cast<float>(cfg.batch);
        }
    }
    if (warp == 0 && lane == 3) {
        const float ls_raw = (has_act && v.d_logits != nullptr && v.d_label_smoothing != nullptr)
            ? *v.d_label_smoothing
            : cfg.label_smoothing;
        s_inv[3] = (ls_raw > 0.0F) ? fminf(ls_raw, 1.0F) : 0.0F;
    }
    __syncthreads();

    // Pass 2: actor BC, masked soft 4-class critic CE, and MEAN-reduced B3 outcome CE.
    const float inv_aw = s_inv[0];
    const float inv_b3 = s_inv[1];
    const float inv_val = s_inv[2];
    const float ls_eff = s_inv[3];
    float a_ce = 0.0F;
    float a_ent = 0.0F;
    float a_val = 0.0F;
    float a_b3 = 0.0F;
    const int stride = static_cast<int>(gridDim.x) * kLossWarps;
    for (int b = static_cast<int>(blockIdx.x) * kLossWarps + warp; b < cfg.batch; b += stride) {
        if (has_act) {
            actor_row_bwd(cfg, v, b, lane, inv_aw, ls_eff, a_ce, a_ent);
        }
        if (has_val && lane == 0) {
            const sz vb = static_cast<sz>(b) * 4U;
            const float* q = v.soft_target4 + vb;
            if (q[0] >= 0.0F) {
                const float* z = v.value_4c + vb;
                const Softmax4 sm = softmax4(z);
                a_val +=
                    (sm.lse - (q[0] * z[0] + q[1] * z[1] + q[2] * z[2] + q[3] * z[3])) * inv_val;
                if (v.d_value_4c != nullptr) {
                    const float sc = cfg.value_coef * inv_val;
                    v.d_value_4c[vb] = sc * (sm.p0 - q[0]);
                    v.d_value_4c[vb + 1U] = sc * (sm.p1 - q[1]);
                    v.d_value_4c[vb + 2U] = sc * (sm.p2 - q[2]);
                    v.d_value_4c[vb + 3U] = sc * (sm.p3 - q[3]);
                }
            } else if (v.d_value_4c != nullptr) {
                v.d_value_4c[vb] = 0.0F;
                v.d_value_4c[vb + 1U] = 0.0F;
                v.d_value_4c[vb + 2U] = 0.0F;
                v.d_value_4c[vb + 3U] = 0.0F;
            }
        }
        if (has_b3) {
            const int tgt = static_cast<int>(v.b3_outcome[b]);
            const sz base = static_cast<sz>(b) * static_cast<sz>(cfg.b3_classes);
            const bool al = (lane < cfg.b3_classes);
            if (tgt < cfg.b3_classes) {
                const float z = al ? v.b3_cls_logits[base + static_cast<sz>(lane)] : -INFINITY;
                const float mx = wmax(z);
                const float ex = al ? expf(z - mx) : 0.0F;
                const float se = fmaxf(wsum(ex), 1.0e-30F);
                a_b3 += (lane == tgt) ? (((mx + logf(se)) - z) * inv_b3) : 0.0F;
                if (al && v.d_b3_cls != nullptr) {
                    const float y = (lane == tgt) ? 1.0F : 0.0F;
                    v.d_b3_cls[base + static_cast<sz>(lane)] =
                        (cfg.w_b3_cls * inv_b3) * (ex / se - y);
                }
            } else if (al && v.d_b3_cls != nullptr) {
                v.d_b3_cls[base + static_cast<sz>(lane)] = 0.0F;
            }
        }
    }
    if (v.d_losses_out == nullptr) {
        return;
    }

    const float wv0 = wsum(a_ce);
    const float wv1 = wsum(a_ent);
    const float wv2 = wsum(a_val);
    const float wv3 = wsum(a_b3);
    if (lane == 0) {
        s_red[warp][0] = wv0;
        s_red[warp][1] = wv1;
        s_red[warp][2] = wv2;
        s_red[warp][3] = wv3;
    }
    __syncthreads();
    if (warp == 0 && lane < 4) {
        float tot = 0.0F;
#pragma unroll
        for (int w = 0; w < kLossWarps; ++w) {
            tot += s_red[w][lane];
        }
        if (tot != 0.0F) {
            atomicAdd(&v.d_losses_out[lane], tot);
        }
    }
}

}  // namespace

void launch_v71_bc_loss_bwd(const BcV71LossConfig& cfg, const BcV71LossViews& v, cudaStream_t s) {
    if (v.d_losses_out != nullptr) {
        (void)cudaMemsetAsync(v.d_losses_out, 0, 6U * sizeof(float), s);
    }
    if (v.d_logits != nullptr && cfg.cand_cap > 0) {
        (void)cudaMemsetAsync(v.d_logits, 0, static_cast<sz>(cfg.cand_cap) * sizeof(float), s);
    }
    if (cfg.batch <= 0) {
        return;
    }
    const auto need = static_cast<unsigned int>((cfg.batch + kLossWarps - 1) / kLossWarps);
    const unsigned int grid = (need < kLossMaxCtas) ? need : kLossMaxCtas;
    v71_bc_loss_bwd_kernel<<<grid, kLossThreads, 0U, s>>>(cfg, v);
}

}  // namespace kernels

}  // namespace hydra3::v71
