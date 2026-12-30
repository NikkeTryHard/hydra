#include "bwd_kernel_decls.cuh"

namespace hydra3::v72 {

// GH200-isolated direct overwrite of d_encoded_f32 from (d_tiles, d_seats, d_glob, optional
// d_hero_opt at slot 34) BF16 slices: zero 64-bit divisions, eliminates 122.7 MB memset,
// read-of-zeros, and separate v72_scatter_hero_seat_grad_kernel launch (STACK: 0).
__global__ void __launch_bounds__(256, 4) v72_scatter_store_slices_kernel(
    int batch,
    int width,
    const Bf16* __restrict__ d_tiles,
    const Bf16* __restrict__ d_seats,
    const Bf16* __restrict__ d_glob,
    float* __restrict__ d_encoded_f32_out,
    const Bf16* __restrict__ d_hero_opt
) {
    const int b_i = static_cast<int>(blockIdx.x);
    if (b_i >= batch) {
        return;
    }
    const int vecs = width >> 3;
    const int local_v = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    const int t = (vecs == 32) ? (local_v >> 5) : (local_v / vecs);
    if (t >= kV72SeqLen) {
        return;
    }
    const int c8 = (vecs == 32) ? (local_v & 31) : (local_v - t * vecs);
    const int col = c8 * 8;
    const Sz b = static_cast<Sz>(b_i);
    const Sz w = static_cast<Sz>(width);

    const Bf16* src = nullptr;
    if (t < 34) {
        src = d_tiles + (b * 34U + static_cast<Sz>(t)) * w + col;
    } else if (t < 38) {
        src = d_seats + (b * 4U + static_cast<Sz>(t - 34)) * w + col;
    } else {
        src = d_glob + b * w + col;
    }
    const uint4 u = __ldg(reinterpret_cast<const uint4*>(src));
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
    if (t == 34 && d_hero_opt != nullptr) {
        const uint4 hu = __ldg(reinterpret_cast<const uint4*>(d_hero_opt + b * w + col));
        const float2 h0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.x));
        const float2 h1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.y));
        const float2 h2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.z));
        const float2 h3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.w));
        f0.x += h0.x;
        f0.y += h0.y;
        f1.x += h1.x;
        f1.y += h1.y;
        f2.x += h2.x;
        f2.y += h2.y;
        f3.x += h3.x;
        f3.y += h3.y;
    }
    float* dst = d_encoded_f32_out + (b * 39U + static_cast<Sz>(t)) * w + col;
    *reinterpret_cast<float4*>(dst) = make_float4(f0.x, f0.y, f1.x, f1.y);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(f2.x, f2.y, f3.x, f3.y);
}

__global__ void __launch_bounds__(256, 4) v72_cand_direct_bwd_kernel(CandDirectBwdArgs a) {
    __shared__ float s_dw[kV72ActionKindCount * kV73CandFeatCols];  // 208 floats = 832 B
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < kV72ActionKindCount * kV73CandFeatCols) {
        s_dw[tid] = 0.0F;
    }
    __syncthreads();

    const int stride = static_cast<int>(gridDim.x) * 256;
    for (int c = static_cast<int>(blockIdx.x) * 256 + tid; c < a.total_cands; c += stride) {
        const float dy = a.d_logits_raw_f32[c];
        if (dy == 0.0F) {
            continue;
        }
        const int kr = static_cast<int>(a.desc_i8[static_cast<Sz>(c) * kV72ActionDescWidth + 1U]);
        const int kind =
            (kr < 0) ? 0 : ((kr >= kV72ActionKindCount) ? (kV72ActionKindCount - 1) : kr);
        const Bf16* cf = a.cand_feat_bf16 + static_cast<Sz>(c) * kV73CandFeatCols;
        const int base = kind * kV73CandFeatCols;
#pragma unroll
        for (int j = 0; j < kV73CandFeatCols; ++j) {
            const float g = dy * __bfloat162float(cf[j]);
            if (g != 0.0F) {
                atomicAdd(&s_dw[base + j], g);
            }
        }
    }
    __syncthreads();

    if (tid < kV72ActionKindCount * kV73CandFeatCols) {
        const float v = s_dw[tid];
        if (v != 0.0F) {
            atomicAdd(a.dw_cand_direct_f32_io + tid, v);
        }
    }
}

// Extracts hero seat [B, W] from seats [B, 4, W] (slot 0) for w_hero_seat dW.
__global__ void __launch_bounds__(
    256,
    4
) v72_bwd_extract_hero_seat_kernel(const Bf16* seats, Bf16* hero_out, int batch, int width) {
    const int w8 = width >> 3;
    const Sz total = static_cast<Sz>(batch) * static_cast<Sz>(w8);
    const Sz g = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    if (g >= total) {
        return;
    }
    const Sz b = g / static_cast<Sz>(w8);
    const int c8 = static_cast<int>(g - b * static_cast<Sz>(w8));
    const Sz wu = static_cast<Sz>(width);
    reinterpret_cast<uint4*>(hero_out + b * wu)[c8] =
        __ldg(reinterpret_cast<const uint4*>(seats + b * 4U * wu) + c8);
}

// Accumulates d_hero_seat [B, W] BF16 into d_encoded_f32 [B, 39, W] at token slot 34.
__global__ void __launch_bounds__(256, 4) v72_scatter_hero_seat_grad_kernel(
    const Bf16* d_hero_bf16,
    float* d_encoded_f32_io,
    int batch,
    int width
) {
    const int w8 = width >> 3;
    const Sz total = static_cast<Sz>(batch) * static_cast<Sz>(w8);
    const Sz g = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    if (g >= total) {
        return;
    }
    const Sz b = g / static_cast<Sz>(w8);
    const int col = static_cast<int>(g - b * static_cast<Sz>(w8)) * 8;
    const Sz wu = static_cast<Sz>(width);
    const uint4 u = *reinterpret_cast<const uint4*>(d_hero_bf16 + b * wu + col);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
    float* dst = d_encoded_f32_io + (b * 39U + 34U) * wu + col;
    float4 lo = *reinterpret_cast<const float4*>(dst);
    float4 hi = *reinterpret_cast<const float4*>(dst + 4);
    lo.x += f0.x;
    lo.y += f0.y;
    lo.z += f1.x;
    lo.w += f1.y;
    hi.x += f2.x;
    hi.y += f2.y;
    hi.z += f3.x;
    hi.w += f3.y;
    *reinterpret_cast<float4*>(dst) = lo;
    *reinterpret_cast<float4*>(dst + 4) = hi;
}

// Extracts 3 opponent seats [B, 3, W] from seats [B, 4, W] (slots 1..3) for w_read_opp dW.
__global__ void __launch_bounds__(
    256,
    4
) v72_bwd_extract_opp_seats_kernel(const Bf16* seats, Bf16* opp_out, int batch, int width) {
    const int w8 = width >> 3;
    const Sz total = static_cast<Sz>(batch) * 3U * static_cast<Sz>(w8);
    const Sz g = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    if (g >= total) {
        return;
    }
    const Sz row = g / static_cast<Sz>(w8);
    const int c8 = static_cast<int>(g - row * static_cast<Sz>(w8));
    const Sz b = row / 3U;
    const Sz opp = row - b * 3U;
    const Sz wu = static_cast<Sz>(width);
    reinterpret_cast<uint4*>(opp_out + row * wu)[c8] =
        __ldg(reinterpret_cast<const uint4*>(seats + (b * 4U + 1U + opp) * wu) + c8);
}

// Accumulates d_opp_seats [B, 3, W] BF16 into d_encoded_f32 [B, 39, W] at token slots 35..37.
__global__ void __launch_bounds__(256, 4) v72_scatter_opp_seats_grad_kernel(
    const Bf16* d_opp_bf16,
    float* d_encoded_f32_io,
    int batch,
    int width
) {
    const int w8 = width >> 3;
    const Sz total = static_cast<Sz>(batch) * 3U * static_cast<Sz>(w8);
    const Sz g = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    if (g >= total) {
        return;
    }
    const Sz row = g / static_cast<Sz>(w8);
    const int col = static_cast<int>(g - row * static_cast<Sz>(w8)) * 8;
    const Sz b = row / 3U;
    const Sz opp = row - b * 3U;
    const Sz wu = static_cast<Sz>(width);
    const uint4 u = *reinterpret_cast<const uint4*>(d_opp_bf16 + row * wu + col);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
    float* dst = d_encoded_f32_io + (b * 39U + 35U + opp) * wu + col;
    float4 lo = *reinterpret_cast<const float4*>(dst);
    float4 hi = *reinterpret_cast<const float4*>(dst + 4);
    lo.x += f0.x;
    lo.y += f0.y;
    lo.z += f1.x;
    lo.w += f1.y;
    hi.x += f2.x;
    hi.y += f2.y;
    hi.z += f3.x;
    hi.w += f3.y;
    *reinterpret_cast<float4*>(dst) = lo;
    *reinterpret_cast<float4*>(dst + 4) = hi;
}

__device__ __forceinline__ float v72_hlg_cdf_f32(float x, float mean, float inv_s) noexcept {
    return 0.5F * (1.0F + erff((x - mean) * inv_s));
}

__device__ __forceinline__ float v72_hlg_bin_prob_f32(
    int k,
    int num_bins,
    float target,
    float v_min,
    float v_max,
    float sigma
) noexcept {
    constexpr float kInvSqrt2 = 0.70710678118654752440F;
    const float clamped = fminf(fmaxf(target, v_min), v_max);
    const float inv_s = kInvSqrt2 / fmaxf(sigma, 1.0e-6F);
    const float cdf_lo = v72_hlg_cdf_f32(v_min, clamped, inv_s);
    const float cdf_hi = v72_hlg_cdf_f32(v_max, clamped, inv_s);
    const float denom = fmaxf(cdf_hi - cdf_lo, 1.0e-7F);
    const float bw = (v_max - v_min) / static_cast<float>(num_bins);
    const float e0 = v_min + static_cast<float>(k) * bw;
    const float e1 = (k + 1 == num_bins) ? v_max : (v_min + static_cast<float>(k + 1) * bw);
    const float raw = v72_hlg_cdf_f32(e1, clamped, inv_s) - v72_hlg_cdf_f32(e0, clamped, inv_s);
    return fmaxf(raw, 0.0F) / denom;
}

__global__ void __launch_bounds__(256, 4) v72_hlgauss_soft_blend_loss_bwd_kernel(
    HlGaussSoftBlendBwdArgs a
) {
    constexpr unsigned int kFullMask = 0xFFFFFFFFU;
    constexpr int kWarpsPerBlk = 8;
    __shared__ float s_w[kWarpsPerBlk];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    auto warp_sum = [](float val) noexcept {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            val += __shfl_xor_sync(kFullMask, val, off);
        }
        return val;
    };
    auto warp_max = [](float val) noexcept {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            val = fmaxf(val, __shfl_xor_sync(kFullMask, val, off));
        }
        return val;
    };

    float inv_denom = (a.batch > 0) ? (1.0F / static_cast<float>(a.batch)) : 0.0F;
    if (a.weights_opt != nullptr) {
        float w_loc = 0.0F;
        for (int i = tid; i < a.batch; i += 256) {
            w_loc += fmaxf(a.weights_opt[i], 0.0F);
        }
        w_loc = warp_sum(w_loc);
        if (lane == 0) {
            s_w[warp] = w_loc;
        }
        __syncthreads();
        if (warp == 0) {
            float w_tot = (lane < kWarpsPerBlk) ? s_w[lane] : 0.0F;
            w_tot = warp_sum(w_tot);
            if (lane == 0) {
                s_w[0] = (w_tot > 0.0F) ? (1.0F / w_tot) : 0.0F;
            }
        }
        __syncthreads();
        inv_denom = s_w[0];
    }

    const int b = static_cast<int>(blockIdx.x) * kWarpsPerBlk + warp;
    if (b >= a.batch || a.num_bins <= 0 || a.num_bins > 32) {
        return;
    }
    const Sz off = static_cast<Sz>(b) * static_cast<Sz>(a.num_bins);
    const bool active = (lane < a.num_bins);
    const float row_w = (a.weights_opt != nullptr) ? fmaxf(a.weights_opt[b], 0.0F) : 1.0F;
    if (!(row_w > 0.0F) || !(inv_denom > 0.0F) || !(a.loss_weight > 0.0F)) {
        if (active && a.d_logits_f32 != nullptr) {
            a.d_logits_f32[off + static_cast<Sz>(lane)] = 0.0F;
        }
        return;
    }

    const float z = active ? a.logits_f32[off + static_cast<Sz>(lane)] : -INFINITY;
    const float mx = warp_max(z);
    const float ex = active ? expf(z - mx) : 0.0F;
    const float se = warp_sum(ex);
    const float lse = mx + logf(fmaxf(se, 1.0e-30F));
    const float p_pred = active ? (ex / fmaxf(se, 1.0e-30F)) : 0.0F;

    const float p_mc = active
        ? v72_hlg_bin_prob_f32(lane, a.num_bins, a.targets_f32[b], a.v_min, a.v_max, a.sigma)
        : 0.0F;
    const float p_priv_raw = (active && a.priv_probs_bf16 != nullptr)
        ? fmaxf(__bfloat162float(a.priv_probs_bf16[off + static_cast<Sz>(lane)]), 0.0F)
        : 0.0F;
    const float p_priv_sum = warp_sum(p_priv_raw);
    const float p_priv = (p_priv_sum > 1.0e-6F) ? (p_priv_raw / p_priv_sum) : p_mc;
    const float beta = fminf(fmaxf(a.blend_beta, 0.0F), 1.0F);
    const float p_tgt = active ? ((1.0F - beta) * p_mc + beta * p_priv) : 0.0F;

    const float ce = warp_sum(active ? (-p_tgt * (z - lse)) : 0.0F);
    const float scale = a.loss_weight * row_w * inv_denom;
    if (active && a.d_logits_f32 != nullptr) {
        a.d_logits_f32[off + static_cast<Sz>(lane)] = scale * (p_pred - p_tgt);
    }
    if (lane == 0 && a.d_loss_sum != nullptr) {
        const float contrib = scale * ce;
        if (contrib != 0.0F) {
            atomicAdd(a.d_loss_sum, contrib);
        }
    }
}

}  // namespace hydra3::v72
