#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>

#include "detail/v8_mxfp8_sm120a_common.cuh"
#include "hydra3/kernels/v8_arch_dispatch.cuh"
#include "hydra3/kernels/v8_ffn_moe.cuh"

namespace hydra3::kernels::v8 {

namespace {

constexpr std::size_t kMaxCachedDevices = 32U;

struct CachedDeviceCaps {
    std::once_flag once;
    V8DeviceCaps caps{};
};

CachedDeviceCaps g_device_caps_cache[kMaxCachedDevices];

[[nodiscard]] V8DeviceCaps query_v8_caps_uncached(int dev) noexcept {
    int cc_major = 0;
    int cc_minor = 0;
    int sm_count = 0;
    int l2_bytes = 0;
    int max_optin = 0;
    if (cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return V8DeviceCaps{};
    }
    (void)cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
    (void)cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev);
    (void)cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    return make_v8_device_caps(cc_major, cc_minor, sm_count, l2_bytes, max_optin);
}

__device__ __forceinline__ void smem_reduce_add_vec8(
    float s_red[4][32],
    int warp,
    int lane,
    int col,
    bool active,
    const float vals[8],
    float* global_dst
) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_red[warp][lane] = active ? vals[i] : 0.0f;
        __syncthreads();
        if (warp == 0 && active) {
            const float sum = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane];
            if (sum != 0.0f) {
                atomicAdd(global_dst + col + i, sum);
            }
        }
        __syncthreads();
    }
}

// Fused Block AttnRes (N <= 5) + Pre-Norm RMSNorm + optional 1x32 / 1x128 UE8M0
// E4M3 quantization for W in {512, 768, 896}.
// H2 INVARIANT: On W=896 chunk 3 (cols 768..895), lanes 16..31 have `col >= kWidth`
// and NEVER read/write global/SMEM or pollute `sum_sq` / `qdot` / `amax`.
template <int kWidth, int kN, bool kEmitFp8, int kScaleBlk>
__global__ __launch_bounds__(
    128,
    8
) void v8_block_attnres_rmsnorm_fwd_kernel(BlockAttnResRmsFwdViews v, int rows, float rms_eps) {
    static_assert(kWidth == 512 || kWidth == 768 || kWidth == 896);
    static_assert(kN >= 1 && kN <= 5);
    static_assert(kScaleBlk == 32 || kScaleBlk == 128);
    constexpr int kChunks = (kWidth + 255) / 256;
    constexpr float kInvW = 1.0f / static_cast<float>(kWidth);
    constexpr int kScaleBlocksPerRow = kWidth / kScaleBlk;

    detail::pdl_wait_dev();

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;

    alignas(16) __shared__ __nv_bfloat16 s_q[static_cast<std::size_t>(kWidth)];
    alignas(16) __shared__ __nv_bfloat16 s_gamma[static_cast<std::size_t>(kWidth)];
    __shared__ float s_rms_inv[4][kN];
    __shared__ float s_alpha[4][kN];

    for (int idx = tid * 8; idx < kWidth; idx += 128 * 8) {
        if (v.attnres_q != nullptr) {
            *reinterpret_cast<uint4*>(s_q + idx) =
                *reinterpret_cast<const uint4*>(v.attnres_q + idx);
        } else {
            *reinterpret_cast<uint4*>(s_q + idx) = make_uint4(0U, 0U, 0U, 0U);
        }
        *reinterpret_cast<uint4*>(s_gamma + idx) =
            *reinterpret_cast<const uint4*>(v.rms_gamma + idx);
    }
    __syncthreads();

    if (row >= rows) {
        return;
    }

    const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(kWidth);

    if constexpr (kN == 1) {
        float sq_sum = 0.0f;
#pragma unroll
        for (int ch = 0; ch < kChunks; ++ch) {
            const int col = ch * 256 + lane * 8;
            if (col < kWidth) {
                float x[8];
                detail::load_bf16x8_floats(
                    v.sources[0] + row_off + static_cast<std::size_t>(col),
                    x
                );
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sq_sum = fmaf(x[i], x[i], sq_sum);
                }
            }
        }
        sq_sum = detail::warp_sum_f32(sq_sum);
        if (lane == 0) {
            const float rk = rsqrtf(sq_sum * kInvW + rms_eps);
            s_rms_inv[warp][0] = rk;
            s_alpha[warp][0] = 1.0f;
            if (v.rms_inv_src_out != nullptr) {
                v.rms_inv_src_out[static_cast<std::size_t>(row) * 5U] = rk;
            }
            if (v.alpha_out != nullptr) {
                v.alpha_out[static_cast<std::size_t>(row) * 5U] = 1.0f;
            }
        }
    } else {
        const float kInvSqrtW = rsqrtf(static_cast<float>(kWidth));
#pragma unroll
        for (int k = 0; k < kN; ++k) {
            float sq_sum = 0.0f;
            float qdot = 0.0f;
#pragma unroll
            for (int ch = 0; ch < kChunks; ++ch) {
                const int col = ch * 256 + lane * 8;
                if (col < kWidth) {
                    float x[8];
                    float q[8];
                    detail::load_bf16x8_floats(
                        v.sources[k] + row_off + static_cast<std::size_t>(col),
                        x
                    );
                    detail::load_bf16x8_floats(s_q + col, q);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        sq_sum = fmaf(x[i], x[i], sq_sum);
                        qdot = fmaf(q[i], x[i], qdot);
                    }
                }
            }
            sq_sum = detail::warp_sum_f32(sq_sum);
            qdot = detail::warp_sum_f32(qdot);
            if (lane == 0) {
                const float rk = rsqrtf(sq_sum * kInvW + rms_eps);
                s_rms_inv[warp][k] = rk;
                s_alpha[warp][k] = qdot * rk * kInvSqrtW;
            }
        }
        __syncwarp();
        if (lane == 0) {
            float mx = s_alpha[warp][0];
#pragma unroll
            for (int k = 1; k < kN; ++k) {
                mx = fmaxf(mx, s_alpha[warp][k]);
            }
            float denom = 0.0f;
#pragma unroll
            for (int k = 0; k < kN; ++k) {
                const float e = expf(s_alpha[warp][k] - mx);
                s_alpha[warp][k] = e;
                denom += e;
            }
            const float inv_denom = 1.0f / denom;
#pragma unroll
            for (int k = 0; k < kN; ++k) {
                const float ak = s_alpha[warp][k] * inv_denom;
                s_alpha[warp][k] = ak;
                if (v.alpha_out != nullptr) {
                    v.alpha_out[static_cast<std::size_t>(row) * 5U + static_cast<std::size_t>(k)] =
                        ak;
                }
                if (v.rms_inv_src_out != nullptr) {
                    v.rms_inv_src_out
                        [static_cast<std::size_t>(row) * 5U + static_cast<std::size_t>(k)] =
                        s_rms_inv[warp][k];
                }
            }
        }
    }
    __syncwarp();

    float res_sq = 0.0f;
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) {
        const int col = ch * 256 + lane * 8;
        if (col < kWidth) {
            float r[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int k = 0; k < kN; ++k) {
                const float ak = s_alpha[warp][k];
                float x[8];
                detail::load_bf16x8_floats(
                    v.sources[k] + row_off + static_cast<std::size_t>(col),
                    x
                );
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    r[i] = fmaf(ak, x[i], r[i]);
                }
            }
            if (v.res_out != nullptr) {
                detail::store_bf16x8_floats(v.res_out + row_off + static_cast<std::size_t>(col), r);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                res_sq = fmaf(r[i], r[i], res_sq);
            }
        }
    }
    res_sq = detail::warp_sum_f32(res_sq);
    const float rms_inv_norm = rsqrtf(res_sq * kInvW + rms_eps);
    if (lane == 0 && v.rms_inv_norm_out != nullptr) {
        v.rms_inv_norm_out[row] = rms_inv_norm;
    }

#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) {
        const int col = ch * 256 + lane * 8;
        const bool active = (col < kWidth);
        float y[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float local_max = 0.0f;
        if (active) {
            float r[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (v.res_out != nullptr) {
                detail::load_bf16x8_floats(v.res_out + row_off + static_cast<std::size_t>(col), r);
            } else {
#pragma unroll
                for (int k = 0; k < kN; ++k) {
                    const float ak = s_alpha[warp][k];
                    float x[8];
                    detail::load_bf16x8_floats(
                        v.sources[k] + row_off + static_cast<std::size_t>(col),
                        x
                    );
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        r[i] = fmaf(ak, x[i], r[i]);
                    }
                }
            }
            float g[8];
            detail::load_bf16x8_floats(s_gamma + col, g);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                y[i] = r[i] * rms_inv_norm * g[i];
                local_max = fmaxf(local_max, fabsf(y[i]));
            }
            if (v.norm_bf16_out != nullptr) {
                detail::store_bf16x8_floats(
                    v.norm_bf16_out + row_off + static_cast<std::size_t>(col),
                    y
                );
            }
        }
        if constexpr (kEmitFp8) {
            const float blk_max = (kScaleBlk == 32) ? detail::quad_max_f32(local_max)
                                                    : detail::halfwarp_max_f32(local_max);
            const std::uint8_t ue8m0 = detail::ue8m0_from_amax_dev(blk_max, detail::kV8InvE4m3Max);
            const float inv_s = detail::ue8m0_inv_decode_f32_dev(ue8m0);
            if (active) {
                detail::store_fp8x8_dev<V8Fp8ElemType::E4M3>(
                    v.norm_fp8_out + row_off + static_cast<std::size_t>(col),
                    inv_s,
                    y
                );
                const bool is_leader = (kScaleBlk == 32) ? ((lane & 3) == 0) : ((lane & 15) == 0);
                if (is_leader) {
                    v.norm_ue8m0_scales
                        [static_cast<std::size_t>(row) *
                             static_cast<std::size_t>(kScaleBlocksPerRow) +
                         static_cast<std::size_t>(col / kScaleBlk)] = ue8m0;
                }
            }
        }
    }

    detail::pdl_launch_dependents_dev();
}

template <int kWidth, int kN, bool kOverwrite>
__global__ __launch_bounds__(128, 8) void v8_block_attnres_rmsnorm_bwd_kernel(
    BlockAttnResRmsBwdViews v,
    int rows
) {
    static_assert(kWidth == 512 || kWidth == 768 || kWidth == 896);
    static_assert(kN >= 1 && kN <= 5);
    constexpr int kChunks = (kWidth + 255) / 256;
    constexpr float kInvW = 1.0f / static_cast<float>(kWidth);

    detail::pdl_wait_dev();

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    const bool row_valid = (row < rows);

    alignas(16) __shared__ __nv_bfloat16 s_q[static_cast<std::size_t>(kWidth)];
    alignas(16) __shared__ __nv_bfloat16 s_gamma[static_cast<std::size_t>(kWidth)];
    __shared__ const __nv_bfloat16* s_src_ptrs[kN];
    __shared__ __nv_bfloat16* s_dsrc_ptrs[kN];
    __shared__ float s_alpha[4][kN];
    __shared__ float s_rms_inv[4][kN];
    __shared__ float s_q_dot_s[4][kN];
    __shared__ float s_d_alpha[4][kN];
    __shared__ float s_d_logit[4][kN];
    __shared__ float s_red[4][32];

    if (tid == 0) {
#pragma unroll
        for (int k = 0; k < kN; ++k) {
            s_src_ptrs[k] = v.sources[k];
            s_dsrc_ptrs[k] = v.d_sources_bf16[k];
        }
    }
    for (int idx = tid * 8; idx < kWidth; idx += 128 * 8) {
        if (v.attnres_q != nullptr) {
            *reinterpret_cast<uint4*>(s_q + idx) =
                *reinterpret_cast<const uint4*>(v.attnres_q + idx);
        } else {
            *reinterpret_cast<uint4*>(s_q + idx) = make_uint4(0U, 0U, 0U, 0U);
        }
        *reinterpret_cast<uint4*>(s_gamma + idx) =
            *reinterpret_cast<const uint4*>(v.rms_gamma + idx);
    }
    if (lane < kN) {
        if (row_valid) {
            const std::size_t off =
                static_cast<std::size_t>(row) * 5U + static_cast<std::size_t>(lane);
            s_alpha[warp][lane] = (kN == 1) ? 1.0f : v.alpha[off];
            s_rms_inv[warp][lane] = (v.rms_inv_src != nullptr) ? v.rms_inv_src[off] : 1.0f;
        } else {
            s_alpha[warp][lane] = 0.0f;
            s_rms_inv[warp][lane] = 0.0f;
        }
        s_q_dot_s[warp][lane] = 0.0f;
        s_d_alpha[warp][lane] = 0.0f;
        s_d_logit[warp][lane] = 0.0f;
    }
    __syncthreads();

    const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(kWidth);
    const float rms_inv_norm = row_valid ? v.rms_inv_norm[row] : 0.0f;

    float norm_dot = 0.0f;
#pragma unroll 1
    for (int ch = 0; ch < kChunks; ++ch) {
        const int col = ch * 256 + lane * 8;
        const bool active = row_valid && (col < kWidth);
        float res[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
        for (int k = 0; k < kN; ++k) {
            float qd_part = 0.0f;
            if (active) {
                const float ak = s_alpha[warp][k];
                float x[8];
                detail::load_bf16x8_floats(
                    s_src_ptrs[k] + row_off + static_cast<std::size_t>(col),
                    x
                );
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    res[i] = fmaf(ak, x[i], res[i]);
                }
                if constexpr (kN > 1) {
                    float q[8];
                    detail::load_bf16x8_floats(s_q + col, q);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        qd_part = fmaf(q[i], x[i], qd_part);
                    }
                }
            }
            if constexpr (kN > 1) {
                const float qd = detail::warp_sum_f32(qd_part);
                if (lane == 0) {
                    s_q_dot_s[warp][k] += qd;
                }
            }
        }
        if (active) {
            float dn[8];
            float g[8];
            detail::load_bf16x8_floats(v.d_norm + row_off + static_cast<std::size_t>(col), dn);
            detail::load_bf16x8_floats(s_gamma + col, g);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                norm_dot = fmaf(dn[i] * g[i], res[i], norm_dot);
            }
        }
    }
    norm_dot = detail::warp_sum_f32(norm_dot);
    const float norm_coeff = norm_dot * rms_inv_norm * rms_inv_norm * kInvW;

#pragma unroll 1
    for (int ch = 0; ch < kChunks; ++ch) {
        const int col = ch * 256 + lane * 8;
        const bool col_ok = (col < kWidth);
        const bool active = row_valid && col_ok;
        float dg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float d_res[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (active) {
            float res[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
            for (int k = 0; k < kN; ++k) {
                const float ak = s_alpha[warp][k];
                float x[8];
                detail::load_bf16x8_floats(
                    s_src_ptrs[k] + row_off + static_cast<std::size_t>(col),
                    x
                );
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    res[i] = fmaf(ak, x[i], res[i]);
                }
            }
            float dn[8];
            float g[8];
            detail::load_bf16x8_floats(v.d_norm + row_off + static_cast<std::size_t>(col), dn);
            detail::load_bf16x8_floats(s_gamma + col, g);
            if (v.d_res_skip != nullptr) {
                detail::load_bf16x8_floats(
                    v.d_res_skip + row_off + static_cast<std::size_t>(col),
                    d_res
                );
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dg[i] = dn[i] * res[i] * rms_inv_norm;
                d_res[i] += rms_inv_norm * (dn[i] * g[i] - norm_coeff * res[i]);
            }
        }
        if constexpr (kN > 1) {
#pragma unroll 1
            for (int k = 0; k < kN; ++k) {
                float da_part = 0.0f;
                if (active) {
                    float x[8];
                    detail::load_bf16x8_floats(
                        s_src_ptrs[k] + row_off + static_cast<std::size_t>(col),
                        x
                    );
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        da_part = fmaf(d_res[i], x[i], da_part);
                    }
                }
                const float da = detail::warp_sum_f32(da_part);
                if (lane == 0) {
                    s_d_alpha[warp][k] += da;
                }
            }
        } else if (active && s_dsrc_ptrs[0] != nullptr) {
            if constexpr (!kOverwrite) {
                float prev[8];
                detail::load_bf16x8_floats(
                    s_dsrc_ptrs[0] + row_off + static_cast<std::size_t>(col),
                    prev
                );
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    d_res[i] += prev[i];
                }
            }
            detail::store_bf16x8_floats(
                s_dsrc_ptrs[0] + row_off + static_cast<std::size_t>(col),
                d_res
            );
        }
        if (v.d_rms_gamma_f32 != nullptr) {
            smem_reduce_add_vec8(s_red, warp, lane, col, col_ok, dg, v.d_rms_gamma_f32);
        }
    }

    if constexpr (kN > 1) {
        const float kInvSqrtW = rsqrtf(static_cast<float>(kWidth));
        __syncwarp();
        if (lane == 0) {
            float mean_da = 0.0f;
#pragma unroll
            for (int k = 0; k < kN; ++k) {
                mean_da = fmaf(s_alpha[warp][k], s_d_alpha[warp][k], mean_da);
            }
#pragma unroll
            for (int k = 0; k < kN; ++k) {
                s_d_logit[warp][k] = s_alpha[warp][k] * (s_d_alpha[warp][k] - mean_da) * kInvSqrtW;
            }
        }
        __syncwarp();

#pragma unroll 1
        for (int ch = 0; ch < kChunks; ++ch) {
            const int col = ch * 256 + lane * 8;
            const bool col_ok = (col < kWidth);
            float dq[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (row_valid && col_ok) {
                float res[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
                for (int k = 0; k < kN; ++k) {
                    const float ak = s_alpha[warp][k];
                    float x[8];
                    detail::load_bf16x8_floats(
                        s_src_ptrs[k] + row_off + static_cast<std::size_t>(col),
                        x
                    );
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        res[i] = fmaf(ak, x[i], res[i]);
                    }
                }
                float d_res[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                if (v.d_res_skip != nullptr) {
                    detail::load_bf16x8_floats(
                        v.d_res_skip + row_off + static_cast<std::size_t>(col),
                        d_res
                    );
                }
                {
                    float dn[8];
                    float g[8];
                    detail::load_bf16x8_floats(
                        v.d_norm + row_off + static_cast<std::size_t>(col),
                        dn
                    );
                    detail::load_bf16x8_floats(s_gamma + col, g);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        d_res[i] += rms_inv_norm * (dn[i] * g[i] - norm_coeff * res[i]);
                    }
                }
#pragma unroll 1
                for (int k = 0; k < kN; ++k) {
                    const float ak = s_alpha[warp][k];
                    const float rk = s_rms_inv[warp][k];
                    const float dr = s_d_logit[warp][k] * rk;
                    const float srw = s_q_dot_s[warp][k] * rk * rk * kInvW;
                    float x[8];
                    detail::load_bf16x8_floats(
                        s_src_ptrs[k] + row_off + static_cast<std::size_t>(col),
                        x
                    );
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        dq[i] = fmaf(dr, x[i], dq[i]);
                    }
                    __nv_bfloat16* const dsrc_ptr = s_dsrc_ptrs[k];
                    if (dsrc_ptr != nullptr) {
                        float q[8];
                        detail::load_bf16x8_floats(s_q + col, q);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            x[i] = ak * d_res[i] + dr * (q[i] - srw * x[i]);
                        }
                        if constexpr (!kOverwrite) {
                            detail::load_bf16x8_floats(
                                dsrc_ptr + row_off + static_cast<std::size_t>(col),
                                q
                            );
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                x[i] += q[i];
                            }
                        }
                        detail::store_bf16x8_floats(
                            dsrc_ptr + row_off + static_cast<std::size_t>(col),
                            x
                        );
                    }
                }
            }
            if (v.d_attnres_q_f32 != nullptr) {
                smem_reduce_add_vec8(s_red, warp, lane, col, col_ok, dq, v.d_attnres_q_f32);
            }
        }
    }

    detail::pdl_launch_dependents_dev();
}

template <int kWidth, int kN>
void dispatch_attnres_fwd_n(
    const BlockAttnResRmsConfig& cfg,
    const BlockAttnResRmsFwdViews& v,
    cudaStream_t stream
) {
    const dim3 grid(static_cast<unsigned int>((cfg.rows + 3) / 4));
    if (!cfg.emit_fp8) {
        v8_block_attnres_rmsnorm_fwd_kernel<kWidth, kN, false, 32>
            <<<grid, 128U, 0, stream>>>(v, cfg.rows, cfg.rms_eps);
        return;
    }
    const bool use_128 = (cfg.scale_mode == V8Fp8ScaleGranularity::Block1x128Parity) ||
        (query_v8_device_caps().arch == V8Arch::Sm90a);
    if (use_128) {
        v8_block_attnres_rmsnorm_fwd_kernel<kWidth, kN, true, 128>
            <<<grid, 128U, 0, stream>>>(v, cfg.rows, cfg.rms_eps);
    } else {
        v8_block_attnres_rmsnorm_fwd_kernel<kWidth, kN, true, 32>
            <<<grid, 128U, 0, stream>>>(v, cfg.rows, cfg.rms_eps);
    }
}

template <int kWidth>
void dispatch_attnres_fwd_w(
    const BlockAttnResRmsConfig& cfg,
    const BlockAttnResRmsFwdViews& v,
    cudaStream_t stream
) {
    switch (cfg.num_sources) {
        case 1:
            dispatch_attnres_fwd_n<kWidth, 1>(cfg, v, stream);
            return;
        case 2:
            dispatch_attnres_fwd_n<kWidth, 2>(cfg, v, stream);
            return;
        case 3:
            dispatch_attnres_fwd_n<kWidth, 3>(cfg, v, stream);
            return;
        case 4:
            dispatch_attnres_fwd_n<kWidth, 4>(cfg, v, stream);
            return;
        case 5:
            dispatch_attnres_fwd_n<kWidth, 5>(cfg, v, stream);
            return;
        default:
            throw std::invalid_argument("v8 BlockAttnRes num_sources must be in [1, 5]");
    }
}

template <int kWidth, int kN>
void dispatch_attnres_bwd_n(
    const BlockAttnResRmsConfig& cfg,
    const BlockAttnResRmsBwdViews& v,
    cudaStream_t stream
) {
    const dim3 grid(static_cast<unsigned int>((cfg.rows + 3) / 4));
    if (v.overwrite_d_sources) {
        v8_block_attnres_rmsnorm_bwd_kernel<kWidth, kN, true>
            <<<grid, 128U, 0, stream>>>(v, cfg.rows);
    } else {
        v8_block_attnres_rmsnorm_bwd_kernel<kWidth, kN, false>
            <<<grid, 128U, 0, stream>>>(v, cfg.rows);
    }
}

template <int kWidth>
void dispatch_attnres_bwd_w(
    const BlockAttnResRmsConfig& cfg,
    const BlockAttnResRmsBwdViews& v,
    cudaStream_t stream
) {
    switch (cfg.num_sources) {
        case 1:
            dispatch_attnres_bwd_n<kWidth, 1>(cfg, v, stream);
            return;
        case 2:
            dispatch_attnres_bwd_n<kWidth, 2>(cfg, v, stream);
            return;
        case 3:
            dispatch_attnres_bwd_n<kWidth, 3>(cfg, v, stream);
            return;
        case 4:
            dispatch_attnres_bwd_n<kWidth, 4>(cfg, v, stream);
            return;
        case 5:
            dispatch_attnres_bwd_n<kWidth, 5>(cfg, v, stream);
            return;
        default:
            throw std::invalid_argument("v8 BlockAttnRes num_sources must be in [1, 5]");
    }
}

}  // namespace

V8DeviceCaps query_v8_device_caps() noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        (void)cudaGetLastError();
        return V8DeviceCaps{};
    }
    const auto idx = static_cast<std::size_t>(dev);
    if (idx >= kMaxCachedDevices) {
        return query_v8_caps_uncached(dev);
    }
    CachedDeviceCaps& slot = g_device_caps_cache[idx];
    try {
        std::call_once(slot.once, [&slot, dev]() noexcept {
            slot.caps = query_v8_caps_uncached(dev);
        });
    } catch (...) {
        return V8DeviceCaps{};
    }
    return slot.caps;
}

void launch_v8_block_attnres_rmsnorm_fwd(
    const BlockAttnResRmsConfig& cfg,
    const BlockAttnResRmsFwdViews& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0) {
        return;
    }
    switch (cfg.width) {
        case 512:
            dispatch_attnres_fwd_w<512>(cfg, v, stream);
            return;
        case 768:
            dispatch_attnres_fwd_w<768>(cfg, v, stream);
            return;
        case 896:
            dispatch_attnres_fwd_w<896>(cfg, v, stream);
            return;
        default:
            throw std::invalid_argument("v8 BlockAttnRes width must be 512, 768, or 896");
    }
}

void launch_v8_block_attnres_rmsnorm_bwd(
    const BlockAttnResRmsConfig& cfg,
    const BlockAttnResRmsBwdViews& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0) {
        return;
    }
    switch (cfg.width) {
        case 512:
            dispatch_attnres_bwd_w<512>(cfg, v, stream);
            return;
        case 768:
            dispatch_attnres_bwd_w<768>(cfg, v, stream);
            return;
        case 896:
            dispatch_attnres_bwd_w<896>(cfg, v, stream);
            return;
        default:
            throw std::invalid_argument("v8 BlockAttnRes width must be 512, 768, or 896");
    }
}

}  // namespace hydra3::kernels::v8
