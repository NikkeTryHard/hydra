#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/arch/h100_opt.cuh"
#include "v71/arch/h100/detail/h100_env.cuh"
#include "v71/arch/h100/detail/h100_ptx.cuh"
#include "v71/arch/h100/detail/h100_vec_helpers.cuh"

namespace hydra3::v71::kernels {

namespace {

using namespace detail;
using namespace h100_vec;
using Bf16 = __nv_bfloat16;
using Sz = std::size_t;

constexpr int kFastRmsW = 512;
constexpr int kRmsThreads = 128;
constexpr int kRmsWarps = kRmsThreads / 32;
constexpr int kRmsBwdH100MinBlocks = 4;

// Hopper 8-CTA/SM single-unpack BF16 RMSNorm forward (width <= 512, 16B aligned).
// Hoists gamma into registers once per CTA and unpacks x once per row (zero double-unpack).
__global__ __launch_bounds__(kRmsThreads, 8) void v71_rmsnorm_fwd_bf16_h100_kernel(
    RmsNormConfig c,
    RmsNormBf16G4FwdViews v
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.x) * kRmsWarps + warp;
    const int r_str = static_cast<int>(gridDim.x) * kRmsWarps;
    const Sz w_sz = static_cast<Sz>(c.width);
    const int w8 = c.width >> 3;
    const int w4 = c.width >> 2;
    const float inv_w = 1.0F / static_cast<float>(c.width);
    const auto* g4 = reinterpret_cast<const float4*>(v.gamma);

    float4 g[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i4 = ((lane + (k >> 1) * 32) << 1) | (k & 1);
        g[k] = load_g4(g4, i4, w4);
    }

    for (int row = row0; row < c.rows; row += r_str) {
        const Sz roff = static_cast<Sz>(row) * w_sz;
        const auto* x8 = reinterpret_cast<const uint4*>(v.x_bf16_in + roff);
        auto* y8 =
            (v.y_bf16_out != nullptr) ? reinterpret_cast<uint4*>(v.y_bf16_out + roff) : nullptr;
        auto* y4 =
            (v.y_f32_out != nullptr) ? reinterpret_cast<float4*>(v.y_f32_out + roff) : nullptr;
        float4 x[4];
        const uint4 u0 = (lane < w8) ? x8[lane] : uint4{};
        const uint4 u1 = (lane + 32 < w8) ? x8[lane + 32] : uint4{};
        unpack_u4_f4x2(u0, x[0], x[1]);
        unpack_u4_f4x2(u1, x[2], x[3]);
        const float sq = dot4_f32(x[0], x[0]) + dot4_f32(x[1], x[1]) + dot4_f32(x[2], x[2]) +
            dot4_f32(x[3], x[3]);
        const float rs = rsqrtf(warp_sum_f32(sq) * inv_w + c.eps);
        if (lane == 0 && v.rstd_out != nullptr) {
            v.rstd_out[row] = rs;
        }
#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            const int i8 = lane + grp * 32;
            if (i8 < w8) {
                const int j = grp * 2;
                const float4 o0 = f4_scale(f4_mul(x[j], g[j]), rs);
                const float4 o1 = f4_scale(f4_mul(x[j + 1], g[j + 1]), rs);
                if (y4 != nullptr) {
                    y4[i8 * 2] = o0;
                    y4[i8 * 2 + 1] = o1;
                }
                if (y8 != nullptr) {
                    y8[i8] = pack_f4x2_u4(o0, o1);
                }
            }
        }
    }
}

// Hopper 4-CTA/SM zero-SMEM register-resident mixed-dtype RMSNorm backward (width <= 512).
// Holds gamma[4], dgamma[4], and single-unpacked x[4]/dy[4] 100% in registers (0 SMEM ops in the
// row loop), uses streaming ld.global.cs on dead-after-read x and dy, reduces dgamma once in the
// CTA epilogue across 4 warps, and emits fire-and-forget red.global.v4.f32.add.
template <bool kXbf, bool kDybf>
__global__ __launch_bounds__(
    kRmsThreads,
    kRmsBwdH100MinBlocks
) void v71_rmsnorm_bwd_bf16_h100_kernel(RmsNormConfig c, RmsNormBf16G4BwdViews v) {
    __shared__ float s_dg[kRmsWarps][4][4][32];
    constexpr bool kPack8 = kXbf && kDybf;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.x) * kRmsWarps + warp;
    const int r_str = static_cast<int>(gridDim.x) * kRmsWarps;
    const Sz w_sz = static_cast<Sz>(c.width);
    const int w8 = c.width >> 3;
    const int w4 = c.width >> 2;
    const float iw = 1.0F / static_cast<float>(c.width);
    const bool do_dg = (v.dgamma != nullptr);
    const bool wd = (v.dot_dx_x_out != nullptr);
    const bool emit_dx = (v.dx_f32 != nullptr) || (v.dx_bf16 != nullptr) || wd;
    const bool g_al16 = is_al(v.gamma, 15U);

    auto col_i4 = [lane](int k) -> int {
        if constexpr (kPack8) {
            return ((lane + (k >> 1) * 32) << 1) | (k & 1);
        } else {
            return lane + k * 32;
        }
    };

    float4 g[4];
    float4 dg[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i4 = col_i4(k);
        if (v.gamma != nullptr && i4 < w4) {
            if (g_al16) {
                g[k] = __ldg(reinterpret_cast<const float4*>(v.gamma) + i4);
            } else {
                const int col0 = i4 << 2;
                g[k] = make_float4(
                    v.gamma[col0 + 0],
                    v.gamma[col0 + 1],
                    v.gamma[col0 + 2],
                    v.gamma[col0 + 3]
                );
            }
        } else {
            g[k] = make_float4(1.0F, 1.0F, 1.0F, 1.0F);
        }
        dg[k] = f4_zero();
    }

    for (int row = row0; row < c.rows; row += r_str) {
        const Sz roff = static_cast<Sz>(row) * w_sz;
        float4 x[4];
        float4 d[4];
        if constexpr (kPack8) {
            const auto* x8 = reinterpret_cast<const uint4*>(v.x_bf16_in + roff);
            const auto* d8 = reinterpret_cast<const uint4*>(v.dy_bf16_in + roff);
            const uint4 xu0 = (lane < w8) ? ld_global_cs_u4(x8 + lane) : uint4{};
            const uint4 xu1 = (lane + 32 < w8) ? ld_global_cs_u4(x8 + lane + 32) : uint4{};
            const uint4 du0 = (lane < w8) ? ld_global_cs_u4(d8 + lane) : uint4{};
            const uint4 du1 = (lane + 32 < w8) ? ld_global_cs_u4(d8 + lane + 32) : uint4{};
            unpack_u4_f4x2(xu0, x[0], x[1]);
            unpack_u4_f4x2(xu1, x[2], x[3]);
            unpack_u4_f4x2(du0, d[0], d[1]);
            unpack_u4_f4x2(du1, d[2], d[3]);
        } else {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i4 = lane + k * 32;
                if constexpr (kXbf) {
                    const auto* x2 = reinterpret_cast<const uint2*>(v.x_bf16_in + roff);
                    x[k] = (i4 < w4) ? unpack_u2_f4(ld_global_cs_u2(x2 + i4)) : f4_zero();
                } else {
                    const auto* x4 = reinterpret_cast<const float4*>(v.x_in + roff);
                    x[k] = (i4 < w4) ? ld_global_cs_f4(x4 + i4) : f4_zero();
                }
                if constexpr (kDybf) {
                    const auto* d2 = reinterpret_cast<const uint2*>(v.dy_bf16_in + roff);
                    d[k] = (i4 < w4) ? unpack_u2_f4(ld_global_cs_u2(d2 + i4)) : f4_zero();
                } else {
                    const auto* d4 = reinterpret_cast<const float4*>(v.dy + roff);
                    d[k] = (i4 < w4) ? ld_global_cs_f4(d4 + i4) : f4_zero();
                }
            }
        }

        float rs = (v.rstd != nullptr) ? __ldg(v.rstd + row) : 0.0F;
        if (v.rstd == nullptr) {
            const float sq = dot4_f32(x[0], x[0]) + dot4_f32(x[1], x[1]) + dot4_f32(x[2], x[2]) +
                dot4_f32(x[3], x[3]);
            rs = rsqrtf(warp_sum_f32(sq) * iw + c.eps);
        }

        float gx = 0.0F;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            gx += dot4_f32(f4_mul(d[k], g[k]), x[k]);
            if (do_dg) {
                dg[k] = f4_fma_s(rs, f4_mul(d[k], x[k]), dg[k]);
            }
        }
        const float cc = (warp_sum_f32(gx) * iw) * rs * rs;

        if (emit_dx) {
            auto* dx4 =
                (v.dx_f32 != nullptr) ? reinterpret_cast<float4*>(v.dx_f32 + roff) : nullptr;
            float dxx = 0.0F;
            if constexpr (kPack8) {
                auto* dx8 =
                    (v.dx_bf16 != nullptr) ? reinterpret_cast<uint4*>(v.dx_bf16 + roff) : nullptr;
#pragma unroll
                for (int grp = 0; grp < 2; ++grp) {
                    const int i8 = lane + grp * 32;
                    if (i8 < w8) {
                        const int j = grp * 2;
                        const float4 dv0 = f4_scale(f4_fma_s(-cc, x[j], f4_mul(d[j], g[j])), rs);
                        const float4 dv1 =
                            f4_scale(f4_fma_s(-cc, x[j + 1], f4_mul(d[j + 1], g[j + 1])), rs);
                        if (wd) {
                            dxx += dot4_f32(dv0, x[j]) + dot4_f32(dv1, x[j + 1]);
                        }
                        float4 o0 = dv0;
                        float4 o1 = dv1;
                        if (dx4 != nullptr) {
                            if (c.accumulate_dx) {
                                o0 = f4_add(dx4[i8 * 2], o0);
                                o1 = f4_add(dx4[i8 * 2 + 1], o1);
                            }
                            dx4[i8 * 2] = o0;
                            dx4[i8 * 2 + 1] = o1;
                        }
                        if (dx8 != nullptr) {
                            dx8[i8] = pack_f4x2_u4(o0, o1);
                        }
                    }
                }
            } else {
                auto* dx2 =
                    (v.dx_bf16 != nullptr) ? reinterpret_cast<uint2*>(v.dx_bf16 + roff) : nullptr;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int i4 = lane + k * 32;
                    if (i4 < w4) {
                        const float4 dv = f4_scale(f4_fma_s(-cc, x[k], f4_mul(d[k], g[k])), rs);
                        if (wd) {
                            dxx += dot4_f32(dv, x[k]);
                        }
                        float4 ov = dv;
                        if (dx4 != nullptr) {
                            if (c.accumulate_dx) {
                                ov = f4_add(dx4[i4], ov);
                            }
                            dx4[i4] = ov;
                        }
                        if (dx2 != nullptr) {
                            dx2[i4] = make_uint2(f2u(ov.x, ov.y), f2u(ov.z, ov.w));
                        }
                    }
                }
            }
            if (wd) {
                dxx = warp_sum_f32(dxx);
                if (lane == 0) {
                    v.dot_dx_x_out[row] = dxx;
                }
            }
        }
    }

    if (do_dg) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            s_dg[warp][k][0][lane] = dg[k].x;
            s_dg[warp][k][1][lane] = dg[k].y;
            s_dg[warp][k][2][lane] = dg[k].z;
            s_dg[warp][k][3][lane] = dg[k].w;
        }
        __syncthreads();
        const int i4_ep = col_i4(warp);
        if (i4_ep < w4) {
            const float s0 = s_dg[0][warp][0][lane] + s_dg[1][warp][0][lane] +
                s_dg[2][warp][0][lane] + s_dg[3][warp][0][lane];
            const float s1 = s_dg[0][warp][1][lane] + s_dg[1][warp][1][lane] +
                s_dg[2][warp][1][lane] + s_dg[3][warp][1][lane];
            const float s2 = s_dg[0][warp][2][lane] + s_dg[1][warp][2][lane] +
                s_dg[2][warp][2][lane] + s_dg[3][warp][2][lane];
            const float s3 = s_dg[0][warp][3][lane] + s_dg[1][warp][3][lane] +
                s_dg[2][warp][3][lane] + s_dg[3][warp][3][lane];
            if (s0 != 0.0F || s1 != 0.0F || s2 != 0.0F || s3 != 0.0F) {
                float* dst = v.dgamma + (i4_ep << 2);
                if (is_al(v.dgamma, 15U)) {
                    h100_ptx::red_global_add_v4_f32(dst, s0, s1, s2, s3);
                } else {
                    if (s0 != 0.0F) {
                        atomicAdd(dst + 0, s0);
                    }
                    if (s1 != 0.0F) {
                        atomicAdd(dst + 1, s1);
                    }
                    if (s2 != 0.0F) {
                        atomicAdd(dst + 2, s2);
                    }
                    if (s3 != 0.0F) {
                        atomicAdd(dst + 3, s3);
                    }
                }
            }
        }
    }
}

}  // namespace

bool try_launch_v71_rmsnorm_fwd_bf16_h100(
    const RmsNormConfig& cfg,
    const RmsNormBf16G4FwdViews& v,
    cudaStream_t stream
) {
    const bool ok = (cfg.rows > 0) && (cfg.width > 0) && (cfg.width <= kFastRmsW) &&
        ((cfg.width & 7) == 0) && (v.x_bf16_in != nullptr) && is_al(v.x_bf16_in, 15U) &&
        is_al(v.y_f32_out, 15U) && is_al(v.y_bf16_out, 15U) && is_al(v.gamma, 15U);
    if (!ok) {
        return false;
    }
    const int rb = (cfg.rows + kRmsWarps - 1) / kRmsWarps;
    const int cap = std::max(1, query_cur_sm_count() * 8);
    const unsigned int grid = static_cast<unsigned int>(std::min(rb, cap));
    v71_rmsnorm_fwd_bf16_h100_kernel<<<grid, kRmsThreads, 0U, stream>>>(cfg, v);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool try_launch_v71_rmsnorm_bwd_bf16_h100(
    const RmsNormConfig& cfg,
    const RmsNormBf16G4BwdViews& v,
    cudaStream_t stream
) {
    const bool x_bf = (v.x_bf16_in != nullptr);
    const bool dy_bf = (v.dy_bf16_in != nullptr);
    const bool has_x = x_bf || (v.x_in != nullptr);
    const bool has_dy = dy_bf || (v.dy != nullptr);
    const bool pack8 = x_bf && dy_bf;
    const bool w_ok = pack8 ? ((cfg.width & 7) == 0) : ((cfg.width & 3) == 0);
    const bool x_ok = x_bf ? is_al(v.x_bf16_in, pack8 ? 15U : 7U) : is_al(v.x_in, 15U);
    const bool dy_ok = dy_bf ? is_al(v.dy_bf16_in, pack8 ? 15U : 7U) : is_al(v.dy, 15U);
    const bool dx_bf_ok = is_al(v.dx_bf16, pack8 ? 15U : 7U);
    const bool ok = (cfg.rows > 0) && (cfg.width > 0) && (cfg.width <= kFastRmsW) && w_ok &&
        has_x && has_dy && x_ok && dy_ok && is_al(v.dx_f32, 15U) && dx_bf_ok;
    if (!ok) {
        return false;
    }
    const int rb = (cfg.rows + kRmsWarps - 1) / kRmsWarps;
    const int cap = std::max(1, detail::query_cur_bwd_sm_count() * 4);
    const unsigned int grid = static_cast<unsigned int>(std::min(rb, cap));
    if (x_bf && dy_bf) {
        v71_rmsnorm_bwd_bf16_h100_kernel<true, true><<<grid, kRmsThreads, 0U, stream>>>(cfg, v);
    } else if (x_bf) {
        v71_rmsnorm_bwd_bf16_h100_kernel<true, false><<<grid, kRmsThreads, 0U, stream>>>(cfg, v);
    } else if (dy_bf) {
        v71_rmsnorm_bwd_bf16_h100_kernel<false, true><<<grid, kRmsThreads, 0U, stream>>>(cfg, v);
    } else {
        v71_rmsnorm_bwd_bf16_h100_kernel<false, false><<<grid, kRmsThreads, 0U, stream>>>(cfg, v);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

}  // namespace hydra3::v71::kernels
