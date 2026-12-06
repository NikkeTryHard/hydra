#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <type_traits>

#include "detail/ln_common.cuh"
#include "detail/pdl.cuh"
#include "detail/v7_common.cuh"
#include "hydra3/g4_profile.hpp"
#include "hydra3/kernels.cuh"
#include "hydra3/kernels/g4/v7_attnres_g4.cuh"
#include "hydra3/kernels/v7_blocks.cuh"

namespace hydra3::kernels {

using namespace detail;

namespace {

struct Cat2D128Args {
    const __nv_bfloat16 *dy, *left, *right, *gamma;
    const float *mean, *rstd;
    __nv_bfloat16 *d_left, *d_right;
    float *dgamma_f32, *dbeta_f32, *d_right_bias_grad_f32;
    std::uint8_t* d_left_fp8;
    const float* left_inv_scale;
    std::uint32_t* left_amax_cur;
    std::uint8_t* d_right_fp8;
    const float* right_inv_scale;
    std::uint32_t* right_amax_cur;
    int rows;
};

template <bool kAccRightBias = false, bool kFp8Out = false>
__global__ __launch_bounds__(128) void cat2_ln_bwd_bf16_d128_kernel(Cat2D128Args a) {
    constexpr int kRowsPerWarp = 16;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row_start = static_cast<int>(blockIdx.x) * (4 * kRowsPerWarp) + warp * kRowsPerWarp;
    const int col = lane * 4;
    auto u4 = [](Bf16x4 b, float* o) {
        const float2 f0 = __bfloat1622float2(b.lo), f1 = __bfloat1622float2(b.hi);
        o[0] = f0.x;
        o[1] = f0.y;
        o[2] = f1.x;
        o[3] = f1.y;
    };
    float glf[4], grf[4], agl[4]{}, agr[4]{}, abl[4]{}, abr[4]{}, ar[4]{};
    u4(load_bf16x4(a.gamma + col), glf);
    u4(load_bf16x4(a.gamma + 128 + col), grf);
    const float l_inv_sc = kFp8Out ? *a.left_inv_scale : 0.0f;
    const float r_inv_sc = kFp8Out ? *a.right_inv_scale : 0.0f;
    float lmax_l = 0.0f, lmax_r = 0.0f;

#pragma unroll 1
    for (int r_off = 0; r_off < kRowsPerWarp; ++r_off) {
        const int row = row_start + r_off;
        if (row >= a.rows) {
            break;
        }
        const std::size_t hoff = static_cast<std::size_t>(row) * 128U + col;
        const std::size_t foff = static_cast<std::size_t>(row) * 256U + col;
        float lf[4], rf[4], ylf[4], yrf[4], xl[4], xr[4], dgl[4], dgr[4];
        u4(load_bf16x4(a.left + hoff), lf);
        u4(load_bf16x4(a.right + hoff), rf);
        u4(load_bf16x4(a.dy + foff), ylf);
        u4(load_bf16x4(a.dy + foff + 128U), yrf);
        const float m = a.mean[row], rs = a.rstd[row];
        float s1 = 0.0f, s2 = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            xl[j] = (lf[j] - m) * rs;
            xr[j] = (rf[j] - m) * rs;
            agl[j] += ylf[j] * xl[j];
            agr[j] += yrf[j] * xr[j];
            abl[j] += ylf[j];
            abr[j] += yrf[j];
            dgl[j] = ylf[j] * glf[j];
            dgr[j] = yrf[j] * grf[j];
            s1 += dgl[j] + dgr[j];
            s2 += dgl[j] * xl[j] + dgr[j] * xr[j];
        }
        s1 = warp_sum(s1) * (1.0f / 256.0f);
        s2 = warp_sum(s2) * (1.0f / 256.0f);
        float ol[4], orv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            ol[j] = rs * (dgl[j] - s1 - xl[j] * s2);
            orv[j] = rs * (dgr[j] - s1 - xr[j] * s2);
            if constexpr (kAccRightBias) {
                ar[j] += orv[j];
            }
            if constexpr (kFp8Out) {
                lmax_l = fmaxf(lmax_l, fabsf(ol[j]));
                lmax_r = fmaxf(lmax_r, fabsf(orv[j]));
            }
        }
        if constexpr (kFp8Out) {
            store_fp8x4_e5m2(a.d_left_fp8 + hoff, l_inv_sc, ol[0], ol[1], ol[2], ol[3]);
            store_fp8x4_e5m2(a.d_right_fp8 + hoff, r_inv_sc, orv[0], orv[1], orv[2], orv[3]);
        } else {
            store_bf16x4(a.d_left + hoff, ol[0], ol[1], ol[2], ol[3]);
            store_bf16x4(a.d_right + hoff, orv[0], orv[1], orv[2], orv[3]);
        }
    }
    __shared__ float sg[4][256], sb[4][256];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        sg[warp][col + j] = agl[j];
        sg[warp][128 + col + j] = agr[j];
        sb[warp][col + j] = abl[j];
        sb[warp][128 + col + j] = abr[j];
    }
    __syncthreads();
    const int tid = static_cast<int>(threadIdx.x);
    for (int o = 0; o < 256; o += 128) {
        const int idx = o + tid;
        atomicAdd(&a.dgamma_f32[idx], sg[0][idx] + sg[1][idx] + sg[2][idx] + sg[3][idx]);
        atomicAdd(&a.dbeta_f32[idx], sb[0][idx] + sb[1][idx] + sb[2][idx] + sb[3][idx]);
    }
    if constexpr (kAccRightBias) {
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sg[warp][col + j] = ar[j];
        }
        __syncthreads();
        atomicAdd(&a.d_right_bias_grad_f32[tid], sg[0][tid] + sg[1][tid] + sg[2][tid] + sg[3][tid]);
    }
    if constexpr (kFp8Out) {
        lmax_l = warp_max_ln(lmax_l);
        lmax_r = warp_max_ln(lmax_r);
        if (lane == 0) {
            if (a.left_amax_cur != nullptr && isfinite(lmax_l)) {
                atomicMax(a.left_amax_cur, __float_as_uint(lmax_l));
            }
            if (a.right_amax_cur != nullptr && isfinite(lmax_r)) {
                atomicMax(a.right_amax_cur, __float_as_uint(lmax_r));
            }
        }
    }
}

struct FusedLnArBwdArgs {
    const __nv_bfloat16 *dy_ln, *d_res_in, *ln_gamma;
    const float *ln_mean, *ln_rstd;
    float *d_ln_gamma_f32, *d_ln_beta_f32;
    const float* gate_dz;
    const __nv_bfloat16* w_gate;
    int heads;
    AttnResPtrs<__nv_bfloat16> sources;
    const __nv_bfloat16* query;
    const float *alpha, *rms_inv;
    AttnResGradBf16Ptrs d_sources_bf16;
    float* d_query_f32;
    int rows, width;
    bool overwrite;
    std::uint8_t* next_fp8_e5m2;
    float* next_bgrad_f32;
    const float* next_d_inv_scale;
    std::uint32_t* next_d_amax_cur;
};

template <bool kEnabled, std::size_t kRows>
struct SmemColAcc {
    float buf[kRows][32U];
};

template <std::size_t kRows>
struct SmemColAcc<false, kRows> {
    float dummy;
};

__device__ __forceinline__ Bf16x8 ldg_bf16x8(const __nv_bfloat16* p) {
    return unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(p)));
}

__device__ __forceinline__ void fma8_arr(const Bf16x8& v, float s, float* o) {
    fma8_from_bf16(v, s, o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7]);
}

__device__ __forceinline__ Bf16x8 pack8_arr(const float* o) {
    return {
        __floats2bfloat162_rn(o[0], o[1]),
        __floats2bfloat162_rn(o[2], o[3]),
        __floats2bfloat162_rn(o[4], o[5]),
        __floats2bfloat162_rn(o[6], o[7])
    };
}

template <int kWidth, int kChunk, typename Vec>
__device__ __forceinline__ auto& lane_half(Vec& v) {
    if constexpr (kWidth == 256) {
        return v;
    } else if constexpr (kChunk == 0) {
        return v.lo;
    } else {
        return v.hi;
    }
}

template <int kWidth, int kN, bool kOverwrite, bool kEmitNext>
__global__ __launch_bounds__(128, 6) void ln_bwd_attnres_bwd_bf16_w_kernel(FusedLnArBwdArgs a) {
    static_assert(kWidth == 256 || kWidth == 512, "supported widths");
    constexpr bool kHasCh1 = (kWidth == 512);
    constexpr int kChunks = kHasCh1 ? 2 : 1;
    constexpr int kElems = kWidth / 32;
    constexpr std::size_t kSmemRows = static_cast<std::size_t>(kElems);
    constexpr std::size_t kSmemWords = static_cast<std::size_t>(kWidth / 64);
    constexpr float kInvW = 1.0f / static_cast<float>(kWidth);

    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int col = lane * kElems;

    __shared__ float s_dg[kSmemRows][32U], s_db[kSmemRows][32U], s_dq[kSmemRows][32U];
    __shared__ SmemColAcc<kEmitNext, kSmemRows> s_bg;
    __shared__ std::uint32_t s_q[kSmemWords][32U];
    __shared__ const __nv_bfloat16* s_ptrs[5U];
    __shared__ __nv_bfloat16* ds_ptrs[5U];
    __shared__ float s_a[4U][static_cast<std::size_t>(kN)], s_r[4U][static_cast<std::size_t>(kN)];
    __shared__ float s_s[4U][static_cast<std::size_t>(kN)], s_ds[4U][static_cast<std::size_t>(kN)];
    __shared__ float s_dz[4U][8U], s_max[4U], s_inv_scale;

    if (tid == 0) {
        unroll_k<0, 5>([&](auto k) {
            s_ptrs[k.value] = a.sources.ptr[k.value];
            ds_ptrs[k.value] = a.d_sources_bf16.ptr[k.value];
        });
        s_inv_scale = (kEmitNext && a.next_fp8_e5m2 != nullptr) ? *a.next_d_inv_scale : 0.0f;
    }
    if (warp == 0) {
        unroll_k<0, kChunks>([&](auto c) {
            store_smem_bf16x8(s_q, c.value * 4, lane, load_bf16x8(a.query + col + c.value * 8));
        });
    }
    for (int i = tid; i < kWidth; i += 128) {
        const int j = i >> 5, cl = i & 31;
        s_dg[j][cl] = s_db[j][cl] = s_dq[j][cl] = 0.0f;
        if constexpr (kEmitNext) {
            s_bg.buf[j][cl] = 0.0f;
        }
    }
    __syncthreads();
    if constexpr (kWidth == 512) {
        pdl_wait();
    }

    const bool has_gate = (a.gate_dz != nullptr);
    const bool has_fp8 = kEmitNext && (a.next_fp8_e5m2 != nullptr);
    const bool has_bgrad = kEmitNext && (a.next_bgrad_f32 != nullptr);
    float local_max = 0.0f;
    auto dot_lane = [&](const LaneBf16Vec<kWidth>& u, const LaneBf16Vec<kWidth>& v) {
        float acc = 0.0f;
        unroll_k<0, kChunks>([&](auto c) {
            acc += dot8(lane_half<kWidth, c.value>(u), lane_half<kWidth, c.value>(v));
        });
        return acc;
    };

    for (int row = static_cast<int>(blockIdx.x) * 4 + warp; row < a.rows;
         row += static_cast<int>(gridDim.x) * 4) {
        const std::size_t row_col =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(kWidth) +
            static_cast<std::size_t>(col);
        if (lane < kN) {
            const std::size_t st =
                static_cast<std::size_t>(row) * 5U + static_cast<std::size_t>(lane);
            s_a[warp][lane] = a.alpha[st];
            s_r[warp][lane] = a.rms_inv[st];
        }
        if (has_gate && lane < a.heads) {
            s_dz[warp][lane] =
                a.gate_dz
                    [static_cast<std::size_t>(row) * static_cast<std::size_t>(a.heads) +
                     static_cast<std::size_t>(lane)];
        }
        __syncwarp();

        LaneBf16Vec<kWidth> xv{}, v0_keep{};
        {
            float xf[kElems]{};
            auto accum_src = [&](int k, const LaneBf16Vec<kWidth>& vk) {
                const float ak = s_a[warp][k];
                float qdot = 0.0f;
                unroll_k<0, kChunks>([&](auto c) {
                    const auto& vh = lane_half<kWidth, c.value>(vk);
                    fma8_arr(vh, ak, xf + c.value * 8);
                    qdot += dot8(load_smem_bf16x8(s_q, c.value * 4, lane), vh);
                });
                qdot = warp_sum(qdot);
                if (lane == 0) {
                    s_s[warp][k] = qdot * s_r[warp][k];
                }
            };
            if constexpr (kN == 1) {
                v0_keep = load_lane_evict_last<kWidth>(a.sources.ptr[0] + row_col);
                accum_src(0, v0_keep);
            } else {
#pragma unroll 1
                for (int k = 0; k < kN; ++k) {
                    accum_src(k, load_lane_evict_last<kWidth>(s_ptrs[k] + row_col));
                }
            }
            unroll_k<0, kChunks>([&](auto c) {
                lane_half<kWidth, c.value>(xv) = pack8_arr(xf + c.value * 8);
            });
        }

        LaneBf16Vec<kWidth> dy_ar{};
        {
            const auto dyv = load_lane_stream<kWidth>(a.dy_ln + row_col);
            const float m = a.ln_mean[row], rs = a.ln_rstd[row];
            float s1 = 0.0f, s2 = 0.0f;
            unroll_k<0, kChunks>([&](auto c) {
                const auto& xh = lane_half<kWidth, c.value>(xv);
                const auto& yh = lane_half<kWidth, c.value>(dyv);
                const Bf16x8 gh = ldg_bf16x8(a.ln_gamma + col + c.value * 8);
                auto st = [&](int o, __nv_bfloat162 x2, __nv_bfloat162 y2, __nv_bfloat162 g2) {
                    const float2 xf = __bfloat1622float2(x2), yf = __bfloat1622float2(y2);
                    const float2 gf = __bfloat1622float2(g2);
                    const float x0 = (xf.x - m) * rs, x1 = (xf.y - m) * rs;
                    const float d0 = yf.x * gf.x, d1 = yf.y * gf.y;
                    s1 += d0 + d1;
                    s2 += d0 * x0 + d1 * x1;
                    atomicAdd(&s_dg[c.value * 8 + o][lane], yf.x * x0);
                    atomicAdd(&s_dg[c.value * 8 + o + 1][lane], yf.y * x1);
                    atomicAdd(&s_db[c.value * 8 + o][lane], yf.x);
                    atomicAdd(&s_db[c.value * 8 + o + 1][lane], yf.y);
                };
                st(0, xh.v0, yh.v0, gh.v0);
                st(2, xh.v1, yh.v1, gh.v1);
                st(4, xh.v2, yh.v2, gh.v2);
                st(6, xh.v3, yh.v3, gh.v3);
            });
            s1 = warp_sum(s1) * kInvW;
            s2 = warp_sum(s2) * kInvW;
            LaneBf16Vec<kWidth> dr_in{};
            const bool has_dr = (a.d_res_in != nullptr);
            if (has_dr) {
                dr_in = load_lane_stream<kWidth>(a.d_res_in + row_col);
            }
            unroll_k<0, kChunks>([&](auto c) {
                const auto& xh = lane_half<kWidth, c.value>(xv);
                const auto& yh = lane_half<kWidth, c.value>(dyv);
                const Bf16x8 gh = ldg_bf16x8(a.ln_gamma + col + c.value * 8);
                const auto& drh = lane_half<kWidth, c.value>(dr_in);
                float v[8];
                auto p = [&](int o, auto x2, auto y2, auto g2, auto d2) {
                    const float2 xf = __bfloat1622float2(x2), yf = __bfloat1622float2(y2);
                    const float2 gf = __bfloat1622float2(g2);
                    v[o] = rs * (yf.x * gf.x - s1 - ((xf.x - m) * rs) * s2);
                    v[o + 1] = rs * (yf.y * gf.y - s1 - ((xf.y - m) * rs) * s2);
                    if (has_dr) {
                        const float2 df = __bfloat1622float2(d2);
                        v[o] += df.x;
                        v[o + 1] += df.y;
                    }
                };
                p(0, xh.v0, yh.v0, gh.v0, drh.v0);
                p(2, xh.v1, yh.v1, gh.v1, drh.v1);
                p(4, xh.v2, yh.v2, gh.v2, drh.v2);
                p(6, xh.v3, yh.v3, gh.v3, drh.v3);
                if (has_gate) {
#pragma unroll 1
                    for (int h = 0; h < a.heads; ++h) {
                        const std::size_t wo = static_cast<std::size_t>(h) * kWidth +
                            static_cast<std::size_t>(col + c.value * 8);
                        fma8_arr(ldg_bf16x8(a.w_gate + wo), s_dz[warp][h], v);
                    }
                }
                lane_half<kWidth, c.value>(dy_ar) = pack8_arr(v);
            });
        }

        auto emit_src = [&](int k, const LaneBf16Vec<kWidth>& vk) {
            __nv_bfloat16* dst = ds_ptrs[k];
            const bool has_dst = (dst != nullptr);
            const bool e_fp8 = kEmitNext && (k == kN - 1) && has_fp8;
            const bool e_bg = kEmitNext && (k == kN - 1) && has_bgrad;
            const float rk = s_r[warp][k], ak = s_a[warp][k];
            const float dr = s_ds[warp][k] * rk, srw = s_s[warp][k] * rk * kInvW;
            const float inv_sc = s_inv_scale;
            LaneBf16Vec<kWidth> out{}, pv_all{};
            uint2 fp8_v[kChunks]{};
            if constexpr (!kOverwrite && (!kHasCh1 || !kEmitNext)) {
                if (has_dst) {
                    pv_all = load_lane_evict_last<kWidth>(dst + row_col);
                }
            }
            unroll_k<0, kChunks>([&](auto c) {
                Bf16x8 ph = lane_half<kWidth, c.value>(pv_all);
                if constexpr (!kOverwrite && kHasCh1 && kEmitNext) {
                    if (has_dst) {
                        ph = load_bf16x8(dst + row_col + c.value * 8);
                    }
                }
                const auto& dh = lane_half<kWidth, c.value>(dy_ar);
                const auto& vh = lane_half<kWidth, c.value>(vk);
                [[maybe_unused]] std::uint16_t p[4]{};
                auto step = [&](int i, __nv_bfloat162 d2, __nv_bfloat162 v2, __nv_bfloat162 p2) {
                    const int idx = c.value * 8 + 2 * i;
                    const float2 vf = __bfloat1622float2(v2);
                    if (dr != 0.0f) {
                        atomicAdd(&s_dq[idx][lane], dr * vf.x);
                        atomicAdd(&s_dq[idx + 1][lane], dr * vf.y);
                    }
                    if (!has_dst) {
                        return __nv_bfloat162{};
                    }
                    const float2 df = __bfloat1622float2(d2);
                    const float2 qf =
                        __bfloat1622float2(load_smem_bf16x2(s_q, c.value * 4 + i, lane));
                    float g0 = ak * df.x + dr * (qf.x - srw * vf.x);
                    float g1 = ak * df.y + dr * (qf.y - srw * vf.y);
                    if constexpr (!kOverwrite) {
                        const float2 pf = __bfloat1622float2(p2);
                        g0 += pf.x;
                        g1 += pf.y;
                    }
                    if constexpr (kEmitNext) {
                        if (e_fp8) {
                            p[i] = __nv_fp8x2_e5m2(make_float2(g0 * inv_sc, g1 * inv_sc)).__x;
                            local_max = fmaxf(local_max, fmaxf(fabsf(g0), fabsf(g1)));
                        }
                        if (e_bg) {
                            atomicAdd(&s_bg.buf[idx][lane], g0);
                            atomicAdd(&s_bg.buf[idx + 1][lane], g1);
                        }
                    }
                    return __floats2bfloat162_rn(g0, g1);
                };
                auto& ob = lane_half<kWidth, c.value>(out);
                ob.v0 = step(0, dh.v0, vh.v0, ph.v0);
                ob.v1 = step(1, dh.v1, vh.v1, ph.v1);
                ob.v2 = step(2, dh.v2, vh.v2, ph.v2);
                ob.v3 = step(3, dh.v3, vh.v3, ph.v3);
                if constexpr (kEmitNext) {
                    if (e_fp8) {
                        fp8_v[c.value] = make_uint2(
                            static_cast<std::uint32_t>(p[0]) |
                                (static_cast<std::uint32_t>(p[1]) << 16U),
                            static_cast<std::uint32_t>(p[2]) |
                                (static_cast<std::uint32_t>(p[3]) << 16U)
                        );
                    }
                }
            });
            if (has_dst) {
                store_lane_evict_last<kWidth>(dst + row_col, out);
                if constexpr (kEmitNext) {
                    if (e_fp8) {
                        if constexpr (kHasCh1) {
                            store_fp8x16_stream(a.next_fp8_e5m2 + row_col, fp8_v[0], fp8_v[1]);
                        } else {
                            store_fp8x8_stream(a.next_fp8_e5m2 + row_col, fp8_v[0]);
                        }
                    }
                }
            }
        };

        if constexpr (kN == 1) {
            const float da = warp_sum(dot_lane(dy_ar, v0_keep));
            if (lane == 0) {
                const float ak = s_a[warp][0];
                s_ds[warp][0] = ak * (da - ak * da);
            }
            __syncwarp();
            emit_src(0, v0_keep);
        } else {
#pragma unroll 1
            for (int k = 0; k < kN; ++k) {
                const float da =
                    warp_sum(dot_lane(dy_ar, load_lane_evict_last<kWidth>(s_ptrs[k] + row_col)));
                if (lane == 0) {
                    s_ds[warp][k] = da;
                }
            }
            __syncwarp();
            if (lane == 0) {
                float dot_a = 0.0f;
                for (int k = 0; k < kN; ++k) {
                    dot_a += s_a[warp][k] * s_ds[warp][k];
                }
                for (int k = 0; k < kN; ++k) {
                    s_ds[warp][k] = s_a[warp][k] * (s_ds[warp][k] - dot_a);
                }
            }
            __syncwarp();
#pragma unroll 1
            for (int k = 0; k < kN; ++k) {
                emit_src(k, load_lane_evict_last<kWidth>(s_ptrs[k] + row_col));
            }
        }
    }

    if constexpr (kEmitNext) {
        if (has_fp8) {
            local_max = warp_max_ln(local_max);
            if (lane == 0) {
                s_max[warp] = local_max;
            }
        }
    }
    __syncthreads();
    if constexpr (kWidth == 512) {
        pdl_trigger();
    }
    if constexpr (kEmitNext) {
        if (has_fp8 && tid == 0 && a.next_d_amax_cur != nullptr) {
            const float cm = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
            if (isfinite(cm)) {
                atomicMax(a.next_d_amax_cur, __float_as_uint(cm));
            }
        }
    }
    auto flush = [](float* p, int c, float v) {
        if (p != nullptr && v != 0.0f) {
            atomicAdd(&p[c], v);
        }
    };
    for (int i = tid; i < kWidth; i += 128) {
        const int j = i >> 5, cl = i & 31, c = cl * kElems + j;
        flush(a.d_ln_gamma_f32, c, s_dg[j][cl]);
        flush(a.d_ln_beta_f32, c, s_db[j][cl]);
        flush(a.d_query_f32, c, s_dq[j][cl]);
        if constexpr (kEmitNext) {
            if (has_bgrad) {
                flush(a.next_bgrad_f32, c, s_bg.buf[j][cl]);
            }
        }
    }
}

template <int kN>
__global__ __launch_bounds__(128) void ln_bwd_attnres_bwd_bf16_generic_kernel(FusedLnArBwdArgs a) {
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    __shared__ const __nv_bfloat16* s_ptrs[5U];
    __shared__ __nv_bfloat16* ds_ptrs[5U];
    __shared__ float s_a[4U][5U], s_r[4U][5U], s_s[4U][5U], s_ds[4U][5U];
    if (tid == 0) {
        unroll_k<0, 5>([&](auto k) {
            s_ptrs[k.value] = a.sources.ptr[k.value];
            ds_ptrs[k.value] = a.d_sources_bf16.ptr[k.value];
        });
    }
    __syncthreads();
    if (row >= a.rows) {
        return;
    }
    if (lane < kN) {
        const std::size_t st = static_cast<std::size_t>(row) * 5U + static_cast<std::size_t>(lane);
        s_a[warp][lane] = a.alpha[st];
        s_r[warp][lane] = a.rms_inv[st];
    }
    __syncwarp();
    const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(a.width);
    const float inv_w = 1.0f / static_cast<float>(a.width), m = a.ln_mean[row], rs = a.ln_rstd[row];
    auto recon_x = [&](int c) {
        float acc = 0.0f;
        for (int k = 0; k < kN; ++k) {
            acc = fmaf(s_a[warp][k], __bfloat162float(s_ptrs[k][row_off + c]), acc);
        }
        return __bfloat162float(__float2bfloat16_rn(acc));
    };
    float s1_acc = 0.0f, s2_acc = 0.0f;
    for (int c = lane; c < a.width; c += 32) {
        const float xh = (recon_x(c) - m) * rs, y = __bfloat162float(a.dy_ln[row_off + c]);
        const float dg = y * __bfloat162float(a.ln_gamma[c]);
        s1_acc += dg;
        s2_acc += dg * xh;
        if (a.d_ln_gamma_f32 != nullptr)
            atomicAdd(&a.d_ln_gamma_f32[c], y * xh);
        if (a.d_ln_beta_f32 != nullptr)
            atomicAdd(&a.d_ln_beta_f32[c], y);
    }
    s1_acc = warp_sum(s1_acc) * inv_w;
    s2_acc = warp_sum(s2_acc) * inv_w;
    auto comp_dy = [&](int c) {
        const float xh = (recon_x(c) - m) * rs;
        const float dg = __bfloat162float(a.dy_ln[row_off + c]) * __bfloat162float(a.ln_gamma[c]);
        float v = rs * (dg - s1_acc - xh * s2_acc);
        if (a.d_res_in != nullptr) {
            v += __bfloat162float(a.d_res_in[row_off + c]);
        }
        if (a.gate_dz != nullptr) {
            const std::size_t go =
                static_cast<std::size_t>(row) * static_cast<std::size_t>(a.heads);
            for (int h = 0; h < a.heads; ++h) {
                const std::size_t wo =
                    static_cast<std::size_t>(h) * static_cast<std::size_t>(a.width) +
                    static_cast<std::size_t>(c);
                v = fmaf(
                    a.gate_dz[go + static_cast<std::size_t>(h)],
                    __bfloat162float(a.w_gate[wo]),
                    v
                );
            }
        }
        return __bfloat162float(__float2bfloat16_rn(v));
    };
    for (int k = 0; k < kN; ++k) {
        float da = 0.0f, qdot = 0.0f;
        for (int c = lane; c < a.width; c += 32) {
            const float vk = __bfloat162float(s_ptrs[k][row_off + c]);
            da += comp_dy(c) * vk;
            qdot += __bfloat162float(a.query[c]) * vk;
        }
        da = warp_sum(da);
        qdot = warp_sum(qdot);
        if (lane == 0) {
            s_ds[warp][k] = da;
            s_s[warp][k] = qdot * s_r[warp][k];
        }
    }
    __syncwarp();
    if (lane == 0) {
        float dot_a = 0.0f;
        for (int k = 0; k < kN; ++k) {
            dot_a += s_a[warp][k] * s_ds[warp][k];
        }
        for (int k = 0; k < kN; ++k) {
            s_ds[warp][k] = s_a[warp][k] * (s_ds[warp][k] - dot_a);
        }
    }
    __syncwarp();
    for (int c = lane; c < a.width; c += 32) {
        const float dy_f = comp_dy(c), qf = __bfloat162float(a.query[c]);
        float dq_c = 0.0f;
        for (int k = 0; k < kN; ++k) {
            const float vk = __bfloat162float(s_ptrs[k][row_off + c]);
            const float rk = s_r[warp][k], dr = s_ds[warp][k] * rk;
            dq_c += dr * vk;
            if (__nv_bfloat16* dst = ds_ptrs[k]; dst != nullptr) {
                float g = s_a[warp][k] * dy_f + dr * (qf - s_s[warp][k] * rk * inv_w * vk);
                if (!a.overwrite) {
                    g += __bfloat162float(dst[row_off + c]);
                }
                dst[row_off + c] = __float2bfloat16_rn(g);
            }
        }
        if (a.d_query_f32 != nullptr && dq_c != 0.0f) {
            atomicAdd(&a.d_query_f32[c], dq_c);
        }
    }
}

template <typename Fn>
inline void dispatch_bool(bool v, Fn&& fn) {
    v ? fn(std::true_type{}) : fn(std::false_type{});
}

template <int kI = 1, typename Fn>
inline void dispatch_sources(int n, Fn&& fn) {
    if constexpr (kI <= 5) {
        (n == kI || kI == 5) ? fn(std::integral_constant<int, kI>{})
                             : dispatch_sources<kI + 1>(n, fn);
    }
}

template <int kN>
void reg_fused_bwd_carveout() noexcept {
    const void* fns[4] = {
        reinterpret_cast<const void*>(ln_bwd_attnres_bwd_bf16_w_kernel<512, kN, false, false>),
        reinterpret_cast<const void*>(ln_bwd_attnres_bwd_bf16_w_kernel<512, kN, false, true>),
        reinterpret_cast<const void*>(ln_bwd_attnres_bwd_bf16_w_kernel<512, kN, true, false>),
        reinterpret_cast<const void*>(ln_bwd_attnres_bwd_bf16_w_kernel<512, kN, true, true>)
    };
    for (const void* f : fns) {
        set_preferred_smem_carveout(f, 50);
    }
    if constexpr (kN < 5) {
        reg_fused_bwd_carveout<kN + 1>();
    }
}

void ensure_fused_bwd_carveout(cudaStream_t stream) noexcept {
    static std::atomic<bool> configured{false};
    if (configured.load(std::memory_order_acquire) || attnres_stream_is_capturing(stream)) {
        return;
    }
    static std::once_flag once;
    std::call_once(once, []() {
        reg_fused_bwd_carveout<1>();
        configured.store(true, std::memory_order_release);
    });
}

}  // namespace

namespace detail {
void launch_cat2_ln_bwd_bf16_non_d128(
    const __nv_bfloat16* dy,
    const __nv_bfloat16* left,
    const __nv_bfloat16* right,
    const __nv_bfloat16* gamma,
    const float* mean,
    const float* rstd,
    __nv_bfloat16* d_left,
    __nv_bfloat16* d_right,
    float* dgamma_f32,
    float* dbeta_f32,
    float* d_right_bias_grad_f32,
    bool has_fp8,
    int rows,
    int half_width,
    cudaStream_t stream
);
}  // namespace detail

void launch_cat2_ln_bwd_bf16(
    const __nv_bfloat16* dy,
    const __nv_bfloat16* left,
    const __nv_bfloat16* right,
    const __nv_bfloat16* gamma,
    const float* mean,
    const float* rstd,
    __nv_bfloat16* d_left,
    __nv_bfloat16* d_right,
    float* dgamma_f32,
    float* dbeta_f32,
    int rows,
    int half_width,
    cudaStream_t stream,
    float* d_right_bias_grad_f32,
    std::uint8_t* d_left_fp8_e5m2,
    const float* left_inv_scale,
    std::uint32_t* left_amax_cur,
    std::uint8_t* d_right_fp8_e5m2,
    const float* right_inv_scale,
    std::uint32_t* right_amax_cur
) {
    if (rows <= 0) {
        return;
    }
    if (half_width == 128) {
        const unsigned int g = (static_cast<unsigned int>(rows) + 63U) / 64U;
        Cat2D128Args args{
            dy,
            left,
            right,
            gamma,
            mean,
            rstd,
            d_left,
            d_right,
            dgamma_f32,
            dbeta_f32,
            d_right_bias_grad_f32,
            d_left_fp8_e5m2,
            left_inv_scale,
            left_amax_cur,
            d_right_fp8_e5m2,
            right_inv_scale,
            right_amax_cur,
            rows
        };
        dispatch_bool(d_right_bias_grad_f32 != nullptr, [&](auto rb_t) {
            dispatch_bool(d_left_fp8_e5m2 != nullptr, [&](auto fp8_t) {
                cat2_ln_bwd_bf16_d128_kernel<rb_t.value, fp8_t.value><<<g, 128, 0, stream>>>(args);
            });
        });
        return;
    }
    launch_cat2_ln_bwd_bf16_non_d128(
        dy,
        left,
        right,
        gamma,
        mean,
        rstd,
        d_left,
        d_right,
        dgamma_f32,
        dbeta_f32,
        d_right_bias_grad_f32,
        d_left_fp8_e5m2 != nullptr || d_right_fp8_e5m2 != nullptr,
        rows,
        half_width,
        stream
    );
}

void launch_ln_bwd_attnres_bwd_bf16(
    const __nv_bfloat16* dy_ln,
    const __nv_bfloat16* d_res_in,
    const __nv_bfloat16* ln_gamma,
    const float* ln_mean,
    const float* ln_rstd,
    float* d_ln_gamma_f32,
    float* d_ln_beta_f32,
    const float* gate_dz,
    const __nv_bfloat16* w_gate,
    int heads,
    AttnResPtrs<__nv_bfloat16> sources,
    int num_sources,
    const __nv_bfloat16* query,
    const float* alpha,
    const float* rms_inv,
    AttnResGradBf16Ptrs d_sources_bf16,
    float* d_query_f32,
    int rows,
    int width,
    bool overwrite,
    cudaStream_t stream,
    std::uint8_t* next_fp8_e5m2,
    float* next_bgrad_f32,
    const float* next_d_inv_scale,
    std::uint32_t* next_d_amax_cur
) {
    validate_attnres_sources(num_sources, width);
    if (rows <= 0) {
        return;
    }
    const bool has_gate = (gate_dz != nullptr), has_fp8 = (next_fp8_e5m2 != nullptr);
    if ((has_gate && (w_gate == nullptr || heads <= 0)) ||
        (has_fp8 && next_d_inv_scale == nullptr)) {
        throw std::invalid_argument("launch_ln_bwd_attnres_bwd_bf16 invalid gate/fp8 arguments");
    }
    const FusedLnArBwdArgs args{dy_ln,          d_res_in,
                                ln_gamma,       ln_mean,
                                ln_rstd,        d_ln_gamma_f32,
                                d_ln_beta_f32,  gate_dz,
                                w_gate,         heads,
                                sources,        query,
                                alpha,          rms_inv,
                                d_sources_bf16, d_query_f32,
                                rows,           width,
                                overwrite,      next_fp8_e5m2,
                                next_bgrad_f32, next_d_inv_scale,
                                next_d_amax_cur};
    const bool emit_next = has_fp8 || (next_bgrad_f32 != nullptr);
    bool aligned = ptr_aligned_2d(dy_ln, width) && ptr_aligned_2d(d_res_in, width) &&
        ptr_aligned16(ln_gamma) && ptr_aligned16(query) && ptr_aligned_fp8(next_fp8_e5m2, width) &&
        (!has_gate || (heads <= 8 && ptr_aligned16(w_gate)));
    for (int i = 0; i < num_sources; ++i) {
        aligned = aligned && ptr_aligned_2d(sources.ptr[i], width) &&
            ptr_aligned_2d(d_sources_bf16.ptr[i], width);
    }
    if (query_device_profile().is_g4 && width == 512 && aligned &&
        launch_ln_bwd_attnres_bwd_w512_g4(
            {dy_ln,          d_res_in,         ln_gamma,       ln_mean,   ln_rstd,
             d_ln_gamma_f32, d_ln_beta_f32,    gate_dz,        w_gate,    heads,
             sources,        num_sources,      query,          alpha,     rms_inv,
             d_sources_bf16, d_query_f32,      rows,           overwrite, next_fp8_e5m2,
             next_bgrad_f32, next_d_inv_scale, next_d_amax_cur},
            stream
        )) {
        return;
    }
    if ((width == 256 || width == 512) && aligned) {
        ensure_fused_bwd_carveout(stream);
        const unsigned int need = (static_cast<unsigned int>(rows) + 3U) / 4U;
        const unsigned int cap = query_device_profile().sm_grid(6U);
        const unsigned int blocks = (need < cap) ? need : cap;
        auto run = [&](auto w, auto ow, auto nx, auto n) {
            constexpr int kW = w.value ? 512 : 256;
            auto* fn = ln_bwd_attnres_bwd_bf16_w_kernel<kW, n.value, ow.value, nx.value>;
            launch_kernel_pdl_if<kW == 512>(blocks, 128U, 0U, stream, fn, args);
        };
        dispatch_bool(width == 512, [&](auto w) {
            dispatch_bool(overwrite, [&](auto ow) {
                dispatch_bool(emit_next, [&](auto nx) {
                    dispatch_sources(num_sources, [&](auto n) {
                        run(w, ow, nx, n);
                    });
                });
            });
        });
        return;
    }
    const unsigned int blocks = (static_cast<unsigned int>(rows) + 3U) / 4U;
    dispatch_sources(num_sources, [&](auto n_tag) {
        ln_bwd_attnres_bwd_bf16_generic_kernel<n_tag.value><<<blocks, 128U, 0U, stream>>>(args);
    });
    if (emit_next && d_sources_bf16.ptr[num_sources - 1] != nullptr) {
        launch_bf16_to_fp8_e5m2_bgrad(
            d_sources_bf16.ptr[num_sources - 1],
            next_fp8_e5m2,
            next_bgrad_f32,
            next_d_inv_scale,
            next_d_amax_cur,
            rows,
            width,
            stream
        );
    }
}

}  // namespace hydra3::kernels
