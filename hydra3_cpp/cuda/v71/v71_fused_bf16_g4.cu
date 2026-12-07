#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/g4_opt.cuh"

namespace hydra3::v71::kernels {

namespace {

using namespace detail;
using Bf16 = __nv_bfloat16;
using Sz = std::size_t;

constexpr int kFastRmsWidth = 512, kMaxRmsSmemWidth = 1024;
constexpr int kG4RmsThreads = 256, kG4RmsWarps = kG4RmsThreads / 32;
constexpr float kInvSqrt2 = 0.70710678118654752440F, kInvSqrt2Pi = 0.39894228040143267794F;

__host__ __device__ __forceinline__ bool is_al(const void* p, std::uintptr_t mask) noexcept {
    return (p == nullptr) || ((reinterpret_cast<std::uintptr_t>(p) & mask) == 0U);
}

__device__ __forceinline__ uint2* vec_bf16(Bf16* p) {
    return (p != nullptr && is_al(p, 7U)) ? reinterpret_cast<uint2*>(p) : nullptr;
}

__device__ __forceinline__ float4 load_bf16x4_u2(const uint2* p, Sz idx) {
    const uint2 raw = p[idx];
    const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ float4 load_bf16x4(const uint2* p, int idx, int lim) {
    return (idx < lim) ? load_bf16x4_u2(p, static_cast<Sz>(idx)) : f4_zero();
}

__device__ __forceinline__ void atomic_add_nz(float* dst, float val) {
    if (val != 0.0F) {
        atomicAdd(dst, val);
    }
}

__device__ __forceinline__ void atomic_add_f4_nz(float* dst, int base, float4 v) {
    atomic_add_nz(dst + base + 0, v.x);
    atomic_add_nz(dst + base + 1, v.y);
    atomic_add_nz(dst + base + 2, v.z);
    atomic_add_nz(dst + base + 3, v.w);
}

__device__ __forceinline__ void store_bf16x4_u2(uint2* dst, Sz i, float4 v) {
    const __nv_bfloat162 lo = __float22bfloat162_rn(make_float2(v.x, v.y));
    const __nv_bfloat162 hi = __float22bfloat162_rn(make_float2(v.z, v.w));
    dst[i] = {*reinterpret_cast<const unsigned*>(&lo), *reinterpret_cast<const unsigned*>(&hi)};
}

__device__ __forceinline__ void store_bf16x4(Bf16* b, uint2* v4, Sz i, float4 v) {
    if (v4 != nullptr) {
        store_bf16x4_u2(v4, i, v);
    } else if (b != nullptr) {
        const Sz s = i << 2U;
        b[s + 0U] = __float2bfloat16_rn(v.x);
        b[s + 1U] = __float2bfloat16_rn(v.y);
        b[s + 2U] = __float2bfloat16_rn(v.z);
        b[s + 3U] = __float2bfloat16_rn(v.w);
    }
}

__device__ __forceinline__ void store_pair(float* f32, Bf16* bf, Sz i, float v) {
    if (f32 != nullptr) {
        f32[i] = v;
    }
    if (bf != nullptr) {
        bf[i] = __float2bfloat16_rn(v);
    }
}

__device__ __forceinline__ void store_wsum(float* dst, float val, int lane) {
    val = warp_sum_f32(val);
    if (lane == 0) {
        *dst = val;
    }
}

__device__ __forceinline__ float f4_gx_dot(float4 d, float4 g, float4 x) {
    return fmaf(d.x * g.x, x.x, fmaf(d.y * g.y, x.y, fmaf(d.z * g.z, x.z, (d.w * g.w) * x.w)));
}

__device__ __forceinline__ void f4_acc_dg(float4& dg, float4 d, float4 x, float rs) {
    dg.x = fmaf(d.x * x.x, rs, dg.x);
    dg.y = fmaf(d.y * x.y, rs, dg.y);
    dg.z = fmaf(d.z * x.z, rs, dg.z);
    dg.w = fmaf(d.w * x.w, rs, dg.w);
}

__device__ __forceinline__ float rms_rstd(
    const float* x,
    const Bf16* xb,
    int n,
    int lane,
    float inv_n,
    float eps
) {
    float sq = 0.0F;
    for (int col = lane; col < n; col += 32) {
        const float xv = (xb != nullptr) ? __bfloat162float(xb[col]) : x[col];
        sq = fmaf(xv, xv, sq);
    }
    return rsqrtf(warp_sum_f32(sq) * inv_n + eps);
}

__device__ __forceinline__ float gelu_f(float x) {
    return x * (0.5F * (1.0F + erff(x * kInvSqrt2)));
}

__device__ __forceinline__ float gelu_b(float x, float dy) {
    const float cdf = 0.5F * (1.0F + erff(x * kInvSqrt2));
    const float pdf = kInvSqrt2Pi * expf(-0.5F * x * x);
    return dy * (cdf + x * pdf);
}

__device__ __forceinline__ float4 load_b4(const float* bias, bool has_bias, int col) {
    return (has_bias && bias != nullptr) ? reinterpret_cast<const float4*>(bias)[col] : f4_zero();
}

__host__ __device__ __forceinline__ bool gelu_is_fast4(
    const GeluErffConfig& cfg,
    const GeluBf16G4Views& v,
    bool is_bwd
) noexcept {
    const bool x_ok = (v.x_bf16_in != nullptr) ? is_al(v.x_bf16_in, 7U) : is_al(v.x_in, 15U);
    const bool ex_ok = is_bwd ? ((v.dy_bf16 != nullptr) ? is_al(v.dy_bf16, 7U) : is_al(v.dy, 15U))
                              : (is_al(v.pre_out, 15U) && is_al(v.pre_bf16_out, 7U));
    return ((cfg.width & 3) == 0) && x_ok && ex_ok && is_al(v.y_f32_out, 15U) && is_al(v.bias, 15U);
}

__global__ __launch_bounds__(kG4RmsThreads, 4) void v71_rmsnorm_fwd_bf16_g4_kernel(
    RmsNormConfig cfg,
    RmsNormBf16G4FwdViews v
) {
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.x) * kG4RmsWarps + warp;
    const int row_stride = static_cast<int>(gridDim.x) * kG4RmsWarps;
    const Sz width_sz = static_cast<Sz>(cfg.width);
    const float inv_w = 1.0F / static_cast<float>(cfg.width);
    const bool use_bf16_x = (v.x_bf16_in != nullptr);
    const bool x_ok = use_bf16_x ? is_al(v.x_bf16_in, 7U) : is_al(v.x_in, 15U);
    const bool fast4 = (cfg.width <= kFastRmsWidth) && ((cfg.width & 3) == 0) && x_ok &&
        is_al(v.y_f32_out, 15U) && is_al(v.gamma, 15U);

    if (fast4) {
        const int w4 = cfg.width >> 2;
        const auto* g4 = reinterpret_cast<const float4*>(v.gamma);
        for (int row = row0; row < cfg.rows; row += row_stride) {
            const Sz roff = static_cast<Sz>(row) * width_sz;
            const auto* x4 = use_bf16_x ? nullptr : reinterpret_cast<const float4*>(v.x_in + roff);
            const auto* xb4 =
                use_bf16_x ? reinterpret_cast<const uint2*>(v.x_bf16_in + roff) : nullptr;
            auto* y4 =
                (v.y_f32_out != nullptr) ? reinterpret_cast<float4*>(v.y_f32_out + roff) : nullptr;
            Bf16* yb = (v.y_bf16_out != nullptr) ? (v.y_bf16_out + roff) : nullptr;
            uint2* yb4 = vec_bf16(yb);
            float4 x[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                x[k] = use_bf16_x ? load_bf16x4(xb4, lane + k * 32, w4)
                                  : load_f4(x4, lane + k * 32, w4);
            }
            const float sq = dot4_f32(x[0], x[0]) + dot4_f32(x[1], x[1]) + dot4_f32(x[2], x[2]) +
                dot4_f32(x[3], x[3]);
            const float rs = rsqrtf(warp_sum_f32(sq) * inv_w + cfg.eps);
            if (lane == 0 && v.rstd_out != nullptr) {
                v.rstd_out[row] = rs;
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = lane + k * 32;
                if (i < w4) {
                    const float4 g = load_g4(g4, i, w4), xk = x[k];
                    const float4 y{
                        xk.x * rs * g.x,
                        xk.y * rs * g.y,
                        xk.z * rs * g.z,
                        xk.w * rs * g.w
                    };
                    if (y4 != nullptr) {
                        y4[i] = y;
                    }
                    store_bf16x4(yb, yb4, static_cast<Sz>(i), y);
                }
            }
        }
        return;
    }

    for (int row = row0; row < cfg.rows; row += row_stride) {
        const Sz roff = static_cast<Sz>(row) * width_sz;
        const float* xr = use_bf16_x ? nullptr : (v.x_in + roff);
        const Bf16* xbr = use_bf16_x ? (v.x_bf16_in + roff) : nullptr;
        float* yr = (v.y_f32_out != nullptr) ? (v.y_f32_out + roff) : nullptr;
        Bf16* ybr = (v.y_bf16_out != nullptr) ? (v.y_bf16_out + roff) : nullptr;
        const float rs = rms_rstd(xr, xbr, cfg.width, lane, inv_w, cfg.eps);
        if (lane == 0 && v.rstd_out != nullptr) {
            v.rstd_out[row] = rs;
        }
        for (int col = lane; col < cfg.width; col += 32) {
            const float xv = use_bf16_x ? __bfloat162float(xbr[col]) : xr[col];
            const float yv = xv * rs * ((v.gamma != nullptr) ? v.gamma[col] : 1.0F);
            store_pair(yr, ybr, static_cast<Sz>(col), yv);
        }
    }
}

__global__ __launch_bounds__(kG4RmsThreads, 2) void v71_rmsnorm_bwd_bf16_g4_kernel(
    RmsNormConfig cfg,
    RmsNormBf16G4BwdViews v
) {
    __shared__ float s_dg[kMaxRmsSmemWidth];
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.x) * kG4RmsWarps + warp;
    const int row_stride = static_cast<int>(gridDim.x) * kG4RmsWarps;
    const bool do_dg = (v.dgamma != nullptr);
    const int smem_w = (cfg.width < kMaxRmsSmemWidth) ? cfg.width : kMaxRmsSmemWidth;
    const bool fast4 = (cfg.width <= kFastRmsWidth) && ((cfg.width & 3) == 0) &&
        is_aligned16(v.x_in) && is_aligned16(v.dy) && is_aligned16(v.dx_f32) &&
        is_aligned16(v.gamma);

    if (do_dg) {
        for (int c = tid; c < smem_w; c += kG4RmsThreads) {
            s_dg[c] = 0.0F;
        }
        __syncthreads();
    }

    const Sz width_sz = static_cast<Sz>(cfg.width);
    const float inv_w = 1.0F / static_cast<float>(cfg.width);
    const bool wd = (v.dot_dx_x_out != nullptr);
    const bool emit_dx = (v.dx_f32 != nullptr) || (v.dx_bf16 != nullptr) || wd;

    if (fast4) {
        const int w4 = cfg.width >> 2;
        const auto* g4 = reinterpret_cast<const float4*>(v.gamma);
        float4 g[4], dg[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            g[k] = load_g4(g4, lane + k * 32, w4);
            dg[k] = f4_zero();
        }
        for (int row = row0; row < cfg.rows; row += row_stride) {
            const Sz roff = static_cast<Sz>(row) * width_sz;
            const auto* x4 = reinterpret_cast<const float4*>(v.x_in + roff);
            const auto* dy4 = reinterpret_cast<const float4*>(v.dy + roff);
            float4 x[4], d[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                x[k] = load_f4(x4, lane + k * 32, w4);
                d[k] = load_f4(dy4, lane + k * 32, w4);
            }
            const float sq = dot4_f32(x[0], x[0]) + dot4_f32(x[1], x[1]) + dot4_f32(x[2], x[2]) +
                dot4_f32(x[3], x[3]);
            const float rs =
                (v.rstd != nullptr) ? v.rstd[row] : rsqrtf(warp_sum_f32(sq) * inv_w + cfg.eps);
            const float gx = f4_gx_dot(d[0], g[0], x[0]) + f4_gx_dot(d[1], g[1], x[1]) +
                f4_gx_dot(d[2], g[2], x[2]) + f4_gx_dot(d[3], g[3], x[3]);
            const float c = (warp_sum_f32(gx) * inv_w) * rs * rs;
            if (do_dg) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    f4_acc_dg(dg[k], d[k], x[k], rs);
                }
            }
            if (emit_dx) {
                auto* dx4 =
                    (v.dx_f32 != nullptr) ? reinterpret_cast<float4*>(v.dx_f32 + roff) : nullptr;
                Bf16* dxb = (v.dx_bf16 != nullptr) ? (v.dx_bf16 + roff) : nullptr;
                uint2* dxb4 = vec_bf16(dxb);
                float dxx = 0.0F;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int i = lane + k * 32;
                    if (i < w4) {
                        const float4 dk = d[k], gk = g[k], xk = x[k];
                        const float4 dv{
                            rs * (dk.x * gk.x - xk.x * c),
                            rs * (dk.y * gk.y - xk.y * c),
                            rs * (dk.z * gk.z - xk.z * c),
                            rs * (dk.w * gk.w - xk.w * c)
                        };
                        float4 ov = dv;
                        if (dx4 != nullptr) {
                            ov = cfg.accumulate_dx ? f4_add(dx4[i], dv) : dv;
                            dx4[i] = ov;
                        }
                        store_bf16x4(dxb, dxb4, static_cast<Sz>(i), ov);
                        if (wd) {
                            dxx += dot4_f32(dv, xk);
                        }
                    }
                }
                if (wd) {
                    store_wsum(v.dot_dx_x_out + row, dxx, lane);
                }
            }
        }
        if (do_dg) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                flush_f4_smem(s_dg, lane + k * 32, w4, dg[k]);
            }
        }
    } else {
        for (int row = row0; row < cfg.rows; row += row_stride) {
            const Sz roff = static_cast<Sz>(row) * width_sz;
            const float *xr = v.x_in + roff, *dyr = v.dy + roff;
            const float rs = (v.rstd != nullptr)
                ? v.rstd[row]
                : rms_rstd(xr, nullptr, cfg.width, lane, inv_w, cfg.eps);
            float dot_gx = 0.0F;
            for (int col = lane; col < cfg.width; col += 32) {
                const float xv = xr[col], dyv = dyr[col];
                const float gv = (v.gamma != nullptr) ? v.gamma[col] : 1.0F;
                dot_gx = fmaf(dyv * gv, xv, dot_gx);
                if (do_dg) {
                    atomicAdd(
                        (col < kMaxRmsSmemWidth) ? &s_dg[col] : (v.dgamma + col),
                        dyv * xv * rs
                    );
                }
            }
            const float c = (warp_sum_f32(dot_gx) * inv_w) * rs * rs;
            if (!emit_dx) {
                continue;
            }
            float* dxr = (v.dx_f32 != nullptr) ? (v.dx_f32 + roff) : nullptr;
            Bf16* dxbr = (v.dx_bf16 != nullptr) ? (v.dx_bf16 + roff) : nullptr;
            float dxx = 0.0F;
            for (int col = lane; col < cfg.width; col += 32) {
                const float gv = (v.gamma != nullptr) ? v.gamma[col] : 1.0F, xv = xr[col];
                const float dxv = rs * (dyr[col] * gv - xv * c);
                const float fv = (dxr != nullptr && cfg.accumulate_dx) ? (dxr[col] + dxv) : dxv;
                store_pair(dxr, dxbr, static_cast<Sz>(col), fv);
                if (wd) {
                    dxx = fmaf(dxv, xv, dxx);
                }
            }
            if (wd) {
                store_wsum(v.dot_dx_x_out + row, dxx, lane);
            }
        }
    }

    if (do_dg) {
        __syncthreads();
        for (int c = tid; c < smem_w; c += kG4RmsThreads) {
            atomic_add_nz(v.dgamma + c, s_dg[c]);
        }
    }
}

template <bool kBwd>
__device__ __forceinline__ void gelu_erff_bf16_g4_impl(
    GeluErffConfig cfg,
    GeluBf16G4Views v,
    [[maybe_unused]] float4* s_db
) {
    const int col = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int row0 = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    const int row_stride = static_cast<int>(gridDim.y * blockDim.y);
    const bool use_bf16_x = (v.x_bf16_in != nullptr);

    if (gelu_is_fast4(cfg, v, kBwd)) {
        const int w4 = cfg.width >> 2;
        const bool active = (col < w4);
        [[maybe_unused]] float4 db = f4_zero();
        if (active) {
            const float4 bv = load_b4(v.bias, cfg.has_bias, col);
            const auto w4_sz = static_cast<Sz>(w4), col4 = static_cast<Sz>(col);
            const auto* x4 = use_bf16_x ? nullptr : reinterpret_cast<const float4*>(v.x_in);
            const auto* xb4 = use_bf16_x ? reinterpret_cast<const uint2*>(v.x_bf16_in) : nullptr;
            auto* o4 = reinterpret_cast<float4*>(v.y_f32_out);
            uint2* yb4 = vec_bf16(v.y_bf16_out);
            for (int row = row0; row < cfg.rows; row += row_stride) {
                const Sz idx = static_cast<Sz>(row) * w4_sz + col4;
                const float4 x = f4_add(use_bf16_x ? load_bf16x4_u2(xb4, idx) : x4[idx], bv);
                if constexpr (!kBwd) {
                    if (v.pre_out != nullptr) {
                        reinterpret_cast<float4*>(v.pre_out)[idx] = x;
                    }
                    if (v.pre_bf16_out != nullptr) {
                        store_bf16x4_u2(reinterpret_cast<uint2*>(v.pre_bf16_out), idx, x);
                    }
                    const float4 y{gelu_f(x.x), gelu_f(x.y), gelu_f(x.z), gelu_f(x.w)};
                    if (o4 != nullptr) {
                        o4[idx] = y;
                    }
                    store_bf16x4(v.y_bf16_out, yb4, idx, y);
                } else {
                    const float4 dy = (v.dy_bf16 != nullptr)
                        ? load_bf16x4_u2(reinterpret_cast<const uint2*>(v.dy_bf16), idx)
                        : reinterpret_cast<const float4*>(v.dy)[idx];
                    const float4 dx{
                        gelu_b(x.x, dy.x),
                        gelu_b(x.y, dy.y),
                        gelu_b(x.z, dy.z),
                        gelu_b(x.w, dy.w)
                    };
                    if (o4 != nullptr) {
                        o4[idx] = dx;
                    }
                    store_bf16x4(v.y_bf16_out, yb4, idx, dx);
                    db = f4_add(db, dx);
                }
            }
        }
        if constexpr (kBwd) {
            if (v.dbias != nullptr) {
                if (blockDim.y > 1U) {
                    const unsigned int lx = threadIdx.x, ly = threadIdx.y, bx = blockDim.x;
                    s_db[ly * bx + lx] = db;
                    __syncthreads();
                    if (ly == 0U && active) {
                        for (unsigned int y = 1U; y < blockDim.y; ++y) {
                            db = f4_add(db, s_db[y * bx + lx]);
                        }
                        atomic_add_f4_nz(v.dbias, col << 2, db);
                    }
                } else if (active) {
                    atomic_add_f4_nz(v.dbias, col << 2, db);
                }
            }
        }
        return;
    }

    const bool active = (col < cfg.width);
    [[maybe_unused]] float db_acc = 0.0F;
    if (active) {
        const float b_val = (cfg.has_bias && v.bias != nullptr) ? v.bias[col] : 0.0F;
        const auto w_sz = static_cast<Sz>(cfg.width), col_sz = static_cast<Sz>(col);
        for (int row = row0; row < cfg.rows; row += row_stride) {
            const Sz idx = static_cast<Sz>(row) * w_sz + col_sz;
            const float x = (use_bf16_x ? __bfloat162float(v.x_bf16_in[idx]) : v.x_in[idx]) + b_val;
            if constexpr (!kBwd) {
                store_pair(v.pre_out, v.pre_bf16_out, idx, x);
                store_pair(v.y_f32_out, v.y_bf16_out, idx, gelu_f(x));
            } else {
                const float dyv =
                    (v.dy_bf16 != nullptr) ? __bfloat162float(v.dy_bf16[idx]) : v.dy[idx];
                const float dx = gelu_b(x, dyv);
                store_pair(v.y_f32_out, v.y_bf16_out, idx, dx);
                db_acc += dx;
            }
        }
    }
    if constexpr (kBwd) {
        if (v.dbias != nullptr) {
            if (blockDim.y > 1U) {
                const unsigned int lx = threadIdx.x, ly = threadIdx.y, bx = blockDim.x;
                s_db[ly * bx + lx].x = db_acc;
                __syncthreads();
                if (ly == 0U && active) {
                    for (unsigned int y = 1U; y < blockDim.y; ++y) {
                        db_acc += s_db[y * bx + lx].x;
                    }
                    atomic_add_nz(v.dbias + col, db_acc);
                }
            } else if (active) {
                atomic_add_nz(v.dbias + col, db_acc);
            }
        }
    }
}

__global__ __launch_bounds__(256, 4) void v71_gelu_erff_fwd_bf16_g4_kernel(
    GeluErffConfig cfg,
    GeluBf16G4Views v
) {
    gelu_erff_bf16_g4_impl<false>(cfg, v, nullptr);
}

__global__ __launch_bounds__(256, 4) void v71_gelu_erff_bwd_bf16_g4_kernel(
    GeluErffConfig cfg,
    GeluBf16G4Views v
) {
    __shared__ float4 s_db[256];
    gelu_erff_bf16_g4_impl<true>(cfg, v, s_db);
}

[[nodiscard]] unsigned int rms_g4_blocks(int rows, int min_cap) noexcept {
    const int rb = (rows + kG4RmsWarps - 1) / kG4RmsWarps;
    return static_cast<unsigned int>(std::min(rb, std::max(min_cap, query_cur_sm_count() * 4)));
}

struct GeluLaunchDims {
    dim3 grid;
    dim3 block;
};

[[nodiscard]] GeluLaunchDims make_gelu_dims(
    const GeluErffConfig& cfg,
    const GeluBf16G4Views& v,
    bool is_bwd
) noexcept {
    const int x_elems = gelu_is_fast4(cfg, v, is_bwd) ? (cfg.width >> 2) : cfg.width;
    const int max_ctas = std::max(256, query_cur_sm_count() * 4);
    dim3 block(256U, 1U, 1U);
    if (x_elems <= 32) {
        block = dim3(32U, 8U, 1U);
    } else if (x_elems <= 64) {
        block = dim3(64U, 4U, 1U);
    } else if (x_elems <= 128) {
        block = dim3(128U, 2U, 1U);
    } else if ((x_elems % 256) != 0 && (x_elems % 32) == 0) {
        block = ((x_elems % 64) == 0) ? dim3(64U, 4U, 1U) : dim3(32U, 8U, 1U);
    }
    const unsigned int gx = (static_cast<unsigned int>(x_elems) + block.x - 1U) / block.x;
    const unsigned int rb = (static_cast<unsigned int>(cfg.rows) + block.y - 1U) / block.y;
    const unsigned int max_gy = std::max(1U, static_cast<unsigned int>(max_ctas) / gx);
    return {dim3(gx, std::min(rb, max_gy)), block};
}

void check_g4_arg(bool ok, const char* msg) {
    if (!ok) {
        throw std::invalid_argument(msg);
    }
}

}  // namespace

void launch_v71_rmsnorm_fwd_bf16_g4(
    const RmsNormConfig& cfg,
    const RmsNormBf16G4FwdViews& v,
    cudaStream_t s
) {
    if (cfg.rows <= 0) {
        return;
    }
    check_g4_arg(
        cfg.width > 0 && (v.x_in != nullptr || v.x_bf16_in != nullptr) &&
            (v.y_f32_out != nullptr || v.y_bf16_out != nullptr),
        "rmsnorm_fwd_g4"
    );
    v71_rmsnorm_fwd_bf16_g4_kernel<<<rms_g4_blocks(cfg.rows, 1), kG4RmsThreads, 0U, s>>>(cfg, v);
}

void launch_v71_rmsnorm_bwd_bf16_g4(
    const RmsNormConfig& cfg,
    const RmsNormBf16G4BwdViews& v,
    cudaStream_t s
) {
    if (cfg.rows <= 0) {
        return;
    }
    check_g4_arg(cfg.width > 0 && v.x_in != nullptr && v.dy != nullptr, "rmsnorm_bwd_g4");
    v71_rmsnorm_bwd_bf16_g4_kernel<<<rms_g4_blocks(cfg.rows, 256), kG4RmsThreads, 0U, s>>>(cfg, v);
}

void launch_v71_gelu_erff_fwd_bf16_g4(
    const GeluErffConfig& cfg,
    const GeluBf16G4Views& v,
    cudaStream_t s
) {
    if (cfg.rows <= 0) {
        return;
    }
    check_g4_arg(
        cfg.width > 0 && (v.x_in != nullptr || v.x_bf16_in != nullptr) &&
            (v.y_f32_out != nullptr || v.y_bf16_out != nullptr),
        "gelu_fwd_g4"
    );
    const auto d = make_gelu_dims(cfg, v, false);
    v71_gelu_erff_fwd_bf16_g4_kernel<<<d.grid, d.block, 0U, s>>>(cfg, v);
}

void launch_v71_gelu_erff_bwd_bf16_g4(
    const GeluErffConfig& cfg,
    const GeluBf16G4Views& v,
    cudaStream_t s
) {
    if (cfg.rows <= 0) {
        return;
    }
    check_g4_arg(
        cfg.width > 0 && (v.x_in != nullptr || v.x_bf16_in != nullptr) &&
            (v.dy != nullptr || v.dy_bf16 != nullptr),
        "gelu_bwd_g4"
    );
    const auto d = make_gelu_dims(cfg, v, true);
    v71_gelu_erff_bwd_bf16_g4_kernel<<<d.grid, d.block, 0U, s>>>(cfg, v);
}

}  // namespace hydra3::v71::kernels
