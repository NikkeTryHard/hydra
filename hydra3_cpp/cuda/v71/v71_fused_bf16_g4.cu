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

constexpr int kFastRmsWidth = 512;
constexpr int kMaxRmsSmemWidth = 1024;
constexpr int kG4RmsThreads = 256;
constexpr int kG4RmsWarps = kG4RmsThreads / 32;
constexpr float kInvSqrt2 = 0.70710678118654752440F;
constexpr float kInvSqrt2Pi = 0.39894228040143267794F;

__device__ __forceinline__ uint2* vec_bf16(__nv_bfloat16* p) {
    return (p != nullptr && ((reinterpret_cast<std::uintptr_t>(p) & 7U) == 0U))
        ? reinterpret_cast<uint2*>(p)
        : nullptr;
}

__device__ __forceinline__ void atomic_add_nz(float* dst, float val) {
    if (val != 0.0F) {
        atomicAdd(dst, val);
    }
}

__device__ __forceinline__ void store_bf16x4(__nv_bfloat16* b, uint2* v4, std::size_t i, float4 v) {
    if (v4 != nullptr) {
        const __nv_bfloat162 lo = __float22bfloat162_rn(make_float2(v.x, v.y));
        const __nv_bfloat162 hi = __float22bfloat162_rn(make_float2(v.z, v.w));
        v4[i] = make_uint2(
            *reinterpret_cast<const unsigned int*>(&lo),
            *reinterpret_cast<const unsigned int*>(&hi)
        );
    } else if (b != nullptr) {
        const std::size_t s = i << 2U;
        b[s + 0U] = __float2bfloat16_rn(v.x);
        b[s + 1U] = __float2bfloat16_rn(v.y);
        b[s + 2U] = __float2bfloat16_rn(v.z);
        b[s + 3U] = __float2bfloat16_rn(v.w);
    }
}

__device__ __forceinline__ void store_pair(float* f32, __nv_bfloat16* bf, std::size_t i, float v) {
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

__device__ __forceinline__ float rms_rstd(const float* x, int n, int lane, float inv_n, float eps) {
    float sq = 0.0F;
    for (int col = lane; col < n; col += 32) {
        const float xv = x[col];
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

__global__ __launch_bounds__(kG4RmsThreads, 4) void v71_rmsnorm_fwd_bf16_g4_kernel(
    RmsNormConfig cfg,
    RmsNormBf16G4FwdViews v
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row0 = static_cast<int>(blockIdx.x) * kG4RmsWarps + warp;
    const int row_stride = static_cast<int>(gridDim.x) * kG4RmsWarps;
    const std::size_t width_sz = static_cast<std::size_t>(cfg.width);
    const float inv_w = 1.0F / static_cast<float>(cfg.width);
    const bool fast4 = (cfg.width <= kFastRmsWidth) && ((cfg.width & 3) == 0) &&
        is_aligned16(v.x_in) && is_aligned16(v.y_f32_out) && is_aligned16(v.gamma);

    if (fast4) {
        const int w4 = cfg.width >> 2;
        const auto* g4 = reinterpret_cast<const float4*>(v.gamma);
        for (int row = row0; row < cfg.rows; row += row_stride) {
            const std::size_t roff = static_cast<std::size_t>(row) * width_sz;
            const auto* x4 = reinterpret_cast<const float4*>(v.x_in + roff);
            auto* y4 =
                (v.y_f32_out != nullptr) ? reinterpret_cast<float4*>(v.y_f32_out + roff) : nullptr;
            __nv_bfloat16* yb = (v.y_bf16_out != nullptr) ? (v.y_bf16_out + roff) : nullptr;
            uint2* yb4 = vec_bf16(yb);
            float4 x[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                x[k] = load_f4(x4, lane + k * 32, w4);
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
                    const float4 g = load_g4(g4, i, w4);
                    const float4 xk = x[k];
                    const float4 y{
                        xk.x * rs * g.x,
                        xk.y * rs * g.y,
                        xk.z * rs * g.z,
                        xk.w * rs * g.w
                    };
                    if (y4 != nullptr) {
                        y4[i] = y;
                    }
                    store_bf16x4(yb, yb4, static_cast<std::size_t>(i), y);
                }
            }
        }
        return;
    }

    for (int row = row0; row < cfg.rows; row += row_stride) {
        const std::size_t roff = static_cast<std::size_t>(row) * width_sz;
        const float* xr = v.x_in + roff;
        float* yr = (v.y_f32_out != nullptr) ? (v.y_f32_out + roff) : nullptr;
        __nv_bfloat16* ybr = (v.y_bf16_out != nullptr) ? (v.y_bf16_out + roff) : nullptr;
        const float rs = rms_rstd(xr, cfg.width, lane, inv_w, cfg.eps);
        if (lane == 0 && v.rstd_out != nullptr) {
            v.rstd_out[row] = rs;
        }
        for (int col = lane; col < cfg.width; col += 32) {
            const float yv = xr[col] * rs * ((v.gamma != nullptr) ? v.gamma[col] : 1.0F);
            store_pair(yr, ybr, static_cast<std::size_t>(col), yv);
        }
    }
}

__global__ __launch_bounds__(kG4RmsThreads, 2) void v71_rmsnorm_bwd_bf16_g4_kernel(
    RmsNormConfig cfg,
    RmsNormBf16G4BwdViews v
) {
    __shared__ float s_dg[kMaxRmsSmemWidth];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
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

    const std::size_t width_sz = static_cast<std::size_t>(cfg.width);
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
            const std::size_t roff = static_cast<std::size_t>(row) * width_sz;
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
                __nv_bfloat16* dxb = (v.dx_bf16 != nullptr) ? (v.dx_bf16 + roff) : nullptr;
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
                        store_bf16x4(dxb, dxb4, static_cast<std::size_t>(i), ov);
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
            const std::size_t roff = static_cast<std::size_t>(row) * width_sz;
            const float* xr = v.x_in + roff;
            const float* dyr = v.dy + roff;
            const float rs =
                (v.rstd != nullptr) ? v.rstd[row] : rms_rstd(xr, cfg.width, lane, inv_w, cfg.eps);
            float dot_gx = 0.0F;
            for (int col = lane; col < cfg.width; col += 32) {
                const float xv = xr[col];
                const float dyv = dyr[col];
                const float gv = (v.gamma != nullptr) ? v.gamma[col] : 1.0F;
                dot_gx = fmaf(dyv * gv, xv, dot_gx);
                if (do_dg) {
                    float* slot = (col < kMaxRmsSmemWidth) ? &s_dg[col] : (v.dgamma + col);
                    atomicAdd(slot, dyv * xv * rs);
                }
            }
            const float c = (warp_sum_f32(dot_gx) * inv_w) * rs * rs;
            if (!emit_dx) {
                continue;
            }
            float* dxr = (v.dx_f32 != nullptr) ? (v.dx_f32 + roff) : nullptr;
            __nv_bfloat16* dxbr = (v.dx_bf16 != nullptr) ? (v.dx_bf16 + roff) : nullptr;
            float dxx = 0.0F;
            for (int col = lane; col < cfg.width; col += 32) {
                const float gv = (v.gamma != nullptr) ? v.gamma[col] : 1.0F;
                const float xv = xr[col];
                const float dxv = rs * (dyr[col] * gv - xv * c);
                const float fv = (dxr != nullptr && cfg.accumulate_dx) ? (dxr[col] + dxv) : dxv;
                store_pair(dxr, dxbr, static_cast<std::size_t>(col), fv);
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
__device__ __forceinline__ void gelu_erff_bf16_g4_impl(GeluErffConfig cfg, GeluBf16G4Views v) {
    const int col = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int row0 = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    const int row_stride = static_cast<int>(gridDim.y * blockDim.y);
    const void* extra = kBwd ? static_cast<const void*>(v.dy) : static_cast<const void*>(v.pre_out);
    const bool fast4 = ((cfg.width & 3) == 0) && is_aligned16(v.x_in) &&
        is_aligned16(v.y_f32_out) && is_aligned16(v.bias) && is_aligned16(extra);

    if (fast4) {
        const int w4 = cfg.width >> 2;
        if (col >= w4) {
            return;
        }
        const float4 bv = load_b4(v.bias, cfg.has_bias, col);
        const auto w4_sz = static_cast<std::size_t>(w4);
        const auto col4 = static_cast<std::size_t>(col);
        const auto* x4 = reinterpret_cast<const float4*>(v.x_in);
        auto* o4 = reinterpret_cast<float4*>(v.y_f32_out);
        uint2* yb4 = vec_bf16(v.y_bf16_out);
        float4 db = f4_zero();
        for (int row = row0; row < cfg.rows; row += row_stride) {
            const std::size_t idx = static_cast<std::size_t>(row) * w4_sz + col4;
            const float4 x = f4_add(x4[idx], bv);
            if constexpr (!kBwd) {
                if (v.pre_out != nullptr) {
                    reinterpret_cast<float4*>(v.pre_out)[idx] = x;
                }
                const float4 y{gelu_f(x.x), gelu_f(x.y), gelu_f(x.z), gelu_f(x.w)};
                if (o4 != nullptr) {
                    o4[idx] = y;
                }
                store_bf16x4(v.y_bf16_out, yb4, idx, y);
            } else {
                const float4 dy = reinterpret_cast<const float4*>(v.dy)[idx];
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
        if constexpr (kBwd) {
            if (v.dbias != nullptr) {
                const int base = col << 2;
                atomic_add_nz(v.dbias + base + 0, db.x);
                atomic_add_nz(v.dbias + base + 1, db.y);
                atomic_add_nz(v.dbias + base + 2, db.z);
                atomic_add_nz(v.dbias + base + 3, db.w);
            }
        }
        return;
    }

    if (col >= cfg.width) {
        return;
    }
    const float b_val = (cfg.has_bias && v.bias != nullptr) ? v.bias[col] : 0.0F;
    const auto w_sz = static_cast<std::size_t>(cfg.width);
    const auto col_sz = static_cast<std::size_t>(col);
    float db_acc = 0.0F;
    for (int row = row0; row < cfg.rows; row += row_stride) {
        const std::size_t idx = static_cast<std::size_t>(row) * w_sz + col_sz;
        const float x = v.x_in[idx] + b_val;
        if constexpr (!kBwd) {
            if (v.pre_out != nullptr) {
                v.pre_out[idx] = x;
            }
            store_pair(v.y_f32_out, v.y_bf16_out, idx, gelu_f(x));
        } else {
            const float dx = gelu_b(x, v.dy[idx]);
            store_pair(v.y_f32_out, v.y_bf16_out, idx, dx);
            db_acc += dx;
        }
    }
    if constexpr (kBwd) {
        if (v.dbias != nullptr) {
            atomic_add_nz(v.dbias + col, db_acc);
        }
    }
}

__global__ __launch_bounds__(256, 4) void v71_gelu_erff_fwd_bf16_g4_kernel(
    GeluErffConfig cfg,
    GeluBf16G4Views v
) {
    gelu_erff_bf16_g4_impl<false>(cfg, v);
}

__global__ __launch_bounds__(256, 4) void v71_gelu_erff_bwd_bf16_g4_kernel(
    GeluErffConfig cfg,
    GeluBf16G4Views v
) {
    gelu_erff_bf16_g4_impl<true>(cfg, v);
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
    const void* p0,
    const void* p1,
    const void* p2,
    const void* p3,
    int max_ctas
) noexcept {
    auto al16 = [](const void* p) {
        return (p == nullptr) || ((reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U);
    };
    const bool f4 = ((cfg.width & 3) == 0) && al16(p0) && al16(p1) && al16(p2) && al16(p3);
    const int x_elems = f4 ? (cfg.width >> 2) : cfg.width;
    const dim3 block = (x_elems <= 32)
        ? dim3(32U, 8U, 1U)
        : ((x_elems <= 64) ? dim3(64U, 4U, 1U)
                           : ((x_elems <= 128) ? dim3(128U, 2U, 1U) : dim3(256U, 1U, 1U)));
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
        cfg.width > 0 && v.x_in != nullptr && (v.y_f32_out != nullptr || v.y_bf16_out != nullptr),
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
        cfg.width > 0 && v.x_in != nullptr && (v.y_f32_out != nullptr || v.y_bf16_out != nullptr),
        "gelu_fwd_g4"
    );
    const int cap = std::max(256, query_cur_sm_count() * 4);
    const auto d = make_gelu_dims(cfg, v.x_in, v.y_f32_out, v.pre_out, v.bias, cap);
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
    check_g4_arg(cfg.width > 0 && v.x_in != nullptr && v.dy != nullptr, "gelu_bwd_g4");
    const int sm = query_cur_sm_count();
    const int cap = (v.dbias != nullptr) ? std::max(128, sm * 2) : std::max(256, sm * 4);
    const auto d = make_gelu_dims(cfg, v.x_in, v.dy, v.y_f32_out, v.bias, cap);
    v71_gelu_erff_bwd_bf16_g4_kernel<<<d.grid, d.block, 0U, s>>>(cfg, v);
}

}  // namespace hydra3::v71::kernels
