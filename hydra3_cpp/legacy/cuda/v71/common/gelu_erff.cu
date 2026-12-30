#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/kernels.cuh"

namespace hydra3::v71::kernels {

namespace {

using detail::is_aligned16;
using detail::query_cur_sm_count;

constexpr float kInvSqrt2 = 0.70710678118654752440F;
constexpr float kInvSqrt2Pi = 0.39894228040143267794F;

__device__ __forceinline__ float exact_gelu_fwd(float x) {
    return x * (0.5F * (1.0F + erff(x * kInvSqrt2)));
}

__device__ __forceinline__ float exact_gelu_bwd(float x, float dy) {
    const float cdf = 0.5F * (1.0F + erff(x * kInvSqrt2));
    const float pdf = kInvSqrt2Pi * expf(-0.5F * x * x);
    return dy * (cdf + x * pdf);
}

__global__ __launch_bounds__(256, 4) void v71_gelu_erff_fwd_kernel(
    GeluErffConfig cfg,
    GeluErffViews v
) {
    const int tid_x = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const bool fast4 = ((cfg.width & 3) == 0) && is_aligned16(v.x_in) && is_aligned16(v.y_out) &&
        is_aligned16(v.pre_out) && is_aligned16(v.bias);
    const int row_stride = static_cast<int>(gridDim.y);

    if (fast4) {
        const int w4 = cfg.width >> 2;
        if (tid_x >= w4) {
            return;
        }
        const float4 bv = (cfg.has_bias && v.bias != nullptr)
            ? reinterpret_cast<const float4*>(v.bias)[tid_x]
            : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        const std::size_t w4_sz = static_cast<std::size_t>(w4);
        const std::size_t col4 = static_cast<std::size_t>(tid_x);
        const auto* x4 = reinterpret_cast<const float4*>(v.x_in);
        auto* y4 = reinterpret_cast<float4*>(v.y_out);
        auto* p4 = reinterpret_cast<float4*>(v.pre_out);
        for (int row = static_cast<int>(blockIdx.y); row < cfg.rows; row += row_stride) {
            const std::size_t idx = static_cast<std::size_t>(row) * w4_sz + col4;
            const float4 xi = x4[idx];
            const float4 x = make_float4(xi.x + bv.x, xi.y + bv.y, xi.z + bv.z, xi.w + bv.w);
            if (p4 != nullptr) {
                p4[idx] = x;
            }
            y4[idx] = make_float4(
                exact_gelu_fwd(x.x),
                exact_gelu_fwd(x.y),
                exact_gelu_fwd(x.z),
                exact_gelu_fwd(x.w)
            );
        }
        return;
    }

    if (tid_x >= cfg.width) {
        return;
    }
    const float b_val = (cfg.has_bias && v.bias != nullptr) ? v.bias[tid_x] : 0.0F;
    const std::size_t width_sz = static_cast<std::size_t>(cfg.width);
    const std::size_t col_sz = static_cast<std::size_t>(tid_x);
    for (int row = static_cast<int>(blockIdx.y); row < cfg.rows; row += row_stride) {
        const std::size_t idx = static_cast<std::size_t>(row) * width_sz + col_sz;
        const float x = v.x_in[idx] + b_val;
        if (v.pre_out != nullptr) {
            v.pre_out[idx] = x;
        }
        v.y_out[idx] = exact_gelu_fwd(x);
    }
}

__global__ __launch_bounds__(256, 4) void v71_gelu_erff_bwd_kernel(
    GeluErffConfig cfg,
    GeluErffViews v
) {
    const int tid_x = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const bool fast4 = ((cfg.width & 3) == 0) && is_aligned16(v.x_in) && is_aligned16(v.dy) &&
        is_aligned16(v.y_out) && is_aligned16(v.bias);
    const int row_stride = static_cast<int>(gridDim.y);

    if (fast4) {
        const int w4 = cfg.width >> 2;
        if (tid_x >= w4) {
            return;
        }
        const float4 bv = (cfg.has_bias && v.bias != nullptr)
            ? reinterpret_cast<const float4*>(v.bias)[tid_x]
            : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        const std::size_t w4_sz = static_cast<std::size_t>(w4);
        const std::size_t col4 = static_cast<std::size_t>(tid_x);
        const auto* x4 = reinterpret_cast<const float4*>(v.x_in);
        const auto* d4 = reinterpret_cast<const float4*>(v.dy);
        auto* o4 = reinterpret_cast<float4*>(v.y_out);
        float4 db = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        for (int row = static_cast<int>(blockIdx.y); row < cfg.rows; row += row_stride) {
            const std::size_t idx = static_cast<std::size_t>(row) * w4_sz + col4;
            const float4 xi = x4[idx];
            const float4 dy = d4[idx];
            const float4 dx = make_float4(
                exact_gelu_bwd(xi.x + bv.x, dy.x),
                exact_gelu_bwd(xi.y + bv.y, dy.y),
                exact_gelu_bwd(xi.z + bv.z, dy.z),
                exact_gelu_bwd(xi.w + bv.w, dy.w)
            );
            if (o4 != nullptr) {
                o4[idx] = dx;
            }
            db.x += dx.x;
            db.y += dx.y;
            db.z += dx.z;
            db.w += dx.w;
        }
        if (v.dbias != nullptr) {
            const int base = tid_x << 2;
            if (db.x != 0.0F) {
                atomicAdd(v.dbias + base + 0, db.x);
            }
            if (db.y != 0.0F) {
                atomicAdd(v.dbias + base + 1, db.y);
            }
            if (db.z != 0.0F) {
                atomicAdd(v.dbias + base + 2, db.z);
            }
            if (db.w != 0.0F) {
                atomicAdd(v.dbias + base + 3, db.w);
            }
        }
        return;
    }

    if (tid_x >= cfg.width) {
        return;
    }
    const float b_val = (cfg.has_bias && v.bias != nullptr) ? v.bias[tid_x] : 0.0F;
    const std::size_t width_sz = static_cast<std::size_t>(cfg.width);
    const std::size_t col_sz = static_cast<std::size_t>(tid_x);
    float db_acc = 0.0F;
    for (int row = static_cast<int>(blockIdx.y); row < cfg.rows; row += row_stride) {
        const std::size_t idx = static_cast<std::size_t>(row) * width_sz + col_sz;
        const float dx = exact_gelu_bwd(v.x_in[idx] + b_val, v.dy[idx]);
        if (v.y_out != nullptr) {
            v.y_out[idx] = dx;
        }
        db_acc += dx;
    }
    if (v.dbias != nullptr && db_acc != 0.0F) {
        atomicAdd(v.dbias + tid_x, db_acc);
    }
}

void check_gelu_arg(bool ok, const char* msg) {
    if (!ok) {
        throw std::invalid_argument(msg);
    }
}

}  // namespace

void launch_v71_gelu_erff_fwd(const GeluErffConfig& cfg, const GeluErffViews& v, cudaStream_t s) {
    if (cfg.rows <= 0) {
        return;
    }
    check_gelu_arg(cfg.width > 0 && v.x_in != nullptr && v.y_out != nullptr, "v71_gelu_erff_fwd");
    const bool fast4 = ((cfg.width & 3) == 0) &&
        ((reinterpret_cast<std::uintptr_t>(v.x_in) & 15U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(v.y_out) & 15U) == 0U) &&
        ((v.pre_out == nullptr) || ((reinterpret_cast<std::uintptr_t>(v.pre_out) & 15U) == 0U)) &&
        ((v.bias == nullptr) || ((reinterpret_cast<std::uintptr_t>(v.bias) & 15U) == 0U));
    const int x_elems = fast4 ? (cfg.width >> 2) : cfg.width;
    const dim3 grid(
        static_cast<unsigned int>((x_elems + 255) / 256),
        static_cast<unsigned int>(std::min(cfg.rows, 1024))
    );
    v71_gelu_erff_fwd_kernel<<<grid, 256U, 0U, s>>>(cfg, v);
}

void launch_v71_gelu_erff_bwd(const GeluErffConfig& cfg, const GeluErffViews& v, cudaStream_t s) {
    if (cfg.rows <= 0) {
        return;
    }
    check_gelu_arg(cfg.width > 0 && v.x_in != nullptr && v.dy != nullptr, "v71_gelu_erff_bwd");
    const bool fast4 = ((cfg.width & 3) == 0) &&
        ((reinterpret_cast<std::uintptr_t>(v.x_in) & 15U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(v.dy) & 15U) == 0U) &&
        ((v.y_out == nullptr) || ((reinterpret_cast<std::uintptr_t>(v.y_out) & 15U) == 0U)) &&
        ((v.bias == nullptr) || ((reinterpret_cast<std::uintptr_t>(v.bias) & 15U) == 0U));
    const int x_elems = fast4 ? (cfg.width >> 2) : cfg.width;
    const int max_row_blocks =
        (v.dbias != nullptr) ? std::max(128, query_cur_sm_count() * 2) : 1024;
    const dim3 grid(
        static_cast<unsigned int>((x_elems + 255) / 256),
        static_cast<unsigned int>(std::min(cfg.rows, max_row_blocks))
    );
    v71_gelu_erff_bwd_kernel<<<grid, 256U, 0U, s>>>(cfg, v);
}

}  // namespace hydra3::v71::kernels
