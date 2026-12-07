#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

#include "hydra3/v71/kernels.cuh"

namespace hydra3::v71::kernels {

namespace {

constexpr int kMaxRmsSmemWidth = 1024;
constexpr int kMaxQkHeadDimSmem = 256;
constexpr float kInvSqrt2 = 0.70710678118654752440F;
constexpr float kInvSqrt2Pi = 0.39894228040143267794F;

__device__ __forceinline__ float warp_sum_f32(float val) {
    val += __shfl_xor_sync(0xFFFFFFFFU, val, 16);
    val += __shfl_xor_sync(0xFFFFFFFFU, val, 8);
    val += __shfl_xor_sync(0xFFFFFFFFU, val, 4);
    val += __shfl_xor_sync(0xFFFFFFFFU, val, 2);
    val += __shfl_xor_sync(0xFFFFFFFFU, val, 1);
    return val;
}

__device__ __forceinline__ float warp_rmsnorm_rstd(
    const float* x_in,
    int len,
    int lane,
    float inv_len,
    float eps
) {
    float sq_sum = 0.0F;
    for (int col = lane; col < len; col += 32) {
        const float xv = x_in[col];
        sq_sum = fmaf(xv, xv, sq_sum);
    }
    return rsqrtf(warp_sum_f32(sq_sum) * inv_len + eps);
}

struct RmsBwdRowArgs {
    const float* x_in;
    const float* dy;
    const float* gamma;
    float* dx;
    float* dgamma;
    float* s_dg;
    int len;
    int smem_cap;
    int lane;
    float rstd;
    float inv_len;
    bool accumulate_dx;
};

__device__ __forceinline__ void rmsnorm_bwd_row(const RmsBwdRowArgs& a) {
    float dot_gx = 0.0F;
    for (int col = a.lane; col < a.len; col += 32) {
        const float xv = a.x_in[col];
        const float dyv = a.dy[col];
        const float gv = (a.gamma != nullptr) ? a.gamma[col] : 1.0F;
        dot_gx = fmaf(dyv * gv, xv, dot_gx);
        if (a.dgamma != nullptr) {
            const float dg_val = dyv * xv * a.rstd;
            if (col < a.smem_cap) {
                atomicAdd(&a.s_dg[col], dg_val);
            } else {
                atomicAdd(a.dgamma + col, dg_val);
            }
        }
    }
    const float coeff = (warp_sum_f32(dot_gx) * a.inv_len) * a.rstd * a.rstd;
    if (a.dx != nullptr) {
        for (int col = a.lane; col < a.len; col += 32) {
            const float gv = (a.gamma != nullptr) ? a.gamma[col] : 1.0F;
            const float dx_val = a.rstd * (a.dy[col] * gv - a.x_in[col] * coeff);
            if (a.accumulate_dx) {
                a.dx[col] += dx_val;
            } else {
                a.dx[col] = dx_val;
            }
        }
    }
}

__global__ __launch_bounds__(
    128
) void v71_rmsnorm_fwd_kernel(RmsNormConfig cfg, RmsNormFwdViews v) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= cfg.rows) {
        return;
    }
    const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(cfg.width);
    const float* x_row = v.x_in + row_off;
    float* y_row = v.y_out + row_off;
    const float inv_w = 1.0F / static_cast<float>(cfg.width);
    const float rstd = warp_rmsnorm_rstd(x_row, cfg.width, lane, inv_w, cfg.eps);
    if (lane == 0 && v.rstd_out != nullptr) {
        v.rstd_out[row] = rstd;
    }
    for (int col = lane; col < cfg.width; col += 32) {
        const float gv = (v.gamma != nullptr) ? v.gamma[col] : 1.0F;
        y_row[col] = x_row[col] * rstd * gv;
    }
}

__global__ __launch_bounds__(
    128
) void v71_rmsnorm_bwd_kernel(RmsNormConfig cfg, RmsNormBwdViews v) {
    __shared__ float s_dg[kMaxRmsSmemWidth];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool do_dgamma = (v.dgamma != nullptr);
    const int smem_w = (cfg.width < kMaxRmsSmemWidth) ? cfg.width : kMaxRmsSmemWidth;

    if (do_dgamma) {
        for (int col = tid; col < smem_w; col += 128) {
            s_dg[col] = 0.0F;
        }
        __syncthreads();
    }

    const std::size_t width_sz = static_cast<std::size_t>(cfg.width);
    const float inv_w = 1.0F / static_cast<float>(cfg.width);
    const int row_stride = static_cast<int>(gridDim.x) * 4;

    for (int row = static_cast<int>(blockIdx.x) * 4 + warp; row < cfg.rows; row += row_stride) {
        const std::size_t row_off = static_cast<std::size_t>(row) * width_sz;
        const float* x_row = v.x_in + row_off;
        const float rstd = (v.rstd != nullptr)
            ? v.rstd[row]
            : warp_rmsnorm_rstd(x_row, cfg.width, lane, inv_w, cfg.eps);
        const RmsBwdRowArgs args{
            x_row,
            v.dy + row_off,
            v.gamma,
            (v.dx != nullptr) ? (v.dx + row_off) : nullptr,
            v.dgamma,
            s_dg,
            cfg.width,
            kMaxRmsSmemWidth,
            lane,
            rstd,
            inv_w,
            cfg.accumulate_dx,
        };
        rmsnorm_bwd_row(args);
    }

    if (do_dgamma) {
        __syncthreads();
        for (int col = tid; col < smem_w; col += 128) {
            const float total = s_dg[col];
            if (total != 0.0F) {
                atomicAdd(v.dgamma + col, total);
            }
        }
    }
}

__global__ __launch_bounds__(
    256
) void v71_gelu_erff_fwd_kernel(GeluErffConfig cfg, GeluErffViews v) {
    const int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (col >= cfg.width) {
        return;
    }
    const float b_val = (cfg.has_bias && v.bias != nullptr) ? v.bias[col] : 0.0F;
    const std::size_t width_sz = static_cast<std::size_t>(cfg.width);
    const std::size_t col_sz = static_cast<std::size_t>(col);
    const int row_stride = static_cast<int>(gridDim.y);

    for (int row = static_cast<int>(blockIdx.y); row < cfg.rows; row += row_stride) {
        const std::size_t idx = static_cast<std::size_t>(row) * width_sz + col_sz;
        const float x = v.x_in[idx] + b_val;
        if (v.pre_out != nullptr) {
            v.pre_out[idx] = x;
        }
        v.y_out[idx] = x * (0.5F * (1.0F + erff(x * kInvSqrt2)));
    }
}

__global__ __launch_bounds__(
    256
) void v71_gelu_erff_bwd_kernel(GeluErffConfig cfg, GeluErffViews v) {
    const int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (col >= cfg.width) {
        return;
    }
    const float b_val = (cfg.has_bias && v.bias != nullptr) ? v.bias[col] : 0.0F;
    const std::size_t width_sz = static_cast<std::size_t>(cfg.width);
    const std::size_t col_sz = static_cast<std::size_t>(col);
    const int row_stride = static_cast<int>(gridDim.y);

    float db_acc = 0.0F;
    for (int row = static_cast<int>(blockIdx.y); row < cfg.rows; row += row_stride) {
        const std::size_t idx = static_cast<std::size_t>(row) * width_sz + col_sz;
        const float x = v.x_in[idx] + b_val;
        const float cdf = 0.5F * (1.0F + erff(x * kInvSqrt2));
        const float pdf = kInvSqrt2Pi * expf(-0.5F * x * x);
        const float dx = v.dy[idx] * (cdf + x * pdf);
        if (v.y_out != nullptr) {
            v.y_out[idx] = dx;
        }
        db_acc += dx;
    }
    if (v.dbias != nullptr && db_acc != 0.0F) {
        atomicAdd(v.dbias + col, db_acc);
    }
}

__global__ __launch_bounds__(
    128
) void v71_qk_rmsnorm_fwd_kernel(QkRmsNormConfig cfg, QkRmsNormFwdViews v) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rh = static_cast<int>(blockIdx.x) * 4 + warp;
    if (rh >= cfg.rows * cfg.heads) {
        return;
    }

    const int row = rh / cfg.heads;
    const int head = rh - row * cfg.heads;
    const int width = cfg.heads * cfg.head_dim;
    const int stride = (cfg.qgkv_stride > 0) ? cfg.qgkv_stride : (4 * width);
    const int head_base = head * cfg.head_dim;
    const float inv_hd = 1.0F / static_cast<float>(cfg.head_dim);

    const std::size_t qgkv_row = static_cast<std::size_t>(row) * static_cast<std::size_t>(stride);
    const float* q_in = v.qgkv_in + qgkv_row + static_cast<std::size_t>(head_base);
    const float* k_in = v.qgkv_in + qgkv_row + static_cast<std::size_t>(2 * width + head_base);
    const float q_rstd = warp_rmsnorm_rstd(q_in, cfg.head_dim, lane, inv_hd, cfg.eps);
    const float k_rstd = warp_rmsnorm_rstd(k_in, cfg.head_dim, lane, inv_hd, cfg.eps);

    if (lane == 0) {
        if (v.q_rstd_out != nullptr) {
            v.q_rstd_out[rh] = q_rstd;
        }
        if (v.k_rstd_out != nullptr) {
            v.k_rstd_out[rh] = k_rstd;
        }
    }

    const std::size_t out_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(width) +
        static_cast<std::size_t>(head_base);
    for (int d = lane; d < cfg.head_dim; d += 32) {
        const int col = head_base + d;
        const float qg = (v.q_gamma != nullptr) ? v.q_gamma[col] : 1.0F;
        const float kg = (v.k_gamma != nullptr) ? v.k_gamma[col] : 1.0F;
        v.q_norm_out[out_off + static_cast<std::size_t>(d)] = q_in[d] * q_rstd * qg;
        v.k_norm_out[out_off + static_cast<std::size_t>(d)] = k_in[d] * k_rstd * kg;
    }
}

__global__ __launch_bounds__(
    128
) void v71_qk_rmsnorm_bwd_kernel(QkRmsNormConfig cfg, QkRmsNormBwdViews v) {
    __shared__ float s_dqg[kMaxQkHeadDimSmem];
    __shared__ float s_dkg[kMaxQkHeadDimSmem];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int head = static_cast<int>(blockIdx.y);
    const bool do_dqg = (v.dq_gamma != nullptr);
    const bool do_dkg = (v.dk_gamma != nullptr);
    const int smem_hd = (cfg.head_dim < kMaxQkHeadDimSmem) ? cfg.head_dim : kMaxQkHeadDimSmem;

    if (do_dqg || do_dkg) {
        for (int d = tid; d < smem_hd; d += 128) {
            if (do_dqg) {
                s_dqg[d] = 0.0F;
            }
            if (do_dkg) {
                s_dkg[d] = 0.0F;
            }
        }
        __syncthreads();
    }

    const int width = cfg.heads * cfg.head_dim;
    const int stride = (cfg.qgkv_stride > 0) ? cfg.qgkv_stride : (4 * width);
    const int head_base = head * cfg.head_dim;
    const float inv_hd = 1.0F / static_cast<float>(cfg.head_dim);
    const int row_stride = static_cast<int>(gridDim.x) * 4;
    const float* qg_ptr = (v.q_gamma != nullptr) ? (v.q_gamma + head_base) : nullptr;
    const float* kg_ptr = (v.k_gamma != nullptr) ? (v.k_gamma + head_base) : nullptr;
    float* dqg_ptr = do_dqg ? (v.dq_gamma + head_base) : nullptr;
    float* dkg_ptr = do_dkg ? (v.dk_gamma + head_base) : nullptr;

    for (int row = static_cast<int>(blockIdx.x) * 4 + warp; row < cfg.rows; row += row_stride) {
        const std::size_t qgkv_row =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(stride);
        const std::size_t norm_off =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(width) +
            static_cast<std::size_t>(head_base);
        const std::size_t rh = static_cast<std::size_t>(row) * static_cast<std::size_t>(cfg.heads) +
            static_cast<std::size_t>(head);

        if (v.dq_norm != nullptr) {
            const std::size_t q_off = qgkv_row + static_cast<std::size_t>(head_base);
            const float* q_in = v.qgkv_in + q_off;
            const float qr = (v.q_rstd != nullptr)
                ? v.q_rstd[rh]
                : warp_rmsnorm_rstd(q_in, cfg.head_dim, lane, inv_hd, cfg.eps);
            const RmsBwdRowArgs q_args{
                q_in,
                v.dq_norm + norm_off,
                qg_ptr,
                (v.dqgkv_out != nullptr) ? (v.dqgkv_out + q_off) : nullptr,
                dqg_ptr,
                s_dqg,
                cfg.head_dim,
                kMaxQkHeadDimSmem,
                lane,
                qr,
                inv_hd,
                false,
            };
            rmsnorm_bwd_row(q_args);
        }

        if (v.dk_norm != nullptr) {
            const std::size_t k_off = qgkv_row + static_cast<std::size_t>(2 * width + head_base);
            const float* k_in = v.qgkv_in + k_off;
            const float kr = (v.k_rstd != nullptr)
                ? v.k_rstd[rh]
                : warp_rmsnorm_rstd(k_in, cfg.head_dim, lane, inv_hd, cfg.eps);
            const RmsBwdRowArgs k_args{
                k_in,
                v.dk_norm + norm_off,
                kg_ptr,
                (v.dqgkv_out != nullptr) ? (v.dqgkv_out + k_off) : nullptr,
                dkg_ptr,
                s_dkg,
                cfg.head_dim,
                kMaxQkHeadDimSmem,
                lane,
                kr,
                inv_hd,
                false,
            };
            rmsnorm_bwd_row(k_args);
        }
    }

    if (do_dqg || do_dkg) {
        __syncthreads();
        for (int d = tid; d < smem_hd; d += 128) {
            const int col = head_base + d;
            if (do_dqg && s_dqg[d] != 0.0F) {
                atomicAdd(v.dq_gamma + col, s_dqg[d]);
            }
            if (do_dkg && s_dkg[d] != 0.0F) {
                atomicAdd(v.dk_gamma + col, s_dkg[d]);
            }
        }
    }
}

void check_or_throw(bool ok, const char* msg) {
    if (!ok) {
        throw std::invalid_argument(msg);
    }
}

}  // namespace

void launch_v71_rmsnorm_fwd(const RmsNormConfig& cfg, const RmsNormFwdViews& v, cudaStream_t s) {
    if (cfg.rows <= 0) {
        return;
    }
    check_or_throw(cfg.width > 0 && v.x_in != nullptr && v.y_out != nullptr, "v71_rmsnorm_fwd");
    const unsigned int blocks = static_cast<unsigned int>((cfg.rows + 3) / 4);
    v71_rmsnorm_fwd_kernel<<<blocks, 128U, 0U, s>>>(cfg, v);
}

void launch_v71_rmsnorm_bwd(const RmsNormConfig& cfg, const RmsNormBwdViews& v, cudaStream_t s) {
    if (cfg.rows <= 0) {
        return;
    }
    check_or_throw(cfg.width > 0 && v.x_in != nullptr && v.dy != nullptr, "v71_rmsnorm_bwd");
    const int row_blocks = (cfg.rows + 3) / 4;
    const int capped = (v.dgamma != nullptr) ? std::min(row_blocks, 256) : row_blocks;
    v71_rmsnorm_bwd_kernel<<<static_cast<unsigned int>(capped), 128U, 0U, s>>>(cfg, v);
}

void launch_v71_gelu_erff_fwd(const GeluErffConfig& cfg, const GeluErffViews& v, cudaStream_t s) {
    if (cfg.rows <= 0) {
        return;
    }
    check_or_throw(cfg.width > 0 && v.x_in != nullptr && v.y_out != nullptr, "v71_gelu_erff_fwd");
    const dim3 grid(
        static_cast<unsigned int>((cfg.width + 255) / 256),
        static_cast<unsigned int>(std::min(cfg.rows, 1024))
    );
    v71_gelu_erff_fwd_kernel<<<grid, 256U, 0U, s>>>(cfg, v);
}

void launch_v71_gelu_erff_bwd(const GeluErffConfig& cfg, const GeluErffViews& v, cudaStream_t s) {
    if (cfg.rows <= 0) {
        return;
    }
    check_or_throw(cfg.width > 0 && v.x_in != nullptr && v.dy != nullptr, "v71_gelu_erff_bwd");
    const int max_row_blocks = (v.dbias != nullptr) ? 128 : 1024;
    const dim3 grid(
        static_cast<unsigned int>((cfg.width + 255) / 256),
        static_cast<unsigned int>(std::min(cfg.rows, max_row_blocks))
    );
    v71_gelu_erff_bwd_kernel<<<grid, 256U, 0U, s>>>(cfg, v);
}

void launch_v71_qk_rmsnorm_fwd(
    const QkRmsNormConfig& cfg,
    const QkRmsNormFwdViews& v,
    cudaStream_t s
) {
    if (cfg.rows <= 0) {
        return;
    }
    const int w = cfg.heads * cfg.head_dim;
    check_or_throw(
        cfg.heads > 0 && cfg.head_dim > 0 && (cfg.qgkv_stride == 0 || cfg.qgkv_stride >= 4 * w) &&
            v.qgkv_in != nullptr && v.q_norm_out != nullptr && v.k_norm_out != nullptr,
        "v71_qk_rmsnorm_fwd"
    );
    const unsigned int blocks = (static_cast<unsigned int>(cfg.rows * cfg.heads) + 3U) / 4U;
    v71_qk_rmsnorm_fwd_kernel<<<blocks, 128U, 0U, s>>>(cfg, v);
}

void launch_v71_qk_rmsnorm_bwd(
    const QkRmsNormConfig& cfg,
    const QkRmsNormBwdViews& v,
    cudaStream_t s
) {
    if (cfg.rows <= 0) {
        return;
    }
    const int w = cfg.heads * cfg.head_dim;
    check_or_throw(
        cfg.heads > 0 && cfg.head_dim > 0 && (cfg.qgkv_stride == 0 || cfg.qgkv_stride >= 4 * w) &&
            v.qgkv_in != nullptr,
        "v71_qk_rmsnorm_bwd"
    );
    const int row_blocks = (cfg.rows + 3) / 4;
    const bool has_dgamma = (v.dq_gamma != nullptr) || (v.dk_gamma != nullptr);
    const int capped = has_dgamma ? std::min(row_blocks, 128) : row_blocks;
    const dim3 grid(static_cast<unsigned int>(capped), static_cast<unsigned int>(cfg.heads));
    v71_qk_rmsnorm_bwd_kernel<<<grid, 128U, 0U, s>>>(cfg, v);
}

}  // namespace hydra3::v71::kernels
