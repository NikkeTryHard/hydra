#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/kernels.cuh"

namespace hydra3::v71::kernels {

namespace {

using detail::dot4_f32;
using detail::f4_zero;
using detail::flush_f4_smem;
using detail::is_aligned16;
using detail::load_f4;
using detail::load_g4;
using detail::query_cur_sm_count;
using detail::warp_sum_f32;

constexpr int kFastRmsWidth = 512;
constexpr int kMaxRmsSmemWidth = 1024;
constexpr int kMaxQkHeadDimSmem = 256;

__device__ __forceinline__ float f4_gx_dot(float4 d, float4 g, float4 x) {
    return fmaf(d.x * g.x, x.x, fmaf(d.y * g.y, x.y, fmaf(d.z * g.z, x.z, (d.w * g.w) * x.w)));
}

__device__ __forceinline__ void f4_acc_dg(float4& dg, float4 d, float4 x, float rstd) {
    dg.x = fmaf(d.x * x.x, rstd, dg.x);
    dg.y = fmaf(d.y * x.y, rstd, dg.y);
    dg.z = fmaf(d.z * x.z, rstd, dg.z);
    dg.w = fmaf(d.w * x.w, rstd, dg.w);
}

__device__ __forceinline__ float f4_store_dx(
    float4* dx4,
    int idx,
    int w4,
    float4 d,
    float4 g,
    float4 x,
    float rstd,
    float coeff,
    bool acc,
    bool want_dot
) {
    if (idx >= w4) {
        return 0.0F;
    }
    const float4 v = make_float4(
        rstd * (d.x * g.x - x.x * coeff),
        rstd * (d.y * g.y - x.y * coeff),
        rstd * (d.z * g.z - x.z * coeff),
        rstd * (d.w * g.w - x.w * coeff)
    );
    if (acc) {
        const float4 p = dx4[idx];
        dx4[idx] = make_float4(p.x + v.x, p.y + v.y, p.z + v.z, p.w + v.w);
    } else {
        dx4[idx] = v;
    }
    return want_dot ? dot4_f32(v, x) : 0.0F;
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
    float* dot_dx_x_slot;
    int len;
    int smem_cap;
    int lane;
    float rstd;
    float inv_len;
    bool accumulate_dx;
};

__device__ __forceinline__ void rmsnorm_bwd_row(RmsBwdRowArgs a) {
    float dot_gx = 0.0F;
    for (int col = a.lane; col < a.len; col += 32) {
        const float xv = a.x_in[col];
        const float dyv = a.dy[col];
        const float gv = (a.gamma != nullptr) ? a.gamma[col] : 1.0F;
        dot_gx = fmaf(dyv * gv, xv, dot_gx);
        if (a.dgamma != nullptr) {
            const float dg_val = dyv * xv * a.rstd;
            atomicAdd((col < a.smem_cap) ? &a.s_dg[col] : (a.dgamma + col), dg_val);
        }
    }
    const float coeff = (warp_sum_f32(dot_gx) * a.inv_len) * a.rstd * a.rstd;
    if (a.dx == nullptr) {
        return;
    }
    float dot_dxx = 0.0F;
    for (int col = a.lane; col < a.len; col += 32) {
        const float gv = (a.gamma != nullptr) ? a.gamma[col] : 1.0F;
        const float xv = a.x_in[col];
        const float dx_val = a.rstd * (a.dy[col] * gv - xv * coeff);
        a.dx[col] = a.accumulate_dx ? (a.dx[col] + dx_val) : dx_val;
        if (a.dot_dx_x_slot != nullptr) {
            dot_dxx = fmaf(dx_val, xv, dot_dxx);
        }
    }
    if (a.dot_dx_x_slot != nullptr) {
        dot_dxx = warp_sum_f32(dot_dxx);
        if (a.lane == 0) {
            *a.dot_dx_x_slot = dot_dxx;
        }
    }
}

__global__ __launch_bounds__(128, 4) void v71_rmsnorm_fwd_kernel(
    RmsNormConfig cfg,
    RmsNormFwdViews v
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= cfg.rows) {
        return;
    }
    const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(cfg.width);
    const float* x_row = v.x_in + row_off;
    float* y_row = v.y_out + row_off;
    const float inv_w = 1.0F / static_cast<float>(cfg.width);

    if (cfg.width <= kFastRmsWidth && (cfg.width & 3) == 0 && is_aligned16(x_row) &&
        is_aligned16(y_row) && is_aligned16(v.gamma)) {
        const int w4 = cfg.width >> 2;
        const auto* x4 = reinterpret_cast<const float4*>(x_row);
        auto* y4 = reinterpret_cast<float4*>(y_row);
        const auto* g4 = reinterpret_cast<const float4*>(v.gamma);
        const float4 x0 = load_f4(x4, lane, w4);
        const float4 x1 = load_f4(x4, lane + 32, w4);
        const float4 x2 = load_f4(x4, lane + 64, w4);
        const float4 x3 = load_f4(x4, lane + 96, w4);
        const float sq = dot4_f32(x0, x0) + dot4_f32(x1, x1) + dot4_f32(x2, x2) + dot4_f32(x3, x3);
        const float rstd = rsqrtf(warp_sum_f32(sq) * inv_w + cfg.eps);
        if (lane == 0 && v.rstd_out != nullptr) {
            v.rstd_out[row] = rstd;
        }
        auto sy = [&](int i, float4 x) {
            if (i < w4) {
                const float4 g = load_g4(g4, i, w4);
                y4[i] = make_float4(
                    x.x * rstd * g.x,
                    x.y * rstd * g.y,
                    x.z * rstd * g.z,
                    x.w * rstd * g.w
                );
            }
        };
        sy(lane, x0);
        sy(lane + 32, x1);
        sy(lane + 64, x2);
        sy(lane + 96, x3);
        return;
    }

    const float rstd = warp_rmsnorm_rstd(x_row, cfg.width, lane, inv_w, cfg.eps);
    if (lane == 0 && v.rstd_out != nullptr) {
        v.rstd_out[row] = rstd;
    }
    for (int col = lane; col < cfg.width; col += 32) {
        y_row[col] = x_row[col] * rstd * ((v.gamma != nullptr) ? v.gamma[col] : 1.0F);
    }
}

__global__ __launch_bounds__(128, 4) void v71_rmsnorm_bwd_kernel(
    RmsNormConfig cfg,
    RmsNormBwdViews v
) {
    alignas(16) __shared__ float s_dg[kMaxRmsSmemWidth];
    alignas(16) __shared__ float s_g[kFastRmsWidth];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool do_dg = (v.dgamma != nullptr);
    const int smem_w = (cfg.width < kMaxRmsSmemWidth) ? cfg.width : kMaxRmsSmemWidth;
    const bool fast4 = (cfg.width <= kFastRmsWidth) && ((cfg.width & 3) == 0) &&
        is_aligned16(v.x_in) && is_aligned16(v.dy) && is_aligned16(v.dx) && is_aligned16(v.gamma);

    if (do_dg) {
        for (int c = tid; c < smem_w; c += 128) {
            s_dg[c] = 0.0F;
        }
    }
    if (fast4) {
        for (int c = tid; c < cfg.width; c += 128) {
            s_g[c] = (v.gamma != nullptr) ? v.gamma[c] : 1.0F;
        }
    }
    if (do_dg || fast4) {
        __syncthreads();
    }

    const std::size_t width_sz = static_cast<std::size_t>(cfg.width);
    const float inv_w = 1.0F / static_cast<float>(cfg.width);
    const int row_stride = static_cast<int>(gridDim.x) * 4;

    if (fast4) {
        const int w4 = cfg.width >> 2;
        const auto* sg4 = reinterpret_cast<const float4*>(s_g);
        const float4 g0 = load_f4(sg4, lane, w4);
        const float4 g1 = load_f4(sg4, lane + 32, w4);
        const float4 g2 = load_f4(sg4, lane + 64, w4);
        const float4 g3 = load_f4(sg4, lane + 96, w4);
        float4 dg0 = f4_zero();
        float4 dg1 = f4_zero();
        float4 dg2 = f4_zero();
        float4 dg3 = f4_zero();
        const bool wd = (v.dot_dx_x_out != nullptr);

        for (int row = static_cast<int>(blockIdx.x) * 4 + warp; row < cfg.rows; row += row_stride) {
            const std::size_t roff = static_cast<std::size_t>(row) * width_sz;
            const auto* x4 = reinterpret_cast<const float4*>(v.x_in + roff);
            const auto* dy4 = reinterpret_cast<const float4*>(v.dy + roff);
            const float4 x0 = load_f4(x4, lane, w4);
            const float4 x1 = load_f4(x4, lane + 32, w4);
            const float4 x2 = load_f4(x4, lane + 64, w4);
            const float4 x3 = load_f4(x4, lane + 96, w4);
            const float4 d0 = load_f4(dy4, lane, w4);
            const float4 d1 = load_f4(dy4, lane + 32, w4);
            const float4 d2 = load_f4(dy4, lane + 64, w4);
            const float4 d3 = load_f4(dy4, lane + 96, w4);
            const float rstd = (v.rstd != nullptr)
                ? v.rstd[row]
                : rsqrtf(
                      warp_sum_f32(
                          dot4_f32(x0, x0) + dot4_f32(x1, x1) + dot4_f32(x2, x2) + dot4_f32(x3, x3)
                      ) * inv_w +
                      cfg.eps
                  );
            const float coeff = (warp_sum_f32(
                                     f4_gx_dot(d0, g0, x0) + f4_gx_dot(d1, g1, x1) +
                                     f4_gx_dot(d2, g2, x2) + f4_gx_dot(d3, g3, x3)
                                 ) *
                                 inv_w) *
                rstd * rstd;
            if (do_dg) {
                f4_acc_dg(dg0, d0, x0, rstd);
                f4_acc_dg(dg1, d1, x1, rstd);
                f4_acc_dg(dg2, d2, x2, rstd);
                f4_acc_dg(dg3, d3, x3, rstd);
            }
            if (v.dx != nullptr) {
                auto* dx4 = reinterpret_cast<float4*>(v.dx + roff);
                float dxx =
                    f4_store_dx(dx4, lane, w4, d0, g0, x0, rstd, coeff, cfg.accumulate_dx, wd) +
                    f4_store_dx(
                        dx4,
                        lane + 32,
                        w4,
                        d1,
                        g1,
                        x1,
                        rstd,
                        coeff,
                        cfg.accumulate_dx,
                        wd
                    ) +
                    f4_store_dx(
                        dx4,
                        lane + 64,
                        w4,
                        d2,
                        g2,
                        x2,
                        rstd,
                        coeff,
                        cfg.accumulate_dx,
                        wd
                    ) +
                    f4_store_dx(dx4, lane + 96, w4, d3, g3, x3, rstd, coeff, cfg.accumulate_dx, wd);
                if (wd) {
                    dxx = warp_sum_f32(dxx);
                    if (lane == 0) {
                        v.dot_dx_x_out[row] = dxx;
                    }
                }
            }
        }
        if (do_dg) {
            flush_f4_smem(s_dg, lane, w4, dg0);
            flush_f4_smem(s_dg, lane + 32, w4, dg1);
            flush_f4_smem(s_dg, lane + 64, w4, dg2);
            flush_f4_smem(s_dg, lane + 96, w4, dg3);
        }
    } else {
        for (int row = static_cast<int>(blockIdx.x) * 4 + warp; row < cfg.rows; row += row_stride) {
            const std::size_t roff = static_cast<std::size_t>(row) * width_sz;
            const float* xr = v.x_in + roff;
            const float rstd = (v.rstd != nullptr)
                ? v.rstd[row]
                : warp_rmsnorm_rstd(xr, cfg.width, lane, inv_w, cfg.eps);
            rmsnorm_bwd_row(
                {xr,
                 v.dy + roff,
                 v.gamma,
                 (v.dx != nullptr) ? (v.dx + roff) : nullptr,
                 v.dgamma,
                 s_dg,
                 (v.dot_dx_x_out != nullptr) ? (v.dot_dx_x_out + row) : nullptr,
                 cfg.width,
                 kMaxRmsSmemWidth,
                 lane,
                 rstd,
                 inv_w,
                 cfg.accumulate_dx}
            );
        }
    }

    if (do_dg) {
        __syncthreads();
        for (int c = tid; c < smem_w; c += 128) {
            if (s_dg[c] != 0.0F) {
                atomicAdd(v.dgamma + c, s_dg[c]);
            }
        }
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
                nullptr,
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
                nullptr,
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
    const int cap = std::max(256, query_cur_sm_count() * 4);
    const int capped = (v.dgamma != nullptr) ? std::min(row_blocks, cap) : row_blocks;
    v71_rmsnorm_bwd_kernel<<<static_cast<unsigned int>(capped), 128U, 0U, s>>>(cfg, v);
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
    const int cap = std::max(128, query_cur_sm_count() * 2);
    const int capped = has_dgamma ? std::min(row_blocks, cap) : row_blocks;
    const dim3 grid(static_cast<unsigned int>(capped), static_cast<unsigned int>(cfg.heads));
    v71_qk_rmsnorm_bwd_kernel<<<grid, 128U, 0U, s>>>(cfg, v);
}

}  // namespace hydra3::v71::kernels
