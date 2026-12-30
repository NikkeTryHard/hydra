#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "detail/v71_trainer_internal.hpp"
#include "hydra3/arena.hpp"
#include "hydra3/device_profile.hpp"
#include "hydra3/v71/arch/g4_opt.cuh"
#include "hydra3/v71/arch/h100_ffn_evt.cuh"
#include "hydra3/v71/arch/h100_opt.cuh"
#include "hydra3/v71/arch/h100_tf32.cuh"
#include "hydra3/v71/arch/h100_tf32_gemm.cuh"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/model.hpp"

namespace hydra3::v71 {
namespace detail {

namespace {

constexpr int kHelperThreads = 256;
constexpr unsigned int kMaxHelperBlocks = 1024U;
using Sz = std::size_t;

__device__ __forceinline__ Sz g_tid() noexcept {
    return static_cast<Sz>(blockIdx.x) * static_cast<Sz>(blockDim.x) + static_cast<Sz>(threadIdx.x);
}

__device__ __forceinline__ Sz g_stride() noexcept {
    return static_cast<Sz>(gridDim.x) * static_cast<Sz>(blockDim.x);
}

__global__ void __launch_bounds__(kHelperThreads, 4) v71_add_bias_f32_kernel(
    float* __restrict__ y,
    const float* __restrict__ bias,
    int rows,
    int cols
) {
    const Sz cols_sz = static_cast<Sz>(cols), total = static_cast<Sz>(rows) * cols_sz;
    for (Sz i = g_tid(), st = g_stride(); i < total; i += st) {
        y[i] += bias[i % cols_sz];
    }
}

__global__ void __launch_bounds__(kHelperThreads, 4) v71_add_roles_f32_kernel(
    float* __restrict__ stem,
    const float* __restrict__ roles,
    int batch,
    int seq_len,
    int width
) {
    const Sz sw = static_cast<Sz>(seq_len) * static_cast<Sz>(width);
    const Sz total = static_cast<Sz>(batch) * sw;
    for (Sz i = g_tid(), st = g_stride(); i < total; i += st) {
        stem[i] += roles[i % sw];
    }
}

__global__ void __launch_bounds__(
    kHelperThreads,
    4
) v71_add_inplace_f32_kernel(float* __restrict__ dst, const float* __restrict__ src, Sz numel) {
    for (Sz i = g_tid(), st = g_stride(); i < numel; i += st) {
        dst[i] += src[i];
    }
}

__global__ void __launch_bounds__(kHelperThreads, 4) v71_gather_token_slice_kernel(
    const float* __restrict__ enc_h,
    float* __restrict__ out,
    int batch,
    int start_tok,
    int count,
    int width
) {
    const Sz w_sz = static_cast<Sz>(width), cnt_sz = static_cast<Sz>(count);
    const Sz total = static_cast<Sz>(batch) * cnt_sz * w_sz;
    for (Sz i = g_tid(), st = g_stride(); i < total; i += st) {
        const Sz col = i % w_sz, bt = i / w_sz, b = bt / cnt_sz, t = bt - b * cnt_sz;
        const Sz src_idx =
            (b * static_cast<Sz>(kTokenCount) + static_cast<Sz>(start_tok) + t) * w_sz + col;
        out[i] = enc_h[src_idx];
    }
}

__global__ void __launch_bounds__(kHelperThreads, 4) v71_gather_b3_pair_kernel(
    const float* __restrict__ enc_h,
    float* __restrict__ b3_in,
    int batch,
    int width
) {
    const Sz w_sz = static_cast<Sz>(width), two_w = 2U * w_sz;
    const Sz total = static_cast<Sz>(batch) * two_w;
    for (Sz i = g_tid(), st = g_stride(); i < total; i += st) {
        const Sz b = i / two_w, off = i - b * two_w;
        const Sz tok = static_cast<Sz>((off < w_sz) ? kSelfSeatToken : kMatchToken);
        const Sz col = (off < w_sz) ? off : (off - w_sz);
        b3_in[i] = enc_h[(b * static_cast<Sz>(kTokenCount) + tok) * w_sz + col];
    }
}

[[nodiscard]] unsigned int helper_grid(Sz total) noexcept {
    const Sz need =
        (total + static_cast<Sz>(kHelperThreads) - 1U) / static_cast<Sz>(kHelperThreads);
    return static_cast<unsigned int>(std::min<Sz>(need, kMaxHelperBlocks));
}

}  // namespace

void v71_gather_token_slice(
    const float* enc_h,
    float* out,
    int batch,
    int start_tok,
    int count,
    int width,
    cudaStream_t s
) {
    if (batch <= 0 || count <= 0 || width <= 0) {
        return;
    }
    if (hydra3::query_device_profile().arch_tier == hydra3::GpuArchTier::HopperH100 &&
        kernels::try_launch_v71_gather_token_slice_h100(
            enc_h,
            out,
            batch,
            start_tok,
            count,
            width,
            s
        )) {
        return;
    }
    const Sz n = static_cast<Sz>(batch) * static_cast<Sz>(count) * static_cast<Sz>(width);
    v71_gather_token_slice_kernel<<<helper_grid(n), kHelperThreads, 0U, s>>>(
        enc_h,
        out,
        batch,
        start_tok,
        count,
        width
    );
}

void v71_gather_b3_pair(const float* enc_h, float* b3_in, int batch, int width, cudaStream_t s) {
    if (batch <= 0 || width <= 0) {
        return;
    }
    const Sz n = static_cast<Sz>(batch) * 2U * static_cast<Sz>(width);
    v71_gather_b3_pair_kernel<<<helper_grid(n), kHelperThreads, 0U, s>>>(
        enc_h,
        b3_in,
        batch,
        width
    );
}

void v71_add_bias_f32(float* y, const float* bias, int rows, int cols, cudaStream_t s) {
    if (rows <= 0 || cols <= 0 || y == nullptr || bias == nullptr) {
        return;
    }
    const Sz n = static_cast<Sz>(rows) * static_cast<Sz>(cols);
    v71_add_bias_f32_kernel<<<helper_grid(n), kHelperThreads, 0U, s>>>(y, bias, rows, cols);
}

void v71_add_roles_f32(
    float* stem,
    const float* roles,
    int batch,
    int seq_len,
    int width,
    cudaStream_t s
) {
    if (batch <= 0 || seq_len <= 0 || width <= 0 || stem == nullptr || roles == nullptr) {
        return;
    }
    if (hydra3::query_device_profile().arch_tier == hydra3::GpuArchTier::HopperH100 &&
        kernels::try_launch_v71_add_roles_f32_h100(stem, roles, batch, seq_len, width, s)) {
        return;
    }
    const Sz n = static_cast<Sz>(batch) * static_cast<Sz>(seq_len) * static_cast<Sz>(width);
    v71_add_roles_f32_kernel<<<helper_grid(n), kHelperThreads, 0U, s>>>(
        stem,
        roles,
        batch,
        seq_len,
        width
    );
}

void v71_add_inplace_f32(float* dst, const float* src, Sz numel, cudaStream_t s) {
    if (numel == 0U || dst == nullptr || src == nullptr) {
        return;
    }
    v71_add_inplace_f32_kernel<<<helper_grid(numel), kHelperThreads, 0U, s>>>(dst, src, numel);
}

void v71_linear_fwd(const V71LinearFwdArgs& a, cudaStream_t s) {
    if (a.m <= 0 || a.n <= 0 || a.k <= 0) {
        return;
    }
    const bool can_bf16 = (a.precision == PrecisionMode::Bf16Sr) && (a.w_bf16 != nullptr) &&
        (a.bf16_x != nullptr) && ((a.n % 8) == 0) && ((a.k % 8) == 0);
    if (can_bf16) {
        const Sz x_elems = static_cast<Sz>(a.m) * static_cast<Sz>(a.k);
        kernels::launch_v71_cast_f32_to_bf16(a.x_f32, a.bf16_x, x_elems, false, 0ULL, 0U, s);
        const GemmKey def_key{
            a.m,
            a.n,
            a.k,
            GemmDtype::BF16_OUT_FP32,
            false,
            true,
            GemmEpilogue::Default,
            a.accumulate
        };
        if (a.bias_f32 != nullptr && !a.accumulate && hydra3::query_device_profile().is_h100) {
            const GemmKey bias_key{
                a.m,
                a.n,
                a.k,
                GemmDtype::BF16_OUT_FP32,
                false,
                true,
                GemmEpilogue::Bias,
                false
            };
            bool use_bias_ep = a.cublas->is_prepared(bias_key);
            if (!use_bias_ep && !a.cublas->is_prepared(def_key)) {
                cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
                const bool capturing = (cudaStreamIsCapturing(s, &cap) == cudaSuccess) &&
                    (cap != cudaStreamCaptureStatusNone);
                if (!capturing) {
                    use_bias_ep = a.cublas->try_prepare(bias_key, s);
                }
            }
            if (use_bias_ep) {
                a.cublas->gemm(bias_key, a.bf16_x, a.w_bf16, a.y_f32, a.bias_f32, nullptr, s);
                return;
            }
        }
        a.cublas->gemm(def_key, a.bf16_x, a.w_bf16, a.y_f32, nullptr, nullptr, s);
        if (a.bias_f32 != nullptr) {
            v71_add_bias_f32(a.y_f32, a.bias_f32, a.m, a.n, s);
        }
        return;
    }

    const GemmDtype dt = (a.precision == PrecisionMode::Tf32) ? GemmDtype::TF32 : GemmDtype::FP32;
    if (a.bias_f32 != nullptr && !a.accumulate) {
        const GemmKey key{a.m, a.n, a.k, dt, false, true, GemmEpilogue::Bias, false};
        a.cublas->gemm(key, a.x_f32, a.w_f32, a.y_f32, a.bias_f32, nullptr, s);
    } else {
        const GemmKey key{a.m, a.n, a.k, dt, false, true, GemmEpilogue::Default, a.accumulate};
        a.cublas->gemm(key, a.x_f32, a.w_f32, a.y_f32, nullptr, nullptr, s);
        if (a.bias_f32 != nullptr) {
            v71_add_bias_f32(a.y_f32, a.bias_f32, a.m, a.n, s);
        }
    }
}

void v71_linear_fwd_precast_bf16(const V71LinearFwdArgs& a, cudaStream_t s) {
    if (a.m <= 0 || a.n <= 0 || a.k <= 0) {
        return;
    }
    const bool can_bf16 = (a.precision == PrecisionMode::Bf16Sr) && (a.w_bf16 != nullptr) &&
        (a.bf16_x != nullptr) && ((a.n % 8) == 0) && ((a.k % 8) == 0);
    if (can_bf16) {
        const GemmKey def_key{
            a.m,
            a.n,
            a.k,
            GemmDtype::BF16_OUT_FP32,
            false,
            true,
            GemmEpilogue::Default,
            a.accumulate
        };
        if (a.bias_f32 != nullptr && !a.accumulate && hydra3::query_device_profile().is_h100) {
            const GemmKey bias_key{
                a.m,
                a.n,
                a.k,
                GemmDtype::BF16_OUT_FP32,
                false,
                true,
                GemmEpilogue::Bias,
                false
            };
            bool use_bias_ep = a.cublas->is_prepared(bias_key);
            if (!use_bias_ep && !a.cublas->is_prepared(def_key)) {
                cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
                const bool capturing = (cudaStreamIsCapturing(s, &cap) == cudaSuccess) &&
                    (cap != cudaStreamCaptureStatusNone);
                if (!capturing) {
                    use_bias_ep = a.cublas->try_prepare(bias_key, s);
                }
            }
            if (use_bias_ep) {
                a.cublas->gemm(bias_key, a.bf16_x, a.w_bf16, a.y_f32, a.bias_f32, nullptr, s);
                return;
            }
        }
        a.cublas->gemm(def_key, a.bf16_x, a.w_bf16, a.y_f32, nullptr, nullptr, s);
        if (a.bias_f32 != nullptr) {
            v71_add_bias_f32(a.y_f32, a.bias_f32, a.m, a.n, s);
        }
        return;
    }
    v71_linear_fwd(a, s);
}

}  // namespace detail
}  // namespace hydra3::v71
