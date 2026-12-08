#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/arch/h100_opt.cuh"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/config.hpp"
#include "v71/arch/h100/detail/h100_vec_helpers.cuh"

namespace hydra3::v71::kernels {

namespace {

using namespace detail;
using namespace h100_vec;
using Bf16 = __nv_bfloat16;
using Sz = std::size_t;

constexpr int kW512 = 512;
constexpr int kTailThreads = 256;
constexpr int kSliceThreads = 128;
constexpr int kRmsFwdWarps = kSliceThreads / 32;

static_assert(kActionWidth == 16, "h100 bc_gather_payload assumes 16-byte action descriptors");

__device__ __forceinline__ void atomic_add_smem_f4(float* s_dst, float4 v) {
    atomicAdd(s_dst + 0, v.x);
    atomicAdd(s_dst + 1, v.y);
    atomicAdd(s_dst + 2, v.z);
    atomicAdd(s_dst + 3, v.w);
}

[[nodiscard]] dim3 make_splitk_grid(Sz sw_vecs, int batch) noexcept {
    const unsigned int gx = static_cast<unsigned int>(
        (sw_vecs + static_cast<Sz>(kTailThreads) - 1U) / static_cast<Sz>(kTailThreads)
    );
    const int target = std::max(228, query_cur_sm_count() * 2);
    const int split_b =
        std::clamp((target + static_cast<int>(gx) - 1) / static_cast<int>(gx), 1, batch);
    return dim3(gx, static_cast<unsigned int>(split_b));
}

// Vectorized Hopper BC gather payload (uint4 -> 2x float4 tokens, uint4 16B desc copy).
__global__ __launch_bounds__(kTailThreads, 4) void v71_bc_gather_payload_h100_kernel(
    BcV71GatherConfig cfg,
    BcV71GatherViews v
) {
    const int i = static_cast<int>(blockIdx.x);
    if (i >= cfg.batch) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const std::uint32_t sd = v.row_idx[i];

    if (v.src_tok != nullptr && v.dst_tok_f32 != nullptr && cfg.token_elems > 0) {
        const Sz te = static_cast<Sz>(cfg.token_elems);
        const int te8 = cfg.token_elems >> 3;
        const auto* st8 = reinterpret_cast<const uint4*>(v.src_tok + static_cast<Sz>(sd) * te);
        auto* dt4 = reinterpret_cast<float4*>(v.dst_tok_f32 + static_cast<Sz>(i) * te);
        for (int k8 = tid; k8 < te8; k8 += kTailThreads) {
            float4 v0{}, v1{};
            unpack_u4_f4x2(st8[k8], v0, v1);
            dt4[k8 * 2 + 0] = v0;
            dt4[k8 * 2 + 1] = v1;
        }
    }
    if (v.src_desc != nullptr && v.dst_desc != nullptr && v.src_off != nullptr &&
        v.dst_off != nullptr && v.dst_lc != nullptr) {
        const int lc = static_cast<int>(v.dst_lc[i]);
        const auto* s16 =
            reinterpret_cast<const uint4*>(v.src_desc) + static_cast<Sz>(v.src_off[sd]);
        auto* d16 = reinterpret_cast<uint4*>(v.dst_desc) + static_cast<Sz>(v.dst_off[i]);
        for (int k = tid; k < lc; k += kTailThreads) {
            d16[k] = s16[k];
        }
    }
    if (v.src_b1 != nullptr && v.dst_b1 != nullptr && tid < kTileFaces) {
        const Sz t = static_cast<Sz>(tid);
        v.dst_b1[static_cast<Sz>(i) * static_cast<Sz>(kTileFaces) + t] =
            v.src_b1[static_cast<Sz>(sd) * static_cast<Sz>(kTileFaces) + t];
    }
}

// Vectorized split-K FP32 roles backward accumulation (saturates 114 SMs + red.v4).
__global__ __launch_bounds__(kTailThreads, 4) void v71_roles_bwd_accum_h100_kernel(
    const float* __restrict__ d_stem,
    float* __restrict__ d_roles,
    int batch,
    int seq_len,
    int width
) {
    const Sz sw4 = (static_cast<Sz>(seq_len) * static_cast<Sz>(width)) >> 2U;
    const Sz idx4 =
        static_cast<Sz>(blockIdx.x) * static_cast<Sz>(kTailThreads) + static_cast<Sz>(threadIdx.x);
    if (idx4 >= sw4) {
        return;
    }
    const auto* s4 = reinterpret_cast<const float4*>(d_stem);
    float4 acc = f4_zero();
    for (int b = static_cast<int>(blockIdx.y); b < batch; b += static_cast<int>(gridDim.y)) {
        acc = f4_add(acc, s4[static_cast<Sz>(b) * sw4 + idx4]);
    }
    red_v4_nz(d_roles + (idx4 << 2U), acc);
}

// Vectorized split-K FP32 bias backward accumulation (float4 loads + SMEM reduce + red.v4).
__global__ __launch_bounds__(kTailThreads, 4) void v71_bias_bwd_accum_h100_kernel(
    const float* __restrict__ dy,
    float* __restrict__ dbias,
    int rows,
    int cols
) {
    __shared__ float4 s_db[kTailThreads];
    const int cols4 = cols >> 2, col4 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const bool act = (col4 < cols4);
    const int row0 = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    const int r_str = static_cast<int>(gridDim.y * blockDim.y);
    const auto* dy4 = reinterpret_cast<const float4*>(dy);
    const Sz c4_sz = static_cast<Sz>(cols4);

    float4 acc = f4_zero();
    for (int r = row0; act && r < rows; r += r_str) {
        acc = f4_add(acc, dy4[static_cast<Sz>(r) * c4_sz + static_cast<Sz>(col4)]);
    }
    if (blockDim.y > 1U) {
        const unsigned int lx = threadIdx.x, ly = threadIdx.y, bx = blockDim.x;
        s_db[ly * bx + lx] = acc;
        __syncthreads();
        if (ly != 0U || !act) {
            return;
        }
        for (unsigned int y = 1U; y < blockDim.y; ++y) {
            acc = f4_add(acc, s_db[y * bx + lx]);
        }
    } else if (!act) {
        return;
    }
    red_v4_nz(dbias + (static_cast<Sz>(col4) << 2U), acc);
}

// Fused single-read BF16 stem roles + bias backward accumulation (saves 102.2 MB/mb).
__global__ __launch_bounds__(kTailThreads, 4) void v71_roles_and_bias_bwd_accum_bf16_h100_kernel(
    const Bf16* __restrict__ d_stem_bf16,
    float* __restrict__ d_roles,
    float* __restrict__ d_bias,
    int batch,
    int seq_len,
    int width
) {
    alignas(16) __shared__ float s_bias[kW512];
    const int tid = static_cast<int>(threadIdx.x), w8 = width >> 3;
    const Sz sw8 = static_cast<Sz>(seq_len) * static_cast<Sz>(w8);
    const Sz idx8 =
        static_cast<Sz>(blockIdx.x) * static_cast<Sz>(kTailThreads) + static_cast<Sz>(tid);

    if (d_bias != nullptr) {
        for (int c = tid; c < width; c += kTailThreads) {
            s_bias[c] = 0.0F;
        }
        __syncthreads();
    }
    if (idx8 < sw8) {
        const auto* src8 = reinterpret_cast<const uint4*>(d_stem_bf16);
        float4 acc_lo = f4_zero(), acc_hi = f4_zero();
        for (int b = static_cast<int>(blockIdx.y); b < batch; b += static_cast<int>(gridDim.y)) {
            float4 v0{}, v1{};
            unpack_u4_f4x2(src8[static_cast<Sz>(b) * sw8 + idx8], v0, v1);
            acc_lo = f4_add(acc_lo, v0);
            acc_hi = f4_add(acc_hi, v1);
        }
        if (d_roles != nullptr) {
            const Sz roff = idx8 << 3U;
            red_v4_nz(d_roles + roff, acc_lo);
            red_v4_nz(d_roles + roff + 4U, acc_hi);
        }
        if (d_bias != nullptr) {
            const int col_base = static_cast<int>(idx8 % static_cast<Sz>(w8)) << 3;
            atomic_add_smem_f4(s_bias + col_base, acc_lo);
            atomic_add_smem_f4(s_bias + col_base + 4, acc_hi);
        }
    }
    if (d_bias != nullptr) {
        __syncthreads();
        if (tid < (width >> 2)) {
            red_v4_nz(
                d_bias + (static_cast<Sz>(tid) << 2U),
                reinterpret_cast<const float4*>(s_bias)[tid]
            );
        }
    }
}

// Vectorized Hopper token-slice gather (float4, 100% coalesced, 0 div/mod).
__global__ __launch_bounds__(kSliceThreads, 8) void v71_gather_token_slice_h100_kernel(
    const float* __restrict__ enc_h,
    float* __restrict__ out,
    int start_tok,
    int count,
    int width
) {
    const int b = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int w4 = width >> 2;
    const Sz w4_sz = static_cast<Sz>(w4);
    const auto* src4 = reinterpret_cast<const float4*>(enc_h) +
        (static_cast<Sz>(b) * static_cast<Sz>(kTokenCount) + static_cast<Sz>(start_tok + t)) *
            w4_sz;
    auto* dst4 = reinterpret_cast<float4*>(out) +
        (static_cast<Sz>(b) * static_cast<Sz>(count) + static_cast<Sz>(t)) * w4_sz;
    for (int c4 = tid; c4 < w4; c4 += kSliceThreads) {
        dst4[c4] = __ldg(src4 + c4);
    }
}

// Vectorized Hopper token-slice scatter-add (float4, non-atomic, 100% coalesced).
__global__ __launch_bounds__(kSliceThreads, 8) void v71_scatter_add_token_slice_h100_kernel(
    const float* __restrict__ d_slice,
    float* __restrict__ d_enc_h,
    int start_tok,
    int count,
    int width
) {
    const int b = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int w4 = width >> 2;
    const Sz w4_sz = static_cast<Sz>(w4);
    const auto* src4 = reinterpret_cast<const float4*>(d_slice) +
        (static_cast<Sz>(b) * static_cast<Sz>(count) + static_cast<Sz>(t)) * w4_sz;
    auto* dst4 = reinterpret_cast<float4*>(d_enc_h) +
        (static_cast<Sz>(b) * static_cast<Sz>(kTokenCount) + static_cast<Sz>(start_tok + t)) *
            w4_sz;
    for (int c4 = tid; c4 < w4; c4 += kSliceThreads) {
        dst4[c4] = f4_add(dst4[c4], __ldg(src4 + c4));
    }
}

// Vectorized Hopper FP32 roles add (float4, __ldg roles cached across batch stride).
__global__ __launch_bounds__(kSliceThreads, 8) void v71_add_roles_f32_h100_kernel(
    float* __restrict__ x,
    const float* __restrict__ roles,
    int batch,
    int seq_len,
    int width
) {
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int w4 = width >> 2;
    const Sz w4_sz = static_cast<Sz>(w4);
    const Sz sw4 = static_cast<Sz>(seq_len) * w4_sz;
    const Sz t_off = static_cast<Sz>(t) * w4_sz;
    const auto* r4 = reinterpret_cast<const float4*>(roles) + t_off;
    auto* x4 = reinterpret_cast<float4*>(x) + t_off;
    for (int c4 = tid; c4 < w4; c4 += kSliceThreads) {
        const float4 rv = __ldg(r4 + c4);
        for (int b = static_cast<int>(blockIdx.x); b < batch; b += static_cast<int>(gridDim.x)) {
            float4* const dst = x4 + static_cast<Sz>(b) * sw4 + c4;
            *dst = f4_add(*dst, rv);
        }
    }
}

// Hopper fused stem roles add + post-norm RMSNorm forward (width <= 512, multiple of 4):
// Eliminates 81.8 MB intermediate RMW + 1 launch by updating stem_pre += roles[t] and emitting
// stem_rstd + v_bank0_bf16 in a single 4-warp-per-CTA pass.
__global__ __launch_bounds__(kSliceThreads, 8) void v71_stem_roles_rmsnorm_fwd_h100_kernel(
    StemRolesNormH100Views v
) {
    alignas(16) __shared__ float4 s_g[kW512 / 4];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int w4 = v.width >> 2;
    const Sz w4_sz = static_cast<Sz>(w4);
    if (v.norm_gamma != nullptr) {
        s_g[tid] = (tid < w4) ? __ldg(reinterpret_cast<const float4*>(v.norm_gamma) + tid)
                              : make_float4(1.0F, 1.0F, 1.0F, 1.0F);
        __syncthreads();
    }

    const int total_rows = v.batch * v.seq_len;
    const int row0 = static_cast<int>(blockIdx.x) * kRmsFwdWarps + warp;
    const int r_str = static_cast<int>(gridDim.x) * kRmsFwdWarps;
    const float inv_w = 1.0F / static_cast<float>(v.width);
    const auto* roles4 = reinterpret_cast<const float4*>(v.roles);
    const bool has_g = (v.norm_gamma != nullptr);

    int t = (v.seq_len > 0) ? (row0 % v.seq_len) : 0;
    const int t_step = (v.seq_len > 0) ? (r_str % v.seq_len) : 0;

    for (int row = row0; row < total_rows; row += r_str) {
        const Sz r_off4 = static_cast<Sz>(row) * w4_sz;
        const Sz t_off4 = static_cast<Sz>(t) * w4_sz;
        auto* stem4 = reinterpret_cast<float4*>(v.stem_pre) + r_off4;
        const auto* r4_row = roles4 + t_off4;
        auto* out2 = reinterpret_cast<uint2*>(v.v_bank0_bf16) + r_off4;
        float4 x[4];
        float sq = 0.0F;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i4 = lane + k * 32;
            if (i4 < w4) {
                const float4 xv = f4_add(stem4[i4], __ldg(r4_row + i4));
                x[k] = xv;
                stem4[i4] = xv;
                sq += dot4_f32(xv, xv);
            } else {
                x[k] = f4_zero();
            }
        }
        const float rs = rsqrtf(warp_sum_f32(sq) * inv_w + v.rms_eps);
        if (lane == 0 && v.stem_rstd != nullptr) {
            v.stem_rstd[row] = rs;
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i4 = lane + k * 32;
            if (i4 < w4) {
                const float4 y = has_g ? f4_scale(f4_mul(x[k], s_g[i4]), rs) : f4_scale(x[k], rs);
                out2[i4] = make_uint2(f2u(y.x, y.y), f2u(y.z, y.w));
            }
        }
        t += t_step;
        if (t >= v.seq_len) {
            t -= v.seq_len;
        }
    }
}

}  // namespace

bool try_launch_v71_bc_gather_payload_h100(
    const BcV71GatherConfig& cfg,
    const BcV71GatherViews& v,
    cudaStream_t stream
) {
    const bool tok_ok =
        (cfg.token_elems == 0) || ((cfg.token_elems > 0) && ((cfg.token_elems & 7) == 0));
    const bool ok = (cfg.batch > 0) && (v.row_idx != nullptr) && tok_ok && is_al(v.src_tok, 15U) &&
        is_al(v.dst_tok_f32, 15U) && is_al(v.src_desc, 15U) && is_al(v.dst_desc, 15U);
    if (!ok) {
        return false;
    }
    const auto gx = static_cast<unsigned int>(cfg.batch);
    v71_bc_gather_payload_h100_kernel<<<gx, kTailThreads, 0U, stream>>>(cfg, v);
    return true;
}

bool try_launch_v71_roles_bwd_accum_h100(
    const float* d_stem,
    float* d_roles,
    int batch,
    int seq_len,
    int width,
    cudaStream_t stream
) {
    const bool ok = (batch > 0) && (seq_len > 0) && (width > 0) && ((width & 3) == 0) &&
        (d_stem != nullptr) && (d_roles != nullptr) && is_al(d_stem, 15U) && is_al(d_roles, 15U);
    if (!ok) {
        return false;
    }
    const dim3 grid =
        make_splitk_grid((static_cast<Sz>(seq_len) * static_cast<Sz>(width)) >> 2U, batch);
    v71_roles_bwd_accum_h100_kernel<<<grid, kTailThreads, 0U, stream>>>(
        d_stem,
        d_roles,
        batch,
        seq_len,
        width
    );
    return true;
}

bool try_launch_v71_bias_bwd_accum_h100(
    const float* dy,
    float* dbias,
    int rows,
    int cols,
    cudaStream_t stream
) {
    const bool ok = (rows > 0) && (cols > 0) && ((cols & 3) == 0) && (dy != nullptr) &&
        (dbias != nullptr) && is_al(dy, 15U) && is_al(dbias, 15U);
    if (!ok) {
        return false;
    }
    const unsigned int cols4 = static_cast<unsigned int>(cols >> 2);
    const unsigned int bx =
        (cols4 <= 32U) ? 32U : ((cols4 <= 64U) ? 64U : ((cols4 <= 128U) ? 128U : 256U));
    const unsigned int by = static_cast<unsigned int>(kTailThreads) / bx;
    const unsigned int gx = (cols4 + bx - 1U) / bx;
    const unsigned int rb = (static_cast<unsigned int>(rows) + by - 1U) / by;
    const int cap = std::max(256, query_cur_sm_count() * 4);
    const unsigned int gy = std::min(rb, std::max(1U, static_cast<unsigned int>(cap) / gx));
    v71_bias_bwd_accum_h100_kernel<<<dim3(gx, gy), dim3(bx, by), 0U, stream>>>(
        dy,
        dbias,
        rows,
        cols
    );
    return true;
}

bool try_launch_v71_roles_and_bias_bwd_accum_bf16_h100(
    const Bf16* d_stem_bf16,
    float* d_roles,
    float* d_bias,
    int batch,
    int seq_len,
    int width,
    cudaStream_t stream
) {
    const bool ok = (batch > 0) && (seq_len > 0) && (width > 0) && (width <= kW512) &&
        ((width & 7) == 0) && (d_stem_bf16 != nullptr) &&
        ((d_roles != nullptr) || (d_bias != nullptr)) && is_al(d_stem_bf16, 15U) &&
        is_al(d_roles, 15U) && is_al(d_bias, 15U);
    if (!ok) {
        return false;
    }
    const dim3 grid =
        make_splitk_grid(static_cast<Sz>(seq_len) * static_cast<Sz>(width >> 3), batch);
    v71_roles_and_bias_bwd_accum_bf16_h100_kernel<<<grid, kTailThreads, 0U, stream>>>(
        d_stem_bf16,
        d_roles,
        d_bias,
        batch,
        seq_len,
        width
    );
    return true;
}

bool try_launch_v71_gather_token_slice_h100(
    const float* enc_h,
    float* out,
    int batch,
    int start_tok,
    int count,
    int width,
    cudaStream_t stream
) {
    const bool ok = (batch > 0) && (count > 0) && (start_tok >= 0) &&
        (start_tok + count <= kTokenCount) && (width > 0) && ((width & 3) == 0) &&
        (enc_h != nullptr) && (out != nullptr) && is_al(enc_h, 15U) && is_al(out, 15U);
    if (!ok) {
        return false;
    }
    const dim3 grid(static_cast<unsigned int>(batch), static_cast<unsigned int>(count));
    v71_gather_token_slice_h100_kernel<<<grid, kSliceThreads, 0U, stream>>>(
        enc_h,
        out,
        start_tok,
        count,
        width
    );
    return true;
}

bool try_launch_v71_scatter_add_token_slice_h100(
    const float* d_slice,
    float* d_enc_h,
    int batch,
    int start_tok,
    int count,
    int width,
    cudaStream_t stream
) {
    const bool ok = (batch > 0) && (count > 0) && (start_tok >= 0) &&
        (start_tok + count <= kTokenCount) && (width > 0) && ((width & 3) == 0) &&
        (d_slice != nullptr) && (d_enc_h != nullptr) && is_al(d_slice, 15U) && is_al(d_enc_h, 15U);
    if (!ok) {
        return false;
    }
    const dim3 grid(static_cast<unsigned int>(batch), static_cast<unsigned int>(count));
    v71_scatter_add_token_slice_h100_kernel<<<grid, kSliceThreads, 0U, stream>>>(
        d_slice,
        d_enc_h,
        start_tok,
        count,
        width
    );
    return true;
}

bool try_launch_v71_add_roles_f32_h100(
    float* x,
    const float* roles,
    int batch,
    int seq_len,
    int width,
    cudaStream_t stream
) {
    const bool ok = (batch > 0) && (seq_len > 0) && (seq_len <= 65535) && (width > 0) &&
        ((width & 3) == 0) && (x != nullptr) && (roles != nullptr) && is_al(x, 15U) &&
        is_al(roles, 15U);
    if (!ok) {
        return false;
    }
    const int target = std::max(256, query_cur_sm_count() * 12);
    const int gx = std::min(batch, std::max(1, (target + seq_len - 1) / seq_len));
    const dim3 grid(static_cast<unsigned int>(gx), static_cast<unsigned int>(seq_len));
    v71_add_roles_f32_h100_kernel<<<grid, kSliceThreads, 0U, stream>>>(
        x,
        roles,
        batch,
        seq_len,
        width
    );
    return true;
}

bool try_launch_v71_stem_roles_rmsnorm_fwd_h100(
    const StemRolesNormH100Views& v,
    cudaStream_t stream
) {
    const bool ok = (v.batch > 0) && (v.seq_len > 0) && (v.width > 0) && (v.width <= kW512) &&
        ((v.width & 3) == 0) && (v.stem_pre != nullptr) && (v.roles != nullptr) &&
        (v.v_bank0_bf16 != nullptr) && is_al(v.stem_pre, 15U) && is_al(v.roles, 15U) &&
        is_al(v.norm_gamma, 15U) && is_al(v.v_bank0_bf16, 7U);
    if (!ok) {
        return false;
    }
    const int total_rows = v.batch * v.seq_len;
    const int rb = (total_rows + kRmsFwdWarps - 1) / kRmsFwdWarps;
    const int cap = std::max(1, query_cur_sm_count() * 8);
    const unsigned int grid = static_cast<unsigned int>(std::min(rb, cap));
    v71_stem_roles_rmsnorm_fwd_h100_kernel<<<grid, kSliceThreads, 0U, stream>>>(v);
    return true;
}

}  // namespace hydra3::v71::kernels
