#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "detail/v8_mxfp8_sm120a_common.cuh"
#include "hydra3/kernels/v8_arch_dispatch.cuh"
#include "hydra3/kernels/v8_ffn_moe.cuh"

namespace hydra3::kernels::v8 {

namespace {

struct SwiGluFwdArgs {
    const __nv_bfloat16* gate_up;
    __nv_bfloat16* out_bf16_opt;
    std::uint8_t* out_fp8;
    std::uint8_t* out_ue8m0;
    std::uint32_t* gate4_exceed;
    int rows;
    int ff;
};

struct MoERouteArgs {
    const std::uint8_t* phase_id_b;
    const __nv_bfloat16* x_in;
    __nv_bfloat16* x_grouped_out;
    std::int32_t* perm_idx_out;
    std::int32_t* expert_offsets_out;
    int batch;
    int seq_len;
    int width;
    int num_experts;
};

struct MoECombineArgs {
    const __nv_bfloat16* a_in;
    const __nv_bfloat16* b_in;
    const std::int32_t* perm_idx;
    const float* alpha_b;
    __nv_bfloat16* out_a;
    __nv_bfloat16* out_b;
    int total_rows;
    int seq_len;
    int width;
};

template <int kScaleBlk, bool kTrackGate4>
__global__ __launch_bounds__(256, 6) void v8_swiglu_act_quant_fwd_kernel(SwiGluFwdArgs a) {
    static_assert(kScaleBlk == 32 || kScaleBlk == 128);
    detail::pdl_wait_dev();

    const int vecs_per_row = a.ff >> 3;
    const std::size_t total_vecs =
        static_cast<std::size_t>(a.rows) * static_cast<std::size_t>(vecs_per_row);
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * 256U + static_cast<std::size_t>(threadIdx.x);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const bool valid = (idx < total_vecs);

    float y[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float local_max = 0.0f;
    int row = 0;
    int col = 0;
    if (valid) {
        row = static_cast<int>(idx / static_cast<std::size_t>(vecs_per_row));
        col = static_cast<int>(
                  idx - static_cast<std::size_t>(row) * static_cast<std::size_t>(vecs_per_row)
              ) *
            8;
        const std::size_t row2_off =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(a.ff) * 2U;
        float g[8];
        float u[8];
        detail::load_bf16x8_floats(a.gate_up + row2_off + static_cast<std::size_t>(col), g);
        detail::load_bf16x8_floats(a.gate_up + row2_off + static_cast<std::size_t>(a.ff + col), u);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            y[i] = (g[i] * detail::fast_sigmoid_f32_dev(g[i])) * u[i];
            local_max = fmaxf(local_max, fabsf(y[i]));
        }
        if (a.out_bf16_opt != nullptr) {
            const std::size_t dst_off =
                static_cast<std::size_t>(row) * static_cast<std::size_t>(a.ff) +
                static_cast<std::size_t>(col);
            detail::store_bf16x8_floats(a.out_bf16_opt + dst_off, y);
        }
    }

    const float blk_max =
        (kScaleBlk == 32) ? detail::quad_max_f32(local_max) : detail::halfwarp_max_f32(local_max);
    const std::uint8_t ue8m0 = detail::ue8m0_from_amax_dev(blk_max, detail::kV8InvE4m3Max);
    const float inv_s = detail::ue8m0_inv_decode_f32_dev(ue8m0);
    const bool is_ldr = (kScaleBlk == 32) ? ((lane & 3) == 0) : ((lane & 15) == 0);
    if (valid) {
        const std::size_t dst_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(a.ff) +
            static_cast<std::size_t>(col);
        detail::store_fp8x8_dev<V8Fp8ElemType::E4M3>(a.out_fp8 + dst_off, inv_s, y);
        if (is_ldr) {
            const int nb = a.ff / kScaleBlk;
            a.out_ue8m0
                [static_cast<std::size_t>(row) * static_cast<std::size_t>(nb) +
                 static_cast<std::size_t>(col / kScaleBlk)] = ue8m0;
        }
    }
    if constexpr (kTrackGate4) {
        const unsigned int mask = __ballot_sync(
            detail::kV8FullWarpMask,
            valid && is_ldr && (blk_max > detail::kV8E4m3Max)
        );
        if (lane == 0 && mask != 0U && a.gate4_exceed != nullptr) {
            atomicAdd(a.gate4_exceed, static_cast<std::uint32_t>(__popc(mask)));
        }
    }
    detail::pdl_launch_dependents_dev();
}

__global__ __launch_bounds__(256, 5) void v8_swiglu_act_bwd_kernel(
    const __nv_bfloat16* __restrict__ d_out,
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ d_gate_up,
    int rows,
    int ff
) {
    detail::pdl_wait_dev();
    const int vecs_per_row = ff >> 3;
    const std::size_t total_vecs =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(vecs_per_row);
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * 256U + static_cast<std::size_t>(threadIdx.x);
    if (idx >= total_vecs) {
        return;
    }
    const int row = static_cast<int>(idx / static_cast<std::size_t>(vecs_per_row));
    const int col = static_cast<int>(
                        idx - static_cast<std::size_t>(row) * static_cast<std::size_t>(vecs_per_row)
                    ) *
        8;
    const std::size_t y_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(ff) +
        static_cast<std::size_t>(col);
    const std::size_t gu_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(ff) * 2U;

    float dy[8];
    float g[8];
    float u[8];
    float dg[8];
    float du[8];
    detail::load_bf16x8_floats(d_out + y_off, dy);
    detail::load_bf16x8_floats(gate_up + gu_off + static_cast<std::size_t>(col), g);
    detail::load_bf16x8_floats(gate_up + gu_off + static_cast<std::size_t>(ff + col), u);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float s = detail::fast_sigmoid_f32_dev(g[i]);
        dg[i] = dy[i] * u[i] * s * (1.0f + g[i] * (1.0f - s));
        du[i] = dy[i] * g[i] * s;
    }
    detail::store_bf16x8_floats(d_gate_up + gu_off + static_cast<std::size_t>(col), dg);
    detail::store_bf16x8_floats(d_gate_up + gu_off + static_cast<std::size_t>(ff + col), du);
    detail::pdl_launch_dependents_dev();
}

template <V8Fp8ElemType kElem>
__global__ __launch_bounds__(256, 6) void v8_quant_row_ue8m0_1x128_kernel(
    const __nv_bfloat16* __restrict__ src,
    std::uint8_t* __restrict__ dst_fp8,
    std::uint8_t* __restrict__ dst_ue8m0,
    int rows,
    int cols
) {
    detail::quant_row_vec8_dev<kElem, 128>(src, dst_fp8, dst_ue8m0, rows, cols);
}

template <V8Fp8ElemType kElem>
__global__ __launch_bounds__(256, 6) void v8_quant_row_ue8m0_1x32_kernel(
    const __nv_bfloat16* __restrict__ src,
    std::uint8_t* __restrict__ dst_fp8,
    std::uint8_t* __restrict__ dst_ue8m0,
    int rows,
    int cols
) {
    detail::quant_row_vec8_dev<kElem, 32>(src, dst_fp8, dst_ue8m0, rows, cols);
}

template <V8Fp8ElemType kElem, int kRowBlk, bool kTransposeCol>
__global__ __launch_bounds__(
    256,
    5
) void v8_quant_dual_row_col_ue8m0_kernel(QuantDualViews v, int rows, int cols) {
    constexpr float kInvMax =
        (kElem == V8Fp8ElemType::E4M3) ? detail::kV8InvE4m3Max : detail::kV8InvE5m2Max;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c_base = static_cast<int>(blockIdx.y) * 128;
    const int c_off = lane * 4;

    if constexpr (kTransposeCol || kRowBlk == 128) {
        constexpr int kBufBytes = kTransposeCol ? (128 * 136) : (8 * 128 * 4);
        __shared__ alignas(16) std::uint8_t s_buf[kBufBytes];
        auto* s_amax = reinterpret_cast<float*>(s_buf);
        const int r_tile = static_cast<int>(blockIdx.x);
        const int r_base = r_tile * 128;
        const int m_pad = ceil_align_int(rows, 128);
        float col_max[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int i = 0; i < 16; ++i) {
            const int rg = r_base + warp * 16 + i;
            float f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (rg < rows) {
                detail::load_bf16x4_floats(
                    v.src + static_cast<std::size_t>(rg) * static_cast<std::size_t>(cols) +
                        static_cast<std::size_t>(c_base + c_off),
                    f
                );
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                col_max[j] = fmaxf(col_max[j], fabsf(f[j]));
            }
            detail::emit_dual_row_fp8_x4_dev<kElem, kRowBlk>(
                v,
                f,
                rg,
                rows,
                cols,
                c_base + c_off,
                lane
            );
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s_amax[warp * 128 + c_off + j] = col_max[j];
        }
        __syncthreads();

        float col_inv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int cl = c_off + j;
            float cm = s_amax[cl];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                cm = fmaxf(cm, s_amax[w * 128 + cl]);
            }
            const std::uint8_t ue = detail::ue8m0_from_amax_dev(cm, kInvMax);
            col_inv[j] = detail::ue8m0_inv_decode_f32_dev(ue);
            if (warp == 0 && v.col_sf != nullptr) {
                if constexpr (kTransposeCol) {
                    v.col_sf
                        [static_cast<std::size_t>(c_base + cl) *
                             static_cast<std::size_t>(m_pad >> 7) +
                         static_cast<std::size_t>(r_tile)] = ue;
                } else {
                    v.col_sf
                        [static_cast<std::size_t>(r_tile) * static_cast<std::size_t>(cols) +
                         static_cast<std::size_t>(c_base + cl)] = ue;
                }
            }
        }
        if constexpr (kTransposeCol) {
            __syncthreads();
        }

        for (int i = 0; i < 16; ++i) {
            const int rl = warp * 16 + i;
            const int rg = r_base + rl;
            float f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (rg < rows) {
                detail::load_bf16x4_floats(
                    v.src + static_cast<std::size_t>(rg) * static_cast<std::size_t>(cols) +
                        static_cast<std::size_t>(c_base + c_off),
                    f
                );
                f[0] *= col_inv[0];
                f[1] *= col_inv[1];
                f[2] *= col_inv[2];
                f[3] *= col_inv[3];
            }
            if constexpr (kTransposeCol) {
                detail::store_fp8x4_dev<kElem>(s_buf + rl * 136 + c_off, 1.0f, f);
            } else {
                detail::store_fp8x4_dev<kElem>(
                    v.col_fp8 + static_cast<std::size_t>(rg) * static_cast<std::size_t>(cols) +
                        static_cast<std::size_t>(c_base + c_off),
                    1.0f,
                    f
                );
            }
        }
        if constexpr (kTransposeCol) {
            __syncthreads();

            for (int i = 0; i < 16; ++i) {
                const int cl = warp * 16 + i;
                const int rl0 = lane * 4;
                const std::uint32_t packed =
                    static_cast<std::uint32_t>(s_buf[(rl0 + 0) * 136 + cl]) |
                    (static_cast<std::uint32_t>(s_buf[(rl0 + 1) * 136 + cl]) << 8U) |
                    (static_cast<std::uint32_t>(s_buf[(rl0 + 2) * 136 + cl]) << 16U) |
                    (static_cast<std::uint32_t>(s_buf[(rl0 + 3) * 136 + cl]) << 24U);
                *reinterpret_cast<std::uint32_t*>(
                    v.col_fp8 +
                    static_cast<std::size_t>(c_base + cl) * static_cast<std::size_t>(m_pad) +
                    static_cast<std::size_t>(r_base + rl0)
                ) = packed;
            }
        }
    } else {
        __shared__ alignas(16) __nv_bfloat16 s_bf16[32][132];
        const int r_tile32 = static_cast<int>(blockIdx.x);
        const int r_base = r_tile32 * 32;

        for (int i = 0; i < 4; ++i) {
            const int rl = warp * 4 + i;
            const int rg = r_base + rl;
            float f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (rg < rows) {
                const __nv_bfloat16* src_p = v.src +
                    static_cast<std::size_t>(rg) * static_cast<std::size_t>(cols) +
                    static_cast<std::size_t>(c_base + c_off);
                *reinterpret_cast<uint2*>(&s_bf16[rl][c_off]) =
                    *reinterpret_cast<const uint2*>(src_p);
                detail::load_bf16x4_floats(src_p, f);
            } else {
                *reinterpret_cast<uint2*>(&s_bf16[rl][c_off]) = make_uint2(0U, 0U);
            }
            detail::emit_dual_row_fp8_x4_dev<kElem, kRowBlk>(
                v,
                f,
                rg,
                rows,
                cols,
                c_base + c_off,
                lane
            );
        }
        __syncthreads();

        if (tid < 128) {
            const int cl = tid;
            float cm = 0.0f;
#pragma unroll
            for (int rl = 0; rl < 32; ++rl) {
                cm = fmaxf(cm, fabsf(__bfloat162float(s_bf16[rl][cl])));
            }
            const std::uint8_t ue = detail::ue8m0_from_amax_dev(cm, kInvMax);
            const float inv_s = detail::ue8m0_inv_decode_f32_dev(ue);
            if (v.col_sf != nullptr) {
                v.col_sf
                    [static_cast<std::size_t>(r_tile32) * static_cast<std::size_t>(cols) +
                     static_cast<std::size_t>(c_base + cl)] = ue;
            }
            for (int rl = 0; rl < 32; ++rl) {
                v.col_fp8
                    [static_cast<std::size_t>(r_base + rl) * static_cast<std::size_t>(cols) +
                     static_cast<std::size_t>(c_base + cl)] =
                    detail::pack_fp8x1_dev<kElem>(__bfloat162float(s_bf16[rl][cl]) * inv_s);
            }
        }
    }
}

__global__ __launch_bounds__(256, 5) void v8_transpose_fp8_w_128x128_kernel(
    const std::uint8_t* __restrict__ w_nk,
    std::uint8_t* __restrict__ wt_kn,
    int n,
    int k
) {
    detail::transpose_fp8_128x128_cta_dev(w_nk, wt_kn, n, k);
}

__global__ __launch_bounds__(256, 6) void v8_det_phasemoe_route_gather_kernel(MoERouteArgs a) {
    constexpr int kMaxExperts = 8;
    __shared__ int s_warp_cnt[8][kMaxExperts];
    __shared__ int s_total_boards[kMaxExperts];
    __shared__ int s_offsets[kMaxExperts + 1];
    __shared__ int s_my_rank;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bid = static_cast<int>(blockIdx.x);
    const bool is_board_cta = (bid < a.batch);
    const int my_expert = is_board_cta ? static_cast<int>(a.phase_id_b[bid]) : (bid - a.batch);

    int local_cnt[kMaxExperts] = {0, 0, 0, 0, 0, 0, 0, 0};
    int local_rank = 0;
    for (int b = tid; b < a.batch; b += 256) {
        const int e = static_cast<int>(a.phase_id_b[b]);
        if (e >= 0 && e < a.num_experts) {
            ++local_cnt[e];
            if (is_board_cta && b < bid && e == my_expert) {
                ++local_rank;
            }
        }
    }
#pragma unroll
    for (int e = 0; e < kMaxExperts; ++e) {
        int c = local_cnt[e];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            c += __shfl_xor_sync(detail::kV8FullWarpMask, c, off);
        }
        if (lane == 0) {
            s_warp_cnt[warp][e] = c;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_rank += __shfl_xor_sync(detail::kV8FullWarpMask, local_rank, off);
    }
    if (tid == 0) {
        s_my_rank = 0;
    }
    __syncthreads();
    if (lane == 0 && local_rank > 0) {
        atomicAdd(&s_my_rank, local_rank);
    }
    if (tid < a.num_experts) {
        int tot = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot += s_warp_cnt[w][tid];
        }
        s_total_boards[tid] = tot;
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        s_offsets[0] = 0;
        for (int e = 0; e < a.num_experts; ++e) {
            acc += ceil_align_int(s_total_boards[e] * a.seq_len, 128);
            s_offsets[e + 1] = acc;
        }
        if (bid == 0 && a.expert_offsets_out != nullptr) {
            for (int e = 0; e <= a.num_experts; ++e) {
                a.expert_offsets_out[e] = static_cast<std::int32_t>(s_offsets[e]);
            }
        }
    }
    __syncthreads();

    const int vecs_per_row = a.width >> 3;
    if (is_board_cta) {
        const int dst_base = s_offsets[my_expert] + s_my_rank * a.seq_len;
        const int src_base = bid * a.seq_len;
        if (a.perm_idx_out != nullptr) {
            for (int t = tid; t < a.seq_len; t += 256) {
                a.perm_idx_out[src_base + t] = static_cast<std::int32_t>(dst_base + t);
            }
        }
        for (int vi = tid; vi < a.seq_len * vecs_per_row; vi += 256) {
            const int t = vi / vecs_per_row;
            const int col = (vi - t * vecs_per_row) * 8;
            *reinterpret_cast<uint4*>(
                a.x_grouped_out +
                static_cast<std::size_t>(dst_base + t) * static_cast<std::size_t>(a.width) +
                static_cast<std::size_t>(col)
            ) =
                *reinterpret_cast<const uint4*>(
                    a.x_in +
                    static_cast<std::size_t>(src_base + t) * static_cast<std::size_t>(a.width) +
                    static_cast<std::size_t>(col)
                );
        }
    } else if (my_expert < a.num_experts) {
        const int raw_end = s_offsets[my_expert] + s_total_boards[my_expert] * a.seq_len;
        const int pad_rows = s_offsets[my_expert + 1] - raw_end;
        for (int vi = tid; vi < pad_rows * vecs_per_row; vi += 256) {
            const int r = raw_end + vi / vecs_per_row;
            const int col = (vi % vecs_per_row) * 8;
            *reinterpret_cast<uint4*>(
                a.x_grouped_out + static_cast<std::size_t>(r) * static_cast<std::size_t>(a.width) +
                static_cast<std::size_t>(col)
            ) = make_uint4(0U, 0U, 0U, 0U);
        }
    }
}

__global__ __launch_bounds__(256, 6) void v8_det_phasemoe_combine_ramp_fwd_kernel(
    MoECombineArgs a
) {
    const int vecs_per_row = a.width >> 3;
    const std::size_t total_vecs =
        static_cast<std::size_t>(a.total_rows) * static_cast<std::size_t>(vecs_per_row);
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * 256U + static_cast<std::size_t>(threadIdx.x);
    if (idx >= total_vecs) {
        return;
    }
    const int row = static_cast<int>(idx / static_cast<std::size_t>(vecs_per_row));
    const int col = static_cast<int>(
                        idx - static_cast<std::size_t>(row) * static_cast<std::size_t>(vecs_per_row)
                    ) *
        8;
    const float alpha = a.alpha_b[row / a.seq_len];
    const int gr = static_cast<int>(a.perm_idx[row]);
    float s[8];
    float e[8];
    float y[8];
    const std::size_t r_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(a.width) +
        static_cast<std::size_t>(col);
    detail::load_bf16x8_floats(a.a_in + r_off, s);
    detail::load_bf16x8_floats(
        a.b_in + static_cast<std::size_t>(gr) * static_cast<std::size_t>(a.width) +
            static_cast<std::size_t>(col),
        e
    );
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        y[i] = fmaf(alpha, e[i], s[i]);
    }
    detail::store_bf16x8_floats(a.out_a + r_off, y);
}

// Caller contract: d_y_expert_grouped [M_total_pad128, width] MUST be zero-initialized
// before calling combine_ramp_bwd so padded expert rows [raw_end .. expert_offsets[e+1])
// stay zero and cannot pollute col_sf in downstream QuantDual / K-grouped dW.
__global__ __launch_bounds__(256, 6) void v8_det_phasemoe_combine_ramp_bwd_kernel(
    MoECombineArgs a
) {
    const int vecs_per_row = a.width >> 3;
    const std::size_t total_vecs =
        static_cast<std::size_t>(a.total_rows) * static_cast<std::size_t>(vecs_per_row);
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * 256U + static_cast<std::size_t>(threadIdx.x);
    if (idx >= total_vecs) {
        return;
    }
    const int row = static_cast<int>(idx / static_cast<std::size_t>(vecs_per_row));
    const int col = static_cast<int>(
                        idx - static_cast<std::size_t>(row) * static_cast<std::size_t>(vecs_per_row)
                    ) *
        8;
    const float alpha = a.alpha_b[row / a.seq_len];
    const int gr = static_cast<int>(a.perm_idx[row]);
    const std::size_t r_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(a.width) +
        static_cast<std::size_t>(col);
    if (a.out_a != nullptr) {
        *reinterpret_cast<uint4*>(a.out_a + r_off) =
            *reinterpret_cast<const uint4*>(a.a_in + r_off);
    }
    float d[8];
    detail::load_bf16x8_floats(a.a_in + r_off, d);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        d[i] *= alpha;
    }
    detail::store_bf16x8_floats(
        a.out_b + static_cast<std::size_t>(gr) * static_cast<std::size_t>(a.width) +
            static_cast<std::size_t>(col),
        d
    );
}

template <V8Fp8ElemType kElem, bool kTrans>
void dispatch_quant_dual(
    const QuantDualConfig& cfg,
    const QuantDualViews& v,
    dim3 grid,
    bool use_128_row,
    cudaStream_t stream
) {
    if (use_128_row) {
        v8_quant_dual_row_col_ue8m0_kernel<kElem, 128, kTrans>
            <<<grid, 256U, 0, stream>>>(v, cfg.rows, cfg.cols);
    } else {
        v8_quant_dual_row_col_ue8m0_kernel<kElem, 32, kTrans>
            <<<grid, 256U, 0, stream>>>(v, cfg.rows, cfg.cols);
    }
}

}  // namespace

void launch_v8_swiglu_act_quant_fwd(
    const SwiGluQuantConfig& cfg,
    const __nv_bfloat16* gate_up,
    __nv_bfloat16* out_bf16_opt,
    std::uint8_t* out_fp8,
    std::uint8_t* out_ue8m0,
    std::uint32_t* gate4_exceed,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || cfg.ff <= 0) {
        return;
    }
    const std::size_t n_vec =
        static_cast<std::size_t>(cfg.rows) * static_cast<std::size_t>(cfg.ff >> 3);
    const dim3 grid(static_cast<unsigned int>((n_vec + 255U) / 256U));
    const SwiGluFwdArgs
        args{gate_up, out_bf16_opt, out_fp8, out_ue8m0, gate4_exceed, cfg.rows, cfg.ff};
    const bool use_128 = (cfg.scale_mode == V8Fp8ScaleGranularity::Block1x128Parity) ||
        (query_v8_device_caps().arch == V8Arch::Sm90a);
    if (use_128) {
        if (cfg.track_gate4_exceedance) {
            v8_swiglu_act_quant_fwd_kernel<128, true><<<grid, 256U, 0, stream>>>(args);
        } else {
            v8_swiglu_act_quant_fwd_kernel<128, false><<<grid, 256U, 0, stream>>>(args);
        }
    } else if (cfg.track_gate4_exceedance) {
        v8_swiglu_act_quant_fwd_kernel<32, true><<<grid, 256U, 0, stream>>>(args);
    } else {
        v8_swiglu_act_quant_fwd_kernel<32, false><<<grid, 256U, 0, stream>>>(args);
    }
}

void launch_v8_swiglu_act_bwd(
    int rows,
    int ff,
    const __nv_bfloat16* d_out,
    const __nv_bfloat16* gate_up,
    __nv_bfloat16* d_gate_up,
    cudaStream_t stream
) {
    if (rows <= 0 || ff <= 0) {
        return;
    }
    const std::size_t n_vec = static_cast<std::size_t>(rows) * static_cast<std::size_t>(ff >> 3);
    const dim3 grid(static_cast<unsigned int>((n_vec + 255U) / 256U));
    v8_swiglu_act_bwd_kernel<<<grid, 256U, 0, stream>>>(d_out, gate_up, d_gate_up, rows, ff);
}

void launch_v8_quant_row_ue8m0(
    int rows,
    int cols,
    V8Fp8ScaleGranularity mode,
    V8Fp8ElemType dst_type,
    const __nv_bfloat16* src,
    std::uint8_t* dst_fp8,
    std::uint8_t* dst_ue8m0,
    cudaStream_t stream
) {
    if (rows <= 0 || cols <= 0) {
        return;
    }
    const std::size_t n_vec = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols >> 3);
    const dim3 grid(static_cast<unsigned int>((n_vec + 255U) / 256U));
    const bool use_128 = (mode == V8Fp8ScaleGranularity::Block1x128Parity) ||
        (query_v8_device_caps().arch == V8Arch::Sm90a);
    if (use_128) {
        if (dst_type == V8Fp8ElemType::E4M3) {
            v8_quant_row_ue8m0_1x128_kernel<V8Fp8ElemType::E4M3>
                <<<grid, 256U, 0, stream>>>(src, dst_fp8, dst_ue8m0, rows, cols);
        } else {
            v8_quant_row_ue8m0_1x128_kernel<V8Fp8ElemType::E5M2>
                <<<grid, 256U, 0, stream>>>(src, dst_fp8, dst_ue8m0, rows, cols);
        }
    } else if (dst_type == V8Fp8ElemType::E4M3) {
        v8_quant_row_ue8m0_1x32_kernel<V8Fp8ElemType::E4M3>
            <<<grid, 256U, 0, stream>>>(src, dst_fp8, dst_ue8m0, rows, cols);
    } else {
        v8_quant_row_ue8m0_1x32_kernel<V8Fp8ElemType::E5M2>
            <<<grid, 256U, 0, stream>>>(src, dst_fp8, dst_ue8m0, rows, cols);
    }
}

void launch_v8_quant_dual_row_col_ue8m0(
    const QuantDualConfig& cfg,
    const QuantDualViews& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || cfg.cols <= 0) {
        return;
    }
    const bool use_128_row = (cfg.mode == V8Fp8ScaleGranularity::Block1x128Parity) ||
        (query_v8_device_caps().arch == V8Arch::Sm90a);
    const bool col_tile_128 = cfg.transpose_col_out || use_128_row;
    const int m_pad =
        detail::compute_quant_dual_padded_rows(cfg.rows, cfg.transpose_col_out, use_128_row);
    const dim3 grid(
        static_cast<unsigned int>(m_pad / (col_tile_128 ? 128 : 32)),
        static_cast<unsigned int>(cfg.cols / 128)
    );
    if (cfg.transpose_col_out) {
        if (cfg.dst_type == V8Fp8ElemType::E4M3) {
            dispatch_quant_dual<V8Fp8ElemType::E4M3, true>(cfg, v, grid, use_128_row, stream);
        } else {
            dispatch_quant_dual<V8Fp8ElemType::E5M2, true>(cfg, v, grid, use_128_row, stream);
        }
    } else if (cfg.dst_type == V8Fp8ElemType::E4M3) {
        dispatch_quant_dual<V8Fp8ElemType::E4M3, false>(cfg, v, grid, use_128_row, stream);
    } else {
        dispatch_quant_dual<V8Fp8ElemType::E5M2, false>(cfg, v, grid, use_128_row, stream);
    }
}

void launch_v8_transpose_fp8_w_128x128(
    int n,
    int k,
    const std::uint8_t* w_nk,
    std::uint8_t* wt_kn,
    cudaStream_t stream
) {
    if (n <= 0 || k <= 0) {
        return;
    }
    const dim3 grid(static_cast<unsigned int>(n / 128), static_cast<unsigned int>(k / 128));
    v8_transpose_fp8_w_128x128_kernel<<<grid, 256U, 0, stream>>>(w_nk, wt_kn, n, k);
}

void launch_v8_det_phasemoe_route_gather(
    const DetPhaseMoEConfig& cfg,
    const std::uint8_t* phase_id_b,
    const __nv_bfloat16* x_in,
    __nv_bfloat16* x_grouped_out,
    std::int32_t* perm_idx_out,
    std::int32_t* expert_offsets_out,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.num_experts <= 0) {
        return;
    }
    const dim3 grid(static_cast<unsigned int>(cfg.batch + cfg.num_experts));
    const MoERouteArgs args{
        phase_id_b,
        x_in,
        x_grouped_out,
        perm_idx_out,
        expert_offsets_out,
        cfg.batch,
        cfg.seq_len,
        cfg.width,
        cfg.num_experts
    };
    v8_det_phasemoe_route_gather_kernel<<<grid, 256U, 0, stream>>>(args);
}

void launch_v8_det_phasemoe_combine_ramp_fwd(
    const DetPhaseMoEConfig& cfg,
    const __nv_bfloat16* y_shared,
    const __nv_bfloat16* y_expert_grouped,
    const std::int32_t* perm_idx,
    const float* turn_ramp_alpha_b,
    __nv_bfloat16* y_out,
    cudaStream_t stream
) {
    const int total_rows = cfg.batch * cfg.seq_len;
    if (total_rows <= 0 || cfg.width <= 0) {
        return;
    }
    const std::size_t n_vec =
        static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cfg.width >> 3);
    const dim3 grid(static_cast<unsigned int>((n_vec + 255U) / 256U));
    const MoECombineArgs args{
        y_shared,
        y_expert_grouped,
        perm_idx,
        turn_ramp_alpha_b,
        y_out,
        nullptr,
        total_rows,
        cfg.seq_len,
        cfg.width
    };
    v8_det_phasemoe_combine_ramp_fwd_kernel<<<grid, 256U, 0, stream>>>(args);
}

void launch_v8_det_phasemoe_combine_ramp_bwd(
    const DetPhaseMoEConfig& cfg,
    const __nv_bfloat16* d_y,
    const std::int32_t* perm_idx,
    const float* turn_ramp_alpha_b,
    __nv_bfloat16* d_y_shared,
    __nv_bfloat16* d_y_expert_grouped,
    cudaStream_t stream
) {
    const int total_rows = cfg.batch * cfg.seq_len;
    if (total_rows <= 0 || cfg.width <= 0) {
        return;
    }
    const std::size_t n_vec =
        static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cfg.width >> 3);
    const dim3 grid(static_cast<unsigned int>((n_vec + 255U) / 256U));
    const MoECombineArgs args{
        d_y,
        nullptr,
        perm_idx,
        turn_ramp_alpha_b,
        d_y_shared,
        d_y_expert_grouped,
        total_rows,
        cfg.seq_len,
        cfg.width
    };
    v8_det_phasemoe_combine_ramp_bwd_kernel<<<grid, 256U, 0, stream>>>(args);
}

void launch_v8_fp8_gemm_fwd_or_dx(const Fp8GemmConfig& cfg, const Fp8GemmViews& v, cudaStream_t s) {
    switch (query_v8_device_caps().arch) {
        case V8Arch::Sm90a:
            detail::launch_v8_fp8_gemm_1d2d_sm90a(cfg, v, s);
            return;
        case V8Arch::Sm120a:
            detail::launch_v8_mxfp8_gemm_fwd_dx_sm120a(cfg, v, s);
            return;
        default:
            throw std::runtime_error("v8 FP8 GEMM fwd/dx requires sm_90a or sm_120a");
    }
}

void launch_v8_fp8_gemm_dw(const Fp8GemmConfig& cfg, const Fp8GemmViews& v, cudaStream_t stream) {
    switch (query_v8_device_caps().arch) {
        case V8Arch::Sm90a:
            detail::launch_v8_fp8_gemm_1d1d_dw_sm90a(cfg, v, stream);
            return;
        case V8Arch::Sm120a:
            detail::launch_v8_mxfp8_gemm_dw_sm120a(cfg, v, stream);
            return;
        default:
            throw std::runtime_error("v8 FP8 GEMM dW requires sm_90a or sm_120a");
    }
}

void launch_v8_fp8_m_grouped_gemm(
    const Fp8GemmConfig& cfg,
    const Fp8GemmViews& v,
    const std::int32_t* expert_offsets,
    int num_experts,
    cudaStream_t stream
) {
    switch (query_v8_device_caps().arch) {
        case V8Arch::Sm90a:
            detail::launch_v8_fp8_m_grouped_gemm_1d2d_sm90a(
                cfg,
                v,
                expert_offsets,
                num_experts,
                stream
            );
            return;
        case V8Arch::Sm120a:
            detail::launch_v8_mxfp8_m_grouped_gemm_sm120a(
                cfg,
                v,
                expert_offsets,
                num_experts,
                stream
            );
            return;
        default:
            throw std::runtime_error("v8 FP8 M-grouped GEMM requires sm_90a or sm_120a");
    }
}

void launch_v8_fp8_k_grouped_gemm_dw(
    const Fp8GemmConfig& cfg,
    const Fp8GemmViews& v,
    const std::int32_t* expert_offsets,
    int num_experts,
    cudaStream_t stream
) {
    switch (query_v8_device_caps().arch) {
        case V8Arch::Sm90a:
            detail::launch_v8_fp8_k_grouped_gemm_1d1d_dw_sm90a(
                cfg,
                v,
                expert_offsets,
                num_experts,
                stream
            );
            return;
        case V8Arch::Sm120a:
            detail::launch_v8_mxfp8_k_grouped_gemm_dw_sm120a(
                cfg,
                v,
                expert_offsets,
                num_experts,
                stream
            );
            return;
        default:
            throw std::runtime_error("v8 FP8 K-grouped dW GEMM requires sm_90a or sm_120a");
    }
}

}  // namespace hydra3::kernels::v8
