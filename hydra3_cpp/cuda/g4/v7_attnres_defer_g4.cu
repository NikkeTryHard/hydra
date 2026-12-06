#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>

#include "detail/v7_attnres_defer_g4_common.cuh"
#include "hydra3/g4_profile.hpp"
#include "hydra3/kernels/g4/v7_attnres_defer_g4.cuh"

namespace hydra3::kernels {

using namespace detail;

namespace {

// Every defer instantiation stages >= 21.8 KiB SMEM (and kN >= 4 exceeds 99 KiB
// at 4 blocks/SM), so 3 blocks/SM is the exact 1-wave persistent grid and gives
// 168 regs/thread headroom (zero spill on both CUDA 13.0 and CUDA 13.5).
constexpr int kExactDeferMinBlocks = 3;

template <int kN, bool kOverwriteTop, int kExtTopCnt>
__global__ __launch_bounds__(128, kExactDeferMinBlocks) void attnres_bwd_exact_defer_g4_kernel(
    AttnResBwdDeferG4Params a
) {
    constexpr float kInvW = 1.0f / 512.0f;
    constexpr int kTop = kN - 1;
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int col = lane * 16, row_stride = static_cast<int>(gridDim.x) * 4;

    union WorkSmem {
        uint4 src[4U][static_cast<std::size_t>(kN)][2U][32U];
        float ep[4U][16U][33U];
    };

    __shared__ WorkSmem s_work;
    __shared__ BgSmem<true> s_bg;
    __shared__ const __nv_bfloat16 *s_ptrs[5U], *s_ext_dh[2U], *s_ext_q[2U];
    __shared__ const float *s_ext_a[2U], *s_ext_dr[2U], *s_ext_c[2U];
    __shared__ float s_a[4U][static_cast<std::size_t>(kN)], s_r[4U][static_cast<std::size_t>(kN)];
    __shared__ float s_s[4U][static_cast<std::size_t>(kN)], s_ds[4U][static_cast<std::size_t>(kN)];
    __shared__ float s_dz[4U][8U], s_max[4U], s_inv_scale;

    if (tid == 0) {
        unroll_k<0, kN>([&](auto k_tag) {
            s_ptrs[k_tag.value] = a.sources.ptr[k_tag.value];
        });
        unroll_k<0, kExtTopCnt>([&](auto d_tag) {
            constexpr int d = decltype(d_tag)::value;
            s_ext_dh[d] = a.ext_dh[d];
            s_ext_q[d] = a.ext_query[d];
            s_ext_a[d] = a.ext_alpha[d];
            s_ext_dr[d] = a.ext_dr[d];
            s_ext_c[d] = a.ext_c[d];
        });
        s_inv_scale = (a.next_fp8_e5m2 != nullptr) ? __ldg(a.next_d_inv_scale) : 0.0f;
    }
    for (int j = 0; j < 16; ++j) {
        s_bg.buf[warp][j][lane] = 0.0f;
    }
    __syncthreads();
    pdl_wait();

    DeferRegAcc<16U> dg{}, db{}, dq{};
    float local_max = 0.0f;
    const int heads = (a.gate_dz != nullptr) ? a.heads : 0;
    const bool has_fp8 = (a.next_fp8_e5m2 != nullptr);
    const bool has_bgrad = (a.next_bgrad_f32 != nullptr);

#pragma unroll 1
    for (int row = static_cast<int>(blockIdx.x) * 4 + warp; row < a.rows; row += row_stride) {
        const std::size_t rc = static_cast<std::size_t>(row) * 512U + static_cast<std::size_t>(col);
        if (lane < kN) {
            const std::size_t st =
                static_cast<std::size_t>(row) * 5U + static_cast<std::size_t>(lane);
            s_a[warp][lane] = __ldg(a.alpha + st);
            s_r[warp][lane] = __ldg(a.rms_inv + st);
        }
        if (heads > 0 && lane < heads) {
            s_dz[warp][lane] = __ldg(a.gate_dz + static_cast<std::size_t>(row) * heads + lane);
        }
        __syncwarp();

        const Bf16x8 q0 = defer_ldg_bf16x8(a.query + col);
        const Bf16x8 q1 = defer_ldg_bf16x8(a.query + col + 8);
        const Bf16x16 xv = defer_stage_sources_and_qdot<kN, kN>(
            s_ptrs,
            s_work.src,
            q0,
            q1,
            s_a,
            s_r,
            s_s,
            rc,
            warp,
            lane
        );
        const Bf16x16 dy_ar = defer_compute_ln_bwd_dy_ar(
            xv,
            a.dy_ln,
            a.ln_gamma,
            __ldg(a.ln_mean + row),
            __ldg(a.ln_rstd + row),
            a.d_res_in,
            s_dz[warp],
            a.w_gate,
            heads,
            rc,
            col,
            dg,
            db
        );
        store_bf16x16_stream(a.d_h_out + rc, dy_ar);
        defer_compute_softmax_bwd<kN, kN>(dy_ar, s_work.src, s_a, s_ds, warp, lane);

        for (int k = 0; k < kTop; ++k) {
            const float rk = s_r[warp][k], dr = s_ds[warp][k] * rk;
            const float srw = s_s[warp][k] * rk * kInvW;
            if (lane == k) {
                const std::size_t off =
                    static_cast<std::size_t>(row) * 4U + static_cast<std::size_t>(k);
                a.d_dr_out[off] = dr;
                a.d_c_out[off] = dr * srw;
            }
            if (dr != 0.0f) {
                defer_fma8_arr(defer_load_smem_bf16x8(s_work.src[warp][k], 0, lane), dr, dq.v);
                defer_fma8_arr(defer_load_smem_bf16x8(s_work.src[warp][k], 1, lane), dr, dq.v + 8);
            }
        }
        {
            const float rk = s_r[warp][kTop], ak = s_a[warp][kTop], dr = s_ds[warp][kTop] * rk;
            const Bf16x8 v0 = defer_load_smem_bf16x8(s_work.src[warp][kTop], 0, lane);
            const Bf16x8 v1 = defer_load_smem_bf16x8(s_work.src[warp][kTop], 1, lane);
            float pf[16]{};
            if constexpr (!kOverwriteTop) {
                defer_fma16_arr(load_bf16x16_evict_last(a.d_top_out + rc), 1.0f, pf);
            }
            defer_fma8_arr(v0, dr, dq.v);
            defer_fma8_arr(v1, dr, dq.v + 8);
            defer_fma16_arr(dy_ar, ak, pf);
            defer_fma8_arr(q0, dr, pf);
            defer_fma8_arr(q1, dr, pf + 8);
            float c_sum = dr * (s_s[warp][kTop] * rk * kInvW);
            unroll_k<0, kExtTopCnt>([&](auto d_tag) {
                constexpr int d = decltype(d_tag)::value;
                const std::size_t st4 = static_cast<std::size_t>(row) * 4U + kTop;
                const std::size_t st5 = static_cast<std::size_t>(row) * 5U + kTop;
                const float ed_dr = __ldg(s_ext_dr[d] + st4);
                c_sum += __ldg(s_ext_c[d] + st4);
                defer_fma16_arr(load_bf16x16_stream(s_ext_dh[d] + rc), __ldg(s_ext_a[d] + st5), pf);
                defer_fma8_arr(defer_ldg_bf16x8(s_ext_q[d] + col), ed_dr, pf);
                defer_fma8_arr(defer_ldg_bf16x8(s_ext_q[d] + col + 8), ed_dr, pf + 8);
            });
            defer_fma8_arr(v0, -c_sum, pf);
            defer_fma8_arr(v1, -c_sum, pf + 8);
            store_bf16x16_evict_last(
                a.d_top_out + rc,
                {defer_pack8_arr(pf), defer_pack8_arr(pf + 8)}
            );
            defer_emit_fp8_e5m2_and_bgrad<true>(
                pf,
                s_inv_scale,
                has_fp8,
                has_bgrad,
                a.next_fp8_e5m2,
                rc,
                s_bg,
                warp,
                lane,
                local_max
            );
        }
        __syncwarp();
    }

    defer_finish_bgrad_and_amax<true>(
        s_bg,
        s_max,
        tid,
        lane,
        has_fp8,
        has_bgrad,
        local_max,
        a.next_d_amax_cur,
        a.next_bgrad_f32
    );
    defer_flush_reg16(s_work.ep, tid, warp, lane, a.d_ln_gamma_f32, dg);
    defer_flush_reg16(s_work.ep, tid, warp, lane, a.d_ln_beta_f32, db);
    defer_flush_reg16(s_work.ep, tid, warp, lane, a.d_query_f32, dq);
}

template <int kN, int kDeferCnt>
constexpr int exact_flush_min_blocks() noexcept {
    return (kN + kDeferCnt <= 7) ? 3 : 2;
}

template <int kN, int kDeferCnt, bool kOverwrite>
__global__ __launch_bounds__(
    128,
    exact_flush_min_blocks<kN, kDeferCnt>()
) void attnres_bwd_exact_flush_g4_kernel(AttnResBwdFlushG4Params a) {
    constexpr float kInvW = 1.0f / 512.0f;
    constexpr int kBufCnt = kN + kDeferCnt;
    constexpr bool kPerWarpBg = (kBufCnt <= 6);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int col = lane * 16, row_stride = static_cast<int>(gridDim.x) * 4;

    union WorkSmem {
        uint4 src_dh[4U][static_cast<std::size_t>(kBufCnt)][2U][32U];
        float ep[4U][16U][33U];
    };

    __shared__ WorkSmem s_work;
    __shared__ BgSmem<kPerWarpBg> s_bg;
    __shared__ const __nv_bfloat16 *s_ptrs[5U], *s_dh_ptrs[4U], *s_def_q[4U];
    __shared__ __nv_bfloat16* ds_ptrs[5U];
    __shared__ float s_a[4U][static_cast<std::size_t>(kN)], s_r[4U][static_cast<std::size_t>(kN)];
    __shared__ float s_s[4U][static_cast<std::size_t>(kN)], s_ds[4U][static_cast<std::size_t>(kN)];
    __shared__ float s_da[4U][static_cast<std::size_t>(kDeferCnt)][static_cast<std::size_t>(kN)];
    __shared__ float s_ddr[4U][static_cast<std::size_t>(kDeferCnt)][static_cast<std::size_t>(kN)];
    __shared__ float s_dc[4U][static_cast<std::size_t>(kDeferCnt)][static_cast<std::size_t>(kN)];
    __shared__ float s_dz[4U][8U], s_max[4U], s_inv_scale;

    if (tid == 0) {
        unroll_k<0, kN>([&](auto k_tag) {
            s_ptrs[k_tag.value] = a.sources.ptr[k_tag.value];
            ds_ptrs[k_tag.value] = a.d_sources_bf16.ptr[k_tag.value];
        });
        unroll_k<0, kDeferCnt>([&](auto d_tag) {
            s_dh_ptrs[d_tag.value] = a.def_dh[d_tag.value];
            s_def_q[d_tag.value] = a.def_query[d_tag.value];
        });
        s_inv_scale = (a.next_fp8_e5m2 != nullptr) ? __ldg(a.next_d_inv_scale) : 0.0f;
    }
    if constexpr (kPerWarpBg) {
        for (int j = 0; j < 16; ++j) {
            s_bg.buf[warp][j][lane] = 0.0f;
        }
    } else {
        for (int j = warp; j < 16; j += 4) {
            s_bg.buf[0][j][lane] = 0.0f;
        }
    }
    __syncthreads();
    pdl_wait();

    DeferRegAcc<16U> dg{}, db{}, dq{};
    float local_max = 0.0f;
    const int heads = (a.gate_dz != nullptr) ? a.heads : 0;
    const bool has_fp8 = (a.next_fp8_e5m2 != nullptr);
    const bool has_bgrad = (a.next_bgrad_f32 != nullptr);

#pragma unroll 1
    for (int row = static_cast<int>(blockIdx.x) * 4 + warp; row < a.rows; row += row_stride) {
        const std::size_t rc = static_cast<std::size_t>(row) * 512U + static_cast<std::size_t>(col);
        if (lane < kN) {
            const std::size_t st5 =
                static_cast<std::size_t>(row) * 5U + static_cast<std::size_t>(lane);
            const std::size_t st4 =
                static_cast<std::size_t>(row) * 4U + static_cast<std::size_t>(lane);
            s_a[warp][lane] = __ldg(a.alpha + st5);
            s_r[warp][lane] = __ldg(a.rms_inv + st5);
            unroll_k<0, kDeferCnt>([&](auto d_tag) {
                constexpr int d = decltype(d_tag)::value;
                s_da[warp][d][lane] = __ldg(a.def_alpha[d] + st5);
                s_ddr[warp][d][lane] = __ldg(a.def_dr[d] + st4);
                s_dc[warp][d][lane] = __ldg(a.def_c[d] + st4);
            });
        }
        if (heads > 0 && lane < heads) {
            s_dz[warp][lane] = __ldg(a.gate_dz + static_cast<std::size_t>(row) * heads + lane);
        }
        __syncwarp();

        unroll_k<0, kDeferCnt>([&](auto d_tag) {
            constexpr int d = decltype(d_tag)::value;
            const Bf16x16 dh_d = load_bf16x16_stream(s_dh_ptrs[d] + rc);
            defer_store_smem_bf16x8(s_work.src_dh[warp][kN + d], 0, lane, dh_d.lo);
            defer_store_smem_bf16x8(s_work.src_dh[warp][kN + d], 1, lane, dh_d.hi);
        });

        const Bf16x8 q0 = defer_ldg_bf16x8(a.query + col);
        const Bf16x8 q1 = defer_ldg_bf16x8(a.query + col + 8);
        const Bf16x16 xv = defer_stage_sources_and_qdot<kN, kBufCnt>(
            s_ptrs,
            s_work.src_dh,
            q0,
            q1,
            s_a,
            s_r,
            s_s,
            rc,
            warp,
            lane
        );
        const Bf16x16 dy_ar = defer_compute_ln_bwd_dy_ar(
            xv,
            a.dy_ln,
            a.ln_gamma,
            __ldg(a.ln_mean + row),
            __ldg(a.ln_rstd + row),
            a.d_res_in,
            s_dz[warp],
            a.w_gate,
            heads,
            rc,
            col,
            dg,
            db
        );
        defer_compute_softmax_bwd<kN, kBufCnt>(dy_ar, s_work.src_dh, s_a, s_ds, warp, lane);

#pragma unroll 1
        for (int k = 0; k < kN; ++k) {
            const float rk = s_r[warp][k], ak = s_a[warp][k], dr = s_ds[warp][k] * rk;
            const bool is_last = (k == kN - 1);
            __nv_bfloat16* const dst = ds_ptrs[k];
            const Bf16x8 v0 = defer_load_smem_bf16x8(s_work.src_dh[warp][k], 0, lane);
            const Bf16x8 v1 = defer_load_smem_bf16x8(s_work.src_dh[warp][k], 1, lane);

            float acc[16]{};
            if constexpr (!kOverwrite) {
                const Bf16x16 prev =
                    is_last ? load_bf16x16_evict_last(dst + rc) : load_bf16x16_stream(dst + rc);
                defer_fma16_arr(prev, 1.0f, acc);
            }
            defer_fma8_arr(v0, dr, dq.v);
            defer_fma8_arr(v1, dr, dq.v + 8);
            defer_fma16_arr(dy_ar, ak, acc);
            defer_fma8_arr(q0, dr, acc);
            defer_fma8_arr(q1, dr, acc + 8);

            float c_sum = dr * (s_s[warp][k] * rk * kInvW);
#pragma unroll 1
            for (int d = 0; d < kDeferCnt; ++d) {
                const float ad = s_da[warp][d][k], drd = s_ddr[warp][d][k];
                c_sum += s_dc[warp][d][k];
                defer_fma8_arr(
                    defer_load_smem_bf16x8(s_work.src_dh[warp][kN + d], 0, lane),
                    ad,
                    acc
                );
                defer_fma8_arr(
                    defer_load_smem_bf16x8(s_work.src_dh[warp][kN + d], 1, lane),
                    ad,
                    acc + 8
                );
                defer_fma8_arr(defer_ldg_bf16x8(s_def_q[d] + col), drd, acc);
                defer_fma8_arr(defer_ldg_bf16x8(s_def_q[d] + col + 8), drd, acc + 8);
            }
            defer_fma8_arr(v0, -c_sum, acc);
            defer_fma8_arr(v1, -c_sum, acc + 8);

            const Bf16x16 out_v{defer_pack8_arr(acc), defer_pack8_arr(acc + 8)};
            if (is_last) {
                store_bf16x16_evict_last(dst + rc, out_v);
                defer_emit_fp8_e5m2_and_bgrad<kPerWarpBg>(
                    acc,
                    s_inv_scale,
                    has_fp8,
                    has_bgrad,
                    a.next_fp8_e5m2,
                    rc,
                    s_bg,
                    warp,
                    lane,
                    local_max
                );
            } else {
                store_bf16x16_stream(dst + rc, out_v);
            }
        }
        __syncwarp();
    }

    defer_finish_bgrad_and_amax<kPerWarpBg>(
        s_bg,
        s_max,
        tid,
        lane,
        has_fp8,
        has_bgrad,
        local_max,
        a.next_d_amax_cur,
        a.next_bgrad_f32
    );
    defer_flush_reg16(s_work.ep, tid, warp, lane, a.d_ln_gamma_f32, dg);
    defer_flush_reg16(s_work.ep, tid, warp, lane, a.d_ln_beta_f32, db);
    defer_flush_reg16(s_work.ep, tid, warp, lane, a.d_query_f32, dq);
}

void ensure_defer_g4_carveout(cudaStream_t stream) noexcept {
    static std::atomic<bool> configured{false};
    if (configured.load(std::memory_order_acquire) || attnres_stream_is_capturing(stream)) {
        return;
    }
    static std::once_flag once;
    std::call_once(once, []() {
        const void* fns[7] = {
            reinterpret_cast<const void*>(attnres_bwd_exact_defer_g4_kernel<5, true, 0>),
            reinterpret_cast<const void*>(attnres_bwd_exact_defer_g4_kernel<5, false, 0>),
            reinterpret_cast<const void*>(attnres_bwd_exact_defer_g4_kernel<4, true, 2>),
            reinterpret_cast<const void*>(attnres_bwd_exact_defer_g4_kernel<4, false, 0>),
            reinterpret_cast<const void*>(attnres_bwd_exact_defer_g4_kernel<3, false, 0>),
            reinterpret_cast<const void*>(attnres_bwd_exact_flush_g4_kernel<3, 4, true>),
            reinterpret_cast<const void*>(attnres_bwd_exact_flush_g4_kernel<2, 1, false>),
        };
        for (const void* fn : fns) {
            set_preferred_smem_carveout(fn, 100);
        }
        configured.store(true, std::memory_order_release);
    });
}

template <typename Params>
bool valid_common_ar(const Params& p) noexcept {
    const bool has_gate = (p.gate_dz != nullptr);
    const bool has_fp8 = (p.next_fp8_e5m2 != nullptr);
    if ((has_gate && (p.w_gate == nullptr || p.heads <= 0 || p.heads > 8)) ||
        (has_fp8 && p.next_d_inv_scale == nullptr) || p.dy_ln == nullptr || p.ln_gamma == nullptr ||
        p.ln_mean == nullptr || p.ln_rstd == nullptr || p.query == nullptr || p.alpha == nullptr ||
        p.rms_inv == nullptr) {
        return false;
    }
    bool aligned = ptr_aligned32(p.dy_ln) && ptr_aligned32(p.d_res_in) &&
        ptr_aligned16(p.ln_gamma) && ptr_aligned16(p.query) && ptr_aligned16(p.next_fp8_e5m2) &&
        (!has_gate || ptr_aligned16(p.w_gate));
    for (int i = 0; i < p.num_sources; ++i) {
        aligned = aligned && (p.sources.ptr[i] != nullptr) && ptr_aligned32(p.sources.ptr[i]);
    }
    return aligned;
}

template <int kN, bool kOw, int kExt>
bool launch_defer_inst(const AttnResBwdDeferG4Params& p, cudaStream_t stream) {
    const unsigned int need = (static_cast<unsigned int>(p.rows) + 3U) / 4U;
    const unsigned int cap =
        query_device_profile().sm_grid(static_cast<unsigned int>(kExactDeferMinBlocks));
    return launch_kernel_pdl(
               (need < cap) ? need : cap,
               128U,
               0U,
               stream,
               attnres_bwd_exact_defer_g4_kernel<kN, kOw, kExt>,
               p
           ) == cudaSuccess;
}

template <int kN, int kDef, bool kOw>
bool launch_flush_inst(const AttnResBwdFlushG4Params& p, cudaStream_t stream) {
    const unsigned int need = (static_cast<unsigned int>(p.rows) + 3U) / 4U;
    const unsigned int cap = query_device_profile().sm_grid(
        static_cast<unsigned int>(exact_flush_min_blocks<kN, kDef>())
    );
    return launch_kernel_pdl(
               (need < cap) ? need : cap,
               128U,
               0U,
               stream,
               attnres_bwd_exact_flush_g4_kernel<kN, kDef, kOw>,
               p
           ) == cudaSuccess;
}

}  // namespace

bool launch_ln_bwd_attnres_bwd_defer_w512_g4(
    const AttnResBwdDeferG4Params& p,
    cudaStream_t stream
) {
    if (!valid_common_ar(p) || p.d_h_out == nullptr || p.d_dr_out == nullptr ||
        p.d_c_out == nullptr || p.d_top_out == nullptr || !ptr_aligned32(p.d_h_out) ||
        !ptr_aligned32(p.d_top_out)) {
        return false;
    }
    for (int d = 0; d < p.ext_top_cnt; ++d) {
        if (p.ext_dh[d] == nullptr || p.ext_query[d] == nullptr || p.ext_alpha[d] == nullptr ||
            p.ext_dr[d] == nullptr || p.ext_c[d] == nullptr || !ptr_aligned32(p.ext_dh[d]) ||
            !ptr_aligned16(p.ext_query[d])) {
            return false;
        }
    }
    if (p.rows <= 0) {
        return true;
    }
    ensure_defer_g4_carveout(stream);
    if (p.num_sources == 5 && p.ext_top_cnt == 0) {
        return p.overwrite_top ? launch_defer_inst<5, true, 0>(p, stream)
                               : launch_defer_inst<5, false, 0>(p, stream);
    }
    if (p.num_sources == 4 && p.overwrite_top && p.ext_top_cnt == 2) {
        return launch_defer_inst<4, true, 2>(p, stream);
    }
    if (p.num_sources == 4 && !p.overwrite_top && p.ext_top_cnt == 0) {
        return launch_defer_inst<4, false, 0>(p, stream);
    }
    if (p.num_sources == 3 && !p.overwrite_top && p.ext_top_cnt == 0) {
        return launch_defer_inst<3, false, 0>(p, stream);
    }
    return false;
}

bool launch_ln_bwd_attnres_bwd_flush_w512_g4(
    const AttnResBwdFlushG4Params& p,
    cudaStream_t stream
) {
    if (!valid_common_ar(p)) {
        return false;
    }
    for (int i = 0; i < p.num_sources; ++i) {
        if (p.d_sources_bf16.ptr[i] == nullptr || !ptr_aligned32(p.d_sources_bf16.ptr[i])) {
            return false;
        }
    }
    for (int d = 0; d < p.def_cnt; ++d) {
        if (p.def_dh[d] == nullptr || p.def_query[d] == nullptr || p.def_alpha[d] == nullptr ||
            p.def_dr[d] == nullptr || p.def_c[d] == nullptr || !ptr_aligned32(p.def_dh[d]) ||
            !ptr_aligned16(p.def_query[d])) {
            return false;
        }
    }
    if (p.rows <= 0) {
        return true;
    }
    ensure_defer_g4_carveout(stream);
    if (p.num_sources == 3 && p.def_cnt == 4 && p.overwrite) {
        return launch_flush_inst<3, 4, true>(p, stream);
    }
    if (p.num_sources == 2 && p.def_cnt == 1 && !p.overwrite) {
        return launch_flush_inst<2, 1, false>(p, stream);
    }
    return false;
}

}  // namespace hydra3::kernels
