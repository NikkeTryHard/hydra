#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hydra3/v72/arch/gh200_opt.hpp"
#include "v72/arch/gh200/detail/gh200_ptx.cuh"
#include "v72_gh200_heads_edit_detail.cuh"

namespace hydra3::v72::gh200 {
using namespace heads_edit_detail;

template <bool kHasCandFeat>
__global__ void __launch_bounds__(32, 8) v72_edit_scorer_bwd_gh200_kernel(
    EditScorerV72Config cfg,
    EditScorerV72BwdViews v
) {
    constexpr int kTblRows = 38;  // 35 v7.2 rows + 3 chi_geom_emb rows
    alignas(16) __shared__ float4 s_tbl[kTblRows][32];  // 19,456 B (0 bank conflicts via float4!)
    alignas(16) __shared__ float4
        s_dw_cf[kHasCandFeat ? 16 : 1][kHasCandFeat ? 32 : 1];  // +8,192 B when v7.3 cand_feat

    const int lane = static_cast<int>(threadIdx.x);
    const int col = static_cast<int>(blockIdx.y) * 128 + lane * 4;
    if (col >= cfg.width) {
        return;
    }
    const float4 z4 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
#pragma unroll
    for (int r = 0; r < kTblRows; ++r) {
        s_tbl[r][lane] = z4;
    }
    if constexpr (kHasCandFeat) {
#pragma unroll
        for (int f = 0; f < 16; ++f) {
            s_dw_cf[f][lane] = z4;
        }
    }

    auto add_tbl = [&](int r, float4 dp) {
        float4 cur = s_tbl[r][lane];
        cur.x += dp.x;
        cur.y += dp.y;
        cur.z += dp.z;
        cur.w += dp.w;
        s_tbl[r][lane] = cur;
    };

    const Sz w = static_cast<Sz>(cfg.width);
    const int stride_b = static_cast<int>(gridDim.x);
    for (int b = static_cast<int>(blockIdx.x); b < cfg.batch; b += stride_b) {
        const Sz off = static_cast<Sz>(v.offsets[b]);
        const int lc = static_cast<int>(v.legal_count[b]);
        if (lc <= 0) {
            continue;
        }
        float4 dg_b = z4;
        float* dtp_b =
            v.d_tile_prim_f32_io + static_cast<Sz>(b) * static_cast<Sz>(kV72TileFaces) * w + col;
        float* dte_b =
            v.d_tile_edit_f32_io + static_cast<Sz>(b) * static_cast<Sz>(kV72TileFaces) * w + col;
        float* dsp_b =
            v.d_seat_proj_f32_io + static_cast<Sz>(b) * static_cast<Sz>(kV72SeatTokens) * w + col;

        for (int k = 0; k < lc; ++k) {
            const Sz crow = off + static_cast<Sz>(k);
            const DecodedDescGh200 d = decode_desc_gh200(v.desc_i8 + crow * kV72ActionDescWidth);
            const uint2 pre_u = *reinterpret_cast<const uint2*>(v.h_pre + crow * w + col);
            const uint2 da_u = *reinterpret_cast<const uint2*>(v.d_h_act + crow * w + col);
            const float2 p0 = u32_to_f2(pre_u.x);
            const float2 p1 = u32_to_f2(pre_u.y);
            const float2 a0 = u32_to_f2(da_u.x);
            const float2 a1 = u32_to_f2(da_u.y);
            const float4 dp = make_float4(
                a0.x * dsilu_fast(p0.x),
                a0.y * dsilu_fast(p0.y),
                a1.x * dsilu_fast(p1.x),
                a1.y * dsilu_fast(p1.y)
            );

            dg_b.x += dp.x;
            dg_b.y += dp.y;
            dg_b.z += dp.z;
            dg_b.w += dp.w;
            if (d.pri_ok) {
                f4_accum(dtp_b + static_cast<Sz>(d.pri) * w, dp);
            } else {
                add_tbl(27, dp);
            }
            if (d.src_ok) {
                f4_accum(dsp_b + static_cast<Sz>(d.src) * w, dp);
            } else {
                add_tbl(28, dp);
            }
            add_tbl(d.kind, dp);

            U32 mask = d.scal_mask;
            while (mask != 0U) {
                const int bit = __ffs(static_cast<int>(mask)) - 1;
                mask &= (mask - 1U);
                add_tbl(13 + bit, dp);
            }
            for (int u = 0; u < d.uniq_cnt; ++u) {
                const unsigned int uu = static_cast<unsigned int>(u);
                const int f = static_cast<int>((d.uniq_face_pack >> (uu * 8U)) & 0xFFU);
                const int cn = static_cast<int>((d.uniq_n_pack >> (uu * 2U)) & 3U);
                f4_accum(dte_b + static_cast<Sz>(f) * w, dp);
                add_tbl(29 + cn, dp);
                if (((d.uniq_red_mask >> uu) & 1U) != 0U) {
                    add_tbl(33, dp);
                }
            }
            add_tbl(34, dp);
            if (d.chi_geom >= 0) {
                add_tbl(35 + d.chi_geom, dp);
            }
            if constexpr (kHasCandFeat) {
                const auto* cfp = reinterpret_cast<const uint4*>(v.cand_feat_bf16 + crow * 16U);
                const uint4 cf0 = __ldg(cfp);
                const uint4 cf1 = __ldg(cfp + 1);
                auto acc_cf_pair = [&](int f0, U32 u) {
                    const float2 fv = u32_to_f2(u);
                    float4 c0 = s_dw_cf[f0][lane];
                    c0.x = fmaf(dp.x, fv.x, c0.x);
                    c0.y = fmaf(dp.y, fv.x, c0.y);
                    c0.z = fmaf(dp.z, fv.x, c0.z);
                    c0.w = fmaf(dp.w, fv.x, c0.w);
                    s_dw_cf[f0][lane] = c0;
                    float4 c1 = s_dw_cf[f0 + 1][lane];
                    c1.x = fmaf(dp.x, fv.y, c1.x);
                    c1.y = fmaf(dp.y, fv.y, c1.y);
                    c1.z = fmaf(dp.z, fv.y, c1.z);
                    c1.w = fmaf(dp.w, fv.y, c1.w);
                    s_dw_cf[f0 + 1][lane] = c1;
                };
                acc_cf_pair(0, cf0.x);
                acc_cf_pair(2, cf0.y);
                acc_cf_pair(4, cf0.z);
                acc_cf_pair(6, cf0.w);
                acc_cf_pair(8, cf1.x);
                acc_cf_pair(10, cf1.y);
                acc_cf_pair(12, cf1.z);
                acc_cf_pair(14, cf1.w);
            }
        }
        f4_accum(v.d_glob_proj_f32_io + static_cast<Sz>(b) * w + col, dg_b);
        if (v.d_hero_seat_proj_f32_io != nullptr) {
            f4_accum(v.d_hero_seat_proj_f32_io + static_cast<Sz>(b) * w + col, dg_b);
        }
    }

    auto flush_row = [&](float* dst, int r) {
        const float4 t = s_tbl[r][lane];
        if (dst != nullptr && (t.x != 0.0F || t.y != 0.0F || t.z != 0.0F || t.w != 0.0F)) {
            ptx::red_global_add_v4_f32(dst, t.x, t.y, t.z, t.w);
        }
    };
    if (v.d_kind_emb_f32_io != nullptr) {
        for (int k = 0; k < kV72ActionKindCount; ++k) {
            flush_row(v.d_kind_emb_f32_io + static_cast<Sz>(k) * w + col, k);
        }
    }
    if (v.d_scal_emb_f32_io != nullptr) {
        for (int s = 0; s < kV72ScalarFlagCount; ++s) {
            flush_row(v.d_scal_emb_f32_io + static_cast<Sz>(s) * w + col, 13 + s);
        }
    }
    flush_row(v.d_null_prim_f32_io ? (v.d_null_prim_f32_io + col) : nullptr, 27);
    flush_row(v.d_null_seat_f32_io ? (v.d_null_seat_f32_io + col) : nullptr, 28);
    if (v.d_edit_cnt_emb_f32_io != nullptr) {
        for (int c = 0; c < 4; ++c) {
            flush_row(v.d_edit_cnt_emb_f32_io + static_cast<Sz>(c) * w + col, 29 + c);
        }
    }
    flush_row(v.d_edit_red_emb_f32_io ? (v.d_edit_red_emb_f32_io + col) : nullptr, 33);
    flush_row(v.d_b_scorer_f32_io ? (v.d_b_scorer_f32_io + col) : nullptr, 34);
    if (v.d_chi_geom_emb_f32_io != nullptr) {
        for (int g = 0; g < 3; ++g) {
            flush_row(v.d_chi_geom_emb_f32_io + static_cast<Sz>(g) * w + col, 35 + g);
        }
    }
    if constexpr (kHasCandFeat) {
        auto red_if = [](float* dst, float a, float b, float c, float d) {
            if (a != 0.0F || b != 0.0F || c != 0.0F || d != 0.0F) {
                ptx::red_global_add_v4_f32(dst, a, b, c, d);
            }
        };
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int f0 = g * 4;
            const float4 a = s_dw_cf[f0 + 0][lane];
            const float4 b = s_dw_cf[f0 + 1][lane];
            const float4 c = s_dw_cf[f0 + 2][lane];
            const float4 d = s_dw_cf[f0 + 3][lane];
            red_if(
                v.d_w_cand_feat_f32_io + static_cast<Sz>(col + 0) * 16U + f0,
                a.x,
                b.x,
                c.x,
                d.x
            );
            red_if(
                v.d_w_cand_feat_f32_io + static_cast<Sz>(col + 1) * 16U + f0,
                a.y,
                b.y,
                c.y,
                d.y
            );
            red_if(
                v.d_w_cand_feat_f32_io + static_cast<Sz>(col + 2) * 16U + f0,
                a.z,
                b.z,
                c.z,
                d.z
            );
            red_if(
                v.d_w_cand_feat_f32_io + static_cast<Sz>(col + 3) * 16U + f0,
                a.w,
                b.w,
                c.w,
                d.w
            );
        }
    }
}

void ensure_edit_bwd_smem_carveout_gh200(cudaStream_t stream) noexcept {
    static std::atomic<std::uint64_t> done_mask{0ULL};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void)cudaGetLastError();
        return;
    }
    const std::uint64_t bit = std::uint64_t{1U} << static_cast<unsigned int>(dev);
    if ((done_mask.load(std::memory_order_relaxed) & bit) != 0ULL) {
        return;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return;
    }
    // 100% Hopper SMEM carveout (228 KiB) fits 8 CTAs/SM of 27 KiB v7.3 edit_scorer_bwd.
    if (cudaFuncSetAttribute(
            v72_edit_scorer_bwd_gh200_kernel<true>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        ) == cudaSuccess) {
        done_mask.fetch_or(bit, std::memory_order_relaxed);
    } else {
        (void)cudaGetLastError();
    }
}

bool try_launch_v72_edit_scorer_bwd_gh200(
    const EditScorerV72Config& cfg,
    const EditScorerV72BwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return true;
    }
    if (cfg.width <= 0 || (cfg.width & 3) != 0 || v.h_pre == nullptr || v.d_h_act == nullptr ||
        !ptx::al8(v.h_pre) || !ptx::al8(v.d_h_act) || !ptx::al16(v.d_tile_prim_f32_io) ||
        !ptx::al16(v.d_tile_edit_f32_io) || !ptx::al16(v.d_seat_proj_f32_io) ||
        !ptx::al16(v.d_glob_proj_f32_io) || !ptx::al16(v.d_hero_seat_proj_f32_io) ||
        !ptx::al16(v.d_kind_emb_f32_io) || !ptx::al16(v.d_scal_emb_f32_io) ||
        !ptx::al16(v.d_null_prim_f32_io) || !ptx::al16(v.d_null_seat_f32_io) ||
        !ptx::al16(v.d_edit_cnt_emb_f32_io) || !ptx::al16(v.d_edit_red_emb_f32_io) ||
        !ptx::al16(v.d_chi_geom_emb_f32_io) || !ptx::al16(v.d_w_cand_feat_f32_io) ||
        !ptx::al16(v.cand_feat_bf16) || !ptx::al16(v.d_b_scorer_f32_io)) {
        return false;
    }
    const bool has_cf = (v.d_w_cand_feat_f32_io != nullptr && v.cand_feat_bf16 != nullptr);
    const unsigned int gy = static_cast<unsigned int>((cfg.width + 127) / 128);
    const int sm = ptx::query_cur_sm_count();
    const int max_gx = std::max(1, (sm * 8) / static_cast<int>(gy));  // 528x2 or 352x3 = 1,056 CTAs
    const unsigned int gx = static_cast<unsigned int>((cfg.batch < max_gx) ? cfg.batch : max_gx);
    if (has_cf) {
        ensure_edit_bwd_smem_carveout_gh200(stream);
        v72_edit_scorer_bwd_gh200_kernel<true><<<dim3(gx, gy, 1U), 32U, 0U, stream>>>(cfg, v);
    } else {
        v72_edit_scorer_bwd_gh200_kernel<false><<<dim3(gx, gy, 1U), 32U, 0U, stream>>>(cfg, v);
    }
    ptx::check_cuda(cudaGetLastError(), "v72_edit_scorer_bwd_gh200");
    return true;
}

}  // namespace hydra3::v72::gh200
