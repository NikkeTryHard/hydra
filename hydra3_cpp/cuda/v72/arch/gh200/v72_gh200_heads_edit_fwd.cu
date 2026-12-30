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

//         uncoalesced L1/TEX cache-line misses per warp per candidate, skips h_pre_out writes
//         during inference when v.h_pre_out == nullptr, and keeps STACK: 0!
template <bool kHasV73>
__global__ void __launch_bounds__(128, kHasV73 ? 4 : 6) v72_edit_scorer_fwd_gh200_w256_kernel(
    EditScorerV72Config cfg,
    EditScorerV72FwdViews v
) {
    alignas(16) __shared__ Bf16 s_wcf_t[kHasV73 ? 16 : 1][kHasV73 ? 256 : 1];

    const int b = static_cast<int>(blockIdx.x);
    if (b >= cfg.batch) {
        return;
    }
    const int lc = static_cast<int>(v.legal_count[b]);
    if (lc <= 0) {
        return;
    }
    const Sz off = static_cast<Sz>(v.offsets[b]);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..3
    const int lane = tid & 31;  // 0..31
    const int col = lane * 8;  // 0..248 (covers 0..255 exact)

    const bool use_cf = kHasV73 && (v.w_cand_feat != nullptr && v.cand_feat_bf16 != nullptr);
    if constexpr (kHasV73) {
        if (use_cf) {
            const auto* wcf_u4 = reinterpret_cast<const uint4*>(v.w_cand_feat);
            auto store_pair = [&](int f, int row, U32 u) {
                s_wcf_t[f + 0][row] =
                    __ushort_as_bfloat16(static_cast<unsigned short>(u & 0xFFFFU));
                s_wcf_t[f + 1][row] = __ushort_as_bfloat16(static_cast<unsigned short>(u >> 16U));
            };
            for (int idx = tid; idx < 512; idx += 128) {
                const int row = idx >> 1;
                const int f0 = (idx & 1) << 3;
                const uint4 wv = __ldg(wcf_u4 + idx);
                store_pair(f0 + 0, row, wv.x);
                store_pair(f0 + 2, row, wv.y);
                store_pair(f0 + 4, row, wv.z);
                store_pair(f0 + 6, row, wv.w);
            }
            __syncthreads();
        }
    }

    float base_f[8]{};
    add_vec8_bf16(base_f, v.glob_proj + static_cast<Sz>(b) * 256U, col);
    add_vec8_bf16(base_f, v.b_scorer, col);
    if constexpr (kHasV73) {
        if (v.hero_seat_proj != nullptr) {
            add_vec8_bf16(base_f, v.hero_seat_proj + static_cast<Sz>(b) * 256U, col);
        }
    }

    const Bf16* tp_b = v.tile_prim + static_cast<Sz>(b) * static_cast<Sz>(kV72TileFaces) * 256U;
    const Bf16* te_b = v.tile_edit + static_cast<Sz>(b) * static_cast<Sz>(kV72TileFaces) * 256U;
    const Bf16* sp_b = v.seat_proj + static_cast<Sz>(b) * static_cast<Sz>(kV72SeatTokens) * 256U;
    const bool want_pre = (v.h_pre_out != nullptr);

    for (int k = warp; k < lc; k += 4) {
        const Sz crow = off + static_cast<Sz>(k);
        const DecodedDescGh200 d = decode_desc_gh200(v.desc_i8 + crow * kV72ActionDescWidth);

        float acc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = base_f[i];
        }

        const Bf16* pri_p = d.pri_ok ? (tp_b + static_cast<Sz>(d.pri) * 256U) : v.null_prim;
        const Bf16* src_p = d.src_ok ? (sp_b + static_cast<Sz>(d.src) * 256U) : v.null_seat;
        add_vec8_bf16(acc, pri_p, col);
        add_vec8_bf16(acc, src_p, col);
        add_vec8_bf16(acc, v.kind_emb + static_cast<Sz>(d.kind) * 256U, col);

        U32 mask = d.scal_mask;
        while (mask != 0U) {
            const int bit = __ffs(static_cast<int>(mask)) - 1;
            mask &= (mask - 1U);
            add_vec8_bf16(acc, v.scal_emb + static_cast<Sz>(bit) * 256U, col);
        }

        for (int u = 0; u < d.uniq_cnt; ++u) {
            const unsigned int uu = static_cast<unsigned int>(u);
            const int f = static_cast<int>((d.uniq_face_pack >> (uu * 8U)) & 0xFFU);
            const int cn = static_cast<int>((d.uniq_n_pack >> (uu * 2U)) & 3U);
            add_vec8_bf16(acc, te_b + static_cast<Sz>(f) * 256U, col);
            add_vec8_bf16(acc, v.edit_cnt_emb + static_cast<Sz>(cn) * 256U, col);
            if (((d.uniq_red_mask >> uu) & 1U) != 0U) {
                add_vec8_bf16(acc, v.edit_red_emb, col);
            }
        }

        if constexpr (kHasV73) {
            if (v.chi_geom_emb != nullptr && d.chi_geom >= 0) {
                add_vec8_bf16(acc, v.chi_geom_emb + static_cast<Sz>(d.chi_geom) * 256U, col);
            }
            if (use_cf) {
                const auto* cfp = reinterpret_cast<const uint4*>(v.cand_feat_bf16 + crow * 16U);
                auto fma_wcf_row = [&](int f_idx, float cf_val) {
                    const uint4 wv = *reinterpret_cast<const uint4*>(&s_wcf_t[f_idx][col]);
                    const float2 w0 = u32_to_f2(wv.x);
                    const float2 w1 = u32_to_f2(wv.y);
                    const float2 w2 = u32_to_f2(wv.z);
                    const float2 w3 = u32_to_f2(wv.w);
                    acc[0] = fmaf(cf_val, w0.x, acc[0]);
                    acc[1] = fmaf(cf_val, w0.y, acc[1]);
                    acc[2] = fmaf(cf_val, w1.x, acc[2]);
                    acc[3] = fmaf(cf_val, w1.y, acc[3]);
                    acc[4] = fmaf(cf_val, w2.x, acc[4]);
                    acc[5] = fmaf(cf_val, w2.y, acc[5]);
                    acc[6] = fmaf(cf_val, w3.x, acc[6]);
                    acc[7] = fmaf(cf_val, w3.y, acc[7]);
                };
                auto fma_wcf_u4 = [&](int f_base, uint4 cfu) {
                    const float2 c0 = u32_to_f2(cfu.x);
                    const float2 c1 = u32_to_f2(cfu.y);
                    const float2 c2 = u32_to_f2(cfu.z);
                    const float2 c3 = u32_to_f2(cfu.w);
                    fma_wcf_row(f_base + 0, c0.x);
                    fma_wcf_row(f_base + 1, c0.y);
                    fma_wcf_row(f_base + 2, c1.x);
                    fma_wcf_row(f_base + 3, c1.y);
                    fma_wcf_row(f_base + 4, c2.x);
                    fma_wcf_row(f_base + 5, c2.y);
                    fma_wcf_row(f_base + 6, c3.x);
                    fma_wcf_row(f_base + 7, c3.y);
                };
                fma_wcf_u4(0, __ldg(cfp));
                fma_wcf_u4(8, __ldg(cfp + 1));
            }
        }

        if (want_pre) {
            Bf16* dst_pre = v.h_pre_out + crow * 256U;
            ptx::st_global_v4_u32(
                dst_pre + col,
                make_uint4(
                    f2_to_u32(acc[0], acc[1]),
                    f2_to_u32(acc[2], acc[3]),
                    f2_to_u32(acc[4], acc[5]),
                    f2_to_u32(acc[6], acc[7])
                )
            );
        }
        Bf16* dst_act = v.h_act_out + crow * 256U;
        ptx::st_global_v4_u32(
            dst_act + col,
            make_uint4(
                f2_to_u32(siluf_fast_gh200(acc[0]), siluf_fast_gh200(acc[1])),
                f2_to_u32(siluf_fast_gh200(acc[2]), siluf_fast_gh200(acc[3])),
                f2_to_u32(siluf_fast_gh200(acc[4]), siluf_fast_gh200(acc[5])),
                f2_to_u32(siluf_fast_gh200(acc[6]), siluf_fast_gh200(acc[7]))
            )
        );
    }
}

// 3A. Vectorized 100%-Active-Lane Exact W=384 EditScorer Forward (GH200)
//     4 warps/CTA (1 warp/candidate, 32 lanes x (uint4 + uint2) = 384 exact):
//     0% idle threads (vs 62.5% in generic!), 0 intra-warp divergence, STACK: 0!
template <bool kHasV73>
__global__ void __launch_bounds__(128, kHasV73 ? 4 : 6) v72_edit_scorer_fwd_gh200_w384_kernel(
    EditScorerV72Config cfg,
    EditScorerV72FwdViews v
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= cfg.batch) {
        return;
    }
    const int lc = static_cast<int>(v.legal_count[b]);
    if (lc <= 0) {
        return;
    }
    const Sz off = static_cast<Sz>(v.offsets[b]);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..3
    const int lane = tid & 31;  // 0..31
    const int col_u4 = lane * 8;  // 0..248 (covers 0..255)
    const int col_u2 = 256 + lane * 4;  // 256..380 (covers 256..383)

    float base_f[12]{};
    add_vec12_bf16(base_f, v.glob_proj + static_cast<Sz>(b) * 384U, col_u4, col_u2);
    add_vec12_bf16(base_f, v.b_scorer, col_u4, col_u2);
    if constexpr (kHasV73) {
        if (v.hero_seat_proj != nullptr) {
            add_vec12_bf16(base_f, v.hero_seat_proj + static_cast<Sz>(b) * 384U, col_u4, col_u2);
        }
    }

    const Bf16* tp_b = v.tile_prim + static_cast<Sz>(b) * static_cast<Sz>(kV72TileFaces) * 384U;
    const Bf16* te_b = v.tile_edit + static_cast<Sz>(b) * static_cast<Sz>(kV72TileFaces) * 384U;
    const Bf16* sp_b = v.seat_proj + static_cast<Sz>(b) * static_cast<Sz>(kV72SeatTokens) * 384U;

    for (int k = warp; k < lc; k += 4) {
        const Sz crow = off + static_cast<Sz>(k);
        const DecodedDescGh200 d = decode_desc_gh200(v.desc_i8 + crow * kV72ActionDescWidth);

        float acc[12];
#pragma unroll
        for (int i = 0; i < 12; ++i) {
            acc[i] = base_f[i];
        }

        const Bf16* pri_p = d.pri_ok ? (tp_b + static_cast<Sz>(d.pri) * 384U) : v.null_prim;
        const Bf16* src_p = d.src_ok ? (sp_b + static_cast<Sz>(d.src) * 384U) : v.null_seat;
        add_vec12_bf16(acc, pri_p, col_u4, col_u2);
        add_vec12_bf16(acc, src_p, col_u4, col_u2);
        add_vec12_bf16(acc, v.kind_emb + static_cast<Sz>(d.kind) * 384U, col_u4, col_u2);

        U32 mask = d.scal_mask;
        while (mask != 0U) {
            const int bit = __ffs(static_cast<int>(mask)) - 1;
            mask &= (mask - 1U);
            add_vec12_bf16(acc, v.scal_emb + static_cast<Sz>(bit) * 384U, col_u4, col_u2);
        }

        for (int u = 0; u < d.uniq_cnt; ++u) {
            const unsigned int uu = static_cast<unsigned int>(u);
            const int f = static_cast<int>((d.uniq_face_pack >> (uu * 8U)) & 0xFFU);
            const int cn = static_cast<int>((d.uniq_n_pack >> (uu * 2U)) & 3U);
            add_vec12_bf16(acc, te_b + static_cast<Sz>(f) * 384U, col_u4, col_u2);
            add_vec12_bf16(acc, v.edit_cnt_emb + static_cast<Sz>(cn) * 384U, col_u4, col_u2);
            if (((d.uniq_red_mask >> uu) & 1U) != 0U) {
                add_vec12_bf16(acc, v.edit_red_emb, col_u4, col_u2);
            }
        }

        if constexpr (kHasV73) {
            if (v.chi_geom_emb != nullptr && d.chi_geom >= 0) {
                add_vec12_bf16(
                    acc,
                    v.chi_geom_emb + static_cast<Sz>(d.chi_geom) * 384U,
                    col_u4,
                    col_u2
                );
            }
            if (v.w_cand_feat != nullptr && v.cand_feat_bf16 != nullptr) {
                const auto* cfp = reinterpret_cast<const uint4*>(v.cand_feat_bf16 + crow * 16U);
                const uint4 cf0 = __ldg(cfp);
                const uint4 cf1 = __ldg(cfp + 1);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[i] +=
                        dot_cf16_bf16(cf0, cf1, v.w_cand_feat + static_cast<Sz>(col_u4 + i) * 16U);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[8 + i] +=
                        dot_cf16_bf16(cf0, cf1, v.w_cand_feat + static_cast<Sz>(col_u2 + i) * 16U);
                }
            }
        }

        Bf16* dst_pre = v.h_pre_out + crow * 384U;
        Bf16* dst_act = v.h_act_out + crow * 384U;
        ptx::st_global_v4_u32(
            dst_pre + col_u4,
            make_uint4(
                f2_to_u32(acc[0], acc[1]),
                f2_to_u32(acc[2], acc[3]),
                f2_to_u32(acc[4], acc[5]),
                f2_to_u32(acc[6], acc[7])
            )
        );
        *reinterpret_cast<uint2*>(dst_pre + col_u2) =
            make_uint2(f2_to_u32(acc[8], acc[9]), f2_to_u32(acc[10], acc[11]));

        ptx::st_global_v4_u32(
            dst_act + col_u4,
            make_uint4(
                f2_to_u32(siluf_fast_gh200(acc[0]), siluf_fast_gh200(acc[1])),
                f2_to_u32(siluf_fast_gh200(acc[2]), siluf_fast_gh200(acc[3])),
                f2_to_u32(siluf_fast_gh200(acc[4]), siluf_fast_gh200(acc[5])),
                f2_to_u32(siluf_fast_gh200(acc[6]), siluf_fast_gh200(acc[7]))
            )
        );
        *reinterpret_cast<uint2*>(dst_act + col_u2) = make_uint2(
            f2_to_u32(siluf_fast_gh200(acc[8]), siluf_fast_gh200(acc[9])),
            f2_to_u32(siluf_fast_gh200(acc[10]), siluf_fast_gh200(acc[11]))
        );
    }
}

bool try_launch_v72_edit_scorer_fwd_gh200(
    const EditScorerV72Config& cfg,
    const EditScorerV72FwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return true;
    }
    if ((cfg.width != 256 && cfg.width != 384) || v.h_act_out == nullptr ||
        (cfg.width == 384 && v.h_pre_out == nullptr) || !ptx::al16(v.tile_prim) ||
        !ptx::al16(v.tile_edit) || !ptx::al16(v.seat_proj) || !ptx::al16(v.glob_proj) ||
        !ptx::al16(v.hero_seat_proj) || !ptx::al16(v.kind_emb) || !ptx::al16(v.scal_emb) ||
        !ptx::al16(v.null_prim) || !ptx::al16(v.null_seat) || !ptx::al16(v.edit_cnt_emb) ||
        !ptx::al16(v.edit_red_emb) || !ptx::al16(v.chi_geom_emb) || !ptx::al16(v.w_cand_feat) ||
        !ptx::al16(v.cand_feat_bf16) || !ptx::al16(v.b_scorer) || !ptx::al16(v.h_pre_out) ||
        !ptx::al16(v.h_act_out)) {
        return false;
    }
    const bool has_v73 =
        (v.hero_seat_proj != nullptr || v.chi_geom_emb != nullptr ||
         (v.w_cand_feat != nullptr && v.cand_feat_bf16 != nullptr));
    const unsigned int blocks = static_cast<unsigned int>(cfg.batch);
    if (cfg.width == 256) {
        if (has_v73) {
            v72_edit_scorer_fwd_gh200_w256_kernel<true><<<blocks, 128U, 0U, stream>>>(cfg, v);
        } else {
            v72_edit_scorer_fwd_gh200_w256_kernel<false><<<blocks, 128U, 0U, stream>>>(cfg, v);
        }
        ptx::check_cuda(cudaGetLastError(), "v72_edit_scorer_fwd_gh200_w256");
        return true;
    }
    if (has_v73) {
        v72_edit_scorer_fwd_gh200_w384_kernel<true><<<blocks, 128U, 0U, stream>>>(cfg, v);
    } else {
        v72_edit_scorer_fwd_gh200_w384_kernel<false><<<blocks, 128U, 0U, stream>>>(cfg, v);
    }
    ptx::check_cuda(cudaGetLastError(), "v72_edit_scorer_fwd_gh200_w384");
    return true;
}

}  // namespace hydra3::v72::gh200
