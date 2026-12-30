#include "bwd_kernel_decls.cuh"

namespace hydra3::v72 {

// GH200-isolated 4-warp (128-thread) cooperative uint4 EditScorer backward -> direct BF16 outputs.
//   - kFaceSlots = 28 guarantees 100% single-pass for every 14-tile Riichi Mahjong hand (<=14 tp +
//     <=14 te = 28 active faces; exact overflow passes for arbitrary synthetic descriptors >28),
//   - Register-resident dw_cf[16] + 7 scalar accumulators eliminate 11.5 KiB SMEM & 32 SMEM ops/
//     cand, shrinking total SMEM to 37.0 KiB -> 6 CTAs/SM (24 warps/SM) on Hopper 228 KiB carveout,
//   - Phase-1 decoded descriptor cache s_desc_cache[32] eliminates Phase-2 desc_i8 re-decoding,
//   - Hopper fire-and-forget red.global.v4.f32.add epilogue cuts global atomic traffic 4x (STACK: 0).
__global__ void __launch_bounds__(128, 4) v72_edit_scorer_bwd_fused_bf16_kernel(
    EditScorerBwdFusedBf16Args a
) {
    constexpr int kTblRows = 31;  // 0..12 kind, 13..26 scal, 27..30 edit_cnt
    constexpr int kFaceSlots = 28;
    constexpr int kDescCacheMax = 32;
    alignas(16) __shared__ float s_tbl[kTblRows][128];
    alignas(16) __shared__ float s_face[kFaceSlots][128];
    alignas(16) __shared__ float s_sp[kV72SeatTokens][128];
    alignas(16) __shared__ float s_dp_tile[8][128];
    alignas(16) __shared__ float s_cf_tile[8][kV73CandFeatCols];
    __shared__ DecodedDescFusedBwd s_desc_cache[kDescCacheMax];
    __shared__ std::uint64_t s_w_tp[4];
    __shared__ std::uint64_t s_w_te[4];
    __shared__ std::uint32_t s_w_sp[4];
    __shared__ std::uint64_t s_tp_mask;
    __shared__ std::uint64_t s_te_mask;
    __shared__ std::uint32_t s_sp_mask;
    __shared__ int s_n_active;
    __shared__ std::int8_t s_active_tag[kV72TileFaces * 2];
    __shared__ std::int8_t s_tp_slot[kV72TileFaces];
    __shared__ std::int8_t s_te_slot[kV72TileFaces];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const int col_base = static_cast<int>(blockIdx.y) * 128;
    const int col = col_base + tid;
    const int col_u4 = col_base + hl * 8;
    const bool col_ok = (col < a.width);
    const bool u4_ok = (col_u4 < a.width);
    const bool has_cf = (a.d_w_cand_feat_f32_io != nullptr && a.cand_feat_bf16 != nullptr);

#pragma unroll
    for (int r = 0; r < kTblRows; ++r) {
        s_tbl[r][tid] = 0.0F;
    }

    float dw_cf[kV73CandFeatCols]{};
    float d_null_prim = 0.0F;
    float d_null_seat = 0.0F;
    float d_edit_red = 0.0F;
    float d_b_scorer = 0.0F;
    float d_cg0 = 0.0F;
    float d_cg1 = 0.0F;
    float d_cg2 = 0.0F;

    const Sz w = static_cast<Sz>(a.width);
    const int stride_b = static_cast<int>(gridDim.x);
    const uint4 zero_u4 = make_uint4(0U, 0U, 0U, 0U);

    for (int b = static_cast<int>(blockIdx.x); b < a.batch; b += stride_b) {
        const Sz bu = static_cast<Sz>(b);
        const int lc = static_cast<int>(a.legal_count[b]);
        Bf16* dtp_b = a.d_tile_prim_bf16_out + bu * static_cast<Sz>(kV72TileFaces) * w + col_u4;
        Bf16* dte_b = a.d_tile_edit_bf16_out + bu * static_cast<Sz>(kV72TileFaces) * w + col_u4;
        Bf16* dsp_b = a.d_seat_proj_bf16_out + bu * static_cast<Sz>(kV72SeatTokens) * w + col_u4;
        Bf16* dgp_b = a.d_glob_proj_bf16_out + bu * w + col_u4;
        Bf16* dhsp_b = (a.d_hero_seat_proj_bf16_out != nullptr)
            ? (a.d_hero_seat_proj_bf16_out + bu * w + col_u4)
            : nullptr;

        if (lc <= 0) {
            if (u4_ok) {
                for (int f = hw; f < kV72TileFaces; f += 8) {
                    *reinterpret_cast<uint4*>(dtp_b + static_cast<Sz>(f) * w) = zero_u4;
                }
                for (int f = hw; f < kV72TileFaces; f += 8) {
                    *reinterpret_cast<uint4*>(dte_b + static_cast<Sz>(f) * w) = zero_u4;
                }
                if (hw < kV72SeatTokens) {
                    *reinterpret_cast<uint4*>(dsp_b + static_cast<Sz>(hw) * w) = zero_u4;
                } else if (hw == kV72SeatTokens) {
                    *reinterpret_cast<uint4*>(dgp_b) = zero_u4;
                } else if (hw == kV72SeatTokens + 1 && dhsp_b != nullptr) {
                    *reinterpret_cast<uint4*>(dhsp_b) = zero_u4;
                }
            }
            continue;
        }

        const Sz off = static_cast<Sz>(a.offsets[b]);
        const bool use_cached_desc = (lc <= kDescCacheMax);

        // Phase 1: cooperative parallel active-face discovery (+ cache decoded descs for lc <= 32).
        std::uint64_t l_tp = 0ULL;
        std::uint64_t l_te = 0ULL;
        std::uint32_t l_sp = 0U;
        for (int k = tid; k < lc; k += 128) {
            const DecodedDescFusedBwd d =
                decode_desc_fused_bwd(a.desc_i8 + (off + static_cast<Sz>(k)) * kV72ActionDescWidth);
            if (use_cached_desc) {
                s_desc_cache[k] = d;
            }
            if ((d.flags & 2U) != 0U) {
                l_tp |= (1ULL << static_cast<unsigned int>(d.pri));
            }
            if ((d.flags & 1U) != 0U) {
                l_sp |= (1U << static_cast<unsigned int>(d.src));
            }
            const int uc = static_cast<int>(d.uniq_cnt);
            for (int u = 0; u < uc; ++u) {
                const unsigned int uu = static_cast<unsigned int>(u);
                const unsigned int f = (d.uniq_face_pack >> (uu * 8U)) & 0xFFU;
                l_te |= (1ULL << f);
            }
        }
        l_tp = warp_or_u64_bwd(l_tp);
        l_te = warp_or_u64_bwd(l_te);
#pragma unroll
        for (int s_off = 16; s_off > 0; s_off >>= 1) {
            l_sp |= __shfl_xor_sync(0xFFFFFFFFU, l_sp, s_off);
        }
        if (lane == 0) {
            s_w_tp[warp] = l_tp;
            s_w_te[warp] = l_te;
            s_w_sp[warp] = l_sp;
        }
        __syncthreads();
        if (tid == 0) {
            const std::uint64_t tp_m = s_w_tp[0] | s_w_tp[1] | s_w_tp[2] | s_w_tp[3];
            const std::uint64_t te_m = s_w_te[0] | s_w_te[1] | s_w_te[2] | s_w_te[3];
            const std::uint32_t sp_m = s_w_sp[0] | s_w_sp[1] | s_w_sp[2] | s_w_sp[3];
            s_tp_mask = tp_m;
            s_te_mask = te_m;
            s_sp_mask = sp_m;
            int n_act = 0;
            std::uint64_t tmp = tp_m;
            while (tmp != 0ULL) {
                const int f = __ffsll(static_cast<long long>(tmp)) - 1;
                tmp &= (tmp - 1ULL);
                s_active_tag[n_act++] = static_cast<std::int8_t>(f);
            }
            tmp = te_m;
            while (tmp != 0ULL) {
                const int f = __ffsll(static_cast<long long>(tmp)) - 1;
                tmp &= (tmp - 1ULL);
                s_active_tag[n_act++] = static_cast<std::int8_t>(kV72TileFaces + f);
            }
            s_n_active = n_act;
        }
        __syncthreads();

        const std::uint64_t tp_mask = s_tp_mask;
        const std::uint64_t te_mask = s_te_mask;
        const std::uint32_t sp_mask = s_sp_mask;
        const int n_active = s_n_active;

        // Phase 2: 1 pass for all hands with <= 28 active (tp + te) faces; exact overflow passes
        // handle arbitrary synthetic descriptors up to all 68 faces without spilling SMEM.
        for (int pass = 0; pass == 0 || pass * kFaceSlots < n_active; ++pass) {
            const int p_start = pass * kFaceSlots;
            const int p_rem = n_active - p_start;
            const int p_cnt = (p_rem <= 0) ? 0 : ((p_rem < kFaceSlots) ? p_rem : kFaceSlots);

            if (tid < kV72TileFaces) {
                s_tp_slot[tid] = static_cast<std::int8_t>(-1);
                s_te_slot[tid] = static_cast<std::int8_t>(-1);
            }
            __syncthreads();
            if (tid < p_cnt) {
                const int tag = static_cast<int>(s_active_tag[p_start + tid]);
                if (tag < kV72TileFaces) {
                    s_tp_slot[tag] = static_cast<std::int8_t>(tid);
                } else {
                    s_te_slot[tag - kV72TileFaces] = static_cast<std::int8_t>(tid);
                }
            }
            for (int sl = 0; sl < p_cnt; ++sl) {
                s_face[sl][tid] = 0.0F;
            }
            float dg = 0.0F;
            if (pass == 0) {
#pragma unroll
                for (int s = 0; s < kV72SeatTokens; ++s) {
                    if (((sp_mask >> static_cast<unsigned int>(s)) & 1U) != 0U) {
                        s_sp[s][tid] = 0.0F;
                    }
                }
            }
            __syncthreads();

            for (int k_base = 0; k_base < lc; k_base += 8) {
                const int k_tile_n = ((lc - k_base) < 8) ? (lc - k_base) : 8;
                if (!use_cached_desc && tid < k_tile_n) {
                    const Sz crow_d = off + static_cast<Sz>(k_base + tid);
                    s_desc_cache[tid] =
                        decode_desc_fused_bwd(a.desc_i8 + crow_d * kV72ActionDescWidth);
                }
                if (pass == 0 && has_cf && tid < k_tile_n * 2) {
                    const int cj = tid >> 1;
                    const int ch = tid & 1;
                    const Sz crow_cf = off + static_cast<Sz>(k_base + cj);
                    const uint4 cfu = __ldg(
                        reinterpret_cast<const uint4*>(
                            a.cand_feat_bf16 + crow_cf * static_cast<Sz>(kV73CandFeatCols) + ch * 8
                        )
                    );
                    const float2 f0 =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cfu.x));
                    const float2 f1 =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cfu.y));
                    const float2 f2 =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cfu.z));
                    const float2 f3 =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cfu.w));
                    *reinterpret_cast<float4*>(&s_cf_tile[cj][ch * 8]) =
                        make_float4(f0.x, f0.y, f1.x, f1.y);
                    *reinterpret_cast<float4*>(&s_cf_tile[cj][ch * 8 + 4]) =
                        make_float4(f2.x, f2.y, f3.x, f3.y);
                }
                if (hw < k_tile_n && u4_ok) {
                    const Sz crow = off + static_cast<Sz>(k_base + hw);
                    const uint4 pre_u =
                        __ldg(reinterpret_cast<const uint4*>(a.h_pre + crow * w + col_u4));
                    const uint4 da_u =
                        __ldg(reinterpret_cast<const uint4*>(a.d_h_act + crow * w + col_u4));
                    const float2 p0 =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pre_u.x));
                    const float2 p1 =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pre_u.y));
                    const float2 p2 =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pre_u.z));
                    const float2 p3 =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pre_u.w));
                    const float2 a0 =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&da_u.x));
                    const float2 a1 =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&da_u.y));
                    const float2 a2 =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&da_u.z));
                    const float2 a3 =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&da_u.w));
                    *reinterpret_cast<float4*>(&s_dp_tile[hw][hl * 8]) = make_float4(
                        a0.x * dsilu_fast_bwd(p0.x),
                        a0.y * dsilu_fast_bwd(p0.y),
                        a1.x * dsilu_fast_bwd(p1.x),
                        a1.y * dsilu_fast_bwd(p1.y)
                    );
                    *reinterpret_cast<float4*>(&s_dp_tile[hw][hl * 8 + 4]) = make_float4(
                        a2.x * dsilu_fast_bwd(p2.x),
                        a2.y * dsilu_fast_bwd(p2.y),
                        a3.x * dsilu_fast_bwd(p3.x),
                        a3.y * dsilu_fast_bwd(p3.y)
                    );
                }
                __syncthreads();

                if (col_ok) {
                    for (int j = 0; j < k_tile_n; ++j) {
                        const DecodedDescFusedBwd d =
                            s_desc_cache[use_cached_desc ? (k_base + j) : j];
                        const float dp = s_dp_tile[j][tid];
                        const bool pri_ok = ((d.flags & 2U) != 0U);
                        const bool src_ok = ((d.flags & 1U) != 0U);
                        if (pri_ok) {
                            const int sl = static_cast<int>(s_tp_slot[static_cast<int>(d.pri)]);
                            if (sl >= 0) {
                                s_face[sl][tid] += dp;
                            }
                        } else if (pass == 0) {
                            d_null_prim += dp;
                        }
                        const int uc = static_cast<int>(d.uniq_cnt);
                        for (int u = 0; u < uc; ++u) {
                            const unsigned int uu = static_cast<unsigned int>(u);
                            const int f = static_cast<int>((d.uniq_face_pack >> (uu * 8U)) & 0xFFU);
                            const int sl = static_cast<int>(s_te_slot[f]);
                            if (sl >= 0) {
                                s_face[sl][tid] += dp;
                            }
                            if (pass == 0) {
                                const int cn = static_cast<int>((d.uniq_n_pack >> (uu * 2U)) & 3U);
                                s_tbl[27 + cn][tid] += dp;
                                if (((d.uniq_red_mask >> uu) & 1U) != 0U) {
                                    d_edit_red += dp;
                                }
                            }
                        }
                        if (pass == 0) {
                            dg += dp;
                            if (src_ok) {
                                s_sp[static_cast<int>(d.src)][tid] += dp;
                            } else {
                                d_null_seat += dp;
                            }
                            s_tbl[static_cast<int>(d.kind)][tid] += dp;
                            std::uint32_t mask = d.scal_mask;
                            while (mask != 0U) {
                                const int bit = __ffs(static_cast<int>(mask)) - 1;
                                mask &= (mask - 1U);
                                s_tbl[13 + bit][tid] += dp;
                            }
                            if (a.d_chi_geom_emb_f32_io != nullptr && d.chi_geom >= 0) {
                                if (d.chi_geom == 0) {
                                    d_cg0 += dp;
                                } else if (d.chi_geom == 1) {
                                    d_cg1 += dp;
                                } else {
                                    d_cg2 += dp;
                                }
                            }
                            if (has_cf) {
#pragma unroll
                                for (int f = 0; f < kV73CandFeatCols; ++f) {
                                    dw_cf[f] = fmaf(dp, s_cf_tile[j][f], dw_cf[f]);
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }

            // Phase 3: vectorized 128-bit uint4 BF16 stores (contiguous zero-u4 on untouched rows).
            if (pass == 0) {
                if (col_ok) {
                    d_b_scorer += dg;
                    s_dp_tile[0][tid] = dg;
                }
                __syncthreads();
                if (u4_ok) {
                    if (hw < kV72SeatTokens) {
                        const uint4 val = (((sp_mask >> static_cast<unsigned int>(hw)) & 1U) != 0U)
                            ? pack_f8_bf16_bwd(&s_sp[hw][hl * 8])
                            : zero_u4;
                        *reinterpret_cast<uint4*>(dsp_b + static_cast<Sz>(hw) * w) = val;
                    } else if (hw == kV72SeatTokens) {
                        *reinterpret_cast<uint4*>(dgp_b) = pack_f8_bf16_bwd(&s_dp_tile[0][hl * 8]);
                    } else if (hw == kV72SeatTokens + 1 && dhsp_b != nullptr) {
                        *reinterpret_cast<uint4*>(dhsp_b) = pack_f8_bf16_bwd(&s_dp_tile[0][hl * 8]);
                    }
                    for (int f = hw; f < kV72TileFaces; f += 8) {
                        const int sl = static_cast<int>(s_tp_slot[f]);
                        if (sl >= 0) {
                            *reinterpret_cast<uint4*>(dtp_b + static_cast<Sz>(f) * w) =
                                pack_f8_bf16_bwd(&s_face[sl][hl * 8]);
                        } else if (((tp_mask >> static_cast<unsigned int>(f)) & 1ULL) == 0ULL) {
                            *reinterpret_cast<uint4*>(dtp_b + static_cast<Sz>(f) * w) = zero_u4;
                        }
                    }
                    for (int f = hw; f < kV72TileFaces; f += 8) {
                        const int sl = static_cast<int>(s_te_slot[f]);
                        if (sl >= 0) {
                            *reinterpret_cast<uint4*>(dte_b + static_cast<Sz>(f) * w) =
                                pack_f8_bf16_bwd(&s_face[sl][hl * 8]);
                        } else if (((te_mask >> static_cast<unsigned int>(f)) & 1ULL) == 0ULL) {
                            *reinterpret_cast<uint4*>(dte_b + static_cast<Sz>(f) * w) = zero_u4;
                        }
                    }
                }
            } else if (u4_ok) {
                for (int i = hw; i < p_cnt; i += 8) {
                    const int tag = static_cast<int>(s_active_tag[p_start + i]);
                    Bf16* dst = (tag < kV72TileFaces)
                        ? (dtp_b + static_cast<Sz>(tag) * w)
                        : (dte_b + static_cast<Sz>(tag - kV72TileFaces) * w);
                    *reinterpret_cast<uint4*>(dst) = pack_f8_bf16_bwd(&s_face[i][hl * 8]);
                }
            }
            __syncthreads();
        }
    }

    // Stage 7 register accumulators into free s_dp_tile[0..6] for coalesced 128-bit red.v4.f32!
    s_dp_tile[0][tid] = col_ok ? d_null_prim : 0.0F;
    s_dp_tile[1][tid] = col_ok ? d_null_seat : 0.0F;
    s_dp_tile[2][tid] = col_ok ? d_edit_red : 0.0F;
    s_dp_tile[3][tid] = col_ok ? d_b_scorer : 0.0F;
    s_dp_tile[4][tid] = col_ok ? d_cg0 : 0.0F;
    s_dp_tile[5][tid] = col_ok ? d_cg1 : 0.0F;
    s_dp_tile[6][tid] = col_ok ? d_cg2 : 0.0F;
    __syncthreads();

    if (tid < 32 && (col_base + tid * 4 + 3) < a.width) {
        const int c4 = col_base + tid * 4;
        auto flush_v4 = [&](float* dst, const float* row_s) {
            if (dst != nullptr) {
                const float4 t = *reinterpret_cast<const float4*>(row_s + tid * 4);
                if (t.x != 0.0F || t.y != 0.0F || t.z != 0.0F || t.w != 0.0F) {
                    red_global_add_v4_f32_bwd(dst + c4, t.x, t.y, t.z, t.w);
                }
            }
        };
        if (a.d_kind_emb_f32_io != nullptr) {
            for (int k = 0; k < kV72ActionKindCount; ++k) {
                flush_v4(a.d_kind_emb_f32_io + static_cast<Sz>(k) * w, s_tbl[k]);
            }
        }
        if (a.d_scal_emb_f32_io != nullptr) {
            for (int s = 0; s < kV72ScalarFlagCount; ++s) {
                flush_v4(a.d_scal_emb_f32_io + static_cast<Sz>(s) * w, s_tbl[13 + s]);
            }
        }
        flush_v4(a.d_null_prim_f32_io, s_dp_tile[0]);
        flush_v4(a.d_null_seat_f32_io, s_dp_tile[1]);
        if (a.d_edit_cnt_emb_f32_io != nullptr) {
            for (int c = 0; c < kV72EditCountBuckets; ++c) {
                flush_v4(a.d_edit_cnt_emb_f32_io + static_cast<Sz>(c) * w, s_tbl[27 + c]);
            }
        }
        flush_v4(a.d_edit_red_emb_f32_io, s_dp_tile[2]);
        flush_v4(a.d_b_scorer_f32_io, s_dp_tile[3]);
        if (a.d_chi_geom_emb_f32_io != nullptr) {
            flush_v4(a.d_chi_geom_emb_f32_io + 0U * w, s_dp_tile[4]);
            flush_v4(a.d_chi_geom_emb_f32_io + 1U * w, s_dp_tile[5]);
            flush_v4(a.d_chi_geom_emb_f32_io + 2U * w, s_dp_tile[6]);
        }
    }
    if (has_cf && col_ok) {
        float* dst_cf =
            a.d_w_cand_feat_f32_io + static_cast<Sz>(col) * static_cast<Sz>(kV73CandFeatCols);
        auto flush_cf4 = [&](int f0, float x0, float x1, float x2, float x3) {
            if (x0 != 0.0F || x1 != 0.0F || x2 != 0.0F || x3 != 0.0F) {
                red_global_add_v4_f32_bwd(dst_cf + f0, x0, x1, x2, x3);
            }
        };
        flush_cf4(0, dw_cf[0], dw_cf[1], dw_cf[2], dw_cf[3]);
        flush_cf4(4, dw_cf[4], dw_cf[5], dw_cf[6], dw_cf[7]);
        flush_cf4(8, dw_cf[8], dw_cf[9], dw_cf[10], dw_cf[11]);
        flush_cf4(12, dw_cf[12], dw_cf[13], dw_cf[14], dw_cf[15]);
    }
}

void ensure_edit_scorer_fused_smem_carveout(int dev, cudaStream_t stream) noexcept {
    if (dev < 0 || dev >= 64) {
        return;
    }
    static std::atomic<std::uint64_t> done_mask{0ULL};
    const std::uint64_t bit = 1ULL << static_cast<unsigned int>(dev);
    if ((done_mask.load(std::memory_order_relaxed) & bit) != 0ULL) {
        return;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (stream != nullptr && cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
        cap != cudaStreamCaptureStatusNone) {
        return;
    }
    if (cudaFuncSetAttribute(
            reinterpret_cast<const void*>(v72_edit_scorer_bwd_fused_bf16_kernel),
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        ) == cudaSuccess) {
        done_mask.fetch_or(bit, std::memory_order_relaxed);
    } else {
        (void)cudaGetLastError();
    }
}

}  // namespace hydra3::v72
