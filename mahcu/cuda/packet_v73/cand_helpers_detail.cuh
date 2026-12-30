// Shared candidate-feature device helpers (bit selection, rows, rank, claims).
#pragma once

#include "cand_types_detail.cuh"
#include "common_detail.cuh"

namespace mahcu::cuda_detail {

__device__ __forceinline__ int select_bit64_v73(u64 mask, int k) noexcept {
    int rem = k;
    int bit = 0;
    const u32 lo32 = static_cast<u32>(mask);
    int c = __popc(lo32);
    u32 m32 = lo32;
    if (rem >= c) {
        rem -= c;
        bit += 32;
        m32 = static_cast<u32>(mask >> 32U);
    }
    c = __popc(m32 & 0xFFFFU);
    if (rem >= c) {
        rem -= c;
        bit += 16;
        m32 >>= 16U;
    }
    c = __popc(m32 & 0xFFU);
    if (rem >= c) {
        rem -= c;
        bit += 8;
        m32 >>= 8U;
    }
    c = __popc(m32 & 0xFU);
    if (rem >= c) {
        rem -= c;
        bit += 4;
        m32 >>= 4U;
    }
    c = __popc(m32 & 0x3U);
    if (rem >= c) {
        rem -= c;
        bit += 2;
        m32 >>= 2U;
    }
    if (rem >= static_cast<int>(m32 & 1U)) {
        bit += 1;
    }
    return bit;
}

__device__ __forceinline__ void store_cand_feat_row_u4(
    u16* out_cand_feat_bf16,
    std::size_t row_idx,
    float c0,
    float c1,
    float c2,
    float c3,
    float c4,
    float c5,
    float c6,
    float c7,
    float c8,
    float c9,
    float c10,
    float c11,
    float c12,
    float c13,
    float c14,
    float c15
) noexcept {
    auto* const dst_u4 = reinterpret_cast<uint4*>(
        out_cand_feat_bf16 + row_idx * static_cast<std::size_t>(kV73CandFeatCols)
    );
    dst_u4[0] = make_uint4(
        pack2(f2bf(c0), f2bf(c1)),
        pack2(f2bf(c2), f2bf(c3)),
        pack2(f2bf(c4), f2bf(c5)),
        pack2(f2bf(c6), f2bf(c7))
    );
    dst_u4[1] = make_uint4(
        pack2(f2bf(c8), f2bf(c9)),
        pack2(f2bf(c10), f2bf(c11)),
        pack2(f2bf(c12), f2bf(c13)),
        pack2(f2bf(c14), f2bf(c15))
    );
}

__device__ __forceinline__ float est_rank_swing_v73(
    const DamaScoreCtxV72& sctx,
    std::uint32_t iw_pack,
    int pre_rank,
    int bp
) noexcept {
    if (bp <= 0) {
        return 0.0F;
    }
    const int hero = sctx.actor & 3;
    const bool hero_is_dlr = (hero == (sctx.dealer & 3));
    return v72_clamp_f32(
        stage2b_detail::ron_avg_rank_gain(
            sctx.scores_pts[0],
            sctx.scores_pts[1],
            sctx.scores_pts[2],
            sctx.scores_pts[3],
            iw_pack,
            hero,
            hero_is_dlr,
            pre_rank,
            bp,
            static_cast<std::int32_t>(sctx.honba) * 300,
            static_cast<std::int32_t>(sctx.kyotaku) * 1000
        ),
        -1.0F,
        1.0F
    );
}

// Exact match to match38_119_tenpai_2v2_gain & match38_122_noten_2v2_loss from
// compute_v72_ryukyoku_swing (only needed when live_wall <= 12).
__device__ __forceinline__ void compute_ryukyoku_2v2_v73(
    const DamaScoreCtxV72& sctx,
    std::uint32_t iw_pack,
    int pre_rank,
    float& out_tp_2v2,
    float& out_nt_2v2
) noexcept {
    const int hero = sctx.actor & 3;
    const std::int32_t s0 = sctx.scores_pts[0];
    const std::int32_t s1 = sctx.scores_pts[1];
    const std::int32_t s2 = sctx.scores_pts[2];
    const std::int32_t s3 = sctx.scores_pts[3];
    int sum_tp = 0;
    int sum_nt = 0;
#pragma unroll 1
    for (int op = 0; op < 4; ++op) {
        if (op == hero) {
            continue;
        }
        const int rk_t2 = agari_compute_rank(
            s0 + ((0 == hero || 0 == op) ? 1500 : -1500),
            s1 + ((1 == hero || 1 == op) ? 1500 : -1500),
            s2 + ((2 == hero || 2 == op) ? 1500 : -1500),
            s3 + ((3 == hero || 3 == op) ? 1500 : -1500),
            iw_pack,
            hero
        );
        sum_tp += (pre_rank - rk_t2);
        const int rk_n2 = agari_compute_rank(
            s0 + ((0 == hero || 0 == op) ? -1500 : 1500),
            s1 + ((1 == hero || 1 == op) ? -1500 : 1500),
            s2 + ((2 == hero || 2 == op) ? -1500 : 1500),
            s3 + ((3 == hero || 3 == op) ? -1500 : 1500),
            iw_pack,
            hero
        );
        sum_nt += (pre_rank - rk_n2);
    }
    out_tp_2v2 =
        v72_clamp_f32(stage2b_detail::fdiv_rn(static_cast<float>(sum_tp), 9.0F), -1.0F, 1.0F);
    out_nt_2v2 =
        v72_clamp_f32(stage2b_detail::fdiv_rn(static_cast<float>(sum_nt), 9.0F), -1.0F, 1.0F);
}

__device__ __forceinline__ void resolve_disc_action_v73(
    int act_id,
    int d_pri,
    int d_red,
    int last_draw,
    const i8* base_h37,
    int& df_out,
    bool& disc_red_out,
    int& rm_idx_out,
    bool& can_rm_out
) noexcept {
    int t37 = -1;
    if (is_discard_action(act_id)) {
        t37 = act_id;
    } else if (act_id == kActionTsumogiri) {
        t37 = last_draw;
    } else if (is_fused_riichi_action(act_id)) {
        const int d_act = fused_riichi_discard_action(act_id);
        t37 = (d_act == kActionTsumogiri) ? last_draw : d_act;
    } else if (d_pri >= 0 && d_pri < kTileTypes) {
        t37 = (d_red != 0 && is_five_type(d_pri)) ? to_red(d_pri) : d_pri;
    }
    const int df =
        (t37 >= 0 && t37 < kTileTypesWithRed) ? to_tile_type(t37) : clamp_int(d_pri, 0, 33);
    const bool disc_red = (t37 >= kTileTypes && t37 < kTileTypesWithRed) || (d_red != 0);
    const int rm_idx = (t37 >= 0 && t37 < kTileTypesWithRed && base_h37[t37] > 0)
        ? t37
        : ((is_five_type(df) && base_h37[df] <= 0) ? to_red(df) : df);
    const bool can_rm = (rm_idx >= 0 && rm_idx < kTileTypesWithRed && base_h37[rm_idx] > 0);
    df_out = df;
    disc_red_out = disc_red;
    rm_idx_out = rm_idx;
    can_rm_out = can_rm;
}

// Warp-cooperative base DP32 + terminal-stripped Tanyao DP32 staging into SMEM `cl`.
// Reused by both O(1) incremental yaku clamping and claim-turn lookahead.
__device__ __forceinline__ void precompute_clamp_base_warp(
    const Tables& tables,
    const i8* h37,
    int tsets,
    bool need_bm_no,
    ClaimWorkV73& cl,
    int lane
) noexcept {
    if (lane < 4) {
        int c_code = (lane == 3) ? static_cast<int>(kSuitCodeCount) : 0;
        int t_code = 0;
        const int base_f = lane * 9;
        const int span = (lane == 3) ? 7 : 9;
        for (int r = 0; r < span; ++r) {
            const int c = clamp_int(stage2b_detail::h37_face_cnt(h37, base_f + r), 0, 4);
            const int pw = c * pow5(lane == 3 ? (r + 2) : r);
            c_code += pw;
            if (lane < 3 && r >= 1 && r <= 7) {
                t_code += pw;
            }
        }
        cl.bc[lane] = c_code;
        cl.bd[lane] = stage2b_detail::unpack_dp32(shanten_word(tables, c_code));
        if (lane < 3) {
            cl.bt[lane] = t_code;
            cl.bdt[lane] = stage2b_detail::unpack_dp32(shanten_word(tables, t_code));
        }
    }
    __syncwarp();
    if (lane == 0) {
        cl.bd01 = stage2b_detail::merge_dp32(cl.bd[0], cl.bd[1]);
        cl.bdt_other[2] = stage2b_detail::merge_dp32(cl.bdt[0], cl.bdt[1]);
        cl.base_d_tan = stage2b_detail::combine_dp32(cl.bdt_other[2], cl.bdt[2], tsets) - 1;
    } else if (lane == 1) {
        cl.bd23 = stage2b_detail::merge_dp32(cl.bd[2], cl.bd[3]);
        cl.bdt_other[0] = stage2b_detail::merge_dp32(cl.bdt[1], cl.bdt[2]);
    } else if (lane == 2) {
        cl.bdt_other[1] = stage2b_detail::merge_dp32(cl.bdt[0], cl.bdt[2]);
    }
    __syncwarp();
    if (need_bm_no && lane < 4) {
        if (lane == 0) {
            cl.bm_no[0] = stage2b_detail::merge_dp32(cl.bd[1], cl.bd23);
        } else if (lane == 1) {
            cl.bm_no[1] = stage2b_detail::merge_dp32(cl.bd[0], cl.bd23);
        } else if (lane == 2) {
            cl.bm_no[2] = stage2b_detail::merge_dp32(cl.bd01, cl.bd[3]);
        } else {
            cl.bm_no[3] = stage2b_detail::merge_dp32(cl.bd01, cl.bd[2]);
        }
    }
    __syncwarp();
}

// Exact integer-identical O(1) incremental equivalent of clamp_yaku_dist_to_shanten_v73
// using base DP32/DT32 precomputed once per base hand in `cl` (0-2 table loads vs 7 + 34-loop).
__device__ __forceinline__ void clamp_yaku_dist_fast_v73(
    YakuDist16V73& yd,
    const Tables& tables,
    const ClaimWorkV73& cl,
    int rm_face,
    int post_sh,
    int tsets
) noexcept {
    const u8 sh_floor = static_cast<u8>(clamp_int(post_sh, 0, 6));
    auto raise_to = [](u8& field, u8 floor_v) noexcept {
        if (field < 6U && floor_v > field) {
            field = floor_v;
        }
    };

    const int gd = (rm_face >= 0) ? ((rm_face >= 27) ? 3 : (rm_face / 9)) : -1;
    const int r = (rm_face >= 0) ? ((gd == 3) ? (rm_face - 27 + 2) : (rm_face - gd * 9)) : -1;

    if (yd.tanyao < 6U) {
        int d_tan = cl.base_d_tan;
        if (rm_face >= 0 && gd < 3 && r >= 1 && r <= 7) {
            const auto dt_mod =
                stage2b_detail::unpack_dp32(shanten_word(tables, cl.bt[gd] - pow5(r)));
            d_tan = stage2b_detail::combine_dp32(cl.bdt_other[gd], dt_mod, tsets) - 1;
        }
        raise_to(yd.tanyao, static_cast<u8>(clamp_int(d_tan, 0, 6)));
    }

    if (yd.honitsu < 6U || yd.chinitsu < 6U) {
        stage2b_detail::Stage2BShDp32 dp_mod{};
        if (rm_face >= 0) {
            dp_mod = stage2b_detail::unpack_dp32(shanten_word(tables, cl.bc[gd] - pow5(r)));
        }
        const auto dp3 = (gd == 3) ? dp_mod : cl.bd[3];
        int best_hon = 6;
        int best_chi = 6;
        const u32 suit_mask = static_cast<u32>(cl.suit_mask);
        const bool has_honor = (cl.has_honor != 0U);
        for (int s = 0; s < 3; ++s) {
            const u32 sbit = 1U << static_cast<u32>(s);
            if ((suit_mask & ~sbit) != 0U) {
                continue;
            }
            const auto dps = (s == gd) ? dp_mod : cl.bd[s];
            const int dh = stage2b_detail::combine_dp32(dps, dp3, tsets) - 1;
            if (dh < best_hon) {
                best_hon = dh;
            }
            if (!has_honor) {
                const int dc =
                    static_cast<int>((dps.w1 >> static_cast<u32>(tsets * 6)) & 0x3FU) - 1;
                if (dc < best_chi) {
                    best_chi = dc;
                }
            }
        }
        raise_to(yd.honitsu, static_cast<u8>(clamp_int(best_hon, 0, 6)));
        raise_to(yd.chinitsu, static_cast<u8>(clamp_int(best_chi, 0, 6)));
    }

    raise_to(yd.chanta, sh_floor);
    raise_to(yd.junchan, sh_floor);
    raise_to(yd.honroutou, sh_floor);
}

}  // namespace mahcu::cuda_detail
