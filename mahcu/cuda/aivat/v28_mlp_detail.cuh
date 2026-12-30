// Shared AIVAT-28 Plackett-Luce, H3GRP2 MLP, and Vgrp evaluation helpers.
#pragma once

#include "basic_detail.cuh"
#include "imag_detail.cuh"
#include "v28_basic_detail.cuh"

namespace mahcu::aivat_detail {

__device__ __forceinline__ void marginalize_p24_warp_u4(
    float p_lane,
    Sc4 iw,
    const AivatV28WarpSmem& sw,
    int lane,
    float& out_u0,
    float& out_u1,
    float& out_u2,
    float& out_u3
) noexcept {
    const int p0 = (lane < 24) ? static_cast<int>(kPerms24Dev[lane][0]) : -1;
    const int p1 = (lane < 24) ? static_cast<int>(kPerms24Dev[lane][1]) : -1;
    const int p2 = (lane < 24) ? static_cast<int>(kPerms24Dev[lane][2]) : -1;
    auto seat_util = [&](int seat_i, int iw_slot) -> float {
        float c = 0.0F;
        if (lane < 24) {
            const int rk = (p0 == iw_slot) ? 0 : ((p1 == iw_slot) ? 1 : ((p2 == iw_slot) ? 2 : 3));
            c = p_lane * sw.u4[seat_i][rk];
        }
        return warp_sum_f32(c);
    };
    out_u0 = seat_util(0, iw.v0);
    out_u1 = seat_util(1, iw.v1);
    out_u2 = seat_util(2, iw.v2);
    out_u3 = seat_util(3, iw.v3);
}

__device__ __forceinline__ void eval_plackett_luce_24_warp_u4(
    Sc4 sc_pts,
    Sc4 iw,
    int gk,
    int round_limit,
    int sudden_death_rounds,
    bool west_round,
    const AivatV28WarpSmem& sw,
    int lane,
    float& out_u0,
    float& out_u1,
    float& out_u2,
    float& out_u3
) noexcept {
    const float sc_iw0 = static_cast<float>(
        (iw.v0 == 0) ? sc_pts.v0
                     : ((iw.v1 == 0) ? sc_pts.v1 : ((iw.v2 == 0) ? sc_pts.v2 : sc_pts.v3))
    );
    const float sc_iw1 = static_cast<float>(
        (iw.v0 == 1) ? sc_pts.v0
                     : ((iw.v1 == 1) ? sc_pts.v1 : ((iw.v2 == 1) ? sc_pts.v2 : sc_pts.v3))
    );
    const float sc_iw2 = static_cast<float>(
        (iw.v0 == 2) ? sc_pts.v0
                     : ((iw.v1 == 2) ? sc_pts.v1 : ((iw.v2 == 2) ? sc_pts.v2 : sc_pts.v3))
    );
    const float sc_iw3 = static_cast<float>(
        (iw.v0 == 3) ? sc_pts.v0
                     : ((iw.v1 == 3) ? sc_pts.v1 : ((iw.v2 == 3) ? sc_pts.v2 : sc_pts.v3))
    );
    const int end_gk = (west_round && gk > round_limit) ? (round_limit + sudden_death_rounds + 1)
                                                        : (round_limit + 1);
    const float rem_k = fmaxf(1.0F, static_cast<float>(end_gk - gk));
    const float inv_t = 1.0F / (4500.0F * sqrtf(rem_k));
    const float s0 = (sc_iw0 - 25000.0F) * inv_t;
    const float s1 = (sc_iw1 - 25000.0F) * inv_t;
    const float s2 = (sc_iw2 - 25000.0F) * inv_t;
    const float s3 = (sc_iw3 - 25000.0F) * inv_t;
    auto pick_s = [&](int idx) -> float {
        return (idx == 0) ? s0 : ((idx == 1) ? s1 : ((idx == 2) ? s2 : s3));
    };

    float lg = -1.0e30F;
    if (lane < 24) {
        const float v0 = pick_s(static_cast<int>(kPerms24Dev[lane][0]));
        const float v1 = pick_s(static_cast<int>(kPerms24Dev[lane][1]));
        const float v2 = pick_s(static_cast<int>(kPerms24Dev[lane][2]));
        const float v3 = pick_s(static_cast<int>(kPerms24Dev[lane][3]));
        const float m2 = fmaxf(v2, v3);
        const float m1 = fmaxf(v1, m2);
        const float m0 = fmaxf(v0, m1);
        const float lse0 = m0 + logf(expf(v0 - m0) + expf(v1 - m0) + expf(v2 - m0) + expf(v3 - m0));
        const float lse1 = m1 + logf(expf(v1 - m1) + expf(v2 - m1) + expf(v3 - m1));
        const float lse2 = m2 + logf(expf(v2 - m2) + expf(v3 - m2));
        lg = (v0 - lse0) + (v1 - lse1) + (v2 - lse2);
    }
    float mx = lg;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(kFullMask, mx, off));
    }
    const float ep = (lane < 24) ? expf(lg - mx) : 0.0F;
    const float sum = warp_sum_f32(ep);
    const float p_l = (lane < 24) ? (ep * ((sum > 0.0F) ? (1.0F / sum) : (1.0F / 24.0F))) : 0.0F;
    marginalize_p24_warp_u4(p_l, iw, sw, lane, out_u0, out_u1, out_u2, out_u3);
}

// Warp-cooperative exact H3GRP2 (25 -> 128 SiLU -> 128 SiLU -> 24 softmax -> S_4 marginalize)
// forward pass matching hydra3_tpu/cpp/h3grp2_mlp.hpp bit-for-bit with coalesced loads & STACK: 0.
__device__ __forceinline__ void eval_h3grp2_mlp_warp_u4(
    const float* MAHCU_RESTRICT w_dev,
    Sc4 sc_pts,
    Sc4 iw,
    int gk,
    int honba,
    int kyo,
    int round_limit,
    int sudden_death_rounds,
    bool west_round,
    AivatV28WarpSmem& sw,
    int lane,
    float& out_u0,
    float& out_u1,
    float& out_u2,
    float& out_u3
) noexcept {
    const float iws0 = static_cast<float>(
        (iw.v0 == 0) ? sc_pts.v0
                     : ((iw.v1 == 0) ? sc_pts.v1 : ((iw.v2 == 0) ? sc_pts.v2 : sc_pts.v3))
    );
    const float iws1 = static_cast<float>(
        (iw.v0 == 1) ? sc_pts.v0
                     : ((iw.v1 == 1) ? sc_pts.v1 : ((iw.v2 == 1) ? sc_pts.v2 : sc_pts.v3))
    );
    const float iws2 = static_cast<float>(
        (iw.v0 == 2) ? sc_pts.v0
                     : ((iw.v1 == 2) ? sc_pts.v1 : ((iw.v2 == 2) ? sc_pts.v2 : sc_pts.v3))
    );
    const float iws3 = static_cast<float>(
        (iw.v0 == 3) ? sc_pts.v0
                     : ((iw.v1 == 3) ? sc_pts.v1 : ((iw.v2 == 3) ? sc_pts.v2 : sc_pts.v3))
    );
    const float mean = 0.25F * (iws0 + iws1 + iws2 + iws3);
    const int gk_clamped = clamp_int(gk, 0, 11);

    float xv = 0.0F;
    if (lane == 0) {
        xv = static_cast<float>(gk) / 12.0F;
    } else if (lane == 1) {
        xv = static_cast<float>(honba) / 8.0F;
    } else if (lane == 2) {
        xv = static_cast<float>(kyo) / 4.0F;
    } else if (lane >= 3 && lane <= 6) {
        const float v = (lane == 3) ? iws0 : ((lane == 4) ? iws1 : ((lane == 5) ? iws2 : iws3));
        xv = (v - 25000.0F) / 10000.0F;
    } else if (lane >= 7 && lane <= 10) {
        const float v = (lane == 7) ? iws0 : ((lane == 8) ? iws1 : ((lane == 9) ? iws2 : iws3));
        xv = (v - mean) / 10000.0F;
    } else if (lane >= 11 && lane <= 22) {
        xv = ((lane - 11) == gk_clamped) ? 1.0F : 0.0F;
    } else if (lane == 23) {
        xv = (west_round && gk >= round_limit + 1) ? 1.0F : 0.0F;
    } else if (lane == 24) {
        xv = (gk == round_limit || (west_round && gk >= round_limit + sudden_death_rounds)) ? 1.0F
                                                                                            : 0.0F;
    }
    sw.x[lane] = xv;
    __syncwarp();

    // Layer 1: [25] -> [128] SiLU (coalesced transposed W1_t [25, 128])
    float a0 = __ldg(w_dev + kH3Grp2DevB1Off + static_cast<std::size_t>(lane));
    float a1 = __ldg(w_dev + kH3Grp2DevB1Off + static_cast<std::size_t>(lane + 32));
    float a2 = __ldg(w_dev + kH3Grp2DevB1Off + static_cast<std::size_t>(lane + 64));
    float a3 = __ldg(w_dev + kH3Grp2DevB1Off + static_cast<std::size_t>(lane + 96));
    const float* const w1_t = w_dev + kH3Grp2DevW1Off;
#pragma unroll 1
    for (int i = 0; i < 25; ++i) {
        const float xi = sw.x[i];
        const float* const row = w1_t + static_cast<std::size_t>(i) * 128U;
        a0 = fmaf(__ldg(row + lane), xi, a0);
        a1 = fmaf(__ldg(row + lane + 32), xi, a1);
        a2 = fmaf(__ldg(row + lane + 64), xi, a2);
        a3 = fmaf(__ldg(row + lane + 96), xi, a3);
    }
    sw.h1[lane] = a0 / (1.0F + expf(-a0));
    sw.h1[lane + 32] = a1 / (1.0F + expf(-a1));
    sw.h1[lane + 64] = a2 / (1.0F + expf(-a2));
    sw.h1[lane + 96] = a3 / (1.0F + expf(-a3));
    __syncwarp();

    // Layer 2: [128] -> [128] SiLU (coalesced transposed W2_t [128, 128])
    float b0 = __ldg(w_dev + kH3Grp2DevB2Off + static_cast<std::size_t>(lane));
    float b1 = __ldg(w_dev + kH3Grp2DevB2Off + static_cast<std::size_t>(lane + 32));
    float b2 = __ldg(w_dev + kH3Grp2DevB2Off + static_cast<std::size_t>(lane + 64));
    float b3 = __ldg(w_dev + kH3Grp2DevB2Off + static_cast<std::size_t>(lane + 96));
    const float* const w2_t = w_dev + kH3Grp2DevW2Off;
#pragma unroll 1
    for (int i = 0; i < 128; ++i) {
        const float hi = sw.h1[i];
        const float* const row = w2_t + static_cast<std::size_t>(i) * 128U;
        b0 = fmaf(__ldg(row + lane), hi, b0);
        b1 = fmaf(__ldg(row + lane + 32), hi, b1);
        b2 = fmaf(__ldg(row + lane + 64), hi, b2);
        b3 = fmaf(__ldg(row + lane + 96), hi, b3);
    }
    sw.h2[lane] = b0 / (1.0F + expf(-b0));
    sw.h2[lane + 32] = b1 / (1.0F + expf(-b1));
    sw.h2[lane + 64] = b2 / (1.0F + expf(-b2));
    sw.h2[lane + 96] = b3 / (1.0F + expf(-b3));
    __syncwarp();

    // Layer 3: [128] -> [24] Softmax (coalesced transposed padded W3_t [128, 32])
    float lg = -1.0e30F;
    if (lane < 24) {
        lg = __ldg(w_dev + kH3Grp2DevB3Off + static_cast<std::size_t>(lane));
        const float* const w3_t = w_dev + kH3Grp2DevW3Off;
#pragma unroll 1
        for (int i = 0; i < 128; ++i) {
            lg = fmaf(__ldg(w3_t + static_cast<std::size_t>(i) * 32U + lane), sw.h2[i], lg);
        }
    }
    float mx = lg;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(kFullMask, mx, off));
    }
    const float ep = (lane < 24) ? expf(lg - mx) : 0.0F;
    const float sum = warp_sum_f32(ep);
    const float p_l = (lane < 24) ? (ep * ((sum > 0.0F) ? (1.0F / sum) : (1.0F / 24.0F))) : 0.0F;
    marginalize_p24_warp_u4(p_l, iw, sw, lane, out_u0, out_u1, out_u2, out_u3);
}

__device__ __forceinline__ void eval_vgrp_state_warp(
    const float* MAHCU_RESTRICT w_dev,
    Sc4 sc_pts,
    Sc4 iw,
    int oya,
    int round_i,
    int honba,
    int kyo,
    bool is_post_kyoku,
    bool dealer_cont,
    int round_limit,
    int target_score,
    int sudden_death_rounds,
    u8 flags,
    bool pl24_fallback,
    AivatV28WarpSmem& sw,
    int lane,
    float& out_u0,
    float& out_u1,
    float& out_u2,
    float& out_u3
) noexcept {
    const bool west_r = (flags & kV28FlagWestRound) != 0U;
    const bool agari_r = (flags & kV28FlagAgariyame) != 0U;
    const bool tobi_r = (flags & kV28FlagTobi) != 0U;
    bool ended = false;
    int gk = round_i;
    if (is_post_kyoku) {
        ended = h3grp2_game_ends_dev(
            sc_pts,
            iw,
            oya,
            round_i,
            dealer_cont,
            round_limit,
            target_score,
            sudden_death_rounds,
            west_r,
            agari_r,
            tobi_r
        );
        gk = dealer_cont ? round_i : (round_i + 1);
    } else {
        const int max_gk = round_limit + (west_r ? sudden_death_rounds : 0);
        ended = (round_i > max_gk) ||
            (tobi_r && (sc_pts.v0 < 0 || sc_pts.v1 < 0 || sc_pts.v2 < 0 || sc_pts.v3 < 0));
    }
    if (ended) {
        out_u0 = sw.u4[0][h3grp2_compute_rank_dev(sc_pts, iw, 0)];
        out_u1 = sw.u4[1][h3grp2_compute_rank_dev(sc_pts, iw, 1)];
        out_u2 = sw.u4[2][h3grp2_compute_rank_dev(sc_pts, iw, 2)];
        out_u3 = sw.u4[3][h3grp2_compute_rank_dev(sc_pts, iw, 3)];
        return;
    }
    if (w_dev != nullptr) {
        eval_h3grp2_mlp_warp_u4(
            w_dev,
            sc_pts,
            iw,
            gk,
            honba,
            kyo,
            round_limit,
            sudden_death_rounds,
            west_r,
            sw,
            lane,
            out_u0,
            out_u1,
            out_u2,
            out_u3
        );
        return;
    }
    if (pl24_fallback) {
        eval_plackett_luce_24_warp_u4(
            sc_pts,
            iw,
            gk,
            round_limit,
            sudden_death_rounds,
            west_r,
            sw,
            lane,
            out_u0,
            out_u1,
            out_u2,
            out_u3
        );
        return;
    }
    const Sc4 sc100{sc_pts.v0 / 100, sc_pts.v1 / 100, sc_pts.v2 / 100, sc_pts.v3 / 100};
    const bool dc_eff = is_post_kyoku ? dealer_cont : false;
    out_u0 = eval_score_util_u4_gpu(
        sc100,
        iw,
        round_i,
        oya,
        dc_eff,
        0,
        sw.u4[0][0],
        sw.u4[0][1],
        sw.u4[0][2],
        sw.u4[0][3]
    );
    out_u1 = eval_score_util_u4_gpu(
        sc100,
        iw,
        round_i,
        oya,
        dc_eff,
        1,
        sw.u4[1][0],
        sw.u4[1][1],
        sw.u4[1][2],
        sw.u4[1][3]
    );
    out_u2 = eval_score_util_u4_gpu(
        sc100,
        iw,
        round_i,
        oya,
        dc_eff,
        2,
        sw.u4[2][0],
        sw.u4[2][1],
        sw.u4[2][2],
        sw.u4[2][3]
    );
    out_u3 = eval_score_util_u4_gpu(
        sc100,
        iw,
        round_i,
        oya,
        dc_eff,
        3,
        sw.u4[3][0],
        sw.u4[3][1],
        sw.u4[3][2],
        sw.u4[3][3]
    );
}

__device__ __forceinline__ u32 compute_seen_red_mask_warp(
    const fast::DeviceBatch& batch,
    const fast::ColdMeta& cm,
    int g,
    u32 dm,
    int n_dora,
    int lane
) noexcept {
    u32 mask = 0U;
    if (lane < kPlayers) {
        const u32 hz = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + lane)];
        mask |= (hz >> 21U) & 7U;
        const int mc = static_cast<int>((hz >> 24U) & 7U);
        for (int m = 0; m < mc && m < kMaxMelds; ++m) {
            const u16 mw = batch.melds[fast::aosoa_idx(g, 16, lane * 4 + m)];
            if (!meld_is_empty(mw) && meld_contains_red(mw)) {
                const int tgt = meld_target_type(mw);
                if (tgt >= 0 && tgt < 27) {
                    mask |= 1U << static_cast<u32>(tgt / 9);
                }
            }
        }
    }
    if (lane < kMaxRiverTiles) {
#pragma unroll
        for (int p = 0; p < kPlayers; ++p) {
            const int dc = static_cast<int>((dm >> static_cast<u32>(p * 5)) & 31U);
            if (lane < dc) {
                const u16 rv = batch.river[fast::aosoa_idx(g, 96, p * 24 + lane)];
                if (rv != kEmptyRiver && !river_is_called_away(rv)) {
                    const int rt = river_tile(rv);
                    if (rt >= kTileTypes && rt < kTileTypesWithRed) {
                        mask |= 1U << static_cast<u32>(rt - kTileTypes);
                    }
                }
            }
        }
    }
    if (lane < n_dora && lane < kMaxDoraIndicators) {
        const int di = static_cast<int>(cm.dora_indicators[lane]);
        if (di >= kTileTypes && di < kTileTypesWithRed) {
            mask |= 1U << static_cast<u32>(di - kTileTypes);
        }
    }
    return warp_or_u32(mask) & 7U;
}

__device__ __forceinline__ bool is_suji_to_mask_dev(u64 genb_mask, int f) noexcept {
    if (f >= 27) {
        return false;
    }
    const int r = f % 9;
    const int b = f - r;
    if (r <= 2) {
        return ((genb_mask >> static_cast<u32>(b + r + 3)) & 1ULL) != 0ULL;
    }
    if (r >= 6) {
        return ((genb_mask >> static_cast<u32>(b + r - 3)) & 1ULL) != 0ULL;
    }
    return (((genb_mask >> static_cast<u32>(b + r - 3)) & 1ULL) != 0ULL) &&
        (((genb_mask >> static_cast<u32>(b + r + 3)) & 1ULL) != 0ULL);
}

__device__ __forceinline__ int compute_tenpai_best_wait_width_gpu(
    const Tables& tables,
    u32 ahm,
    u32 ahp,
    u32 ahs,
    u32 ahz,
    int amc,
    const u8* uface_sh,
    int draw_f
) noexcept {
    bool connected = (swar_face_cnt(ahm, ahp, ahs, ahz, draw_f) > 0);
    if (!connected && draw_f < 27) {
        const int r = draw_f % 9;
        const int b = draw_f - r;
        const int lo = (r >= 2) ? (r - 2) : 0;
        const int hi = (r <= 6) ? (r + 2) : 8;
        for (int nr = lo; nr <= hi; ++nr) {
            if (swar_face_cnt(ahm, ahp, ahs, ahz, b + nr) > 0) {
                connected = true;
                break;
            }
        }
    }
    if (!connected) {
        return 0;
    }

    u32 tm = ahm;
    u32 tp = ahp;
    u32 ts = ahs;
    u32 tz = ahz;
    swar_add_face(tm, tp, ts, tz, draw_f, 1);

    int best_w = 0;
#pragma unroll 1
    for (int d = 0; d < kTileTypes; ++d) {
        if (d == draw_f || swar_face_cnt(tm, tp, ts, tz, d) <= 0) {
            continue;
        }
        u32 dm = tm;
        u32 dp = tp;
        u32 ds = ts;
        u32 dz = tz;
        imag_sub_type34_regs(dm, dp, ds, dz, d);
        u64 wmask = swar::fast_can_win_mask<false>(tables, dm, dp, ds, dz);
        if (amc == 0 && swar::fast_kokushi_candidate(dm, dp, ds)) {
            wmask |= kokushi_wait_mask_reg(dm, dp, ds, dz);
        }
        int w_cnt = 0;
        while (wmask != 0ULL) {
            const int w = fast::ctz64(wmask);
            wmask &= wmask - 1ULL;
            const int rem = static_cast<int>(uface_sh[w]) - ((w == draw_f) ? 1 : 0);
            if (rem > 0) {
                w_cnt += rem;
            }
        }
        if (w_cnt > best_w) {
            best_w = w_cnt;
        }
    }
    return best_w;
}

}  // namespace mahcu::aivat_detail
