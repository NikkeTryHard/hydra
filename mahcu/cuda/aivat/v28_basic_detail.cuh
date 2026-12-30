// Shared AIVAT-28 score-utility, rank, and game-end helpers.
#pragma once

#include "basic_detail.cuh"

namespace mahcu::aivat_detail {

// VR-3 AIVAT-28 (A6a) extra-8 analytical channels + GPU H3GRP2 V_grp MLP kernels (all STACK: 0).
static_assert(
    std::endian::native == std::endian::little,
    "H3GRP2 binary ABI requires little-endian host"
);

__device__ __constant__ u8 kPerms24Dev[24][4] = {
    {0, 1, 2, 3}, {0, 1, 3, 2}, {0, 2, 1, 3}, {0, 2, 3, 1}, {0, 3, 1, 2}, {0, 3, 2, 1},
    {1, 0, 2, 3}, {1, 0, 3, 2}, {1, 2, 0, 3}, {1, 2, 3, 0}, {1, 3, 0, 2}, {1, 3, 2, 0},
    {2, 0, 1, 3}, {2, 0, 3, 1}, {2, 1, 0, 3}, {2, 1, 3, 0}, {2, 3, 0, 1}, {2, 3, 1, 0},
    {3, 0, 1, 2}, {3, 0, 2, 1}, {3, 1, 0, 2}, {3, 1, 2, 0}, {3, 2, 0, 1}, {3, 2, 1, 0},
};

constexpr u8 kV28FlagUseRed = static_cast<u8>(1U << 0U);
constexpr u8 kV28FlagWestRound = static_cast<u8>(1U << 1U);
constexpr u8 kV28FlagAgariyame = static_cast<u8>(1U << 2U);
constexpr u8 kV28FlagTobi = static_cast<u8>(1U << 3U);
constexpr u8 kV28FlagAccumulate = static_cast<u8>(1U << 4U);

__device__ __forceinline__ u32 warp_or_u32(u32 v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v |= __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ Sc4 h3grp2_sanitize_iw_dev(Sc4 iw_in) noexcept {
    u32 mask = 0U;
    if (iw_in.v0 >= 0 && iw_in.v0 < 4) {
        mask |= 1U << static_cast<u32>(iw_in.v0);
    }
    if (iw_in.v1 >= 0 && iw_in.v1 < 4) {
        mask |= 1U << static_cast<u32>(iw_in.v1);
    }
    if (iw_in.v2 >= 0 && iw_in.v2 < 4) {
        mask |= 1U << static_cast<u32>(iw_in.v2);
    }
    if (iw_in.v3 >= 0 && iw_in.v3 < 4) {
        mask |= 1U << static_cast<u32>(iw_in.v3);
    }
    if (mask != 0xFU) {
        return {0, 1, 2, 3};
    }
    return iw_in;
}

__device__ __forceinline__ int h3grp2_compute_rank_dev(Sc4 sc_pts, Sc4 iw, int target) noexcept {
    const int t = target & 3;
    const int st = sc4_get(sc_pts, t);
    const int wt = sc4_get(iw, t);
    int rk = 0;
    if (0 != t && (sc_pts.v0 > st || (sc_pts.v0 == st && iw.v0 < wt))) {
        ++rk;
    }
    if (1 != t && (sc_pts.v1 > st || (sc_pts.v1 == st && iw.v1 < wt))) {
        ++rk;
    }
    if (2 != t && (sc_pts.v2 > st || (sc_pts.v2 == st && iw.v2 < wt))) {
        ++rk;
    }
    if (3 != t && (sc_pts.v3 > st || (sc_pts.v3 == st && iw.v3 < wt))) {
        ++rk;
    }
    return rk;
}

__device__ __forceinline__ bool h3grp2_game_ends_dev(
    Sc4 sc_pts,
    Sc4 iw,
    int dealer,
    int round_num,
    bool dealer_cont,
    int round_limit,
    int target_score,
    int sudden_death_rounds,
    bool west_round,
    bool agariyame,
    bool tobi
) noexcept {
    if (tobi && (sc_pts.v0 < 0 || sc_pts.v1 < 0 || sc_pts.v2 < 0 || sc_pts.v3 < 0)) {
        return true;
    }
    const bool final_round = (round_num >= round_limit);
    const bool last_extra = (round_num >= round_limit + sudden_death_rounds);
    const bool deal_passes =
        !dealer_cont || (agariyame && h3grp2_compute_rank_dev(sc_pts, iw, dealer & 3) == 0);
    const int mx01 = (sc_pts.v0 > sc_pts.v1) ? sc_pts.v0 : sc_pts.v1;
    const int mx23 = (sc_pts.v2 > sc_pts.v3) ? sc_pts.v2 : sc_pts.v3;
    const int best_sc = (mx01 > mx23) ? mx01 : mx23;
    if (west_round) {
        return (last_extra && !dealer_cont) ||
            (final_round && deal_passes && best_sc >= target_score);
    }
    return final_round && deal_passes;
}

__device__ __forceinline__ float eval_score_util_u4_gpu(
    Sc4 sc100,
    Sc4 iw,
    int round_idx,
    int oya,
    bool dealer_cont,
    int hero,
    float u0,
    float u1,
    float u2,
    float u3
) noexcept {
    const bool tobi = (sc100.v0 < 0) || (sc100.v1 < 0) || (sc100.v2 < 0) || (sc100.v3 < 0);
    int best_sc = sc100.v0;
    if (sc100.v1 > best_sc) {
        best_sc = sc100.v1;
    }
    if (sc100.v2 > best_sc) {
        best_sc = sc100.v2;
    }
    if (sc100.v3 > best_sc) {
        best_sc = sc100.v3;
    }
    const int sh = sc4_get(sc100, hero);
    const int ih = sc4_get(iw, hero);
    const int hero_rk = h3grp2_compute_rank_dev(sc100, iw, hero);
    const int oya_rk = h3grp2_compute_rank_dev(sc100, iw, oya);

    const bool final_r = (round_idx >= 7);
    const bool deal_pass = (!dealer_cont) || (oya_rk == 0);
    const bool ended =
        tobi || (round_idx >= 11 && !dealer_cont) || (final_r && deal_pass && best_sc >= 300);
    if (ended) {
        return (hero_rk == 0) ? u0 : ((hero_rk == 1) ? u1 : ((hero_rk == 2) ? u2 : u3));
    }

    const int next_r = dealer_cont ? round_idx : (round_idx + 1);
    const float rem = fmaxf(1.0F, static_cast<float>(8 - next_r));
    const float inv_sig = 1.0F / (44.0F * sqrtf(rem));
    const float eff_h = static_cast<float>(sh + 14 * rem_dealer_turns(next_r, ih));
    float p0 = 1.0F;
    float p1 = 0.0F;
    float p2 = 0.0F;
    float p3 = 0.0F;
    auto fold_opp = [&](int q, int sq, int iq) {
        if (q == hero) {
            return;
        }
        const float eff_q = static_cast<float>(sq + 14 * rem_dealer_turns(next_r, iq));
        const float z = (eff_q - eff_h) * inv_sig + ((iq < ih) ? 0.015F : -0.015F);
        const float p_behind = 1.0F / (1.0F + expf(-z));
        const float p_ahead = 1.0F - p_behind;
        p3 = p3 * p_ahead + p2 * p_behind;
        p2 = p2 * p_ahead + p1 * p_behind;
        p1 = p1 * p_ahead + p0 * p_behind;
        p0 = p0 * p_ahead;
    };
    fold_opp(0, sc100.v0, iw.v0);
    fold_opp(1, sc100.v1, iw.v1);
    fold_opp(2, sc100.v2, iw.v2);
    fold_opp(3, sc100.v3, iw.v3);
    return p0 * u0 + p1 * u1 + p2 * u2 + p3 * u3;
}

struct alignas(16) AivatV28WarpSmem {
    float x[32];
    float h1[128];
    float h2[128];
    float u4[kPlayers][4];
    float base_vgrp[kPlayers];
    float base_pl[kPlayers];
    float lev_vgrp[kPlayers];
    float lev_pl[kPlayers];
    float v_plus[kPlayers];
    float sh_val[kPlayers];
    float uk_val[kPlayers];
    float vshift_exp[kPlayers];
    float vshift_obs[kPlayers];
    float out_ch[kPlayers][kAivatV28ExtraChannels];
    u64 nonfur_cw[kPlayers];
    u64 own_disc[kPlayers];
    u64 genb[3];
    int rii_slot[kPlayers];
    u8 uface[40];
};

static_assert(sizeof(AivatV28WarpSmem) % 16U == 0U, "AivatV28WarpSmem 16B alignment");

}  // namespace mahcu::aivat_detail
