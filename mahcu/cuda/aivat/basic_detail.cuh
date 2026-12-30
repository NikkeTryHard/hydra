// Shared AIVAT Tier-0++ device helpers (shanten, SWAR hand, score utility).
#pragma once

#include <cuda_runtime.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "../aivat_launch.hpp"
#include "../fast_hand.hpp"
#include "../fast_state.hpp"
#include "config_detail.cuh"
#include "mahcu/action.hpp"
#include "mahcu/aivat.hpp"
#include "mahcu/common.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/river.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/token_wire_v71.hpp"
#include "mahcu/wall.hpp"

namespace mahcu::aivat_detail {

__device__ __forceinline__ float warp_sum_f32(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ int warp_sum_i32(int v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ int dora_next_face(int f34) noexcept {
    if (f34 < 27) {
        const int s = f34 / 9;
        const int r = f34 - s * 9;
        return s * 9 + ((r == 8) ? 0 : (r + 1));
    }
    if (f34 < 31) {
        return 27 + ((f34 == 30) ? 0 : (f34 - 26));
    }
    return 31 + ((f34 == 33) ? 0 : (f34 - 30));
}

__device__ __forceinline__ int omote_dora_mult(
    const fast::ColdMeta& cm,
    int n_dora,
    int f34
) noexcept {
    int mult = 0;
    for (int d = 0; d < n_dora && d < kMaxDoraIndicators; ++d) {
        const int di = static_cast<int>(cm.dora_indicators[d]);
        if (di >= 0 && dora_next_face(to_tile_type(di)) == f34) {
            ++mult;
        }
    }
    return mult;
}

__device__ __forceinline__ int swar_face_cnt(u32 hm, u32 hp, u32 hs, u32 hz, int f) noexcept {
    if (f < 9)
        return static_cast<int>((hm >> static_cast<u32>(f * 3)) & 7U);
    if (f < 18)
        return static_cast<int>((hp >> static_cast<u32>((f - 9) * 3)) & 7U);
    if (f < 27)
        return static_cast<int>((hs >> static_cast<u32>((f - 18) * 3)) & 7U);
    return static_cast<int>((hz >> static_cast<u32>((f - 27) * 3)) & 7U);
}

__device__ __forceinline__ void swar_add_face(
    u32& hm,
    u32& hp,
    u32& hs,
    u32& hz,
    int f,
    int delta
) noexcept {
    const u32 d = static_cast<u32>(delta);
    if (f < 9) {
        hm += (d << static_cast<u32>(f * 3)) + (d << 27U);
    } else if (f < 18) {
        hp += (d << static_cast<u32>((f - 9) * 3)) + (d << 27U);
    } else if (f < 27) {
        hs += (d << static_cast<u32>((f - 18) * 3)) + (d << 27U);
    } else {
        hz += (d << static_cast<u32>((f - 27) * 3));
    }
}

__device__ __forceinline__ void swar_sub_tile37(
    u32& hm,
    u32& hp,
    u32& hs,
    u32& hz,
    int t37
) noexcept {
    if (t37 < 0 || t37 >= 37)
        return;
    const int f = to_tile_type(t37);
    if (f < 9) {
        hm -= (1U << static_cast<u32>(f * 3)) + (1U << 27U);
    } else if (f < 18) {
        hp -= (1U << static_cast<u32>((f - 9) * 3)) + (1U << 27U);
    } else if (f < 27) {
        hs -= (1U << static_cast<u32>((f - 18) * 3)) + (1U << 27U);
    } else {
        hz -= (1U << static_cast<u32>((f - 27) * 3));
    }
    if (t37 >= 34) {
        hz &= ~(1U << static_cast<u32>(21 + (t37 - 34)));
    }
}

__device__ __forceinline__ int suit_code9(u32 w) noexcept {
    int code = 0;
#pragma unroll
    for (int r = 0; r < 9; ++r) {
        const int c = static_cast<int>((w >> static_cast<u32>(r * 3)) & 7U);
        code += c * pow5(r);
    }
    return code;
}

__device__ __forceinline__ int honor_code7(u32 hz) noexcept {
    int code = static_cast<int>(kSuitCodeCount);
#pragma unroll
    for (int r = 0; r < 7; ++r) {
        const int c = static_cast<int>((hz >> static_cast<u32>(r * 3)) & 7U);
        code += c * pow5(r + 2);
    }
    return code;
}

__device__ __forceinline__ int shanten_swar_fast(
    const Tables& tables,
    u32 hm,
    u32 hp,
    u32 hs,
    u32 hz
) noexcept {
    const int mc = static_cast<int>((hz >> 24U) & 7U);
    const int tsets = (mc <= 4) ? (4 - mc) : 0;
    const u32 w0 = swar::table_ldg(tables.shanten + suit_code9(hm));
    const u32 w1 = swar::table_ldg(tables.shanten + suit_code9(hp));
    const u32 w2 = swar::table_ldg(tables.shanten + suit_code9(hs));
    const u32 w3 = swar::table_ldg(tables.shanten + honor_code7(hz));
    u8 a0[5], a1[5], b0[5], b1[5], m01_0[5], m01_1[5], m23_0[5], m23_1[5];
    v71_detail::unpack_sh_row_u8(w0, a0, a1);
    v71_detail::unpack_sh_row_u8(w1, b0, b1);
    v71_detail::merge_sh_dp_u8(a0, a1, b0, b1, m01_0, m01_1);
    v71_detail::unpack_sh_row_u8(w2, a0, a1);
    v71_detail::unpack_sh_row_u8(w3, b0, b1);
    v71_detail::merge_sh_dp_u8(a0, a1, b0, b1, m23_0, m23_1);
    auto comb_const = [&](auto ts_c) -> int {
        constexpr int kTs = decltype(ts_c)::value;
        int res = 100;
#pragma unroll
        for (int i = 0; i <= kTs; ++i) {
            const int j = kTs - i;
            const int c0 = static_cast<int>(m01_0[i]) + static_cast<int>(m23_1[j]);
            const int c1 = static_cast<int>(m01_1[i]) + static_cast<int>(m23_0[j]);
            if (c0 < res)
                res = c0;
            if (c1 < res)
                res = c1;
        }
        return res;
    };
    int best = 100;
    if (tsets == 4)
        best = comb_const(std::integral_constant<int, 4>{}) - 1;
    else if (tsets == 3)
        best = comb_const(std::integral_constant<int, 3>{}) - 1;
    else if (tsets == 2)
        best = comb_const(std::integral_constant<int, 2>{}) - 1;
    else if (tsets == 1)
        best = comb_const(std::integral_constant<int, 1>{}) - 1;
    else
        best = comb_const(std::integral_constant<int, 0>{}) - 1;
    if (mc == 0) {
        int pairs = 0;
        int kinds = 0;
        int opairs = 0;
        int okinds = 0;
        auto scan_suit = [&](u32 w) {
#pragma unroll
            for (int r = 0; r < 9; ++r) {
                const int c = static_cast<int>((w >> static_cast<u32>(r * 3)) & 7U);
                pairs += (c >= 2) ? 1 : 0;
                kinds += (c > 0) ? 1 : 0;
                if (r == 0 || r == 8) {
                    opairs += (c >= 2) ? 1 : 0;
                    okinds += (c > 0) ? 1 : 0;
                }
            }
        };
        scan_suit(hm);
        scan_suit(hp);
        scan_suit(hs);
#pragma unroll
        for (int r = 0; r < 7; ++r) {
            const int c = static_cast<int>((hz >> static_cast<u32>(r * 3)) & 7U);
            pairs += (c >= 2) ? 1 : 0;
            kinds += (c > 0) ? 1 : 0;
            opairs += (c >= 2) ? 1 : 0;
            okinds += (c > 0) ? 1 : 0;
        }
        const int mk = (kinds < 7) ? (7 - kinds) : 0;
        const int dp = 6 - pairs + mk;
        const int dor = 13 - okinds - ((opairs > 0) ? 1 : 0);
        if (dp < best)
            best = dp;
        if (dor < best)
            best = dor;
    }
    return best;
}

// Calibrated register-only score-to-utility estimator (exact terminal on tobi/oorasu,
// calibrated Tenhou Houou logistic scale + remaining dealership drift earlier; strictly G^- measurable!).
struct Util3 {
    float u7d;
    float umr;
    float upl;
};

struct Sc4 {
    int v0, v1, v2, v3;
};

__device__ __forceinline__ int sc4_get(Sc4 s, int p) noexcept {
    return (p == 0) ? s.v0 : ((p == 1) ? s.v1 : ((p == 2) ? s.v2 : s.v3));
}

__device__ __forceinline__ void sc4_add(Sc4& s, int p, int d) noexcept {
    if (p == 0)
        s.v0 += d;
    else if (p == 1)
        s.v1 += d;
    else if (p == 2)
        s.v2 += d;
    else
        s.v3 += d;
}

__device__ __forceinline__ int rem_dealer_turns(int next_r, int iw_p) noexcept {
    if (next_r >= 8) {
        return 0;
    }
    const int rem_r = 8 - next_r;
    const int offset = (iw_p - (next_r & 3)) & 3;
    return (rem_r >> 2) + ((offset < (rem_r & 3)) ? 1 : 0);
}

__device__ __forceinline__ Util3
eval_score_util_gpu(Sc4 sc, Sc4 iw, int round_idx, int oya, bool dealer_cont, int hero) noexcept {
    const bool tobi = (sc.v0 < 0) || (sc.v1 < 0) || (sc.v2 < 0) || (sc.v3 < 0);
    int best_sc = sc.v0;
    if (sc.v1 > best_sc)
        best_sc = sc.v1;
    if (sc.v2 > best_sc)
        best_sc = sc.v2;
    if (sc.v3 > best_sc)
        best_sc = sc.v3;
    const int sh = sc4_get(sc, hero);
    const int ih = sc4_get(iw, hero);
    const int so = sc4_get(sc, oya);
    const int io = sc4_get(iw, oya);
    int hero_rk = 0;
    int oya_rk = 0;
    auto chk_rk = [&](int sp, int ip) {
        if (sp > sh || (sp == sh && ip < ih))
            ++hero_rk;
        if (sp > so || (sp == so && ip < io))
            ++oya_rk;
    };
    chk_rk(sc.v0, iw.v0);
    chk_rk(sc.v1, iw.v1);
    chk_rk(sc.v2, iw.v2);
    chk_rk(sc.v3, iw.v3);

    const bool final_r = (round_idx >= 7);
    const bool deal_pass = (!dealer_cont) || (oya_rk == 0);
    const bool ended =
        tobi || (round_idx >= 11 && !dealer_cont) || (final_r && deal_pass && best_sc >= 300);

    if (ended) {
        const float u7 =
            (hero_rk == 0) ? 90.0F : ((hero_rk == 1) ? 45.0F : ((hero_rk == 2) ? 0.0F : -135.0F));
        const float um = static_cast<float>(hero_rk + 1);
        const float up = (hero_rk == 0)
            ? 0.75F
            : ((hero_rk == 1) ? (5.0F / 12.0F)
                              : ((hero_rk == 2) ? (-1.0F / 12.0F) : (-13.0F / 12.0F)));
        return {u7, um, up};
    }

    // Calibrated Tenhou Houou logistic scale: pairwise score-diff std is ~8,000*sqrt(rem) pts,
    // so logistic scale s = std * sqrt(3)/pi ~= 4,400*sqrt(rem) pts (44.0 in hundreds).
    // Include +1,400 pts (+14) expected-value drift per remaining dealer round.
    const int next_r = dealer_cont ? round_idx : (round_idx + 1);
    const float rem = fmaxf(1.0F, static_cast<float>(8 - next_r));
    const float inv_sig = 1.0F / (44.0F * sqrtf(rem));
    const float eff_h = static_cast<float>(sh + 14 * rem_dealer_turns(next_r, ih));
    float p0 = 1.0F, p1 = 0.0F, p2 = 0.0F, p3 = 0.0F;
    auto fold_opp = [&](int q, int sq, int iq) {
        if (q == hero)
            return;
        const float eff_q = static_cast<float>(sq + 14 * rem_dealer_turns(next_r, iq));
        const float z = (eff_q - eff_h) * inv_sig + ((iq < ih) ? 0.015F : -0.015F);
        const float p_behind = 1.0F / (1.0F + expf(-z));
        const float p_ahead = 1.0F - p_behind;
        p3 = p3 * p_ahead + p2 * p_behind;
        p2 = p2 * p_ahead + p1 * p_behind;
        p1 = p1 * p_ahead + p0 * p_behind;
        p0 = p0 * p_ahead;
    };
    fold_opp(0, sc.v0, iw.v0);
    fold_opp(1, sc.v1, iw.v1);
    fold_opp(2, sc.v2, iw.v2);
    fold_opp(3, sc.v3, iw.v3);
    return {
        p0 * 90.0F + p1 * 45.0F - p3 * 135.0F,
        p0 * 1.0F + p1 * 2.0F + p2 * 3.0F + p3 * 4.0F,
        p0 * 0.75F + p1 * (5.0F / 12.0F) - p2 * (1.0F / 12.0F) - p3 * (13.0F / 12.0F),
    };
}

__device__ __forceinline__ int ceil100_d(int x) noexcept {
    return ((x + 99) / 100) * 100;
}

__device__ __forceinline__ Sc4 apply_win_sc100(
    Sc4 base,
    int winner,
    int target,
    int oya,
    int honba,
    int kyotaku,
    int bp
) noexcept {
    Sc4 out = base;
    if (winner == target) {
        int tot = 0;
        if (winner == oya) {
            const int each = (ceil100_d(bp * 2) / 100) + honba;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                if (p == winner)
                    continue;
                sc4_add(out, p, -each);
                tot += each;
            }
        } else {
            const int dpay = (ceil100_d(bp * 2) / 100) + honba;
            const int npay = (ceil100_d(bp) / 100) + honba;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                if (p == winner)
                    continue;
                const int pay = (p == oya) ? dpay : npay;
                sc4_add(out, p, -pay);
                tot += pay;
            }
        }
        sc4_add(out, winner, tot + 10 * kyotaku);
    } else {
        const int mult = (winner == oya) ? 6 : 4;
        const int pay = (ceil100_d(bp * mult) / 100) + 3 * honba;
        sc4_add(out, target, -pay);
        sc4_add(out, winner, pay + 10 * kyotaku);
    }
    return out;
}

}  // namespace mahcu::aivat_detail
