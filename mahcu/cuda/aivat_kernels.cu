// Baked-in GPU Tier-0 AIVAT kernels (Factorization A, unified unseen pool U)
// operating directly on mahcu::fast::DeviceBatch AoSoA-32 state.
//
// Zero-leakage invariant:
//   - Draw, deal, and kan-dora expectations NEVER read batch.deck or ura_dora_indicators.
//   - Pre-draw/pre-reveal unseen counts are derived strictly from
//     (136 - all 4 hands - visible unclaimed rivers - all 4 melds - revealed omote dora).
//   - Pre-action ura-dora correction is gated strictly on pre-ura-flip state
//     (kActionTsumo/kActionRon by a riichi player with pending_winners == 0) and uses
//     exact hypergeometric DP over the unified unseen pool U.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

#include "fast_state.hpp"
#include "mahcu/action.hpp"
#include "mahcu/aivat.hpp"
#include "mahcu/common.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/river.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/token_wire_v71.hpp"
#include "mahcu/yaku.hpp"

namespace mahcu::aivat_detail {

namespace {

constexpr u32 kFullMask = 0xFFFFFFFFU;
constexpr int kWarpsPerBlock = 4;
constexpr int kBlockThreads = kWarpsPerBlock * 32;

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

// Fast smooth score-to-utility estimator in registers (exact terminal on tobi/oorasu,
// smooth pairwise logistic rank expectation earlier; strictly G^- measurable!).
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

    const int next_r = dealer_cont ? round_idx : (round_idx + 1);
    const float rem = fmaxf(1.0F, static_cast<float>(8 - next_r));
    const float inv_sig = 1.0F / (62.0F * sqrtf(rem));
    float p0 = 1.0F, p1 = 0.0F, p2 = 0.0F, p3 = 0.0F;
    auto fold_opp = [&](int q, int sq, int iq) {
        if (q == hero)
            return;
        const float z = static_cast<float>(sq - sh) * inv_sig + ((iq < ih) ? 0.015F : -0.015F);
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

// Compute exact face count in visible tables (all 4 hands + unclaimed rivers + melds + revealed dora)
// for a single face `f in 0..33` using zero stack memory!
__device__ __forceinline__ int compute_visible_face_cnt(
    const fast::DeviceBatch& batch,
    const fast::ColdMeta& cm,
    int g,
    u32 dm,
    int n_dora,
    int f
) noexcept {
    int vis = 0;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const u32 hm = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandM0 + p)];
        const u32 hp = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandP0 + p)];
        const u32 hs = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandS0 + p)];
        const u32 hz = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + p)];
        vis += swar_face_cnt(hm, hp, hs, hz, f);

        const int dc = static_cast<int>((dm >> static_cast<u32>(p * 5)) & 31U);
        for (int i = 0; i < dc && i < kMaxRiverTiles; ++i) {
            const u16 rv = batch.river[fast::aosoa_idx(g, 96, p * 24 + i)];
            if (rv != kEmptyRiver && !river_is_called_away(rv) &&
                to_tile_type(river_tile(rv)) == f) {
                ++vis;
            }
        }
        const int mc = static_cast<int>((hz >> 24U) & 7U);
        for (int m = 0; m < mc && m < kMaxMelds; ++m) {
            const u16 mw = batch.melds[fast::aosoa_idx(g, 16, p * 4 + m)];
            if (meld_is_empty(mw))
                continue;
            const int tgt = meld_target_type(mw);
            if (meld_is_chi(mw)) {
                const int lo = tgt - chi_index(meld_action(mw));
                if (f >= lo && f < lo + 3)
                    ++vis;
            } else if (tgt == f) {
                vis += meld_is_kan(mw) ? 4 : 3;
            }
        }
    }
    for (int d = 0; d < n_dora && d < kMaxDoraIndicators; ++d) {
        const int di = static_cast<int>(cm.dora_indicators[d]);
        if (di >= 0 && to_tile_type(di) == f)
            ++vis;
    }
    return vis;
}

__device__ __forceinline__ int player_meld_face_cnt(
    const fast::DeviceBatch& batch,
    int g,
    int p,
    u32 hz,
    int f
) noexcept {
    int c = 0;
    const int mc = static_cast<int>((hz >> 24U) & 7U);
    for (int m = 0; m < mc && m < kMaxMelds; ++m) {
        const u16 mw = batch.melds[fast::aosoa_idx(g, 16, p * 4 + m)];
        if (meld_is_empty(mw))
            continue;
        const int tgt = meld_target_type(mw);
        if (meld_is_chi(mw)) {
            const int lo = tgt - chi_index(meld_action(mw));
            if (f >= lo && f < lo + 3)
                ++c;
        } else if (tgt == f) {
            c += meld_is_kan(mw) ? 4 : 3;
        }
    }
    return c;
}

__device__ __forceinline__ int player_full_face_cnt(
    const fast::DeviceBatch& batch,
    int g,
    int p,
    int f
) noexcept {
    const u32 hm = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandM0 + p)];
    const u32 hp = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandP0 + p)];
    const u32 hs = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandS0 + p)];
    const u32 hz = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + p)];
    return swar_face_cnt(hm, hp, hs, hz, f) + player_meld_face_cnt(batch, g, p, hz, f);
}

// Lightweight device yaku/score estimator for draw/ura control variates.
// IMPORTANT: (hm, hp, hs, hz) MUST be the exact 13-tile pre-win hand (strictly G^- measurable,
// NEVER containing the drawn winning tile) so exp and obs share identical pre-draw filtration!
__device__ __forceinline__ int fast_approx_han_no_ura(
    const fast::DeviceBatch& batch,
    const fast::ColdMeta& cm,
    int g,
    int p,
    u32 hm,
    u32 hp,
    u32 hs,
    u32 hz,
    int win_f,
    bool is_tsumo,
    int n_dora,
    bool is_riichi,
    bool is_dbl_r,
    bool is_ippatsu,
    bool is_haitei
) noexcept {
    const u32 f0 = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags0)];
    const bool closed = ((f0 >> static_cast<u32>(24 + p)) & 1U) != 0U;

    int han = 0;
    if (is_riichi)
        han += 1;
    if (is_dbl_r)
        han += 1;
    if (is_ippatsu)
        han += 1;
    if (closed && is_tsumo)
        han += 1;
    if (is_haitei)
        han += 1;

    // Red fives in pre-win hand + melds
    han += __popc((hz >> 21U) & 7U);
    const int mc = static_cast<int>((hz >> 24U) & 7U);
    for (int m = 0; m < mc && m < kMaxMelds; ++m) {
        const u16 mw = batch.melds[fast::aosoa_idx(g, 16, p * 4 + m)];
        if (!meld_is_empty(mw) && meld_contains_red(mw))
            ++han;
    }
    // Omote dora
    for (int d = 0; d < n_dora && d < kMaxDoraIndicators; ++d) {
        const int di = static_cast<int>(cm.dora_indicators[d]);
        if (di >= 0) {
            const int df = dora_next_face(to_tile_type(di));
            han += swar_face_cnt(hm, hp, hs, hz, df) + player_meld_face_cnt(batch, g, p, hz, df) +
                ((df == win_f) ? 1 : 0);
        }
    }
    // Yakuhai (dragons + seat/prevalent winds)
    const int pw = 27 + (static_cast<int>(cm.round) / 4);
    const int sw = 27 + static_cast<int>(cm.seat_wind[p]);
#pragma unroll
    for (int h = 27; h < 34; ++h) {
        const int cnt = swar_face_cnt(hm, hp, hs, hz, h) +
            player_meld_face_cnt(batch, g, p, hz, h) + ((h == win_f) ? 1 : 0);
        if (cnt >= 3) {
            if (h >= 31)
                ++han;
            if (h == pw)
                ++han;
            if (h == sw)
                ++han;
        }
    }
    // Simple Tanyao / Honitsu / Chinitsu indicators
    int term_hon = 0;
    const int s0 = static_cast<int>(hm >> 27U);
    const int s1 = static_cast<int>(hp >> 27U);
    const int s2 = static_cast<int>(hs >> 27U);
    const int z_bits = static_cast<int>(hz & 0x001FFFFFU);
    if (z_bits != 0 || win_f >= 27)
        term_hon = 1;
    if (term_hon == 0) {
        if ((hm & 7U) != 0U || ((hm >> 24U) & 7U) != 0U || (hp & 7U) != 0U ||
            ((hp >> 24U) & 7U) != 0U || (hs & 7U) != 0U || ((hs >> 24U) & 7U) != 0U) {
            term_hon = 1;
        }
        const int wr = (win_f < 27) ? (win_f % 9) : 0;
        if (wr == 0 || wr == 8)
            term_hon = 1;
    }
    if (term_hon == 0)
        ++han;
    const int suits_used = ((s0 > 0 || (win_f >= 0 && win_f < 9)) ? 1 : 0) +
        ((s1 > 0 || (win_f >= 9 && win_f < 18)) ? 1 : 0) +
        ((s2 > 0 || (win_f >= 18 && win_f < 27)) ? 1 : 0);
    if (suits_used == 1) {
        han += (z_bits == 0 && win_f < 27) ? (closed ? 6 : 5) : (closed ? 3 : 2);
    }
    return (han < 1) ? 1 : han;
}

struct AivatResetArgs {
    AivatLaneState* states;
    const u8* hero_seats_opt;
    int games;
};

__global__ void __launch_bounds__(256, 4) aivat_reset_kernel(AivatResetArgs a) {
    const int g = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (g >= a.games)
        return;
    AivatLaneState st{};
    st.last_deal_key = 0xFFFFFFFFU;
    st.last_draw_key = 0xFFFFFFFFU;
    st.last_ura_deal_key = 0xFFFFFFFFU;
    st.last_n_kan_doras = 0U;
    st.hero_seat =
        (a.hero_seats_opt != nullptr) ? (a.hero_seats_opt[g] & 3U) : static_cast<u8>(g & 3);
    a.states[g] = st;
}

struct AivatPostStepArgs {
    fast::DeviceBatch batch;
    Tables tables;
    AivatLaneState* states;
};

// 1 warp (32 threads) per game -> zero stack arrays (STACK: 0), exact Factorization-A Tier-0 AIVAT!
__global__ void __launch_bounds__(kBlockThreads, 2) aivat_observe_post_step_kernel(
    AivatPostStepArgs a
) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_in_blk;
    if (g >= a.batch.games)
        return;

    const u32 rp = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kRoundPack)];
    if (((rp >> 28U) & 1U) != 0U)
        return;  // game terminated

    const u32 f0 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags0)];
    const u32 f1 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags1)];
    const u32 dm = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kDiscAndMeta)];
    const fast::ColdMeta& cm = a.batch.cold[g];
    AivatLaneState& av = a.states[g];

    const int hero = static_cast<int>(av.hero_seat & 3U);
    const int actor = static_cast<int>((f1 >> 8U) & 3U);
    const int oya = static_cast<int>((f1 >> 10U) & 3U);
    const int last_draw = static_cast<int>((f1 >> 15U) & 63U) - 1;
    const int target = static_cast<int>((f1 >> 21U) & 63U) - 1;
    const bool draw_next = ((f1 >> 27U) & 1U) != 0U;
    const bool is_haitei = ((f1 >> 30U) & 1U) != 0U;
    const int n_kan_doras = static_cast<int>((rp >> 24U) & 7U);
    const int n_dora =
        (1 + n_kan_doras <= kMaxDoraIndicators) ? (1 + n_kan_doras) : kMaxDoraIndicators;
    const u32 deal_key = (cm.deal << 8U) | (static_cast<u32>(cm.round) & 0xFFU);
    const u32 draw_key = ((cm.deal & 0xFFFFU) << 16U) | (rp & 0xFFFFU);

    const Sc4 sc100{cm.score[0], cm.score[1], cm.score[2], cm.score[3]};
    const Sc4 iw4{
        static_cast<int>(cm.init_wind[0]),
        static_cast<int>(cm.init_wind[1]),
        static_cast<int>(cm.init_wind[2]),
        static_cast<int>(cm.init_wind[3])
    };
    const Util3 base_u =
        eval_score_util_gpu(sc100, iw4, static_cast<int>(cm.round), oya, false, hero);
    Sc4 sc_hi = sc100;
    sc4_add(sc_hi, 0, (0 == hero) ? 80 : ((0 == oya) ? -40 : -20));
    sc4_add(sc_hi, 1, (1 == hero) ? 80 : ((1 == oya) ? -40 : -20));
    sc4_add(sc_hi, 2, (2 == hero) ? 80 : ((2 == oya) ? -40 : -20));
    sc4_add(sc_hi, 3, (3 == hero) ? 80 : ((3 == oya) ? -40 : -20));
    const Util3 hi_u =
        eval_score_util_gpu(sc_hi, iw4, static_cast<int>(cm.round), oya, hero == oya, hero);
    const float lev = fminf(6.0F, fmaxf(0.25F, (hi_u.u7d - base_u.u7d) * 0.04F));

    // 1) Kyoku-start uniform-deal seat-exchangeable contrast (fires once per kyoku)
    const bool new_kyoku = (deal_key != av.last_deal_key);
    if (new_kyoku) {
        float sh_seat = 0.0F;
        float dora_seat = 0.0F;
        if (lane < 4) {
            u32 hm = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandM0 + lane)];
            u32 hp = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandP0 + lane)];
            u32 hs = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandS0 + lane)];
            u32 hz = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + lane)];
            // On kyoku start, dealer (actor == oya) already drew last_draw -> subtract for 13-tile deal!
            if (lane == actor && last_draw >= 0 && target < 0) {
                swar_sub_tile37(hm, hp, hs, hz, last_draw);
            }
            sh_seat = static_cast<float>(shanten_swar_fast(a.tables, hm, hp, hs, hz));
            int dc = __popc((hz >> 21U) & 7U);
            const int d0 = static_cast<int>(cm.dora_indicators[0]);
            if (d0 >= 0) {
                dc += swar_face_cnt(hm, hp, hs, hz, dora_next_face(to_tile_type(d0)));
            }
            dora_seat = static_cast<float>(dc);
        }
        const float sh_h = __shfl_sync(kFullMask, sh_seat, hero);
        const float sh_all = __shfl_sync(kFullMask, sh_seat, 0) +
            __shfl_sync(kFullMask, sh_seat, 1) + __shfl_sync(kFullMask, sh_seat, 2) +
            __shfl_sync(kFullMask, sh_seat, 3);
        const float dr_h = __shfl_sync(kFullMask, dora_seat, hero);
        const float dr_all = __shfl_sync(kFullMask, dora_seat, 0) +
            __shfl_sync(kFullMask, dora_seat, 1) + __shfl_sync(kFullMask, dora_seat, 2) +
            __shfl_sync(kFullMask, dora_seat, 3);
        if (lane == 0) {
            av.accum[kAivatDealShanten] += (sh_h - (sh_all - sh_h) * (1.0F / 3.0F)) * lev;
            av.accum[kAivatDealDora] += ((dr_all - dr_h) * (1.0F / 3.0F) - dr_h) * lev;
            av.last_deal_key = deal_key;
            av.last_n_kan_doras = static_cast<u8>(n_kan_doras);
        }
    }

    // 2) Kan-dora flip exact zero-mean control variate
    const bool new_kan_dora = (!new_kyoku) && (n_kan_doras > static_cast<int>(av.last_n_kan_doras));
    if (new_kan_dora) {
        const int obs_di = static_cast<int>(cm.dora_indicators[n_dora - 1]);
        const int obs_f = (obs_di >= 0) ? to_tile_type(obs_di) : -1;
        // Pre-reveal unseen count for faces `lane` (0..31) and `32+lane` (for lane < 2)
        auto pre_unseen = [&](int f) -> int {
            int u = 4 - compute_visible_face_cnt(a.batch, cm, g, dm, n_dora, f);
            if (f == obs_f)
                ++u;
            return (u > 0) ? u : 0;
        };
        auto net_dora_diff = [&](int ind_f) -> float {
            const int df = dora_next_face(ind_f);
            const int hc = player_full_face_cnt(a.batch, g, hero, df);
            int oc = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (q != hero)
                    oc += player_full_face_cnt(a.batch, g, q, df);
            }
            return static_cast<float>(hc) - static_cast<float>(oc) * (1.0F / 3.0F);
        };
        int u_loc = pre_unseen(lane);
        float num_loc = static_cast<float>(u_loc) * net_dora_diff(lane);
        if (lane < 2) {
            const int f2 = 32 + lane;
            const int u2 = pre_unseen(f2);
            u_loc += u2;
            num_loc += static_cast<float>(u2) * net_dora_diff(f2);
        }
        const int tot_u = warp_sum_i32(u_loc);
        const float exp_num = warp_sum_f32(num_loc);
        if (lane == 0 && tot_u > 0 && obs_f >= 0) {
            const float exp_v = exp_num / static_cast<float>(tot_u);
            const float obs_v = net_dora_diff(obs_f);
            av.accum[kAivatKanDora] += (exp_v - obs_v) * lev;
            av.last_n_kan_doras = static_cast<u8>(n_kan_doras);
        }
    }

    // 3) Post-draw exact zero-mean Luck Ledger (fires strictly once per unique wall/rinshan draw!)
    const bool is_new_draw =
        (!draw_next) && (target < 0) && (last_draw >= 0) && (draw_key != av.last_draw_key);
    if (!is_new_draw)
        return;

    const int obs_f = to_tile_type(last_draw);
    // Exact pre-draw hand of actor (subtract last_draw!)
    u32 ahm = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandM0 + actor)];
    u32 ahp = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandP0 + actor)];
    u32 ahs = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandS0 + actor)];
    u32 ahz = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + actor)];
    swar_sub_tile37(ahm, ahp, ahs, ahz, last_draw);

    // Exact pre-draw unseen pool count per face (Factorization A: zero deck/ura reads!)
    auto pre_draw_u = [&](int f) -> int {
        int u = 4 - compute_visible_face_cnt(a.batch, cm, g, dm, n_dora, f);
        if (f == obs_f)
            ++u;
        return (u > 0) ? u : 0;
    };
    const int u0 = pre_draw_u(lane);
    const int u1 = (lane < 2) ? pre_draw_u(32 + lane) : 0;
    const int n_unseen = warp_sum_i32(u0 + u1);
    if (n_unseen <= 0) {
        if (lane == 0)
            av.last_draw_key = draw_key;
        return;
    }
    const float inv_n = 1.0F / static_cast<float>(n_unseen);

    // Pre-draw shanten & waits of actor (computed once by lane 0 and broadcast!)
    int sh0 = 0;
    if (lane == 0) {
        sh0 = shanten_swar_fast(a.tables, ahm, ahp, ahs, ahz);
    }
    sh0 = __shfl_sync(kFullMask, sh0, 0);

    const u32 hi_mw = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHiMasksAndYaku)];
    auto seat_cw_mask = [&](int p) -> u64 {
        const u64 lo = static_cast<u64>(
            a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kCanWinLo0 + p)]
        );
        const u64 hi = static_cast<u64>((hi_mw >> static_cast<u32>(p * 2)) & 3U);
        return lo | (hi << 32U);
    };
    const u64 actor_cw = seat_cw_mask(actor);
    u64 opp_nonfur_cw = 0ULL;
    u64 hero_nonfur_cw = 0ULL;
    bool any_opp_tp = false;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if (q == actor)
            continue;
        const u64 qcw = seat_cw_mask(q);
        if (qcw != 0ULL) {
            any_opp_tp = true;
            const bool q_fur = (((f0 >> static_cast<u32>(16 + q)) & 1U) != 0U) ||
                (((f0 >> static_cast<u32>(20 + q)) & 1U) != 0U);
            if (!q_fur) {
                opp_nonfur_cw |= qcw;
                if (q == hero)
                    hero_nonfur_cw = qcw;
            }
        }
    }

    const bool actor_rii = ((f0 >> static_cast<u32>(actor)) & 1U) != 0U;
    const bool actor_dr = ((f0 >> static_cast<u32>(8 + actor)) & 1U) != 0U;
    const bool actor_ip = ((f0 >> static_cast<u32>(12 + actor)) & 1U) != 0U;

    // Evaluate face `f` contributions in warp registers (lane evaluates `lane`, plus `32+lane` if lane<2)
    float exp_ts7 = 0.0F, obs_ts7 = 0.0F;
    float exp_tsm = 0.0F, obs_tsm = 0.0F;
    float exp_imp = 0.0F, obs_imp = 0.0F;
    float exp_fdi_s = 0.0F, obs_fdi_s = 0.0F;
    float exp_fdi_h = 0.0F, obs_fdi_h = 0.0F;
    float exp_fdi_o = 0.0F, obs_fdi_o = 0.0F;
    float exp_dng = 0.0F, obs_dng = 0.0F;

    auto eval_face = [&](int f, int u_cnt) {
        const float pf = static_cast<float>(u_cnt) * inv_n;
        const bool is_obs = (f == obs_f);
        const bool is_ts_win = (sh0 == 0) && (((actor_cw >> static_cast<u32>(f)) & 1ULL) != 0ULL);

        if (is_ts_win && (u_cnt > 0 || is_obs)) {
            const int han = fast_approx_han_no_ura(
                a.batch,
                cm,
                g,
                actor,
                ahm,
                ahp,
                ahs,
                ahz,
                f,
                true,
                n_dora,
                actor_rii,
                actor_dr,
                actor_ip,
                is_haitei
            );
            const int bp = yaku_score(han, 30, false);
            const Sc4 sc_w = apply_win_sc100(
                sc100,
                actor,
                actor,
                oya,
                cm.honba,
                static_cast<int>(cm.kyotaku),
                bp
            );
            const Util3 du =
                eval_score_util_gpu(sc_w, iw4, static_cast<int>(cm.round), oya, actor == oya, hero);
            const float d7 = du.u7d - base_u.u7d;
            const float dm_r = du.umr - base_u.umr;
            if (u_cnt > 0) {
                exp_ts7 += pf * d7;
                exp_tsm += pf * dm_r;
            }
            if (is_obs) {
                obs_ts7 += d7;
                obs_tsm += dm_r;
            }
        }

        if (sh0 >= 1 && (u_cnt > 0 || is_obs) && swar_face_cnt(ahm, ahp, ahs, ahz, f) < 4) {
            u32 tm = ahm, tp = ahp, ts = ahs, tz = ahz;
            swar_add_face(tm, tp, ts, tz, f, 1);
            const int sh1 = shanten_swar_fast(a.tables, tm, tp, ts, tz);
            if (sh1 < sh0) {
                if (u_cnt > 0)
                    exp_imp += pf;
                if (is_obs)
                    obs_imp += 1.0F;
            }
        }

        if (actor_rii && !is_ts_win && (((opp_nonfur_cw >> static_cast<u32>(f)) & 1ULL) != 0ULL) &&
            (u_cnt > 0 || is_obs)) {
            // Pick highest-priority (head-bump) ron winner for fast zero-spill forced deal-in EV
            int ron_q = -1;
            bool hero_ron = false;
#pragma unroll
            for (int off = 1; off <= 3; ++off) {
                const int q = (actor + off) & 3;
                const bool q_fur = (((f0 >> static_cast<u32>(16 + q)) & 1U) != 0U) ||
                    (((f0 >> static_cast<u32>(20 + q)) & 1U) != 0U);
                if (!q_fur && (((seat_cw_mask(q) >> static_cast<u32>(f)) & 1ULL) != 0ULL)) {
                    if (ron_q < 0)
                        ron_q = q;
                    if (q == hero)
                        hero_ron = true;
                }
            }
            if (ron_q >= 0) {
                const bool qr = ((f0 >> static_cast<u32>(ron_q)) & 1U) != 0U;
                const bool qdr = ((f0 >> static_cast<u32>(8 + ron_q)) & 1U) != 0U;
                const bool qip = ((f0 >> static_cast<u32>(12 + ron_q)) & 1U) != 0U;
                const u32 qhm =
                    a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandM0 + ron_q)];
                const u32 qhp =
                    a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandP0 + ron_q)];
                const u32 qhs =
                    a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandS0 + ron_q)];
                const u32 qhz =
                    a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + ron_q)];
                const int han = fast_approx_han_no_ura(
                    a.batch,
                    cm,
                    g,
                    ron_q,
                    qhm,
                    qhp,
                    qhs,
                    qhz,
                    f,
                    false,
                    n_dora,
                    qr,
                    qdr,
                    qip,
                    is_haitei
                );
                const int bp = yaku_score(han, 30, false);
                const Sc4 sc_r = apply_win_sc100(
                    sc100,
                    ron_q,
                    actor,
                    oya,
                    cm.honba,
                    static_cast<int>(cm.kyotaku),
                    bp
                );
                const Util3 du = eval_score_util_gpu(
                    sc_r,
                    iw4,
                    static_cast<int>(cm.round),
                    oya,
                    ron_q == oya,
                    hero
                );
                const float d7 = du.u7d - base_u.u7d;
                if (actor == hero) {
                    if (u_cnt > 0)
                        exp_fdi_s += pf * d7;
                    if (is_obs)
                        obs_fdi_s += d7;
                } else if (hero_ron) {
                    if (u_cnt > 0)
                        exp_fdi_h += pf * d7;
                    if (is_obs)
                        obs_fdi_h += d7;
                } else {
                    if (u_cnt > 0)
                        exp_fdi_o += pf * d7;
                    if (is_obs)
                        obs_fdi_o += d7;
                }
            }
        } else if (!actor_rii && (u_cnt > 0 || is_obs)) {
            if (actor == hero && any_opp_tp) {
                if (((opp_nonfur_cw >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                    if (u_cnt > 0)
                        exp_dng += pf;
                    if (is_obs)
                        obs_dng += 1.0F;
                }
            } else if (actor != hero && hero_nonfur_cw != 0ULL) {
                if (((hero_nonfur_cw >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                    if (u_cnt > 0)
                        exp_dng += pf;
                    if (is_obs)
                        obs_dng += 1.0F;
                }
            }
        }
    };

#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1 && lane >= 2)
            break;
        eval_face((pass == 0) ? lane : (32 + lane), (pass == 0) ? u0 : u1);
    }

    const float d_ts7 = warp_sum_f32(exp_ts7 - obs_ts7);
    const float d_tsm = warp_sum_f32(exp_tsm - obs_tsm);
    const float d_imp = warp_sum_f32(exp_imp - obs_imp) * lev;
    const float d_fdi_s = warp_sum_f32(exp_fdi_s - obs_fdi_s);
    const float d_fdi_h = warp_sum_f32(exp_fdi_h - obs_fdi_h);
    const float d_fdi_o = warp_sum_f32(exp_fdi_o - obs_fdi_o);
    const float d_dng = warp_sum_f32(exp_dng - obs_dng) * lev;

    if (lane == 0) {
        if (sh0 == 0) {
            if (actor == hero) {
                av.accum[kAivatOwnTsumo7d] += d_ts7;
                av.accum[kAivatOwnTsumoMr] += d_tsm;
            } else {
                av.accum[kAivatOppTsumo7d] += d_ts7;
                av.accum[kAivatOppTsumoMr] += d_tsm;
            }
        } else if (actor == hero) {
            if (sh0 == 1)
                av.accum[kAivatOwnImp1] += d_imp;
            else if (sh0 == 2)
                av.accum[kAivatOwnImp2] += d_imp;
            else
                av.accum[kAivatOwnImp3] += d_imp;
        } else {
            if (sh0 == 1)
                av.accum[kAivatOppImp1] += d_imp;
            else if (sh0 == 2)
                av.accum[kAivatOppImp2] += d_imp;
        }
        if (actor_rii) {
            av.accum[kAivatOwnForcedDi] += d_fdi_s;
            av.accum[kAivatOppForcedToSelf] += d_fdi_h;
            av.accum[kAivatOppForcedToOther] += d_fdi_o;
        } else if (actor == hero) {
            av.accum[kAivatOwnDrawnDanger] += d_dng;
        } else {
            av.accum[kAivatOppDrawnChance] += d_dng;
        }
        av.last_draw_key = draw_key;
    }
}

struct AivatPreUraArgs {
    fast::DeviceBatch batch;
    const i32* actions;
    AivatLaneState* states;
};

__device__ __forceinline__ float binom_f32(int n, int r) noexcept {
    if (r < 0 || r > n)
        return 0.0F;
    float v = 1.0F;
    for (int i = 1; i <= r; ++i) {
        v = v * static_cast<float>(n - r + i) / static_cast<float>(i);
    }
    return v;
}

// Pre-action exact hypergeometric Ura-Dora AIVAT (wakes only on ~0.3% of ticks when a riichi
// player is declaring kActionTsumo or kActionRon with pending_winners == 0!).
__global__ void __launch_bounds__(kBlockThreads, 4) aivat_pre_action_ura_kernel(AivatPreUraArgs a) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_in_blk;
    if (g >= a.batch.games)
        return;

    const i32 act = a.actions[g];
    if (act != kActionTsumo && act != kActionRon)
        return;

    const u32 rp = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kRoundPack)];
    if (((rp >> 28U) & 1U) != 0U)
        return;

    const u32 m2 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kEnvMask2)];
    if (((m2 >> static_cast<u32>(act - 64)) & 1U) == 0U)
        return;  // illegal win action guard

    const u32 f0 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags0)];
    const u32 f1 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags1)];
    const int actor = static_cast<int>((f1 >> 8U) & 3U);
    if (((f0 >> static_cast<u32>(actor)) & 1U) == 0U)
        return;  // not in riichi
    if (((f1 >> 4U) & 0xFU) != 0U)
        return;  // already handled first winner in multi-ron

    const fast::ColdMeta& cm = a.batch.cold[g];
    AivatLaneState& av = a.states[g];
    const u32 deal_key = (cm.deal << 8U) | (static_cast<u32>(cm.round) & 0xFFU);
    if (av.last_ura_deal_key == deal_key)
        return;

    const u32 dm = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kDiscAndMeta)];
    const int n_kan_doras = static_cast<int>((rp >> 24U) & 7U);
    const int n_dora =
        (1 + n_kan_doras <= kMaxDoraIndicators) ? (1 + n_kan_doras) : kMaxDoraIndicators;
    const bool is_tsumo = (act == kActionTsumo);
    const int last_p = static_cast<int>((f1 >> 12U) & 7U) - 1;
    const int tgt_seat = is_tsumo ? actor : ((last_p >= 0 && last_p < 4) ? last_p : actor);
    const int win_t37 = is_tsumo ? (static_cast<int>((f1 >> 15U) & 63U) - 1)
                                 : (static_cast<int>((f1 >> 21U) & 63U) - 1);
    const int win_f = (win_t37 >= 0) ? to_tile_type(win_t37) : -1;

    // Count buckets b0..b4 in scalar registers (STACK: 0!)
    int bl0 = 0, bl1 = 0, bl2 = 0, bl3 = 0, bl4 = 0;
    auto accum_face = [&](int ind_f) {
        const int u = 4 - compute_visible_face_cnt(a.batch, cm, g, dm, n_dora, ind_f);
        if (u <= 0)
            return;
        const int df = dora_next_face(ind_f);
        int wc = player_full_face_cnt(a.batch, g, actor, df);
        if (!is_tsumo && df == win_f)
            ++wc;
        if (wc <= 0)
            bl0 += u;
        else if (wc == 1)
            bl1 += u;
        else if (wc == 2)
            bl2 += u;
        else if (wc == 3)
            bl3 += u;
        else
            bl4 += u;
    };
    accum_face(lane);
    if (lane < 2)
        accum_face(32 + lane);

    const int b0 = warp_sum_i32(bl0);
    const int b1 = warp_sum_i32(bl1);
    const int b2 = warp_sum_i32(bl2);
    const int b3 = warp_sum_i32(bl3);
    const int b4 = warp_sum_i32(bl4);
    const int tot = b0 + b1 + b2 + b3 + b4;
    if (lane != 0 || tot < n_dora)
        return;

    // Lane 0 runs exact hypergeometric DP over 5 buckets using shared memory per warp (STACK: 0!)
    __shared__ float s_dp[kWarpsPerBlock][6][17];
    __shared__ float s_nxt[kWarpsPerBlock][6][17];
    for (int d = 0; d <= n_dora; ++d) {
        for (int k = 0; k < 17; ++k)
            s_dp[warp_in_blk][d][k] = 0.0F;
    }
    s_dp[warp_in_blk][0][0] = 1.0F;
    for (int w = 0; w <= 4; ++w) {
        for (int d = 0; d <= n_dora; ++d) {
            for (int k = 0; k < 17; ++k)
                s_nxt[warp_in_blk][d][k] = 0.0F;
        }
        const int bw = (w == 0) ? b0 : ((w == 1) ? b1 : ((w == 2) ? b2 : ((w == 3) ? b3 : b4)));
        for (int d = 0; d <= n_dora; ++d) {
            for (int k = 0; k < 17; ++k) {
                const float cur = s_dp[warp_in_blk][d][k];
                if (cur <= 0.0F)
                    continue;
                const int max_c = (bw < (n_dora - d)) ? bw : (n_dora - d);
                for (int c = 0; c <= max_c; ++c) {
                    const int nk = (k + c * w < 16) ? (k + c * w) : 16;
                    s_nxt[warp_in_blk][d + c][nk] += cur * binom_f32(bw, c);
                }
            }
        }
        for (int d = 0; d <= n_dora; ++d) {
            for (int k = 0; k < 17; ++k)
                s_dp[warp_in_blk][d][k] = s_nxt[warp_in_blk][d][k];
        }
    }
    const float denom = binom_f32(tot, n_dora);
    if (denom <= 0.0F)
        return;

    int obs_k = 0;
    for (int d = 0; d < n_dora; ++d) {
        const int ui = static_cast<int>(cm.ura_dora_indicators[d]);
        if (ui >= 0) {
            const int df = dora_next_face(to_tile_type(ui));
            obs_k +=
                player_full_face_cnt(a.batch, g, actor, df) + ((!is_tsumo && df == win_f) ? 1 : 0);
        }
    }
    if (obs_k > 16)
        obs_k = 16;

    const bool actor_dr = ((f0 >> static_cast<u32>(8 + actor)) & 1U) != 0U;
    const bool actor_ip = ((f0 >> static_cast<u32>(12 + actor)) & 1U) != 0U;
    const bool is_haitei = ((f1 >> 30U) & 1U) != 0U;
    u32 uhm = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandM0 + actor)];
    u32 uhp = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandP0 + actor)];
    u32 uhs = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandS0 + actor)];
    u32 uhz = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + actor)];
    if (is_tsumo && win_t37 >= 0) {
        swar_sub_tile37(uhm, uhp, uhs, uhz, win_t37);
    }
    const int han0 = fast_approx_han_no_ura(
        a.batch,
        cm,
        g,
        actor,
        uhm,
        uhp,
        uhs,
        uhz,
        win_f,
        is_tsumo,
        n_dora,
        true,
        actor_dr,
        actor_ip,
        is_haitei
    );
    const int oya = static_cast<int>((f1 >> 10U) & 3U);
    const int hero = static_cast<int>(av.hero_seat & 3U);
    const Sc4 sc100{cm.score[0], cm.score[1], cm.score[2], cm.score[3]};
    const Sc4 iw4{
        static_cast<int>(cm.init_wind[0]),
        static_cast<int>(cm.init_wind[1]),
        static_cast<int>(cm.init_wind[2]),
        static_cast<int>(cm.init_wind[3])
    };

    float exp7 = 0.0F, expm = 0.0F, expp = 0.0F;
    float obs7 = 0.0F, obsm = 0.0F, obsp = 0.0F;
    for (int k = 0; k < 17; ++k) {
        const float pk = s_dp[warp_in_blk][n_dora][k] / denom;
        if (pk <= 0.0F && k != obs_k)
            continue;
        const int bp = yaku_score(han0 + k, 30, false);
        const Sc4 sc_k = apply_win_sc100(
            sc100,
            actor,
            tgt_seat,
            oya,
            cm.honba,
            static_cast<int>(cm.kyotaku),
            bp
        );
        const Util3 uk =
            eval_score_util_gpu(sc_k, iw4, static_cast<int>(cm.round), oya, actor == oya, hero);
        exp7 += pk * uk.u7d;
        expm += pk * uk.umr;
        expp += pk * uk.upl;
        if (k == obs_k) {
            obs7 = uk.u7d;
            obsm = uk.umr;
            obsp = uk.upl;
        }
    }
    av.accum[kAivatUra7d] += (exp7 - obs7);
    av.accum[kAivatUraMr] += (expm - obsm);
    av.accum[kAivatUraPl] += (expp - obsp);
    av.last_ura_deal_key = deal_key;
}

}  // namespace

void launch_aivat_reset(
    AivatLaneState* d_states,
    const u8* d_hero_seats_opt,
    int games,
    cudaStream_t stream
) {
    const unsigned int blocks = (static_cast<unsigned int>(games) + 255U) / 256U;
    if (blocks == 0U)
        return;
    aivat_reset_kernel<<<blocks, 256U, 0U, stream>>>({d_states, d_hero_seats_opt, games});
}

void launch_aivat_observe_post_step(
    fast::DeviceBatch batch,
    Tables tables,
    AivatLaneState* d_states,
    cudaStream_t stream
) {
    const unsigned int blocks =
        (static_cast<unsigned int>(batch.games) + static_cast<unsigned int>(kWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kWarpsPerBlock);
    if (blocks == 0U)
        return;
    aivat_observe_post_step_kernel<<<blocks, kBlockThreads, 0U, stream>>>(
        {batch, tables, d_states}
    );
}

void launch_aivat_pre_action_ura(
    fast::DeviceBatch batch,
    const i32* d_actions,
    AivatLaneState* d_states,
    cudaStream_t stream
) {
    const unsigned int blocks =
        (static_cast<unsigned int>(batch.games) + static_cast<unsigned int>(kWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kWarpsPerBlock);
    if (blocks == 0U)
        return;
    aivat_pre_action_ura_kernel<<<blocks, kBlockThreads, 0U, stream>>>(
        {batch, d_actions, d_states}
    );
}

}  // namespace mahcu::aivat_detail
