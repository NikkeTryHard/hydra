#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "fast_state.hpp"
#include "hydra3/ext/mortal_v4_gpu.hpp"
#include "mahcu/common.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/swar_hand.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/token_wire_v71.hpp"
#include "mahcu/yaku.hpp"

namespace hydra3::ext::mortal_detail {

inline constexpr int kInCh = 1012;
inline constexpr int kLen = 34;
inline constexpr int kC = 256;
inline constexpr int kBlocks = 54;
inline constexpr int kCaHidden = 16;
inline constexpr int kHeadCh = 32;
inline constexpr int kFlatDim = kLen * kHeadCh;  // 1088
inline constexpr int kFcDim = 1024;
inline constexpr int kDqnOut = 47;
inline constexpr int kActSpace = 46;
inline constexpr int kMaxSpTurns = 17;

struct alignas(16) MortalExtractedState {
    mahcu::u32 hm;
    mahcu::u32 hp;
    mahcu::u32 hs;
    mahcu::u32 hz;
    mahcu::u16 melds[4];
    mahcu::u8 tiles_seen[34];
    mahcu::u8 dora_factor[34];
    mahcu::u8 dora_ind[5];
    mahcu::u8 ankan_tiles[4];
    mahcu::u8 n_dora_ind;
    mahcu::u8 n_ankans;
    mahcu::u8 akas_seen_mask;
    mahcu::u8 len_div3;
    mahcu::u64 waits_mask;
    mahcu::u64 discarded_mask;
    mahcu::u64 discard_cand_aka_mask;
    mahcu::u64 riichi_discard_aka_mask;
    mahcu::u64 kan_cand_mask;
    mahcu::i32 scores_rel[4];
    mahcu::u8 init_wind_rel[4];
    mahcu::u8 rank;
    mahcu::u8 kyoku;
    mahcu::u8 bakaze;
    mahcu::u8 jikaze;
    mahcu::u8 round_idx;
    mahcu::u8 honba;
    mahcu::u8 kyotaku;
    mahcu::u8 tiles_left;
    mahcu::u8 self_seat;
    mahcu::u8 oya_rel;
    mahcu::u8 target_rel;
    mahcu::u8 num_doras_in_fuuro;
    mahcu::i8 shanten;
    mahcu::i8 real_time_shanten;
    mahcu::i8 last_self_tsumo;
    mahcu::i8 last_kawa_tile;
    mahcu::u8 flags;
    mahcu::u8 flags2;
    mahcu::u8 flags3;
    mahcu::u8 pad0;
    mahcu::i32 quick_mahcu_action;
    mahcu::u32 mahcu_pmask0;
    mahcu::u32 mahcu_pmask1;
    mahcu::u32 mahcu_pmask2;
    mahcu::u32 mahcu_emask0;
    mahcu::u32 mahcu_emask1;
    mahcu::u32 mahcu_emask2;
};

// Flags bit definitions
inline constexpr mahcu::u8 kMfCanDiscard = 1U << 0U;
inline constexpr mahcu::u8 kMfCanRiichi = 1U << 1U;
inline constexpr mahcu::u8 kMfCanTsumo = 1U << 2U;
inline constexpr mahcu::u8 kMfCanRon = 1U << 3U;
inline constexpr mahcu::u8 kMfCanDaiminkan = 1U << 4U;
inline constexpr mahcu::u8 kMfCanAnkan = 1U << 5U;
inline constexpr mahcu::u8 kMfCanKakan = 1U << 6U;
inline constexpr mahcu::u8 kMfCanRyukyoku = 1U << 7U;

inline constexpr mahcu::u8 kMf2IsMenzen = 1U << 0U;
inline constexpr mahcu::u8 kMf2RiichiAcc = 1U << 1U;
inline constexpr mahcu::u8 kMf2RiichiDecl = 1U << 2U;
inline constexpr mahcu::u8 kMf2AtFuriten = 1U << 3U;
inline constexpr mahcu::u8 kMf2CanWRiichi = 1U << 4U;
inline constexpr mahcu::u8 kMf2IsIppatsu = 1U << 5U;
inline constexpr mahcu::u8 kMf2IsHaitei = 1U << 6U;
inline constexpr mahcu::u8 kMf2CanAfterKan = 1U << 7U;

inline constexpr mahcu::u8 kMf3RobbingKan = 1U << 0U;
inline constexpr mahcu::u8 kMf3FirstTurnTenhou = 1U << 1U;
inline constexpr mahcu::u8 kMf3QuickBypass = 1U << 2U;
inline constexpr mahcu::u8 kMf3NonDecision = 1U << 3U;
inline constexpr mahcu::u8 kMf3CanPass = 1U << 4U;

__device__ __forceinline__ int mortal_dora_next(int f34) noexcept {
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

__device__ __forceinline__ int mortal_dora_prev(int f34) noexcept {
    if (f34 < 27) {
        const int s = f34 / 9;
        const int r = f34 - s * 9;
        return s * 9 + ((r == 0) ? 8 : (r - 1));
    }
    if (f34 < 31) {
        return 27 + ((f34 == 27) ? 3 : (f34 - 28));
    }
    return 31 + ((f34 == 31) ? 2 : (f34 - 32));
}

// Exact libriichi::Tile::cmp_discard_priority key (higher wins!).
// Priorities: honors=7, 1/9=6, 2/8=5, 3/7=4, 4/6=3, 5=2, 5r=1, unknown=0; tiebreak lower tile ID!
__device__ __forceinline__ int mortal_discard_priority_key(int t37) noexcept {
    if (t37 < 0 || t37 >= 37) {
        return 0;
    }
    int pri = 0;
    if (t37 >= 34) {
        pri = 1;
    } else if (t37 >= 27) {
        pri = 7;
    } else {
        const int r = t37 % 9;
        const int dist = (r <= 4) ? (4 - r) : (r - 4);  // 5->0, 4/6->1, 3/7->2, 2/8->3, 1/9->4
        pri = 2 + dist;
    }
    return (pri << 8) | (63 - t37);
}

__device__ __forceinline__ int mortal_swar_cnt(
    mahcu::u32 hm,
    mahcu::u32 hp,
    mahcu::u32 hs,
    mahcu::u32 hz,
    int f
) noexcept {
    if (f < 9)
        return static_cast<int>((hm >> static_cast<mahcu::u32>(f * 3)) & 7U);
    if (f < 18)
        return static_cast<int>((hp >> static_cast<mahcu::u32>((f - 9) * 3)) & 7U);
    if (f < 27)
        return static_cast<int>((hs >> static_cast<mahcu::u32>((f - 18) * 3)) & 7U);
    return static_cast<int>((hz >> static_cast<mahcu::u32>((f - 27) * 3)) & 7U);
}

__device__ __forceinline__ void mortal_swar_add(
    mahcu::u32& hm,
    mahcu::u32& hp,
    mahcu::u32& hs,
    mahcu::u32& hz,
    int f,
    int d
) noexcept {
    const mahcu::u32 du = static_cast<mahcu::u32>(d);
    if (f < 9) {
        hm += (du << static_cast<mahcu::u32>(f * 3)) + (du << 27U);
    } else if (f < 18) {
        hp += (du << static_cast<mahcu::u32>((f - 9) * 3)) + (du << 27U);
    } else if (f < 27) {
        hs += (du << static_cast<mahcu::u32>((f - 18) * 3)) + (du << 27U);
    } else {
        hz += (du << static_cast<mahcu::u32>((f - 27) * 3));
    }
}

__device__ __forceinline__ void mortal_swar_sub_t37(
    mahcu::u32& hm,
    mahcu::u32& hp,
    mahcu::u32& hs,
    mahcu::u32& hz,
    int t37
) noexcept {
    if (t37 < 0 || t37 >= 37)
        return;
    const int f = mahcu::to_tile_type(t37);
    mortal_swar_add(hm, hp, hs, hz, f, -1);
    if (t37 >= 34) {
        hz &= ~(1U << static_cast<mahcu::u32>(21 + (t37 - 34)));
    }
}

__device__ __forceinline__ void mortal_swar_add_t37(
    mahcu::u32& hm,
    mahcu::u32& hp,
    mahcu::u32& hs,
    mahcu::u32& hz,
    int t37
) noexcept {
    if (t37 < 0 || t37 >= 37)
        return;
    const int f = mahcu::to_tile_type(t37);
    mortal_swar_add(hm, hp, hs, hz, f, 1);
    if (t37 >= 34) {
        hz |= (1U << static_cast<mahcu::u32>(21 + (t37 - 34)));
    }
}

__device__ __forceinline__ int mortal_suit_code9(mahcu::u32 w) noexcept {
    int code = 0;
#pragma unroll
    for (int r = 0; r < 9; ++r) {
        code += static_cast<int>((w >> static_cast<mahcu::u32>(r * 3)) & 7U) * mahcu::pow5(r);
    }
    return code;
}

__device__ __forceinline__ int mortal_honor_code7(mahcu::u32 hz) noexcept {
    int code = static_cast<int>(mahcu::kSuitCodeCount);
#pragma unroll
    for (int r = 0; r < 7; ++r) {
        code += static_cast<int>((hz >> static_cast<mahcu::u32>(r * 3)) & 7U) * mahcu::pow5(r + 2);
    }
    return code;
}

template <int kTsets>
__device__ __forceinline__ int mortal_combine_sh_dp_static(
    const mahcu::u8 m01_0[5],
    const mahcu::u8 m01_1[5],
    const mahcu::u8 m23_0[5],
    const mahcu::u8 m23_1[5]
) noexcept {
    int best = 255;
#pragma unroll
    for (int i = 0; i <= kTsets; ++i) {
        const int a = static_cast<int>(m01_0[i]) + static_cast<int>(m23_1[kTsets - i]);
        const int b = static_cast<int>(m01_1[i]) + static_cast<int>(m23_0[kTsets - i]);
        if (a < best)
            best = a;
        if (b < best)
            best = b;
    }
    return best;
}

// Returns {min_sh, std_sh, chiitoi_sh, kokushi_sh} with STACK: 0!
__device__ __forceinline__ int4 mortal_shanten_all4_swar(
    const mahcu::Tables& tables,
    mahcu::u32 hm,
    mahcu::u32 hp,
    mahcu::u32 hs,
    mahcu::u32 hz,
    int len_div3
) noexcept {
    const mahcu::u32 w0 = mahcu::swar::table_ldg(tables.shanten + mortal_suit_code9(hm));
    const mahcu::u32 w1 = mahcu::swar::table_ldg(tables.shanten + mortal_suit_code9(hp));
    const mahcu::u32 w2 = mahcu::swar::table_ldg(tables.shanten + mortal_suit_code9(hs));
    const mahcu::u32 w3 = mahcu::swar::table_ldg(tables.shanten + mortal_honor_code7(hz));
    mahcu::u8 a0[5], a1[5], b0[5], b1[5], m01_0[5], m01_1[5], m23_0[5], m23_1[5];
    mahcu::v71_detail::unpack_sh_row_u8(w0, a0, a1);
    mahcu::v71_detail::unpack_sh_row_u8(w1, b0, b1);
    mahcu::v71_detail::merge_sh_dp_u8(a0, a1, b0, b1, m01_0, m01_1);
    mahcu::v71_detail::unpack_sh_row_u8(w2, a0, a1);
    mahcu::v71_detail::unpack_sh_row_u8(w3, b0, b1);
    mahcu::v71_detail::merge_sh_dp_u8(a0, a1, b0, b1, m23_0, m23_1);
    int std_raw = 9;
    switch (len_div3) {
        case 0:
            std_raw = mortal_combine_sh_dp_static<0>(m01_0, m01_1, m23_0, m23_1);
            break;
        case 1:
            std_raw = mortal_combine_sh_dp_static<1>(m01_0, m01_1, m23_0, m23_1);
            break;
        case 2:
            std_raw = mortal_combine_sh_dp_static<2>(m01_0, m01_1, m23_0, m23_1);
            break;
        case 3:
            std_raw = mortal_combine_sh_dp_static<3>(m01_0, m01_1, m23_0, m23_1);
            break;
        default:
            std_raw = mortal_combine_sh_dp_static<4>(m01_0, m01_1, m23_0, m23_1);
            break;
    }
    const int std_sh = std_raw - 1;
    int best = std_sh;
    int dp = 99;
    int dor = 99;
    if (len_div3 == 4) {
        int pairs = 0, kinds = 0, opairs = 0, okinds = 0;
        auto scan_suit = [&](mahcu::u32 w) {
#pragma unroll
            for (int r = 0; r < 9; ++r) {
                const int c = static_cast<int>((w >> static_cast<mahcu::u32>(r * 3)) & 7U);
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
            const int c = static_cast<int>((hz >> static_cast<mahcu::u32>(r * 3)) & 7U);
            pairs += (c >= 2) ? 1 : 0;
            kinds += (c > 0) ? 1 : 0;
            opairs += (c >= 2) ? 1 : 0;
            okinds += (c > 0) ? 1 : 0;
        }
        const int mk = (kinds < 7) ? (7 - kinds) : 0;
        dp = 6 - pairs + mk;
        dor = 13 - okinds - ((opairs > 0) ? 1 : 0);
        if (dp < best)
            best = dp;
        if (dor < best)
            best = dor;
    }
    return make_int4(best, std_sh, dp, dor);
}

// Exact libriichi::algo::shanten::calc_all(tehai, len_div3) in zero stack space!
__device__ __forceinline__ int mortal_shanten_swar(
    const mahcu::Tables& tables,
    mahcu::u32 hm,
    mahcu::u32 hp,
    mahcu::u32 hs,
    mahcu::u32 hz,
    int len_div3
) noexcept {
    return mortal_shanten_all4_swar(tables, hm, hp, hs, hz, len_div3).x;
}

// Precomputed 3-other-suits DP + chiitoi/kokushi counts for O(1) 1-suit incremental shanten.
// Lives in 64 B of SMEM; cuts tables.shanten loads 4x with STACK: 0 and bit-exact integer parity!
struct alignas(4) MortalShantenBase {
    int code[4];
    mahcu::u8 excl0[4][5];
    mahcu::u8 excl1[4][5];
    mahcu::u8 base_pairs;
    mahcu::u8 base_kinds;
    mahcu::u8 base_opairs;
    mahcu::u8 base_okinds;
};

__device__ __forceinline__ bool mortal_is_orphan_face(int f) noexcept {
    if (f >= 27) {
        return true;
    }
    const int r = f % 9;
    return (r == 0 || r == 8);
}

__device__ __forceinline__ void mortal_shanten_base_init_warp(
    const mahcu::Tables& tables,
    mahcu::u32 hm,
    mahcu::u32 hp,
    mahcu::u32 hs,
    mahcu::u32 hz,
    int len_div3,
    int lane,
    MortalShantenBase& sb
) noexcept {
    constexpr mahcu::u32 kFull = 0xFFFFFFFFU;
    __syncwarp();
    int my_code = 0;
    mahcu::u32 my_w = 0U;
    if (lane < 4) {
        if (lane == 0) {
            my_code = mortal_suit_code9(hm);
        } else if (lane == 1) {
            my_code = mortal_suit_code9(hp);
        } else if (lane == 2) {
            my_code = mortal_suit_code9(hs);
        } else {
            my_code = mortal_honor_code7(hz);
        }
        sb.code[lane] = my_code;
        my_w = mahcu::swar::table_ldg(tables.shanten + my_code);
    }
    const mahcu::u32 w0 = __shfl_sync(kFull, my_w, 0);
    const mahcu::u32 w1 = __shfl_sync(kFull, my_w, 1);
    const mahcu::u32 w2 = __shfl_sync(kFull, my_w, 2);
    const mahcu::u32 w3 = __shfl_sync(kFull, my_w, 3);

    if (lane < 4) {
        mahcu::u32 wa = 0U;
        mahcu::u32 wb = 0U;
        mahcu::u32 wc = 0U;
        if (lane == 0) {
            wa = w1;
            wb = w2;
            wc = w3;
        } else if (lane == 1) {
            wa = w0;
            wb = w2;
            wc = w3;
        } else if (lane == 2) {
            wa = w0;
            wb = w1;
            wc = w3;
        } else {
            wa = w0;
            wb = w1;
            wc = w2;
        }
        mahcu::u8 a0[5], a1[5], b0[5], b1[5], ab0[5], ab1[5], c0[5], c1[5];
        mahcu::v71_detail::unpack_sh_row_u8(wa, a0, a1);
        mahcu::v71_detail::unpack_sh_row_u8(wb, b0, b1);
        mahcu::v71_detail::merge_sh_dp_u8(a0, a1, b0, b1, ab0, ab1);
        mahcu::v71_detail::unpack_sh_row_u8(wc, c0, c1);
        mahcu::v71_detail::merge_sh_dp_u8(ab0, ab1, c0, c1, sb.excl0[lane], sb.excl1[lane]);
    }

    if (len_div3 == 4) {
        const int c0 = mortal_swar_cnt(hm, hp, hs, hz, lane);
        const bool is_o0 = mortal_is_orphan_face(lane);
        int pairs = __popc(__ballot_sync(kFull, c0 >= 2));
        int kinds = __popc(__ballot_sync(kFull, c0 > 0));
        int opairs = __popc(__ballot_sync(kFull, is_o0 && c0 >= 2));
        int okinds = __popc(__ballot_sync(kFull, is_o0 && c0 > 0));
        if (lane == 0) {
            const int c32 = mortal_swar_cnt(hm, hp, hs, hz, 32);
            const int c33 = mortal_swar_cnt(hm, hp, hs, hz, 33);
            pairs += (c32 >= 2 ? 1 : 0) + (c33 >= 2 ? 1 : 0);
            kinds += (c32 > 0 ? 1 : 0) + (c33 > 0 ? 1 : 0);
            opairs += (c32 >= 2 ? 1 : 0) + (c33 >= 2 ? 1 : 0);
            okinds += (c32 > 0 ? 1 : 0) + (c33 > 0 ? 1 : 0);
            sb.base_pairs = static_cast<mahcu::u8>(pairs);
            sb.base_kinds = static_cast<mahcu::u8>(kinds);
            sb.base_opairs = static_cast<mahcu::u8>(opairs);
            sb.base_okinds = static_cast<mahcu::u8>(okinds);
        }
    }
    __syncwarp();
}

__device__ __forceinline__ int mortal_shanten_inc_1tile(
    const mahcu::Tables& tables,
    const MortalShantenBase& sb,
    int f,
    int old_c,
    int delta,
    int len_div3
) noexcept {
    const int s = (f < 27) ? (f / 9) : 3;
    const int new_code = sb.code[s] + delta * mahcu::v71_detail::shanten_group_delta(f);
    const mahcu::u32 wn = mahcu::swar::table_ldg(tables.shanten + new_code);
    mahcu::u8 n0[5], n1[5];
    mahcu::v71_detail::unpack_sh_row_u8(wn, n0, n1);
    const mahcu::u8* e0 = sb.excl0[s];
    const mahcu::u8* e1 = sb.excl1[s];
    int std_raw = 9;
    switch (len_div3) {
        case 0:
            std_raw = mortal_combine_sh_dp_static<0>(n0, n1, e0, e1);
            break;
        case 1:
            std_raw = mortal_combine_sh_dp_static<1>(n0, n1, e0, e1);
            break;
        case 2:
            std_raw = mortal_combine_sh_dp_static<2>(n0, n1, e0, e1);
            break;
        case 3:
            std_raw = mortal_combine_sh_dp_static<3>(n0, n1, e0, e1);
            break;
        default:
            std_raw = mortal_combine_sh_dp_static<4>(n0, n1, e0, e1);
            break;
    }
    int best = std_raw - 1;
    if (len_div3 == 4) {
        const int new_c = old_c + delta;
        const int d_p = ((new_c >= 2) ? 1 : 0) - ((old_c >= 2) ? 1 : 0);
        const int d_k = ((new_c > 0) ? 1 : 0) - ((old_c > 0) ? 1 : 0);
        const int pairs = static_cast<int>(sb.base_pairs) + d_p;
        const int kinds = static_cast<int>(sb.base_kinds) + d_k;
        const int mk = (kinds < 7) ? (7 - kinds) : 0;
        const int dp = 6 - pairs + mk;
        if (dp < best) {
            best = dp;
        }
        const bool is_o = mortal_is_orphan_face(f);
        const int opairs = static_cast<int>(sb.base_opairs) + (is_o ? d_p : 0);
        const int okinds = static_cast<int>(sb.base_okinds) + (is_o ? d_k : 0);
        const int dor = 13 - okinds - ((opairs > 0) ? 1 : 0);
        if (dor < best) {
            best = dor;
        }
    }
    return best;
}

// Hopper sm_90a 6-bit register-packed shanten base (52 B SMEM, zero local arrays, STACK: 0!).
// 5 DP entries x 6 bits = 30 bits per u32 (max value 3 * 15 = 45 < 63), enabling 20-lane parallel
// merge in base_init and 2 u32 SMEM loads (vs 10 u8 loads) in inc_1tile.
struct alignas(4) MortalShantenBaseHopper {
    int code[4];
    mahcu::u32 excl0_p[4];
    mahcu::u32 excl1_p[4];
    mahcu::u8 base_pairs;
    mahcu::u8 base_kinds;
    mahcu::u8 base_opairs;
    mahcu::u8 base_okinds;
};

__device__ __forceinline__ void mortal_unpack_sh_row_packed6(
    mahcu::u32 packed,
    mahcu::u32& p0,
    mahcu::u32& p1
) noexcept {
    const mahcu::u32 v0_1 = packed & 3U;
    const mahcu::u32 v0_2 = v0_1 + ((packed >> 2U) & 3U);
    const mahcu::u32 v0_3 = v0_2 + ((packed >> 4U) & 3U);
    const mahcu::u32 v0_4 = v0_3 + ((packed >> 6U) & 3U);
    p0 = (v0_1 << 6U) | (v0_2 << 12U) | (v0_3 << 18U) | (v0_4 << 24U);

    const mahcu::u32 v1_0 = (packed >> 8U) & 3U;
    const mahcu::u32 v1_1 = v1_0 + ((packed >> 10U) & 3U);
    const mahcu::u32 v1_2 = v1_1 + ((packed >> 12U) & 3U);
    const mahcu::u32 v1_3 = v1_2 + ((packed >> 14U) & 3U);
    const mahcu::u32 v1_4 = v1_3 + ((packed >> 16U) & 3U);
    p1 = v1_0 | (v1_1 << 6U) | (v1_2 << 12U) | (v1_3 << 18U) | (v1_4 << 24U);
}

__device__ __forceinline__ mahcu::u32 mortal_merge_sh_dp_slot_packed6(
    mahcu::u32 a0p,
    mahcu::u32 a1p,
    mahcu::u32 b0p,
    mahcu::u32 b1p,
    int s
) noexcept {
    mahcu::u32 best0 = 255U;
    mahcu::u32 best1 = 255U;
    for (int k = 0; k <= s; ++k) {
        const mahcu::u32 sa = static_cast<mahcu::u32>((s - k) * 6);
        const mahcu::u32 sb = static_cast<mahcu::u32>(k * 6);
        const mahcu::u32 a0v = (a0p >> sa) & 63U;
        const mahcu::u32 a1v = (a1p >> sa) & 63U;
        const mahcu::u32 b0v = (b0p >> sb) & 63U;
        const mahcu::u32 b1v = (b1p >> sb) & 63U;
        const mahcu::u32 c0 = a0v + b0v;
        if (c0 < best0) {
            best0 = c0;
        }
        const mahcu::u32 c1a = a1v + b0v;
        const mahcu::u32 c1b = a0v + b1v;
        const mahcu::u32 c1 = (c1a < c1b) ? c1a : c1b;
        if (c1 < best1) {
            best1 = c1;
        }
    }
    return best0 | (best1 << 8U);
}

template <int kTsets>
__device__ __forceinline__ int mortal_combine_sh_dp_packed6(
    mahcu::u32 n0p,
    mahcu::u32 n1p,
    mahcu::u32 e0p,
    mahcu::u32 e1p
) noexcept {
    int best = 255;
#pragma unroll
    for (int i = 0; i <= kTsets; ++i) {
        const mahcu::u32 si = static_cast<mahcu::u32>(i * 6);
        const mahcu::u32 sj = static_cast<mahcu::u32>((kTsets - i) * 6);
        const int a = static_cast<int>((n0p >> si) & 63U) + static_cast<int>((e1p >> sj) & 63U);
        const int b = static_cast<int>((n1p >> si) & 63U) + static_cast<int>((e0p >> sj) & 63U);
        if (a < best) {
            best = a;
        }
        if (b < best) {
            best = b;
        }
    }
    return best;
}

__device__ __forceinline__ void mortal_shanten_base_init_warp_hopper(
    const mahcu::Tables& tables,
    mahcu::u32 hm,
    mahcu::u32 hp,
    mahcu::u32 hs,
    mahcu::u32 hz,
    int len_div3,
    int lane,
    MortalShantenBaseHopper& sb
) noexcept {
    constexpr mahcu::u32 kFull = 0xFFFFFFFFU;
    __syncwarp();
    int my_code = 0;
    mahcu::u32 my_w = 0U;
    if (lane < 4) {
        if (lane == 0) {
            my_code = mortal_suit_code9(hm);
        } else if (lane == 1) {
            my_code = mortal_suit_code9(hp);
        } else if (lane == 2) {
            my_code = mortal_suit_code9(hs);
        } else {
            my_code = mortal_honor_code7(hz);
        }
        sb.code[lane] = my_code;
        my_w = mahcu::swar::table_ldg(tables.shanten + my_code);
    }
    const mahcu::u32 w0 = __shfl_sync(kFull, my_w, 0);
    const mahcu::u32 w1 = __shfl_sync(kFull, my_w, 1);
    const mahcu::u32 w2 = __shfl_sync(kFull, my_w, 2);
    const mahcu::u32 w3 = __shfl_sync(kFull, my_w, 3);

    // Phase 1: 10 lanes compute m01 = merge(w0, w1) [lanes 0..4] and m23 = merge(w2, w3) [5..9].
    mahcu::u32 my_b01 = 0U;
    if (lane < 10) {
        const bool is_hi = (lane >= 5);
        const int s = is_hi ? (lane - 5) : lane;
        mahcu::u32 a0p = 0U;
        mahcu::u32 a1p = 0U;
        mahcu::u32 b0p = 0U;
        mahcu::u32 b1p = 0U;
        mortal_unpack_sh_row_packed6(is_hi ? w2 : w0, a0p, a1p);
        mortal_unpack_sh_row_packed6(is_hi ? w3 : w1, b0p, b1p);
        my_b01 = mortal_merge_sh_dp_slot_packed6(a0p, a1p, b0p, b1p, s);
    }
    mahcu::u32 m01_0p = 0U;
    mahcu::u32 m01_1p = 0U;
    mahcu::u32 m23_0p = 0U;
    mahcu::u32 m23_1p = 0U;
#pragma unroll
    for (int s = 0; s < 5; ++s) {
        const mahcu::u32 v01 = __shfl_sync(kFull, my_b01, s);
        const mahcu::u32 v23 = __shfl_sync(kFull, my_b01, 5 + s);
        const mahcu::u32 sh = static_cast<mahcu::u32>(s * 6);
        m01_0p |= (v01 & 63U) << sh;
        m01_1p |= ((v01 >> 8U) & 63U) << sh;
        m23_0p |= (v23 & 63U) << sh;
        m23_1p |= ((v23 >> 8U) & 63U) << sh;
    }

    // Phase 2: 20 lanes compute excl[0..3][0..4] in parallel (max 5 inner steps, zero arrays!).
    mahcu::u32 my_e01 = 0U;
    if (lane < 20) {
        const int suit = lane / 5;
        const int s = lane - suit * 5;
        mahcu::u32 a0p = 0U;
        mahcu::u32 a1p = 0U;
        mahcu::u32 b0p = 0U;
        mahcu::u32 b1p = 0U;
        if (suit == 0) {
            mortal_unpack_sh_row_packed6(w1, a0p, a1p);
            b0p = m23_0p;
            b1p = m23_1p;
        } else if (suit == 1) {
            mortal_unpack_sh_row_packed6(w0, a0p, a1p);
            b0p = m23_0p;
            b1p = m23_1p;
        } else if (suit == 2) {
            a0p = m01_0p;
            a1p = m01_1p;
            mortal_unpack_sh_row_packed6(w3, b0p, b1p);
        } else {
            a0p = m01_0p;
            a1p = m01_1p;
            mortal_unpack_sh_row_packed6(w2, b0p, b1p);
        }
        my_e01 = mortal_merge_sh_dp_slot_packed6(a0p, a1p, b0p, b1p, s);
    }
    const int base_l = (lane < 4) ? (lane * 5) : 0;
    mahcu::u32 e0p = 0U;
    mahcu::u32 e1p = 0U;
#pragma unroll
    for (int s = 0; s < 5; ++s) {
        const mahcu::u32 ve = __shfl_sync(kFull, my_e01, base_l + s);
        const mahcu::u32 sh = static_cast<mahcu::u32>(s * 6);
        e0p |= (ve & 63U) << sh;
        e1p |= ((ve >> 8U) & 63U) << sh;
    }
    if (lane < 4) {
        sb.excl0_p[lane] = e0p;
        sb.excl1_p[lane] = e1p;
    }

    if (len_div3 == 4 && lane == 0) {
        constexpr mahcu::u32 kSuitLsb = 0x01249249U;
        constexpr mahcu::u32 kHonorLsb = 0x00049249U;
        constexpr mahcu::u32 kTermLsb = 0x01000001U;
        const mahcu::u32 pm = ((hm >> 1U) | (hm >> 2U)) & kSuitLsb;
        const mahcu::u32 pp = ((hp >> 1U) | (hp >> 2U)) & kSuitLsb;
        const mahcu::u32 ps = ((hs >> 1U) | (hs >> 2U)) & kSuitLsb;
        const mahcu::u32 pz = ((hz >> 1U) | (hz >> 2U)) & kHonorLsb;
        const mahcu::u32 km = (hm | (hm >> 1U) | (hm >> 2U)) & kSuitLsb;
        const mahcu::u32 kp = (hp | (hp >> 1U) | (hp >> 2U)) & kSuitLsb;
        const mahcu::u32 ks = (hs | (hs >> 1U) | (hs >> 2U)) & kSuitLsb;
        const mahcu::u32 kz = (hz | (hz >> 1U) | (hz >> 2U)) & kHonorLsb;
        const int pz_c = __popc(pz);
        const int kz_c = __popc(kz);
        sb.base_pairs = static_cast<mahcu::u8>(__popc(pm | (pp << 1U) | (ps << 2U)) + pz_c);
        sb.base_kinds = static_cast<mahcu::u8>(__popc(km | (kp << 1U) | (ks << 2U)) + kz_c);
        sb.base_opairs = static_cast<mahcu::u8>(
            __popc((pm & kTermLsb) | ((pp & kTermLsb) << 1U) | ((ps & kTermLsb) << 2U)) + pz_c
        );
        sb.base_okinds = static_cast<mahcu::u8>(
            __popc((km & kTermLsb) | ((kp & kTermLsb) << 1U) | ((ks & kTermLsb) << 2U)) + kz_c
        );
    }
    __syncwarp();
}

__device__ __forceinline__ int mortal_shanten_inc_1tile_hopper(
    const mahcu::Tables& tables,
    const MortalShantenBaseHopper& sb,
    int f,
    int old_c,
    int delta,
    int len_div3
) noexcept {
    const int s = (f < 27) ? (f / 9) : 3;
    const int new_code = sb.code[s] + delta * mahcu::v71_detail::shanten_group_delta(f);
    const mahcu::u32 wn = mahcu::swar::table_ldg(tables.shanten + new_code);
    mahcu::u32 n0p = 0U;
    mahcu::u32 n1p = 0U;
    mortal_unpack_sh_row_packed6(wn, n0p, n1p);
    const mahcu::u32 e0p = sb.excl0_p[s];
    const mahcu::u32 e1p = sb.excl1_p[s];
    int std_raw = 9;
    switch (len_div3) {
        case 0:
            std_raw = mortal_combine_sh_dp_packed6<0>(n0p, n1p, e0p, e1p);
            break;
        case 1:
            std_raw = mortal_combine_sh_dp_packed6<1>(n0p, n1p, e0p, e1p);
            break;
        case 2:
            std_raw = mortal_combine_sh_dp_packed6<2>(n0p, n1p, e0p, e1p);
            break;
        case 3:
            std_raw = mortal_combine_sh_dp_packed6<3>(n0p, n1p, e0p, e1p);
            break;
        default:
            std_raw = mortal_combine_sh_dp_packed6<4>(n0p, n1p, e0p, e1p);
            break;
    }
    int best = std_raw - 1;
    if (len_div3 == 4) {
        const int new_c = old_c + delta;
        const int d_p = ((new_c >= 2) ? 1 : 0) - ((old_c >= 2) ? 1 : 0);
        const int d_k = ((new_c > 0) ? 1 : 0) - ((old_c > 0) ? 1 : 0);
        const int pairs = static_cast<int>(sb.base_pairs) + d_p;
        const int kinds = static_cast<int>(sb.base_kinds) + d_k;
        const int mk = (kinds < 7) ? (7 - kinds) : 0;
        const int dp = 6 - pairs + mk;
        if (dp < best) {
            best = dp;
        }
        const bool is_o = mortal_is_orphan_face(f);
        const int opairs = static_cast<int>(sb.base_opairs) + (is_o ? d_p : 0);
        const int okinds = static_cast<int>(sb.base_okinds) + (is_o ? d_k : 0);
        const int dor = 13 - okinds - ((opairs > 0) ? 1 : 0);
        if (dor < best) {
            best = dor;
        }
    }
    return best;
}

struct MortalPoint {
    int ron;
    int tsumo_oya;
    int tsumo_ko;
    int tsumo_total;
};

__device__ __forceinline__ int mortal_ceil100(int x) noexcept {
    return ((x + 99) / 100) * 100;
}

__device__ __forceinline__ MortalPoint mortal_point_from_base(bool is_oya, int base) noexcept {
    MortalPoint pt{};
    if (is_oya) {
        pt.ron = mortal_ceil100(base * 6);
        pt.tsumo_ko = mortal_ceil100(base * 2);
        pt.tsumo_oya = 0;
        pt.tsumo_total = pt.tsumo_ko * 3;
    } else {
        pt.ron = mortal_ceil100(base * 4);
        pt.tsumo_oya = mortal_ceil100(base * 2);
        pt.tsumo_ko = mortal_ceil100(base);
        pt.tsumo_total = pt.tsumo_oya + pt.tsumo_ko * 2;
    }
    return pt;
}

__device__ __forceinline__ MortalPoint mortal_point_calc(bool is_oya, int fu, int han) noexcept {
    int base = 0;
    if (han >= 13)
        base = 8000;
    else if (han >= 11)
        base = 6000;
    else if (han >= 8)
        base = 4000;
    else if (han >= 6)
        base = 3000;
    else if (han >= 5)
        base = 2000;
    else {
        const int raw = fu << (han + 2);
        base = (raw > 2000) ? 2000 : raw;
    }
    return mortal_point_from_base(is_oya, base);
}

// Forward declarations for mortal_v4_net.cu
struct MortalNetWeights;
struct MortalNetWorkspace;

MortalNetWeights* create_mortal_weights(const std::string& path, bool need_bf16);
void destroy_mortal_weights(MortalNetWeights* w);
MortalNetWorkspace* create_mortal_workspace(int max_batch, MortalPrecision prec);
void destroy_mortal_workspace(MortalNetWorkspace* ws);
void run_mortal_net_forward(
    const MortalNetWeights& w,
    MortalNetWorkspace& ws,
    const float* d_obs_nchw,
    const std::uint8_t* d_mask46,
    int B,
    float* d_q46_out,
    std::int32_t* d_act_out,
    cudaStream_t stream
);

// Forward declarations for mortal_v4_obs.cu (all launch_* take <= 4 args via structs!)
struct MortalEncodeBaseArgs {
    mahcu::fast::DeviceBatch batch;
    mahcu::Tables tables;
    const int* active_lanes;
    int active_count;
    bool at_kan_select;
    bool enable_quick_eval;
    float* obs_nchw;
    std::uint8_t* mask46;
    MortalExtractedState* ext;
};

struct MortalPostPass1Args {
    const MortalExtractedState* ext;
    const int* active_lanes;
    int active_count;
    const float* q46;
    const std::int32_t* act46;
    mahcu::Tables tables;
    bool enable_agari_guard;
    std::int32_t* mahcu_actions_out;
    mahcu::u8* pass2_slot_flags;
    int* pass2_slots;
    mahcu::u8* pass2_kind;  // 1=riichi step2, 2=kan_select step2
    mahcu::u32* pass2_count;
};

struct MortalPrepPass2Args {
    const MortalExtractedState* ext;
    const int* pass2_slots;
    const mahcu::u8* pass2_kind;
    int pass2_count;
    const float* obs_src;
    float* obs_p2;
    std::uint8_t* mask_p2;
};

struct MortalFinishPass2Args {
    const MortalExtractedState* ext;
    const int* active_lanes;
    const int* pass2_slots;
    const mahcu::u8* pass2_kind;
    const std::int32_t* act_p2;
    int pass2_count;
    std::int32_t* mahcu_actions_out;
};

void launch_mortal_compact_active(
    const mahcu::fast::DeviceBatch& batch,
    const std::uint8_t* d_lane_mask,
    int* d_active_lanes,
    mahcu::u32* d_active_count,
    cudaStream_t stream
);
void launch_mortal_encode_base(const MortalEncodeBaseArgs& a, cudaStream_t stream);
void launch_mortal_post_pass1(const MortalPostPass1Args& a, cudaStream_t stream);
void launch_mortal_prep_pass2(const MortalPrepPass2Args& a, cudaStream_t stream);
void launch_mortal_finish_pass2(const MortalFinishPass2Args& a, cudaStream_t stream);

// Forward declarations for mortal_v4_sp.cu
struct MortalSpWorkspace;
MortalSpWorkspace* create_mortal_sp_workspace(int max_batch);
void destroy_mortal_sp_workspace(MortalSpWorkspace* ws);
void launch_mortal_sp_tables(
    const MortalExtractedState* d_ext,
    const mahcu::Tables& tables,
    int active_count,
    MortalSpWorkspace& sp_ws,
    float* d_obs_nchw,
    cudaStream_t stream
);

}  // namespace hydra3::ext::mortal_detail
