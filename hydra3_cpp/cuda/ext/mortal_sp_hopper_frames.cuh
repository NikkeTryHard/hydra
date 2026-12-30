#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "mortal_sp_hopper_math.cuh"

namespace hydra3::ext::mortal_detail {
namespace {

__device__ __forceinline__ void populate_draw_frame_hopper(
    const MortalExtractedState& e,
    const Tables& tables,
    SpWorkerSmemHopper& sm,
    SpFrame& fr,
    int lane
) noexcept {
    rebuild_wall_from_drawn_warp_hopper(sm, fr.drawn_key, lane);
    const int len_div3 = static_cast<int>(e.len_div3);
    const int w0 = static_cast<int>(sm.cur_wall[lane]);
    const int w1 = (lane < 2) ? static_cast<int>(sm.cur_wall[32 + lane]) : 0;
    bool imp0 = false;
    bool imp1 = false;

    const u32 sc0 = fr.hm >> 27U;
    const u32 sc1 = fr.hp >> 27U;
    const u32 sc2 = fr.hs >> 27U;
    const u32 sc3 = mortal_swar_honor_sum_hopper(fr.hz);

    // Exact mod-3 sh==0 tenpai fast path (bit-exact with CPU ext_mortal_tpu.hpp): skips Phase 1/2
    // excl-suit DP merges and restricts shanten table loads to mod-3 winning suits & active tiles.
    if (fr.sh == 0U && len_div3 >= 0 && len_div3 <= 4 &&
        (sc0 + sc1 + sc2 + sc3 == static_cast<u32>(3 * len_div3 + 1))) {
        int my_code = 0;
        u32 my_w = 0U;
        if (lane < 4) {
            if (lane == 0) {
                my_code = mortal_suit_code9(fr.hm);
            } else if (lane == 1) {
                my_code = mortal_suit_code9(fr.hp);
            } else if (lane == 2) {
                my_code = mortal_suit_code9(fr.hs);
            } else {
                my_code = mortal_honor_code7(fr.hz);
            }
            // Required by sp_leaf_yaku_tsumo_hopper (reads sm.sh_base.code[0..2]).
            sm.sh_base.code[lane] = my_code;
            my_w = mahcu::swar::table_ldg(tables.shanten + my_code);
        }
        const u32 sw0 = __shfl_sync(kFullMask, my_w, 0);
        const u32 sw1 = __shfl_sync(kFullMask, my_w, 1);
        const u32 sw2 = __shfl_sync(kFullMask, my_w, 2);
        const u32 sw3 = __shfl_sync(kFullMask, my_w, 3);
        const int s0 = (lane < 9) ? 0 : ((lane < 18) ? 1 : ((lane < 27) ? 2 : 3));
        const int code_s0 = __shfl_sync(kFullMask, my_code, s0);
        const int code_3 = __shfl_sync(kFullMask, my_code, 3);

        const u32 k0 = sc0 / 3U;
        const u32 k1 = sc1 / 3U;
        const u32 k2 = sc2 / 3U;
        const u32 k3 = sc3 / 3U;
        const u32 m0 = sc0 - 3U * k0;
        const u32 m1 = sc1 - 3U * k1;
        const u32 m2 = sc2 - 3U * k2;
        const u32 m3 = sc3 - 3U * k3;
        const u32 mask1 = ((m0 == 1U) ? 1U : 0U) | ((m1 == 1U) ? 2U : 0U) | ((m2 == 1U) ? 4U : 0U) |
            ((m3 == 1U) ? 8U : 0U);
        const u32 mask2 = ((m0 == 2U) ? 1U : 0U) | ((m1 == 2U) ? 2U : 0U) | ((m2 == 2U) ? 4U : 0U) |
            ((m3 == 2U) ? 8U : 0U);
        const int n1 = __popc(mask1);
        const int n2 = __popc(mask2);
        const u32 d0_zero_mask = (mortal_sh_d0_is_zero(sw0, k0) ? 1U : 0U) |
            (mortal_sh_d0_is_zero(sw1, k1) ? 2U : 0U) | (mortal_sh_d0_is_zero(sw2, k2) ? 4U : 0U) |
            (mortal_sh_d0_is_zero(sw3, k3) ? 8U : 0U);

        u32 std_win_suit_mask = 0U;
        const bool is_case_a = (n1 == 1 && n2 == 0);
        if (is_case_a) {
            if ((d0_zero_mask | mask1) == 0xFU) {
                std_win_suit_mask = mask1;
            }
        } else if (n1 == 0 && n2 == 2 && (d0_zero_mask | mask2) == 0xFU) {
            const int sA = __ffs(static_cast<int>(mask2)) - 1;
            const int sB = __ffs(static_cast<int>(mask2 & (mask2 - 1U))) - 1;
            const u32 wA = (sA == 0) ? sw0 : ((sA == 1) ? sw1 : ((sA == 2) ? sw2 : sw3));
            const u32 wB = (sB == 0) ? sw0 : ((sB == 1) ? sw1 : ((sB == 2) ? sw2 : sw3));
            const u32 kA = (sA == 0) ? k0 : ((sA == 1) ? k1 : ((sA == 2) ? k2 : k3));
            const u32 kB = (sB == 0) ? k0 : ((sB == 1) ? k1 : ((sB == 2) ? k2 : k3));
            if (mortal_sh_d1_is_zero(wB, kB)) {
                std_win_suit_mask |= (1U << static_cast<u32>(sA));
            }
            if (mortal_sh_d1_is_zero(wA, kA)) {
                std_win_suit_mask |= (1U << static_cast<u32>(sB));
            }
        }

        const int c0 = mortal_swar_cnt(fr.hm, fr.hp, fr.hs, fr.hz, lane);
        const int c1 = (lane < 2) ? mortal_swar_cnt(fr.hm, fr.hp, fr.hs, fr.hz, 32 + lane) : 0;

        bool chiitoi_tenpai = false;
        bool koku13 = false;
        bool koku12 = false;
        if (len_div3 == 4) {
            const bool is_o0 = mortal_is_orphan_face(lane);
            int pairs = __popc(__ballot_sync(kFullMask, c0 >= 2));
            int kinds = __popc(__ballot_sync(kFullMask, c0 > 0));
            int opairs = __popc(__ballot_sync(kFullMask, is_o0 && c0 >= 2));
            int okinds = __popc(__ballot_sync(kFullMask, is_o0 && c0 > 0));
            const int c32 = static_cast<int>((fr.hz >> 15U) & 7U);
            const int c33 = static_cast<int>((fr.hz >> 18U) & 7U);
            pairs += ((c32 >= 2) ? 1 : 0) + ((c33 >= 2) ? 1 : 0);
            kinds += ((c32 > 0) ? 1 : 0) + ((c33 > 0) ? 1 : 0);
            opairs += ((c32 >= 2) ? 1 : 0) + ((c33 >= 2) ? 1 : 0);
            okinds += ((c32 > 0) ? 1 : 0) + ((c33 > 0) ? 1 : 0);
            chiitoi_tenpai = (pairs == 6 && kinds >= 7);
            koku13 = (okinds == 13);
            koku12 = (okinds == 12 && opairs > 0);
        }

        if (w0 > 0 && c0 < 4) {
            const bool is_o0 = mortal_is_orphan_face(lane);
            if ((chiitoi_tenpai && c0 == 1) || (is_o0 && (koku13 || (koku12 && c0 == 0)))) {
                imp0 = true;
            } else if (((std_win_suit_mask >> static_cast<u32>(s0)) & 1U) != 0U) {
                bool cand_ok = false;
                if (s0 < 3) {
                    const u32 hw = (s0 == 0) ? fr.hm : ((s0 == 1) ? fr.hp : fr.hs);
                    const int r0 = lane - s0 * 9;
                    const u32 nz = (hw | (hw >> 1U) | (hw >> 2U)) & 0x01249249U;
                    const u32 act = (nz | (nz << 3U) | (nz >> 3U)) & 0x01249249U;
                    cand_ok = (((act >> static_cast<u32>(r0 * 3)) & 1U) != 0U);
                } else {
                    cand_ok = (c0 == 1 || c0 == 2);
                }
                if (cand_ok) {
                    const u32 ks = (s0 == 0) ? k0 : ((s0 == 1) ? k1 : ((s0 == 2) ? k2 : k3));
                    const u32 win_mask = ((1U << (2U * (ks + 1U))) - 1U) << (is_case_a ? 8U : 0U);
                    const int new_code = code_s0 + mahcu::v71_detail::shanten_group_delta(lane);
                    const u32 new_w = mahcu::swar::table_ldg(tables.shanten + new_code);
                    imp0 = ((new_w & win_mask) == 0U);
                }
            }
        }
        if (lane < 2 && w1 > 0 && c1 < 4) {
            if ((chiitoi_tenpai && c1 == 1) || koku13 || (koku12 && c1 == 0)) {
                imp1 = true;
            } else if ((std_win_suit_mask & 8U) != 0U && (c1 == 1 || c1 == 2)) {
                const u32 win_mask = ((1U << (2U * (k3 + 1U))) - 1U) << (is_case_a ? 8U : 0U);
                const int new_code = code_3 + mahcu::v71_detail::shanten_group_delta(32 + lane);
                const u32 new_w = mahcu::swar::table_ldg(tables.shanten + new_code);
                imp1 = ((new_w & win_mask) == 0U);
            }
        }
        __syncwarp();
    } else {
        const int target_sh = static_cast<int>(fr.sh) - 1;
        mortal_shanten_base_init_warp_hopper(
            tables,
            fr.hm,
            fr.hp,
            fr.hs,
            fr.hz,
            len_div3,
            lane,
            sm.sh_base
        );
        if (w0 > 0) {
            const int c0 = mortal_swar_cnt(fr.hm, fr.hp, fr.hs, fr.hz, lane);
            if (c0 < 4) {
                imp0 =
                    (mortal_shanten_inc_1tile_hopper(tables, sm.sh_base, lane, c0, 1, len_div3) ==
                     target_sh);
            }
        }
        if (lane < 2 && w1 > 0) {
            const int c1 = mortal_swar_cnt(fr.hm, fr.hp, fr.hs, fr.hz, 32 + lane);
            if (c1 < 4) {
                imp1 =
                    (mortal_shanten_inc_1tile_hopper(
                         tables,
                         sm.sh_base,
                         32 + lane,
                         c1,
                         1,
                         len_div3
                     ) == target_sh);
            }
        }
    }
    const u32 mask_hi = __ballot_sync(kFullMask, imp1) & 3U;

    if (lane < kMaxSpTurns) {
        fr.tp[lane] = 0.0F;
        fr.wp[lane] = 0.0F;
        fr.ev[lane] = 0.0F;
    }

    // 32-lane warp-parallel item_t37/item_cnt compaction in exact ascending tile order!
    const int suit5 = (lane == 4) ? 0 : ((lane == 13) ? 1 : ((lane == 22) ? 2 : -1));
    const bool aka_here =
        (suit5 >= 0) && (((sm.cur_aka_wall >> static_cast<u32>(suit5)) & 1U) != 0U);
    const u32 emit0 = imp0 ? ((aka_here && w0 >= 2) ? 2U : 1U) : 0U;
    const u32 inc_n = warp_inclusive_scan_u32(emit0, lane);
    const u32 pos0 = inc_n - emit0;
    if (imp0) {
        if (aka_here) {
            if (w0 >= 2) {
                fr.item_t37[pos0] = static_cast<u8>(lane);
                fr.item_cnt[pos0] = static_cast<u8>(w0 - 1);
                fr.item_t37[pos0 + 1U] = static_cast<u8>(34 + suit5);
                fr.item_cnt[pos0 + 1U] = 1U;
            } else {
                fr.item_t37[pos0] = static_cast<u8>(34 + suit5);
                fr.item_cnt[pos0] = 1U;
            }
        } else {
            fr.item_t37[pos0] = static_cast<u8>(lane);
            fr.item_cnt[pos0] = static_cast<u8>(w0);
        }
    }
    const u32 base_hi = __shfl_sync(kFullMask, inc_n, 31);
    if (lane < 2 && imp1) {
        const u32 pos1 = base_hi + ((lane == 1 && (mask_hi & 1U) != 0U) ? 1U : 0U);
        fr.item_t37[pos1] = static_cast<u8>(32 + lane);
        fr.item_cnt[pos1] = static_cast<u8>(w1);
    }

    int sreq = (imp0 ? w0 : 0) + ((lane < 2 && imp1) ? w1 : 0);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sreq += __shfl_xor_sync(kFullMask, sreq, off);
    }
    if (lane == 0) {
        fr.n_items = static_cast<u8>(base_hi + static_cast<u32>(__popc(mask_hi)));
        fr.sum_req = static_cast<u8>(sreq);
        fr.idx = 0U;
    }
    __syncwarp();
}

template <bool kAllowSh0Fast = true>
__device__ __forceinline__ void populate_discard_frame_hopper(
    const MortalExtractedState& e,
    const Tables& tables,
    SpWorkerSmemHopper& sm,
    SpFrame& fr,
    int lane
) noexcept {
    const int len_div3 = static_cast<int>(e.len_div3);
    const int cur_sh = static_cast<int>(fr.sh);
    const int c0 = mortal_swar_cnt(fr.hm, fr.hp, fr.hs, fr.hz, lane);
    const int c1 = (lane < 2) ? mortal_swar_cnt(fr.hm, fr.hp, fr.hs, fr.hz, 32 + lane) : 0;
    bool keep0 = false;
    bool keep1 = false;

    bool fast_done = false;
    // Exact mod-3 sh==0 discard fast path (bit-exact with CPU ext_mortal_tpu.hpp): skips Phase 1/2
    // excl-suit DP merges and tests only mod-3 tenpai-preserving suits (+ chiitoi/kokushi).
    if constexpr (kAllowSh0Fast) {
        const u32 sc0 = fr.hm >> 27U;
        const u32 sc1 = fr.hp >> 27U;
        const u32 sc2 = fr.hs >> 27U;
        const u32 sc3 = mortal_swar_honor_sum_hopper(fr.hz);
        if (cur_sh == 0 && len_div3 >= 0 && len_div3 <= 4 &&
            (sc0 + sc1 + sc2 + sc3 == static_cast<u32>(3 * len_div3 + 2))) {
            int my_code = 0;
            u32 my_w = 0U;
            if (lane < 4) {
                if (lane == 0) {
                    my_code = mortal_suit_code9(fr.hm);
                } else if (lane == 1) {
                    my_code = mortal_suit_code9(fr.hp);
                } else if (lane == 2) {
                    my_code = mortal_suit_code9(fr.hs);
                } else {
                    my_code = mortal_honor_code7(fr.hz);
                }
                my_w = mahcu::swar::table_ldg(tables.shanten + my_code);
            }
            const u32 sw0 = __shfl_sync(kFullMask, my_w, 0);
            const u32 sw1 = __shfl_sync(kFullMask, my_w, 1);
            const u32 sw2 = __shfl_sync(kFullMask, my_w, 2);
            const u32 sw3 = __shfl_sync(kFullMask, my_w, 3);
            const int s0 = (lane < 9) ? 0 : ((lane < 18) ? 1 : ((lane < 27) ? 2 : 3));
            const int code_s0 = __shfl_sync(kFullMask, my_code, s0);
            const int code_3 = __shfl_sync(kFullMask, my_code, 3);

            const u32 k0 = sc0 / 3U;
            const u32 k1 = sc1 / 3U;
            const u32 k2 = sc2 / 3U;
            const u32 k3 = sc3 / 3U;
            const u32 m0 = sc0 - 3U * k0;
            const u32 m1 = sc1 - 3U * k1;
            const u32 m2 = sc2 - 3U * k2;
            const u32 m3 = sc3 - 3U * k3;
            const u32 mask1 = ((m0 == 1U) ? 1U : 0U) | ((m1 == 1U) ? 2U : 0U) |
                ((m2 == 1U) ? 4U : 0U) | ((m3 == 1U) ? 8U : 0U);
            const u32 mask2 = ((m0 == 2U) ? 1U : 0U) | ((m1 == 2U) ? 2U : 0U) |
                ((m2 == 2U) ? 4U : 0U) | ((m3 == 2U) ? 8U : 0U);
            const int n1 = __popc(mask1);
            const int n2 = __popc(mask2);
            const u32 d0_zero_mask = (mortal_sh_d0_is_zero(sw0, k0) ? 1U : 0U) |
                (mortal_sh_d0_is_zero(sw1, k1) ? 2U : 0U) |
                (mortal_sh_d0_is_zero(sw2, k2) ? 4U : 0U) |
                (mortal_sh_d0_is_zero(sw3, k3) ? 8U : 0U);

            u32 std_mode_packed = 0U;
            if (n1 == 2 && n2 == 0) {
                if ((d0_zero_mask | mask1) == 0xFU) {
                    const int sA = __ffs(static_cast<int>(mask1)) - 1;
                    const int sB = __ffs(static_cast<int>(mask1 & (mask1 - 1U))) - 1;
                    const u32 wA = (sA == 0) ? sw0 : ((sA == 1) ? sw1 : ((sA == 2) ? sw2 : sw3));
                    const u32 wB = (sB == 0) ? sw0 : ((sB == 1) ? sw1 : ((sB == 2) ? sw2 : sw3));
                    const u32 kA = (sA == 0) ? k0 : ((sA == 1) ? k1 : ((sA == 2) ? k2 : k3));
                    const u32 kB = (sB == 0) ? k0 : ((sB == 1) ? k1 : ((sB == 2) ? k2 : k3));
                    if (mortal_sh_d1_is_one(wB, kB)) {
                        std_mode_packed |= (1U << static_cast<u32>(sA * 4));
                    }
                    if (mortal_sh_d1_is_one(wA, kA)) {
                        std_mode_packed |= (1U << static_cast<u32>(sB * 4));
                    }
                }
            } else if (n1 == 1 && n2 == 2) {
                if ((d0_zero_mask | mask1 | mask2) == 0xFU) {
                    const int s1 = __ffs(static_cast<int>(mask1)) - 1;
                    const int sA = __ffs(static_cast<int>(mask2)) - 1;
                    const int sB = __ffs(static_cast<int>(mask2 & (mask2 - 1U))) - 1;
                    const u32 wA = (sA == 0) ? sw0 : ((sA == 1) ? sw1 : ((sA == 2) ? sw2 : sw3));
                    const u32 wB = (sB == 0) ? sw0 : ((sB == 1) ? sw1 : ((sB == 2) ? sw2 : sw3));
                    const u32 kA = (sA == 0) ? k0 : ((sA == 1) ? k1 : ((sA == 2) ? k2 : k3));
                    const u32 kB = (sB == 0) ? k0 : ((sB == 1) ? k1 : ((sB == 2) ? k2 : k3));
                    if ((mortal_sh_d1_is_zero(wA, kA) && mortal_sh_d0_is_one(wB, kB + 1U)) ||
                        (mortal_sh_d1_is_zero(wB, kB) && mortal_sh_d0_is_one(wA, kA + 1U))) {
                        std_mode_packed |= (1U << static_cast<u32>(s1 * 4));
                    }
                }
            } else if (n1 == 0 && n2 == 1) {
                const int s2 = __ffs(static_cast<int>(mask2)) - 1;
                const u32 bad_g_mask = (~d0_zero_mask) & (~mask2) & 0xFU;
                const int n_bad_g = __popc(bad_g_mask);
                if (n_bad_g == 0) {
                    std_mode_packed |= (2U << static_cast<u32>(s2 * 4));
                }
                const u32 k_s2 = (s2 == 0) ? k0 : ((s2 == 1) ? k1 : ((s2 == 2) ? k2 : k3));
                if (n_bad_g <= 1 && k_s2 < 4U) {
                    const u32 w_s2 = (s2 == 0) ? sw0 : ((s2 == 1) ? sw1 : ((s2 == 2) ? sw2 : sw3));
                    const bool s2_d1_0 = mortal_sh_d1_is_zero(w_s2, k_s2);
                    const bool s2_d0_1 = mortal_sh_d0_is_one(w_s2, k_s2 + 1U);
                    const u32 g_mode =
                        (s2_d1_0 && s2_d0_1) ? 5U : (s2_d1_0 ? 3U : (s2_d0_1 ? 4U : 0U));
                    if (g_mode != 0U) {
                        const u32 k_gt0 = ((k0 > 0U) ? 1U : 0U) | ((k1 > 0U) ? 2U : 0U) |
                            ((k2 > 0U) ? 4U : 0U) | ((k3 > 0U) ? 8U : 0U);
                        const u32 elig = ((n_bad_g == 0) ? ((~mask2) & 0xFU) : bad_g_mask) & k_gt0;
                        if ((elig & 1U) != 0U) {
                            std_mode_packed |= g_mode;
                        }
                        if ((elig & 2U) != 0U) {
                            std_mode_packed |= (g_mode << 4U);
                        }
                        if ((elig & 4U) != 0U) {
                            std_mode_packed |= (g_mode << 8U);
                        }
                        if ((elig & 8U) != 0U) {
                            std_mode_packed |= (g_mode << 12U);
                        }
                    }
                }
            }

            int base_pairs = 0;
            int base_kinds = 0;
            int base_opairs = 0;
            int base_okinds = 0;
            bool need_chiitoi = false;
            bool need_koku = false;
            bool koku_non_o_ok = false;
            if (len_div3 == 4) {
                const bool is_o0 = mortal_is_orphan_face(lane);
                base_pairs = __popc(__ballot_sync(kFullMask, c0 >= 2));
                base_kinds = __popc(__ballot_sync(kFullMask, c0 > 0));
                base_opairs = __popc(__ballot_sync(kFullMask, is_o0 && c0 >= 2));
                base_okinds = __popc(__ballot_sync(kFullMask, is_o0 && c0 > 0));
                const int c32 = static_cast<int>((fr.hz >> 15U) & 7U);
                const int c33 = static_cast<int>((fr.hz >> 18U) & 7U);
                base_pairs += ((c32 >= 2) ? 1 : 0) + ((c33 >= 2) ? 1 : 0);
                base_kinds += ((c32 > 0) ? 1 : 0) + ((c33 > 0) ? 1 : 0);
                base_opairs += ((c32 >= 2) ? 1 : 0) + ((c33 >= 2) ? 1 : 0);
                base_okinds += ((c32 > 0) ? 1 : 0) + ((c33 > 0) ? 1 : 0);
                need_chiitoi = (base_pairs >= 6 && base_kinds >= 7);
                need_koku = (base_okinds >= 12);
                koku_non_o_ok =
                    need_koku && (base_okinds == 13 || (base_okinds == 12 && base_opairs > 0));
            }

            auto check_disc0 = [&](int f, int s, int c, int code_s, u32 ks) noexcept -> bool {
                if (need_chiitoi) {
                    const int new_p = base_pairs - ((c == 2) ? 1 : 0);
                    const int new_k = base_kinds - ((c == 1) ? 1 : 0);
                    if (new_p == 6 && new_k >= 7) {
                        return true;
                    }
                }
                if (need_koku) {
                    if (mortal_is_orphan_face(f)) {
                        const int new_ok = base_okinds - ((c == 1) ? 1 : 0);
                        const int new_op = base_opairs - ((c == 2) ? 1 : 0);
                        if (new_ok + ((new_op > 0) ? 1 : 0) == 13) {
                            return true;
                        }
                    } else if (koku_non_o_ok) {
                        return true;
                    }
                }
                const u32 smode = (std_mode_packed >> static_cast<u32>(s * 4)) & 0xFU;
                if (smode == 0U) {
                    return false;
                }
                const int new_code = code_s - mahcu::v71_detail::shanten_group_delta(f);
                const u32 new_w = mahcu::swar::table_ldg(tables.shanten + new_code);
                if (smode == 1U) {
                    return mortal_sh_d0_is_zero(new_w, ks);
                }
                if (smode == 2U) {
                    return mortal_sh_d1_is_one(new_w, ks);
                }
                if (smode == 3U) {
                    return mortal_sh_d0_is_one(new_w, ks);
                }
                if (smode == 4U) {
                    return mortal_sh_d1_is_zero(new_w, ks - 1U);
                }
                return mortal_sh_d0_is_one(new_w, ks) || mortal_sh_d1_is_zero(new_w, ks - 1U);
            };

            if (c0 > 0) {
                const u32 ks0 = (s0 == 0) ? k0 : ((s0 == 1) ? k1 : ((s0 == 2) ? k2 : k3));
                keep0 = check_disc0(lane, s0, c0, code_s0, ks0);
            }
            if (lane < 2 && c1 > 0) {
                keep1 = check_disc0(32 + lane, 3, c1, code_3, k3);
            }
            fast_done = true;
        }
    }
    if (!fast_done) {
        mortal_shanten_base_init_warp_hopper(
            tables,
            fr.hm,
            fr.hp,
            fr.hs,
            fr.hz,
            len_div3,
            lane,
            sm.sh_base
        );
        if (c0 > 0) {
            keep0 =
                (mortal_shanten_inc_1tile_hopper(tables, sm.sh_base, lane, c0, -1, len_div3) ==
                 cur_sh);
        }
        if (lane < 2 && c1 > 0) {
            keep1 =
                (mortal_shanten_inc_1tile_hopper(tables, sm.sh_base, 32 + lane, c1, -1, len_div3) ==
                 cur_sh);
        }
    }
    const u32 mask_lo = __ballot_sync(kFullMask, keep0);
    const u32 mask_hi = __ballot_sync(kFullMask, keep1) & 3U;

    if (lane < kMaxSpTurns) {
        fr.tp[lane] = 0.0F;
        fr.wp[lane] = 0.0F;
        fr.ev[lane] = -1.0F;
        fr.best_t37[lane] = 0xFFU;
    }

    // 32-lane warp-parallel compaction in exact ascending tile order!
    const u32 lt_mask = (1U << static_cast<u32>(lane)) - 1U;
    if (keep0) {
        const int pos = __popc(mask_lo & lt_mask);
        const int suit5 = (lane == 4) ? 0 : ((lane == 13) ? 1 : ((lane == 22) ? 2 : -1));
        int t37 = lane;
        if (suit5 >= 0 && c0 == 1 && (((fr.hz >> static_cast<u32>(21 + suit5)) & 1U) != 0U)) {
            t37 = 34 + suit5;
        }
        fr.item_t37[pos] = static_cast<u8>(t37);
    }
    const int base_hi = __popc(mask_lo);
    if (lane < 2 && keep1) {
        const int pos = base_hi + ((lane == 1 && (mask_hi & 1U) != 0U) ? 1 : 0);
        fr.item_t37[pos] = static_cast<u8>(32 + lane);
    }
    if (lane == 0) {
        fr.n_items = static_cast<u8>(base_hi + __popc(mask_hi));
        fr.idx = 0U;
    }
    __syncwarp();
}

__device__ __forceinline__ void accum_draw_child_hopper(
    const SpSlotState& ss,
    const SpWorkerSmemHopper& sm,
    SpFrame& dst,
    int cnt,
    int T,
    int lane
) noexcept {
    float m = 0.0F;
    float g_tp = 0.0F;
    float g_wp = 0.0F;
    float g_ev = 0.0F;
    if (lane < T) {
        m = ss.not_tsumo_p[dst.sum_req][lane];
        if (m > 0.0F) {
            const float w = ss.tsumo_p[cnt - 1][lane] * m;
            const bool has_next = (lane + 1 < T);
            if (dst.sh == 1U) {
                g_tp = w;
            } else if (has_next) {
                g_tp = w * sm.child_tp[lane + 1];
            }
            if (has_next) {
                g_wp = w * sm.child_wp[lane + 1];
                g_ev = w * sm.child_ev[lane + 1];
            }
        }
    }
    g_tp = warp_suffix_sum(g_tp, lane, T);
    g_wp = warp_suffix_sum(g_wp, lane, T);
    g_ev = warp_suffix_sum(g_ev, lane, T);
    if (lane < T && m > 0.0F) {
        const float inv_m = 1.0F / m;
        dst.tp[lane] += g_tp * inv_m;
        dst.wp[lane] += g_wp * inv_m;
        dst.ev[lane] += g_ev * inv_m;
    }
    __syncwarp();
}
}  // namespace
}  // namespace hydra3::ext::mortal_detail
