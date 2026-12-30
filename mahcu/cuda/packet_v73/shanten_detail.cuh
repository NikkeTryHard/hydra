// Warp-parallel v7.3 shanten and live-ukeire computation helper.
#pragma once

#include "common_detail.cuh"

namespace mahcu::cuda_detail {

// Warp-cooperative exact ShantenOutV71 fallback (used only when shanten_opt == nullptr).
// Writes directly into SMEM `out_sh` using SMEM `tmp` (zero local arrays -> STACK: 0).
__device__ __forceinline__ void compute_shanten_v73_warp(
    const Tables& tables,
    const i8* base_h37,
    const int* live_or_unseen,
    u64 own_river,
    int meld_count,
    bool is_sh_discard_node,
    ShTmpV73& tmp,
    ShantenOutV71& out_sh,
    int lane
) noexcept {
    auto* out_q = reinterpret_cast<uint4*>(&out_sh);
    if (lane < static_cast<int>(sizeof(ShantenOutV71) / sizeof(uint4))) {
        out_q[lane] = make_uint4(0U, 0U, 0U, 0U);
    }
    __syncwarp();
    for (int f = lane; f < kTileTypes; f += 32) {
        tmp.hand34[f] = static_cast<u8>(clamp_int(stage2b_detail::h37_face_cnt(base_h37, f), 0, 4));
        out_sh.d_min[f] = 14;
        out_sh.d_norm[f] = 14;
        out_sh.d_pairs[f] = 14;
        out_sh.d_orph[f] = 14;
    }
    if (lane == 0) {
        out_sh.full_sh = 14;
        out_sh.min_d_sh = 14;
    }
    __syncwarp();
    if (!tables.valid()) {
        return;
    }

    if (lane < 4) {
        int code = (lane == 3) ? static_cast<int>(kSuitCodeCount) : 0;
        const int base_f = lane * 9;
        const int span = (lane == 3) ? 7 : 9;
        for (int r = 0; r < span; ++r) {
            code += static_cast<int>(tmp.hand34[base_f + r]) * pow5_dev(lane == 3 ? (r + 2) : r);
        }
        tmp.base_code[lane] = code;
        tmp.packed_sh[lane] = fast::table_ldg(tables.shanten + static_cast<std::size_t>(code));
    }
    u32 stats = 0U;
    auto acc_s = [&](int f_idx) {
        const u32 c = static_cast<u32>(tmp.hand34[f_idx]);
        u32 st_v = ((c >= 2U) ? 1U : 0U) + ((c > 0U) ? (1U << 5U) : 0U);
        if (is_orphan_tile(f_idx)) {
            st_v += ((c >= 2U) ? (1U << 11U) : 0U) + ((c > 0U) ? (1U << 16U) : 0U);
        }
        stats += st_v;
    };
    acc_s(lane);
    if (lane + 32 < kTileTypes) {
        acc_s(lane + 32);
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        stats += __shfl_xor_sync(kFullWarpMask, stats, off);
    }
    const int base_pairs = static_cast<int>(stats & 0x1FU);
    const int base_kinds = static_cast<int>((stats >> 5U) & 0x3FU);
    const int base_opairs = static_cast<int>((stats >> 11U) & 0x1FU);
    const int base_okinds = static_cast<int>((stats >> 16U) & 0x1FU);
    const int tsets = clamp_int(4 - meld_count, 0, 4);
    __syncwarp();

    for (int f = lane; f < kTileTypes; f += 32) {
        const int g = (f >= 27) ? 3 : (f / 9);
        const int delta = v71_detail::shanten_group_delta(f);
        const int bc = tmp.base_code[g];
        tmp.s_minus[f] = (tmp.hand34[f] > 0U)
            ? fast::table_ldg(tables.shanten + static_cast<std::size_t>(bc - delta))
            : 0U;
        tmp.s_plus[f] = (tmp.hand34[f] < 4U)
            ? fast::table_ldg(tables.shanten + static_cast<std::size_t>(bc + delta))
            : 0U;
    }
    if (lane < 6) {
        const int ga = (lane < 3) ? 0 : ((lane < 5) ? 1 : 2);
        const int gb = (lane < 3) ? (lane + 1) : ((lane < 5) ? (lane - 1) : 3);
        tmp.pair_dp[lane] =
            merge_dp32(unpack_dp32(tmp.packed_sh[ga]), unpack_dp32(tmp.packed_sh[gb]));
    }
    __syncwarp();
    if (lane < 4) {
        const int g1 = (lane + 1) & 3;
        const int g2 = (lane + 2) & 3;
        const int g3 = (lane + 3) & 3;
        const int pidx = 5 - complement_pair_idx_v73(g1, g2);
        tmp.other_dp[lane] = merge_dp32(tmp.pair_dp[pidx], unpack_dp32(tmp.packed_sh[g3]));
    }
    __syncwarp();

    if (lane == 0) {
        int best = combine_at_t32(tmp.other_dp[0], unpack_dp32(tmp.packed_sh[0]), tsets) - 1;
        if (meld_count == 0) {
            const int mk = 7 - base_kinds;
            const int fp = 7 - base_pairs + (mk > 0 ? mk : 0) - 1;
            const int fo = 14 - base_okinds - (base_opairs > 0 ? 1 : 0) - 1;
            best = min_i32_dev(best, min_i32_dev(fp, fo));
        }
        out_sh.full_sh = static_cast<i8>(best);
    }
    __syncwarp();
    const int full_sh = static_cast<int>(out_sh.full_sh);

    if (!is_sh_discard_node) {
        u32 wait_lo = 0U;
        u32 wait_hi = 0U;
        u32 eff_lo = 0U;
        u32 eff_hi = 0U;
        int uke_sum = 0;
        int live_w_sum = 0;
        for (int pass = 0; pass < 2; ++pass) {
            const int a = pass * 32 + lane;
            bool is_w = false;
            bool is_e = false;
            if (a < kTileTypes && tmp.hand34[a] < 4U) {
                const int ga = (a >= 27) ? 3 : (a / 9);
                int nsh = combine_at_t32(tmp.other_dp[ga], unpack_dp32(tmp.s_plus[a]), tsets) - 1;
                if (meld_count == 0) {
                    const int ca = static_cast<int>(tmp.hand34[a]);
                    const int mka = 7 - (base_kinds + (ca == 0 ? 1 : 0));
                    const int np = 7 - (base_pairs + (ca == 1 ? 1 : 0)) + (mka > 0 ? mka : 0) - 1;
                    const bool ao = is_orphan_tile(a);
                    const int no = 14 - (base_okinds + ((ao && ca == 0) ? 1 : 0)) -
                        ((base_opairs + ((ao && ca == 1) ? 1 : 0)) > 0 ? 1 : 0) - 1;
                    nsh = min_i32_dev(nsh, min_i32_dev(np, no));
                }
                is_w = (nsh == -1);
                is_e = (nsh < full_sh);
                const int lv = live_or_unseen[a];
                uke_sum += (is_e && lv > 0) ? lv : 0;
                live_w_sum += (is_w && full_sh == 0 && lv > 0) ? lv : 0;
            }
            const u32 wb = __ballot_sync(kFullWarpMask, is_w);
            const u32 eb = __ballot_sync(kFullWarpMask, is_e);
            if (pass == 0) {
                wait_lo = wb;
                eff_lo = eb;
            } else {
                wait_hi = wb & 3U;
                eff_hi = eb & 3U;
            }
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            uke_sum += __shfl_xor_sync(kFullWarpMask, uke_sum, off);
            live_w_sum += __shfl_xor_sync(kFullWarpMask, live_w_sum, off);
        }
        if (lane == 0) {
            out_sh.is_own_wait_mask =
                static_cast<u64>(wait_lo) | (static_cast<u64>(wait_hi) << 32U);
            out_sh.is_effective_mask = static_cast<u64>(eff_lo) | (static_cast<u64>(eff_hi) << 32U);
            out_sh.max_best_ukeire = static_cast<u8>(uke_sum > 255 ? 255 : uke_sum);
            out_sh.best_tenpai_wait_live = static_cast<u8>(live_w_sum > 255 ? 255 : live_w_sum);
        }
        __syncwarp();
        return;
    }

    int local_min = 14;
    u32 held_lo = 0U;
    u32 held_hi = 0U;
    for (int pass = 0; pass < 2; ++pass) {
        const int d = pass * 32 + lane;
        const bool held = (d < kTileTypes) && (tmp.hand34[d] > 0U);
        const u32 hb = __ballot_sync(kFullWarpMask, held);
        if (pass == 0) {
            held_lo = hb;
        } else {
            held_hi = hb & 3U;
        }
        if (held) {
            const int gd = (d >= 27) ? 3 : (d / 9);
            const int dn = combine_at_t32(tmp.other_dp[gd], unpack_dp32(tmp.s_minus[d]), tsets) - 1;
            int dp = 14;
            int dor = 14;
            if (meld_count == 0) {
                const int cd = static_cast<int>(tmp.hand34[d]);
                const int mkd = 7 - (base_kinds - (cd == 1 ? 1 : 0));
                dp = 7 - (base_pairs - (cd == 2 ? 1 : 0)) + (mkd > 0 ? mkd : 0) - 1;
                const bool od = is_orphan_tile(d);
                dor = 14 - (base_okinds - ((od && cd == 1) ? 1 : 0)) -
                    ((base_opairs - ((od && cd == 2) ? 1 : 0)) > 0 ? 1 : 0) - 1;
            }
            const int dm = min_i32_dev(dn, min_i32_dev(dp, dor));
            out_sh.d_norm[d] = static_cast<i8>(dn);
            out_sh.d_pairs[d] = static_cast<i8>(dp);
            out_sh.d_orph[d] = static_cast<i8>(dor);
            out_sh.d_min[d] = static_cast<i8>(dm);
            local_min = min_i32_dev(local_min, dm);
        }
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const int ov = __shfl_xor_sync(kFullWarpMask, local_min, off);
        local_min = min_i32_dev(local_min, ov);
    }
    const int min_d_sh = local_min;
    if (lane == 0) {
        out_sh.min_d_sh = static_cast<i8>(min_d_sh);
    }
    __syncwarp();

    u64 held_mask = static_cast<u64>(held_lo) | (static_cast<u64>(held_hi) << 32U);
    u64 riichi_mask = 0ULL;
    u64 fur_mask = 0ULL;
    u64 eff_mask = 0ULL;
    int max_best_uke = 0;
    int best_tenpai_live = 0;

    while (held_mask != 0ULL) {
        const int d = __ffsll(static_cast<long long>(held_mask)) - 1;
        held_mask &= held_mask - 1ULL;
        const int gd = (d >= 27) ? 3 : (d / 9);
        const int dm = static_cast<int>(out_sh.d_min[d]);
        const int cd = static_cast<int>(tmp.hand34[d]);
        const int pd = base_pairs - (cd == 2 ? 1 : 0);
        const int kd = base_kinds - (cd == 1 ? 1 : 0);
        const bool od = is_orphan_tile(d);
        const int opd = base_opairs - ((od && cd == 2) ? 1 : 0);
        const int okd = base_okinds - ((od && cd == 1) ? 1 : 0);
        const int base_minus_d = tmp.base_code[gd] - v71_detail::shanten_group_delta(d);

        if (lane < 3) {
            const int ga = (lane < gd) ? lane : (lane + 1);
            tmp.d_other_dp[lane] = merge_dp32(
                unpack_dp32(tmp.s_minus[d]),
                tmp.pair_dp[complement_pair_idx_v73(gd, ga)]
            );
        }
        __syncwarp();

        int u_live = 0;
        int u_kinds = 0;
        bool any_wait = false;
        bool any_fur = false;
        u32 d_eff_lo = 0U;
        u32 d_eff_hi = 0U;
        for (int pass = 0; pass < 2; ++pass) {
            const int a = pass * 32 + lane;
            bool imp = false;
            if (a < kTileTypes) {
                const int ca_after = static_cast<int>(tmp.hand34[a]) - (a == d ? 1 : 0);
                if (ca_after < 4) {
                    int nsh = full_sh;
                    if (a != d) {
                        const int ga = (a >= 27) ? 3 : (a / 9);
                        if (ga == gd) {
                            const int code = base_minus_d + v71_detail::shanten_group_delta(a);
                            const u32 w =
                                fast::table_ldg(tables.shanten + static_cast<std::size_t>(code));
                            nsh = combine_at_t32(tmp.other_dp[gd], unpack_dp32(w), tsets) - 1;
                        } else {
                            const int slot = (ga < gd) ? ga : (ga - 1);
                            nsh = combine_at_t32(
                                      tmp.d_other_dp[slot],
                                      unpack_dp32(tmp.s_plus[a]),
                                      tsets
                                  ) -
                                1;
                        }
                        if (meld_count == 0) {
                            const int mk_da = 7 - (kd + (ca_after == 0 ? 1 : 0));
                            const int np =
                                7 - (pd + (ca_after == 1 ? 1 : 0)) + (mk_da > 0 ? mk_da : 0) - 1;
                            const bool ao = is_orphan_tile(a);
                            const int no = 14 - (okd + ((ao && ca_after == 0) ? 1 : 0)) -
                                ((opd + ((ao && ca_after == 1) ? 1 : 0)) > 0 ? 1 : 0) - 1;
                            nsh = min_i32_dev(nsh, min_i32_dev(np, no));
                        }
                    }
                    if (nsh < dm) {
                        imp = true;
                        const int lv = live_or_unseen[a];
                        if (lv > 0) {
                            u_live += lv;
                            ++u_kinds;
                        }
                    }
                    if (dm == 0 && nsh == -1) {
                        any_wait = true;
                        if (a == d || ((own_river >> static_cast<u32>(a)) & 1ULL) != 0ULL) {
                            any_fur = true;
                        }
                    }
                }
            }
            const u32 eb = __ballot_sync(kFullWarpMask, imp);
            if (pass == 0) {
                d_eff_lo = eb;
            } else {
                d_eff_hi = eb & 3U;
            }
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            u_live += __shfl_xor_sync(kFullWarpMask, u_live, off);
            u_kinds += __shfl_xor_sync(kFullWarpMask, u_kinds, off);
        }
        const bool w_any = (__ballot_sync(kFullWarpMask, any_wait) != 0U);
        const bool f_any = (__ballot_sync(kFullWarpMask, any_fur) != 0U);
        if (lane == 0) {
            out_sh.ukeire_live[d] = static_cast<u8>(u_live > 255 ? 255 : u_live);
            out_sh.ukeire_kinds[d] = static_cast<u8>(u_kinds > 255 ? 255 : u_kinds);
            if (dm == min_d_sh) {
                eff_mask |= static_cast<u64>(d_eff_lo) | (static_cast<u64>(d_eff_hi) << 32U);
                max_best_uke = max_i32_dev(max_best_uke, u_live);
            }
            if (w_any) {
                riichi_mask |= 1ULL << static_cast<u32>(d);
                if (f_any) {
                    fur_mask |= 1ULL << static_cast<u32>(d);
                }
                best_tenpai_live = max_i32_dev(best_tenpai_live, u_live);
            }
        }
        // Warp barrier before next iteration overwrites tmp.d_other_dp[0..2] (Hopper ITS WAR race).
        __syncwarp();
    }
    if (lane == 0) {
        out_sh.is_effective_mask = eff_mask;
        out_sh.riichi_tenpai_mask = riichi_mask;
        out_sh.disc_tenpai_furiten_mask = fur_mask;
        out_sh.max_best_ukeire = static_cast<u8>(max_best_uke > 255 ? 255 : max_best_uke);
        out_sh.best_tenpai_wait_live =
            static_cast<u8>(best_tenpai_live > 255 ? 255 : best_tenpai_live);
        out_sh.has_clean_tenpai = ((riichi_mask & ~fur_mask) != 0ULL) ? 1U : 0U;
    }
    __syncwarp();
}

}  // namespace mahcu::cuda_detail
