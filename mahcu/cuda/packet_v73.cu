// Zero-spill warp-cooperative GPU launchers for Hydra3 v7.3 (wire_version=7):
//   - tok_ext [B, 39, 16] BF16 (16-family clamped yaku distances, 1-meld + Riichi danger with
//     Trap #4 S_3 suit-equivariant tie-breaking, post-discard yaku/Dama-Riichi EV, and 13-tile
//     claim-turn single offered target tile delta=+1)
//   - cand_feat ([B, 125, 16] dense OR [TC, 16] compact) BF16 via v73_wire_features.hpp
//   - Option S3-C in-place sanitizer on tok_pub [B, 39, 128] matching s3_symmetry.py:617-690
//   - ReadingTarget dense actor auxiliary targets ([B, 3, 8] opp-seat + [B, 34, 3] tile)
// Strictly additive over packet_v72; STACK: 0 on sm_90a and sm_120a; CUDA-Graph capture safe.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "detail/shanten_dp32.cuh"
#include "fast_state.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/packet_v72.hpp"
#include "mahcu/packet_v73.hpp"
#include "mahcu/river.hpp"
#include "mahcu/s3_tiebreak.hpp"
#include "mahcu/swar_hand.hpp"
#include "mahcu/token_wire_v71.hpp"
#include "mahcu/unseen_pool.hpp"
#include "mahcu/v72_wire_features_v2.hpp"
#include "mahcu/v73_wire_features.hpp"

namespace mahcu::cuda_detail {
namespace {

constexpr int kV73LightWarps = 8;
constexpr unsigned int kV73LightThreads = static_cast<unsigned int>(kV73LightWarps * 32);
constexpr int kV73HeavyWarps = 4;
constexpr unsigned int kV73HeavyThreads = static_cast<unsigned int>(kV73HeavyWarps * 32);
constexpr unsigned int kFullWarpMask = 0xFFFFFFFFU;

constexpr int kV73TokExtFloats = kTokenCountV72 * kV73TokExtCols;  // 39 * 16 = 624
constexpr int kV73TokExtU4 = kV73TokExtFloats / 8;  // 78
constexpr u16 kBf16Half = 0x3F00U;  // exact 0.5F in BF16

__device__ __forceinline__ u16 f2bf(float v) noexcept {
    return __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

__device__ __forceinline__ float clamp01(float x) noexcept {
    return fminf(1.0F, fmaxf(0.0F, x));
}

__device__ __forceinline__ float clampf_v73(float x, float lo, float hi) noexcept {
    return fminf(hi, fmaxf(lo, x));
}

__device__ __forceinline__ u32 pack2(u16 lo, u16 hi) noexcept {
    return static_cast<u32>(lo) | (static_cast<u32>(hi) << 16U);
}

__device__ __forceinline__ int min_i32_dev(int a, int b) noexcept {
    return (a < b) ? a : b;
}

__device__ __forceinline__ int max_i32_dev(int a, int b) noexcept {
    return (a > b) ? a : b;
}

__device__ __forceinline__ int pow5_dev(int e) noexcept {
    int r = 1;
    for (int i = e; i < 8; ++i) {
        r *= 5;
    }
    return r;
}

__device__ __forceinline__ int complement_pair_idx_v73(int g0, int g1) noexcept {
    const int a = (g0 < g1) ? g0 : g1;
    const int b = (g0 < g1) ? g1 : g0;
    const int p = (a == 0) ? (b - 1) : ((a == 1) ? (b + 1) : 5);
    return 5 - p;
}

__device__ __forceinline__ int opp_shanten_v73_dev(
    const Tables& tables,
    const u8 hand[kTileTypes],
    int meld_count
) noexcept {
    int c0 = 0;
    int c1 = 0;
    int c2 = 0;
    int c3 = static_cast<int>(kSuitCodeCount);
    int pairs = 0;
    int kinds = 0;
    int opairs = 0;
    int okinds = 0;
    for (int f = 0; f < kTileTypes; ++f) {
        const int c = static_cast<int>(hand[f]);
        if (f < 9) {
            c0 += c * pow5_dev(f);
        } else if (f < 18) {
            c1 += c * pow5_dev(f - 9);
        } else if (f < 27) {
            c2 += c * pow5_dev(f - 18);
        } else {
            c3 += c * pow5_dev(f - 27 + 2);
        }
        pairs += (c >= 2) ? 1 : 0;
        kinds += (c > 0) ? 1 : 0;
        if (is_orphan_tile(f)) {
            opairs += (c >= 2) ? 1 : 0;
            okinds += (c > 0) ? 1 : 0;
        }
    }
    const ShDp32 d0 = unpack_dp32(__ldg(&tables.shanten[c0]));
    const ShDp32 d1 = unpack_dp32(__ldg(&tables.shanten[c1]));
    const ShDp32 d2 = unpack_dp32(__ldg(&tables.shanten[c2]));
    const ShDp32 d3 = unpack_dp32(__ldg(&tables.shanten[c3]));
    const ShDp32 m01 = merge_dp32(d0, d1);
    const ShDp32 m23 = merge_dp32(d2, d3);
    const int tsets = clamp_int(4 - meld_count, 0, 4);
    const int dn = combine_dp32(m01, m23, tsets) - 1;
    const int mk = 7 - kinds;
    const int dp = (meld_count == 0) ? (7 - pairs + (mk > 0 ? mk : 0) - 1) : 14;
    const int dor = (meld_count == 0) ? (14 - okinds - (opairs > 0 ? 1 : 0) - 1) : 14;
    const int b1 = (dn < dp) ? dn : dp;
    return (dor < b1) ? dor : b1;
}

__device__ __forceinline__ float snap_tile_danger_bf16(u16 bf_bits) noexcept {
    const float v = v72_detail::bf16_bits_to_float(bf_bits);
    if (v > 0.10F && v < 0.20F) {
        return 0.15F;
    }
    return v;
}

__device__ __forceinline__ float d4_norm(int dist) noexcept {
    return clamp01(static_cast<float>(4 - dist) * 0.25F);
}

__device__ __forceinline__ float d6_norm(u8 dist) noexcept {
    return clamp01(__fdiv_rn(static_cast<float>(6 - static_cast<int>(dist)), 6.0F));
}

template <bool kFromFast>
__device__ __forceinline__ void load_hist_entry_v73(
    const fast::DeviceBatch& batch,
    const State* states,
    int game,
    int stp,
    int& a_out,
    int& act_out,
    int& tg_out
) noexcept {
    if constexpr (kFromFast) {
        (void)states;
        const u16 w = batch.history[fast::aosoa_idx(game, kActionHistoryLength, stp)];
        a_out = static_cast<int>((w >> 9U) & 3U);
        act_out = static_cast<int>(w & 0x7FU);
        tg_out = static_cast<int>((w >> 7U) & 3U) - 1;
    } else {
        (void)batch;
        const State& st = states[game];
        a_out = static_cast<int>(st.round.action_history[0][stp]);
        act_out = static_cast<int>(st.round.action_history[1][stp]) & 0x7F;
        tg_out = static_cast<int>(st.round.action_history[2][stp]);
    }
}

struct ShTmpV73 {
    u32 s_minus[kTileTypes];
    u32 s_plus[kTileTypes];
    ShDp32 pair_dp[6];
    ShDp32 other_dp[4];
    ShDp32 d_other_dp[3];
    int base_code[4];
    u32 packed_sh[4];
    u8 hand34[kTileTypes];
};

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

// Kernel 1: Exact Option S3-C in-place sanitizer on tok_pub [B, 39, 128] matching
// `sanitize_tok_pub_s3` in `hydra3_tpu/hydra3_tpu/s3_symmetry.py:617-690`:
//   - Trap #1: zero col 95 strictly on suited tile rows 0..26 (leave rows 27..38 untouched).
//   - Trap #2: exact 3-CAS compare-exchange ascending sort in FP32 on seat rows 34..37 cols 45..47.
//   - Trap #3: replace suited meld suit entries (meld_kind > 0 & clip(rint(ms*3), 0, 3) < 3)
//     on seat rows 34..37 cols {66, 72, 78, 84} with 0.5 (0x3F00U); leave empty/honor untouched.
//   - Match row 38 (including cols 91..95) stays 100% untouched.
__global__ void __launch_bounds__(kV73LightThreads, 4) v73_sanitize_s3_kernel(
    int games,
    u16* MAHCU_RESTRICT tok_v72_pub_bf16
) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int game = static_cast<int>(blockIdx.x) * kV73LightWarps + warp_in_blk;
    if (game >= games || tok_v72_pub_bf16 == nullptr) {
        return;
    }
    u16* const tok = tok_v72_pub_bf16 +
        static_cast<std::size_t>(game) * static_cast<std::size_t>(kTokenFloatsV72);
    if (lane < 27) {
        tok[lane * kTokenWidthV72 + 95] = 0U;
        return;
    }
    if (lane < 31) {
        const int rel = lane - 27;
        u16* const r = tok + (34 + rel) * kTokenWidthV72;
        const float a = v72_detail::bf16_bits_to_float(r[45]);
        const float b = v72_detail::bf16_bits_to_float(r[46]);
        const float c = v72_detail::bf16_bits_to_float(r[47]);
        const float ab_lo = fminf(a, b);
        const float ab_hi = fmaxf(a, b);
        const float hi = fmaxf(ab_hi, c);
        const float mid_tmp = fminf(ab_hi, c);
        const float lo = fminf(ab_lo, mid_tmp);
        const float mid = fmaxf(ab_lo, mid_tmp);
        r[45] = f2bf(lo);
        r[46] = f2bf(mid);
        r[47] = f2bf(hi);

#pragma unroll
        for (int m = 0; m < kMaxMelds; ++m) {
            const int mk_col = 65 + m * 6;
            const int ms_col = 66 + m * 6;
            const float mk = v72_detail::bf16_bits_to_float(r[mk_col]);
            if (mk > 0.0F) {
                const float ms = v72_detail::bf16_bits_to_float(r[ms_col]);
                const int s_idx = clamp_int(static_cast<int>(rintf(ms * 3.0F)), 0, 3);
                if (s_idx < 3) {
                    r[ms_col] = kBf16Half;
                }
            }
        }
    }
}

struct alignas(16) V73PubWarpScratch {
    u64 passed_mask[3];
    u64 own_disc_mask[kPlayers];
    u64 post_riichi_disc[kPlayers];
    u64 genbutsu_full[3];
    u64 dora_mask;
    u64 hero_held_mask;
    v72_detail::ScoreLadderGrades sl_opp[3];
    u32 seen_u32[kTileTypes];
    i32 score[kPlayers];
    i32 honba;
    int actor;
    int dealer;
    int round;
    int rlim;
    int kyotaku;
    int n_dora;
    int rstep;
    int last_player;
    int target;
    int ev_len_v73;
    u32 pub_red_mask;
    u32 active_opp_danger_mask;
    u16 river[kPlayers][kMaxRiverTiles];
    u16 melds[kPlayers][kMaxMelds];
    i8 omote_dora[kTileTypes];
    i8 dora[kMaxDoraIndicators];
    i8 seat_wind[kPlayers];
    i8 init_wind[kPlayers];
    i8 riichi_disc_slot[kPlayers];
    u8 hero_hand[kTileTypes];
    u8 seen[kTileTypes];
    u8 suit_disc_cnt[kPlayers][4];
    u8 dc[kPlayers];
    u8 mc[kPlayers];
    u8 open_mc[kPlayers];
    u8 riichi[kPlayers];
    u8 r_idx[kPlayers];
    u8 first_pr_slot[kPlayers];
    u8 seen_call[kPlayers];
    u8 streak_done[kPlayers];
    u8 pc_tsumo_streak[kPlayers];
    u8 seat_pr_push[kPlayers];
    u8 seat_pc_ted[kPlayers];
    u8 seat_opened_fwd[kPlayers];
    u8 ev_m_idx[kPlayers];
    u8 opp_flush_sig[3];
    u8 opp_n_suits[3];
    u8 opp_target_suit_mask[3];
    u8 opp_has_honor_meld[3];
    u8 kan_declared;
    u8 public_view;
    u8 active;
};

static_assert(sizeof(V73PubWarpScratch) % 16U == 0U, "V73PubWarpScratch 16B alignment");
static_assert(
    static_cast<std::size_t>(kV73LightWarps) * sizeof(V73PubWarpScratch) <= 48U * 1024U,
    "V73PubWarpScratch SMEM budget"
);

// Kernel 2: Warp-cooperative public tok_ext [B, 39, 16] encoder (8 warps/CTA, STACK: 0).
// Zeroes out_tok_ext_bf16 and emits all public opponent/tile/match tok_ext features
// (plus opponent seat hand-safe counts cols 5..6 when !public_view && active) with exact
// Trap #4 S_3 suit-equivariant honor-meld target-suit bitmasking.
template <bool kFromFast>
__global__ void __launch_bounds__(kV73LightThreads, 4) v73_tok_ext_public_kernel(
    fast::DeviceBatch batch,
    const State* MAHCU_RESTRICT states,
    PacketV73Config cfg,
    PacketV73Views views,
    const i32* MAHCU_RESTRICT event_lens_opt
) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int game = static_cast<int>(blockIdx.x) * kV73LightWarps + warp_in_blk;
    if (game >= cfg.games || views.out_tok_ext_bf16 == nullptr) {
        return;
    }

    __shared__ alignas(
        16
    ) unsigned char raw_smem[static_cast<std::size_t>(kV73LightWarps) * sizeof(V73PubWarpScratch)];
    auto& ws = *reinterpret_cast<V73PubWarpScratch*>(
        raw_smem + static_cast<std::size_t>(warp_in_blk) * sizeof(V73PubWarpScratch)
    );

    u16* const dst = views.out_tok_ext_bf16 +
        static_cast<std::size_t>(game) * static_cast<std::size_t>(kV73TokExtFloats);
    auto* const dst_u4 = reinterpret_cast<uint4*>(dst);
    const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);
    for (int idx = lane; idx < kV73TokExtU4; idx += 32) {
        dst_u4[idx] = z4;
    }
    for (int f = lane; f < kTileTypes; f += 32) {
        ws.seen_u32[f] = 0U;
        ws.omote_dora[f] = 0;
        ws.hero_hand[f] = 0U;
    }
    if (lane < 3) {
        ws.passed_mask[lane] = 0ULL;
        ws.genbutsu_full[lane] = 0ULL;
        ws.opp_flush_sig[lane] = 0U;
        ws.opp_n_suits[lane] = 0U;
        ws.opp_target_suit_mask[lane] = 0U;
        ws.opp_has_honor_meld[lane] = 0U;
    }
    if (lane < kPlayers) {
        ws.own_disc_mask[lane] = 0ULL;
        ws.post_riichi_disc[lane] = 0ULL;
        ws.riichi_disc_slot[lane] = -1;
        ws.first_pr_slot[lane] = 255U;
        ws.open_mc[lane] = 0U;
        ws.seen_call[lane] = 0U;
        ws.streak_done[lane] = 0U;
        ws.pc_tsumo_streak[lane] = 0U;
        ws.seat_pr_push[lane] = 0U;
        ws.seat_pc_ted[lane] = 0U;
        ws.seat_opened_fwd[lane] = 0U;
        ws.ev_m_idx[lane] = 0U;
        for (int s = 0; s < 4; ++s) {
            ws.suit_disc_cnt[lane][s] = 0U;
        }
    }
    if (lane == 0) {
        ws.dora_mask = 0ULL;
        ws.hero_held_mask = 0ULL;
        ws.pub_red_mask = 0U;
        ws.active_opp_danger_mask = 0U;
        ws.ev_len_v73 = 0;
        const bool pv = (views.tok_v72_pub_bf16 != nullptr) &&
            (views.tok_v72_pub_bf16
                 [static_cast<std::size_t>(game) * static_cast<std::size_t>(kTokenFloatsV72) +
                  static_cast<std::size_t>(38 * kTokenWidthV72 + 63)] != 0U);
        ws.public_view = pv ? 1U : 0U;
    }
    __syncwarp();

    if constexpr (kFromFast) {
        for (int i = lane; i < kPlayers * kMaxRiverTiles; i += 32) {
            ws.river[i / kMaxRiverTiles][i % kMaxRiverTiles] =
                batch.river[fast::aosoa_idx(game, 96, i)];
        }
        if (lane < kPlayers * kMaxMelds) {
            ws.melds[lane >> 2][lane & 3] = batch.melds[fast::aosoa_idx(game, 16, lane)];
        }
        if (lane == 0) {
            const u32 f0 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kFlags0)];
            const u32 f1 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kFlags1)];
            const u32 rp = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kRoundPack)];
            const u32 dm = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kDiscAndMeta)];
            const fast::ColdMeta& cm = batch.cold[game];
            ws.actor = static_cast<int>((f1 >> 8U) & 3U);
            ws.dealer = static_cast<int>((f1 >> 10U) & 3U);
            ws.last_player = static_cast<int>((f1 >> 12U) & 7U) - 1;
            ws.target = static_cast<int>((f1 >> 21U) & 0x3FU) - 1;
            ws.kan_declared = static_cast<u8>((f1 >> 28U) & 1U);
            ws.round = static_cast<int>(cm.round);
            ws.rlim = static_cast<int>(cm.round_limit);
            ws.active = (((rp >> 28U) & 3U) == 0U) ? 1U : 0U;
            ws.kyotaku = static_cast<int>(cm.kyotaku);
            ws.honba = cm.honba;
            ws.n_dora = clamp_int(1 + static_cast<int>((rp >> 24U) & 7U), 1, kMaxDoraIndicators);
            ws.rstep = clamp_int(static_cast<int>((rp >> 16U) & 0xFFU), 0, kActionHistoryLength);
            for (int d = 0; d < kMaxDoraIndicators; ++d) {
                ws.dora[d] = cm.dora_indicators[d];
            }
            for (int p = 0; p < kPlayers; ++p) {
                const u32 hz = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandZ0 + p)];
                ws.score[p] = cm.score[p];
                ws.init_wind[p] = cm.init_wind[p];
                ws.seat_wind[p] = cm.seat_wind[p];
                ws.dc[p] = static_cast<u8>((dm >> static_cast<u32>(p * 5)) & 31U);
                ws.mc[p] = static_cast<u8>((hz >> 24U) & 7U);
                ws.riichi[p] = static_cast<u8>((f0 >> static_cast<u32>(p)) & 1U);
            }
        }
        __syncwarp();
        if (ws.public_view == 0U) {
            const int act_p = ws.actor;
            const u32 hm = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandM0 + act_p)];
            const u32 hp = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandP0 + act_p)];
            const u32 hs = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandS0 + act_p)];
            const u32 hz = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandZ0 + act_p)];
            for (int f = lane; f < kTileTypes; f += 32) {
                const u32 word = (f < 9) ? hm : ((f < 18) ? hp : ((f < 27) ? hs : hz));
                const int sh_b = (f < 27) ? ((f % 9) * 3) : ((f - 27) * 3);
                ws.hero_hand[f] = static_cast<u8>((word >> static_cast<u32>(sh_b)) & 7U);
            }
        }
    } else {
        const State& st = states[game];
        for (int i = lane; i < kPlayers * kMaxRiverTiles; i += 32) {
            ws.river[i / kMaxRiverTiles][i % kMaxRiverTiles] =
                st.players.river[i / kMaxRiverTiles][i % kMaxRiverTiles];
        }
        if (lane < kPlayers * kMaxMelds) {
            ws.melds[lane >> 2][lane & 3] = st.players.melds[lane >> 2][lane & 3];
        }
        if (lane == 0) {
            ws.actor = clamp_int(static_cast<int>(st.current_player), 0, kPlayers - 1);
            ws.dealer = clamp_int(static_cast<int>(st.round.dealer), 0, kPlayers - 1);
            ws.last_player = static_cast<int>(st.round.last_player);
            ws.target = static_cast<int>(st.round.target);
            ws.kan_declared = st.round.kan_declared ? 1U : 0U;
            ws.round = static_cast<int>(st.round.round);
            ws.rlim = static_cast<int>(st.round.round_limit);
            ws.active = (st.terminated == 0 && st.truncated == 0) ? 1U : 0U;
            ws.kyotaku = static_cast<int>(st.round.kyotaku);
            ws.honba = st.round.honba;
            ws.n_dora =
                clamp_int(1 + static_cast<int>(st.round.n_kan_doras), 1, kMaxDoraIndicators);
            ws.rstep = clamp_int(static_cast<int>(st.round.round_step), 0, kActionHistoryLength);
            for (int d = 0; d < kMaxDoraIndicators; ++d) {
                ws.dora[d] = st.round.dora_indicators[d];
            }
            for (int p = 0; p < kPlayers; ++p) {
                ws.score[p] = st.round.score[p];
                ws.init_wind[p] = st.round.init_wind[p];
                ws.seat_wind[p] = st.round.seat_wind[p];
                ws.dc[p] = static_cast<u8>(st.players.discard_counts[p]);
                ws.mc[p] = static_cast<u8>(st.players.meld_counts[p]);
                ws.riichi[p] = st.players.riichi[p] ? 1U : 0U;
            }
        }
        __syncwarp();
        if (ws.public_view == 0U) {
            const int act_p = ws.actor;
            for (int f = lane; f < kTileTypes; f += 32) {
                ws.hero_hand[f] =
                    static_cast<u8>(clamp_int(static_cast<int>(st.players.hand[act_p][f]), 0, 4));
            }
        }
    }
    __syncwarp();

    // Lane 0: dora indicators + backward action_history scan + forward post-call tedashi & ev_len.
    if (lane == 0) {
        u64 dm_loc = 0ULL;
        for (int d = 0; d < ws.n_dora; ++d) {
            const int di = static_cast<int>(ws.dora[d]);
            if (di >= 0 && di < kTileTypesWithRed) {
                const int dif = to_tile_type(di);
                ws.seen_u32[dif] += 1U;
                if (cfg.rules.use_red_fives && is_red_tile(di) && dif < 27) {
                    ws.pub_red_mask |= 1U << static_cast<u32>(dif / 9);
                }
                const int df = v72_detail::dora_next_face(dif);
                dm_loc |= 1ULL << static_cast<u32>(df);
                ws.omote_dora[df] = static_cast<i8>(ws.omote_dora[df] + 1);
            }
        }
        ws.dora_mask = dm_loc;

        for (int p = 0; p < kPlayers; ++p) {
            ws.r_idx[p] = ws.dc[p];
        }
        u32 passed_done = 0U;
        u64 seen_discs = 0ULL;
        const int actor = ws.actor;
        const bool claim_disc_win =
            (ws.target >= 0 && ws.kan_declared == 0U && ws.last_player >= 0 &&
             ws.last_player < kPlayers);
        const int claim_last_p = claim_disc_win ? ws.last_player : -1;
        const int claim_dist_actor = claim_disc_win ? ((actor - claim_last_p) & 3) : 0;
        bool found_hist_riichi = false;
        for (int stp = ws.rstep - 1; stp >= 0; --stp) {
            int a = 0;
            int act = 0;
            int tg = -1;
            load_hist_entry_v73<kFromFast>(batch, states, game, stp, a, act, tg);
            if (a < 0 || a >= kPlayers) {
                continue;
            }
            const bool is_disc = (act >= 0 && act < kTileTypesWithRed) || act == kActionTsumogiri;
            const bool is_call =
                (act >= kActionPon && act <= kActionChiRRed) || is_self_kan_action(act);
            if (is_disc) {
                int tile = -1;
                bool is_tsumo = (tg == 1 || act == kActionTsumogiri);
                if (ws.r_idx[a] > 0U) {
                    const u8 slot = static_cast<u8>(ws.r_idx[a] - 1U);
                    ws.r_idx[a] = slot;
                    if (static_cast<int>(slot) < kMaxRiverTiles) {
                        const u16 rv = ws.river[a][slot];
                        tile = river_tile(rv);
                        if (tile >= 0) {
                            is_tsumo = river_is_tsumogiri(rv);
                        }
                    }
                }
                if (tile < 0 && act >= 0 && act < kTileTypesWithRed) {
                    tile = act;
                }
                const bool is_live_claim_disc =
                    claim_disc_win && (stp == ws.rstep - 1) && (a == claim_last_p);
                if (a != actor) {
                    const int o_a = (a - actor + 3) & 3;
                    passed_done |= 1U << static_cast<u32>(o_a);
                }
                if (tile >= 0 && tile < kTileTypesWithRed) {
                    const int face = to_tile_type(tile);
                    const u64 fbit = 1ULL << static_cast<u32>(face);
#pragma unroll
                    for (int o = 0; o < 3; ++o) {
                        if (((passed_done >> static_cast<u32>(o)) & 1U) == 0U) {
                            if (is_live_claim_disc) {
                                const int op = (actor + 1 + o) & 3;
                                const int dist_op = (op - claim_last_p) & 3;
                                if (dist_op > 0 && dist_op < claim_dist_actor) {
                                    ws.passed_mask[o] |= fbit;
                                }
                            } else {
                                ws.passed_mask[o] |= fbit;
                            }
                        }
                    }
                    if (!is_live_claim_disc) {
                        seen_discs |= fbit;
                    }
                    if (ws.seen_call[a] == 0U) {
                        if (is_tsumo) {
                            if (ws.streak_done[a] == 0U) {
                                ws.pc_tsumo_streak[a] = static_cast<u8>(ws.pc_tsumo_streak[a] + 1U);
                            }
                        } else {
                            ws.streak_done[a] = 1U;
                        }
                    }
                }
            } else if (is_call) {
                if (a != actor) {
                    const int o_a = (a - actor + 3) & 3;
                    passed_done |= 1U << static_cast<u32>(o_a);
                }
                ws.seen_call[a] = 1U;
                ws.streak_done[a] = 1U;
            } else if (act == kActionRiichi) {
                if (ws.post_riichi_disc[a] == 0ULL) {
                    ws.post_riichi_disc[a] = seen_discs;
                }
                found_hist_riichi = true;
#pragma unroll
                for (int q = 0; q < kPlayers; ++q) {
                    ws.first_pr_slot[q] = static_cast<u8>(ws.r_idx[q] + ((q == a) ? 1U : 0U));
                }
            }
        }
        if (!found_hist_riichi) {
            int best_rt = 255;
            int best_off = kPlayers;
            for (int off = 0; off < kPlayers; ++off) {
                const int p = (ws.dealer + off) & 3;
                const int dcp = static_cast<int>(ws.dc[p]);
                for (int s = 0; s < dcp && s < kMaxRiverTiles; ++s) {
                    if (river_is_riichi(ws.river[p][s])) {
                        if (s < best_rt) {
                            best_rt = s;
                            best_off = off;
                        }
                        break;
                    }
                }
            }
            if (best_rt < 255) {
                for (int off = 0; off < kPlayers; ++off) {
                    const int p = (ws.dealer + off) & 3;
                    ws.first_pr_slot[p] =
                        static_cast<u8>((off > best_off) ? best_rt : (best_rt + 1));
                }
            }
        }

        // Forward pass: count seat_post_call_ted AND (when event_lens_opt == nullptr) ev_len_v73.
        const int ev_cap = (cfg.max_events > 1) ? cfg.max_events : kV73MaxEvents;
        int n_ev = 0;
        const bool count_ev = (event_lens_opt == nullptr);
        if (!count_ev) {
            n_ev = clamp_int(event_lens_opt[game], 0, kV73MaxEvents);
        }
        if (ws.rstep > 0) {
            int dora_emitted = 1;
            bool pending_kan_dora = false;
            if (count_ev && ws.n_dora > 0 && ws.dora[0] >= 0 && ws.dora[0] < kTileTypesWithRed) {
                ++n_ev;
            }
            for (int stp = 0; stp < ws.rstep; ++stp) {
                int a = 0;
                int act = 0;
                int tg = -1;
                load_hist_entry_v73<kFromFast>(batch, states, game, stp, a, act, tg);
                if (a < 0 || a >= kPlayers) {
                    continue;
                }
                if (act >= kActionPon && act <= kActionChiRRed) {
                    ws.seat_opened_fwd[a] = 1U;
                } else if (
                    ws.seat_opened_fwd[a] != 0U && act >= 0 && act < kTileTypesWithRed && tg != 1
                ) {
                    ws.seat_pc_ted[a] = static_cast<u8>(ws.seat_pc_ted[a] + 1U);
                }
                if (count_ev) {
                    if (act >= 0 && act < kTileTypesWithRed) {
                        ++n_ev;
                        if (pending_kan_dora && dora_emitted < ws.n_dora) {
                            const int di = static_cast<int>(ws.dora[dora_emitted++]);
                            if (di >= 0 && di < kTileTypesWithRed) {
                                ++n_ev;
                            }
                            pending_kan_dora = false;
                        }
                    } else if (act == kActionRiichi) {
                        ++n_ev;
                    } else if (
                        is_self_kan_action(act) || (act >= kActionPon && act <= kActionChiRRed)
                    ) {
                        u32 kd = kPubEvPon;
                        bool is_kakan_upgrade = false;
                        if (is_self_kan_action(act)) {
                            const int kf = act - kTileTypesWithRed;
                            const int mc_a = static_cast<int>(ws.mc[a]);
                            const int mi = static_cast<int>(ws.ev_m_idx[a]);
                            const int lim = min_i32_dev(mi, mc_a);
                            for (int sm = 0; sm < lim && sm < kMaxMelds; ++sm) {
                                const u16 prev_mw = ws.melds[a][sm];
                                if (meld_is_added_kan(prev_mw) && meld_target_type(prev_mw) == kf) {
                                    is_kakan_upgrade = true;
                                    kd = kPubEvKakan;
                                    break;
                                }
                            }
                        }
                        if (!is_kakan_upgrade) {
                            const int mi = static_cast<int>(ws.ev_m_idx[a]);
                            if (mi < static_cast<int>(ws.mc[a]) && mi < kMaxMelds) {
                                const u16 mw = ws.melds[a][mi];
                                ws.ev_m_idx[a] = static_cast<u8>(mi + 1);
                                if (!meld_is_empty(mw)) {
                                    if (meld_is_chi(mw)) {
                                        kd = kPubEvChi;
                                    } else if (meld_is_closed_kan(mw)) {
                                        kd = kPubEvAnkan;
                                    } else if (meld_is_added_kan(mw)) {
                                        kd = (act == kActionPon || act == kActionPonRed)
                                            ? kPubEvPon
                                            : kPubEvKakan;
                                    } else if (meld_is_kan(mw)) {
                                        kd = kPubEvDaiminkan;
                                    }
                                }
                            } else if (is_self_kan_action(act)) {
                                kd = kPubEvAnkan;
                            } else if (act == kActionOpenKan) {
                                kd = kPubEvDaiminkan;
                            } else if (is_chi_action(act)) {
                                kd = kPubEvChi;
                            }
                        }
                        ++n_ev;
                        if (kd == kPubEvAnkan) {
                            if (dora_emitted < ws.n_dora) {
                                const int di = static_cast<int>(ws.dora[dora_emitted++]);
                                if (di >= 0 && di < kTileTypesWithRed) {
                                    ++n_ev;
                                }
                            }
                        } else if (kd == kPubEvKakan || kd == kPubEvDaiminkan) {
                            pending_kan_dora = true;
                        }
                    }
                }
            }
            if (count_ev) {
                while (dora_emitted < ws.n_dora) {
                    const int di = static_cast<int>(ws.dora[dora_emitted++]);
                    if (di >= 0 && di < kTileTypesWithRed) {
                        ++n_ev;
                    }
                }
                ws.ev_len_v73 = min_i32_dev(n_ev, ev_cap);
            } else {
                ws.ev_len_v73 = n_ev;
            }
        } else if (count_ev) {
            for (int d = 0; d < ws.n_dora; ++d) {
                const int di = static_cast<int>(ws.dora[d]);
                if (di >= 0 && di < kTileTypesWithRed) {
                    ++n_ev;
                }
            }
            for (int p = 0; p < kPlayers; ++p) {
                const int dcp = static_cast<int>(ws.dc[p]);
                for (int s = 0; s < dcp && s < kMaxRiverTiles; ++s) {
                    const u16 rv = ws.river[p][s];
                    if (river_tile(rv) >= 0) {
                        n_ev += river_is_riichi(rv) ? 2 : 1;
                    }
                }
                const int mcp = static_cast<int>(ws.mc[p]);
                for (int m = 0; m < mcp && m < kMaxMelds; ++m) {
                    if (!meld_is_empty(ws.melds[p][m])) {
                        ++n_ev;
                    }
                }
            }
            ws.ev_len_v73 = min_i32_dev(n_ev, ev_cap);
        } else {
            ws.ev_len_v73 = n_ev;
        }
    }
    __syncwarp();

    // Lanes 0..3: per-player rivers & melds in parallel.
    if (lane < kPlayers) {
        const int p = lane;
        const int mcp = static_cast<int>(ws.mc[p]);
        int omc = 0;
        for (int m = 0; m < mcp && m < kMaxMelds; ++m) {
            const u16 mw = ws.melds[p][m];
            if (meld_is_empty(mw)) {
                continue;
            }
            if (!meld_is_closed_kan(mw)) {
                ++omc;
            }
            const int tf = meld_target_type(mw);
            if (meld_is_chi(mw)) {
                const int lo = clamp_int(tf - chi_index(meld_action(mw)), 0, 31);
                atomicAdd(&ws.seen_u32[lo], 1U);
                atomicAdd(&ws.seen_u32[lo + 1], 1U);
                atomicAdd(&ws.seen_u32[lo + 2], 1U);
            } else if (tf >= 0 && tf < kTileTypes) {
                atomicAdd(&ws.seen_u32[tf], meld_is_kan(mw) ? 4U : 3U);
            }
            if (cfg.rules.use_red_fives && meld_contains_red(mw) && tf >= 0 && tf < 27) {
                atomicOr(&ws.pub_red_mask, 1U << static_cast<u32>(tf / 9));
            }
        }
        ws.open_mc[p] = static_cast<u8>(omc);
        if (omc == 0) {
            ws.pc_tsumo_streak[p] = 0U;
        }
        const int dcp = static_cast<int>(ws.dc[p]);
        const int fpr = static_cast<int>(ws.first_pr_slot[p]);
        u64 own_m = 0ULL;
        int sc0 = 0;
        int sc1 = 0;
        int sc2 = 0;
        int sc3 = 0;
        int pr_push = 0;
        for (int s = 0; s < dcp && s < kMaxRiverTiles; ++s) {
            const u16 rv = ws.river[p][s];
            const int tile = river_tile(rv);
            if (tile < 0) {
                continue;
            }
            const int f = to_tile_type(tile);
            if (rv != kEmptyRiver && !river_is_called_away(rv) && tile < kTileTypesWithRed) {
                atomicAdd(&ws.seen_u32[f], 1U);
                if (cfg.rules.use_red_fives && is_red_tile(tile) && f < 27) {
                    atomicOr(&ws.pub_red_mask, 1U << static_cast<u32>(f / 9));
                }
            }
            own_m |= 1ULL << static_cast<u32>(f);
            if (f < 9) {
                ++sc0;
            } else if (f < 18) {
                ++sc1;
            } else if (f < 27) {
                ++sc2;
            } else {
                ++sc3;
            }
            if (river_is_riichi(rv)) {
                ws.riichi_disc_slot[p] = static_cast<i8>(s);
            }
            if (s >= fpr && !river_is_tsumogiri(rv)) {
                ++pr_push;
            }
        }
        ws.own_disc_mask[p] = own_m;
        ws.suit_disc_cnt[p][0] = static_cast<u8>(sc0);
        ws.suit_disc_cnt[p][1] = static_cast<u8>(sc1);
        ws.suit_disc_cnt[p][2] = static_cast<u8>(sc2);
        ws.suit_disc_cnt[p][3] = static_cast<u8>(sc3);
        ws.seat_pr_push[p] = static_cast<u8>(pr_push);
    }
    __syncwarp();

    // Finalize seen[0..33] and hero_held_mask across all 32 lanes.
    u32 held_lo = 0U;
    u32 held_hi = 0U;
    for (int pass = 0; pass < 2; ++pass) {
        const int f = pass * 32 + lane;
        bool is_held = false;
        if (f < kTileTypes) {
            const int hc = (ws.public_view == 0U) ? static_cast<int>(ws.hero_hand[f]) : 0;
            const int sv = clamp_int(static_cast<int>(ws.seen_u32[f]) + hc, 0, 4);
            ws.seen[f] = static_cast<u8>(sv);
            is_held = (ws.public_view == 0U && ws.active != 0U && hc > 0);
        }
        const u32 hb = __ballot_sync(kFullWarpMask, is_held);
        if (pass == 0) {
            held_lo = hb;
        } else {
            held_hi = hb & 3U;
        }
    }
    if (lane == 0) {
        ws.hero_held_mask = static_cast<u64>(held_lo) | (static_cast<u64>(held_hi) << 32U);
    }
    __syncwarp();

    // Lanes 0..2: opponent seat tok_ext rows 35..37 (cols 0..15) + Trap #4 target suit bitmask.
    const int actor = ws.actor;
    const int round_wind = (ws.round / 4) & 3;
    if (lane < 3) {
        const int o = lane;
        const int op = (actor + 1 + o) & 3;
        const u64 gm_o = ws.own_disc_mask[op] |
            ((ws.riichi[op] != 0U) ? ws.post_riichi_disc[op] : 0ULL) | ws.passed_mask[o];
        ws.genbutsu_full[o] = gm_o;
        const auto sl = v72_detail::compute_score_ladder(
            ws.score,
            ws.init_wind,
            ws.dealer,
            ws.kyotaku,
            static_cast<int>(ws.honba),
            actor,
            op
        );
        ws.sl_opp[o] = sl;

        const int mc_op = clamp_int(static_cast<int>(ws.mc[op]), 0, kMaxMelds);
        const int p_sw = static_cast<int>(ws.seat_wind[op]) & 3;
        const auto ms_op = v73_detail::summarize_melds_v73(
            ws.melds[op],
            mc_op,
            round_wind,
            p_sw,
            ws.omote_dora,
            cfg.rules.use_red_fives
        );
        const int omc = static_cast<int>(ws.open_mc[op]);
        const bool is_rii = (ws.riichi[op] != 0U);
        const bool is_1m = (!is_rii && omc == 1);
        if (is_rii || omc >= 1) {
            atomicOr(&ws.active_opp_danger_mask, 1U << static_cast<u32>(o));
        }
        const int n_suits = __popc(ms_op.suit_mask & 7U);
        ws.opp_n_suits[o] = static_cast<u8>(n_suits);
        ws.opp_has_honor_meld[o] = ms_op.has_honor ? 1U : 0U;

        const int dcp = static_cast<int>(ws.dc[op]);
        const int sd0 = static_cast<int>(ws.suit_disc_cnt[op][0]);
        const int sd1 = static_cast<int>(ws.suit_disc_cnt[op][1]);
        const int sd2 = static_cast<int>(ws.suit_disc_cnt[op][2]);
        const int suited_discs = sd0 + sd1 + sd2;
        float other_suit_ratio = 0.0F;
        u8 tmask = 0U;
        if (n_suits == 1) {
            tmask = static_cast<u8>(ms_op.suit_mask & 7U);
            const int ts_cnt =
                ((ms_op.suit_mask & 1U) != 0U) ? sd0 : (((ms_op.suit_mask & 2U) != 0U) ? sd1 : sd2);
            if (dcp > 0) {
                other_suit_ratio =
                    __fdiv_rn(static_cast<float>(suited_discs - ts_cnt), static_cast<float>(dcp));
            }
        } else if (n_suits == 0) {
            // Option S3-C Trap #4: mark ALL suits tied for minimum discard count symmetrically.
            const int min_sd = min_i32_dev(sd0, min_i32_dev(sd1, sd2));
            tmask = static_cast<u8>(
                ((sd0 == min_sd) ? 1U : 0U) | ((sd1 == min_sd) ? 2U : 0U) |
                ((sd2 == min_sd) ? 4U : 0U)
            );
            if (dcp > 0) {
                other_suit_ratio =
                    __fdiv_rn(static_cast<float>(suited_discs - min_sd), static_cast<float>(dcp));
            }
        }
        ws.opp_target_suit_mask[o] = tmask;
        const bool flush_s = (omc >= 1 && n_suits <= 1 && (omc >= 2 || other_suit_ratio >= 0.65F));
        ws.opp_flush_sig[o] = flush_s ? 1U : 0U;
        const bool tanyao_s = (omc >= 1 && !ms_op.any_outside && ms_op.yakuhai_han == 0);
        const bool yakuhai_s = (omc >= 1 && ms_op.yakuhai_han >= 1);

        int min_open_han = 0;
        if (omc >= 1) {
            const int y_floor = (flush_s && !ms_op.has_honor && n_suits == 1)
                ? 5
                : (flush_s ? 2 : ((ms_op.yakuhai_han == 0) ? 1 : 0));
            min_open_han = ms_op.meld_omote_dora + ms_op.meld_aka + ms_op.yakuhai_han + y_floor;
        } else if (is_rii) {
            min_open_han = 1 + ms_op.meld_omote_dora + ms_op.meld_aka;
        }
        const float opp_speed = is_rii
            ? 1.0F
            : ((omc >= 1)
                   ? clampf_v73(
                         0.22F * static_cast<float>(omc) + 0.03F * static_cast<float>(dcp) +
                             (ws.pc_tsumo_streak[op] >= 2U ? 0.10F : 0.0F),
                         0.0F,
                         0.95F
                     )
                   : clampf_v73(0.035F * static_cast<float>(max_i32_dev(0, dcp - 4)), 0.0F, 0.65F));

        float gh_norm = 0.0F;
        float sh_norm = 0.0F;
        if (ws.hero_held_mask != 0ULL) {
            int gh_cnt = 0;
            int sh_cnt = 0;
            u64 hm = ws.hero_held_mask;
            while (hm != 0ULL) {
                const int hf = __ffsll(static_cast<long long>(hm)) - 1;
                hm &= hm - 1ULL;
                const int hc = static_cast<int>(ws.hero_hand[hf]);
                const u64 fbit = 1ULL << static_cast<u32>(hf);
                if ((gm_o & fbit) != 0ULL) {
                    gh_cnt += hc;
                    sh_cnt += hc;
                } else if (
                    v73_detail::tile_danger_1opp(hf, gm_o, static_cast<int>(ws.seen[hf])) <= 0.25F
                ) {
                    sh_cnt += hc;
                }
            }
            gh_norm = clamp01(__fdiv_rn(static_cast<float>(gh_cnt), 14.0F));
            sh_norm = clamp01(__fdiv_rn(static_cast<float>(sh_cnt), 14.0F));
        }

        const int rslot = static_cast<int>(ws.riichi_disc_slot[op]);
        u16* const r = dst + (35 + o) * kV73TokExtCols;
        r[0] = f2bf(is_1m ? 1.0F : 0.0F);
        r[1] = f2bf((is_rii || omc >= 1) ? 1.0F : 0.0F);
        r[2] = f2bf(clampf_v73(
            static_cast<float>(ms_op.meld_omote_dora + ms_op.meld_aka) * 0.125F,
            0.0F,
            1.5F
        ));
        r[3] = f2bf(clampf_v73(static_cast<float>(min_open_han) * 0.125F, 0.0F, 1.5F));
        r[4] = f2bf(opp_speed);
        r[5] = f2bf(gh_norm);
        r[6] = f2bf(sh_norm);
        r[7] = f2bf(flush_s ? 1.0F : 0.0F);
        r[8] = f2bf(tanyao_s ? 1.0F : 0.0F);
        r[9] = f2bf(yakuhai_s ? 1.0F : 0.0F);
        r[10] = f2bf((is_rii && rslot >= 0 && rslot < 6) ? 1.0F : 0.0F);
        r[11] = f2bf((is_rii && rslot >= 12) ? 1.0F : 0.0F);
        r[12] = f2bf(
            (op == ws.dealer && (is_rii || omc >= 1 || ws.seat_pr_push[op] >= 1U)) ? 1.0F : 0.0F
        );
        r[13] = f2bf((sl.passed_by_ron >= 7 || sl.passed_by_tsumo >= 7) ? 1.0F : 0.0F);
        r[14] = f2bf((sl.passed_by_ron >= 8 || sl.passed_by_tsumo >= 8) ? 1.0F : 0.0F);
        r[15] = f2bf(clamp01(__fdiv_rn(static_cast<float>(ws.seat_pc_ted[op]), 6.0F)));
    }
    __syncwarp();

    // Tile rows 0..33 public 1-meld + Riichi danger columns (cols 3..6) across all 32 lanes.
    const u32 active_mask = ws.active_opp_danger_mask;
    if (active_mask != 0U) {
        const u64 dm = ws.dora_mask;
        const u32 prm = ws.pub_red_mask;
        for (int f = lane; f < kTileTypes; f += 32) {
            const u64 fbit = 1ULL << static_cast<u32>(f);
            const u32 suit_bit = (f < 27) ? (1U << static_cast<u32>(f / 9)) : 0U;
            const int sf = static_cast<int>(ws.seen[f]);
            float max_d1 = 0.0F;
            float sum_d1 = 0.0F;
            float flush_d1 = 0.0F;
            u32 om = active_mask;
            while (om != 0U) {
                const int o = __ffs(static_cast<int>(om)) - 1;
                om &= om - 1U;
                const int op = (actor + 1 + o) & 3;
                const float d_o = v73_detail::tile_danger_1opp(f, ws.genbutsu_full[o], sf);
                if (d_o > max_d1) {
                    max_d1 = d_o;
                }
                sum_d1 += d_o;
                if (ws.open_mc[op] >= 1U && ws.opp_flush_sig[o] != 0U && d_o > 0.0F) {
                    const u32 tmask = static_cast<u32>(ws.opp_target_suit_mask[o]);
                    if (ws.opp_n_suits[o] == 1U) {
                        if ((f < 27 && ((tmask & suit_bit) != 0U)) ||
                            (f >= 27 && ws.opp_has_honor_meld[o] != 0U)) {
                            if (d_o > flush_d1) {
                                flush_d1 = d_o;
                            }
                        }
                    } else if (ws.opp_n_suits[o] == 0U && ws.opp_has_honor_meld[o] != 0U) {
                        if (f >= 27 || (f < 27 && ((tmask & suit_bit) != 0U))) {
                            const float fd = 0.75F * d_o;
                            if (fd > flush_d1) {
                                flush_d1 = fd;
                            }
                        }
                    }
                }
            }
            if (max_d1 <= 0.0F) {
                continue;
            }
            float dora_prox = 0.0F;
            if ((dm & fbit) != 0ULL) {
                dora_prox = 1.0F;
            } else if (f < 27) {
                const int rank_f = f % 9;
                const bool lo = (rank_f > 0) && ((dm & (1ULL << static_cast<u32>(f - 1))) != 0ULL);
                const bool hi = (rank_f < 8) && ((dm & (1ULL << static_cast<u32>(f + 1))) != 0ULL);
                if (lo || hi) {
                    dora_prox = 0.5F;
                }
            }
            if (cfg.rules.use_red_fives && is_five_type(f) &&
                ((prm >> static_cast<u32>(f / 9)) & 1U) == 0U && dora_prox < 0.5F) {
                dora_prox = 0.5F;
            }
            u16* const r = dst + f * kV73TokExtCols;
            r[3] = f2bf(max_d1);
            r[4] = f2bf(clamp01(__fdiv_rn(sum_d1, 3.0F)));
            r[5] = f2bf(flush_d1);
            r[6] = f2bf(clamp01(max_d1 * dora_prox));
        }
    }

    // Match row 38 public summary & reversal grades (cols 2, 3, 9..15) on lane 0.
    if (lane == 0) {
        int n_1m_or_r = 0;
        bool any_1m = false;
#pragma unroll
        for (int o = 0; o < 3; ++o) {
            const int op = (actor + 1 + o) & 3;
            const bool is_r = (ws.riichi[op] != 0U);
            const int omc = static_cast<int>(ws.open_mc[op]);
            if (is_r || omc >= 1) {
                ++n_1m_or_r;
            }
            if (!is_r && omc == 1) {
                any_1m = true;
            }
        }
        int seat_r0 = 0;
        int seat_r1 = 0;
        int seat_r2 = 0;
        int seat_r3 = 0;
        int hero_rank = 0;
#pragma unroll
        for (int p = 0; p < kPlayers; ++p) {
            const int rk = v72_detail::seat_rank_exact(ws.score, ws.init_wind, p);
            if (rk == 0) {
                seat_r0 = p;
            } else if (rk == 1) {
                seat_r1 = p;
            } else if (rk == 2) {
                seat_r2 = p;
            } else {
                seat_r3 = p;
            }
            if (p == actor) {
                hero_rank = rk;
            }
        }
        auto min_pass_grade = [&](int tgt_seat) noexcept -> int {
            const int o = (tgt_seat - actor + 3) & 3;
            const auto& sl = ws.sl_opp[o];
            return min_i32_dev(sl.by_other_ron, sl.by_tsumo);
        };
        const int ahead_seat = (hero_rank == 1) ? seat_r0 : ((hero_rank == 2) ? seat_r1 : seat_r2);
        const int g_ahead = (hero_rank > 0) ? min_pass_grade(ahead_seat) : 0;
        const int g_first = (hero_rank > 0) ? min_pass_grade(seat_r0) : 0;
        const int g_escape4 = (hero_rank == 3) ? min_pass_grade(seat_r2) : 0;
        const int actor_pts = static_cast<int>(ws.score[actor]) * 100;
        const int s4_pts = static_cast<int>(ws.score[seat_r3]) * 100;

        u16* const r38 = dst + 38 * kV73TokExtCols;
        r38[2] = f2bf(clamp01(__fdiv_rn(static_cast<float>(n_1m_or_r), 3.0F)));
        r38[3] = f2bf(any_1m ? 1.0F : 0.0F);
        r38[9] = f2bf(clamp01(__fdiv_rn(static_cast<float>(g_ahead), 13.0F)));
        r38[10] = f2bf(clamp01(__fdiv_rn(static_cast<float>(g_first), 13.0F)));
        r38[11] = f2bf(clamp01(__fdiv_rn(static_cast<float>(g_escape4), 13.0F)));
        r38[12] = f2bf(
            (hero_rank < 3) ? clampf_v73(
                                  __fdiv_rn(static_cast<float>(actor_pts - s4_pts), 16000.0F),
                                  0.0F,
                                  3.0F
                              )
                            : 0.0F
        );
        r38[13] = f2bf((ws.round >= ws.rlim && hero_rank == 0) ? 1.0F : 0.0F);
        r38[14] = f2bf(
            (ws.round >= ws.rlim && hero_rank < 3 && (actor_pts - s4_pts) <= 12000) ? 1.0F : 0.0F
        );
        r38[15] = f2bf(clamp01(__fdiv_rn(static_cast<float>(ws.ev_len_v73), 96.0F)));
    }
}

struct alignas(16) V73PrivWarpScratch {
    union {
        struct {
            i8 h37[32][40];
        } lane;

        ShTmpV73 sh_tmp;
        u32 seen_u32[kTileTypes];
    } u;

    ShantenOutV71 sh;
    DamaScoreCtxV72 sctx;
    int live_or_unseen[kTileTypes];
    u64 own_disc_mask_actor;
    i8 base_h37[40];
    i8 omote_dora[36];
    u16 cur_melds[kMaxMelds];
    int actor;
    int dealer;
    int round_idx;
    int rlim;
    int actor_sw;
    int actor_mc;
    int target;
    int last_player;
    int wall_rem;
    int unseen_total;
    int hero_dora;
    int hero_aka;
    int hero_draws_left;
    int n_opp_threat;
    u8 actor_concealed;
    u8 actor_riichi;
    u8 kan_declared;
    u8 is_discard_node;
    u8 is_sh_discard_node;
    u8 active_nonpub;
};

static_assert(sizeof(V73PrivWarpScratch) % 16U == 0U, "V73PrivWarpScratch 16B alignment");
static_assert(
    static_cast<std::size_t>(kV73HeavyWarps) * sizeof(V73PrivWarpScratch) <= 48U * 1024U,
    "V73PrivWarpScratch SMEM budget"
);

// Shared warp-cooperative loader for hero hand37, cur_melds, omote_dora, live_or_unseen,
// own_disc_mask_actor, and n_opp_threat. Computes exact seen[0..33] directly from state/batch
// so standalone callers never depend on pre-populated tok_v72_pub_bf16[f, 4].
template <bool kFromFast>
__device__ __forceinline__ void load_hero_seen_and_dora_warp(
    const fast::DeviceBatch& batch,
    const State* states,
    int game,
    int actor,
    const i8* base_h37,
    u32* seen_u32_tmp,
    int* out_live_or_unseen,
    i8* out_omote_dora,
    int& out_unseen_total,
    u64& out_own_disc_actor,
    int& out_n_opp_threat,
    int lane
) noexcept {
    for (int f = lane; f < kTileTypes; f += 32) {
        out_omote_dora[f] = 0;
        seen_u32_tmp[f] = 0U;
    }
    __syncwarp();

    if constexpr (kFromFast) {
        (void)states;
        if (lane == 0) {
            const fast::ColdMeta& cm = batch.cold[game];
            const u32 rp = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kRoundPack)];
            const int n_d =
                clamp_int(1 + static_cast<int>((rp >> 24U) & 7U), 1, kMaxDoraIndicators);
            for (int d = 0; d < n_d; ++d) {
                const int di = static_cast<int>(cm.dora_indicators[d]);
                if (di >= 0 && di < kTileTypesWithRed) {
                    const int dif = to_tile_type(di);
                    const int df = v72_detail::dora_next_face(dif);
                    out_omote_dora[df] = static_cast<i8>(out_omote_dora[df] + 1);
                    atomicAdd(&seen_u32_tmp[dif], 1U);
                }
            }
            const u32 f0 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kFlags0)];
            int nt = 0;
            for (int o = 0; o < 3; ++o) {
                const int op = (actor + 1 + o) & 3;
                const bool rii = ((f0 >> static_cast<u32>(op)) & 1U) != 0U;
                int omc = 0;
                const u32 hz_p =
                    batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandZ0 + op)];
                const int mcp = static_cast<int>((hz_p >> 24U) & 7U);
                for (int m = 0; m < mcp && m < kMaxMelds; ++m) {
                    const u16 mw = batch.melds[fast::aosoa_idx(game, 16, op * kMaxMelds + m)];
                    if (!meld_is_empty(mw) && !meld_is_closed_kan(mw)) {
                        ++omc;
                    }
                }
                if (rii || omc >= 2) {
                    ++nt;
                }
            }
            out_n_opp_threat = nt;
        }
        const u32 dm = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kDiscAndMeta)];
        u64 my_riv = 0ULL;
        const int dc_act = static_cast<int>((dm >> static_cast<u32>(actor * 5)) & 31U);
        if (lane < dc_act && lane < kMaxRiverTiles) {
            const u16 rv = batch.river[fast::aosoa_idx(game, 96, actor * kMaxRiverTiles + lane)];
            const int t = river_tile(rv);
            if (t >= 0) {
                my_riv = 1ULL << static_cast<u32>(to_tile_type(t));
            }
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            my_riv |= __shfl_xor_sync(kFullWarpMask, my_riv, off);
        }
        if (lane == 0) {
            out_own_disc_actor = my_riv;
        }
        if (lane < kPlayers * kMaxMelds) {
            const int p = lane >> 2;
            const int m = lane & 3;
            const u32 hz_p = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandZ0 + p)];
            if (m < static_cast<int>((hz_p >> 24U) & 7U)) {
                const u16 mw = batch.melds[fast::aosoa_idx(game, 16, lane)];
                if (!meld_is_empty(mw)) {
                    const int tf = meld_target_type(mw);
                    if (meld_is_chi(mw)) {
                        const int lo = clamp_int(tf - chi_index(meld_action(mw)), 0, 31);
                        atomicAdd(&seen_u32_tmp[lo], 1U);
                        atomicAdd(&seen_u32_tmp[lo + 1], 1U);
                        atomicAdd(&seen_u32_tmp[lo + 2], 1U);
                    } else if (tf >= 0 && tf < kTileTypes) {
                        atomicAdd(&seen_u32_tmp[tf], meld_is_kan(mw) ? 4U : 3U);
                    }
                }
            }
        }
        for (int i = lane; i < kPlayers * kMaxRiverTiles; i += 32) {
            const int p = i / kMaxRiverTiles;
            const int s = i - p * kMaxRiverTiles;
            if (s < static_cast<int>((dm >> static_cast<u32>(p * 5)) & 31U)) {
                const u16 rv = batch.river[fast::aosoa_idx(game, 96, i)];
                if (rv != kEmptyRiver && !river_is_called_away(rv)) {
                    const int t = river_tile(rv);
                    if (t >= 0 && t < kTileTypesWithRed) {
                        atomicAdd(&seen_u32_tmp[to_tile_type(t)], 1U);
                    }
                }
            }
        }
    } else {
        (void)batch;
        const State& st = states[game];
        if (lane == 0) {
            const int n_d =
                clamp_int(1 + static_cast<int>(st.round.n_kan_doras), 1, kMaxDoraIndicators);
            for (int d = 0; d < n_d; ++d) {
                const int di = static_cast<int>(st.round.dora_indicators[d]);
                if (di >= 0 && di < kTileTypesWithRed) {
                    const int dif = to_tile_type(di);
                    const int df = v72_detail::dora_next_face(dif);
                    out_omote_dora[df] = static_cast<i8>(out_omote_dora[df] + 1);
                    atomicAdd(&seen_u32_tmp[dif], 1U);
                }
            }
            int nt = 0;
            for (int o = 0; o < 3; ++o) {
                const int op = (actor + 1 + o) & 3;
                int omc = 0;
                const int mcp = static_cast<int>(st.players.meld_counts[op]);
                for (int m = 0; m < mcp && m < kMaxMelds; ++m) {
                    const u16 mw = st.players.melds[op][m];
                    if (!meld_is_empty(mw) && !meld_is_closed_kan(mw)) {
                        ++omc;
                    }
                }
                if (st.players.riichi[op] || omc >= 2) {
                    ++nt;
                }
            }
            out_n_opp_threat = nt;
        }
        u64 my_riv = 0ULL;
        const int dc_act = static_cast<int>(st.players.discard_counts[actor]);
        if (lane < dc_act && lane < kMaxRiverTiles) {
            const u16 rv = st.players.river[actor][lane];
            const int t = river_tile(rv);
            if (t >= 0) {
                my_riv = 1ULL << static_cast<u32>(to_tile_type(t));
            }
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            my_riv |= __shfl_xor_sync(kFullWarpMask, my_riv, off);
        }
        if (lane == 0) {
            out_own_disc_actor = my_riv;
        }
        if (lane < kPlayers * kMaxMelds) {
            const int p = lane >> 2;
            const int m = lane & 3;
            if (m < static_cast<int>(st.players.meld_counts[p])) {
                const u16 mw = st.players.melds[p][m];
                if (!meld_is_empty(mw)) {
                    const int tf = meld_target_type(mw);
                    if (meld_is_chi(mw)) {
                        const int lo = clamp_int(tf - chi_index(meld_action(mw)), 0, 31);
                        atomicAdd(&seen_u32_tmp[lo], 1U);
                        atomicAdd(&seen_u32_tmp[lo + 1], 1U);
                        atomicAdd(&seen_u32_tmp[lo + 2], 1U);
                    } else if (tf >= 0 && tf < kTileTypes) {
                        atomicAdd(&seen_u32_tmp[tf], meld_is_kan(mw) ? 4U : 3U);
                    }
                }
            }
        }
        for (int i = lane; i < kPlayers * kMaxRiverTiles; i += 32) {
            const int p = i / kMaxRiverTiles;
            const int s = i - p * kMaxRiverTiles;
            if (s < static_cast<int>(st.players.discard_counts[p])) {
                const u16 rv = st.players.river[p][s];
                if (rv != kEmptyRiver && !river_is_called_away(rv)) {
                    const int t = river_tile(rv);
                    if (t >= 0 && t < kTileTypesWithRed) {
                        atomicAdd(&seen_u32_tmp[to_tile_type(t)], 1U);
                    }
                }
            }
        }
    }
    __syncwarp();

    int u_sum = 0;
    for (int f = lane; f < kTileTypes; f += 32) {
        const int sf =
            static_cast<int>(seen_u32_tmp[f]) + stage2b_detail::h37_face_cnt(base_h37, f);
        const int lv = clamp_int(4 - clamp_int(sf, 0, 4), 0, 4);
        out_live_or_unseen[f] = lv;
        u_sum += lv;
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        u_sum += __shfl_xor_sync(kFullWarpMask, u_sum, off);
    }
    if (lane == 0) {
        out_unseen_total = u_sum;
    }
    __syncwarp();
}

// Kernel 3: Warp-cooperative hand-private tok_ext [B, 39, 16] encoder (4 warps/CTA, STACK: 0).
// Emits:
//   - Seat[34] cols 0..15 & Match[38] cols 4..5 (clamped hero_yd via clamp_yaku_dist_to_shanten_v73)
//   - On 13-tile claim turns: single offered target tile delta=+1 into tok_ext[target_face, 7..14]
//   - On 14-tile discard turns: all held faces in parallel across 32 lanes into tok_ext[f, 7..14]
//     + tenpai discards into tok_ext[f, 0..2] & Match[38] cols 0..1.
template <bool kFromFast>
__global__ void __launch_bounds__(kV73HeavyThreads, 2) v73_tok_ext_priv_kernel(
    fast::DeviceBatch batch,
    const State* MAHCU_RESTRICT states,
    PacketV73Config cfg,
    PacketV73Views views,
    const ShantenOutV71* MAHCU_RESTRICT shanten_opt
) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int game = static_cast<int>(blockIdx.x) * kV73HeavyWarps + warp_in_blk;
    if (game >= cfg.games || views.out_tok_ext_bf16 == nullptr) {
        return;
    }

    __shared__ alignas(
        16
    ) unsigned char raw_smem[static_cast<std::size_t>(kV73HeavyWarps) * sizeof(V73PrivWarpScratch)];
    auto& ws = *reinterpret_cast<V73PrivWarpScratch*>(
        raw_smem + static_cast<std::size_t>(warp_in_blk) * sizeof(V73PrivWarpScratch)
    );

    if (lane == 0) {
        const bool pv = (views.tok_v72_pub_bf16 != nullptr) &&
            (views.tok_v72_pub_bf16
                 [static_cast<std::size_t>(game) * static_cast<std::size_t>(kTokenFloatsV72) +
                  static_cast<std::size_t>(38 * kTokenWidthV72 + 63)] != 0U);
        bool act_ok = !pv;
        if constexpr (kFromFast) {
            const u32 rp = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kRoundPack)];
            if (((rp >> 28U) & 3U) != 0U) {
                act_ok = false;
            }
            if (act_ok) {
                const u32 f0 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kFlags0)];
                const u32 f1 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kFlags1)];
                const u32 m0 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kEnvMask0)];
                const u32 m1 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kEnvMask1)];
                const u32 m2 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kEnvMask2)];
                const fast::ColdMeta& cm = batch.cold[game];
                const int act = static_cast<int>((f1 >> 8U) & 3U);
                const u32 hz =
                    batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandZ0 + act)];
                ws.actor = act;
                ws.dealer = static_cast<int>((f1 >> 10U) & 3U);
                ws.last_player = static_cast<int>((f1 >> 12U) & 7U) - 1;
                ws.target = static_cast<int>((f1 >> 21U) & 0x3FU) - 1;
                ws.kan_declared = static_cast<u8>((f1 >> 28U) & 1U);
                ws.round_idx = static_cast<int>(cm.round);
                ws.rlim = static_cast<int>(cm.round_limit);
                ws.actor_sw = static_cast<int>(cm.seat_wind[act]) & 3;
                ws.actor_mc = clamp_int(static_cast<int>((hz >> 24U) & 7U), 0, kMaxMelds);
                ws.actor_concealed = ((f0 >> static_cast<u32>(24 + act)) & 1U) != 0U ? 1U : 0U;
                ws.actor_riichi = ((f0 >> static_cast<u32>(act)) & 1U) != 0U ? 1U : 0U;
                const int nd = static_cast<int>(static_cast<i8>(rp & 0xFFU));
                const int ld = static_cast<int>(static_cast<i8>((rp >> 8U) & 0xFFU));
                ws.wall_rem = clamp_int(nd - ld + 1, 0, 70);
                ws.is_discard_node = (ws.target < 0 && ws.kan_declared == 0U) ? 1U : 0U;
                const bool disc_m = (m0 != 0U) || ((m1 & 0x1FU) != 0U) ||
                    ((m2 & (1U << static_cast<u32>(kActionTsumogiri - 64))) != 0U);
                ws.is_sh_discard_node = disc_m ? 1U : 0U;
                for (int p = 0; p < kPlayers; ++p) {
                    ws.sctx.scores_pts[p] = static_cast<std::int32_t>(cm.score[p]) * 100;
                    ws.sctx.init_wind[p] = static_cast<std::uint8_t>(cm.init_wind[p] & 3);
                }
                ws.sctx.honba = static_cast<int>(cm.honba);
                ws.sctx.kyotaku = static_cast<int>(cm.kyotaku);
            }
        } else {
            const State& st = states[game];
            if (st.terminated != 0 || st.truncated != 0) {
                act_ok = false;
            }
            if (act_ok) {
                const int act = clamp_int(static_cast<int>(st.current_player), 0, kPlayers - 1);
                ws.actor = act;
                ws.dealer = clamp_int(static_cast<int>(st.round.dealer), 0, kPlayers - 1);
                ws.last_player = static_cast<int>(st.round.last_player);
                ws.target = static_cast<int>(st.round.target);
                ws.kan_declared = st.round.kan_declared ? 1U : 0U;
                ws.round_idx = static_cast<int>(st.round.round);
                ws.rlim = static_cast<int>(st.round.round_limit);
                ws.actor_sw = static_cast<int>(st.round.seat_wind[act]) & 3;
                ws.actor_mc =
                    clamp_int(static_cast<int>(st.players.meld_counts[act]), 0, kMaxMelds);
                ws.actor_concealed = st.players.is_hand_concealed[act] ? 1U : 0U;
                ws.actor_riichi = st.players.riichi[act] ? 1U : 0U;
                ws.wall_rem = clamp_int(
                    static_cast<int>(st.round.next_deck_ix) -
                        static_cast<int>(st.round.last_deck_ix) + 1,
                    0,
                    70
                );
                ws.is_discard_node = (ws.target < 0 && ws.kan_declared == 0U) ? 1U : 0U;
                bool disc_m = (st.legal_action_mask[kActionTsumogiri] != 0U);
                for (int t = 0; t < kTileTypesWithRed && !disc_m; ++t) {
                    if (st.legal_action_mask[t] != 0U) {
                        disc_m = true;
                    }
                }
                ws.is_sh_discard_node = disc_m ? 1U : 0U;
                for (int p = 0; p < kPlayers; ++p) {
                    ws.sctx.scores_pts[p] = static_cast<std::int32_t>(st.round.score[p]) * 100;
                    ws.sctx.init_wind[p] = static_cast<std::uint8_t>(st.round.init_wind[p] & 3);
                }
                ws.sctx.honba = static_cast<int>(st.round.honba);
                ws.sctx.kyotaku = static_cast<int>(st.round.kyotaku);
            }
        }
        ws.active_nonpub = act_ok ? 1U : 0U;
    }
    __syncwarp();
    if (ws.active_nonpub == 0U) {
        return;
    }

    const int actor = ws.actor;
    if constexpr (kFromFast) {
        if (lane < kMaxMelds) {
            ws.cur_melds[lane] = batch.melds[fast::aosoa_idx(game, 16, actor * kMaxMelds + lane)];
        }
        const u32 hm = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandM0 + actor)];
        const u32 hp = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandP0 + actor)];
        const u32 hs = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandS0 + actor)];
        const u32 hz = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandZ0 + actor)];
        for (int f = lane; f < kTileTypes; f += 32) {
            const u32 word = (f < 9) ? hm : ((f < 18) ? hp : ((f < 27) ? hs : hz));
            const int sh_b = (f < 27) ? ((f % 9) * 3) : ((f - 27) * 3);
            ws.base_h37[f] = static_cast<i8>((word >> static_cast<u32>(sh_b)) & 7U);
        }
        __syncwarp();
        if (lane == 0) {
            const i8 rm = static_cast<i8>((hz >> 21U) & 1U);
            const i8 rp5 = static_cast<i8>((hz >> 22U) & 1U);
            const i8 rs = static_cast<i8>((hz >> 23U) & 1U);
            ws.base_h37[34] = rm;
            ws.base_h37[35] = rp5;
            ws.base_h37[36] = rs;
            if (rm != 0 && ws.base_h37[4] > 0) {
                ws.base_h37[4] = static_cast<i8>(ws.base_h37[4] - 1);
            }
            if (rp5 != 0 && ws.base_h37[13] > 0) {
                ws.base_h37[13] = static_cast<i8>(ws.base_h37[13] - 1);
            }
            if (rs != 0 && ws.base_h37[22] > 0) {
                ws.base_h37[22] = static_cast<i8>(ws.base_h37[22] - 1);
            }
        }
    } else {
        const State& st = states[game];
        if (lane < kMaxMelds) {
            ws.cur_melds[lane] = st.players.melds[actor][lane];
        }
        for (int f = lane; f < kTileTypesWithRed; f += 32) {
            ws.base_h37[f] = st.players.hand_with_red[actor][f];
        }
    }
    __syncwarp();

    load_hero_seen_and_dora_warp<kFromFast>(
        batch,
        states,
        game,
        actor,
        ws.base_h37,
        ws.u.seen_u32,
        ws.live_or_unseen,
        ws.omote_dora,
        ws.unseen_total,
        ws.own_disc_mask_actor,
        ws.n_opp_threat,
        lane
    );

    if (shanten_opt == nullptr) {
        compute_shanten_v73_warp(
            cfg.tables,
            ws.base_h37,
            ws.live_or_unseen,
            ws.own_disc_mask_actor,
            ws.actor_mc,
            ws.is_sh_discard_node != 0U,
            ws.u.sh_tmp,
            ws.sh,
            lane
        );
    }
    const ShantenOutV71& sh_ref = (shanten_opt != nullptr) ? shanten_opt[game] : ws.sh;

    const int round_wind = (ws.round_idx / 4) & 3;
    const bool actor_conc = (ws.actor_concealed != 0U);
    const bool actor_rii = (ws.actor_riichi != 0U);
    const bool is_disc = (ws.is_discard_node != 0U);
    u16* const dst = views.out_tok_ext_bf16 +
        static_cast<std::size_t>(game) * static_cast<std::size_t>(kV73TokExtFloats);

    if (lane == 0) {
        const int next_draw_seat = (ws.target >= 0 && ws.last_player >= 0)
            ? ((ws.last_player + 1) & 3)
            : ((actor + 1) & 3);
        ws.hero_draws_left = (ws.wall_rem + 3 - ((actor - next_draw_seat) & 3)) / 4;
        ws.sctx.actor = actor;
        ws.sctx.dealer = ws.dealer;
        ws.sctx.round_num = ws.round_idx;
        ws.sctx.live_wall = ws.wall_rem;
        ws.sctx.unseen_total = ws.unseen_total;
        ws.sctx.cert_rules =
            agari_cert_rules_from_rule_config(cfg.rules, ws.rlim, kTargetScore * 100);

        const auto ms_h = v73_detail::summarize_melds_v73(
            ws.cur_melds,
            ws.actor_mc,
            round_wind,
            ws.actor_sw,
            ws.omote_dora,
            cfg.rules.use_red_fives
        );
        const int hd =
            v73_detail::count_hand_omote_dora(ws.base_h37, ws.omote_dora) + ms_h.meld_omote_dora;
        const int ha =
            v73_detail::count_hand_aka(ws.base_h37, cfg.rules.use_red_fives) + ms_h.meld_aka;
        ws.hero_dora = hd;
        ws.hero_aka = ha;

        YakuDist16V73 hero_yd = compute_yaku_dist16_v73(
            ws.base_h37,
            ws.cur_melds,
            ws.actor_mc,
            actor_conc,
            ws.live_or_unseen,
            round_wind,
            ws.actor_sw
        );
        if (cfg.tables.valid()) {
            const int bsh =
                is_disc ? static_cast<int>(sh_ref.min_d_sh) : static_cast<int>(sh_ref.full_sh);
            clamp_yaku_dist_to_shanten_v73(
                hero_yd,
                cfg.tables,
                ws.base_h37,
                ws.cur_melds,
                ws.actor_mc,
                bsh > 0 ? bsh : 0
            );
        }
        u16* const r34 = dst + 34 * kV73TokExtCols;
        r34[0] = f2bf(d6_norm(hero_yd.yakuhai));
        r34[1] = f2bf(d6_norm(hero_yd.tanyao));
        r34[2] = f2bf(d6_norm(hero_yd.pinfu));
        r34[3] = f2bf(d6_norm(hero_yd.iipeikou));
        r34[4] = f2bf(d6_norm(hero_yd.toitoi));
        r34[5] = f2bf(d6_norm(hero_yd.sanankou));
        r34[6] = f2bf(d6_norm(hero_yd.sanshoku));
        r34[7] = f2bf(d6_norm(hero_yd.ittsu));
        r34[8] = f2bf(d6_norm(hero_yd.chanta));
        r34[9] = f2bf(d6_norm(hero_yd.junchan));
        r34[10] = f2bf(d6_norm(hero_yd.honroutou));
        r34[11] = f2bf(d6_norm(hero_yd.honitsu));
        r34[12] = f2bf(d6_norm(hero_yd.chinitsu));
        r34[13] = f2bf(d6_norm(hero_yd.chiitoi));
        r34[14] = f2bf(d6_norm(hero_yd.shousangen));
        r34[15] = f2bf(d6_norm(hero_yd.kokushi_yakuman));

        u16* const r38 = dst + 38 * kV73TokExtCols;
        r38[4] = f2bf(clampf_v73(static_cast<float>(hd + ha) * 0.125F, 0.0F, 2.0F));
        r38[5] = f2bf(open_yaku_readiness_v73(hero_yd));
    }
    __syncwarp();

    if (!is_disc) {
        // 13-tile claim turn: single offered target tile delta=+1 into tok_ext[target_face, 7..14].
        if (lane == 0 && ws.target >= 0 && ws.target < kTileTypesWithRed) {
            const int tgt = ws.target;
            const int tf = to_tile_type(tgt);
            i8* const lh = ws.u.lane.h37[0];
            for (int t = 0; t < kTileTypesWithRed; ++t) {
                lh[t] = ws.base_h37[t];
            }
            if (stage2b_detail::h37_face_cnt(lh, tf) < 4) {
                lh[tgt] = static_cast<i8>(lh[tgt] + 1);
                YakuDist16V73 yd_t = compute_yaku_dist16_v73(
                    lh,
                    ws.cur_melds,
                    ws.actor_mc,
                    actor_conc,
                    ws.live_or_unseen,
                    round_wind,
                    ws.actor_sw
                );
                if (cfg.tables.valid()) {
                    clamp_yaku_dist_to_shanten_v73(
                        yd_t,
                        cfg.tables,
                        lh,
                        ws.cur_melds,
                        ws.actor_mc,
                        -1
                    );
                }
                const int d_hon =
                    min_i32_dev(static_cast<int>(yd_t.honitsu), static_cast<int>(yd_t.chinitsu));
                const int d_ss =
                    min_i32_dev(static_cast<int>(yd_t.sanshoku), static_cast<int>(yd_t.ittsu));
                const int d_ch = min_i32_dev(
                    static_cast<int>(yd_t.chanta),
                    min_i32_dev(static_cast<int>(yd_t.junchan), static_cast<int>(yd_t.honroutou))
                );
                const int d_pf =
                    min_i32_dev(static_cast<int>(yd_t.pinfu), static_cast<int>(yd_t.iipeikou));
                const int post_dora_t = ws.hero_dora + static_cast<int>(ws.omote_dora[tf]);
                const int post_aka_t =
                    ws.hero_aka + ((cfg.rules.use_red_fives && is_red_tile(tgt)) ? 1 : 0);
                const int est_h_t =
                    post_dora_t + post_aka_t + best_likely_yaku_han_v73(yd_t, actor_conc);
                u16* const rt = dst + tf * kV73TokExtCols;
                rt[7] = f2bf(d4_norm(static_cast<int>(yd_t.tanyao)));
                rt[8] = f2bf(d4_norm(d_hon));
                rt[9] = f2bf(d4_norm(static_cast<int>(yd_t.toitoi)));
                rt[10] = f2bf(d4_norm(d_ss));
                rt[11] = f2bf(d4_norm(d_ch));
                rt[12] = f2bf(actor_conc ? d4_norm(d_pf) : 0.0F);
                rt[13] = f2bf(open_yaku_readiness_v73(yd_t));
                rt[14] = f2bf(clampf_v73(static_cast<float>(est_h_t) * 0.125F, 0.0F, 1.5F));
            }
        }
        return;
    }

    // 14-tile discard turn: evaluate all held faces in parallel across 32 lanes.
    bool lane_has_ev = false;
    float lane_best_ev = -2.0F;
    float lane_min_ev = 2.0F;
    i8* const lh = ws.u.lane.h37[lane];
    for (int f = lane; f < kTileTypes; f += 32) {
        if (stage2b_detail::h37_face_cnt(ws.base_h37, f) <= 0) {
            continue;
        }
        const int rm_idx = (is_five_type(f) && ws.base_h37[f] <= 0) ? to_red(f) : f;
        if (ws.base_h37[rm_idx] <= 0) {
            continue;
        }
        for (int t = 0; t < kTileTypesWithRed; ++t) {
            lh[t] = ws.base_h37[t];
        }
        lh[rm_idx] = static_cast<i8>(lh[rm_idx] - 1);

        YakuDist16V73 yd = compute_yaku_dist16_v73(
            lh,
            ws.cur_melds,
            ws.actor_mc,
            actor_conc,
            ws.live_or_unseen,
            round_wind,
            ws.actor_sw
        );
        if (cfg.tables.valid()) {
            const int post_sh_f = static_cast<int>(sh_ref.d_min[f]);
            clamp_yaku_dist_to_shanten_v73(
                yd,
                cfg.tables,
                lh,
                ws.cur_melds,
                ws.actor_mc,
                post_sh_f > 0 ? post_sh_f : 0
            );
        }
        const int d_hon = min_i32_dev(static_cast<int>(yd.honitsu), static_cast<int>(yd.chinitsu));
        const int d_ss = min_i32_dev(static_cast<int>(yd.sanshoku), static_cast<int>(yd.ittsu));
        const int d_ch = min_i32_dev(
            static_cast<int>(yd.chanta),
            min_i32_dev(static_cast<int>(yd.junchan), static_cast<int>(yd.honroutou))
        );
        const int d_pf = min_i32_dev(static_cast<int>(yd.pinfu), static_cast<int>(yd.iipeikou));
        const int post_dora_f = max_i32_dev(0, ws.hero_dora - static_cast<int>(ws.omote_dora[f]));
        const int post_aka_f = max_i32_dev(
            0,
            ws.hero_aka - ((cfg.rules.use_red_fives && is_red_tile(rm_idx)) ? 1 : 0)
        );
        const int est_h_f = post_dora_f + post_aka_f + best_likely_yaku_han_v73(yd, actor_conc);

        u16* const rf = dst + f * kV73TokExtCols;
        rf[7] = f2bf(d4_norm(static_cast<int>(yd.tanyao)));
        rf[8] = f2bf(d4_norm(d_hon));
        rf[9] = f2bf(d4_norm(static_cast<int>(yd.toitoi)));
        rf[10] = f2bf(d4_norm(d_ss));
        rf[11] = f2bf(d4_norm(d_ch));
        rf[12] = f2bf(actor_conc ? d4_norm(d_pf) : 0.0F);
        rf[13] = f2bf(open_yaku_readiness_v73(yd));
        rf[14] = f2bf(clampf_v73(static_cast<float>(est_h_f) * 0.125F, 0.0F, 1.5F));

        if (actor_conc && !actor_rii && cfg.tables.valid() &&
            ((sh_ref.riichi_tenpai_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
            const u64 wm = v72_detail::v72_wait_mask_13(cfg.tables, lh, ws.actor_mc);
            const bool fur_d =
                (((sh_ref.disc_tenpai_furiten_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL);
            const DamaRiichiEvV73Out ev = compute_v73_dama_riichi_ev(
                cfg.tables,
                lh,
                ws.cur_melds,
                ws.actor_mc,
                true,
                wm,
                ws.live_or_unseen,
                round_wind,
                ws.actor_sw,
                ws.omote_dora,
                cfg.rules.use_red_fives,
                cfg.rules.enable_single_double_yakuman,
                ws.sctx,
                ws.hero_draws_left,
                fur_d,
                ws.n_opp_threat
            );
            rf[0] = f2bf(ev.delta_ev_rii_minus_dama);
            rf[1] = f2bf(ev.p_win_d);
            rf[2] = f2bf(ev.p_win_r);
            if (!lane_has_ev || ev.delta_ev_rii_minus_dama > lane_best_ev) {
                lane_best_ev = ev.delta_ev_rii_minus_dama;
            }
            if (!lane_has_ev || ev.delta_ev_rii_minus_dama < lane_min_ev) {
                lane_min_ev = ev.delta_ev_rii_minus_dama;
            }
            lane_has_ev = true;
        }
    }

    const u32 any_ev_mask = __ballot_sync(kFullWarpMask, lane_has_ev);
    if (any_ev_mask != 0U) {
        float b_ev = lane_has_ev ? lane_best_ev : -2.0F;
        float m_ev = lane_has_ev ? lane_min_ev : 2.0F;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            b_ev = fmaxf(b_ev, __shfl_xor_sync(kFullWarpMask, b_ev, off));
            m_ev = fminf(m_ev, __shfl_xor_sync(kFullWarpMask, m_ev, off));
        }
        if (lane == 0) {
            u16* const r38 = dst + 38 * kV73TokExtCols;
            r38[0] = f2bf(b_ev);
            r38[1] = f2bf((m_ev < -0.02F) ? 1.0F : 0.0F);
        }
    }
}

struct DangerFallbackTmpV73 {
    u64 passed_mask[3];
    u64 own_disc[kPlayers];
    u64 post_rii[kPlayers];
    u64 genbutsu[3];
    u8 r_idx[kPlayers];
    u8 open_mc[kPlayers];
    u8 riichi[kPlayers];
    u8 dc[kPlayers];
};

struct TenpaiResV73 {
    float dama_yaku_live_frac;
    float dama_han_live_avg;
    float riichi_han_live_avg;
    float dama_exp_win_pts;
    float riichi_exp_win_pts;
    float dama_ron_rank_gain;
    float riichi_ron_rank_gain;
    float delta_ev_rii_minus_dama;
    u16 live_waits_total;
    u8 n_waits;
    u8 is_fur;
};

union EvSlotV73 {
    u32 wait_yv[14];
    TenpaiResV73 res;
};

struct ClaimUkeTmpV73 {
    u32 s_plus[36];
    int dc[4];
    stage2b_detail::Stage2BShDp32 dd[4];
    stage2b_detail::Stage2BShDp32 dd01;
    stage2b_detail::Stage2BShDp32 dd23;
    stage2b_detail::Stage2BShDp32 dm_no[4];
};

struct WorkScratchV73 {
    i8 h37[16][40];

    union {
        EvSlotV73 ev_slot[16];
        ClaimUkeTmpV73 uke;
    } sub;

    float nt_yr[36];
    u8 nt_ly[36];
    u8 tp_rm_to_slot[40];
};

struct ClaimWorkV73 {
    u64 min_sh_mask;
    u64 forbid;
    stage2b_detail::Stage2BShDp32 bd[4];
    stage2b_detail::Stage2BShDp32 bd01;
    stage2b_detail::Stage2BShDp32 bd23;
    stage2b_detail::Stage2BShDp32 bm_no[4];
    stage2b_detail::Stage2BShDp32 bdt[4];
    stage2b_detail::Stage2BShDp32 bdt_other[4];
    int bc[4];
    int bt[4];
    int base_d_tan;
    int post_sh;
    int post_uk;
    int meld_omote_dora;
    int meld_aka;
    int act_id;
    int row_k;
    u16 d_uk[36];
    u16 claim_melds[kMaxMelds];
    i8 slot_h37[40];
    i8 rm1;
    i8 cnt1;
    i8 rm2;
    i8 cnt2;
    u8 suit_mask;
    u8 has_honor;
    u8 post_mc;
    u8 post_conc;
    u8 needs_discard;
    u8 is_red_call;
    u8 valid;
    i8 kan_disc_danger_face;
};

template <bool kHasPrecomputed>
struct V73CandShHolder {
    ShantenOutV71 sh;
};

template <>
struct V73CandShHolder<true> {
    u32 unused_pad;
};

template <bool kHasPrecomputed>
struct alignas(16) V73CandWarpScratch {
    union {
        WorkScratchV73 work;
        ShTmpV73 sh_tmp;
        u32 seen_u32[kTileTypes];
        DangerFallbackTmpV73 danger_tmp;
        int hero_full[kTileTypes];
    } u;

    ClaimWorkV73 cl;
    V73CandShHolder<kHasPrecomputed> sh_holder;
    DamaScoreCtxV72 sctx;
    int live_or_unseen[kTileTypes];
    float max_danger_1meld[kTileTypes];
    float best_claim_exp_by_d[kTileTypes];
    u64 own_disc_mask_actor;
    u64 riichi_tenpai_mask;
    std::size_t base_row;
    i8 base_h37[40];
    i8 omote_dora[36];
    u16 cur_melds[kMaxMelds];
    u8 claim_rows[32];
    std::uint32_t iw_pack;
    int n_rows;
    int actor;
    int dealer;
    int round_idx;
    int rlim;
    int round_wind;
    int actor_sw;
    int actor_mc;
    int target;
    int last_player;
    int last_draw;
    int wall_rem;
    int nd;
    int total_melds;
    int fan_raw;
    int fu_raw;
    int unseen_total;
    int n_opp_threat;
    int pre_rank;
    int base_sh;
    int base_uk;
    int base_dora;
    int base_aka;
    int hero_draws_left;
    float ry_tp_2v2;
    float ry_nt_2v2;
    float ow_han_norm;
    float ow_pts_norm;
    float ow_rev_tier;
    float best_claim_exp;
    float best_claim_han;
    float best_claim_da;
    u8 actor_concealed;
    u8 actor_riichi;
    u8 perm_pass_fur;
    u8 riichi_legal;
    u8 can_ron;
    u8 can_tsumo;
    u8 actor_ippatsu;
    u8 actor_double_riichi;
    u8 after_kan;
    u8 kan_declared;
    u8 is_haitei;
    u8 is_discard_node;
    u8 is_sh_discard_node;
    u8 active_nonpub;
    u8 can_rii_eventually;
    u8 any_claim;
};

static_assert(
    sizeof(V73CandWarpScratch<true>) % 16U == 0U,
    "V73CandWarpScratch<true> 16B alignment"
);
static_assert(
    sizeof(V73CandWarpScratch<false>) % 16U == 0U,
    "V73CandWarpScratch<false> 16B alignment"
);
static_assert(
    static_cast<std::size_t>(kV73HeavyWarps) * sizeof(V73CandWarpScratch<true>) <= 12U * 1024U,
    "V73CandWarpScratch<true> must fit 4 CTAs/SM inside 48 KiB SMEM"
);
static_assert(
    static_cast<std::size_t>(kV73HeavyWarps) * sizeof(V73CandWarpScratch<false>) <= 16U * 1024U,
    "V73CandWarpScratch<false> SMEM budget"
);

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

// 2-pass bit-exact equivalent of compute_v73_dama_riichi_ev:
//   Pass A evaluates yaku_evaluate into slot.wait_yv[0..n_eval-1] with zero scoring accumulators
//   live (keeps peak regs ~82 vs ~120+, guaranteeing STACK: 0 under 128-reg launch bounds).
//   Pass B scores slot.wait_yv[0..n_eval-1] with zero yaku_evaluate live and overwrites slot.res.
template <typename ScratchT>
__device__ __forceinline__ void eval_tenpai_slot_v73(
    const PacketV73Config& cfg,
    const ScratchT& ws,
    const i8* lh,
    const u16* melds,
    int mc,
    bool is_concealed,
    u64 wait_mask_34,
    bool is_fur,
    EvSlotV73& slot
) noexcept {
    u64 rem = wait_mask_34 & ((1ULL << 34U) - 1ULL);
    const u8 n_waits = static_cast<u8>(__popcll(static_cast<unsigned long long>(rem)));
    int live_waits_total = 0;
    int n_eval = 0;

    // Pass A: yaku_evaluate only (zero scoring registers live across yaku_evaluate).
#pragma unroll 1
    while (rem != 0ULL) {
        const int w = __ffsll(static_cast<long long>(rem)) - 1;
        rem &= (rem - 1ULL);
        const int raw_lw_i = clamp_int(ws.live_or_unseen[w], 0, 4);
        live_waits_total += raw_lw_i;
        if (raw_lw_i <= 0) {
            continue;
        }
        const YakuValue yv = yaku_evaluate(
            cfg.tables,
            lh,
            melds,
            mc,
            w,
            false,
            true,
            ws.round_wind,
            ws.actor_sw,
            ws.omote_dora,
            cfg.rules.use_red_fives,
            nullptr,
            cfg.rules.enable_single_double_yakuman
        );
        if (n_eval < 14) {
            const u32 fu_u = static_cast<u32>(clamp_int(yv.fu, 0, 255));
            const u32 fan_u = static_cast<u32>(clamp_int(yv.fan, 0, 255));
            const u32 hy_u = yv.has_yaku ? (1U << 16U) : 0U;
            const u32 lw_u = static_cast<u32>(raw_lw_i & 7) << 17U;
            slot.wait_yv[n_eval] = fu_u | (fan_u << 8U) | hy_u | lw_u;
            ++n_eval;
        }
    }

    // Pass B: score buffered wait results (yaku_evaluate is completely dead here).
    TenpaiResV73 out{};
    out.live_waits_total = static_cast<u16>(live_waits_total);
    out.n_waits = n_waits;
    out.is_fur = is_fur ? 1U : 0U;

    if (n_eval > 0) {
        const DamaScoreCtxV72& sctx = ws.sctx;
        const int hero = sctx.actor & 3;
        const int dlr = sctx.dealer & 3;
        const bool hero_is_dlr = (hero == dlr);
        const std::uint32_t iw_pack = ws.iw_pack;
        const std::int32_t b0 = sctx.scores_pts[0];
        const std::int32_t b1 = sctx.scores_pts[1];
        const std::int32_t b2 = sctx.scores_pts[2];
        const std::int32_t b3 = sctx.scores_pts[3];
        const int pre_rank = ws.pre_rank;
        const std::int32_t kyo_pts = static_cast<std::int32_t>(sctx.kyotaku) * 1000;
        const std::int32_t honba_ron = static_cast<std::int32_t>(sctx.honba) * 300;
        const std::int32_t honba_tsumo = static_cast<std::int32_t>(sctx.honba) * 100;
        const std::int32_t r0 = b0 - ((hero == 0) ? 1000 : 0);
        const std::int32_t r1 = b1 - ((hero == 1) ? 1000 : 0);
        const std::int32_t r2 = b2 - ((hero == 2) ? 1000 : 0);
        const std::int32_t r3 = b3 - ((hero == 3) ? 1000 : 0);
        const std::int32_t r_kyo_pts = kyo_pts + 1000;
        const int rank_after_dep =
            is_concealed ? agari_compute_rank(r0, r1, r2, r3, iw_pack, hero) : pre_rank;
        const bool kiriage = sctx.cert_rules.kiriage_mangan;

        auto u_win = [](float g_rk, float pts) noexcept -> float {
            const float p_norm =
                v72_clamp_f32(stage2b_detail::fmul_rn(pts, 1.0F / 16000.0F), 0.0F, 2.0F);
            return stage2b_detail::fadd_rn(
                stage2b_detail::fmul_rn(0.65F, g_rk),
                stage2b_detail::fmul_rn(0.35F, p_norm)
            );
        };

        float sum_lw_all = 0.0F;
        float sum_lw_yaku = 0.0F;
        float sum_dama_han_w = 0.0F;
        float sum_riichi_han_w = 0.0F;
        float sum_dama_ron_pts = 0.0F;
        float sum_rii_ron_pts = 0.0F;
        float sum_d_ron_rk = 0.0F;
        float sum_r_ron_rk = 0.0F;
        float sum_u_tsumo_d = 0.0F;
        float sum_u_ron_d = 0.0F;
        float sum_u_tsumo_r = 0.0F;
        float sum_u_ron_r = 0.0F;

#pragma unroll 1
        for (int wi = 0; wi < n_eval; ++wi) {
            const u32 packed = slot.wait_yv[wi];
            const int fu = static_cast<int>(packed & 0xFFU);
            const int fan = static_cast<int>((packed >> 8U) & 0xFFU);
            const bool has_yaku = ((packed >> 16U) & 1U) != 0U;
            const float lw = static_cast<float>((packed >> 17U) & 7U);
            const bool is_yk = has_yaku && (fu == 0);
            const int safe_fu = is_yk ? 0 : ((fu >= 20) ? fu : 20);
            sum_lw_all = stage2b_detail::fadd_rn(sum_lw_all, lw);

            if (has_yaku) {
                const float d_han = is_yk ? 13.0F : static_cast<float>(fan);
                sum_lw_yaku = stage2b_detail::fadd_rn(sum_lw_yaku, lw);
                sum_dama_han_w =
                    stage2b_detail::fadd_rn(sum_dama_han_w, stage2b_detail::fmul_rn(lw, d_han));

                const int dr_bp = is_yk ? (8000 * fan) : yaku_score(fan, safe_fu, kiriage);
                const float dr_rk = stage2b_detail::ron_avg_rank_gain(
                    b0,
                    b1,
                    b2,
                    b3,
                    iw_pack,
                    hero,
                    hero_is_dlr,
                    pre_rank,
                    dr_bp,
                    honba_ron,
                    kyo_pts
                );
                const float dr_pts = static_cast<float>(
                    v73_detail::win_pts_from_bp(dr_bp, hero_is_dlr, sctx.honba, sctx.kyotaku)
                );
                sum_dama_ron_pts =
                    stage2b_detail::fadd_rn(sum_dama_ron_pts, stage2b_detail::fmul_rn(lw, dr_pts));
                sum_d_ron_rk =
                    stage2b_detail::fadd_rn(sum_d_ron_rk, stage2b_detail::fmul_rn(lw, dr_rk));
                if (is_concealed) {
                    sum_u_ron_d = stage2b_detail::fadd_rn(
                        sum_u_ron_d,
                        stage2b_detail::fmul_rn(lw, u_win(dr_rk, dr_pts))
                    );
                }
            }

            if (is_concealed) {
                const int dt_han = is_yk ? fan : (fan + 1);
                const int dt_fu = is_yk ? 0 : ((fu == 30) ? 20 : safe_fu);
                const int dt_bp = is_yk ? (8000 * dt_han) : yaku_score(dt_han, dt_fu, kiriage);
                float dt_rk = 0.0F;
                bool d_e = false;
                bool d_4 = false;
                stage2b_detail::tsumo_eval(
                    b0,
                    b1,
                    b2,
                    b3,
                    iw_pack,
                    hero,
                    dlr,
                    sctx.round_num,
                    pre_rank,
                    dt_bp,
                    honba_tsumo,
                    kyo_pts,
                    sctx.cert_rules,
                    dt_rk,
                    d_e,
                    d_4
                );
                const float dt_pts = static_cast<float>(
                    v73_detail::tsumo_pts_from_bp(dt_bp, hero_is_dlr, sctx.honba, sctx.kyotaku)
                );
                sum_u_tsumo_d = stage2b_detail::fadd_rn(
                    sum_u_tsumo_d,
                    stage2b_detail::fmul_rn(lw, u_win(dt_rk, dt_pts))
                );

                const int rr_han = is_yk ? fan : (fan + 1);
                const float r_han_f = is_yk ? 13.0F : static_cast<float>(rr_han);
                sum_riichi_han_w =
                    stage2b_detail::fadd_rn(sum_riichi_han_w, stage2b_detail::fmul_rn(lw, r_han_f));

                const int rr_bp = is_yk ? (8000 * rr_han) : yaku_score(rr_han, safe_fu, kiriage);
                const float rr_rk = stage2b_detail::ron_avg_rank_gain(
                    r0,
                    r1,
                    r2,
                    r3,
                    iw_pack,
                    hero,
                    hero_is_dlr,
                    pre_rank,
                    rr_bp,
                    honba_ron,
                    r_kyo_pts
                );
                const float rr_pts = static_cast<float>(
                    v73_detail::win_pts_from_bp(rr_bp, hero_is_dlr, sctx.honba, sctx.kyotaku)
                );
                sum_rii_ron_pts =
                    stage2b_detail::fadd_rn(sum_rii_ron_pts, stage2b_detail::fmul_rn(lw, rr_pts));
                sum_r_ron_rk =
                    stage2b_detail::fadd_rn(sum_r_ron_rk, stage2b_detail::fmul_rn(lw, rr_rk));
                sum_u_ron_r = stage2b_detail::fadd_rn(
                    sum_u_ron_r,
                    stage2b_detail::fmul_rn(lw, u_win(rr_rk, rr_pts))
                );

                const int rt_han = is_yk ? fan : (fan + 2);
                const int rt_fu = is_yk ? 0 : ((fu == 30) ? 20 : safe_fu);
                const int rt_bp = is_yk ? (8000 * rt_han) : yaku_score(rt_han, rt_fu, kiriage);
                float rt_rk = 0.0F;
                bool r_e = false;
                bool r_4 = false;
                stage2b_detail::tsumo_eval(
                    r0,
                    r1,
                    r2,
                    r3,
                    iw_pack,
                    hero,
                    dlr,
                    sctx.round_num,
                    pre_rank,
                    rt_bp,
                    honba_tsumo,
                    r_kyo_pts,
                    sctx.cert_rules,
                    rt_rk,
                    r_e,
                    r_4
                );
                const float rt_pts = static_cast<float>(
                    v73_detail::tsumo_pts_from_bp(rt_bp, hero_is_dlr, sctx.honba, sctx.kyotaku)
                );
                sum_u_tsumo_r = stage2b_detail::fadd_rn(
                    sum_u_tsumo_r,
                    stage2b_detail::fmul_rn(lw, u_win(rt_rk, rt_pts))
                );
            }
        }

        if (sum_lw_all > 0.0F) {
            out.dama_yaku_live_frac =
                v72_clamp_f32(stage2b_detail::fdiv_rn(sum_lw_yaku, sum_lw_all), 0.0F, 1.0F);
            if (sum_lw_yaku > 0.0F) {
                out.dama_han_live_avg = v72_clamp_f32(
                    stage2b_detail::fmul_rn(
                        stage2b_detail::fdiv_rn(sum_dama_han_w, sum_lw_yaku),
                        0.125F
                    ),
                    0.0F,
                    1.5F
                );
            }
            out.dama_exp_win_pts = stage2b_detail::fdiv_rn(sum_dama_ron_pts, sum_lw_all);
            out.dama_ron_rank_gain =
                v72_clamp_f32(stage2b_detail::fdiv_rn(sum_d_ron_rk, sum_lw_all), -1.0F, 1.0F);

            if (is_concealed) {
                out.riichi_han_live_avg = v72_clamp_f32(
                    stage2b_detail::fmul_rn(
                        stage2b_detail::fdiv_rn(sum_riichi_han_w, sum_lw_all),
                        0.125F
                    ),
                    0.0F,
                    1.5F
                );
                out.riichi_exp_win_pts = stage2b_detail::fdiv_rn(sum_rii_ron_pts, sum_lw_all);
                out.riichi_ron_rank_gain =
                    v72_clamp_f32(stage2b_detail::fdiv_rn(sum_r_ron_rk, sum_lw_all), -1.0F, 1.0F);

                const int u_tot = sctx.unseen_total > 1 ? sctx.unseen_total : 1;
                const int dh = ws.hero_draws_left > 1 ? ws.hero_draws_left : 1;
                const float p1 = v72_clamp_f32(
                    stage2b_detail::fdiv_rn(
                        static_cast<float>(live_waits_total),
                        static_cast<float>(u_tot)
                    ),
                    0.0F,
                    1.0F
                );
                const float p_tsumo =
                    v72_clamp_f32(1.0F - v73_detail::pow_f32_int(1.0F - p1, dh), 0.0F, 1.0F);
                const float p_ron_d = is_fur
                    ? 0.0F
                    : v72_clamp_f32(
                          (1.0F - p_tsumo) * out.dama_yaku_live_frac *
                              (1.0F - v73_detail::pow_f32_int(1.0F - 0.45F * p1, 3 * dh)),
                          0.0F,
                          1.0F
                      );
                const float p_ron_r = is_fur
                    ? 0.0F
                    : v72_clamp_f32(
                          (1.0F - p_tsumo) *
                              (1.0F - v73_detail::pow_f32_int(1.0F - 0.20F * p1, 3 * dh)),
                          0.0F,
                          1.0F
                      );
                const float p_win_r = v72_clamp_f32(p_tsumo + p_ron_r, 0.0F, 1.0F);
                const float u_ts_d = stage2b_detail::fdiv_rn(sum_u_tsumo_d, sum_lw_all);
                const float u_rn_d =
                    (sum_lw_yaku > 0.0F) ? stage2b_detail::fdiv_rn(sum_u_ron_d, sum_lw_yaku) : 0.0F;
                const float ev_dama = p_tsumo * u_ts_d + p_ron_d * u_rn_d;
                const float u_ts_r = stage2b_detail::fdiv_rn(sum_u_tsumo_r, sum_lw_all);
                const float u_rn_r = stage2b_detail::fdiv_rn(sum_u_ron_r, sum_lw_all);
                const float stick_rk_pen =
                    stage2b_detail::fdiv_rn(static_cast<float>(rank_after_dep - pre_rank), 3.0F);
                const float c_stick = 0.65F * stick_rk_pen + 0.35F * (1000.0F / 16000.0F) +
                    ((pre_rank == 0 && sctx.round_num >= 6) ? 0.08F : 0.0F);
                const float c_lock = 0.12F * static_cast<float>(ws.n_opp_threat > 0 ? 1 : 0) *
                    (0.5F + ((pre_rank <= 1) ? 0.5F : 0.0F));
                const float ev_rii =
                    p_tsumo * u_ts_r + p_ron_r * u_rn_r - (1.0F - p_win_r) * (c_stick + c_lock);
                out.delta_ev_rii_minus_dama = v72_clamp_f32(ev_rii - ev_dama, -1.0F, 1.0F);
            }
        }
    }
    slot.res = out;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
constexpr int kV73CandMinBlocks = 2;  // CUDA 13.5 sm_120a avoids 24-40B stack spill -> STACK: 0
#else
constexpr int kV73CandMinBlocks = 4;  // sm_90a GH200 keeps 125 regs, 4 CTAs/SM (unchanged)
#endif

// Fallback max_danger_1meld[0..33] computation when out_tok_ext_bf16 == nullptr.
template <bool kFromFast>
__device__ __forceinline__ void compute_max_danger_fallback_warp(
    const fast::DeviceBatch& batch,
    const State* states,
    int game,
    int actor,
    int target,
    int last_player,
    u8 kan_declared,
    const int* live_or_unseen,
    DangerFallbackTmpV73& dt,
    float* out_max_danger,
    int lane
) noexcept {
    if (lane < 3) {
        dt.passed_mask[lane] = 0ULL;
        dt.genbutsu[lane] = 0ULL;
    }
    if (lane < kPlayers) {
        dt.own_disc[lane] = 0ULL;
        dt.post_rii[lane] = 0ULL;
        dt.open_mc[lane] = 0U;
        if constexpr (kFromFast) {
            const u32 f0 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kFlags0)];
            const u32 dm = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kDiscAndMeta)];
            const u32 hz = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandZ0 + lane)];
            dt.riichi[lane] = static_cast<u8>((f0 >> static_cast<u32>(lane)) & 1U);
            dt.dc[lane] = static_cast<u8>((dm >> static_cast<u32>(lane * 5)) & 31U);
            const int mcp = static_cast<int>((hz >> 24U) & 7U);
            int omc = 0;
            for (int m = 0; m < mcp && m < kMaxMelds; ++m) {
                const u16 mw = batch.melds[fast::aosoa_idx(game, 16, lane * kMaxMelds + m)];
                if (!meld_is_empty(mw) && !meld_is_closed_kan(mw)) {
                    ++omc;
                }
            }
            dt.open_mc[lane] = static_cast<u8>(omc);
            u64 om = 0ULL;
            for (int s = 0; s < static_cast<int>(dt.dc[lane]) && s < kMaxRiverTiles; ++s) {
                const u16 rv = batch.river[fast::aosoa_idx(game, 96, lane * kMaxRiverTiles + s)];
                const int t = river_tile(rv);
                if (t >= 0) {
                    om |= 1ULL << static_cast<u32>(to_tile_type(t));
                }
            }
            dt.own_disc[lane] = om;
        } else {
            const State& st = states[game];
            dt.riichi[lane] = st.players.riichi[lane] ? 1U : 0U;
            dt.dc[lane] = static_cast<u8>(st.players.discard_counts[lane]);
            const int mcp = static_cast<int>(st.players.meld_counts[lane]);
            int omc = 0;
            for (int m = 0; m < mcp && m < kMaxMelds; ++m) {
                const u16 mw = st.players.melds[lane][m];
                if (!meld_is_empty(mw) && !meld_is_closed_kan(mw)) {
                    ++omc;
                }
            }
            dt.open_mc[lane] = static_cast<u8>(omc);
            u64 om = 0ULL;
            for (int s = 0; s < static_cast<int>(dt.dc[lane]) && s < kMaxRiverTiles; ++s) {
                const u16 rv = st.players.river[lane][s];
                const int t = river_tile(rv);
                if (t >= 0) {
                    om |= 1ULL << static_cast<u32>(to_tile_type(t));
                }
            }
            dt.own_disc[lane] = om;
        }
        dt.r_idx[lane] = dt.dc[lane];
    }
    __syncwarp();

    if (lane == 0) {
        int rstep = 0;
        if constexpr (kFromFast) {
            const u32 rp = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kRoundPack)];
            rstep = clamp_int(static_cast<int>((rp >> 16U) & 0xFFU), 0, kActionHistoryLength);
        } else {
            rstep =
                clamp_int(static_cast<int>(states[game].round.round_step), 0, kActionHistoryLength);
        }
        u32 passed_done = 0U;
        u64 seen_discs = 0ULL;
        const bool claim_disc_win =
            (target >= 0 && kan_declared == 0U && last_player >= 0 && last_player < kPlayers);
        const int claim_last_p = claim_disc_win ? last_player : -1;
        const int claim_dist_actor = claim_disc_win ? ((actor - claim_last_p) & 3) : 0;
        for (int stp = rstep - 1; stp >= 0; --stp) {
            int a = 0;
            int act = 0;
            int tg = -1;
            load_hist_entry_v73<kFromFast>(batch, states, game, stp, a, act, tg);
            if (a < 0 || a >= kPlayers) {
                continue;
            }
            const bool is_disc = (act >= 0 && act < kTileTypesWithRed) || act == kActionTsumogiri;
            const bool is_call =
                (act >= kActionPon && act <= kActionChiRRed) || is_self_kan_action(act);
            if (is_disc) {
                int tile = -1;
                if (dt.r_idx[a] > 0U) {
                    const u8 slot = static_cast<u8>(dt.r_idx[a] - 1U);
                    dt.r_idx[a] = slot;
                    if (static_cast<int>(slot) < kMaxRiverTiles) {
                        u16 rv = kEmptyRiver;
                        if constexpr (kFromFast) {
                            rv = batch.river[fast::aosoa_idx(
                                game,
                                96,
                                a * kMaxRiverTiles + static_cast<int>(slot)
                            )];
                        } else {
                            rv = states[game].players.river[a][slot];
                        }
                        tile = river_tile(rv);
                    }
                }
                if (tile < 0 && act >= 0 && act < kTileTypesWithRed) {
                    tile = act;
                }
                const bool is_live_claim_disc =
                    claim_disc_win && (stp == rstep - 1) && (a == claim_last_p);
                if (a != actor) {
                    passed_done |= 1U << static_cast<u32>((a - actor + 3) & 3);
                }
                if (tile >= 0 && tile < kTileTypesWithRed) {
                    const u64 fbit = 1ULL << static_cast<u32>(to_tile_type(tile));
#pragma unroll
                    for (int o = 0; o < 3; ++o) {
                        if (((passed_done >> static_cast<u32>(o)) & 1U) == 0U) {
                            if (is_live_claim_disc) {
                                const int op = (actor + 1 + o) & 3;
                                const int dist_op = (op - claim_last_p) & 3;
                                if (dist_op > 0 && dist_op < claim_dist_actor) {
                                    dt.passed_mask[o] |= fbit;
                                }
                            } else {
                                dt.passed_mask[o] |= fbit;
                            }
                        }
                    }
                    if (!is_live_claim_disc) {
                        seen_discs |= fbit;
                    }
                }
            } else if (is_call) {
                if (a != actor) {
                    passed_done |= 1U << static_cast<u32>((a - actor + 3) & 3);
                }
            } else if (act == kActionRiichi) {
                if (dt.post_rii[a] == 0ULL) {
                    dt.post_rii[a] = seen_discs;
                }
            }
        }
        for (int o = 0; o < 3; ++o) {
            const int op = (actor + 1 + o) & 3;
            dt.genbutsu[o] = dt.own_disc[op] | ((dt.riichi[op] != 0U) ? dt.post_rii[op] : 0ULL) |
                dt.passed_mask[o];
        }
    }
    __syncwarp();

    for (int f = lane; f < kTileTypes; f += 32) {
        const int sf = clamp_int(4 - live_or_unseen[f], 0, 4);
        float max_d1 = 0.0F;
#pragma unroll
        for (int o = 0; o < 3; ++o) {
            const int op = (actor + 1 + o) & 3;
            if (dt.riichi[op] == 0U && dt.open_mc[op] == 0U) {
                continue;
            }
            const float d_o = v73_detail::tile_danger_1opp(f, dt.genbutsu[o], sf);
            if (d_o > max_d1) {
                max_d1 = d_o;
            }
        }
        out_max_danger[f] = max_d1;
    }
    __syncwarp();
}

// Kernel 4: Warp-cooperative phased cand_feat ([B, 125, 16] dense OR [TC, 16] compact)
// + claim summary tok_ext[0..33, 15] & tok_ext[38, 6..8] (4 warps/CTA, <=128 regs, 25%+ occ,
// STACK: 0 on sm_90a & sm_120).
// Hoists per-game invariants & base DP32/DT32 into warp SMEM, deduplicates unique non-tenpai
// discard faces (<=14) and unique tenpai rm_idx (<=14 across normal/riichi/tsumogiri), runs
// 32-lane warp-cooperative claim/kan lookahead with s_plus caching, and funnels all non-tenpai
// and tenpai evaluations through one single yaku_dist and one single 2-pass yaku_evaluate site.
template <bool kFromFast, bool kHasPrecomputed>
__global__ void __launch_bounds__(kV73HeavyThreads, kV73CandMinBlocks) v73_cand_feat_kernel(
    fast::DeviceBatch batch,
    const State* MAHCU_RESTRICT states,
    PacketV73Config cfg,
    PacketV73Views views,
    const ShantenOutV71* MAHCU_RESTRICT shanten_opt
) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int game = static_cast<int>(blockIdx.x) * kV73HeavyWarps + warp_in_blk;
    if (game >= cfg.games) {
        return;
    }

    const bool compact = (views.offsets != nullptr && views.legal_count != nullptr);
    const std::size_t base_row_init = compact
        ? static_cast<std::size_t>(views.offsets[game])
        : (static_cast<std::size_t>(game) * static_cast<std::size_t>(kNumActionsV71));
    const int n_rows_init = compact ? static_cast<int>(views.legal_count[game]) : kNumActionsV71;

    if (views.out_cand_feat_bf16 != nullptr && n_rows_init > 0) {
        auto* const cf_u4 = reinterpret_cast<uint4*>(
            views.out_cand_feat_bf16 + base_row_init * static_cast<std::size_t>(kV73CandFeatCols)
        );
        const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);
        const int tot_u4 = n_rows_init * 2;
        for (int idx = lane; idx < tot_u4; idx += 32) {
            cf_u4[idx] = z4;
        }
    }
    if (views.desc_i8 == nullptr || n_rows_init <= 0 || !cfg.tables.valid() ||
        (views.out_cand_feat_bf16 == nullptr && views.out_tok_ext_bf16 == nullptr)) {
        return;
    }

    using ScratchT = V73CandWarpScratch<kHasPrecomputed>;
    __shared__ alignas(
        16
    ) unsigned char raw_smem[static_cast<std::size_t>(kV73HeavyWarps) * sizeof(ScratchT)];
    auto& ws = *reinterpret_cast<ScratchT*>(
        raw_smem + static_cast<std::size_t>(warp_in_blk) * sizeof(ScratchT)
    );

    if (lane == 0) {
        ws.base_row = base_row_init;
        ws.n_rows = n_rows_init;
        const bool pv = (views.tok_v72_pub_bf16 != nullptr) &&
            (views.tok_v72_pub_bf16
                 [static_cast<std::size_t>(game) * static_cast<std::size_t>(kTokenFloatsV72) +
                  static_cast<std::size_t>(38 * kTokenWidthV72 + 63)] != 0U);
        bool act_ok = !pv;
        if constexpr (kFromFast) {
            (void)states;
            const u32 rp = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kRoundPack)];
            if (((rp >> 28U) & 3U) != 0U) {
                act_ok = false;
            }
            if (act_ok) {
                const u32 f0 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kFlags0)];
                const u32 f1 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kFlags1)];
                const u32 m0 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kEnvMask0)];
                const u32 m1 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kEnvMask1)];
                const u32 m2 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kEnvMask2)];
                const fast::ColdMeta& cm = batch.cold[game];
                const int act = static_cast<int>((f1 >> 8U) & 3U);
                const u32 hz =
                    batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandZ0 + act)];
                ws.actor = act;
                ws.dealer = static_cast<int>((f1 >> 10U) & 3U);
                ws.last_player = static_cast<int>((f1 >> 12U) & 7U) - 1;
                ws.last_draw = static_cast<int>((f1 >> 15U) & 0x3FU) - 1;
                ws.target = static_cast<int>((f1 >> 21U) & 0x3FU) - 1;
                ws.kan_declared = static_cast<u8>((f1 >> 28U) & 1U);
                ws.after_kan = static_cast<u8>((f1 >> 29U) & 1U);
                ws.is_haitei = static_cast<u8>((f1 >> 30U) & 1U);
                ws.round_idx = static_cast<int>(cm.round);
                ws.rlim = static_cast<int>(cm.round_limit);
                ws.actor_sw = static_cast<int>(cm.seat_wind[act]) & 3;
                ws.actor_mc = clamp_int(static_cast<int>((hz >> 24U) & 7U), 0, kMaxMelds);
                ws.actor_concealed = ((f0 >> static_cast<u32>(24 + act)) & 1U) != 0U ? 1U : 0U;
                ws.actor_riichi = ((f0 >> static_cast<u32>(act)) & 1U) != 0U ? 1U : 0U;
                ws.perm_pass_fur =
                    ((((f0 >> static_cast<u32>(20 + act)) & 1U) != 0U) && ws.actor_riichi != 0U)
                    ? 1U
                    : 0U;
                ws.actor_double_riichi = ((f0 >> static_cast<u32>(8 + act)) & 1U) != 0U ? 1U : 0U;
                ws.actor_ippatsu = ((f0 >> static_cast<u32>(12 + act)) & 1U) != 0U ? 1U : 0U;
                ws.riichi_legal =
                    ((m2 >> static_cast<u32>(kActionRiichi - 64)) & 1U) != 0U ? 1U : 0U;
                ws.can_tsumo = ((m2 >> static_cast<u32>(kActionTsumo - 64)) & 1U) != 0U ? 1U : 0U;
                ws.can_ron = ((m2 >> static_cast<u32>(kActionRon - 64)) & 1U) != 0U ? 1U : 0U;
                ws.fan_raw = static_cast<int>(cm.fan[act][kWinCurrentTile]);
                ws.fu_raw = static_cast<int>(cm.fu[act][kWinCurrentTile]);
                ws.nd = static_cast<int>(static_cast<i8>(rp & 0xFFU));
                const int ld = static_cast<int>(static_cast<i8>((rp >> 8U) & 0xFFU));
                ws.wall_rem = clamp_int(ws.nd - ld + 1, 0, 70);
                ws.is_discard_node = (ws.target < 0 && ws.kan_declared == 0U) ? 1U : 0U;
                const bool disc_m = (m0 != 0U) || ((m1 & 0x1FU) != 0U) ||
                    ((m2 & (1U << static_cast<u32>(kActionTsumogiri - 64))) != 0U);
                ws.is_sh_discard_node = disc_m ? 1U : 0U;
                int tm = 0;
                for (int p = 0; p < kPlayers; ++p) {
                    const u32 hzp =
                        batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandZ0 + p)];
                    tm += static_cast<int>((hzp >> 24U) & 7U);
                    ws.sctx.scores_pts[p] = static_cast<std::int32_t>(cm.score[p]) * 100;
                    ws.sctx.init_wind[p] = static_cast<std::uint8_t>(cm.init_wind[p] & 3);
                }
                ws.total_melds = tm;
                ws.sctx.honba = static_cast<int>(cm.honba);
                ws.sctx.kyotaku = static_cast<int>(cm.kyotaku);
            }
        } else {
            (void)batch;
            const State& st = states[game];
            if (st.terminated != 0 || st.truncated != 0) {
                act_ok = false;
            }
            if (act_ok) {
                const int act = clamp_int(static_cast<int>(st.current_player), 0, kPlayers - 1);
                ws.actor = act;
                ws.dealer = clamp_int(static_cast<int>(st.round.dealer), 0, kPlayers - 1);
                ws.last_player = static_cast<int>(st.round.last_player);
                ws.last_draw = static_cast<int>(st.round.last_draw);
                ws.target = static_cast<int>(st.round.target);
                ws.kan_declared = st.round.kan_declared ? 1U : 0U;
                ws.after_kan = st.round.can_after_kan ? 1U : 0U;
                ws.is_haitei = st.round.is_haitei ? 1U : 0U;
                ws.round_idx = static_cast<int>(st.round.round);
                ws.rlim = static_cast<int>(st.round.round_limit);
                ws.actor_sw = static_cast<int>(st.round.seat_wind[act]) & 3;
                ws.actor_mc =
                    clamp_int(static_cast<int>(st.players.meld_counts[act]), 0, kMaxMelds);
                ws.actor_concealed = st.players.is_hand_concealed[act] ? 1U : 0U;
                ws.actor_riichi = st.players.riichi[act] ? 1U : 0U;
                ws.perm_pass_fur =
                    (st.players.furiten_by_pass[act] != 0 && ws.actor_riichi != 0U) ? 1U : 0U;
                ws.actor_double_riichi = st.players.double_riichi[act] ? 1U : 0U;
                ws.actor_ippatsu = st.players.ippatsu[act] ? 1U : 0U;
                ws.riichi_legal = (st.legal_action_mask[kActionRiichi] != 0U) ? 1U : 0U;
                ws.can_tsumo = (st.legal_action_mask[kActionTsumo] != 0U) ? 1U : 0U;
                ws.can_ron = (st.legal_action_mask[kActionRon] != 0U) ? 1U : 0U;
                ws.fan_raw = static_cast<int>(st.players.fan[act][kWinCurrentTile]);
                ws.fu_raw = static_cast<int>(st.players.fu[act][kWinCurrentTile]);
                ws.nd = static_cast<int>(st.round.next_deck_ix);
                ws.wall_rem = clamp_int(ws.nd - static_cast<int>(st.round.last_deck_ix) + 1, 0, 70);
                ws.is_discard_node = (ws.target < 0 && ws.kan_declared == 0U) ? 1U : 0U;
                bool disc_m = (st.legal_action_mask[kActionTsumogiri] != 0U);
                for (int t = 0; t < kTileTypesWithRed && !disc_m; ++t) {
                    if (st.legal_action_mask[t] != 0U) {
                        disc_m = true;
                    }
                }
                ws.is_sh_discard_node = disc_m ? 1U : 0U;
                int tm = 0;
                for (int p = 0; p < kPlayers; ++p) {
                    tm += static_cast<int>(st.players.meld_counts[p]);
                    ws.sctx.scores_pts[p] = static_cast<std::int32_t>(st.round.score[p]) * 100;
                    ws.sctx.init_wind[p] = static_cast<std::uint8_t>(st.round.init_wind[p] & 3);
                }
                ws.total_melds = tm;
                ws.sctx.honba = static_cast<int>(st.round.honba);
                ws.sctx.kyotaku = static_cast<int>(st.round.kyotaku);
            }
        }
        ws.active_nonpub = act_ok ? 1U : 0U;
    }
    __syncwarp();
    if (ws.active_nonpub == 0U) {
        return;
    }

    if constexpr (kFromFast) {
        const int act_f = ws.actor;
        if (lane < kMaxMelds) {
            ws.cur_melds[lane] = batch.melds[fast::aosoa_idx(game, 16, act_f * kMaxMelds + lane)];
        }
        const u32 hm = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandM0 + act_f)];
        const u32 hp = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandP0 + act_f)];
        const u32 hs = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandS0 + act_f)];
        const u32 hz = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandZ0 + act_f)];
        for (int f = lane; f < kTileTypes; f += 32) {
            const u32 word = (f < 9) ? hm : ((f < 18) ? hp : ((f < 27) ? hs : hz));
            const int sh_b = (f < 27) ? ((f % 9) * 3) : ((f - 27) * 3);
            ws.base_h37[f] = static_cast<i8>((word >> static_cast<u32>(sh_b)) & 7U);
        }
        __syncwarp();
        if (lane == 0) {
            const i8 rm = static_cast<i8>((hz >> 21U) & 1U);
            const i8 rp5 = static_cast<i8>((hz >> 22U) & 1U);
            const i8 rs = static_cast<i8>((hz >> 23U) & 1U);
            ws.base_h37[34] = rm;
            ws.base_h37[35] = rp5;
            ws.base_h37[36] = rs;
            if (rm != 0 && ws.base_h37[4] > 0) {
                ws.base_h37[4] = static_cast<i8>(ws.base_h37[4] - 1);
            }
            if (rp5 != 0 && ws.base_h37[13] > 0) {
                ws.base_h37[13] = static_cast<i8>(ws.base_h37[13] - 1);
            }
            if (rs != 0 && ws.base_h37[22] > 0) {
                ws.base_h37[22] = static_cast<i8>(ws.base_h37[22] - 1);
            }
        }
    } else {
        const State& st = states[game];
        const int act_s = ws.actor;
        if (lane < kMaxMelds) {
            ws.cur_melds[lane] = st.players.melds[act_s][lane];
        }
        for (int f = lane; f < kTileTypesWithRed; f += 32) {
            ws.base_h37[f] = st.players.hand_with_red[act_s][f];
        }
    }
    __syncwarp();

    load_hero_seen_and_dora_warp<kFromFast>(
        batch,
        states,
        game,
        ws.actor,
        ws.base_h37,
        ws.u.seen_u32,
        ws.live_or_unseen,
        ws.omote_dora,
        ws.unseen_total,
        ws.own_disc_mask_actor,
        ws.n_opp_threat,
        lane
    );

    if constexpr (kHasPrecomputed) {
        const u16* const ext_g = views.out_tok_ext_bf16 +
            static_cast<std::size_t>(game) * static_cast<std::size_t>(kV73TokExtFloats);
        for (int f = lane; f < kTileTypes; f += 32) {
            ws.max_danger_1meld[f] = snap_tile_danger_bf16(ext_g[f * kV73TokExtCols + 3]);
        }
        __syncwarp();
    } else {
        if (views.out_tok_ext_bf16 != nullptr) {
            const u16* const ext_g = views.out_tok_ext_bf16 +
                static_cast<std::size_t>(game) * static_cast<std::size_t>(kV73TokExtFloats);
            for (int f = lane; f < kTileTypes; f += 32) {
                ws.max_danger_1meld[f] = snap_tile_danger_bf16(ext_g[f * kV73TokExtCols + 3]);
            }
            __syncwarp();
        } else {
            compute_max_danger_fallback_warp<kFromFast>(
                batch,
                states,
                game,
                ws.actor,
                ws.target,
                ws.last_player,
                ws.kan_declared,
                ws.live_or_unseen,
                ws.u.danger_tmp,
                ws.max_danger_1meld,
                lane
            );
        }
        if (shanten_opt == nullptr) {
            compute_shanten_v73_warp(
                cfg.tables,
                ws.base_h37,
                ws.live_or_unseen,
                ws.own_disc_mask_actor,
                ws.actor_mc,
                ws.is_sh_discard_node != 0U,
                ws.u.sh_tmp,
                ws.sh_holder.sh,
                lane
            );
        }
    }

    const ShantenOutV71* const sh_ptr = [&]() noexcept -> const ShantenOutV71* {
        if constexpr (kHasPrecomputed) {
            return shanten_opt + game;
        } else {
            return (shanten_opt != nullptr) ? (shanten_opt + game) : &ws.sh_holder.sh;
        }
    }();

    // Hoist per-game constants + Ryukyoku (only if wall_rem <= 12) on lane 0,
    // and OfferedWinV72Out on lane 1 in parallel.
    if (lane == 0) {
        const int act0 = ws.actor;
        const AgariCertRuleParams cert_rules =
            agari_cert_rules_from_rule_config(cfg.rules, ws.rlim, kTargetScore * 100);
        const int next_draw_seat =
            (ws.target >= 0 && ws.last_player >= 0) ? ((ws.last_player + 1) & 3) : ((act0 + 1) & 3);
        ws.sctx.actor = act0;
        ws.sctx.dealer = ws.dealer;
        ws.sctx.round_num = ws.round_idx;
        ws.sctx.live_wall = ws.wall_rem;
        ws.sctx.unseen_total = ws.unseen_total;
        ws.sctx.cert_rules = cert_rules;
        ws.iw_pack = agari_pack_init_wind(ws.sctx.init_wind);
        ws.pre_rank = agari_compute_rank(
            ws.sctx.scores_pts[0],
            ws.sctx.scores_pts[1],
            ws.sctx.scores_pts[2],
            ws.sctx.scores_pts[3],
            ws.iw_pack,
            act0 & 3
        );
        ws.round_wind = (ws.round_idx / 4) & 3;
        ws.base_sh = (ws.is_discard_node != 0U) ? static_cast<int>(sh_ptr->min_d_sh)
                                                : static_cast<int>(sh_ptr->full_sh);
        ws.base_uk = static_cast<int>(sh_ptr->max_best_ukeire);
        ws.hero_draws_left = (ws.wall_rem + 3 - ((act0 - next_draw_seat) & 3)) / 4;
        ws.riichi_tenpai_mask = sh_ptr->riichi_tenpai_mask;
        ws.can_rii_eventually =
            (ws.wall_rem >= kMinLiveDrawsForRiichi && ws.sctx.scores_pts[act0 & 3] >= 1000) ? 1U
                                                                                            : 0U;
        const auto base_ms = v73_detail::summarize_melds_v73(
            ws.cur_melds,
            ws.actor_mc,
            ws.round_wind,
            ws.actor_sw,
            ws.omote_dora,
            cfg.rules.use_red_fives
        );
        ws.base_dora =
            v73_detail::count_hand_omote_dora(ws.base_h37, ws.omote_dora) + base_ms.meld_omote_dora;
        ws.base_aka =
            v73_detail::count_hand_aka(ws.base_h37, cfg.rules.use_red_fives) + base_ms.meld_aka;
        ws.cl.suit_mask = static_cast<u8>(base_ms.suit_mask);
        ws.cl.has_honor = base_ms.has_honor ? 1U : 0U;

        if (ws.wall_rem <= 12) {
            compute_ryukyoku_2v2_v73(ws.sctx, ws.iw_pack, ws.pre_rank, ws.ry_tp_2v2, ws.ry_nt_2v2);
        } else {
            ws.ry_tp_2v2 = 0.0F;
            ws.ry_nt_2v2 = 0.0F;
        }
        ws.any_claim = 0U;
        ws.best_claim_exp = 0.0F;
        ws.best_claim_han = 0.0F;
        ws.best_claim_da = 0.0F;
    }
    if (lane == 1) {
        if (ws.can_ron != 0U || ws.can_tsumo != 0U) {
            for (int f = 0; f < kTileTypes; ++f) {
                ws.u.hero_full[f] = stage2b_detail::h37_face_cnt(ws.base_h37, f);
            }
            v72_detail::v72_add_melds_face34(ws.cur_melds, ws.actor_mc, ws.u.hero_full);
            const int win_face =
                (ws.target >= 0 && ws.target < kTileTypesWithRed) ? to_tile_type(ws.target) : -1;
            if (ws.can_tsumo == 0U && win_face >= 0 && win_face < kTileTypes) {
                ++ws.u.hero_full[win_face];
            }
            int num_omote_dora = 0;
            int obs_ura_k = 0;
            for (int d = 0; d < kMaxDoraIndicators; ++d) {
                int di = -1;
                int ui = -1;
                if constexpr (kFromFast) {
                    di = static_cast<int>(batch.cold[game].dora_indicators[d]);
                    ui = static_cast<int>(batch.cold[game].ura_dora_indicators[d]);
                } else {
                    di = static_cast<int>(states[game].round.dora_indicators[d]);
                    ui = static_cast<int>(states[game].round.ura_dora_indicators[d]);
                }
                if (di >= 0 && di < kTileTypesWithRed) {
                    ++num_omote_dora;
                    if (ws.actor_riichi != 0U && cfg.rules.enable_ura_dora && ui >= 0 &&
                        ui < kTileTypesWithRed) {
                        obs_ura_k += ws.u.hero_full[v72_detail::dora_next_face(to_tile_type(ui))];
                    }
                }
            }
            OfferedWinV72In ow_in{};
            for (int p = 0; p < kPlayers; ++p) {
                ow_in.scores_pts[p] = ws.sctx.scores_pts[p];
                ow_in.init_wind[p] = ws.sctx.init_wind[p];
            }
            ow_in.actor = ws.actor;
            ow_in.dealer = ws.dealer;
            ow_in.round_num = ws.round_idx;
            ow_in.honba = ws.sctx.honba;
            ow_in.kyotaku = ws.sctx.kyotaku;
            ow_in.live_wall = ws.wall_rem;
            ow_in.can_ron = (ws.can_ron != 0U);
            ow_in.can_tsumo = (ws.can_tsumo != 0U);
            ow_in.ron_target_seat = ws.last_player;
            ow_in.fan_raw = ws.fan_raw;
            ow_in.fu_raw = ws.fu_raw;
            ow_in.obs_ura_k = obs_ura_k;
            ow_in.actor_riichi = (ws.actor_riichi != 0U);
            ow_in.actor_ippatsu = (ws.actor_ippatsu != 0U);
            ow_in.actor_double_riichi = (ws.actor_double_riichi != 0U);
            ow_in.after_kan = (ws.after_kan != 0U);
            ow_in.robbing_kan = (ws.kan_declared != 0U);
            ow_in.is_haitei = (ws.is_haitei != 0U);
            ow_in.pure_first_turn =
                ((kFirstDrawIndex - ws.nd) <= kPlayers) && (ws.total_melds == 0);
            ow_in.pao_active =
                v72_detail::v72_pao_active_from_melds(ws.cur_melds, ws.actor_mc, cfg.rules);
            ow_in.num_ura_slots = cfg.rules.enable_ura_dora ? num_omote_dora : 0;
            ow_in.cert_rules =
                agari_cert_rules_from_rule_config(cfg.rules, ws.rlim, kTargetScore * 100);
            const OfferedWinV72Out ow =
                compute_v72_offered_win_features(ow_in, ws.live_or_unseen, ws.u.hero_full);
            ws.ow_han_norm = ow.seat34_112_han_norm;
            ws.ow_pts_norm = ow.seat34_113_pts_norm;
            if (ow.match38_114_is_cert_bottom > 0.5F) {
                ws.ow_rev_tier = -1.0F;
            } else if (ow.match38_115_wins_1st > 0.5F) {
                ws.ow_rev_tier = 1.0F;
            } else {
                ws.ow_rev_tier = ow.seat34_115_rank_gain;
            }
        } else {
            ws.ow_han_norm = 0.0F;
            ws.ow_pts_norm = 0.0F;
            ws.ow_rev_tier = 0.0F;
        }
    }
    __syncwarp();

    // Phase 1: Scan all legal rows, emit O(1) Ron/Tsumo/Kyuushu immediately, deduplicate unique
    // non-tenpai discard faces (<=14) and tenpai rm_idx (<=14), and collect claim/kan rows.
    u64 disc_nt_mask = 0ULL;
    u64 disc_tp_mask = 0ULL;
    bool local_has_disc = false;
    bool local_has_pass = false;
    int n_claims = 0;
    const bool emit_cf = (views.out_cand_feat_bf16 != nullptr);

    for (int base_k = 0; base_k < ws.n_rows; base_k += 32) {
        const int k = base_k + lane;
        bool is_claim_row = false;
        if (k < ws.n_rows) {
            const std::size_t row_idx = ws.base_row + static_cast<std::size_t>(k);
            const i8* const drow = views.desc_i8 + row_idx * 16U;
            const int raw_act = static_cast<int>(drow[0]);
            if (raw_act >= 0 && raw_act < kNumActionsV71) {
                const int d_kind = static_cast<int>(drow[1]);
                const int d_pri = static_cast<int>(drow[3]);
                const int d_red = static_cast<int>(drow[4]);

                if (raw_act == kActionRon || raw_act == kActionTsumo ||
                    d_kind == token_wire_detail::kKindRon ||
                    d_kind == token_wire_detail::kKindTsumo) {
                    if (emit_cf) {
                        int post_dora = ws.base_dora;
                        int post_aka = ws.base_aka;
                        if (raw_act == kActionRon && ws.target >= 0 &&
                            ws.target < kTileTypesWithRed) {
                            post_dora += static_cast<int>(ws.omote_dora[to_tile_type(ws.target)]);
                            if (cfg.rules.use_red_fives && is_red_tile(ws.target)) {
                                ++post_aka;
                            }
                        }
                        store_cand_feat_row_u4(
                            views.out_cand_feat_bf16,
                            row_idx,
                            8.0F / 7.0F,
                            v72_clamp_f32(static_cast<float>(ws.base_sh + 1) * 0.5F, -1.0F, 1.5F),
                            0.0F,
                            0.0F,
                            1.0F,
                            ws.ow_han_norm,
                            v72_clamp_f32(static_cast<float>(post_dora) * 0.125F, 0.0F, 1.5F),
                            v72_clamp_f32(static_cast<float>(post_aka) * (1.0F / 3.0F), 0.0F, 1.0F),
                            ws.ow_pts_norm,
                            0.0F,
                            0.0F,
                            1.0F,
                            (ws.actor_concealed != 0U) ? 1.0F : 0.0F,
                            ws.ow_rev_tier,
                            0.0F,
                            0.0F
                        );
                    }
                } else if (
                    raw_act == kActionKyuushu ||
                    d_kind == token_wire_detail::kKindAbortNineTerminals
                ) {
                    if (emit_cf) {
                        store_cand_feat_row_u4(
                            views.out_cand_feat_bf16,
                            row_idx,
                            v72_clamp_f32(
                                stage2b_detail::fdiv_rn(static_cast<float>(7 - ws.base_sh), 7.0F),
                                0.0F,
                                8.0F / 7.0F
                            ),
                            0.0F,
                            0.0F,
                            0.0F,
                            0.0F,
                            0.0F,
                            0.0F,
                            0.0F,
                            0.0F,
                            0.0F,
                            0.0F,
                            1.0F,
                            1.0F,
                            0.0F,
                            0.0F,
                            0.0F
                        );
                    }
                } else if (raw_act == kActionPass || d_kind == token_wire_detail::kKindPass) {
                    if (emit_cf) {
                        local_has_pass = true;
                    }
                } else {
                    const bool is_rii_act = is_fused_riichi_action(raw_act) ||
                        d_kind == token_wire_detail::kKindRiichiDiscard;
                    const bool is_disc_act = is_discard_action(raw_act) ||
                        raw_act == kActionTsumogiri || is_rii_act ||
                        d_kind == token_wire_detail::kKindDiscard ||
                        d_kind == token_wire_detail::kKindTsumogiri;
                    if (is_disc_act) {
                        if (emit_cf) {
                            local_has_disc = true;
                            int df_r = 0;
                            bool dr_r = false;
                            int rm_r = -1;
                            bool can_rm_r = false;
                            resolve_disc_action_v73(
                                raw_act,
                                d_pri,
                                d_red,
                                ws.last_draw,
                                ws.base_h37,
                                df_r,
                                dr_r,
                                rm_r,
                                can_rm_r
                            );
                            if (can_rm_r) {
                                if (static_cast<int>(sh_ptr->d_min[df_r]) <= 0) {
                                    disc_tp_mask |= 1ULL << static_cast<u32>(rm_r);
                                } else {
                                    disc_nt_mask |= 1ULL << static_cast<u32>(df_r);
                                }
                            }
                        }
                    } else {
                        const bool is_claim_call =
                            (raw_act == kActionPon || raw_act == kActionPonRed ||
                             raw_act == kActionOpenKan || is_chi_action(raw_act));
                        const bool is_sk = is_self_kan_action(raw_act);
                        if (is_claim_call || (emit_cf && is_sk)) {
                            is_claim_row = true;
                        }
                    }
                }
            }
        }
        const u32 cl_mask = __ballot_sync(kFullWarpMask, is_claim_row);
        if (cl_mask != 0U) {
            const int off_in_wave = __popc(cl_mask & ((1U << static_cast<u32>(lane)) - 1U));
            if (is_claim_row) {
                const int idx = n_claims + off_in_wave;
                if (idx < 32) {
                    ws.claim_rows[idx] = static_cast<u8>(k);
                }
            }
            n_claims += __popc(cl_mask);
        }
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        disc_nt_mask |= __shfl_xor_sync(kFullWarpMask, disc_nt_mask, off);
        disc_tp_mask |= __shfl_xor_sync(kFullWarpMask, disc_tp_mask, off);
    }
    const bool any_disc = (__ballot_sync(kFullWarpMask, local_has_disc) != 0U);
    const bool has_pass = (__ballot_sync(kFullWarpMask, local_has_pass) != 0U);
    if (n_claims > 32) {
        n_claims = 32;
    }
    __syncwarp();

    // Phase 2: Unified stage loop (stage 0 = all discards + pass; stages 1..n_claims = claims/kans).
    // Funneling all stages through one single compute_yaku_dist16_v73 and one single 2-pass
    // eval_tenpai_slot_v73 keeps peak registers <=128 and STACK: 0 across sm_90a and sm_120.
    const int n_disc_nt = __popcll(static_cast<unsigned long long>(disc_nt_mask));
    const int n_disc_tp = __popcll(static_cast<unsigned long long>(disc_tp_mask));

    for (int stage = 0; stage <= n_claims; ++stage) {
        bool stage_active = false;
        int n_nt = 0;
        int n_tp = 0;
        const i8* job_base_h37 = ws.base_h37;
        const u16* job_melds = ws.cur_melds;
        int job_mc = ws.actor_mc;
        bool job_conc = (ws.actor_concealed != 0U);
        int job_tsets = clamp_int(4 - ws.actor_mc, 0, 4);

        if (stage == 0) {
            if (any_disc || has_pass) {
                stage_active = true;
                const bool pass_is_tp = has_pass && (ws.base_sh <= 0);
                const bool pass_is_nt = has_pass && (ws.base_sh > 0);
                n_nt = n_disc_nt + (pass_is_nt ? 1 : 0);
                n_tp = n_disc_tp + (pass_is_tp ? 1 : 0);
                if (n_nt > 0) {
                    precompute_clamp_base_warp(
                        cfg.tables,
                        ws.base_h37,
                        job_tsets,
                        false,
                        ws.cl,
                        lane
                    );
                }
            }
        } else {
            if (stage == 1) {
                for (int f = lane; f < kTileTypes; f += 32) {
                    ws.best_claim_exp_by_d[f] = 0.0F;
                }
                __syncwarp();
            }
            if (lane == 0) {
                const int k_row = static_cast<int>(ws.claim_rows[stage - 1]);
                const std::size_t row_idx = ws.base_row + static_cast<std::size_t>(k_row);
                const int act_c = static_cast<int>(views.desc_i8[row_idx * 16U]);
                ws.cl.row_k = k_row;
                ws.cl.act_id = act_c;
                ws.cl.valid = 0U;
                for (int m = 0; m < kMaxMelds; ++m) {
                    ws.cl.claim_melds[m] = (m < ws.actor_mc) ? ws.cur_melds[m] : kEmptyMeld;
                }

                const bool is_pon = (act_c == kActionPon || act_c == kActionPonRed);
                const bool is_chi = is_chi_action(act_c);
                const bool is_open_kan = (act_c == kActionOpenKan);
                const bool is_self_kan = is_self_kan_action(act_c);

                int rm1 = -1;
                int cnt1 = 0;
                int rm2 = -1;
                int cnt2 = 0;
                int post_mc = ws.actor_mc;
                bool post_conc = false;
                bool needs_discard = false;
                bool is_red_call = false;
                int kan_disc_danger_face = -1;
                u64 forbid = 0ULL;
                bool ok = true;

                const int tgt = ws.target;
                const int tgt_face = (tgt >= 0 && tgt < kTileTypesWithRed) ? to_tile_type(tgt) : -1;
                const int hero = ws.actor & 3;
                const int pon_src =
                    (ws.last_player >= 0 && ws.last_player < kPlayers && ws.last_player != hero)
                    ? ((ws.last_player - hero + kPlayers) & 3)
                    : 1;

                if (is_pon) {
                    if (tgt_face < 0 || ws.actor_mc >= kMaxMelds) {
                        ok = false;
                    } else if (act_c == kActionPon) {
                        rm1 = tgt_face;
                        cnt1 = 2;
                    } else if (!is_five_type(tgt_face)) {
                        ok = false;
                    } else {
                        rm1 = tgt_face;
                        cnt1 = 1;
                        rm2 = to_red(tgt_face);
                        cnt2 = 1;
                    }
                    if (ok) {
                        post_mc = ws.actor_mc + 1;
                        ws.cl.claim_melds[ws.actor_mc] = meld_make(act_c, tgt, pon_src);
                        needs_discard = true;
                        forbid = 1ULL << static_cast<u32>(tgt_face);
                        is_red_call = (act_c == kActionPonRed) || is_red_tile(tgt);
                    }
                } else if (is_chi) {
                    const int cidx = chi_index(act_c);
                    const int rank = (tgt_face >= 0) ? (tgt_face % 9) : -1;
                    const int lo_rank = rank - cidx;
                    if (tgt_face < 0 || tgt_face >= 27 || ws.actor_mc >= kMaxMelds || cidx < 0 ||
                        lo_rank < 0 || lo_rank > 6) {
                        ok = false;
                    } else {
                        const int base_f = tgt_face - cidx;
                        const int f1 = (cidx == 0) ? (base_f + 1) : base_f;
                        const int f2 = (cidx == 2) ? (base_f + 1) : (base_f + 2);
                        if (is_red_chi_action(act_c)) {
                            rm1 = hand_has_red_of(ws.base_h37, f1) ? to_red(f1) : f1;
                            rm2 = hand_has_red_of(ws.base_h37, f2) ? to_red(f2) : f2;
                        } else {
                            rm1 = f1;
                            rm2 = f2;
                        }
                        cnt1 = 1;
                        cnt2 = 1;
                        post_mc = ws.actor_mc + 1;
                        ws.cl.claim_melds[ws.actor_mc] = meld_make(act_c, tgt, kPlayers - 1);
                        needs_discard = true;
                        forbid = 1ULL << static_cast<u32>(tgt_face);
                        const int prohib = meld_prohibitive_tile_type_after_chi(act_c, tgt);
                        if (prohib >= 0 && prohib < kTileTypes) {
                            forbid |= 1ULL << static_cast<u32>(prohib);
                        }
                        is_red_call = is_red_chi_action(act_c) || is_red_tile(tgt);
                    }
                } else if (is_open_kan) {
                    if (tgt_face < 0 || ws.actor_mc >= kMaxMelds) {
                        ok = false;
                    } else {
                        if (is_five_type(tgt_face) && !is_red_tile(tgt) &&
                            ws.base_h37[to_red(tgt_face)] > 0) {
                            rm1 = tgt_face;
                            cnt1 = 2;
                            rm2 = to_red(tgt_face);
                            cnt2 = 1;
                        } else {
                            rm1 = tgt_face;
                            cnt1 = 3;
                        }
                        post_mc = ws.actor_mc + 1;
                        ws.cl.claim_melds[ws.actor_mc] = meld_make(kActionOpenKan, tgt, pon_src);
                        needs_discard = false;
                        is_red_call = cfg.rules.use_red_fives && is_five_type(tgt_face) &&
                            (is_red_tile(tgt) || (rm2 >= kTileTypes));
                    }
                } else if (is_self_kan) {
                    const int kf = act_c - kTileTypesWithRed;
                    if (kf < 0 || kf >= kTileTypes) {
                        ok = false;
                    } else {
                        int pon_slot = -1;
                        for (int m = 0; m < ws.actor_mc && m < kMaxMelds; ++m) {
                            if (meld_is_pon(ws.cur_melds[m]) &&
                                meld_target_type(ws.cur_melds[m]) == kf) {
                                pon_slot = m;
                                break;
                            }
                        }
                        if (pon_slot >= 0) {
                            const int rm_k =
                                (is_five_type(kf) && ws.base_h37[kf] <= 0) ? to_red(kf) : kf;
                            rm1 = rm_k;
                            cnt1 = 1;
                            post_mc = ws.actor_mc;
                            post_conc = false;
                            const int old_src = meld_src(ws.cur_melds[pon_slot]);
                            const bool red_k =
                                is_red_tile(rm_k) || meld_contains_red(ws.cur_melds[pon_slot]);
                            ws.cl.claim_melds[pon_slot] = meld_make(
                                act_c,
                                (red_k && is_five_type(kf)) ? to_red(kf) : kf,
                                old_src
                            );
                            needs_discard = false;
                            kan_disc_danger_face = kf;
                            is_red_call = cfg.rules.use_red_fives && is_five_type(kf) && red_k;
                        } else if (ws.actor_mc >= kMaxMelds) {
                            ok = false;
                        } else {
                            const bool has_r = is_five_type(kf) && ws.base_h37[to_red(kf)] > 0;
                            if (has_r) {
                                rm1 = kf;
                                cnt1 = 3;
                                rm2 = to_red(kf);
                                cnt2 = 1;
                            } else {
                                rm1 = kf;
                                cnt1 = 4;
                            }
                            post_mc = ws.actor_mc + 1;
                            post_conc = (ws.actor_concealed != 0U);
                            ws.cl.claim_melds[ws.actor_mc] =
                                meld_make(act_c, has_r ? to_red(kf) : kf, 0);
                            needs_discard = false;
                            is_red_call = cfg.rules.use_red_fives && has_r;
                        }
                    }
                } else {
                    ok = false;
                }

                if (ok &&
                    (rm1 < 0 || rm1 >= kTileTypesWithRed ||
                     static_cast<int>(ws.base_h37[rm1]) < cnt1)) {
                    ok = false;
                }
                if (ok && cnt2 > 0 &&
                    (rm2 < 0 || rm2 >= kTileTypesWithRed ||
                     static_cast<int>(ws.base_h37[rm2]) < cnt2)) {
                    ok = false;
                }

                if (ok) {
                    ws.cl.rm1 = static_cast<i8>(rm1);
                    ws.cl.cnt1 = static_cast<i8>(cnt1);
                    ws.cl.rm2 = static_cast<i8>(rm2);
                    ws.cl.cnt2 = static_cast<i8>(cnt2);
                    ws.cl.post_mc = static_cast<u8>(post_mc);
                    ws.cl.post_conc = post_conc ? 1U : 0U;
                    ws.cl.needs_discard = needs_discard ? 1U : 0U;
                    ws.cl.is_red_call = is_red_call ? 1U : 0U;
                    ws.cl.kan_disc_danger_face = static_cast<i8>(kan_disc_danger_face);
                    ws.cl.forbid = forbid;
                    const auto ms_post = v73_detail::summarize_melds_v73(
                        ws.cl.claim_melds,
                        post_mc,
                        ws.round_wind,
                        ws.actor_sw,
                        ws.omote_dora,
                        cfg.rules.use_red_fives
                    );
                    ws.cl.suit_mask = static_cast<u8>(ms_post.suit_mask);
                    ws.cl.has_honor = ms_post.has_honor ? 1U : 0U;
                    ws.cl.meld_omote_dora = ms_post.meld_omote_dora;
                    ws.cl.meld_aka = ms_post.meld_aka;
                    ws.cl.valid = 1U;
                }
            }
            __syncwarp();

            if (ws.cl.valid != 0U) {
                const int rm1_v = static_cast<int>(ws.cl.rm1);
                const int cnt1_v = static_cast<int>(ws.cl.cnt1);
                const int rm2_v = static_cast<int>(ws.cl.rm2);
                const int cnt2_v = static_cast<int>(ws.cl.cnt2);
                for (int t = lane; t < kTileTypesWithRed; t += 32) {
                    i8 v = ws.base_h37[t];
                    if (t == rm1_v) {
                        v = static_cast<i8>(v - cnt1_v);
                    }
                    if (cnt2_v > 0 && t == rm2_v) {
                        v = static_cast<i8>(v - cnt2_v);
                    }
                    ws.cl.slot_h37[t] = v;
                }
                __syncwarp();

                job_base_h37 = ws.cl.slot_h37;
                job_melds = ws.cl.claim_melds;
                job_mc = static_cast<int>(ws.cl.post_mc);
                job_conc = (ws.cl.post_conc != 0U);
                job_tsets = clamp_int(4 - job_mc, 0, 4);

                precompute_clamp_base_warp(
                    cfg.tables,
                    ws.cl.slot_h37,
                    job_tsets,
                    true,
                    ws.cl,
                    lane
                );

                if (ws.cl.needs_discard != 0U) {
                    // Pass 1: 32-lane parallel minimum post-call shanten across legal discards.
                    const u64 forb = ws.cl.forbid;
                    int sh_d0 = 99;
                    int sh_d1 = 99;
                    for (int pass = 0; pass < 2; ++pass) {
                        const int d = pass * 32 + lane;
                        int sh_d = 99;
                        if (d < kTileTypes && (((forb >> static_cast<u32>(d)) & 1ULL) == 0ULL) &&
                            stage2b_detail::h37_face_cnt(ws.cl.slot_h37, d) > 0) {
                            const int gd = (d >= 27) ? 3 : (d / 9);
                            const int sub_r = (gd == 3) ? (d - 27 + 2) : (d - gd * 9);
                            const auto dg = stage2b_detail::unpack_dp32(
                                shanten_word(cfg.tables, ws.cl.bc[gd] - pow5(sub_r))
                            );
                            sh_d = stage2b_detail::combine_dp32(dg, ws.cl.bm_no[gd], job_tsets) - 1;
                        }
                        if (pass == 0) {
                            sh_d0 = sh_d;
                        } else {
                            sh_d1 = sh_d;
                        }
                    }
                    int min_post_sh = (sh_d0 < sh_d1) ? sh_d0 : sh_d1;
#pragma unroll
                    for (int off = 16; off >= 1; off >>= 1) {
                        const int ov = __shfl_xor_sync(kFullWarpMask, min_post_sh, off);
                        if (ov < min_post_sh) {
                            min_post_sh = ov;
                        }
                    }
                    u64 m_mask = 0ULL;
                    if (min_post_sh < 99) {
                        const u32 m_lo = __ballot_sync(kFullWarpMask, sh_d0 == min_post_sh);
                        const u32 m_hi = __ballot_sync(
                                             kFullWarpMask,
                                             (lane + 32 < kTileTypes) && (sh_d1 == min_post_sh)
                                         ) &
                            3U;
                        m_mask = static_cast<u64>(m_lo) | (static_cast<u64>(m_hi) << 32U);
                    }
                    if (lane == 0) {
                        ws.cl.post_sh = min_post_sh;
                        ws.cl.min_sh_mask = m_mask;
                    }
                    __syncwarp();

                    if (ws.cl.post_sh < 99 && ws.cl.min_sh_mask != 0ULL) {
                        stage_active = true;
                        const int n_min =
                            __popcll(static_cast<unsigned long long>(ws.cl.min_sh_mask));
                        if (ws.cl.post_sh > 0) {
                            // Pass 2a: s_plus cache + 32-lane parallel ukeire per min-sh discard.
                            auto& uke = ws.u.work.sub.uke;
                            for (int u = lane; u < kTileTypes; u += 32) {
                                if (ws.live_or_unseen[u] > 0 &&
                                    stage2b_detail::h37_face_cnt(ws.cl.slot_h37, u) < 4) {
                                    const int gu = (u >= 27) ? 3 : (u / 9);
                                    const int ur = (gu == 3) ? (u - 27 + 2) : (u - gu * 9);
                                    uke.s_plus[u] =
                                        shanten_word(cfg.tables, ws.cl.bc[gu] + pow5(ur));
                                } else {
                                    uke.s_plus[u] = 0U;
                                }
                            }
                            __syncwarp();

                            u64 d_rem = ws.cl.min_sh_mask;
                            while (d_rem != 0ULL) {
                                const int d = __ffsll(static_cast<long long>(d_rem)) - 1;
                                d_rem &= (d_rem - 1ULL);
                                const int d_rm =
                                    (is_five_type(d) && ws.cl.slot_h37[d] <= 0) ? to_red(d) : d;
                                if (ws.cl.slot_h37[d_rm] > 0) {
                                    const int gd = (d >= 27) ? 3 : (d / 9);
                                    const int sub_r = (gd == 3) ? (d - 27 + 2) : (d - gd * 9);
                                    if (lane < 4) {
                                        const int c_val = (lane == gd)
                                            ? (ws.cl.bc[lane] - pow5(sub_r))
                                            : ws.cl.bc[lane];
                                        uke.dc[lane] = c_val;
                                        uke.dd[lane] = (lane == gd)
                                            ? stage2b_detail::unpack_dp32(
                                                  shanten_word(cfg.tables, c_val)
                                              )
                                            : ws.cl.bd[lane];
                                    }
                                    __syncwarp();
                                    if (lane == 0) {
                                        uke.dd01 = (gd < 2)
                                            ? stage2b_detail::merge_dp32(uke.dd[0], uke.dd[1])
                                            : ws.cl.bd01;
                                    } else if (lane == 1) {
                                        uke.dd23 = (gd >= 2)
                                            ? stage2b_detail::merge_dp32(uke.dd[2], uke.dd[3])
                                            : ws.cl.bd23;
                                    }
                                    __syncwarp();
                                    if (lane < 4) {
                                        if (lane == 0) {
                                            uke.dm_no[0] =
                                                stage2b_detail::merge_dp32(uke.dd[1], uke.dd23);
                                        } else if (lane == 1) {
                                            uke.dm_no[1] =
                                                stage2b_detail::merge_dp32(uke.dd[0], uke.dd23);
                                        } else if (lane == 2) {
                                            uke.dm_no[2] =
                                                stage2b_detail::merge_dp32(uke.dd01, uke.dd[3]);
                                        } else {
                                            uke.dm_no[3] =
                                                stage2b_detail::merge_dp32(uke.dd01, uke.dd[2]);
                                        }
                                    }
                                    __syncwarp();

                                    int d_uk_sum = 0;
                                    for (int u = lane; u < kTileTypes; u += 32) {
                                        const int lu = ws.live_or_unseen[u];
                                        const int cnt_after =
                                            stage2b_detail::h37_face_cnt(ws.cl.slot_h37, u) -
                                            (u == d ? 1 : 0);
                                        if (lu <= 0 || cnt_after >= 4) {
                                            continue;
                                        }
                                        const int gu = (u >= 27) ? 3 : (u / 9);
                                        stage2b_detail::Stage2BShDp32 ug{};
                                        if (u == d) {
                                            ug = ws.cl.bd[gd];
                                        } else if (gu != gd) {
                                            ug = stage2b_detail::unpack_dp32(uke.s_plus[u]);
                                        } else {
                                            const int ur = (gu == 3) ? (u - 27 + 2) : (u - gu * 9);
                                            ug = stage2b_detail::unpack_dp32(
                                                shanten_word(cfg.tables, uke.dc[gu] + pow5(ur))
                                            );
                                        }
                                        const int nsh = stage2b_detail::combine_dp32(
                                                            ug,
                                                            uke.dm_no[gu],
                                                            job_tsets
                                                        ) -
                                            1;
                                        if (nsh < ws.cl.post_sh) {
                                            d_uk_sum += lu;
                                        }
                                    }
#pragma unroll
                                    for (int off = 16; off >= 1; off >>= 1) {
                                        d_uk_sum += __shfl_xor_sync(kFullWarpMask, d_uk_sum, off);
                                    }
                                    if (lane == 0) {
                                        ws.cl.d_uk[d] = static_cast<u16>(d_uk_sum);
                                    }
                                    // Hopper ITS WAR barrier before next d overwrites uke.dc/dd/dm_no.
                                    __syncwarp();
                                }
                            }
                            n_nt = n_min;
                        } else {
                            n_tp = n_min;
                        }
                    }
                } else {
                    // OpenKan / Ankan / Kakan: no discard before draw.
                    if (lane == 0) {
                        ws.cl.post_sh =
                            stage2b_detail::combine_dp32(ws.cl.bd01, ws.cl.bd23, job_tsets) - 1;
                    }
                    __syncwarp();
                    if (ws.cl.post_sh < 99) {
                        stage_active = true;
                        if (ws.cl.post_sh > 0) {
                            int p_uk_sum = 0;
                            for (int u = lane; u < kTileTypes; u += 32) {
                                const int lu = ws.live_or_unseen[u];
                                if (lu <= 0 ||
                                    stage2b_detail::h37_face_cnt(ws.cl.slot_h37, u) >= 4) {
                                    continue;
                                }
                                const int gu = (u >= 27) ? 3 : (u / 9);
                                const int ur = (gu == 3) ? (u - 27 + 2) : (u - gu * 9);
                                const auto ug = stage2b_detail::unpack_dp32(
                                    shanten_word(cfg.tables, ws.cl.bc[gu] + pow5(ur))
                                );
                                const int nsh =
                                    stage2b_detail::combine_dp32(ug, ws.cl.bm_no[gu], job_tsets) -
                                    1;
                                if (nsh < ws.cl.post_sh) {
                                    p_uk_sum += lu;
                                }
                            }
#pragma unroll
                            for (int off = 16; off >= 1; off >>= 1) {
                                p_uk_sum += __shfl_xor_sync(kFullWarpMask, p_uk_sum, off);
                            }
                            if (lane == 0) {
                                ws.cl.post_uk = p_uk_sum;
                            }
                            __syncwarp();
                            n_nt = 1;
                        } else {
                            n_tp = 1;
                        }
                    }
                }
            }
        }

        // Single unified Non-Tenpai Job Evaluator (1 call site of compute_yaku_dist16_v73 + O(1) clamp).
        if (stage_active && n_nt > 0) {
            for (int base_j = 0; base_j < n_nt; base_j += 16) {
                const int batch_n = min_i32_dev(16, n_nt - base_j);
                if (lane < batch_n) {
                    const int j = base_j + lane;
                    int rm_face = -1;
                    int rm_idx = -1;
                    int j_post_sh = 0;
                    int dst_slot = 34;
                    bool job_ok = true;
                    if (stage == 0) {
                        if (j < n_disc_nt) {
                            const int df_j = select_bit64_v73(disc_nt_mask, j);
                            rm_face = df_j;
                            rm_idx = (is_five_type(df_j) && ws.base_h37[df_j] <= 0) ? to_red(df_j)
                                                                                    : df_j;
                            j_post_sh = static_cast<int>(sh_ptr->d_min[df_j]);
                            dst_slot = df_j;
                        } else {
                            j_post_sh = ws.base_sh;
                            dst_slot = 34;
                        }
                    } else if (ws.cl.needs_discard != 0U) {
                        const int dj = select_bit64_v73(ws.cl.min_sh_mask, j);
                        rm_face = dj;
                        rm_idx = (is_five_type(dj) && ws.cl.slot_h37[dj] <= 0) ? to_red(dj) : dj;
                        job_ok = (ws.cl.slot_h37[rm_idx] > 0);
                        j_post_sh = ws.cl.post_sh;
                        dst_slot = dj;
                    } else {
                        j_post_sh = ws.cl.post_sh;
                        dst_slot = 34;
                    }

                    if (job_ok) {
                        i8* const lh = ws.u.work.h37[lane];
                        for (int t = 0; t < kTileTypesWithRed; ++t) {
                            lh[t] = job_base_h37[t];
                        }
                        if (rm_idx >= 0) {
                            lh[rm_idx] = static_cast<i8>(lh[rm_idx] - 1);
                        }
                        YakuDist16V73 yd = compute_yaku_dist16_v73(
                            lh,
                            job_melds,
                            job_mc,
                            job_conc,
                            ws.live_or_unseen,
                            ws.round_wind,
                            ws.actor_sw
                        );
                        clamp_yaku_dist_fast_v73(
                            yd,
                            cfg.tables,
                            ws.cl,
                            rm_face,
                            j_post_sh,
                            job_tsets
                        );
                        const float yr = job_conc ? v73_detail::max_f32(
                                                        menzen_yaku_readiness_v73(yd),
                                                        (ws.can_rii_eventually != 0U) ? 0.5F : 0.0F
                                                    )
                                                  : open_yaku_readiness_v73(yd);
                        ws.u.work.nt_yr[dst_slot] = yr;
                        ws.u.work.nt_ly[dst_slot] =
                            static_cast<u8>(best_likely_yaku_han_v73(yd, job_conc));
                    }
                }
                // Barrier before next chunk overwrites h37[0..15] and before consumer reads nt_yr/nt_ly.
                __syncwarp();
            }
        }

        // Single unified Tenpai Job Evaluator (1 call site of v72_wait_mask_13 + 2-pass yaku_evaluate).
        if (stage_active && n_tp > 0) {
            if (stage == 0) {
                for (int ti = lane; ti < 40; ti += 32) {
                    ws.u.work.tp_rm_to_slot[ti] = 0xFFU;
                }
                __syncwarp();
            }
            if (lane < n_tp && lane < 16) {
                int rm_idx = -1;
                int d_face = -1;
                bool is_fur = false;
                bool job_ok = true;
                i8* const lh = ws.u.work.h37[lane];
                for (int t = 0; t < kTileTypesWithRed; ++t) {
                    lh[t] = job_base_h37[t];
                }
                if (stage == 0) {
                    if (lane < n_disc_tp) {
                        rm_idx = select_bit64_v73(disc_tp_mask, lane);
                        d_face = to_tile_type(rm_idx);
                        ws.u.work.tp_rm_to_slot[rm_idx] = static_cast<u8>(lane);
                        lh[rm_idx] = static_cast<i8>(lh[rm_idx] - 1);
                        is_fur = (((sh_ptr->disc_tenpai_furiten_mask >> static_cast<u32>(d_face)) &
                                   1ULL) != 0ULL) ||
                            (ws.perm_pass_fur != 0U);
                    } else {
                        ws.u.work.tp_rm_to_slot[37] = static_cast<u8>(lane);
                    }
                } else if (ws.cl.needs_discard != 0U) {
                    d_face = select_bit64_v73(ws.cl.min_sh_mask, lane);
                    rm_idx = (is_five_type(d_face) && ws.cl.slot_h37[d_face] <= 0) ? to_red(d_face)
                                                                                   : d_face;
                    job_ok = (ws.cl.slot_h37[rm_idx] > 0);
                    if (job_ok) {
                        lh[rm_idx] = static_cast<i8>(lh[rm_idx] - 1);
                    }
                }

                if (job_ok) {
                    const u64 wm = v72_detail::v72_wait_mask_13(cfg.tables, lh, job_mc);
                    if (stage == 0 && lane >= n_disc_tp) {
                        is_fur =
                            ((wm & ws.own_disc_mask_actor) != 0ULL) || (ws.perm_pass_fur != 0U);
                    } else if (stage > 0) {
                        const u64 riv_after = ws.own_disc_mask_actor |
                            ((ws.cl.needs_discard != 0U) ? (1ULL << static_cast<u32>(d_face))
                                                         : 0ULL);
                        is_fur = ((wm & riv_after) != 0ULL) || (ws.perm_pass_fur != 0U);
                    }
                    eval_tenpai_slot_v73(
                        cfg,
                        ws,
                        lh,
                        job_melds,
                        job_mc,
                        job_conc,
                        wm,
                        is_fur,
                        ws.u.work.sub.ev_slot[lane]
                    );
                }
            }
            __syncwarp();
        }

        // Emit stage outputs.
        if (stage_active) {
            const bool kiriage = ws.sctx.cert_rules.kiriage_mangan;
            const bool hero_is_dlr = ((ws.sctx.actor & 3) == (ws.sctx.dealer & 3));
            if (stage == 0) {
                for (int k = lane; k < ws.n_rows; k += 32) {
                    const std::size_t row_idx = ws.base_row + static_cast<std::size_t>(k);
                    const i8* const drow = views.desc_i8 + row_idx * 16U;
                    const int raw_act = static_cast<int>(drow[0]);
                    if (raw_act < 0 || raw_act >= kNumActionsV71) {
                        continue;
                    }
                    const int d_kind = static_cast<int>(drow[1]);
                    const int d_pri = static_cast<int>(drow[3]);
                    const int d_red = static_cast<int>(drow[4]);

                    if (raw_act == kActionPass || d_kind == token_wire_detail::kKindPass) {
                        const int post_sh = ws.base_sh;
                        const int post_uk = ws.base_uk;
                        const int post_dora = ws.base_dora;
                        const int post_aka = ws.base_aka;
                        float c4 = 0.0F;
                        float c5 = 0.0F;
                        float c8 = 0.0F;
                        float c9 = 0.0F;
                        float c10 = 0.0F;
                        float c13 = 0.0F;
                        if (post_sh <= 0) {
                            const u8 pslot = ws.u.work.tp_rm_to_slot[37];
                            const TenpaiResV73 res =
                                (pslot < 16U) ? ws.u.work.sub.ev_slot[pslot].res : TenpaiResV73{};
                            const bool rii = (ws.actor_riichi != 0U);
                            c4 = rii ? 1.0F : res.dama_yaku_live_frac;
                            c5 = rii ? res.riichi_han_live_avg : res.dama_han_live_avg;
                            const float epts = rii ? res.riichi_exp_win_pts : res.dama_exp_win_pts;
                            c8 = v72_clamp_f32(epts * (1.0F / 16000.0F), 0.0F, 3.0F);
                            c9 = v72_clamp_f32(
                                static_cast<float>(res.n_waits) * (1.0F / 9.0F),
                                0.0F,
                                1.0F
                            );
                            c10 = (res.is_fur != 0U) ? 1.0F : 0.0F;
                            c13 = (ws.wall_rem <= 12)
                                ? ws.ry_tp_2v2
                                : (rii ? res.riichi_ron_rank_gain : res.dama_ron_rank_gain);
                        } else {
                            const float yr = ws.u.work.nt_yr[34];
                            c4 = yr;
                            int est_bp = 0;
                            if (yr > 0.0F) {
                                const int ly = static_cast<int>(ws.u.work.nt_ly[34]);
                                const int est_han = (ly > 0 ? ly : 1) + post_dora + post_aka;
                                c5 =
                                    v72_clamp_f32(static_cast<float>(est_han) * 0.125F, 0.0F, 1.5F);
                                est_bp = yaku_score(est_han, 30, kiriage);
                                const float epts = static_cast<float>(v73_detail::win_pts_from_bp(
                                    est_bp,
                                    hero_is_dlr,
                                    ws.sctx.honba,
                                    ws.sctx.kyotaku
                                ));
                                c8 = v72_clamp_f32(epts * (1.0F / 16000.0F), 0.0F, 3.0F);
                            }
                            c13 = (ws.wall_rem <= 12)
                                ? ws.ry_nt_2v2
                                : est_rank_swing_v73(ws.sctx, ws.iw_pack, ws.pre_rank, est_bp);
                        }
                        store_cand_feat_row_u4(
                            views.out_cand_feat_bf16,
                            row_idx,
                            v72_clamp_f32(
                                stage2b_detail::fdiv_rn(static_cast<float>(7 - post_sh), 7.0F),
                                0.0F,
                                8.0F / 7.0F
                            ),
                            0.0F,
                            v72_clamp_f32(static_cast<float>(post_uk) * (1.0F / 32.0F), 0.0F, 2.0F),
                            0.0F,
                            c4,
                            c5,
                            v72_clamp_f32(static_cast<float>(post_dora) * 0.125F, 0.0F, 1.5F),
                            v72_clamp_f32(static_cast<float>(post_aka) * (1.0F / 3.0F), 0.0F, 1.0F),
                            c8,
                            c9,
                            c10,
                            1.0F,
                            (ws.actor_concealed != 0U) ? 1.0F : 0.0F,
                            c13,
                            0.0F,
                            0.0F
                        );
                        continue;
                    }

                    const bool is_rii_act = is_fused_riichi_action(raw_act) ||
                        d_kind == token_wire_detail::kKindRiichiDiscard;
                    const bool is_disc_act = is_discard_action(raw_act) ||
                        raw_act == kActionTsumogiri || is_rii_act ||
                        d_kind == token_wire_detail::kKindDiscard ||
                        d_kind == token_wire_detail::kKindTsumogiri;
                    if (!is_disc_act) {
                        continue;
                    }

                    int df_e = 0;
                    bool disc_red = false;
                    int rm_idx = -1;
                    bool can_rm = false;
                    resolve_disc_action_v73(
                        raw_act,
                        d_pri,
                        d_red,
                        ws.last_draw,
                        ws.base_h37,
                        df_e,
                        disc_red,
                        rm_idx,
                        can_rm
                    );

                    const int post_dora =
                        max_i32_dev(0, ws.base_dora - static_cast<int>(ws.omote_dora[df_e]));
                    const int post_aka = max_i32_dev(
                        0,
                        ws.base_aka - ((cfg.rules.use_red_fives && disc_red) ? 1 : 0)
                    );
                    const int post_sh = static_cast<int>(sh_ptr->d_min[df_e]);
                    const int post_uk = static_cast<int>(sh_ptr->ukeire_live[df_e]);
                    const float c11 = v72_clamp_f32(1.0F - ws.max_danger_1meld[df_e], 0.0F, 1.0F);
                    float c4 = 0.0F;
                    float c5 = 0.0F;
                    float c8 = 0.0F;
                    float c9 = 0.0F;
                    float c10 = 0.0F;
                    float c13 = 0.0F;
                    float c15 = 0.0F;

                    if (post_sh <= 0) {
                        const bool fur_d =
                            (((sh_ptr->disc_tenpai_furiten_mask >> static_cast<u32>(df_e)) &
                              1ULL) != 0ULL) ||
                            (ws.perm_pass_fur != 0U);
                        TenpaiResV73 res{};
                        if (can_rm) {
                            const u8 tslot = ws.u.work.tp_rm_to_slot[rm_idx];
                            if (tslot < 16U) {
                                res = ws.u.work.sub.ev_slot[tslot].res;
                            }
                        }
                        const bool eff_rii = is_rii_act || (ws.actor_riichi != 0U);
                        c4 = eff_rii ? 1.0F : res.dama_yaku_live_frac;
                        c5 = eff_rii ? res.riichi_han_live_avg : res.dama_han_live_avg;
                        if (eff_rii && c5 <= 0.0F) {
                            c5 = v72_clamp_f32(
                                static_cast<float>(1 + post_dora + post_aka) * 0.125F,
                                0.0F,
                                1.5F
                            );
                        }
                        const float epts = eff_rii ? res.riichi_exp_win_pts : res.dama_exp_win_pts;
                        c8 = v72_clamp_f32(epts * (1.0F / 16000.0F), 0.0F, 3.0F);
                        c9 = v72_clamp_f32(
                            static_cast<float>(res.n_waits) * (1.0F / 9.0F),
                            0.0F,
                            1.0F
                        );
                        c10 = fur_d ? 1.0F : 0.0F;
                        c13 = (ws.wall_rem <= 12)
                            ? ws.ry_tp_2v2
                            : (eff_rii ? res.riichi_ron_rank_gain : res.dama_ron_rank_gain);
                        if (is_rii_act) {
                            c15 = res.delta_ev_rii_minus_dama;
                        } else if (
                            ws.actor_concealed != 0U && ws.actor_riichi == 0U &&
                            ws.riichi_legal != 0U &&
                            ((ws.riichi_tenpai_mask >> static_cast<u32>(df_e)) & 1ULL) != 0ULL
                        ) {
                            c15 = -res.delta_ev_rii_minus_dama;
                        }
                    } else {
                        const float yr = can_rm
                            ? ws.u.work.nt_yr[df_e]
                            : ((ws.actor_concealed != 0U && ws.can_rii_eventually != 0U) ? 0.5F
                                                                                         : 0.0F);
                        c4 = yr;
                        int est_bp = 0;
                        if (yr > 0.0F) {
                            const int ly = can_rm ? static_cast<int>(ws.u.work.nt_ly[df_e]) : 0;
                            const int est_han = (ly > 0 ? ly : 1) + post_dora + post_aka;
                            c5 = v72_clamp_f32(static_cast<float>(est_han) * 0.125F, 0.0F, 1.5F);
                            est_bp = yaku_score(est_han, 30, kiriage);
                            const float epts = static_cast<float>(v73_detail::win_pts_from_bp(
                                est_bp,
                                hero_is_dlr,
                                ws.sctx.honba,
                                ws.sctx.kyotaku
                            ));
                            c8 = v72_clamp_f32(epts * (1.0F / 16000.0F), 0.0F, 3.0F);
                        }
                        c13 = (ws.wall_rem <= 12)
                            ? ws.ry_nt_2v2
                            : est_rank_swing_v73(ws.sctx, ws.iw_pack, ws.pre_rank, est_bp);
                    }

                    store_cand_feat_row_u4(
                        views.out_cand_feat_bf16,
                        row_idx,
                        v72_clamp_f32(
                            stage2b_detail::fdiv_rn(static_cast<float>(7 - post_sh), 7.0F),
                            0.0F,
                            8.0F / 7.0F
                        ),
                        v72_clamp_f32(static_cast<float>(ws.base_sh - post_sh) * 0.5F, -1.0F, 1.5F),
                        v72_clamp_f32(static_cast<float>(post_uk) * (1.0F / 32.0F), 0.0F, 2.0F),
                        v72_clamp_f32(
                            static_cast<float>(post_uk - ws.base_uk) * (1.0F / 32.0F),
                            -2.0F,
                            2.0F
                        ),
                        c4,
                        c5,
                        v72_clamp_f32(static_cast<float>(post_dora) * 0.125F, 0.0F, 1.5F),
                        v72_clamp_f32(static_cast<float>(post_aka) * (1.0F / 3.0F), 0.0F, 1.0F),
                        c8,
                        c9,
                        c10,
                        c11,
                        (ws.actor_concealed != 0U) ? 1.0F : 0.0F,
                        c13,
                        disc_red ? -1.0F : 0.0F,
                        c15
                    );
                }
            } else if (lane == 0) {
                // Stage >= 1: finalize single Claim/Kan row on lane 0 with S_3-invariant key + tie avg.
                const int post_sh = ws.cl.post_sh;
                int best_d = -1;
                int best_d_rm = -1;
                int best_slot = -1;
                u64 best_mask = 0ULL;
                int tie_cnt = 0;
                int post_uk = 0;
                const int n_min = (ws.cl.needs_discard != 0U)
                    ? __popcll(static_cast<unsigned long long>(ws.cl.min_sh_mask))
                    : 0;

                if (ws.cl.needs_discard != 0U) {
                    const bool prefer_yaku = !(post_sh <= 0 && ws.wall_rem <= 12);
                    CallDiscardKeyV73 best_key{};
                    for (int ci = 0; ci < n_min; ++ci) {
                        const int d = select_bit64_v73(ws.cl.min_sh_mask, ci);
                        const int d_rm =
                            (is_five_type(d) && ws.cl.slot_h37[d] <= 0) ? to_red(d) : d;
                        if (ws.cl.slot_h37[d_rm] <= 0) {
                            continue;
                        }
                        const int drop_dora_aka = static_cast<int>(ws.omote_dora[d]) +
                            ((cfg.rules.use_red_fives && d_rm >= kTileTypes) ? 1 : 0);
                        int d_uk = 0;
                        float d_yr = 0.0F;
                        float d_han = 0.0F;
                        bool d_fur = false;
                        if (post_sh <= 0) {
                            if (ci >= 16) {
                                continue;
                            }
                            const TenpaiResV73& tr = ws.u.work.sub.ev_slot[ci].res;
                            d_uk = static_cast<int>(tr.live_waits_total);
                            d_yr = tr.dama_yaku_live_frac;
                            d_han = tr.dama_han_live_avg;
                            d_fur = (tr.is_fur != 0U);
                        } else {
                            d_uk = static_cast<int>(ws.cl.d_uk[d]);
                            d_yr = ws.u.work.nt_yr[d];
                            if (d_yr > 0.0F) {
                                const int d_ly = static_cast<int>(ws.u.work.nt_ly[d]);
                                d_han = static_cast<float>((d_ly > 0 ? d_ly : 1) - drop_dora_aka);
                            }
                        }
                        const int d_tier = prefer_yaku
                            ? ((d_yr > 0.0F) ? ((post_sh <= 0 && d_fur) ? 1 : 2) : 0)
                            : 0;
                        const CallDiscardKeyV73 cand_key{
                            d_tier,
                            d_uk,
                            d_yr,
                            d_han,
                            -drop_dora_aka,
                            v72_clamp_f32(1.0F - ws.max_danger_1meld[d], 0.0F, 1.0F),
                        };
                        const S3Cmp cmp = (best_mask == 0ULL)
                            ? S3Cmp::kBetter
                            : compare_call_discard_v73(cand_key, best_key);
                        if (cmp == S3Cmp::kBetter) {
                            best_key = cand_key;
                            best_mask = 1ULL << static_cast<u32>(d);
                            best_d = d;
                            best_d_rm = d_rm;
                            best_slot = ci;
                            tie_cnt = 1;
                        } else if (cmp == S3Cmp::kTie) {
                            best_mask |= 1ULL << static_cast<u32>(d);
                            ++tie_cnt;
                        }
                    }
                    post_uk = (best_key.ukeire > 0) ? best_key.ukeire : 0;
                } else {
                    best_slot = 0;
                    post_uk = (post_sh <= 0)
                        ? static_cast<int>(ws.u.work.sub.ev_slot[0].res.live_waits_total)
                        : ws.cl.post_uk;
                }

                const int call_dora =
                    v73_detail::count_hand_omote_dora(ws.cl.slot_h37, ws.omote_dora) +
                    ws.cl.meld_omote_dora;
                const int call_aka =
                    v73_detail::count_hand_aka(ws.cl.slot_h37, cfg.rules.use_red_fives) +
                    ws.cl.meld_aka;
                const int post_dora =
                    call_dora - ((best_d >= 0) ? static_cast<int>(ws.omote_dora[best_d]) : 0);
                const int post_aka =
                    call_aka - ((cfg.rules.use_red_fives && best_d_rm >= kTileTypes) ? 1 : 0);

                const int safe_f = (ws.cl.needs_discard != 0U)
                    ? best_d
                    : static_cast<int>(ws.cl.kan_disc_danger_face);
                const float c11 = (safe_f >= 0 && safe_f < kTileTypes)
                    ? v72_clamp_f32(1.0F - ws.max_danger_1meld[safe_f], 0.0F, 1.0F)
                    : 1.0F;

                float c4 = 0.0F;
                float c5 = 0.0F;
                float c6 = s3_avg_dora_c6(post_dora, 1);
                float c7 = s3_avg_aka_c7(post_aka, 1);
                float c8 = 0.0F;
                float c9 = 0.0F;
                float c10 = 0.0F;
                float c13 = 0.0F;
                if (post_sh <= 0) {
                    if (ws.cl.needs_discard != 0U && tie_cnt > 1) {
                        CallTieAvgAccV73 acc{};
                        for (int ci = 0; ci < n_min && ci < 16; ++ci) {
                            const int d = select_bit64_v73(ws.cl.min_sh_mask, ci);
                            if (((best_mask >> static_cast<u32>(d)) & 1ULL) == 0ULL) {
                                continue;
                            }
                            const int d_rm =
                                (is_five_type(d) && ws.cl.slot_h37[d] <= 0) ? to_red(d) : d;
                            const TenpaiResV73& res = ws.u.work.sub.ev_slot[ci].res;
                            const int pd = call_dora - static_cast<int>(ws.omote_dora[d]);
                            const int pa = call_aka -
                                ((cfg.rules.use_red_fives && d_rm >= kTileTypes) ? 1 : 0);
                            const float c8_d =
                                v72_clamp_f32(res.dama_exp_win_pts * (1.0F / 16000.0F), 0.0F, 3.0F);
                            const float c9_d = v72_clamp_f32(
                                static_cast<float>(res.n_waits) * (1.0F / 9.0F),
                                0.0F,
                                1.0F
                            );
                            const float c13_d =
                                (ws.wall_rem <= 12) ? ws.ry_tp_2v2 : res.dama_ron_rank_gain;
                            acc.add(
                                pd,
                                pa,
                                res.dama_yaku_live_frac,
                                res.dama_han_live_avg,
                                c8_d,
                                c9_d,
                                res.is_fur != 0U,
                                c13_d
                            );
                        }
                        acc.finalize(c4, c5, c6, c7, c8, c9, c10, c13);
                    } else {
                        TenpaiResV73 res{};
                        if (best_slot >= 0) {
                            res = ws.u.work.sub.ev_slot[best_slot].res;
                        }
                        const bool eff_rii = (ws.cl.post_conc != 0U) && (ws.actor_riichi != 0U);
                        c4 = eff_rii ? 1.0F : res.dama_yaku_live_frac;
                        c5 = eff_rii ? res.riichi_han_live_avg : res.dama_han_live_avg;
                        const float epts = eff_rii ? res.riichi_exp_win_pts : res.dama_exp_win_pts;
                        c8 = v72_clamp_f32(epts * (1.0F / 16000.0F), 0.0F, 3.0F);
                        c9 = v72_clamp_f32(
                            static_cast<float>(res.n_waits) * (1.0F / 9.0F),
                            0.0F,
                            1.0F
                        );
                        c10 = (res.is_fur != 0U) ? 1.0F : 0.0F;
                        c13 = (ws.wall_rem <= 12)
                            ? ws.ry_tp_2v2
                            : (eff_rii ? res.riichi_ron_rank_gain : res.dama_ron_rank_gain);
                    }
                } else {
                    if (ws.cl.needs_discard != 0U && tie_cnt > 1) {
                        int sum_dora = 0;
                        int sum_aka = 0;
                        u64 bm = best_mask;
                        while (bm != 0ULL) {
                            const int d = __ffsll(static_cast<long long>(bm)) - 1;
                            bm &= (bm - 1ULL);
                            const int d_rm =
                                (is_five_type(d) && ws.cl.slot_h37[d] <= 0) ? to_red(d) : d;
                            sum_dora += call_dora - static_cast<int>(ws.omote_dora[d]);
                            sum_aka += call_aka -
                                ((cfg.rules.use_red_fives && d_rm >= kTileTypes) ? 1 : 0);
                        }
                        c6 = s3_avg_dora_c6(sum_dora, tie_cnt);
                        c7 = s3_avg_aka_c7(sum_aka, tie_cnt);
                    }
                    const int nt_idx = (ws.cl.needs_discard != 0U) ? best_d : 34;
                    const float yr = (nt_idx >= 0) ? ws.u.work.nt_yr[nt_idx] : 0.0F;
                    c4 = yr;
                    int est_bp = 0;
                    if (yr > 0.0F) {
                        const int ly =
                            (nt_idx >= 0) ? static_cast<int>(ws.u.work.nt_ly[nt_idx]) : 0;
                        const int est_han = (ly > 0 ? ly : 1) + post_dora + post_aka;
                        c5 = v72_clamp_f32(static_cast<float>(est_han) * 0.125F, 0.0F, 1.5F);
                        est_bp = yaku_score(est_han, 30, kiriage);
                        const float epts = static_cast<float>(v73_detail::win_pts_from_bp(
                            est_bp,
                            hero_is_dlr,
                            ws.sctx.honba,
                            ws.sctx.kyotaku
                        ));
                        c8 = v72_clamp_f32(epts * (1.0F / 16000.0F), 0.0F, 3.0F);
                    }
                    c13 = (ws.wall_rem <= 12)
                        ? ws.ry_nt_2v2
                        : est_rank_swing_v73(ws.sctx, ws.iw_pack, ws.pre_rank, est_bp);
                }

                if (emit_cf) {
                    const std::size_t row_idx = ws.base_row + static_cast<std::size_t>(ws.cl.row_k);
                    store_cand_feat_row_u4(
                        views.out_cand_feat_bf16,
                        row_idx,
                        v72_clamp_f32(
                            stage2b_detail::fdiv_rn(static_cast<float>(7 - post_sh), 7.0F),
                            0.0F,
                            8.0F / 7.0F
                        ),
                        v72_clamp_f32(static_cast<float>(ws.base_sh - post_sh) * 0.5F, -1.0F, 1.5F),
                        v72_clamp_f32(static_cast<float>(post_uk) * (1.0F / 32.0F), 0.0F, 2.0F),
                        v72_clamp_f32(
                            static_cast<float>(post_uk - ws.base_uk) * (1.0F / 32.0F),
                            -2.0F,
                            2.0F
                        ),
                        c4,
                        c5,
                        c6,
                        c7,
                        c8,
                        c9,
                        c10,
                        c11,
                        (ws.cl.post_conc != 0U) ? 1.0F : 0.0F,
                        c13,
                        (ws.cl.is_red_call != 0U) ? 1.0F : 0.0F,
                        0.0F
                    );
                }

                const int act_c = ws.cl.act_id;
                const bool is_claim_call =
                    (act_c == kActionPon || act_c == kActionPonRed || act_c == kActionOpenKan ||
                     is_chi_action(act_c));
                if (is_claim_call) {
                    ws.any_claim = 1U;
                    if (c8 > ws.best_claim_exp) {
                        ws.best_claim_exp = c8;
                    }
                    if (c5 > ws.best_claim_han) {
                        ws.best_claim_han = c5;
                    }
                    const float da =
                        clampf_v73(static_cast<float>(post_dora + post_aka) * 0.125F, 0.0F, 2.0F);
                    if (da > ws.best_claim_da) {
                        ws.best_claim_da = da;
                    }
                    u64 bm = best_mask;
                    while (bm != 0ULL) {
                        const int bd = __ffsll(static_cast<long long>(bm)) - 1;
                        bm &= (bm - 1ULL);
                        if (bd >= 0 && bd < kTileTypes && c8 > ws.best_claim_exp_by_d[bd]) {
                            ws.best_claim_exp_by_d[bd] = c8;
                        }
                    }
                }
            }
        }
        // Hopper ITS WAR barrier before next stage overwrites ws.cl / ws.u.work,
        // and RAW barrier before Phase 3 reads ws.any_claim / ws.best_claim_*.
        __syncwarp();
    }

    if (views.out_tok_ext_bf16 != nullptr && ws.any_claim != 0U) {
        u16* const ext_g = views.out_tok_ext_bf16 +
            static_cast<std::size_t>(game) * static_cast<std::size_t>(kV73TokExtFloats);
        for (int f = lane; f < kTileTypes; f += 32) {
            const float ce = ws.best_claim_exp_by_d[f];
            if (ce > 0.0F) {
                ext_g[f * kV73TokExtCols + 15] = f2bf(ce);
            }
        }
        if (lane == 0) {
            u16* const r38 = ext_g + 38 * kV73TokExtCols;
            r38[6] = f2bf(ws.best_claim_exp);
            r38[7] = f2bf(ws.best_claim_han);
            r38[8] = f2bf(ws.best_claim_da);
        }
    }
}

struct alignas(16) V73ReadingWarpScratch {
    u64 cw[kPlayers];
    u16 melds[kPlayers][kMaxMelds];
    u8 hand[kPlayers][kTileTypes];
    u8 hand_red_mask[kPlayers];
    u8 wall_bag[kTileTypes];
    u8 unseen_bag[kTileTypes];
    u8 dora_mult[kTileTypes];
    u8 mc[kPlayers];
    u8 furiten[kPlayers];
    u8 riichi[kPlayers];
    u8 concealed[kPlayers];
    i8 opp_sh[3];
    u8 opp_dora[3];
    u8 opp_red[3];
    u16 opp_wait_live[3];
    int actor;
};

static_assert(sizeof(V73ReadingWarpScratch) % 16U == 0U, "V73ReadingWarpScratch 16B alignment");
static_assert(
    static_cast<std::size_t>(kV73LightWarps) * sizeof(V73ReadingWarpScratch) <= 48U * 1024U,
    "V73ReadingWarpScratch SMEM budget"
);

// Kernel 5: Dense ReadingTarget ground truth extractor ([B, 3, 8] opp-seat + [B, 34, 3] tile).
// Exact channel match to `hydra3_tpu/hydra3_tpu/rl_loss.py:1147-1208` and `mahcu_tpu_wire.hpp`:
//   - opp[o, 0]     = tenpai (0/1)
//   - opp[o, 1..4]  = 4-class one-hot of clamp(opp_shanten, 0, 3)
//   - opp[o, 5]     = dama_tenpai (tenpai && !riichi && concealed)
//   - opp[o, 6]     = clamp01((opp_dora + opp_red) / 8.0)
//   - opp[o, 7]     = !furiten ? clamp01(opp_wait_live / 32.0) : 0.0
//   - tile[f, 0]    = any_nf ? clamp01(max_dora_wait / 8.0) : 0.0
//   - tile[f, 1]    = any_riichi_wait (0/1)
//   - tile[f, 2]    = any_dama_wait (0/1)
template <bool kFromFast>
__global__ void __launch_bounds__(kV73LightThreads, 4) v73_reading_targets_kernel(
    fast::DeviceBatch batch,
    const State* MAHCU_RESTRICT states,
    PacketV73Config cfg,
    PacketV73Views views,
    bool fact_a
) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int game = static_cast<int>(blockIdx.x) * kV73LightWarps + warp_in_blk;
    if (game >= cfg.games ||
        (views.out_reading_opp_f32 == nullptr && views.out_reading_tile_f32 == nullptr)) {
        return;
    }

    __shared__ alignas(16) unsigned char
        raw_smem[static_cast<std::size_t>(kV73LightWarps) * sizeof(V73ReadingWarpScratch)];
    auto& ws = *reinterpret_cast<V73ReadingWarpScratch*>(
        raw_smem + static_cast<std::size_t>(warp_in_blk) * sizeof(V73ReadingWarpScratch)
    );

    for (int f = lane; f < kTileTypes; f += 32) {
        ws.wall_bag[f] = 0U;
        ws.unseen_bag[f] = 0U;
        ws.dora_mult[f] = 0U;
    }
    __syncwarp();

    if constexpr (kFromFast) {
        (void)states;
        if (lane < kPlayers * kMaxMelds) {
            ws.melds[lane >> 2][lane & 3] = batch.melds[fast::aosoa_idx(game, 16, lane)];
        }
        if (lane < kPlayers) {
            const int p = lane;
            const u32 hm = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandM0 + p)];
            const u32 hp = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandP0 + p)];
            const u32 hs = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandS0 + p)];
            const u32 hz = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandZ0 + p)];
            for (int r = 0; r < 9; ++r) {
                ws.hand[p][r] = static_cast<u8>((hm >> static_cast<u32>(r * 3)) & 7U);
                ws.hand[p][9 + r] = static_cast<u8>((hp >> static_cast<u32>(r * 3)) & 7U);
                ws.hand[p][18 + r] = static_cast<u8>((hs >> static_cast<u32>(r * 3)) & 7U);
            }
            for (int h = 0; h < 7; ++h) {
                ws.hand[p][27 + h] = static_cast<u8>((hz >> static_cast<u32>(h * 3)) & 7U);
            }
            ws.hand_red_mask[p] = static_cast<u8>((hz >> 21U) & 7U);
            ws.mc[p] = static_cast<u8>((hz >> 24U) & 7U);
            u64 cw = fast::fast_can_win_mask(cfg.tables, hm, hp, hs, hz);
            if (ws.mc[p] == 0U) {
                cw |= v72_detail::v72_kokushi_wait_mask(hm, hp, hs, hz);
            }
            ws.cw[p] = cw;
        }
        if (lane == 0) {
            const u32 f0 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kFlags0)];
            const u32 f1 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kFlags1)];
            const u32 rp = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kRoundPack)];
            ws.actor = static_cast<int>((f1 >> 8U) & 3U);
            for (int p = 0; p < kPlayers; ++p) {
                ws.furiten[p] =
                    (((f0 >> static_cast<u32>(16 + p)) | (f0 >> static_cast<u32>(20 + p))) & 1U)
                    ? 1U
                    : 0U;
                ws.riichi[p] = static_cast<u8>((f0 >> static_cast<u32>(p)) & 1U);
                ws.concealed[p] = static_cast<u8>((f0 >> static_cast<u32>(24 + p)) & 1U);
            }
            const int nd = static_cast<int>(static_cast<i8>(rp & 0xFFU));
            const int ld = static_cast<int>(static_cast<i8>((rp >> 8U) & 0xFFU));
            const int n_kan_doras = static_cast<int>((rp >> 24U) & 7U);
            const int n_dora = revealed_omote_dora_count(n_kan_doras, cfg.rules.enable_kan_dora);
            int total_kans = 0;
            for (int p = 0; p < kPlayers; ++p) {
                const u32 hz_p =
                    batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandZ0 + p)];
                total_kans += static_cast<int>((hz_p >> 27U) & 7U);
            }
            if (total_kans > kMaxKansPerRound) {
                total_kans = kMaxKansPerRound;
            }
            const int wall_rem = clamp_int(nd - ld + 1, 0, 70);
            const u8* const dk = batch.deck + fast::deck_idx(game, 0);
            const int raw_hi = (dk[kDeckPerSeatFlagOff] != 0U) ? kFirstDrawIndex : nd;
            const int hi_ix = (raw_hi < kPhysicalTiles) ? raw_hi : (kPhysicalTiles - 1);
            int live_left = wall_rem;
            for (int ix = hi_ix; ix >= 0; --ix) {
                if (!deck_slot_is_unseen(
                        ix,
                        hi_ix,
                        n_kan_doras,
                        total_kans,
                        cfg.rules.enable_kan_dora
                    )) {
                    continue;
                }
                const int tile = static_cast<int>(dk[ix]);
                if (tile >= 0 && tile < kTileTypesWithRed) {
                    const int tf = to_tile_type(tile);
                    ws.unseen_bag[tf] = static_cast<u8>(ws.unseen_bag[tf] + 1U);
                    if (ix >= ld && live_left > 0) {
                        ws.wall_bag[tf] = static_cast<u8>(ws.wall_bag[tf] + 1U);
                        --live_left;
                    }
                }
            }
            const fast::ColdMeta& cm = batch.cold[game];
            for (int d = 0; d < n_dora; ++d) {
                const int di = static_cast<int>(cm.dora_indicators[d]);
                if (di >= 0 && di < kTileTypesWithRed) {
                    const int df = v72_detail::dora_next_face(to_tile_type(di));
                    ws.dora_mult[df] = static_cast<u8>(ws.dora_mult[df] + 1U);
                }
            }
        }
    } else {
        (void)batch;
        const State& st = states[game];
        if (lane < kPlayers * kMaxMelds) {
            ws.melds[lane >> 2][lane & 3] = st.players.melds[lane >> 2][lane & 3];
        }
        if (lane < kPlayers) {
            const int p = lane;
            u32 hm = 0U;
            u32 hp = 0U;
            u32 hs = 0U;
            u32 hz = 0U;
            u32 sm = 0U;
            u32 sp = 0U;
            u32 ss = 0U;
            for (int r = 0; r < 9; ++r) {
                const u32 cm_v = static_cast<u32>(st.players.hand[p][r]);
                const u32 cp_v = static_cast<u32>(st.players.hand[p][9 + r]);
                const u32 cs_v = static_cast<u32>(st.players.hand[p][18 + r]);
                ws.hand[p][r] = static_cast<u8>(cm_v);
                ws.hand[p][9 + r] = static_cast<u8>(cp_v);
                ws.hand[p][18 + r] = static_cast<u8>(cs_v);
                hm |= cm_v << static_cast<u32>(r * 3);
                hp |= cp_v << static_cast<u32>(r * 3);
                hs |= cs_v << static_cast<u32>(r * 3);
                sm += cm_v;
                sp += cp_v;
                ss += cs_v;
            }
            for (int h = 0; h < 7; ++h) {
                const u32 cz_v = static_cast<u32>(st.players.hand[p][27 + h]);
                ws.hand[p][27 + h] = static_cast<u8>(cz_v);
                hz |= cz_v << static_cast<u32>(h * 3);
            }
            ws.hand_red_mask[p] = static_cast<u8>(
                ((st.players.hand_with_red[p][34] > 0) ? 1U : 0U) |
                ((st.players.hand_with_red[p][35] > 0) ? 2U : 0U) |
                ((st.players.hand_with_red[p][36] > 0) ? 4U : 0U)
            );
            ws.mc[p] = static_cast<u8>(st.players.meld_counts[p]);
            ws.furiten[p] = is_furiten(st.players, p) ? 1U : 0U;
            ws.riichi[p] = st.players.riichi[p] ? 1U : 0U;
            ws.concealed[p] = st.players.is_hand_concealed[p] ? 1U : 0U;
            const u32 hm_p = hm | (sm << 27U);
            const u32 hp_p = hp | (sp << 27U);
            const u32 hs_p = hs | (ss << 27U);
            u64 cw = fast::fast_can_win_mask(cfg.tables, hm_p, hp_p, hs_p, hz);
            if (ws.mc[p] == 0U) {
                cw |= v72_detail::v72_kokushi_wait_mask(hm_p, hp_p, hs_p, hz);
            }
            ws.cw[p] = cw;
        }
        if (lane == 0) {
            ws.actor = clamp_int(static_cast<int>(st.current_player), 0, kPlayers - 1);
            const int ld = static_cast<int>(st.round.last_deck_ix);
            const int nd = static_cast<int>(st.round.next_deck_ix);
            const int n_kan_doras = static_cast<int>(st.round.n_kan_doras);
            const int n_dora = revealed_omote_dora_count(n_kan_doras, cfg.rules.enable_kan_dora);
            int total_kans = 0;
            for (int p = 0; p < kPlayers; ++p) {
                total_kans += static_cast<int>(st.players.n_kan[p]);
            }
            if (total_kans > kMaxKansPerRound) {
                total_kans = kMaxKansPerRound;
            }
            const int wall_rem = clamp_int(nd - ld + 1, 0, 70);
            const int raw_hi = (st.round.per_seat_queues != 0U) ? kFirstDrawIndex : nd;
            const int hi_ix = (raw_hi < kPhysicalTiles) ? raw_hi : (kPhysicalTiles - 1);
            int live_left = wall_rem;
            for (int ix = hi_ix; ix >= 0; --ix) {
                if (!deck_slot_is_unseen(
                        ix,
                        hi_ix,
                        n_kan_doras,
                        total_kans,
                        cfg.rules.enable_kan_dora
                    )) {
                    continue;
                }
                const int tile = static_cast<int>(st.round.deck[ix]);
                if (tile >= 0 && tile < kTileTypesWithRed) {
                    const int tf = to_tile_type(tile);
                    ws.unseen_bag[tf] = static_cast<u8>(ws.unseen_bag[tf] + 1U);
                    if (ix >= ld && live_left > 0) {
                        ws.wall_bag[tf] = static_cast<u8>(ws.wall_bag[tf] + 1U);
                        --live_left;
                    }
                }
            }
            for (int d = 0; d < n_dora; ++d) {
                const int di = static_cast<int>(st.round.dora_indicators[d]);
                if (di >= 0 && di < kTileTypesWithRed) {
                    const int df = v72_detail::dora_next_face(to_tile_type(di));
                    ws.dora_mult[df] = static_cast<u8>(ws.dora_mult[df] + 1U);
                }
            }
        }
    }
    __syncwarp();

    const int actor = ws.actor;
    if (lane < 3) {
        const int o = lane;
        const int op = (actor + 1 + o) & 3;
        const int opp_sh =
            opp_shanten_v73_dev(cfg.tables, ws.hand[op], static_cast<int>(ws.mc[op]));
        int opp_dora = 0;
        int wait_live = 0;
        const u64 wm = ws.cw[op];
        for (int f = 0; f < kTileTypes; ++f) {
            opp_dora += static_cast<int>(ws.hand[op][f]) * static_cast<int>(ws.dora_mult[f]);
            if (((wm >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                wait_live += static_cast<int>(fact_a ? ws.unseen_bag[f] : ws.wall_bag[f]);
            }
        }
        int red_cnt = __popc(static_cast<u32>(ws.hand_red_mask[op]) & 7U);
        const int op_mc = static_cast<int>(ws.mc[op]);
        for (int m = 0; m < op_mc && m < kMaxMelds; ++m) {
            const u16 mw = ws.melds[op][m];
            if (meld_is_empty(mw)) {
                continue;
            }
            const int tf = meld_target_type(mw);
            if (meld_is_chi(mw)) {
                const int lo = clamp_int(tf - chi_index(meld_action(mw)), 0, 31);
                opp_dora += static_cast<int>(ws.dora_mult[lo]) +
                    static_cast<int>(ws.dora_mult[lo + 1]) + static_cast<int>(ws.dora_mult[lo + 2]);
            } else if (tf >= 0 && tf < kTileTypes) {
                opp_dora += (meld_is_kan(mw) ? 4 : 3) * static_cast<int>(ws.dora_mult[tf]);
            }
            if (cfg.rules.use_red_fives && meld_contains_red(mw)) {
                ++red_cnt;
            }
        }
        ws.opp_sh[o] = static_cast<i8>(opp_sh);
        ws.opp_dora[o] = static_cast<u8>(opp_dora);
        ws.opp_red[o] = static_cast<u8>(red_cnt);
        ws.opp_wait_live[o] = static_cast<u16>(wait_live);

        if (views.out_reading_opp_f32 != nullptr) {
            float* const dst_o = views.out_reading_opp_f32 +
                (static_cast<std::size_t>(game) * 3U + static_cast<std::size_t>(o)) *
                    static_cast<std::size_t>(kV73ReadingOppCols);
            const bool tenpai = (wm != 0ULL);
            const bool fur = (ws.furiten[op] != 0U);
            // Direct comparisons avoid a CUDA 12.9 ptxas sm_90a VIMNMX.RELU+FSEL predicate
            // inversion bug that inverted (clamp_int(opp_sh, 0, 3) == 3).
            dst_o[0] = tenpai ? 1.0F : 0.0F;
            dst_o[1] = (opp_sh <= 0) ? 1.0F : 0.0F;
            dst_o[2] = (opp_sh == 1) ? 1.0F : 0.0F;
            dst_o[3] = (opp_sh == 2) ? 1.0F : 0.0F;
            dst_o[4] = (opp_sh >= 3) ? 1.0F : 0.0F;
            dst_o[5] = (tenpai && ws.riichi[op] == 0U && ws.concealed[op] != 0U) ? 1.0F : 0.0F;
            dst_o[6] = clamp01(static_cast<float>(opp_dora + red_cnt) * 0.125F);
            dst_o[7] = !fur ? clamp01(static_cast<float>(wait_live) * (1.0F / 32.0F)) : 0.0F;
        }
    }
    __syncwarp();

    if (views.out_reading_tile_f32 != nullptr) {
        const int o0 = (actor + 1) & 3;
        const int o1 = (actor + 2) & 3;
        const int o2 = (actor + 3) & 3;
        const int dr0 = static_cast<int>(ws.opp_dora[0]) + static_cast<int>(ws.opp_red[0]);
        const int dr1 = static_cast<int>(ws.opp_dora[1]) + static_cast<int>(ws.opp_red[1]);
        const int dr2 = static_cast<int>(ws.opp_dora[2]) + static_cast<int>(ws.opp_red[2]);
        float* const dst_t = views.out_reading_tile_f32 +
            static_cast<std::size_t>(game) * static_cast<std::size_t>(kTileTypes) *
                static_cast<std::size_t>(kV73ReadingTileCols);
        for (int f = lane; f < kTileTypes; f += 32) {
            const u64 fb = 1ULL << static_cast<u32>(f);
            const bool bw0 = (ws.cw[o0] & fb) != 0ULL;
            const bool bw1 = (ws.cw[o1] & fb) != 0ULL;
            const bool bw2 = (ws.cw[o2] & fb) != 0ULL;
            const bool nf0 = bw0 && (ws.furiten[o0] == 0U);
            const bool nf1 = bw1 && (ws.furiten[o1] == 0U);
            const bool nf2 = bw2 && (ws.furiten[o2] == 0U);
            int max_dw = 0;
            if (nf0 && dr0 > max_dw) {
                max_dw = dr0;
            }
            if (nf1 && dr1 > max_dw) {
                max_dw = dr1;
            }
            if (nf2 && dr2 > max_dw) {
                max_dw = dr2;
            }
            const bool any_rii_w = (bw0 && ws.riichi[o0] != 0U) || (bw1 && ws.riichi[o1] != 0U) ||
                (bw2 && ws.riichi[o2] != 0U);
            const bool any_dama_w = (bw0 && ws.riichi[o0] == 0U && ws.concealed[o0] != 0U) ||
                (bw1 && ws.riichi[o1] == 0U && ws.concealed[o1] != 0U) ||
                (bw2 && ws.riichi[o2] == 0U && ws.concealed[o2] != 0U);
            dst_t[f * kV73ReadingTileCols + 0] =
                (nf0 || nf1 || nf2) ? clamp01(static_cast<float>(max_dw) * 0.125F) : 0.0F;
            dst_t[f * kV73ReadingTileCols + 1] = any_rii_w ? 1.0F : 0.0F;
            dst_t[f * kV73ReadingTileCols + 2] = any_dama_w ? 1.0F : 0.0F;
        }
    }
}

template <bool kFromFast>
void launch_packet_v73_public_impl(
    const fast::DeviceBatch& batch,
    const State* states,
    const PacketV73Config& cfg,
    const PacketV73Views& views,
    const ShantenOutV71* shanten_opt,
    const i32* event_lens_opt,
    void* stream
) {
    if (cfg.games <= 0) {
        return;
    }
    auto* const s = static_cast<cudaStream_t>(stream);
    const unsigned int light_blocks =
        (static_cast<unsigned int>(cfg.games) + static_cast<unsigned int>(kV73LightWarps) - 1U) /
        static_cast<unsigned int>(kV73LightWarps);
    const unsigned int heavy_blocks =
        (static_cast<unsigned int>(cfg.games) + static_cast<unsigned int>(kV73HeavyWarps) - 1U) /
        static_cast<unsigned int>(kV73HeavyWarps);

    if (views.out_tok_ext_bf16 != nullptr) {
        v73_tok_ext_public_kernel<kFromFast>
            <<<light_blocks, kV73LightThreads, 0, s>>>(batch, states, cfg, views, event_lens_opt);
        v73_tok_ext_priv_kernel<kFromFast>
            <<<heavy_blocks, kV73HeavyThreads, 0, s>>>(batch, states, cfg, views, shanten_opt);
    }
    if (views.out_cand_feat_bf16 != nullptr ||
        (views.out_tok_ext_bf16 != nullptr && views.desc_i8 != nullptr)) {
        if (shanten_opt != nullptr && views.out_tok_ext_bf16 != nullptr) {
            v73_cand_feat_kernel<kFromFast, true>
                <<<heavy_blocks, kV73HeavyThreads, 0, s>>>(batch, states, cfg, views, shanten_opt);
        } else {
            v73_cand_feat_kernel<kFromFast, false>
                <<<heavy_blocks, kV73HeavyThreads, 0, s>>>(batch, states, cfg, views, shanten_opt);
        }
    }
    if (cfg.emit_reading_targets &&
        (views.out_reading_opp_f32 != nullptr || views.out_reading_tile_f32 != nullptr)) {
        const bool fact_a =
            cfg.meta.privq_factorization_a || get_packet_v72_priv_factorization_a_tls();
        v73_reading_targets_kernel<kFromFast>
            <<<light_blocks, kV73LightThreads, 0, s>>>(batch, states, cfg, views, fact_a);
    }
    if (cfg.enable_s3_equiv && views.tok_v72_pub_bf16 != nullptr) {
        launch_packet_v73_sanitize_s3(cfg.games, views.tok_v72_pub_bf16, stream);
    }
}

}  // namespace

void launch_packet_v73_sanitize_s3(int games, u16* tok_v72_pub_bf16, void* stream) {
    if (games <= 0 || tok_v72_pub_bf16 == nullptr) {
        return;
    }
    const unsigned int blocks =
        (static_cast<unsigned int>(games) + static_cast<unsigned int>(kV73LightWarps) - 1U) /
        static_cast<unsigned int>(kV73LightWarps);
    v73_sanitize_s3_kernel<<<blocks, kV73LightThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        games,
        tok_v72_pub_bf16
    );
}

void launch_packet_v73_public_fast_ex(
    const fast::DeviceBatch& batch,
    const PacketV73Config& cfg,
    const PacketV73Views& views,
    const ShantenOutV71* shanten_opt,
    const i32* event_lens_opt,
    void* stream
) {
    launch_packet_v73_public_impl<true>(
        batch,
        nullptr,
        cfg,
        views,
        shanten_opt,
        event_lens_opt,
        stream
    );
}

void launch_packet_v73_public_state_ex(
    const State* states,
    const PacketV73Config& cfg,
    const PacketV73Views& views,
    const ShantenOutV71* shanten_opt,
    const i32* event_lens_opt,
    void* stream
) {
    launch_packet_v73_public_impl<false>(
        fast::DeviceBatch{},
        states,
        cfg,
        views,
        shanten_opt,
        event_lens_opt,
        stream
    );
}

void launch_packet_v73_public_fast(
    const fast::DeviceBatch& batch,
    const PacketV73Config& cfg,
    const PacketV73Views& views,
    void* stream
) {
    launch_packet_v73_public_impl<true>(batch, nullptr, cfg, views, nullptr, nullptr, stream);
}

void launch_packet_v73_public_state(
    const State* states,
    const PacketV73Config& cfg,
    const PacketV73Views& views,
    void* stream
) {
    launch_packet_v73_public_impl<false>(
        fast::DeviceBatch{},
        states,
        cfg,
        views,
        nullptr,
        nullptr,
        stream
    );
}

}  // namespace mahcu::cuda_detail
