// Device helper that rebuilds one injected opponent's SWAR hand, wait mask,
// tenpai bit, furiten bits, and river masks inside one belief world.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "../detail/swar_helpers.cuh"
#include "../fast_state.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/search_primitives.hpp"
#include "mahcu/tables.hpp"

namespace mahcu::cuda_detail {

__device__ __forceinline__ void rebuild_injected_opponent(
    fast::DeviceBatch batch,
    Tables tables,
    int k,
    int hero,
    int rel,
    const BeliefWorldInjectViews& v,
    bool has_tgt,
    bool kan_decl,
    int ttype,
    u32& hi_word,
    u32& flags0,
    u32& cold_act,
    u32& opp_kokushi_tgt_mask
) noexcept {
    const int opp = (hero + rel) & 3;
    const std::size_t h_off =
        (static_cast<std::size_t>(k) * 3U + static_cast<std::size_t>(rel - 1)) * 34U;
    const std::size_t a_off =
        (static_cast<std::size_t>(k) * 3U + static_cast<std::size_t>(rel - 1)) * 3U;
    const std::uint8_t* const cnt = v.opp_hands_3x34 + h_off;
    const std::uint8_t* const aka = v.opp_aka_3x3 + a_off;

    u32 hm = 0U, hp = 0U, hs = 0U, hz = 0U;
    u32 sm = 0U, sp = 0U, ss = 0U;
#pragma unroll
    for (int r = 0; r < 9; ++r) {
        const u32 cm = static_cast<u32>(cnt[r]) & 7U;
        const u32 cp = static_cast<u32>(cnt[9 + r]) & 7U;
        const u32 cs = static_cast<u32>(cnt[18 + r]) & 7U;
        hm |= cm << static_cast<u32>(r * 3);
        hp |= cp << static_cast<u32>(r * 3);
        hs |= cs << static_cast<u32>(r * 3);
        sm += cm;
        sp += cp;
        ss += cs;
    }
    hm |= (sm & 31U) << 27U;
    hp |= (sp & 31U) << 27U;
    hs |= (ss & 31U) << 27U;
#pragma unroll
    for (int h = 0; h < 7; ++h) {
        hz |= (static_cast<u32>(cnt[27 + h]) & 7U) << static_cast<u32>(h * 3);
    }
    const u32 old_hz = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandZ0 + opp)];
    const u32 keep_melds = old_hz & (0x3FU << 24U);  // bits 24..26 meld_count, 27..29 n_kan
    const u32 aka_bits = ((static_cast<u32>(aka[0]) & 1U) << 21U) |
        ((static_cast<u32>(aka[1]) & 1U) << 22U) | ((static_cast<u32>(aka[2]) & 1U) << 23U);
    hz |= aka_bits | keep_melds;

    batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandM0 + opp)] = hm;
    batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandP0 + opp)] = hp;
    batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandS0 + opp)] = hs;
    batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandZ0 + opp)] = hz;

    u64 cw = swar::fast_can_win_mask(tables, hm, hp, hs, hz);
    const u32 n_meld = (keep_melds >> 24U) & 7U;
    if (n_meld == 0U) {
        const u64 kok_cw = kokushi_wait_mask_swar(hm, hp, hs, hz);
        cw |= kok_cw;
        if (has_tgt && ((kok_cw >> static_cast<u32>(ttype)) & 1ULL) != 0ULL) {
            opp_kokushi_tgt_mask |= 1U << static_cast<u32>(rel - 1);
        }
    }
    batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kCanWinLo0 + opp)] =
        static_cast<u32>(cw & 0xFFFFFFFFULL);
    const u32 cw_hi = static_cast<u32>((cw >> 32U) & 3U);
    hi_word = (hi_word & ~(3U << static_cast<u32>(opp * 2))) | (cw_hi << static_cast<u32>(opp * 2));

    // Sync kColdAction tenpai bit (16 + opp) so fast_hot cw_has_bit and Haitei noten/renchan
    // reflect the injected world rather than root's hidden opponent hands.
    if (cw != 0ULL) {
        cold_act |= 1U << static_cast<u32>(16 + opp);
    } else {
        cold_act &= ~(1U << static_cast<u32>(16 + opp));
    }

    // Sync river-based furiten_by_discard (bit 16 + opp), clear hidden non-riichi
    // furiten_by_pass (bit 20 + opp) so ground-truth temporary pass-furiten never leaks,
    // and reconstruct exact public permanent riichi pass-furiten from post-riichi discards!
    const u32 rm_lo = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kRiverMaskLo0 + opp)];
    const u32 rm_hi = (hi_word >> static_cast<u32>(8 + opp * 2)) & 3U;
    const u64 rmask = static_cast<u64>(rm_lo) | (static_cast<u64>(rm_hi) << 32U);
    const bool is_furiten_disc = (cw & rmask) != 0ULL;
    if (is_furiten_disc) {
        flags0 |= 1U << static_cast<u32>(16 + opp);
    } else {
        flags0 &= ~(1U << static_cast<u32>(16 + opp));
    }
    flags0 &= ~(1U << static_cast<u32>(20 + opp));
    const bool opp_riichi_accepted = ((flags0 >> static_cast<u32>(opp)) & 1U) != 0U;
    if (opp_riichi_accepted && cw != 0ULL) {
        const u32 rp_h = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kRoundPack)];
        const int rstep = static_cast<int>((rp_h >> 16U) & 0xFFU);
        int h_lim = (rstep < kActionHistoryLength) ? rstep : kActionHistoryLength;
        // On a live discard claim window (`has_tgt && !kan_decl`), `history[rstep - 1]`
        // ALREADY holds the current unclaimed discard `tgt` (`rules.hpp:1340`). Exclude it
        // so riichi opponents waiting on `tgt` are not permanently self-furitened!
        if (has_tgt && !kan_decl && h_lim > 0) {
            --h_lim;
        }
        bool seen_rii = false;
        u64 post_rii_disc = 0ULL;
        for (int hi = 0; hi < h_lim; ++hi) {
            const u16 ent = batch.history[fast::aosoa_idx(k, 200, hi)];
            const int ep = static_cast<int>((ent >> 9U) & 3U);
            const int ea = static_cast<int>(ent & 0x7FU);
            if (!seen_rii) {
                if (ep == opp && ea == kActionRiichi) {
                    seen_rii = true;
                }
                continue;
            }
            if (ea < kTileTypesWithRed) {
                post_rii_disc |= 1ULL << static_cast<u32>(to_tile_type(ea));
            }
        }
        if ((cw & post_rii_disc) != 0ULL) {
            flags0 |= 1U << static_cast<u32>(20 + opp);
        }
    }
}

}  // namespace mahcu::cuda_detail
