// Warp-cooperative shared-State-to-AoSoA-32 packer.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "../fast_state.hpp"
#include "cold_state_detail.cuh"
#include "mahcu/engine.hpp"

namespace mahcu::fast {
namespace {

// Full-warp OR reduction; every lane receives the result.
__device__ __forceinline__ u32 warp_or_u32(u32 value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value |= __shfl_xor_sync(0xFFFFFFFFU, value, offset);
    }
    return value;
}

// Warp-cooperative `pack_state_to_fast` with `preserve_rng_and_dec=true`: lane 0
// keeps the scalar accumulators, the per-player masks are ballot reductions and
// the bulk arrays are written by the lanes in parallel.
__device__ __forceinline__ void pack_state_to_fast_warp(
    ColdShared& sh,
    DeviceBatch& batch,
    int lane,
    int tid,
    bool write_deck,
    int history_start,
    bool write_rm
) {
    auto hidx = [lane](int f) -> u32 {
        return aosoa_idx(lane, kHotWords, f);
    };
    const bool use_delta = write_rm && (sh.round_changed == 0);

    u32 hi_yaku = write_rm ? 0U : (batch.hot[hidx(kHiMasksAndYaku)] & 0xFF00U);
    u32 first_riv = use_delta ? batch.hot[hidx(kFirstRiver)] : 0xFFFFFFFFU;
    u32 claim_lo = 0U;
    u32 claim_hi = 0U;
    u32 tenpai_bits = 0U;

    // Hand words: four lanes, one player each.
    if (tid < kPlayers) {
        const int p = tid;
        u32 hm = 0U, hp = 0U, hs = 0U, hz = 0U;
        u32 sm = 0U, sp = 0U, ss = 0U;
        for (int r = 0; r < 9; ++r) {
            const u32 cm = static_cast<u32>(sh.state.players.hand[p][r]);
            const u32 cp = static_cast<u32>(sh.state.players.hand[p][9 + r]);
            const u32 cs = static_cast<u32>(sh.state.players.hand[p][18 + r]);
            hm |= cm << static_cast<u32>(r * 3);
            hp |= cp << static_cast<u32>(r * 3);
            hs |= cs << static_cast<u32>(r * 3);
            sm += cm;
            sp += cp;
            ss += cs;
        }
        hm |= sm << 27U;
        hp |= sp << 27U;
        hs |= ss << 27U;
        for (int h = 0; h < 7; ++h) {
            hz |= static_cast<u32>(sh.state.players.hand[p][27 + h]) << static_cast<u32>(h * 3);
        }
        if (sh.state.players.hand_with_red[p][34] > 0) {
            hz |= 1U << 21U;
        }
        if (sh.state.players.hand_with_red[p][35] > 0) {
            hz |= 1U << 22U;
        }
        if (sh.state.players.hand_with_red[p][36] > 0) {
            hz |= 1U << 23U;
        }
        hz |= (static_cast<u32>(sh.state.players.meld_counts[p]) & 7U) << 24U;
        hz |= (static_cast<u32>(sh.state.players.n_kan[p]) & 7U) << 27U;

        batch.hot[hidx(kHandM0 + p)] = hm;
        batch.hot[hidx(kHandP0 + p)] = hp;
        batch.hot[hidx(kHandS0 + p)] = hs;
        batch.hot[hidx(kHandZ0 + p)] = hz;
    }

    for (int p = 0; p < kPlayers; ++p) {
        const u32 cw_bits = __ballot_sync(0xFFFFFFFFU, sh.state.players.can_win[p][tid] ? 1 : 0);
        const u32 pm0 =
            __ballot_sync(0xFFFFFFFFU, sh.state.players.legal_action_mask[p][tid] != 0U);
        const u32 pm1 =
            __ballot_sync(0xFFFFFFFFU, sh.state.players.legal_action_mask[p][32 + tid] != 0U);
        const u32 pm2 = __ballot_sync(
            0xFFFFFFFFU,
            (tid < kMaxActions - 64) && sh.state.players.legal_action_mask[p][64 + tid] != 0U
        );

        const int dcnt = static_cast<int>(sh.state.players.discard_counts[p]);
        const int s = tid;
        u32 new_lo = 0U;
        u32 new_hi = 0U;
        if (write_rm && s < kMaxRiverTiles) {
            const int start_s = (use_delta && sh.old_dcnt[p] > 0) ? sh.old_dcnt[p] - 1 : 0;
            if (s >= start_s && s < dcnt) {
                batch.river[aosoa_idx(lane, 96, p * kMaxRiverTiles + s)] =
                    sh.state.players.river[p][s];
            }
            const bool is_new = use_delta ? (s >= sh.old_dcnt[p] && s < dcnt) : (s < dcnt);
            if (is_new) {
                const int rt = river_tile(sh.state.players.river[p][s]);
                if (rt >= 0) {
                    const u32 tt = static_cast<u32>(to_tile_type(rt));
                    if (tt < 32U) {
                        new_lo = 1U << tt;
                    } else {
                        new_hi = 1U << (tt - 32U);
                    }
                }
            }
        }
        new_lo = warp_or_u32(new_lo);
        new_hi = warp_or_u32(new_hi);

        if (tid == 0) {
            batch.hot[hidx(kCanWinLo0 + p)] = cw_bits;
            const u32 cw_hi = (sh.state.players.can_win[p][32] ? 1U : 0U) |
                (sh.state.players.can_win[p][33] ? 2U : 0U);
            if ((cw_bits | cw_hi) != 0U) {
                tenpai_bits |= 1U << static_cast<u32>(p);
            }
            hi_yaku |= (cw_hi & 3U) << static_cast<u32>(p * 2);

            batch.pmask[aosoa_idx(lane, 12, p * 3 + 0)] = pm0;
            batch.pmask[aosoa_idx(lane, 12, p * 3 + 1)] = pm1;
            batch.pmask[aosoa_idx(lane, 12, p * 3 + 2)] = pm2;
            set_claim(claim_lo, claim_hi, p, (pm2 >> 10U) & 0x7FFU);

            if (write_rm) {
                u32 rm_lo = new_lo;
                u32 rm_hi = new_hi;
                if (use_delta) {
                    rm_lo |= batch.hot[hidx(kRiverMaskLo0 + p)];
                    rm_hi |= (batch.hot[hidx(kHiMasksAndYaku)] >> static_cast<u32>(8 + p * 2)) & 3U;
                }
                // The first-discard byte is the river entry at index 0. A single
                // lane owns it, so it is patched here instead of going through
                // the reduction.
                const bool first_is_new =
                    use_delta ? (sh.old_dcnt[p] <= 0 && dcnt > 0) : (dcnt > 0);
                if (first_is_new) {
                    const int rt0 = river_tile(sh.state.players.river[p][0]);
                    if (rt0 >= 0) {
                        const u32 shift = static_cast<u32>(p * 8);
                        first_riv =
                            (first_riv & ~(0xFFU << shift)) | (static_cast<u32>(rt0) << shift);
                    }
                }
                batch.hot[hidx(kRiverMaskLo0 + p)] = rm_lo;
                hi_yaku |= (rm_hi & 3U) << static_cast<u32>(8 + p * 2);
            }
        }
    }

    u32 dmeta_chunk = 0U;
    u32 flags0_chunk = 0U;
    u32 flags1_lo_chunk = 0U;
    if (tid < kPlayers) {
        const int p = tid;
        const int mcnt = static_cast<int>(sh.state.players.meld_counts[p]);
        bool has_pon = false;
        const bool write_melds = write_rm &&
            (!use_delta || mcnt != sh.old_mcnt[p] ||
             static_cast<int>(sh.state.players.n_kan[p]) != sh.old_nkan[p]);
        if (write_melds) {
            for (int s = 0; s < kMaxMelds; ++s) {
                const u16 mv = sh.state.players.melds[p][s];
                batch.melds[aosoa_idx(lane, 16, p * kMaxMelds + s)] = mv;
                if (s < mcnt && meld_is_pon(mv)) {
                    has_pon = true;
                }
            }
        } else {
            for (int s = 0; s < mcnt && s < kMaxMelds; ++s) {
                if (meld_is_pon(sh.state.players.melds[p][s])) {
                    has_pon = true;
                }
            }
        }
        const int dcnt = static_cast<int>(sh.state.players.discard_counts[p]);
        dmeta_chunk = (static_cast<u32>(dcnt) & 0x1FU) << static_cast<u32>(p * 5);
        if (sh.state.round.score[p] >= kRiichiBetScore) {
            dmeta_chunk |= 1U << static_cast<u32>(20 + p);
        }
        if (has_pon) {
            dmeta_chunk |= 1U << static_cast<u32>(24 + p);
        }
        if (sh.state.players.riichi[p]) {
            flags0_chunk |= 1U << static_cast<u32>(0 + p);
        }
        if (sh.state.players.riichi_declared[p]) {
            flags0_chunk |= 1U << static_cast<u32>(4 + p);
        }
        if (sh.state.players.double_riichi[p]) {
            flags0_chunk |= 1U << static_cast<u32>(8 + p);
        }
        if (sh.state.players.ippatsu[p]) {
            flags0_chunk |= 1U << static_cast<u32>(12 + p);
        }
        if (sh.state.players.furiten_by_discard[p]) {
            flags0_chunk |= 1U << static_cast<u32>(16 + p);
        }
        if (sh.state.players.furiten_by_pass[p]) {
            flags0_chunk |= 1U << static_cast<u32>(20 + p);
        }
        if (sh.state.players.is_hand_concealed[p]) {
            flags0_chunk |= 1U << static_cast<u32>(24 + p);
        }
        if (sh.state.players.has_won[p]) {
            flags0_chunk |= 1U << static_cast<u32>(28 + p);
        }
        if (sh.state.players.has_nagashi_mangan[p]) {
            flags1_lo_chunk |= 1U << static_cast<u32>(p);
        }
        if (sh.state.pending_winners[p]) {
            flags1_lo_chunk |= 1U << static_cast<u32>(4 + p);
        }
    }
    const u32 dmeta = warp_or_u32(dmeta_chunk);
    const u32 flags0 = warp_or_u32(flags0_chunk);
    const u32 flags1_lo = warp_or_u32(flags1_lo_chunk);

    const u32 em0 = __ballot_sync(0xFFFFFFFFU, sh.state.legal_action_mask[tid] != 0U);
    const u32 em1 = __ballot_sync(0xFFFFFFFFU, sh.state.legal_action_mask[32 + tid] != 0U);
    const u32 em2 = __ballot_sync(
        0xFFFFFFFFU,
        (tid < kMaxActions - 64) && sh.state.legal_action_mask[64 + tid] != 0U
    );

    if (tid == 0) {
        batch.hot[hidx(kEnvMask0)] = em0;
        batch.hot[hidx(kEnvMask1)] = em1;
        batch.hot[hidx(kEnvMask2)] = em2;
        batch.hot[hidx(kClaimLo)] = claim_lo;
        batch.hot[hidx(kClaimHi)] = claim_hi;
        batch.hot[hidx(kHiMasksAndYaku)] = hi_yaku | 0xFFFF0000U;  // last_yaku tiles = -1

        u32 flags1 = flags1_lo;
        flags1 |= (static_cast<u32>(sh.state.current_player) & 3U) << 8U;
        flags1 |= (static_cast<u32>(sh.state.round.dealer) & 3U) << 10U;
        flags1 |= (static_cast<u32>(sh.state.round.last_player + 1) & 7U) << 12U;
        flags1 |= (static_cast<u32>(sh.state.round.last_draw + 1) & 0x3FU) << 15U;
        flags1 |= (static_cast<u32>(sh.state.round.target + 1) & 0x3FU) << 21U;
        if (sh.state.round.draw_next) {
            flags1 |= 1U << 27U;
        }
        if (sh.state.round.kan_declared) {
            flags1 |= 1U << 28U;
        }
        if (sh.state.round.can_after_kan) {
            flags1 |= 1U << 29U;
        }
        if (sh.state.round.is_haitei) {
            flags1 |= 1U << 30U;
        }
        if (sh.state.round.is_abortive_draw_normal) {
            flags1 |= 1U << 31U;
        }

        u32 rpack =
            static_cast<u32>(static_cast<u8>(static_cast<i8>(sh.state.round.next_deck_ix))) |
            (static_cast<u32>(static_cast<u8>(sh.state.round.last_deck_ix)) << 8U) |
            ((static_cast<u32>(sh.state.round.round_step) & 0xFFU) << 16U) |
            ((static_cast<u32>(sh.state.round.n_kan_doras) & 7U) << 24U);
        if (sh.state.round.terminated_round) {
            rpack |= 1U << 27U;
        }
        if (sh.state.terminated) {
            rpack |= 1U << 28U;
        }
        if (sh.state.truncated) {
            rpack |= 1U << 29U;
        }
        if (sh.state.round.history_overflow) {
            rpack |= 1U << 30U;
        }
        if (sh.state.round.can_robbing_kan) {
            rpack |= 1U << 31U;
        }

        batch.hot[hidx(kFlags0)] = flags0;
        batch.hot[hidx(kFlags1)] = flags1;
        batch.hot[hidx(kRoundPack)] = rpack;
        batch.hot[hidx(kDiscAndMeta)] = dmeta;  // yaku_stale=0, cold_mode=0
        if (write_rm && (!use_delta || first_riv != batch.hot[hidx(kFirstRiver)])) {
            batch.hot[hidx(kFirstRiver)] = first_riv;
        }
        batch.hot[hidx(kStepCount)] = static_cast<u32>(sh.state.step_count);
        batch.hot[hidx(kColdAction)] = tenpai_bits << 16U;
    }

    if (write_deck) {
        for (int i = tid; i < kPhysicalTiles; i += 32) {
            batch.deck[deck_idx(lane, i)] = static_cast<u8>(sh.state.round.deck[i]);
        }
        if (tid < kPlayers) {
            batch.deck[deck_idx(lane, kDeckSeatCntOff + tid)] = sh.state.round.seat_draw_cnt[tid];
        } else if (tid == kPlayers) {
            batch.deck[deck_idx(lane, kDeckPerSeatFlagOff)] =
                sh.state.round.per_seat_queues != 0U ? 1U : 0U;
        }
    } else if (sh.state.round.per_seat_queues != 0U) {
        for (int i = kDeadWallTiles + tid; i <= kFirstDrawIndex; i += 32) {
            batch.deck[deck_idx(lane, i)] = static_cast<u8>(sh.state.round.deck[i]);
        }
        if (tid < kPlayers) {
            batch.deck[deck_idx(lane, kDeckSeatCntOff + tid)] = sh.state.round.seat_draw_cnt[tid];
        } else if (tid == kPlayers) {
            batch.deck[deck_idx(lane, kDeckPerSeatFlagOff)] = 1U;
        }
    }
    const int rstep = sh.state.round.round_step;
    for (int i = history_start + tid; i < rstep && i < kActionHistoryLength; i += 32) {
        batch.history[aosoa_idx(lane, kActionHistoryLength, i)] = pack_history_entry(
            static_cast<int>(sh.state.round.action_history[0][i]),
            static_cast<int>(sh.state.round.action_history[1][i]),
            static_cast<int>(sh.state.round.action_history[2][i])
        );
    }

    ColdMeta& meta = batch.cold[lane];
    if (tid < kPlayers) {
        const int p = tid;
        meta.score[p] = sh.state.round.score[p];
        meta.order_points[p] = sh.state.round.order_points[p];
        meta.rewards[p] = sh.state.rewards[p];
        meta.pending_rewards[p] = sh.state.pending_rewards[p];
        meta.init_wind[p] = sh.state.round.init_wind[p];
        meta.seat_wind[p] = sh.state.round.seat_wind[p];
        meta.has_yaku[p][0] = sh.state.players.has_yaku[p][0] ? 1U : 0U;
        meta.has_yaku[p][1] = sh.state.players.has_yaku[p][1] ? 1U : 0U;
        meta.fan[p][0] = sh.state.players.fan[p][0];
        meta.fan[p][1] = sh.state.players.fan[p][1];
        meta.fu[p][0] = sh.state.players.fu[p][0];
        meta.fu[p][1] = sh.state.players.fu[p][1];
    }
    if (tid < kMaxDoraIndicators) {
        meta.dora_indicators[tid] = sh.state.round.dora_indicators[tid];
        meta.ura_dora_indicators[tid] = sh.state.round.ura_dora_indicators[tid];
    }
    if (tid == 0) {
        meta.honba = sh.state.round.honba;
        meta.deal = sh.deal;
        meta.round = sh.state.round.round;
        meta.round_limit = sh.state.round.round_limit;
        meta.kyotaku = sh.state.round.kyotaku;
        meta.dummy_count = sh.state.round.dummy_count;
    }
    __syncwarp();
}

}  // namespace
}  // namespace mahcu::fast
