// Warp-cooperative AoSoA-32-to-shared-State unpacker.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "../fast_state.hpp"
#include "cold_state_detail.cuh"
#include "mahcu/engine.hpp"

namespace mahcu::fast {
namespace {

// Warp-cooperative `unpack_fast_to_state` with `materialize_yaku=false`,
// `load_history=false` and `load_full_deck=false`. Every field is written the
// same way as the single-lane version; the arrays are spread across the 32
// lanes. The caller has already zeroed `sh.state` (the single-lane kernel relies
// on default initialization, which is the same all-zero image).
__device__ __forceinline__ void unpack_fast_to_state_warp(
    const DeviceBatch& batch,
    int lane,
    ColdShared& sh,
    int tid,
    u32 mode,
    bool cfg_per_seat
) {
    if (mode == kColdResetOnly) {
        if (tid == 0) {
            sh.deal = batch.cold[lane].deal;
            sh.old_deal = sh.deal;
            sh.old_rstep = 0;
            for (int p = 0; p < kPlayers; ++p) {
                sh.old_dcnt[p] = 0;
                sh.old_mcnt[p] = 0;
                sh.old_nkan[p] = 0;
            }
            sh.state.terminated = 1;
            sh.state.truncated = 0;
        }
        __syncwarp();
        return;
    }

    const u32 hi_yaku = sh.hw[kHiMasksAndYaku];
    const u32 flags0 = sh.hw[kFlags0];
    const u32 flags1 = sh.hw[kFlags1];
    const u32 rpack = sh.hw[kRoundPack];
    const u32 dmeta = sh.hw[kDiscAndMeta];
    const bool rewards_zeroed = (sh.hw[kColdAction] & 0x100U) != 0U;
    const ColdMeta& cm = batch.cold[lane];

    if (tid == 0) {
        sh.state.current_player = static_cast<i8>((flags1 >> 8U) & 3U);
        sh.state.step_count = static_cast<i32>(sh.hw[kStepCount]);
        sh.state.terminated = ((rpack >> 28U) & 1U) != 0U;
        sh.state.truncated = ((rpack >> 29U) & 1U) != 0U;

        sh.state.round.honba = cm.honba;
        sh.state.round.round = cm.round;
        sh.state.round.round_limit = cm.round_limit;
        sh.state.round.kyotaku = cm.kyotaku;
        sh.state.round.dummy_count = cm.dummy_count;
        sh.deal = cm.deal;

        sh.state.round.dealer = static_cast<i8>((flags1 >> 10U) & 3U);
        sh.state.round.last_player = static_cast<i8>(static_cast<int>((flags1 >> 12U) & 7U) - 1);
        sh.state.round.last_draw = static_cast<i8>(static_cast<int>((flags1 >> 15U) & 0x3FU) - 1);
        sh.state.round.target = static_cast<i8>(static_cast<int>((flags1 >> 21U) & 0x3FU) - 1);
        sh.state.round.draw_next = ((flags1 >> 27U) & 1U) != 0U;
        sh.state.round.kan_declared = ((flags1 >> 28U) & 1U) != 0U;
        sh.state.round.can_after_kan = ((flags1 >> 29U) & 1U) != 0U;
        sh.state.round.is_haitei = ((flags1 >> 30U) & 1U) != 0U;
        sh.state.round.is_abortive_draw_normal = ((flags1 >> 31U) & 1U) != 0U;

        sh.state.round.next_deck_ix = static_cast<i32>(static_cast<i8>(rpack & 0xFFU));
        sh.state.round.last_deck_ix = static_cast<i8>((rpack >> 8U) & 0xFFU);
        sh.state.round.round_step = static_cast<i32>((rpack >> 16U) & 0xFFU);
        sh.state.round.n_kan_doras = static_cast<i8>((rpack >> 24U) & 7U);
        sh.state.round.terminated_round = ((rpack >> 27U) & 1U) != 0U;
        sh.state.round.history_overflow = ((rpack >> 30U) & 1U) != 0U;
        sh.state.round.can_robbing_kan = ((rpack >> 31U) & 1U) != 0U;
    }
    __syncwarp();

    const u32 em0 = sh.hw[kEnvMask0];
    const u32 em1 = sh.hw[kEnvMask1];
    const u32 em2 = sh.hw[kEnvMask2];
    for (int a = tid; a < kMaxActions; a += 32) {
        u32 bit;
        if (a < 32) {
            bit = (em0 >> static_cast<u32>(a)) & 1U;
        } else if (a < 64) {
            bit = (em1 >> static_cast<u32>(a - 32)) & 1U;
        } else {
            bit = (em2 >> static_cast<u32>(a - 64)) & 1U;
        }
        sh.state.legal_action_mask[a] = static_cast<u8>(bit);
    }

    for (int p = 0; p < kPlayers; ++p) {
        const u32 hm = sh.hw[kHandM0 + p];
        const u32 hp = sh.hw[kHandP0 + p];
        const u32 hs = sh.hw[kHandS0 + p];
        const u32 hz = sh.hw[kHandZ0 + p];

        for (int t = tid; t < kTileTypes; t += 32) {
            u32 value;
            if (t < 27) {
                const int suit = t / 9;
                const int rank = t % 9;
                const u32 word = (suit == 0) ? hm : ((suit == 1) ? hp : hs);
                value = (word >> static_cast<u32>(rank * 3)) & 7U;
            } else {
                value = (hz >> static_cast<u32>((t - 27) * 3)) & 7U;
            }
            sh.state.players.hand[p][t] = static_cast<i8>(value);
            sh.state.players.hand_with_red[p][t] = static_cast<i8>(value);
        }
        // The red-five fixup below rewrites slots 4/13/22, which the loop above
        // already filled from other lanes, so the writes must be published first.
        __syncwarp();
        if (tid < 3) {
            const u32 shift = static_cast<u32>(21 + tid);
            const i8 red = static_cast<i8>((hz >> shift) & 1U);
            sh.state.players.hand_with_red[p][34 + tid] = red;
            const int five = 4 + tid * 9;
            sh.state.players.hand_with_red[p][five] =
                static_cast<i8>(sh.state.players.hand_with_red[p][five] - red);
        }

        const u32 cw_lo = sh.hw[kCanWinLo0 + p];
        const u32 cw_hi = (hi_yaku >> static_cast<u32>(p * 2)) & 3U;
        for (int t = tid; t < kTileTypes; t += 32) {
            const bool win = (t < 32) ? (((cw_lo >> static_cast<u32>(t)) & 1U) != 0U)
                                      : (((cw_hi >> static_cast<u32>(t - 32)) & 1U) != 0U);
            sh.state.players.can_win[p][t] = win;
        }

        const u32 pm0 = batch.pmask[aosoa_idx(lane, 12, p * 3 + 0)];
        const u32 pm1 = batch.pmask[aosoa_idx(lane, 12, p * 3 + 1)];
        const u32 pm2 = batch.pmask[aosoa_idx(lane, 12, p * 3 + 2)];
        for (int a = tid; a < kMaxActions; a += 32) {
            u32 bit;
            if (a < 32) {
                bit = (pm0 >> static_cast<u32>(a)) & 1U;
            } else if (a < 64) {
                bit = (pm1 >> static_cast<u32>(a - 32)) & 1U;
            } else {
                bit = (pm2 >> static_cast<u32>(a - 64)) & 1U;
            }
            sh.state.players.legal_action_mask[p][a] = static_cast<u8>(bit);
        }

        const int mcnt = static_cast<int>((hz >> 24U) & 7U);
        if (tid < kMaxMelds) {
            const u16 mv = batch.melds[aosoa_idx(lane, 16, p * kMaxMelds + tid)];
            sh.state.players.melds[p][tid] = mv;
            // No two melds of one player can share a target type, so the
            // per-slot writes below cannot collide on `pon`.
            if (tid < mcnt && meld_is_pon(mv)) {
                const int target_t = meld_target_type(mv);
                const int src = meld_src(mv);
                sh.state.players.pon[p][target_t] = static_cast<u8>((src << 2) | tid);
            }
        }

        const int dcnt = static_cast<int>((dmeta >> static_cast<u32>(p * 5)) & 0x1FU);
        if (tid < kMaxRiverTiles) {
            const bool filled = tid < dcnt;
            sh.state.players.river[p][tid] =
                filled ? batch.river[aosoa_idx(lane, 96, p * kMaxRiverTiles + tid)] : kEmptyRiver;
        }

        if (tid == 0) {
            sh.state.players.meld_counts[p] = static_cast<i8>((hz >> 24U) & 7U);
            sh.state.players.n_kan[p] = static_cast<i8>((hz >> 27U) & 7U);
            sh.state.players.discard_counts[p] = static_cast<i8>(dcnt);
            sh.old_dcnt[p] = dcnt;
            sh.old_mcnt[p] = static_cast<int>(sh.state.players.meld_counts[p]);
            sh.old_nkan[p] = static_cast<int>(sh.state.players.n_kan[p]);

            sh.state.players.riichi[p] = ((flags0 >> static_cast<u32>(0 + p)) & 1U) != 0U;
            sh.state.players.riichi_declared[p] = ((flags0 >> static_cast<u32>(4 + p)) & 1U) != 0U;
            sh.state.players.double_riichi[p] = ((flags0 >> static_cast<u32>(8 + p)) & 1U) != 0U;
            sh.state.players.ippatsu[p] = ((flags0 >> static_cast<u32>(12 + p)) & 1U) != 0U;
            sh.state.players.furiten_by_discard[p] =
                ((flags0 >> static_cast<u32>(16 + p)) & 1U) != 0U;
            sh.state.players.furiten_by_pass[p] = ((flags0 >> static_cast<u32>(20 + p)) & 1U) != 0U;
            sh.state.players.is_hand_concealed[p] =
                ((flags0 >> static_cast<u32>(24 + p)) & 1U) != 0U;
            sh.state.players.has_won[p] = ((flags0 >> static_cast<u32>(28 + p)) & 1U) != 0U;
            sh.state.players.has_nagashi_mangan[p] = ((flags1 >> static_cast<u32>(p)) & 1U) != 0U;
            sh.state.pending_winners[p] = ((flags1 >> static_cast<u32>(4 + p)) & 1U) != 0U;

            sh.state.round.score[p] = cm.score[p];
            sh.state.round.order_points[p] = cm.order_points[p];
            sh.state.rewards[p] = rewards_zeroed ? 0.0F : cm.rewards[p];
            sh.state.pending_rewards[p] = cm.pending_rewards[p];
            sh.state.round.init_wind[p] = cm.init_wind[p];
            sh.state.round.seat_wind[p] = cm.seat_wind[p];
            sh.state.players.has_yaku[p][0] = cm.has_yaku[p][0] != 0U;
            sh.state.players.has_yaku[p][1] = cm.has_yaku[p][1] != 0U;
            sh.state.players.fan[p][0] = cm.fan[p][0];
            sh.state.players.fan[p][1] = cm.fan[p][1];
            sh.state.players.fu[p][0] = cm.fu[p][0];
            sh.state.players.fu[p][1] = cm.fu[p][1];
        }
    }

    if (tid < kMaxDoraIndicators) {
        sh.state.round.dora_indicators[tid] = cm.dora_indicators[tid];
        sh.state.round.ura_dora_indicators[tid] = cm.ura_dora_indicators[tid];
    }
    __syncwarp();

    const bool per_seat = cfg_per_seat || (batch.deck[deck_idx(lane, kDeckPerSeatFlagOff)] != 0U);
    if (tid == 0) {
        sh.state.round.per_seat_queues = per_seat ? 1U : 0U;
    }
    if (tid < kPlayers) {
        sh.state.round.seat_draw_cnt[tid] =
            per_seat ? batch.deck[deck_idx(lane, kDeckSeatCntOff + tid)] : 0U;
    }

    // Only the dead wall (0..13: rinshan + kan dora indicators) and the short
    // live draw window below next_deck_ix can be read before a round reset
    // replaces the whole deck (unless per-seat draw queues are active, which
    // need the full 0..83 live+dead range).
    if (sh.state.round.round_step >= kActionHistoryLength - 16) {
        for (int i = tid; i < kPhysicalTiles; i += 32) {
            sh.state.round.deck[i] = static_cast<i8>(batch.deck[deck_idx(lane, i)]);
        }
    } else if (per_seat) {
        for (int i = tid; i <= kFirstDrawIndex; i += 32) {
            sh.state.round.deck[i] = static_cast<i8>(batch.deck[deck_idx(lane, i)]);
        }
    } else {
        if (tid < kDeadWallTiles) {
            sh.state.round.deck[tid] = static_cast<i8>(batch.deck[deck_idx(lane, tid)]);
        }
        const int hi = sh.state.round.next_deck_ix < kPhysicalTiles ? sh.state.round.next_deck_ix
                                                                    : (kPhysicalTiles - 1);
        const int lo = (hi - 12 > kDeadWallTiles) ? (hi - 12) : kDeadWallTiles;
        const int i = lo + tid;
        if (i <= hi) {
            sh.state.round.deck[i] = static_cast<i8>(batch.deck[deck_idx(lane, i)]);
        }
    }
    __syncwarp();
}

}  // namespace
}  // namespace mahcu::fast
