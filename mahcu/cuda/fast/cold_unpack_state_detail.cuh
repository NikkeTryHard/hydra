// Cold-path AoSoA-32-to-State unpacker.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "../fast_state.hpp"
#include "cold_state_detail.cuh"
#include "mahcu/engine.hpp"

namespace mahcu::fast {
namespace {

__device__ void unpack_fast_to_state(
    const DeviceBatch& batch,
    int lane,
    State& state,
    u32& deal,
    const Tables& tables,
    const EngineConfig& config,
    bool materialize_yaku,
    bool load_history = true,
    bool load_full_deck = true
) {
    auto hidx = [lane](int f) -> u32 {
        return aosoa_idx(lane, kHotWords, f);
    };

    if (load_history) {
        reset_state(state);
    }

    const u32 hi_yaku = batch.hot[hidx(kHiMasksAndYaku)];
    const u32 flags0 = batch.hot[hidx(kFlags0)];
    const u32 flags1 = batch.hot[hidx(kFlags1)];
    const u32 rpack = batch.hot[hidx(kRoundPack)];
    const u32 dmeta = batch.hot[hidx(kDiscAndMeta)];
    const ColdMeta& cm = batch.cold[lane];

    state.current_player = static_cast<i8>((flags1 >> 8U) & 3U);
    state.step_count = static_cast<i32>(batch.hot[hidx(kStepCount)]);
    state.terminated = ((rpack >> 28U) & 1U) != 0U;
    state.truncated = ((rpack >> 29U) & 1U) != 0U;

    const u32 em0 = batch.hot[hidx(kEnvMask0)];
    const u32 em1 = batch.hot[hidx(kEnvMask1)];
    const u32 em2 = batch.hot[hidx(kEnvMask2)];
    for (int a = 0; a < 32; ++a) {
        state.legal_action_mask[a] = static_cast<u8>((em0 >> static_cast<u32>(a)) & 1U);
        state.legal_action_mask[32 + a] = static_cast<u8>((em1 >> static_cast<u32>(a)) & 1U);
    }
    for (int a = 0; a < kMaxActions - 64; ++a) {
        state.legal_action_mask[64 + a] = static_cast<u8>((em2 >> static_cast<u32>(a)) & 1U);
    }

    const bool yaku_stale = ((dmeta >> 28U) & 1U) != 0U;
    const bool rewards_zeroed = (batch.hot[hidx(kColdAction)] & 0x100U) != 0U;

    for (int p = 0; p < kPlayers; ++p) {
        const u32 hm = batch.hot[hidx(kHandM0 + p)];
        const u32 hp = batch.hot[hidx(kHandP0 + p)];
        const u32 hs = batch.hot[hidx(kHandS0 + p)];
        const u32 hz = batch.hot[hidx(kHandZ0 + p)];
        for (int r = 0; r < 9; ++r) {
            state.players.hand[p][r] = static_cast<i8>((hm >> static_cast<u32>(r * 3)) & 7U);
            state.players.hand[p][9 + r] = static_cast<i8>((hp >> static_cast<u32>(r * 3)) & 7U);
            state.players.hand[p][18 + r] = static_cast<i8>((hs >> static_cast<u32>(r * 3)) & 7U);
        }
        for (int h = 0; h < 7; ++h) {
            state.players.hand[p][27 + h] = static_cast<i8>((hz >> static_cast<u32>(h * 3)) & 7U);
        }
        for (int t = 0; t < kTileTypes; ++t) {
            state.players.hand_with_red[p][t] = state.players.hand[p][t];
        }
        const i8 r5m = static_cast<i8>((hz >> 21U) & 1U);
        const i8 r5p = static_cast<i8>((hz >> 22U) & 1U);
        const i8 r5s = static_cast<i8>((hz >> 23U) & 1U);
        state.players.hand_with_red[p][34] = r5m;
        state.players.hand_with_red[p][35] = r5p;
        state.players.hand_with_red[p][36] = r5s;
        state.players.hand_with_red[p][4] =
            static_cast<i8>(state.players.hand_with_red[p][4] - r5m);
        state.players.hand_with_red[p][13] =
            static_cast<i8>(state.players.hand_with_red[p][13] - r5p);
        state.players.hand_with_red[p][22] =
            static_cast<i8>(state.players.hand_with_red[p][22] - r5s);

        state.players.meld_counts[p] = static_cast<i8>((hz >> 24U) & 7U);
        state.players.n_kan[p] = static_cast<i8>((hz >> 27U) & 7U);

        const u32 cw_lo = batch.hot[hidx(kCanWinLo0 + p)];
        const u32 cw_hi = (hi_yaku >> static_cast<u32>(p * 2)) & 3U;
        for (int t = 0; t < 32; ++t) {
            state.players.can_win[p][t] = ((cw_lo >> static_cast<u32>(t)) & 1U) != 0U;
        }
        state.players.can_win[p][32] = (cw_hi & 1U) != 0U;
        state.players.can_win[p][33] = ((cw_hi >> 1U) & 1U) != 0U;

        const u32 pm0 = batch.pmask[aosoa_idx(lane, 12, p * 3 + 0)];
        const u32 pm1 = batch.pmask[aosoa_idx(lane, 12, p * 3 + 1)];
        const u32 pm2 = batch.pmask[aosoa_idx(lane, 12, p * 3 + 2)];
        for (int a = 0; a < 32; ++a) {
            state.players.legal_action_mask[p][a] =
                static_cast<u8>((pm0 >> static_cast<u32>(a)) & 1U);
            state.players.legal_action_mask[p][32 + a] =
                static_cast<u8>((pm1 >> static_cast<u32>(a)) & 1U);
        }
        for (int a = 0; a < kMaxActions - 64; ++a) {
            state.players.legal_action_mask[p][64 + a] =
                static_cast<u8>((pm2 >> static_cast<u32>(a)) & 1U);
        }

        if (!load_history) {
            for (int t = 0; t < kTileTypes; ++t) {
                state.players.pon[p][t] = 0U;
            }
        }
        const int mcnt = static_cast<int>(state.players.meld_counts[p]);
        for (int s = 0; s < kMaxMelds; ++s) {
            const u16 mv = batch.melds[aosoa_idx(lane, 16, p * kMaxMelds + s)];
            state.players.melds[p][s] = mv;
            if (s < mcnt && meld_is_pon(mv)) {
                const int target_t = meld_target_type(mv);
                const int src = meld_src(mv);
                state.players.pon[p][target_t] = static_cast<u8>((src << 2) | s);
            }
        }

        const int dcnt = static_cast<int>((dmeta >> static_cast<u32>(p * 5)) & 0x1FU);
        state.players.discard_counts[p] = static_cast<i8>(dcnt);
        for (int s = 0; s < dcnt && s < kMaxRiverTiles; ++s) {
            state.players.river[p][s] = batch.river[aosoa_idx(lane, 96, p * kMaxRiverTiles + s)];
        }
        if (!load_history) {
            for (int s = dcnt; s < kMaxRiverTiles; ++s) {
                state.players.river[p][s] = kEmptyRiver;
            }
        }

        state.players.riichi[p] = ((flags0 >> static_cast<u32>(0 + p)) & 1U) != 0U;
        state.players.riichi_declared[p] = ((flags0 >> static_cast<u32>(4 + p)) & 1U) != 0U;
        state.players.double_riichi[p] = ((flags0 >> static_cast<u32>(8 + p)) & 1U) != 0U;
        state.players.ippatsu[p] = ((flags0 >> static_cast<u32>(12 + p)) & 1U) != 0U;
        state.players.furiten_by_discard[p] = ((flags0 >> static_cast<u32>(16 + p)) & 1U) != 0U;
        state.players.furiten_by_pass[p] = ((flags0 >> static_cast<u32>(20 + p)) & 1U) != 0U;
        state.players.is_hand_concealed[p] = ((flags0 >> static_cast<u32>(24 + p)) & 1U) != 0U;
        state.players.has_won[p] = ((flags0 >> static_cast<u32>(28 + p)) & 1U) != 0U;
        state.players.has_nagashi_mangan[p] = ((flags1 >> static_cast<u32>(p)) & 1U) != 0U;
        state.pending_winners[p] = ((flags1 >> static_cast<u32>(4 + p)) & 1U) != 0U;

        state.round.score[p] = cm.score[p];
        state.round.order_points[p] = cm.order_points[p];
        state.rewards[p] = rewards_zeroed ? 0.0F : cm.rewards[p];
        state.pending_rewards[p] = cm.pending_rewards[p];
        state.round.init_wind[p] = cm.init_wind[p];
        state.round.seat_wind[p] = cm.seat_wind[p];
        state.players.has_yaku[p][0] = cm.has_yaku[p][0] != 0U;
        state.players.has_yaku[p][1] = cm.has_yaku[p][1] != 0U;
        state.players.fan[p][0] = cm.fan[p][0];
        state.players.fan[p][1] = cm.fan[p][1];
        state.players.fu[p][0] = cm.fu[p][0];
        state.players.fu[p][1] = cm.fu[p][1];
    }

    for (int i = 0; i < kMaxDoraIndicators; ++i) {
        state.round.dora_indicators[i] = cm.dora_indicators[i];
        state.round.ura_dora_indicators[i] = cm.ura_dora_indicators[i];
    }
    state.round.honba = cm.honba;
    state.round.round = cm.round;
    state.round.round_limit = cm.round_limit;
    state.round.kyotaku = cm.kyotaku;
    state.round.dummy_count = cm.dummy_count;
    deal = cm.deal;

    state.round.dealer = static_cast<i8>((flags1 >> 10U) & 3U);
    state.round.last_player = static_cast<i8>(static_cast<int>((flags1 >> 12U) & 7U) - 1);
    state.round.last_draw = static_cast<i8>(static_cast<int>((flags1 >> 15U) & 0x3FU) - 1);
    state.round.target = static_cast<i8>(static_cast<int>((flags1 >> 21U) & 0x3FU) - 1);
    state.round.draw_next = ((flags1 >> 27U) & 1U) != 0U;
    state.round.kan_declared = ((flags1 >> 28U) & 1U) != 0U;
    state.round.can_after_kan = ((flags1 >> 29U) & 1U) != 0U;
    state.round.is_haitei = ((flags1 >> 30U) & 1U) != 0U;
    state.round.is_abortive_draw_normal = ((flags1 >> 31U) & 1U) != 0U;

    state.round.next_deck_ix = static_cast<i32>(static_cast<i8>(rpack & 0xFFU));
    state.round.last_deck_ix = static_cast<i8>((rpack >> 8U) & 0xFFU);
    state.round.round_step = static_cast<i32>((rpack >> 16U) & 0xFFU);
    state.round.n_kan_doras = static_cast<i8>((rpack >> 24U) & 7U);
    state.round.terminated_round = ((rpack >> 27U) & 1U) != 0U;
    state.round.history_overflow = ((rpack >> 30U) & 1U) != 0U;
    state.round.can_robbing_kan = ((rpack >> 31U) & 1U) != 0U;

    const bool per_seat =
        config.per_seat_draw_queues || (batch.deck[deck_idx(lane, kDeckPerSeatFlagOff)] != 0U);
    state.round.per_seat_queues = per_seat ? 1U : 0U;
    for (int p = 0; p < kPlayers; ++p) {
        state.round.seat_draw_cnt[p] =
            per_seat ? batch.deck[deck_idx(lane, kDeckSeatCntOff + p)] : 0U;
    }

    if (load_full_deck || state.round.round_step >= kActionHistoryLength - 16) {
        for (int i = 0; i < kPhysicalTiles; ++i) {
            state.round.deck[i] = static_cast<i8>(batch.deck[deck_idx(lane, i)]);
        }
    } else if (per_seat) {
        // Per-seat draw queues can index any slot in [14..83] plus dead wall [0..13].
        for (int i = 0; i <= kFirstDrawIndex; ++i) {
            state.round.deck[i] = static_cast<i8>(batch.deck[deck_idx(lane, i)]);
        }
    } else {
        // Only dead wall (0..13: rinshan + kan dora indicators) and the short
        // live draw window below next_deck_ix can ever be read before a round
        // reset replaces the entire deck.
        for (int i = 0; i < kDeadWallTiles; ++i) {
            state.round.deck[i] = static_cast<i8>(batch.deck[deck_idx(lane, i)]);
        }
        const int hi = state.round.next_deck_ix < kPhysicalTiles ? state.round.next_deck_ix
                                                                 : (kPhysicalTiles - 1);
        const int lo = (hi - 12 > kDeadWallTiles) ? (hi - 12) : kDeadWallTiles;
        for (int i = lo; i <= hi; ++i) {
            state.round.deck[i] = static_cast<i8>(batch.deck[deck_idx(lane, i)]);
        }
    }
    if (load_history) {
        const int rstep = state.round.round_step;
        for (int i = 0; i < rstep && i < kActionHistoryLength; ++i) {
            const u16 h = batch.history[aosoa_idx(lane, kActionHistoryLength, i)];
            state.round.action_history[0][i] = static_cast<i8>((h >> 9U) & 3U);
            state.round.action_history[1][i] = static_cast<i8>(h & 0x7FU);
            state.round.action_history[2][i] =
                static_cast<i8>(static_cast<int>((h >> 7U) & 3U) - 1);
        }
    }

    // Materialize exact yaku look-ahead when unpacking for external inspection.
    if (materialize_yaku && yaku_stale) {
        const int ytile = static_cast<int>(static_cast<i8>((hi_yaku >> 16U) & 0xFFU));
        const int ynext = static_cast<int>(static_cast<i8>((hi_yaku >> 24U) & 0xFFU));
        if (ytile >= 0 && ynext >= 0) {
            const bool drew_after = (state.round.target < 0 && state.round.last_draw >= 0);
            const int cur = state.current_player;
            if (drew_after) {
                hand_sub37(state.players.hand_with_red[cur], state.round.last_draw);
                set_hand34(state.players, cur);
            }
            u8 hy[kPlayers][2] = {};
            i32 fa[kPlayers][2] = {};
            i32 fu[kPlayers][2] = {};
            yaku_lookahead(tables, state, config.rules, ytile, ynext, nullptr, nullptr, hy, fa, fu);
            for (int p = 0; p < kPlayers; ++p) {
                state.players.has_yaku[p][0] = hy[p][0] != 0U;
                state.players.has_yaku[p][1] = hy[p][1] != 0U;
                state.players.fan[p][0] = fa[p][0];
                state.players.fan[p][1] = fa[p][1];
                state.players.fu[p][0] = fu[p][0];
                state.players.fu[p][1] = fu[p][1];
            }
            if (drew_after) {
                promote_next_draw_yaku(state, cur);
                hand_add37(state.players.hand_with_red[cur], state.round.last_draw);
                set_hand34(state.players, cur);
            }
        }
    }
}

}  // namespace
}  // namespace mahcu::fast
