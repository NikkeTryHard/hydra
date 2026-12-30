// Cold-path State-to-AoSoA-32 packer.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "../fast_hand.hpp"
#include "../fast_state.hpp"
#include "cold_state_detail.cuh"
#include "mahcu/engine.hpp"

namespace mahcu::fast {
namespace {

__device__ void pack_state_to_fast(
    const State& state,
    u32 deal,
    DeviceBatch& batch,
    int lane,
    bool preserve_rng_and_dec,
    bool write_deck = true,
    int history_start = 0,
    bool write_river_and_melds = true,
    const int* old_dcnt = nullptr,
    const int* old_mcnt = nullptr,
    const int* old_nkan = nullptr
) {
    auto hidx = [lane](int f) -> u32 {
        return aosoa_idx(lane, kHotWords, f);
    };

    u32 hi_yaku = write_river_and_melds ? 0U : (batch.hot[hidx(kHiMasksAndYaku)] & 0xFF00U);
    u32 flags0 = 0U;
    u32 dmeta = 0U;
    u32 first_riv =
        (write_river_and_melds && old_dcnt != nullptr) ? batch.hot[hidx(kFirstRiver)] : 0xFFFFFFFFU;
    u32 claim_lo = 0U;
    u32 claim_hi = 0U;
    u32 tenpai_bits = 0U;

    for (int p = 0; p < kPlayers; ++p) {
        u32 hm = 0U, hp = 0U, hs = 0U, hz = 0U;
        u32 sm = 0U, sp = 0U, ss = 0U;
        for (int r = 0; r < 9; ++r) {
            const u32 cm = static_cast<u32>(state.players.hand[p][r]);
            const u32 cp = static_cast<u32>(state.players.hand[p][9 + r]);
            const u32 cs = static_cast<u32>(state.players.hand[p][18 + r]);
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
            hz |= static_cast<u32>(state.players.hand[p][27 + h]) << static_cast<u32>(h * 3);
        }
        if (state.players.hand_with_red[p][34] > 0) {
            hz |= 1U << 21U;
        }
        if (state.players.hand_with_red[p][35] > 0) {
            hz |= 1U << 22U;
        }
        if (state.players.hand_with_red[p][36] > 0) {
            hz |= 1U << 23U;
        }
        hz |= (static_cast<u32>(state.players.meld_counts[p]) & 7U) << 24U;
        hz |= (static_cast<u32>(state.players.n_kan[p]) & 7U) << 27U;

        batch.hot[hidx(kHandM0 + p)] = hm;
        batch.hot[hidx(kHandP0 + p)] = hp;
        batch.hot[hidx(kHandS0 + p)] = hs;
        batch.hot[hidx(kHandZ0 + p)] = hz;

        u64 cw = 0ULL;
        for (int t = 0; t < kTileTypes; ++t) {
            if (state.players.can_win[p][t]) {
                cw |= 1ULL << static_cast<u32>(t);
            }
        }
        if (cw != 0ULL) {
            tenpai_bits |= 1U << static_cast<u32>(p);
        }
        batch.hot[hidx(kCanWinLo0 + p)] = static_cast<u32>(cw);
        hi_yaku |= (static_cast<u32>(cw >> 32U) & 3U) << static_cast<u32>(p * 2);

        const int dcnt = static_cast<int>(state.players.discard_counts[p]);
        if (write_river_and_melds) {
            if (old_dcnt != nullptr) {
                u32 rm_lo = batch.hot[hidx(kRiverMaskLo0 + p)];
                u32 rm_hi = (batch.hot[hidx(kHiMasksAndYaku)] >> static_cast<u32>(8 + p * 2)) & 3U;
                const int start_s = (old_dcnt[p] > 0) ? (old_dcnt[p] - 1) : 0;
                for (int s = start_s; s < dcnt && s < kMaxRiverTiles; ++s) {
                    const u16 rv = state.players.river[p][s];
                    batch.river[aosoa_idx(lane, 96, p * kMaxRiverTiles + s)] = rv;
                    if (s >= old_dcnt[p]) {
                        const int rt = river_tile(rv);
                        if (rt >= 0) {
                            const u32 tt = static_cast<u32>(to_tile_type(rt));
                            if (tt < 32U) {
                                rm_lo |= 1U << tt;
                            } else {
                                rm_hi |= 1U << (tt - 32U);
                            }
                            if (s == 0) {
                                const u32 sh = static_cast<u32>(p * 8);
                                first_riv =
                                    (first_riv & ~(0xFFU << sh)) | (static_cast<u32>(rt) << sh);
                            }
                        }
                    }
                }
                batch.hot[hidx(kRiverMaskLo0 + p)] = rm_lo;
                hi_yaku |= rm_hi << static_cast<u32>(8 + p * 2);
            } else {
                u64 rmask = 0ULL;
                for (int s = 0; s < dcnt && s < kMaxRiverTiles; ++s) {
                    const u16 rv = state.players.river[p][s];
                    batch.river[aosoa_idx(lane, 96, p * kMaxRiverTiles + s)] = rv;
                    const int rt = river_tile(rv);
                    if (rt >= 0) {
                        rmask |= 1ULL << static_cast<u32>(to_tile_type(rt));
                        if (s == 0) {
                            const u32 sh = static_cast<u32>(p * 8);
                            first_riv = (first_riv & ~(0xFFU << sh)) | (static_cast<u32>(rt) << sh);
                        }
                    }
                }
                batch.hot[hidx(kRiverMaskLo0 + p)] = static_cast<u32>(rmask);
                hi_yaku |= (static_cast<u32>(rmask >> 32U) & 3U) << static_cast<u32>(8 + p * 2);
            }
        }

        dmeta |= (static_cast<u32>(dcnt) & 0x1FU) << static_cast<u32>(p * 5);
        if (state.round.score[p] >= kRiichiBetScore) {
            dmeta |= 1U << static_cast<u32>(20 + p);
        }

        bool has_pon = false;
        const int mcnt = static_cast<int>(state.players.meld_counts[p]);
        const bool write_melds = write_river_and_melds &&
            (old_mcnt == nullptr || mcnt != old_mcnt[p] ||
             static_cast<int>(state.players.n_kan[p]) != old_nkan[p]);
        if (write_melds) {
            for (int s = 0; s < kMaxMelds; ++s) {
                const u16 mv = state.players.melds[p][s];
                batch.melds[aosoa_idx(lane, 16, p * kMaxMelds + s)] = mv;
                if (s < mcnt && meld_is_pon(mv)) {
                    has_pon = true;
                }
            }
        } else {
            for (int s = 0; s < mcnt && s < kMaxMelds; ++s) {
                if (meld_is_pon(state.players.melds[p][s])) {
                    has_pon = true;
                }
            }
        }
        if (has_pon) {
            dmeta |= 1U << static_cast<u32>(24 + p);
        }

        if (state.players.riichi[p]) {
            flags0 |= 1U << static_cast<u32>(0 + p);
        }
        if (state.players.riichi_declared[p]) {
            flags0 |= 1U << static_cast<u32>(4 + p);
        }
        if (state.players.double_riichi[p]) {
            flags0 |= 1U << static_cast<u32>(8 + p);
        }
        if (state.players.ippatsu[p]) {
            flags0 |= 1U << static_cast<u32>(12 + p);
        }
        if (state.players.furiten_by_discard[p]) {
            flags0 |= 1U << static_cast<u32>(16 + p);
        }
        if (state.players.furiten_by_pass[p]) {
            flags0 |= 1U << static_cast<u32>(20 + p);
        }
        if (state.players.is_hand_concealed[p]) {
            flags0 |= 1U << static_cast<u32>(24 + p);
        }
        if (state.players.has_won[p]) {
            flags0 |= 1U << static_cast<u32>(28 + p);
        }

        u32 pm0 = 0U, pm1 = 0U, pm2 = 0U;
        for (int a = 0; a < 32; ++a) {
            if (state.players.legal_action_mask[p][a] != 0U) {
                pm0 |= 1U << static_cast<u32>(a);
            }
        }
        for (int a = 0; a < 32; ++a) {
            if (state.players.legal_action_mask[p][32 + a] != 0U) {
                pm1 |= 1U << static_cast<u32>(a);
            }
        }
        for (int a = 0; a < kMaxActions - 64; ++a) {
            if (state.players.legal_action_mask[p][64 + a] != 0U) {
                pm2 |= 1U << static_cast<u32>(a);
            }
        }
        batch.pmask[aosoa_idx(lane, 12, p * 3 + 0)] = pm0;
        batch.pmask[aosoa_idx(lane, 12, p * 3 + 1)] = pm1;
        batch.pmask[aosoa_idx(lane, 12, p * 3 + 2)] = pm2;
        set_claim(claim_lo, claim_hi, p, (pm2 >> 10U) & 0x7FFU);
    }

    u32 em0 = 0U, em1 = 0U, em2 = 0U;
    for (int a = 0; a < 32; ++a) {
        if (state.legal_action_mask[a] != 0U) {
            em0 |= 1U << static_cast<u32>(a);
        }
    }
    for (int a = 0; a < 32; ++a) {
        if (state.legal_action_mask[32 + a] != 0U) {
            em1 |= 1U << static_cast<u32>(a);
        }
    }
    for (int a = 0; a < kMaxActions - 64; ++a) {
        if (state.legal_action_mask[64 + a] != 0U) {
            em2 |= 1U << static_cast<u32>(a);
        }
    }
    batch.hot[hidx(kEnvMask0)] = em0;
    batch.hot[hidx(kEnvMask1)] = em1;
    batch.hot[hidx(kEnvMask2)] = em2;
    batch.hot[hidx(kClaimLo)] = claim_lo;
    batch.hot[hidx(kClaimHi)] = claim_hi;
    batch.hot[hidx(kHiMasksAndYaku)] = hi_yaku | 0xFFFF0000U;  // last_yaku tiles = -1

    u32 flags1 = 0U;
    for (int p = 0; p < kPlayers; ++p) {
        if (state.players.has_nagashi_mangan[p]) {
            flags1 |= 1U << static_cast<u32>(p);
        }
        if (state.pending_winners[p]) {
            flags1 |= 1U << static_cast<u32>(4 + p);
        }
    }
    flags1 |= (static_cast<u32>(state.current_player) & 3U) << 8U;
    flags1 |= (static_cast<u32>(state.round.dealer) & 3U) << 10U;
    flags1 |= (static_cast<u32>(state.round.last_player + 1) & 7U) << 12U;
    flags1 |= (static_cast<u32>(state.round.last_draw + 1) & 0x3FU) << 15U;
    flags1 |= (static_cast<u32>(state.round.target + 1) & 0x3FU) << 21U;
    if (state.round.draw_next) {
        flags1 |= 1U << 27U;
    }
    if (state.round.kan_declared) {
        flags1 |= 1U << 28U;
    }
    if (state.round.can_after_kan) {
        flags1 |= 1U << 29U;
    }
    if (state.round.is_haitei) {
        flags1 |= 1U << 30U;
    }
    if (state.round.is_abortive_draw_normal) {
        flags1 |= 1U << 31U;
    }

    u32 rpack = static_cast<u32>(static_cast<u8>(static_cast<i8>(state.round.next_deck_ix))) |
        (static_cast<u32>(static_cast<u8>(state.round.last_deck_ix)) << 8U) |
        ((static_cast<u32>(state.round.round_step) & 0xFFU) << 16U) |
        ((static_cast<u32>(state.round.n_kan_doras) & 7U) << 24U);
    if (state.round.terminated_round) {
        rpack |= 1U << 27U;
    }
    if (state.terminated) {
        rpack |= 1U << 28U;
    }
    if (state.truncated) {
        rpack |= 1U << 29U;
    }
    if (state.round.history_overflow) {
        rpack |= 1U << 30U;
    }
    if (state.round.can_robbing_kan) {
        rpack |= 1U << 31U;
    }

    batch.hot[hidx(kFlags0)] = flags0;
    batch.hot[hidx(kFlags1)] = flags1;
    batch.hot[hidx(kRoundPack)] = rpack;
    batch.hot[hidx(kDiscAndMeta)] = dmeta;  // yaku_stale=0, cold_mode=0
    if (write_river_and_melds &&
        (old_dcnt == nullptr || first_riv != batch.hot[hidx(kFirstRiver)])) {
        batch.hot[hidx(kFirstRiver)] = first_riv;
    }
    batch.hot[hidx(kStepCount)] = static_cast<u32>(state.step_count);
    if (!preserve_rng_and_dec) {
        batch.hot[hidx(kDecDone)] = 0U;
    }
    batch.hot[hidx(kColdAction)] = tenpai_bits << 16U;

    if (write_deck) {
        // The wall is game-major, so one lane owns a contiguous 144-byte run:
        // 36 assembled u32 words cost five cache sectors instead of 136
        // scattered byte stores. Bytes 136..139 hold seat_draw_cnt[0..3] and
        // byte 140 mirrors per_seat_queues.
        u32* const deck32 = reinterpret_cast<u32*>(batch.deck + deck_idx(lane, 0));
        for (int w = 0; w < kDeckStride / 4; ++w) {
            u32 v = 0U;
            for (int k = 0; k < 4; ++k) {
                const int i = 4 * w + k;
                if (i < kPhysicalTiles) {
                    v |= static_cast<u32>(static_cast<u8>(state.round.deck[i])) << (8 * k);
                } else if (i >= kDeckSeatCntOff && i < kDeckSeatCntOff + kPlayers) {
                    v |= static_cast<u32>(state.round.seat_draw_cnt[i - kDeckSeatCntOff])
                        << (8 * k);
                } else if (i == kDeckPerSeatFlagOff) {
                    v |= static_cast<u32>(state.round.per_seat_queues != 0U ? 1U : 0U) << (8 * k);
                }
            }
            deck32[w] = v;
        }
    } else if (state.round.per_seat_queues != 0U) {
        // Same-round cold steps may consume live-wall draws, updating sentinels
        // in [14..83] and seat_draw_cnt[0..3]. Keep [84..135] untouched because
        // partial unpack only loaded [0..83].
        for (int i = kDeadWallTiles; i <= kFirstDrawIndex; ++i) {
            batch.deck[deck_idx(lane, i)] = static_cast<u8>(state.round.deck[i]);
        }
        for (int p = 0; p < kPlayers; ++p) {
            batch.deck[deck_idx(lane, kDeckSeatCntOff + p)] = state.round.seat_draw_cnt[p];
        }
        batch.deck[deck_idx(lane, kDeckPerSeatFlagOff)] = 1U;
    }
    const int rstep = state.round.round_step;
    for (int i = history_start; i < rstep && i < kActionHistoryLength; ++i) {
        batch.history[aosoa_idx(lane, kActionHistoryLength, i)] = pack_history_entry(
            static_cast<int>(state.round.action_history[0][i]),
            static_cast<int>(state.round.action_history[1][i]),
            static_cast<int>(state.round.action_history[2][i])
        );
    }

    ColdMeta& cm = batch.cold[lane];
    for (int p = 0; p < kPlayers; ++p) {
        cm.score[p] = state.round.score[p];
        cm.order_points[p] = state.round.order_points[p];
        cm.rewards[p] = state.rewards[p];
        cm.pending_rewards[p] = state.pending_rewards[p];
        cm.init_wind[p] = state.round.init_wind[p];
        cm.seat_wind[p] = state.round.seat_wind[p];
        cm.has_yaku[p][0] = state.players.has_yaku[p][0] ? 1U : 0U;
        cm.has_yaku[p][1] = state.players.has_yaku[p][1] ? 1U : 0U;
        cm.fan[p][0] = state.players.fan[p][0];
        cm.fan[p][1] = state.players.fan[p][1];
        cm.fu[p][0] = state.players.fu[p][0];
        cm.fu[p][1] = state.players.fu[p][1];
    }
    for (int i = 0; i < kMaxDoraIndicators; ++i) {
        cm.dora_indicators[i] = state.round.dora_indicators[i];
        cm.ura_dora_indicators[i] = state.round.ura_dora_indicators[i];
    }
    cm.honba = state.round.honba;
    cm.deal = deal;
    cm.round = state.round.round;
    cm.round_limit = state.round.round_limit;
    cm.kyotaku = state.round.kyotaku;
    cm.dummy_count = state.round.dummy_count;
}

}  // namespace
}  // namespace mahcu::fast
