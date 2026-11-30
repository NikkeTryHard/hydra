// Cold-path transitions and State <-> FastBatch pack/unpack kernels.
//
// Handles the ~1.6% rare transitions (Kan, Ron, Tsumo, Riichi, Kyuushu,
// round/game reset, tenpai yaku evaluation, full riichi tenpai check) using the
// exact shared reference headers so rule semantics can never drift.
#include "fast_state.hpp"

#include "h3sim/engine.hpp"
#include "h3sim/evaluate.hpp"
#include "h3sim/round.hpp"
#include "h3sim/rules.hpp"

#include <cuda_runtime.h>

namespace h3sim::fast {
namespace {

constexpr unsigned int kColdBlockThreads = 64;

__device__ void pack_state_to_fast(const State &state, u32 deal, DeviceBatch &batch, int lane,
                                   bool preserve_rng_and_dec, bool write_deck = true,
                                   int history_start = 0, bool write_river_and_melds = true) {
    auto hidx = [lane](int f) -> u32 { return aosoa_idx(lane, kHotWords, f); };

    u32 hi_yaku = write_river_and_melds ? 0U : (batch.hot[hidx(kHiMasksAndYaku)] & 0xFF00U);
    u32 flags0 = 0U;
    u32 dmeta = 0U;
    u32 first_riv = 0xFFFFFFFFU;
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

        dmeta |= (static_cast<u32>(dcnt) & 0x1FU) << static_cast<u32>(p * 5);
        if (state.round.score[p] >= kRiichiBetScore) {
            dmeta |= 1U << static_cast<u32>(20 + p);
        }

        bool has_pon = false;
        const int mcnt = static_cast<int>(state.players.meld_counts[p]);
        if (write_river_and_melds) {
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
    batch.hot[hidx(kHiMasksAndYaku)] = hi_yaku | 0xFFFF0000U; // last_yaku tiles = -1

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
    batch.hot[hidx(kDiscAndMeta)] = dmeta; // yaku_stale=0, cold_mode=0
    if (write_river_and_melds) {
        batch.hot[hidx(kFirstRiver)] = first_riv;
    }
    batch.hot[hidx(kStepCount)] = static_cast<u32>(state.step_count);
    if (!preserve_rng_and_dec) {
        batch.hot[hidx(kDecDone)] = 0U;
    }
    batch.hot[hidx(kColdAction)] = tenpai_bits << 16U;

    if (write_deck) {
        for (int i = 0; i < kPhysicalTiles; ++i) {
            batch.deck[aosoa_idx(lane, kPhysicalTiles, i)] = static_cast<u8>(state.round.deck[i]);
        }
    }
    const int rstep = state.round.round_step;
    for (int i = history_start; i < rstep && i < kActionHistoryLength; ++i) {
        batch.history[aosoa_idx(lane, kActionHistoryLength, i)] = pack_history_entry(
                static_cast<int>(state.round.action_history[0][i]),
                static_cast<int>(state.round.action_history[1][i]),
                static_cast<int>(state.round.action_history[2][i]));
    }

    ColdMeta &cm = batch.cold[lane];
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

__device__ void unpack_fast_to_state(const DeviceBatch &batch, int lane, State &state, u32 &deal,
                                     const Tables &tables, const EngineConfig &config,
                                     bool materialize_yaku, bool load_history = true,
                                     bool load_full_deck = true) {
    auto hidx = [lane](int f) -> u32 { return aosoa_idx(lane, kHotWords, f); };

    if (load_history) {
        reset_state(state);
    }

    const u32 hi_yaku = batch.hot[hidx(kHiMasksAndYaku)];
    const u32 flags0 = batch.hot[hidx(kFlags0)];
    const u32 flags1 = batch.hot[hidx(kFlags1)];
    const u32 rpack = batch.hot[hidx(kRoundPack)];
    const u32 dmeta = batch.hot[hidx(kDiscAndMeta)];
    const ColdMeta &cm = batch.cold[lane];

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
        state.players.hand_with_red[p][4] = static_cast<i8>(state.players.hand_with_red[p][4] - r5m);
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
            state.players.legal_action_mask[p][a] = static_cast<u8>((pm0 >> static_cast<u32>(a)) & 1U);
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

    if (load_full_deck || state.round.round_step >= kActionHistoryLength - 16) {
        for (int i = 0; i < kPhysicalTiles; ++i) {
            state.round.deck[i] = static_cast<i8>(batch.deck[aosoa_idx(lane, kPhysicalTiles, i)]);
        }
    } else {
        // Only dead wall (0..13: rinshan + kan dora indicators) and the short
        // live draw window below next_deck_ix can ever be read before a round
        // reset replaces the entire deck.
        for (int i = 0; i < kDeadWallTiles; ++i) {
            state.round.deck[i] = static_cast<i8>(batch.deck[aosoa_idx(lane, kPhysicalTiles, i)]);
        }
        const int hi = state.round.next_deck_ix < kPhysicalTiles ? state.round.next_deck_ix
                                                                 : (kPhysicalTiles - 1);
        const int lo = (hi - 12 > kDeadWallTiles) ? (hi - 12) : kDeadWallTiles;
        for (int i = lo; i <= hi; ++i) {
            state.round.deck[i] = static_cast<i8>(batch.deck[aosoa_idx(lane, kPhysicalTiles, i)]);
        }
    }
    if (load_history) {
        const int rstep = state.round.round_step;
        for (int i = 0; i < rstep && i < kActionHistoryLength; ++i) {
            const u16 h = batch.history[aosoa_idx(lane, kActionHistoryLength, i)];
            state.round.action_history[0][i] = static_cast<i8>((h >> 9U) & 3U);
            state.round.action_history[1][i] = static_cast<i8>(h & 0x7FU);
            state.round.action_history[2][i] = static_cast<i8>(static_cast<int>((h >> 7U) & 3U) - 1);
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

__global__ void fast_reset_kernel(DeviceBatch batch, u64 base_seed, Tables tables,
                                  EngineConfig config) {
    const int lane = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (lane >= batch.games) {
        return;
    }
    const u64 seed = lane_seed(base_seed, lane);
    u32 deal = 0U;
    State state;
    reset_with_seed(tables, state, seed, deal, config);
    pack_state_to_fast(state, deal, batch, lane, false);
}

__global__ void pack_states_kernel(const State *states, const u32 *deals, DeviceBatch batch) {
    const int lane = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (lane >= batch.games) {
        return;
    }
    pack_state_to_fast(states[lane], deals[lane], batch, lane, false);
}

__global__ void unpack_states_kernel(DeviceBatch batch, State *states, u32 *deals, Tables tables,
                                     EngineConfig config) {
    const int lane = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (lane >= batch.games) {
        return;
    }
    u32 deal = 0U;
    State state;
    unpack_fast_to_state(batch, lane, state, deal, tables, config, true);
    states[lane] = state;
    deals[lane] = deal;
}

__device__ __forceinline__ bool state_needs_cold(const State &s) {
    if (s.terminated || s.truncated) {
        return true;
    }
    if (s.round.is_haitei || s.round.can_after_kan ||
        s.round.next_deck_ix <= s.round.last_deck_ix ||
        s.round.round_step >= kActionHistoryLength - 1) {
        return true;
    }
    int tot_kan = 0;
    for (int p = 0; p < kPlayers; ++p) {
        if (s.players.riichi_declared[p]) {
            return true;
        }
        tot_kan += s.players.n_kan[p];
    }
    return s.round.n_kan_doras < tot_kan;
}

// Unified cold-path + straggler-drain kernel with a single `step_with_seed<true>`
// instantiation. When `is_drain == 0`, processes `cold_queue` and continues
// stepping any game that stays in a cold-triggering state (e.g. haitei draw ->
// exhaustive draw -> round transition, riichi -> discard, kan -> rinshan discard)
// in one unpack/repack. When `is_drain != 0`, drains the final straggler tail.
__global__ void self_play_cold_kernel(DeviceBatch batch, Tables tables, EngineConfig config,
                                      u64 base_seed, int target_decisions, int is_drain) {
    const u32 count = (is_drain != 0) ? static_cast<u32>(batch.games) : *batch.cold_count;
    for (u32 idx = blockIdx.x * blockDim.x + threadIdx.x; idx < count;
         idx += gridDim.x * blockDim.x) {
        const int lane = (is_drain != 0) ? static_cast<int>(idx) : batch.cold_queue[idx];
        auto hidx = [lane](int f) -> u32 { return aosoa_idx(lane, kHotWords, f); };

        u32 dec_done = batch.hot[hidx(kDecDone)];
        u32 mode = kColdNone;
        if (is_drain != 0) {
            if (static_cast<int>(dec_done) >= target_decisions) {
                continue;
            }
        } else {
            const u32 dmeta = batch.hot[hidx(kDiscAndMeta)];
            mode = (dmeta >> 29U) & 7U;
            if (mode == kColdNone) {
                continue;
            }
        }

        const u64 seed = lane_seed(base_seed, lane);
        u32 deal = 0U;
        State state;
        u32 old_deal = 0U;
        int old_rstep = 0;
        bool have_action = false;
        int act = -1;
        bool force_one = false;

        if (is_drain == 0 && mode == kColdResetOnly) {
            deal = batch.cold[lane].deal;
            old_deal = deal;
            state.terminated = 1;
            state.truncated = 0;
            force_one = true;
        } else {
            unpack_fast_to_state(batch, lane, state, deal, tables, config, false, false,
                                 is_drain != 0);
            old_deal = deal;
            old_rstep = state.round.round_step;
            if (is_drain == 0 && mode == kColdFullStep) {
                act = static_cast<int>(batch.hot[hidx(kColdAction)] & 0xFFU) - 1;
                have_action = true;
                force_one = true;
            } else if (is_drain == 0 && mode == kColdAdvanceOnly) {
                advance_to_next_decision(state, tables, config.rules);
                if (state.terminated || state.truncated) {
                    for (int p = 0; p < kPlayers; ++p) {
                        state.rewards[p] = 0.0F;
                    }
                }
                if (state.round.terminated_round && config.one_round) {
                    state.terminated = true;
                }
                if (config.auto_round_end && !config.one_round && state.round.terminated_round &&
                    !state.terminated) {
                    WallSlot slot;
                    prepare_next_wall(tables, config.rules, seed, deal, slot);
                    ++deal;
                    start_next_round_or_end_game<true>(tables, state, slot.round, config.rules);
                }
                if (state.terminated) {
                    const int current = state.current_player;
                    for (int a = 0; a < kMaxActions; ++a) {
                        state.players.legal_action_mask[current][a] = 1U;
                    }
                    sync_env_mask(state);
                }
                ++dec_done;
            }
        }

        WallRng rng{static_cast<u64>(batch.hot[hidx(kRngLo)]) |
                    (static_cast<u64>(batch.hot[hidx(kRngHi)]) << 32U)};
        bool rng_dirty = false;
        bool ran_step = false;

        while (force_one || (static_cast<int>(dec_done) < target_decisions &&
                             ((is_drain != 0) || state_needs_cold(state)))) {
            if (!have_action) {
                if (state.terminated || state.truncated) {
                    reset_with_seed<true>(tables, state, seed, deal, config);
                }
                act = choose_self_play_action(state, rng);
                rng_dirty = true;
            }
            step_with_seed<true>(tables, state, act, seed, deal, config);
            ++dec_done;
            have_action = false;
            force_one = false;
            ran_step = true;
        }

        if (rng_dirty) {
            batch.hot[hidx(kRngLo)] = static_cast<u32>(rng.state);
            batch.hot[hidx(kRngHi)] = static_cast<u32>(rng.state >> 32U);
        }
        batch.hot[hidx(kDecDone)] = dec_done;

        const bool round_changed = (deal != old_deal) || (state.round.round_step < old_rstep);
        const int hist_start =
                round_changed
                        ? 0
                        : (old_rstep >= kActionHistoryLength ? kActionHistoryLength - 1 : old_rstep);
        const bool write_rm = ran_step || (mode != kColdAdvanceOnly) || round_changed;
        pack_state_to_fast(state, deal, batch, lane, true, round_changed, hist_start, write_rm);
    }
}

} // namespace

void launch_fast_reset(DeviceBatch batch, u64 base_seed, Tables tables, const EngineConfig &config,
                       cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        (void)cudaFuncSetCacheConfig(fast_reset_kernel, cudaFuncCachePreferL1);
        configured = true;
    }
    const unsigned int blocks =
            (static_cast<unsigned int>(batch.games) + kColdBlockThreads - 1U) / kColdBlockThreads;
    fast_reset_kernel<<<blocks, kColdBlockThreads, 0, stream>>>(batch, base_seed, tables, config);
}

void launch_pack_states(const State *states, const u32 *deals, u64 /*base_seed*/, DeviceBatch batch,
                        cudaStream_t stream) {
    const unsigned int blocks =
            (static_cast<unsigned int>(batch.games) + kColdBlockThreads - 1U) / kColdBlockThreads;
    pack_states_kernel<<<blocks, kColdBlockThreads, 0, stream>>>(states, deals, batch);
}

void launch_unpack_states(DeviceBatch batch, State *states, u32 *deals, Tables tables,
                          const EngineConfig &config, cudaStream_t stream) {
    const unsigned int blocks =
            (static_cast<unsigned int>(batch.games) + kColdBlockThreads - 1U) / kColdBlockThreads;
    unpack_states_kernel<<<blocks, kColdBlockThreads, 0, stream>>>(batch, states, deals, tables,
                                                                   config);
}

void launch_fast_cold_step(DeviceBatch batch, Tables tables, const EngineConfig &config,
                           u64 base_seed, int target_decisions, cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        (void)cudaFuncSetCacheConfig(self_play_cold_kernel, cudaFuncCachePreferL1);
        configured = true;
    }
    // 144 blocks (3 blocks/SM x 48 SMs = 9,216 threads x 4.5 KB stack = 41.5 MB)
    // keeps all resident cold local stacks inside the 48 MiB L2 cache.
    constexpr unsigned int kMaxColdBlocks = 144;
    const unsigned int needed =
            (static_cast<unsigned int>(batch.games) + kColdBlockThreads - 1U) / kColdBlockThreads;
    const unsigned int blocks = needed < kMaxColdBlocks ? needed : kMaxColdBlocks;
    self_play_cold_kernel<<<blocks, kColdBlockThreads, 0, stream>>>(
            batch, tables, config, base_seed, target_decisions, 0);
}

void launch_fast_drain_stragglers(DeviceBatch batch, Tables tables, const EngineConfig &config,
                                  u64 base_seed, int target_decisions, cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        (void)cudaFuncSetCacheConfig(self_play_cold_kernel, cudaFuncCachePreferL1);
        configured = true;
    }
    const unsigned int blocks =
            (static_cast<unsigned int>(batch.games) + kColdBlockThreads - 1U) / kColdBlockThreads;
    self_play_cold_kernel<<<blocks, kColdBlockThreads, 0, stream>>>(
            batch, tables, config, base_seed, target_decisions, 1);
}

} // namespace h3sim::fast
