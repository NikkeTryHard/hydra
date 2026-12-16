// Cold-path transitions, plus the kernels that pack and unpack between State and FastBatch.
//
// Handles the ~1.6% rare transitions (Kan, Ron, Tsumo, Riichi, Kyuushu,
// round/game reset, tenpai yaku evaluation, full riichi tenpai check) using the
// exact shared reference headers so rule semantics can never drift.
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>

#include "fast_launch.hpp"
#include "fast_state.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/evaluate.hpp"
#include "mahcu/round.hpp"
#include "mahcu/rules.hpp"

namespace mahcu::fast {

namespace {

constexpr unsigned int kColdBlockThreads = 64;

// One warp of 32 threads forms one block and handles one cold game. The whole
// State and the lazily filled WallSlot live in shared memory, so the cold path
// never puts the 2,256-byte state or the 432-byte prepared round in local memory,
// and all 32 lanes cooperate on the unpack and pack. At about 2.9 KB per block,
// eight blocks stay resident per SM.
constexpr unsigned int kColdWarpThreads = 32;

struct alignas(16) ColdShared {
    State state;
    WallSlot slot;
    u32 hw[kHotWords];
    int old_dcnt[kPlayers];
    int old_mcnt[kPlayers];
    int old_nkan[kPlayers];
    u32 old_deal;
    int old_rstep;
    u32 deal;
    int hist_start;
    int write_rm;
    int round_changed;
};

constexpr int kStateU32s = static_cast<int>(sizeof(State) / sizeof(u32));
static_assert(sizeof(State) % sizeof(u32) == 0U, "State must be a whole number of u32 words");

// Full-warp OR reduction; every lane receives the result.
__device__ __forceinline__ u32 warp_or_u32(u32 value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value |= __shfl_xor_sync(0xFFFFFFFFU, value, offset);
    }
    return value;
}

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

__global__ void fast_reset_kernel(
    DeviceBatch batch,
    u64 base_seed,
    Tables tables,
    EngineConfig config
) {
    const int lane = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (lane >= batch.games) {
        return;
    }
    const u64 seed = resolve_lane_seed(batch, base_seed, lane);
    u32 deal = 0U;
    State state;
    reset_with_seed(tables, state, seed, deal, config);
    pack_state_to_fast(state, deal, batch, lane, false);
}

// Fallback for the lanes the zero-spill `fast_init_reset_kernel` bounced into
// the cold queue (~0.5%: resets whose reference yaku judgement cannot be
// proven in registers). Rebuilds that game's initial round with the exact
// reference rule code and repacks it; only queued lanes are touched.
__global__ void fast_reset_fallback_kernel(
    DeviceBatch batch,
    u64 base_seed,
    Tables tables,
    EngineConfig config
) {
    const u32 count = *batch.cold_count;
    const u32 chunk = (count + gridDim.x - 1U) / gridDim.x;
    const u32 start = blockIdx.x * chunk;
    const u32 end = (start + chunk < count) ? (start + chunk) : count;
    for (u32 idx = start + static_cast<u32>(threadIdx.x); idx < end; idx += kColdBlockThreads) {
        const int lane = batch.cold_queue[idx];
        const u64 seed = resolve_lane_seed(batch, base_seed, lane);
        u32 deal = 0U;
        WallSlot slot;
        WallRng drng = dealer_rng_init(seed);
        const int dealer = static_cast<int>(rng_below(drng, kPlayers));
        const u32 wall_key = config.crn_round_wall_key ? crn_wall_key(0, 0) : deal;
        prepare_next_wall(tables, config.rules, seed, wall_key, slot);
        ++deal;
        State state;
        reset_with_dealer(tables, state, dealer, slot.round, config);
        pack_state_to_fast(state, deal, batch, lane, false);
    }
}

__global__ void pack_states_kernel(const State* states, const u32* deals, DeviceBatch batch) {
    const int lane = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (lane >= batch.games) {
        return;
    }
    pack_state_to_fast(states[lane], deals[lane], batch, lane, false);
}

__global__ void unpack_states_kernel(
    DeviceBatch batch,
    State* states,
    u32* deals,
    Tables tables,
    EngineConfig config
) {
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

__device__ __forceinline__ bool state_needs_cold(const State& s) {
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

// Legacy single-lane cold kernel, kept for launch_fast_drain_stragglers. It uses
// one step_core<true> instantiation and a WallSlot supplied by the caller.
// When is_drain is 0, the kernel processes cold_queue and keeps stepping any game
// that remains in a cold-triggering state, such as a haitei draw continuing into
// an exhaustive draw or a round transition, or a riichi continuing into a
// discard, all inside one unpack and repack. When is_drain is nonzero, it drains
// the final straggler tail.
__global__ void self_play_cold_kernel(
    DeviceBatch batch,
    Tables tables,
    EngineConfig config,
    u64 base_seed,
    int target_decisions,
    int is_drain
) {
    const u32 count = (is_drain != 0) ? static_cast<u32>(batch.games) : *batch.cold_count;
    // Huge multi-burst waves take contiguous block chunks: one block owns a
    // run of adjacent games, so the AoSoA-32 lines it streams stay in L2, and
    // every block gets the same number of games instead of one grid-stride
    // pass whose tail blocks finish early. The straggler drain keeps the plain
    // grid-stride walk over `batch.games`.
    u32 idx_first = 0U;
    u32 idx_end = 0U;
    u32 idx_step = 0U;
    if (is_drain != 0) {
        idx_first = blockIdx.x * blockDim.x + threadIdx.x;
        idx_end = count;
        idx_step = gridDim.x * blockDim.x;
    } else {
        const u32 chunk = (count + gridDim.x - 1U) / gridDim.x;
        const u32 start = blockIdx.x * chunk;
        idx_first = start + threadIdx.x;
        idx_end = (start + chunk < count) ? (start + chunk) : count;
        idx_step = kColdBlockThreads;
    }
    for (u32 idx = idx_first; idx < idx_end; idx += idx_step) {
        const int lane = (is_drain != 0) ? static_cast<int>(idx) : batch.cold_queue[idx];
        auto hidx = [lane](int f) -> u32 {
            return aosoa_idx(lane, kHotWords, f);
        };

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

        const u64 seed = resolve_lane_seed(batch, base_seed, lane);
        u32 deal = 0U;
        State state;
        u32 old_deal = 0U;
        int old_rstep = 0;
        int old_dcnt[kPlayers] = {};
        int old_mcnt[kPlayers] = {};
        int old_nkan[kPlayers] = {};
        bool have_action = false;
        int act = -1;
        bool force_one = false;
        bool rebuilt_round = false;
        // One slot for the whole game: `step_with_seed`/`reset_with_seed` each
        // built their own `WallSlot` (a 432 B local temporary) per call.
        WallSlot slot;

        if (is_drain == 0 && mode == kColdResetOnly) {
            deal = batch.cold[lane].deal;
            old_deal = deal;
            state.terminated = 1;
            state.truncated = 0;
            force_one = true;
        } else {
            unpack_fast_to_state(
                batch,
                lane,
                state,
                deal,
                tables,
                config,
                false,
                false,
                is_drain != 0
            );
            old_deal = deal;
            old_rstep = state.round.round_step;
            for (int p = 0; p < kPlayers; ++p) {
                old_dcnt[p] = static_cast<int>(state.players.discard_counts[p]);
                old_mcnt[p] = static_cast<int>(state.players.meld_counts[p]);
                old_nkan[p] = static_cast<int>(state.players.n_kan[p]);
            }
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
                    const u32 wall_key =
                        next_round_wall_key(state, deal, config.crn_round_wall_key);
                    prepare_next_wall(tables, config.rules, seed, wall_key, slot);
                    ++deal;
                    if (!start_next_round_or_end_game<true>(
                            tables,
                            state,
                            slot.round,
                            config.rules
                        )) {
                        rebuilt_round = true;
                    }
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

        WallRng rng{
            static_cast<u64>(batch.hot[hidx(kRngLo)]) |
            (static_cast<u64>(batch.hot[hidx(kRngHi)]) << 32U)
        };
        bool rng_dirty = false;
        bool ran_step = false;
        while (force_one ||
               (target_decisions >= 0 && static_cast<int>(dec_done) < target_decisions &&
                ((is_drain != 0) || state_needs_cold(state)))) {
            if (!have_action) {
                if (state.terminated || state.truncated) {
                    // Inlined `reset_with_seed<true>`: the caller-owned slot is
                    // reused instead of a fresh 432 B local copy per reset.
                    WallRng drng = dealer_rng_init(seed);
                    const int dealer = static_cast<int>(rng_below(drng, kPlayers));
                    const u32 wall_key = config.crn_round_wall_key ? crn_wall_key(0, 0) : deal;
                    prepare_next_wall(tables, config.rules, seed, wall_key, slot);
                    ++deal;
                    reset_with_dealer<true>(tables, state, dealer, slot.round, config);
                    rebuilt_round = true;
                }
                act = choose_self_play_action(state, rng);
                rng_dirty = true;
            }
            // Inlined `step_with_seed<true>`: start from "no wall prepared" so a
            // transition inside the step shuffles a fresh wall exactly as before.
            slot.ready = false;
            const u32 pre_deal = deal;
            const int pre_rstep = state.round.round_step;
            step_core<true>(tables, state, act, slot, seed, deal, config);
            if (!state.round.terminated_round &&
                (deal != pre_deal || state.round.round_step < pre_rstep)) {
                rebuilt_round = true;
            }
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

        // A natural game end consumes a deal without re-initialising the round
        // (`terminated_round == 1`), so its deck and history were never
        // materialised by the partial unpack. By contrast, a fresh reset or a
        // round transition that subsequently terminates via an illegal action
        // (`terminated_round == 0`) DID rebuild the entire round state and must
        // rewrite deck, history, river masks, and melds.
        const bool round_changed = (deal != old_deal) || (state.round.round_step < old_rstep);
        const bool rewrote_round =
            rebuilt_round || (round_changed && !state.round.terminated_round);
        const int hist_start = rewrote_round
            ? 0
            : (old_rstep >= kActionHistoryLength ? kActionHistoryLength - 1 : old_rstep);
        const bool write_rm = ran_step || (mode != kColdAdvanceOnly) || round_changed;
        pack_state_to_fast(
            state,
            deal,
            batch,
            lane,
            true,
            rewrote_round,
            hist_start,
            write_rm,
            rewrote_round ? nullptr : old_dcnt,
            rewrote_round ? nullptr : old_mcnt,
            rewrote_round ? nullptr : old_nkan
        );
    }
}

// Warp-cooperative cold kernel: 32 threads per block (one warp), one cold game
// per block. `State` and `WallSlot` stay in shared memory, so neither the
// 2,256 B state nor the 432 B prepared round is ever copied into local memory
// and the unpack/pack run across all 32 lanes. The lane-0 transition is the only
// serial part (rule code that is inherently single-game).
// `kExternalAction` drives the one-step externally supplied action variant: at
// most one decision, no policy RNG, and the supplied action is applied even
// when it is illegal so the reference penalty path runs unchanged.
template <bool kExternalAction, bool kFusedRiichi = false>
__global__ void fast_cold_warp_kernel(
    DeviceBatch batch,
    Tables tables,
    EngineConfig config,
    u64 base_seed,
    int target_decisions,
    const i32* MAHCU_RESTRICT ext_actions
) {
    __shared__ __align__(16) unsigned char shared_raw[sizeof(ColdShared)];
    ColdShared& sh = *reinterpret_cast<ColdShared*>(shared_raw);
    const int tid = static_cast<int>(threadIdx.x);
    const u32 count = *batch.cold_count;
    for (u32 idx = blockIdx.x; idx < count; idx += gridDim.x) {
        const int lane = batch.cold_queue[idx];
        auto hidx = [lane](int f) -> u32 {
            return aosoa_idx(lane, kHotWords, f);
        };
        // Every lane reads the same game, so `mode` and this early exit are
        // warp-uniform.
        const u32 mode = (batch.hot[hidx(kDiscAndMeta)] >> 29U) & 7U;
        if (mode == kColdNone) {
            continue;
        }

        for (int f = tid; f < kHotWords; f += 32) {
            sh.hw[f] = batch.hot[hidx(f)];
        }
        __syncwarp();

        if (mode != kColdResetOnly) {
            // The shared state is reused across games, so stale bytes from the
            // previous block iteration must be cleared before the partial
            // unpack: the single-lane kernel relied on a fresh default image.
            auto* words = reinterpret_cast<u32*>(&sh.state);
            for (int i = tid; i < kStateU32s; i += 32) {
                words[i] = 0U;
            }
            __syncwarp();
        }
        unpack_fast_to_state_warp(batch, lane, sh, tid, mode, config.per_seat_draw_queues);

        if (tid == 0) {
            const u64 seed = resolve_lane_seed(batch, base_seed, lane);
            u32 dec_done = batch.hot[hidx(kDecDone)];
            bool ran_step = false;
            bool rebuilt_round = false;
            if constexpr (kExternalAction) {
                if (mode != kColdResetOnly) {
                    // Same capture the single-lane kernel does right after
                    // unpack; the reset-only path recorded these in the unpack.
                    sh.old_deal = sh.deal;
                    sh.old_rstep = sh.state.round.round_step;
                }
                if (mode == kColdResetOnly) {
                    // Reset first, then apply the supplied action: the exact
                    // reset-then-step sequence of the reference `step_kernel`.
                    WallRng drng = dealer_rng_init(seed);
                    const int dealer = static_cast<int>(rng_below(drng, kPlayers));
                    const u32 wall_key = config.crn_round_wall_key ? crn_wall_key(0, 0) : sh.deal;
                    prepare_next_wall(tables, config.rules, seed, wall_key, sh.slot);
                    ++sh.deal;
                    reset_with_dealer<true>(tables, sh.state, dealer, sh.slot.round, config);
                    rebuilt_round = true;
                    const int act = ext_actions[lane];
                    step_core_external<true, kFusedRiichi>(
                        tables,
                        sh.state,
                        act,
                        sh.slot,
                        seed,
                        sh.deal,
                        config
                    );
                    ++dec_done;
                    ran_step = true;
                } else if (mode == kColdFullStep) {
                    // The supplied action bypasses the legal mask exactly like
                    // `step_kernel`, so out-of-range actions take the penalty.
                    const int act = ext_actions[lane];
                    step_core_external<true, kFusedRiichi>(
                        tables,
                        sh.state,
                        act,
                        sh.slot,
                        seed,
                        sh.deal,
                        config
                    );
                    ++dec_done;
                    ran_step = true;
                } else if (mode == kColdAdvanceOnly) {
                    advance_to_next_decision(sh.state, tables, config.rules);
                    if (sh.state.terminated || sh.state.truncated) {
                        for (int p = 0; p < kPlayers; ++p) {
                            sh.state.rewards[p] = 0.0F;
                        }
                    }
                    if (sh.state.round.terminated_round && config.one_round) {
                        sh.state.terminated = true;
                    }
                    if (config.auto_round_end && !config.one_round &&
                        sh.state.round.terminated_round && !sh.state.terminated) {
                        const u32 wall_key =
                            next_round_wall_key(sh.state, sh.deal, config.crn_round_wall_key);
                        prepare_next_wall(tables, config.rules, seed, wall_key, sh.slot);
                        ++sh.deal;
                        if (!start_next_round_or_end_game<true>(
                                tables,
                                sh.state,
                                sh.slot.round,
                                config.rules
                            )) {
                            rebuilt_round = true;
                        }
                    }
                    if (sh.state.terminated) {
                        const int current = sh.state.current_player;
                        for (int a = 0; a < kMaxActions; ++a) {
                            sh.state.players.legal_action_mask[current][a] = 1U;
                        }
                        sync_env_mask(sh.state);
                    }
                    ++dec_done;
                }
                batch.hot[hidx(kDecDone)] = dec_done;
            } else {
                bool have_action = false;
                int act = -1;
                bool force_one = (mode == kColdResetOnly);
                if (mode != kColdResetOnly) {
                    // Same capture the single-lane kernel does right after
                    // unpack; the reset-only path recorded these in the unpack.
                    sh.old_deal = sh.deal;
                    sh.old_rstep = sh.state.round.round_step;
                }

                if (mode == kColdFullStep) {
                    act = static_cast<int>(sh.hw[kColdAction] & 0xFFU) - 1;
                    have_action = true;
                    force_one = true;
                } else if (mode == kColdAdvanceOnly) {
                    advance_to_next_decision(sh.state, tables, config.rules);
                    if (sh.state.terminated || sh.state.truncated) {
                        for (int p = 0; p < kPlayers; ++p) {
                            sh.state.rewards[p] = 0.0F;
                        }
                    }
                    if (sh.state.round.terminated_round && config.one_round) {
                        sh.state.terminated = true;
                    }
                    if (config.auto_round_end && !config.one_round &&
                        sh.state.round.terminated_round && !sh.state.terminated) {
                        const u32 wall_key =
                            next_round_wall_key(sh.state, sh.deal, config.crn_round_wall_key);
                        prepare_next_wall(tables, config.rules, seed, wall_key, sh.slot);
                        ++sh.deal;
                        if (!start_next_round_or_end_game<true>(
                                tables,
                                sh.state,
                                sh.slot.round,
                                config.rules
                            )) {
                            rebuilt_round = true;
                        }
                    }
                    if (sh.state.terminated) {
                        const int current = sh.state.current_player;
                        for (int a = 0; a < kMaxActions; ++a) {
                            sh.state.players.legal_action_mask[current][a] = 1U;
                        }
                        sync_env_mask(sh.state);
                    }
                    ++dec_done;
                }

                WallRng rng{
                    static_cast<u64>(batch.hot[hidx(kRngLo)]) |
                    (static_cast<u64>(batch.hot[hidx(kRngHi)]) << 32U)
                };
                bool rng_dirty = false;

                while (force_one ||
                       (target_decisions >= 0 && static_cast<int>(dec_done) < target_decisions &&
                        state_needs_cold(sh.state))) {
                    if (!have_action) {
                        if (sh.state.terminated || sh.state.truncated) {
                            WallRng drng = dealer_rng_init(seed);
                            const int dealer = static_cast<int>(rng_below(drng, kPlayers));
                            const u32 wall_key =
                                config.crn_round_wall_key ? crn_wall_key(0, 0) : sh.deal;
                            prepare_next_wall(tables, config.rules, seed, wall_key, sh.slot);
                            ++sh.deal;
                            reset_with_dealer<true>(
                                tables,
                                sh.state,
                                dealer,
                                sh.slot.round,
                                config
                            );
                            rebuilt_round = true;
                        }
                        act = choose_self_play_action(sh.state, rng);
                        rng_dirty = true;
                    }
                    sh.slot.ready = false;
                    const u32 pre_deal = sh.deal;
                    const int pre_rstep = sh.state.round.round_step;
                    step_core<true>(tables, sh.state, act, sh.slot, seed, sh.deal, config);
                    if (!sh.state.round.terminated_round &&
                        (sh.deal != pre_deal || sh.state.round.round_step < pre_rstep)) {
                        rebuilt_round = true;
                    }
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
            }

            // A natural game end consumes a deal without re-initialising the
            // round (`terminated_round == 1`), so its deck and history were
            // never materialised by the partial unpack. By contrast, a fresh
            // reset or a round transition that subsequently terminates via an
            // illegal action (`terminated_round == 0`) DID rebuild the entire
            // round state and must overwrite deck, history, river masks, and
            // melds.
            const bool round_changed =
                (sh.deal != sh.old_deal) || (sh.state.round.round_step < sh.old_rstep);
            const bool rewrote_round = (mode == kColdResetOnly) || rebuilt_round ||
                (round_changed && !sh.state.round.terminated_round);
            sh.round_changed = rewrote_round ? 1 : 0;
            sh.hist_start = rewrote_round
                ? 0
                : (sh.old_rstep >= kActionHistoryLength ? kActionHistoryLength - 1 : sh.old_rstep);
            sh.write_rm = (ran_step || (mode != kColdAdvanceOnly) || round_changed) ? 1 : 0;
        }
        __syncwarp();
        pack_state_to_fast_warp(
            sh,
            batch,
            lane,
            tid,
            sh.round_changed != 0,
            sh.hist_start,
            sh.write_rm != 0
        );
    }
}

template <typename Fn>
void configure_cuda_attr_once_per_device(
    std::atomic<std::uint64_t>& dev_mask,
    Fn&& configure
) noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        return;
    }
    const bool trackable = (dev < 64);
    const std::uint64_t bit =
        trackable ? (std::uint64_t{1} << static_cast<unsigned int>(dev)) : 0ULL;
    if (trackable && (dev_mask.load(std::memory_order_acquire) & bit) != 0ULL) {
        return;
    }
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    const bool swapped = (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess);
    const cudaError_t err = configure();
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
    }
    if (swapped) {
        (void)cudaThreadExchangeStreamCaptureMode(&mode);
    }
    if (trackable) {
        dev_mask.fetch_or(bit, std::memory_order_release);
    }
}

}  // namespace

void launch_fast_reset(
    DeviceBatch batch,
    u64 base_seed,
    Tables tables,
    const EngineConfig& config,
    cudaStream_t stream
) {
    static std::atomic<std::uint64_t> configured_mask{0ULL};
    configure_cuda_attr_once_per_device(configured_mask, []() noexcept {
        return cudaFuncSetCacheConfig(fast_reset_kernel, cudaFuncCachePreferL1);
    });
    const unsigned int blocks =
        (static_cast<unsigned int>(batch.games) + kColdBlockThreads - 1U) / kColdBlockThreads;
    fast_reset_kernel<<<blocks, kColdBlockThreads, 0, stream>>>(batch, base_seed, tables, config);
}

void launch_fast_reset_fallback(
    DeviceBatch batch,
    u64 base_seed,
    Tables tables,
    const EngineConfig& config,
    cudaStream_t stream
) {
    static std::atomic<std::uint64_t> configured_mask{0ULL};
    configure_cuda_attr_once_per_device(configured_mask, []() noexcept {
        return cudaFuncSetCacheConfig(fast_reset_fallback_kernel, cudaFuncCachePreferL1);
    });
    // 3 blocks/SM x 64 threads drain the bounce queue with contiguous chunks.
    const unsigned int max_fallback_blocks = 3U * query_device_sm_count();
    const unsigned int games = static_cast<unsigned int>(batch.games);
    const unsigned int blocks = (games < max_fallback_blocks) ? games : max_fallback_blocks;
    if (blocks == 0U) {
        return;
    }
    fast_reset_fallback_kernel<<<blocks, kColdBlockThreads, 0, stream>>>(
        batch,
        base_seed,
        tables,
        config
    );
}

void launch_pack_states(
    const State* states,
    const u32* deals,
    u64 /*base_seed*/,
    DeviceBatch batch,
    cudaStream_t stream
) {
    const unsigned int blocks =
        (static_cast<unsigned int>(batch.games) + kColdBlockThreads - 1U) / kColdBlockThreads;
    pack_states_kernel<<<blocks, kColdBlockThreads, 0, stream>>>(states, deals, batch);
}

void launch_unpack_states(
    DeviceBatch batch,
    State* states,
    u32* deals,
    Tables tables,
    const EngineConfig& config,
    cudaStream_t stream
) {
    const unsigned int blocks =
        (static_cast<unsigned int>(batch.games) + kColdBlockThreads - 1U) / kColdBlockThreads;
    unpack_states_kernel<<<blocks, kColdBlockThreads, 0, stream>>>(
        batch,
        states,
        deals,
        tables,
        config
    );
}

void launch_fast_cold_step(
    DeviceBatch batch,
    Tables tables,
    const EngineConfig& config,
    u64 base_seed,
    int target_decisions,
    cudaStream_t stream
) {
    static std::atomic<std::uint64_t> configured_mask{0ULL};
    configure_cuda_attr_once_per_device(configured_mask, []() noexcept {
        // Favour the ~2.9 KB/block shared window over L1 so 8 warps fit per SM.
        return cudaFuncSetAttribute(
            fast_cold_warp_kernel<false>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
    });
    const unsigned int games = static_cast<unsigned int>(batch.games);
    if (games == 0U) {
        return;
    }
    // Hybrid cold dispatch. A warp-per-game block runs one cold game at a time
    // with the whole State in shared memory; that wins whenever the queue is
    // short or hop-limited (single steps, small/medium batches, per-decision
    // bursts). A massive multi-burst wave (`524k x 1024` and larger) instead
    // pays the per-game block ramp over and over, so it runs the contiguous
    // block-chunk kernel: 144 blocks x 64 threads cover the queue evenly and
    // each game keeps its own AoSoA stream hot in L2.
    const unsigned int sm_count = query_device_sm_count();
    if (target_decisions < 0 || batch.games <= 65536 || target_decisions <= 32) {
        // 8 resident warps/SM across every SM on the active device.
        const unsigned int max_cold_warp_blocks = 8U * sm_count;
        const unsigned int blocks = games < max_cold_warp_blocks ? games : max_cold_warp_blocks;
        fast_cold_warp_kernel<false><<<blocks, kColdWarpThreads, 0, stream>>>(
            batch,
            tables,
            config,
            base_seed,
            target_decisions,
            nullptr
        );
    } else {
        // 3 blocks/SM across every SM on the active device.
        const unsigned int max_cold_blocks = 3U * sm_count;
        self_play_cold_kernel<<<max_cold_blocks, kColdBlockThreads, 0, stream>>>(
            batch,
            tables,
            config,
            base_seed,
            target_decisions,
            0
        );
    }
}

void launch_fast_cold_external_step(
    DeviceBatch batch,
    Tables tables,
    const EngineConfig& config,
    u64 base_seed,
    const i32* actions,
    cudaStream_t stream
) {
    static std::atomic<std::uint64_t> configured_mask{0ULL};
    configure_cuda_attr_once_per_device(configured_mask, []() noexcept {
        // Favour the ~2.9 KB/block shared window over L1 so 8 warps fit per SM.
        const cudaError_t e0 = cudaFuncSetAttribute(
            fast_cold_warp_kernel<true, false>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        const cudaError_t e1 = cudaFuncSetAttribute(
            fast_cold_warp_kernel<true, true>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        return (e0 != cudaSuccess) ? e0 : e1;
    });
    const unsigned int max_cold_warp_blocks = 8U * query_device_sm_count();
    const unsigned int games = static_cast<unsigned int>(batch.games);
    const unsigned int blocks = games < max_cold_warp_blocks ? games : max_cold_warp_blocks;
    if (blocks == 0U) {
        return;
    }
    // The relative target (-1) with the external flag means "at most one
    // decision, no policy RNG"; the supplied action is applied either way.
    if (config.fused_riichi) {
        fast_cold_warp_kernel<true, true><<<blocks, kColdWarpThreads, 0, stream>>>(
            batch,
            tables,
            config,
            base_seed,
            -1,
            actions
        );
    } else {
        fast_cold_warp_kernel<true, false><<<blocks, kColdWarpThreads, 0, stream>>>(
            batch,
            tables,
            config,
            base_seed,
            -1,
            actions
        );
    }
}

void launch_fast_drain_stragglers(
    DeviceBatch batch,
    Tables tables,
    const EngineConfig& config,
    u64 base_seed,
    int target_decisions,
    cudaStream_t stream
) {
    static std::atomic<std::uint64_t> configured_mask{0ULL};
    configure_cuda_attr_once_per_device(configured_mask, []() noexcept {
        return cudaFuncSetCacheConfig(self_play_cold_kernel, cudaFuncCachePreferL1);
    });
    const unsigned int blocks =
        (static_cast<unsigned int>(batch.games) + kColdBlockThreads - 1U) / kColdBlockThreads;
    self_play_cold_kernel<<<blocks, kColdBlockThreads, 0, stream>>>(
        batch,
        tables,
        config,
        base_seed,
        target_decisions,
        1
    );
}

}  // namespace mahcu::fast
