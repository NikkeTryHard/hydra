// Shared cold-meta word access and round-reset helpers for native resets.
#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>

#include "../fast_hand.hpp"
#include "../fast_launch.hpp"
#include "../fast_state.hpp"
#include "mahcu/engine.hpp"

namespace mahcu::fast {

constexpr unsigned int kResetBlockThreads = 64;

constexpr int kColdWords = static_cast<int>(sizeof(ColdMeta) / sizeof(u32));
static_assert(sizeof(ColdMeta) % sizeof(u32) == 0U, "ColdMeta must be a whole u32 count");
static_assert(kColdWords == 42, "ColdMeta layout changed; update the word plan");

// Strict-aliasing-safe 8-byte word I/O over `alignas(8) ColdMeta`. Passing the proven
// 8-byte alignment via `std::assume_aligned<8>` ensures NVCC lowers `std::memcpy` directly
// to single `LDG.64` / `STG.64` instructions (not 8x byte loads/stores) without UB.
__device__ __forceinline__ u64 load_cold_u64(const ColdMeta* cm, int word_idx) noexcept {
    const auto* src = std::assume_aligned<8>(
        reinterpret_cast<const unsigned char*>(cm) + static_cast<std::size_t>(word_idx) * 8U
    );
    u64 val = 0U;
    std::memcpy(&val, src, sizeof(u64));
    return val;
}

__device__ __forceinline__ void store_cold_u64(ColdMeta* cm, int word_idx, u64 val) noexcept {
    auto* dst = std::assume_aligned<8>(
        reinterpret_cast<unsigned char*>(cm) + static_cast<std::size_t>(word_idx) * 8U
    );
    std::memcpy(dst, &val, sizeof(u64));
}

// Shared footprint of the reset kernels: the shuffled wall and the four dealt
// hands, one column per thread. 12.8 KB per block keeps the 7-blocks/SM
// occupancy the kernels had while ColdMeta staging aliased the wall; that
// staging is gone because every game now writes its own struct.
struct ResetShared {
    u8 deck[kPhysicalTiles][kResetBlockThreads];
    u32 h[16][kResetBlockThreads];
};

// Flush one game's wall: 36 assembled u32 words of the thread's own shared
// column, stored as nine aligned 16-byte writes inside the lane's contiguous
// 144-byte game-major run. Every shared read comes from the thread's own column,
// so the bank is the thread id modulo 32 and the flush has no bank conflicts at
// all. The warp-transposed version this replaced read 32 columns of the same wall
// index and cost 71.4 million shared-load conflicts per 524,000-game reset wave.
__device__ __forceinline__ void flush_deck_lane(
    const u8 deck_sh[kPhysicalTiles][kResetBlockThreads],
    u8* MAHCU_RESTRICT deck,
    int lane,
    int tid,
    bool per_seat_queues,
    int dealer
) {
    static_assert(kDeckStride == 144, "flush plan assumes a 144-byte wall run");
    u32* const dst = reinterpret_cast<u32*>(deck + deck_idx(lane, 0));
    auto pack4 = [&](int i) -> u32 {
        if (i == kDeckSeatCntOff) {
            return per_seat_queues ? (1U << static_cast<u32>((dealer & 3) * 8)) : 0U;
        }
        if (i == kDeckPerSeatFlagOff) {
            return per_seat_queues ? 1U : 0U;
        }
        u32 v = 0U;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int j = i + k;
            if (j < kPhysicalTiles) {
                v |= static_cast<u32>(deck_sh[j][tid]) << (8 * k);
            }
        }
        return v;
    };
#pragma unroll
    for (int q = 0; q < kDeckStride / 16; ++q) {
        const int i = q * 16;
        const uint4 value = make_uint4(pack4(i), pack4(i + 4), pack4(i + 8), pack4(i + 12));
        *reinterpret_cast<uint4*>(dst + q * 4) = value;
    }
}

// Stage one fresh game's ColdMeta: everything except the wall-derived dora
// faces is constant, exactly like `reset_with_seed`.
__device__ __forceinline__ void write_fresh_cold_meta(
    ColdMeta& cm,
    int dealer,
    i8 round_limit,
    i8 dora,
    i8 ura,
    u32 deal
) {
#pragma unroll
    for (int p = 0; p < kPlayers; ++p) {
        const i8 wind = static_cast<i8>((p - dealer + kPlayers) % kPlayers);
        cm.score[p] = kStartingScore;
        cm.order_points[p] = 0;
        cm.rewards[p] = 0.0F;
        cm.pending_rewards[p] = 0.0F;
        cm.init_wind[p] = wind;
        cm.seat_wind[p] = wind;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            cm.has_yaku[p][c] = 0U;
            cm.fan[p][c] = 0;
            cm.fu[p][c] = 0;
        }
    }
    cm.honba = 0;
    cm.deal = deal;
#pragma unroll
    for (int i = 0; i < kMaxDoraIndicators; ++i) {
        cm.dora_indicators[i] = -1;
        cm.ura_dora_indicators[i] = -1;
    }
    cm.dora_indicators[0] = dora;
    cm.ura_dora_indicators[0] = ura;
    cm.round = 0;
    cm.round_limit = round_limit;
    cm.kyotaku = 0;
    cm.dummy_count = 0;
}

// Shuffle the canonical wall into the calling thread's column with the
// reference (seed, deal) stream.
__device__ __forceinline__ void shuffle_into_column(ResetShared& sh, int tid, u64 seed, u32 deal) {
#pragma unroll 1
    for (int id = 0; id < kPhysicalTiles; ++id) {
        sh.deck[id][tid] = static_cast<u8>(tile_from_id(id));
    }
    WallRng rng = wall_rng_init(seed, deal);
#pragma unroll 1
    for (int i = kPhysicalTiles - 1; i > 0; --i) {
        const u32 other = rng_below(rng, static_cast<u32>(i + 1));
        const u8 tmp = sh.deck[i][tid];
        sh.deck[i][tid] = sh.deck[other][tid];
        sh.deck[other][tid] = tmp;
    }
}

__device__ __forceinline__ void add_face_regs(u32& hm, u32& hp, u32& hs, u32& hz, int face) {
    const int type = fast_tile_type(face);
    const int g = fast_tile_group(type);
    const int idx = type - g * 9;
    const u32 add = (1U << static_cast<u32>(idx * 3)) + ((g < 3) ? (1U << 27U) : 0U);
    if (g == 0) {
        hm += add;
    } else if (g == 1) {
        hp += add;
    } else if (g == 2) {
        hs += add;
    } else {
        hz += add;
    }
    if (face >= kTileTypes) {
        hz |= 1U << static_cast<u32>(21 + (face - kTileTypes));
    }
}

__device__ __forceinline__ void sub_face_regs(u32& hm, u32& hp, u32& hs, u32& hz, int face) {
    const int type = fast_tile_type(face);
    const int g = fast_tile_group(type);
    const int idx = type - g * 9;
    const u32 sub = (1U << static_cast<u32>(idx * 3)) + ((g < 3) ? (1U << 27U) : 0U);
    if (g == 0) {
        hm -= sub;
    } else if (g == 1) {
        hp -= sub;
    } else if (g == 2) {
        hs -= sub;
    } else {
        hz -= sub;
    }
    if (face >= kTileTypes) {
        hz &= ~(1U << static_cast<u32>(21 + (face - kTileTypes)));
    }
}

// Deal one player's 13 starting tiles into four packed hand words. The caller
// stores those words in the shared hand table so commit never re-deals a seat.
__device__ __forceinline__ void deal_player_regs(
    const u8 sh_deck[kPhysicalTiles][kResetBlockThreads],
    int p,
    int tid,
    u32& hm,
    u32& hp,
    u32& hs,
    u32& hz
) {
    hm = 0U;
    hp = 0U;
    hs = 0U;
    hz = 0U;
#pragma unroll 1
    for (int t = 0; t < kInitialHandTiles; ++t) {
        const int face = static_cast<int>(
            sh_deck[kPhysicalTiles - kInitialHandTiles * kPlayers + p * kInitialHandTiles + t][tid]
        );
        add_face_regs(hm, hp, hs, hz, face);
    }
}

// Folded five counts include the red copy, matching hand37[4/13/22].
__device__ __forceinline__ u32 face_count_after_draw(int type, u32 hm, u32 hp, u32 hs, u32 hz) {
    const int g = fast_tile_group(type);
    const int idx = type - g * 9;
    const u32 w = (g == 0) ? hm : ((g == 1) ? hp : ((g == 2) ? hs : hz));
    u32 count = (w >> static_cast<u32>(idx * 3)) & 7U;
    if (is_five_type(type)) {
        count -= (hz >> static_cast<u32>(21 + g)) & 1U;
    }
    return count;
}

// A single fast_can_win_mask call compiles into one shared code path; the
// per-player specialisation below keeps the results in named registers.
__device__ __forceinline__ u64
reset_win_mask(const Tables& tables, u32 hm, u32 hp, u32 hs, u32 hz) {
    return fast_can_win_mask<true>(tables, hm, hp, hs, hz);
}

__device__ __forceinline__ bool waits_on(u32 lo, u32 hi2, int type) {
    if (type < 32) {
        return ((lo >> static_cast<u32>(type)) & 1U) != 0U;
    }
    return ((hi2 >> static_cast<u32>(type - 32)) & 1U) != 0U;
}

__device__ __forceinline__ int noten_delta(int ten, int tc) {
    if (tc == 0 || tc == kPlayers) {
        return 0;
    }
    // `noten_payments` in rules.hpp splits the 3000 points over the tenpai
    // seats and takes 1000 from each of the rest, so the loser branch divides
    // by the number of *not* tenpai seats.
    return ten != 0 ? kNotenPenaltyScore / tc : -kNotenPenaltyScore / (kPlayers - tc);
}

// Deal and commit one fresh round for `lane` from the wall already shuffled
// into column `tid`: `reset_with_seed` + `init_round_from_prepared<true>` for
// every opening hand that needs no reference judgement. Returns false when the
// hand must be replayed by the cold path (thirteen-orphans wait set, tenhou, or
// a hand that could declare riichi). Nothing outside `sh` is written before the
// commit block, so a false return leaves the fast image untouched.
__device__ __forceinline__ bool commit_fresh_round(
    DeviceBatch& batch,
    Tables tables,
    ResetShared& sh,
    int lane,
    int tid,
    int dealer,
    i8 round_limit,
    u32 deal,
    bool preserve_dec,
    bool enable_ura,
    bool allow_special,
    bool per_seat_queues
) {
    auto hidx = [lane](int f) -> u32 {
        return aosoa_idx(lane, kHotWords, f);
    };
    u64 cw0 = 0ULL;
    u64 cw1 = 0ULL;
    u64 cw2 = 0ULL;
    u64 cw3 = 0ULL;
#pragma unroll 1
    for (int p = 0; p < kPlayers; ++p) {
        u32 hm;
        u32 hp;
        u32 hs;
        u32 hz;
        deal_player_regs(sh.deck, p, tid, hm, hp, hs, hz);
        sh.h[4 * p + 0][tid] = hm;
        sh.h[4 * p + 1][tid] = hp;
        sh.h[4 * p + 2][tid] = hs;
        sh.h[4 * p + 3][tid] = hz;
        if (fast_kokushi_candidate(hm, hp, hs)) {
            return false;
        }
        const u64 cw = reset_win_mask(tables, hm, hp, hs, hz);
        if (p == 0) {
            cw0 = cw;
        } else if (p == 1) {
            cw1 = cw;
        } else if (p == 2) {
            cw2 = cw;
        } else {
            cw3 = cw;
        }
    }
    const u32 dealer_u = static_cast<u32>(dealer);
    const u32 dealer_base = 4U * dealer_u;
    u32 hmd = sh.h[dealer_base + 0U][tid];
    u32 hpd = sh.h[dealer_base + 1U][tid];
    u32 hsd = sh.h[dealer_base + 2U][tid];
    u32 hzd = sh.h[dealer_base + 3U][tid];
    u32 tenpai_new = 0U;
    tenpai_new |= (cw0 != 0ULL) ? 1U : 0U;
    tenpai_new |= (cw1 != 0ULL) ? 2U : 0U;
    tenpai_new |= (cw2 != 0ULL) ? 4U : 0U;
    tenpai_new |= (cw3 != 0ULL) ? 8U : 0U;

    const int new_tile = static_cast<int>(sh.deck[kFirstDrawIndex][tid]);
    const int new_type = fast_tile_type(new_tile);
    const u64 dealer_cw =
        (dealer_u == 0U) ? cw0 : ((dealer_u == 1U) ? cw1 : ((dealer_u == 2U) ? cw2 : cw3));
    if (((dealer_cw >> static_cast<u32>(new_type)) & 1ULL) != 0ULL) {
        return false;  // tenhou needs the reference yaku judgement
    }

    add_face_regs(hmd, hpd, hsd, hzd, new_tile);
    // Every seat starts on kStartingScore (or carries a score a reset has
    // already proven affordable), so only the tenpai proof can decide here.
    if (!fast_prove_not_riichi(tables, hmd, hpd, hsd, hzd)) {
        return false;
    }

    u32 m0 = 0U;
    u32 m1 = 0U;
    build_discard_mask37(hmd, hpd, hsd, hzd, m0, m1);
    if (new_tile >= kTileTypes || face_count_after_draw(new_tile, hmd, hpd, hsd, hzd) < 2U) {
        clear_face_from_mask37(new_tile, m0, m1);
    }
    u32 m2 = 1U << static_cast<u32>(kActionTsumogiri - 64);
    const u64 kan34 = static_cast<u64>(pack9_step3((hmd >> 2U) & 0x01249249U)) |
        (static_cast<u64>(pack9_step3((hpd >> 2U) & 0x01249249U)) << 9U) |
        (static_cast<u64>(pack9_step3((hsd >> 2U) & 0x01249249U)) << 18U) |
        (static_cast<u64>(pack7_step3((hzd >> 2U) & 0x00049249U)) << 27U);
    m1 |= static_cast<u32>(kan34 << 5U);
    m2 |= static_cast<u32>(kan34 >> 27U);
    const int okinds = ((hmd & 7U) != 0U ? 1 : 0) + (((hmd >> 24U) & 7U) != 0U ? 1 : 0) +
        ((hpd & 7U) != 0U ? 1 : 0) + (((hpd >> 24U) & 7U) != 0U ? 1 : 0) +
        ((hsd & 7U) != 0U ? 1 : 0) + (((hsd >> 24U) & 7U) != 0U ? 1 : 0) +
        popcnt32(pack7_step3((hzd | (hzd >> 1U) | (hzd >> 2U)) & 0x00049249U));
    if (allow_special && okinds >= 9) {
        m2 |= 1U << static_cast<u32>(kActionKyuushu - 64);
    }

// Commit the complete round image. Every seat is written from the shared
// hand table, and the dealer's words carry the drawn tile. The select
// compiles to predicated moves, so no lane takes a branch here.
#pragma unroll
    for (int p = 0; p < kPlayers; ++p) {
        const bool is_dealer = static_cast<u32>(p) == dealer_u;
        batch.hot[hidx(kHandM0 + p)] = is_dealer ? hmd : sh.h[4 * p + 0][tid];
        batch.hot[hidx(kHandP0 + p)] = is_dealer ? hpd : sh.h[4 * p + 1][tid];
        batch.hot[hidx(kHandS0 + p)] = is_dealer ? hsd : sh.h[4 * p + 2][tid];
        batch.hot[hidx(kHandZ0 + p)] = is_dealer ? hzd : sh.h[4 * p + 3][tid];
    }
    u32* const pm = batch.pmask + aosoa_idx(lane, 12, 0);
#pragma unroll 1
    for (int f = 0; f < 12; ++f) {
        pm[static_cast<u32>(f) << 5U] = 0U;
    }
    u32* const pm_dealer = batch.pmask + aosoa_idx(lane, 12, static_cast<int>(dealer_u) * 3);
    pm_dealer[0] = m0;
    pm_dealer[32] = m1;
    pm_dealer[64] = m2;
    u16* const mel = batch.melds + aosoa_idx(lane, 16, 0);
#pragma unroll 1
    for (int f = 0; f < 16; ++f) {
        mel[static_cast<u32>(f) << 5U] = kEmptyMeld;
    }

    batch.hot[hidx(kEnvMask0)] = m0;
    batch.hot[hidx(kEnvMask1)] = m1;
    batch.hot[hidx(kEnvMask2)] = m2;
    batch.hot[hidx(kFlags0)] = 0x0F000000U;  // only is_hand_concealed survives
    batch.hot[hidx(kFlags1)] =
        0xFU | (dealer_u << 8U) | (dealer_u << 10U) | (static_cast<u32>(new_tile + 1) << 15U);
    batch.hot[hidx(kRoundPack)] =
        static_cast<u32>(kFirstDrawIndex - 1) | (static_cast<u32>(kDeadWallTiles) << 8U);
    // Every seat holds the riichi bet at the start of a round.
    batch.hot[hidx(kDiscAndMeta)] = 0xFU << 20U;
    const u32 hi_cw = (static_cast<u32>(cw0 >> 32U) & 3U) |
        ((static_cast<u32>(cw1 >> 32U) & 3U) << 2U) | ((static_cast<u32>(cw2 >> 32U) & 3U) << 4U) |
        ((static_cast<u32>(cw3 >> 32U) & 3U) << 6U);
    batch.hot[hidx(kHiMasksAndYaku)] = hi_cw | 0xFFFF0000U;
    batch.hot[hidx(kClaimLo)] = 0U;
    batch.hot[hidx(kClaimHi)] = 0U;
    batch.hot[hidx(kFirstRiver)] = 0xFFFFFFFFU;
#pragma unroll
    for (int p = 0; p < kPlayers; ++p) {
        batch.hot[hidx(kRiverMaskLo0 + p)] = 0U;
        const u64 cw = (p == 0) ? cw0 : ((p == 1) ? cw1 : ((p == 2) ? cw2 : cw3));
        batch.hot[hidx(kCanWinLo0 + p)] = static_cast<u32>(cw);
    }
    batch.hot[hidx(kStepCount)] = 0U;
    if (!preserve_dec) {
        batch.hot[hidx(kDecDone)] = 0U;
    }
    batch.hot[hidx(kColdAction)] = tenpai_new << 16U;

    if (per_seat_queues) {
        sh.deck[kFirstDrawIndex][tid] = kDrawnDeckSentinel;
    }
    flush_deck_lane(sh.deck, batch.deck, lane, tid, per_seat_queues, dealer);
    const i8 dora_face = static_cast<i8>(sh.deck[kFirstDoraIndicatorIndex][tid]);
    const i8 ura_face = enable_ura ? static_cast<i8>(sh.deck[kFirstDoraIndicatorIndex - 1][tid])
                                   : static_cast<i8>(-1);
    write_fresh_cold_meta(batch.cold[lane], dealer, round_limit, dora_face, ura_face, deal);
    return true;
}

// Terminal state of a game that ends on an exhaustive draw: the final discard,
// the noten settlement already folded into s0..s3, the game-end scoring, and
// the terminal legal rows. Mirrors `discard()` + `abortive_draw_normal()` +
// the game-end branch of `start_next_round_or_end_game()`; the wall prepared by
// `step_core` is discarded but its deal counter is still consumed.
__device__ __forceinline__ void commit_abortive_game_end(
    DeviceBatch& batch,
    Tables tables,
    int lane,
    u32 tenpai_bits,
    int best_player,
    int s0,
    int s1,
    int s2,
    int s3,
    bool per_seat_queues
) {
    auto hidx = [lane](int f) -> u32 {
        return aosoa_idx(lane, kHotWords, f);
    };
    u32* const hot = batch.hot;
    ColdMeta& cm = batch.cold[lane];

    const u32 cold_act = hot[hidx(kColdAction)];
    const int action = static_cast<int>(cold_act & 0xFFU) - 1;
    u32 flags0 = hot[hidx(kFlags0)];
    u32 flags1 = hot[hidx(kFlags1)];
    u32 rpack = hot[hidx(kRoundPack)];
    u32 dmeta = hot[hidx(kDiscAndMeta)];
    const u32 hi_entry = hot[hidx(kHiMasksAndYaku)];
    const int cur = static_cast<int>((flags1 >> 8U) & 3U);
    const int left = (cur + 1) & 3;
    const u32 round_step = (rpack >> 16U) & 0xFFU;
    const bool is_tsumogiri = (action == kActionTsumogiri);
    const int last_draw = static_cast<int>((flags1 >> 15U) & 0x3FU) - 1;
    const int tile = is_tsumogiri ? last_draw : action;
    const u32 dcnt_cur = (dmeta >> static_cast<u32>(cur * 5)) & 0x1FU;
    const int ttype = fast_tile_type(tile);
    const int next_deck_ix = static_cast<int>(static_cast<i8>(rpack & 0xFFU));

    u32 chm = hot[hidx(kHandM0 + cur)];
    u32 chp = hot[hidx(kHandP0 + cur)];
    u32 chs = hot[hidx(kHandS0 + cur)];
    u32 chz = hot[hidx(kHandZ0 + cur)];
    sub_face_regs(chm, chp, chs, chz, tile);
    const u64 cw_cur = reset_win_mask(tables, chm, chp, chs, chz);

    // Ron candidates are read from the entry image, before any field moves.
    u32 ron_waits = 0U;
#pragma unroll
    for (int p = 0; p < kPlayers; ++p) {
        if (p == cur) {
            continue;
        }
        const u32 hi2 = (hi_entry >> static_cast<u32>(p * 2)) & 3U;
        if (waits_on(hot[hidx(kCanWinLo0 + p)], hi2, ttype)) {
            ron_waits |= 1U << static_cast<u32>(p);
        }
    }

    // final_score(): raw score plus order_points (always zero in this engine)
    // plus the riichi sticks, which go to the top-ranked seat.
    const int kyotaku_bonus = kRiichiBetScore * static_cast<int>(cm.kyotaku);
    const int final0 = s0 + (best_player == 0 ? kyotaku_bonus : 0);
    const int final1 = s1 + (best_player == 1 ? kyotaku_bonus : 0);
    const int final2 = s2 + (best_player == 2 ? kyotaku_bonus : 0);
    const int final3 = s3 + (best_player == 3 ? kyotaku_bonus : 0);

    batch.river[aosoa_idx(lane, 96, cur * kMaxRiverTiles + static_cast<int>(dcnt_cur))] =
        river_pack_discard(tile, is_tsumogiri, false);
    batch.history[aosoa_idx(lane, kActionHistoryLength, static_cast<int>(round_step))] =
        pack_history_entry(cur, tile, is_tsumogiri ? 1 : 0);
    if (dcnt_cur == 0U) {
        const u32 shift = static_cast<u32>(cur * 8);
        hot[hidx(kFirstRiver)] =
            (hot[hidx(kFirstRiver)] & ~(0xFFU << shift)) | (static_cast<u32>(tile) << shift);
    }

    hot[hidx(kHandM0 + cur)] = chm;
    hot[hidx(kHandP0 + cur)] = chp;
    hot[hidx(kHandS0 + cur)] = chs;
    hot[hidx(kHandZ0 + cur)] = chz;
    hot[hidx(kCanWinLo0 + cur)] = static_cast<u32>(cw_cur);

    u32 hi_yaku = (hi_entry & ~(3U << static_cast<u32>(cur * 2))) |
        ((static_cast<u32>(cw_cur >> 32U) & 3U) << static_cast<u32>(cur * 2));
    u32 rm_lo = hot[hidx(kRiverMaskLo0 + cur)];
    u32 rm_hi = (hi_yaku >> static_cast<u32>(8 + cur * 2)) & 3U;
    const u32 ttype_bit = 1U << static_cast<u32>(ttype & 31);
    rm_lo |= (ttype < 32) ? ttype_bit : 0U;
    rm_hi |= (ttype >= 32) ? ttype_bit : 0U;
    hot[hidx(kRiverMaskLo0 + cur)] = rm_lo;
    hi_yaku = (hi_yaku & ~(3U << static_cast<u32>(8 + cur * 2))) |
        (rm_hi << static_cast<u32>(8 + cur * 2));

    const u64 rmask = static_cast<u64>(rm_lo) | (static_cast<u64>(rm_hi) << 32U);
    const u32 fur_bit = 1U << static_cast<u32>(16 + cur);
    flags0 = (flags0 & ~fur_bit) | (((cw_cur & rmask) != 0ULL) ? fur_bit : 0U);
    flags0 &= ~(1U << static_cast<u32>(12 + cur));
    // No draw follows an exhaustive-draw ending, so `furiten_by_pass` sticks
    // for every waiting seat, the next one included.
    flags0 |= ron_waits << 20U;
    if (!is_terminal_or_honor(ttype)) {
        flags1 &= ~(1U << static_cast<u32>(cur));
    }

    flags1 = (flags1 & ~(0x3U << 8U)) | (static_cast<u32>(left) << 8U);
    flags1 = (flags1 & ~(0x7U << 12U)) | (static_cast<u32>(cur + 1) << 12U);
    flags1 &= ~(0x3FU << 15U);
    flags1 &= ~(0x3FU << 21U);
    flags1 &= ~((1U << 27U) | (1U << 28U) | (1U << 29U));
    flags1 |= (1U << 30U) | (1U << 31U);

    dmeta = (dmeta & ~(7U << 29U)) | (1U << 28U);
    dmeta = (dmeta & ~(0x1FU << static_cast<u32>(cur * 5))) |
        ((dcnt_cur + 1U) << static_cast<u32>(cur * 5));
    hot[hidx(kDiscAndMeta)] = dmeta;

    rpack = (rpack & ~(0xFFU << 16U)) | (((round_step + 1U) & 0xFFU) << 16U);
    rpack |= (1U << 27U) | (1U << 28U);  // terminated_round, terminated
    hot[hidx(kRoundPack)] = rpack;

    // (discard, next draw) lets an unpacking caller rebuild the reference's
    // non-lazy yaku columns for every seat.
    const u8* const dk = batch.deck + deck_idx(lane, 0);
    const int last_deck_ix = static_cast<int>(static_cast<i8>((rpack >> 8U) & 0xFFU));
    const int next_ix = per_seat_queues ? peek_seat_draw_ix(
                                              dk,
                                              dk + kDeckSeatCntOff,
                                              static_cast<int>((flags1 >> 10U) & 3U),
                                              left,
                                              last_deck_ix
                                          )
                                        : next_deck_ix;
    const u8 next_face = dk[next_ix];
    hi_yaku = (hi_yaku & 0xFFFFU) | (static_cast<u32>(tile & 0xFF) << 16U) |
        (static_cast<u32>(next_face) << 24U);
    hot[hidx(kHiMasksAndYaku)] = hi_yaku;
    hot[hidx(kFlags0)] = flags0;
    hot[hidx(kFlags1)] = flags1;
    hot[hidx(kClaimLo)] = 0U;
    hot[hidx(kClaimHi)] = 0U;

    // Terminal legal rows: every seat answers DUMMY, and the state machine's
    // terminal post-processing opens the acting seat to all 87 actions.
    u32* const pm = batch.pmask + aosoa_idx(lane, 12, 0);
#pragma unroll 1
    for (int f = 0; f < 12; ++f) {
        pm[static_cast<u32>(f) << 5U] = 0U;
    }
    const u32 dummy_bit = 1U << static_cast<u32>(kActionDummy - 64);
#pragma unroll
    for (int p = 0; p < kPlayers; ++p) {
        u32* const row = batch.pmask + aosoa_idx(lane, 12, p * 3);
        row[0] = p == left ? 0xFFFFFFFFU : 0U;
        row[32] = p == left ? 0xFFFFFFFFU : 0U;
        row[64] = p == left ? 0x7FFFFFU : dummy_bit;
    }
    hot[hidx(kEnvMask0)] = 0xFFFFFFFFU;
    hot[hidx(kEnvMask1)] = 0xFFFFFFFFU;
    hot[hidx(kEnvMask2)] = 0x7FFFFFU;
    hot[hidx(kColdAction)] = tenpai_bits << 16U;
    hot[hidx(kStepCount)] += 1U;
    hot[hidx(kDecDone)] += 1U;

#pragma unroll
    for (int p = 0; p < kPlayers; ++p) {
        const int final = (p == 0) ? final0 : ((p == 1) ? final1 : ((p == 2) ? final2 : final3));
        const int old = cm.score[p];
        cm.score[p] = final;
        cm.rewards[p] = static_cast<float>(final - old);
        cm.pending_rewards[p] = 0.0F;
        cm.has_yaku[p][0] = 0U;
        cm.has_yaku[p][1] = 0U;
        cm.fan[p][0] = 0;
        cm.fan[p][1] = 0;
        cm.fu[p][0] = 0;
        cm.fu[p][1] = 0;
    }
    // `step_core` prepared the next round's wall before the game-end test, so
    // the deal counter advances even though that wall is thrown away.
    cm.deal += 1U;
}

}  // namespace mahcu::fast
