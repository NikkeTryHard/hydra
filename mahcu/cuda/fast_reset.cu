// Native round reset for haitei discards, native new-game resets, and the
// terminal state of a game that ends on an exhaustive draw. The hot kernel
// routes those three transitions here instead of paying for a full State
// unpack, step, and repack. Every field written below mirrors
// carry_over_in_place and init_round_from_prepared, including the noten
// settlement in abortive_draw_normal and the game-end scoring in
// start_next_round_or_end_game. Shared memory holds the shuffled wall and the
// four hands, and the wall flush reads only the calling thread's own column,
// so the kernel needs zero local stack and takes no shared bank conflicts.
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>

#include "fast_hand.hpp"
#include "fast_launch.hpp"
#include "mahcu/engine.hpp"

namespace mahcu::fast {
namespace {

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

__global__ __launch_bounds__(kResetBlockThreads, 7) void fast_round_reset_kernel(
    DeviceBatch batch,
    Tables tables,
    u64 base_seed,
    i8 round_limit,
    RuleConfig rules,
    bool crn_round_wall_key,
    bool per_seat_queues
) {
    // The wall and the four hands are the only live shared arrays.
    __shared__ ResetShared sh;

    const int tid = static_cast<int>(threadIdx.x);
    const u32 count = *batch.reset_count;
    const u32 chunk = (count + gridDim.x - 1U) / gridDim.x;
    const u32 start = blockIdx.x * chunk;
    const u32 end = (start + chunk < count) ? (start + chunk) : count;
    for (u32 idx = start + static_cast<u32>(tid); idx < end; idx += kResetBlockThreads) {
        const int lane = batch.reset_queue[idx];
        auto hidx = [lane](int f) -> u32 {
            return aosoa_idx(lane, kHotWords, f);
        };
        ColdMeta& cm = batch.cold[lane];
        const u64 seed = resolve_lane_seed(batch, base_seed, lane);

        // A finished game that still owes a decision restarts from
        // `reset_with_seed`, which picks a fresh dealer, shuffles the current
        // deal counter and advances it.
        if (((batch.hot[hidx(kDiscAndMeta)] >> 29U) & 7U) == kColdNewGameReset) {
            WallRng drng = dealer_rng_init(seed);
            const int dealer = static_cast<int>(rng_below(drng, static_cast<u32>(kPlayers)));
            const u32 old_deal = cm.deal;
            const u32 wall_key = crn_round_wall_key ? crn_wall_key(0, 0) : old_deal;
            shuffle_into_column(sh, tid, seed, wall_key);
            if (commit_fresh_round(
                    batch,
                    tables,
                    sh,
                    lane,
                    tid,
                    dealer,
                    round_limit,
                    old_deal + 1U,
                    true,
                    rules.enable_ura_dora,
                    rules.enable_special_abortive_draw,
                    per_seat_queues
                )) {
                continue;
            }
            // The cold path replays reset_with_seed from the same deal counter.
            const u32 dm = batch.hot[hidx(kDiscAndMeta)];
            batch.hot[hidx(kDiscAndMeta)] = (dm & ~(7U << 29U)) | (kColdResetOnly << 29U);
            const u32 pos = atomicAdd(batch.cold_count, 1U);
            batch.cold_queue[pos] = lane;
            continue;
        }

        const u32 tenpai_bits = (batch.hot[hidx(kColdAction)] >> 16U) & 0xFU;
        const u32 flags0 = batch.hot[hidx(kFlags0)];
        const u32 flags1 = batch.hot[hidx(kFlags1)];
        const u32 dealer = (flags1 >> 10U) & 3U;

        int tc = 0;
#pragma unroll
        for (int p = 0; p < kPlayers; ++p) {
            tc += static_cast<int>((tenpai_bits >> static_cast<u32>(p)) & 1U);
        }
        const bool any_won = ((flags0 >> 28U) & 0xFU) != 0U;
        const bool dealer_continues = ((tenpai_bits >> dealer) & 1U) != 0U && !any_won;

        const int ten0 = static_cast<int>(tenpai_bits & 1U);
        const int ten1 = static_cast<int>((tenpai_bits >> 1U) & 1U);
        const int ten2 = static_cast<int>((tenpai_bits >> 2U) & 1U);
        const int ten3 = static_cast<int>((tenpai_bits >> 3U) & 1U);
        const int d0 = noten_delta(ten0, tc);
        const int d1 = noten_delta(ten1, tc);
        const int d2 = noten_delta(ten2, tc);
        const int d3 = noten_delta(ten3, tc);
        const int s0 = cm.score[0] + d0;
        const int s1 = cm.score[1] + d1;
        const int s2 = cm.score[2] + d2;
        const int s3 = cm.score[3] + d3;

        int best_score = s0;
        int best_player = 0;
        if (s1 > best_score || (s1 == best_score && cm.init_wind[1] < cm.init_wind[best_player])) {
            best_score = s1;
            best_player = 1;
        }
        if (s2 > best_score || (s2 == best_score && cm.init_wind[2] < cm.init_wind[best_player])) {
            best_score = s2;
            best_player = 2;
        }
        if (s3 > best_score || (s3 == best_score && cm.init_wind[3] < cm.init_wind[best_player])) {
            best_score = s3;
            best_player = 3;
        }
        const bool any_negative = s0 < 0 || s1 < 0 || s2 < 0 || s3 < 0;
        const bool final_round = cm.round >= cm.round_limit;
        const bool last_extra_round = cm.round >= cm.round_limit + kSuddenDeathRounds;
        const bool deal_passes = !dealer_continues ||
            (rules.enable_agariyame && best_player == static_cast<int>(dealer));
        const bool tobi_end = rules.enable_tobi && any_negative;
        const bool west_end = rules.enable_west_round
            ? ((last_extra_round && !dealer_continues) ||
               (final_round && deal_passes && best_score >= kTargetScore))
            : (final_round && deal_passes);
        const bool game_end = any_won || tobi_end || west_end;
        if (game_end) {
            // The state is not wiped here, so the final discard and the
            // terminal scoring have to be committed for real.
            commit_abortive_game_end(
                batch,
                tables,
                lane,
                tenpai_bits,
                best_player,
                s0,
                s1,
                s2,
                s3,
                per_seat_queues
            );
            continue;
        }

        auto bounce_to_cold = [&]() {
            u32 dm = batch.hot[hidx(kDiscAndMeta)];
            dm = (dm & ~(7U << 29U)) | (kColdFullStep << 29U);
            batch.hot[hidx(kDiscAndMeta)] = dm;
            const u32 pos = atomicAdd(batch.cold_count, 1U);
            batch.cold_queue[pos] = lane;
        };

        // Exact lazy wall generation: prepare_next_wall uses this seed and
        // deal (or deterministic (round, honba) CRN key when enabled), then
        // start_next_round_or_end_game advances the deal counter.
        const int next_round = static_cast<int>(cm.round) + (dealer_continues ? 0 : 1);
        const int next_honba = cm.honba + 1;
        const u32 wall_key = crn_round_wall_key ? crn_wall_key(next_round, next_honba) : cm.deal;
        shuffle_into_column(sh, tid, seed, wall_key);

        // next_dealer depends only on the carried tenpai bits, so it is known
        // before hands are dealt. Each seat's four hand words go into the shared
        // table sh.h, and commit reads them back with branch-free indexed loads.
        const u32 next_dealer = dealer_continues ? dealer : ((dealer + 1U) & 3U);
        bool bounce = false;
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
                bounce = true;
                break;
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
        if (bounce) {
            bounce_to_cold();
            continue;
        }
        const u32 dealer_base = 4U * next_dealer;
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
        const u64 dealer_cw = (next_dealer == 0U) ? cw0
            : (next_dealer == 1U)                 ? cw1
            : (next_dealer == 2U)                 ? cw2
                                                  : cw3;
        if (((dealer_cw >> static_cast<u32>(new_type)) & 1ULL) != 0ULL) {
            bounce_to_cold();  // tenhou needs the reference yaku judgement
            continue;
        }

        add_face_regs(hmd, hpd, hsd, hzd, new_tile);
        const int dealer_score = (next_dealer == 0U) ? s0
            : (next_dealer == 1U)                    ? s1
            : (next_dealer == 2U)                    ? s2
                                                     : s3;
        if (dealer_score >= kRiichiBetScore && !fast_prove_not_riichi(tables, hmd, hpd, hsd, hzd)) {
            bounce_to_cold();
            continue;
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
        if (rules.enable_special_abortive_draw && okinds >= 9) {
            m2 |= 1U << static_cast<u32>(kActionKyuushu - 64);
        }

        // Commit the complete new round state. Every seat is written from the
        // shared hand table, and the dealer's words carry the drawn tile. The
        // select compiles to predicated moves, so no lane takes a branch here.
        const u32 kd = next_dealer;
#pragma unroll
        for (int p = 0; p < kPlayers; ++p) {
            const bool is_dealer = static_cast<u32>(p) == kd;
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
        u32* const pm_dealer = batch.pmask + aosoa_idx(lane, 12, static_cast<int>(next_dealer) * 3);
        pm_dealer[0] = m0;
        pm_dealer[32] = m1;
        pm_dealer[64] = m2;
        u16* const mel = batch.melds + aosoa_idx(lane, 16, 0);
#pragma unroll 1
        for (int f = 0; f < 16; ++f) {
            mel[static_cast<u32>(f) << 5U] = kEmptyMeld;
        }
        if (per_seat_queues) {
            sh.deck[kFirstDrawIndex][tid] = kDrawnDeckSentinel;
        }
        flush_deck_lane(
            sh.deck,
            batch.deck,
            lane,
            tid,
            per_seat_queues,
            static_cast<int>(next_dealer)
        );

        batch.hot[hidx(kEnvMask0)] = m0;
        batch.hot[hidx(kEnvMask1)] = m1;
        batch.hot[hidx(kEnvMask2)] = m2;
        batch.hot[hidx(kFlags0)] = 0x0F000000U;  // only is_hand_concealed survives
        batch.hot[hidx(kFlags1)] = 0xFU | (next_dealer << 8U) | (next_dealer << 10U) |
            (static_cast<u32>(new_tile + 1) << 15U);
        batch.hot[hidx(kRoundPack)] =
            static_cast<u32>(kFirstDrawIndex - 1) | (static_cast<u32>(kDeadWallTiles) << 8U);
        u32 dmeta = 0U;
        if (s0 >= kRiichiBetScore)
            dmeta |= 1U << 20U;
        if (s1 >= kRiichiBetScore)
            dmeta |= 1U << 21U;
        if (s2 >= kRiichiBetScore)
            dmeta |= 1U << 22U;
        if (s3 >= kRiichiBetScore)
            dmeta |= 1U << 23U;
        batch.hot[hidx(kDiscAndMeta)] = dmeta;
        const u32 hi_cw = (static_cast<u32>(cw0 >> 32U) & 3U) |
            ((static_cast<u32>(cw1 >> 32U) & 3U) << 2U) |
            ((static_cast<u32>(cw2 >> 32U) & 3U) << 4U) |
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
        batch.hot[hidx(kStepCount)] += 1U;
        batch.hot[hidx(kDecDone)] += 1U;
        batch.hot[hidx(kColdAction)] = tenpai_new << 16U;

        // ColdMeta is 168 B = 21 u64 words (alignas(8), offsets locked by static_asserts in
        // fast_state.hpp). The scoring values above plus the carried fields are assembled into
        // whole words and written via strict-aliasing-safe std::memcpy as 21 aligned STG.64.
        ColdMeta* const cm_ptr = batch.cold + lane;
        const u64 keep_order0 = load_cold_u64(cm_ptr, 2);  // order_points[0..3], untouched by reset
        const u64 keep_order1 = load_cold_u64(cm_ptr, 3);
        const u64 keep_winds = load_cold_u64(cm_ptr, 10);  // init_wind[0..3] live in bytes 2..5
        const u64 keep_tail = load_cold_u64(cm_ptr, 11);  // round_limit/kyotaku/dummy in bytes 3..5
        const u64 honba_deal = load_cold_u64(cm_ptr, 8);
        const u32 iw = static_cast<u32>(keep_winds >> 16U);
        const u32 rkd = static_cast<u32>((keep_tail >> 24U) & 0xFFFFFFU);
        const u32 old_round = static_cast<u32>((keep_tail >> 16U) & 0xFFU);
        const u32 round_byte = (old_round + (dealer_continues ? 0U : 1U)) & 0xFFU;
        const u32 sw0 = (0U - next_dealer) & 3U;
        const u32 sw1 = (1U - next_dealer) & 3U;
        const u32 sw2 = (2U - next_dealer) & 3U;
        const u32 sw3 = (3U - next_dealer) & 3U;
        const u32 dora0 = static_cast<u32>(static_cast<u8>(static_cast<i8>(sh.deck[9][tid])));
        const u32 ura0 = rules.enable_ura_dora
            ? static_cast<u32>(static_cast<u8>(static_cast<i8>(sh.deck[8][tid])))
            : 0xFFU;
        store_cold_u64(
            cm_ptr,
            0,
            static_cast<u64>(static_cast<u32>(s0)) | (static_cast<u64>(static_cast<u32>(s1)) << 32U)
        );
        store_cold_u64(
            cm_ptr,
            1,
            static_cast<u64>(static_cast<u32>(s2)) | (static_cast<u64>(static_cast<u32>(s3)) << 32U)
        );
        store_cold_u64(cm_ptr, 2, keep_order0);
        store_cold_u64(cm_ptr, 3, keep_order1);
        store_cold_u64(
            cm_ptr,
            4,
            static_cast<u64>(__float_as_uint(static_cast<float>(d0))) |
                (static_cast<u64>(__float_as_uint(static_cast<float>(d1))) << 32U)
        );
        store_cold_u64(
            cm_ptr,
            5,
            static_cast<u64>(__float_as_uint(static_cast<float>(d2))) |
                (static_cast<u64>(__float_as_uint(static_cast<float>(d3))) << 32U)
        );
        store_cold_u64(cm_ptr, 6, 0U);
        store_cold_u64(cm_ptr, 7, 0U);
        store_cold_u64(
            cm_ptr,
            8,
            static_cast<u64>(static_cast<u32>(honba_deal) + 1U) |
                (static_cast<u64>(static_cast<u32>(honba_deal >> 32U) + 1U) << 32U)
        );
        store_cold_u64(
            cm_ptr,
            9,
            static_cast<u64>(dora0 | 0xFFFFFF00U) |
                (static_cast<u64>(0xFFU | (ura0 << 8U) | 0xFFFF0000U) << 32U)
        );
        store_cold_u64(
            cm_ptr,
            10,
            static_cast<u64>(0x0000FFFFU | ((iw & 0xFFFFU) << 16U)) |
                (static_cast<u64>(((iw >> 16U) & 0xFFFFU) | (sw0 << 16U) | (sw1 << 24U)) << 32U)
        );
        const u32 round_limit_byte = rkd & 0xFFU;
        const u32 kyotaku_byte = (rkd >> 8U) & 0xFFU;
        const u32 dummy_byte = (rkd >> 16U) & 0xFFU;
        store_cold_u64(
            cm_ptr,
            11,
            static_cast<u64>(sw2 | (sw3 << 8U) | (round_byte << 16U) | (round_limit_byte << 24U)) |
                (static_cast<u64>(kyotaku_byte | (dummy_byte << 8U)) << 32U)
        );
        store_cold_u64(cm_ptr, 12, 0U);  // has_yaku and padding
#pragma unroll
        for (int k = 13; k < 21; ++k) {
            store_cold_u64(cm_ptr, k, 0U);  // fan, fu
        }
    }
}

// Zero-spill initial reset. Mirrors reset_with_seed(tables, state, seed, 0,
// config) followed by pack_state_to_fast(state, 1, batch, lane, false) bit for
// bit, but keeps the wall and the four dealt hands in shared memory. The rare
// opening hands whose first decision needs the reference rule code (kokushi
// candidate, tenhou, or a hand that might declare riichi) are tagged
// kColdResetOnly and pushed onto cold_queue; the cold fallback replays
// reset_with_seed from deal 0 with the full reference engine.
__global__ __launch_bounds__(kResetBlockThreads, 7) void fast_init_reset_kernel(
    DeviceBatch batch,
    Tables tables,
    u64 base_seed,
    i8 round_limit,
    RuleConfig rules,
    bool per_seat_queues
) {
    __shared__ ResetShared sh;

    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * kResetBlockThreads);
    for (int base = static_cast<int>(blockIdx.x * kResetBlockThreads); base < batch.games;
         base += stride) {
        const int lane = base + tid;
        if (lane >= batch.games) {
            continue;
        }
        auto hidx = [lane](int f) -> u32 {
            return aosoa_idx(lane, kHotWords, f);
        };
        const u64 seed = resolve_lane_seed(batch, base_seed, lane);
        WallRng drng = dealer_rng_init(seed);
        const int dealer = static_cast<int>(rng_below(drng, static_cast<u32>(kPlayers)));
        shuffle_into_column(sh, tid, seed, 0U);
        if (commit_fresh_round(
                batch,
                tables,
                sh,
                lane,
                tid,
                dealer,
                round_limit,
                1U,
                false,
                rules.enable_ura_dora,
                rules.enable_special_abortive_draw,
                per_seat_queues
            )) {
            continue;
        }
        const u32 dm = batch.hot[hidx(kDiscAndMeta)];
        batch.hot[hidx(kDiscAndMeta)] = (dm & ~(7U << 29U)) | (kColdResetOnly << 29U);
        // The cold fallback replays reset_with_seed, which shuffles deal 0.
        batch.cold[lane].deal = 0U;
        const u32 pos = atomicAdd(batch.cold_count, 1U);
        batch.cold_queue[pos] = lane;
    }
}

template <bool kOnlyDone>
__global__ void __launch_bounds__(kResetBlockThreads, 4) fast_epoch_reset_kernel(
    DeviceBatch batch,
    Tables tables,
    u64 epoch_seed,
    u64 base_seed_fallback,
    bool init_active_seeds,
    u64* lane_seeds_io,
    i8 round_limit,
    RuleConfig rules,
    bool per_seat_queues
) {
    __shared__ ResetShared sh;

    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * kResetBlockThreads);
    for (int base = static_cast<int>(blockIdx.x * kResetBlockThreads); base < batch.games;
         base += stride) {
        const int lane = base + tid;
        if (lane >= batch.games) {
            continue;
        }
        auto hidx = [lane](int f) -> u32 {
            return aosoa_idx(lane, kHotWords, f);
        };
        if constexpr (kOnlyDone) {
            const u32 rpack = batch.hot[hidx(kRoundPack)];
            if (((rpack >> 28U) & 3U) == 0U) {
                if (init_active_seeds && lane_seeds_io != nullptr) {
                    lane_seeds_io[lane] = lane_seed(base_seed_fallback, lane);
                }
                continue;
            }
        }
        const u64 seed = lane_seed(epoch_seed, lane);
        if (lane_seeds_io != nullptr) {
            lane_seeds_io[lane] = seed;
        }
        WallRng drng = dealer_rng_init(seed);
        const int dealer = static_cast<int>(rng_below(drng, static_cast<u32>(kPlayers)));
        shuffle_into_column(sh, tid, seed, 0U);
        if (commit_fresh_round(
                batch,
                tables,
                sh,
                lane,
                tid,
                dealer,
                round_limit,
                1U,
                false,
                rules.enable_ura_dora,
                rules.enable_special_abortive_draw,
                per_seat_queues
            )) {
            continue;
        }
        const u32 dm = batch.hot[hidx(kDiscAndMeta)];
        batch.hot[hidx(kDiscAndMeta)] = (dm & ~(7U << 29U)) | (kColdResetOnly << 29U);
        batch.cold[lane].deal = 0U;
        const u32 pos = atomicAdd(batch.cold_count, 1U);
        batch.cold_queue[pos] = lane;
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

void launch_fast_round_reset(
    DeviceBatch batch,
    Tables tables,
    u64 base_seed,
    const EngineConfig& config,
    cudaStream_t stream
) {
    static std::atomic<std::uint64_t> configured_mask{0ULL};
    configure_cuda_attr_once_per_device(configured_mask, []() noexcept {
        return cudaFuncSetAttribute(
            fast_round_reset_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
    });
    const unsigned int max_blocks = 7U * query_device_sm_count();
    const unsigned int games_u = static_cast<unsigned int>(batch.games);
    const unsigned int needed = (games_u + kResetBlockThreads - 1U) / kResetBlockThreads;
    const unsigned int blocks = (needed < max_blocks) ? needed : max_blocks;
    if (blocks == 0U) {
        return;
    }
    fast_round_reset_kernel<<<blocks, kResetBlockThreads, 0, stream>>>(
        batch,
        tables,
        base_seed,
        config.round_limit,
        config.rules,
        config.crn_round_wall_key,
        config.per_seat_draw_queues
    );
}

void launch_fast_init_reset_with_rules(
    DeviceBatch batch,
    Tables tables,
    u64 base_seed,
    const EngineConfig& config,
    cudaStream_t stream
) {
    static std::atomic<std::uint64_t> configured_mask{0ULL};
    configure_cuda_attr_once_per_device(configured_mask, []() noexcept {
        return cudaFuncSetAttribute(
            fast_init_reset_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
    });
    // The kernel runs a grid-stride loop, so one block per 64 games fills every
    // wave without a host-side block cap.
    const unsigned int needed =
        (static_cast<unsigned int>(batch.games) + kResetBlockThreads - 1U) / kResetBlockThreads;
    if (needed == 0U) {
        return;
    }
    fast_init_reset_kernel<<<needed, kResetBlockThreads, 0, stream>>>(
        batch,
        tables,
        base_seed,
        config.round_limit,
        config.rules,
        config.per_seat_draw_queues
    );
}

void launch_fast_epoch_reset_with_rules(
    DeviceBatch batch,
    Tables tables,
    u64 epoch_seed,
    u64 base_seed_fallback,
    bool init_active_seeds,
    u64* lane_seeds_io,
    bool only_done,
    const EngineConfig& config,
    cudaStream_t stream
) {
    static std::atomic<std::uint64_t> configured_mask{0ULL};
    configure_cuda_attr_once_per_device(configured_mask, []() noexcept {
        const cudaError_t e0 = cudaFuncSetAttribute(
            fast_epoch_reset_kernel<false>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        const cudaError_t e1 = cudaFuncSetAttribute(
            fast_epoch_reset_kernel<true>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        return (e0 != cudaSuccess) ? e0 : e1;
    });
    const unsigned int needed =
        (static_cast<unsigned int>(batch.games) + kResetBlockThreads - 1U) / kResetBlockThreads;
    if (needed == 0U) {
        return;
    }
    if (only_done) {
        fast_epoch_reset_kernel<true><<<needed, kResetBlockThreads, 0, stream>>>(
            batch,
            tables,
            epoch_seed,
            base_seed_fallback,
            init_active_seeds,
            lane_seeds_io,
            config.round_limit,
            config.rules,
            config.per_seat_draw_queues
        );
    } else {
        fast_epoch_reset_kernel<false><<<needed, kResetBlockThreads, 0, stream>>>(
            batch,
            tables,
            epoch_seed,
            base_seed_fallback,
            init_active_seeds,
            lane_seeds_io,
            config.round_limit,
            config.rules,
            config.per_seat_draw_queues
        );
    }
}

void launch_fast_init_reset(
    DeviceBatch batch,
    Tables tables,
    u64 base_seed,
    i8 round_limit,
    cudaStream_t stream
) {
    EngineConfig config{};
    config.round_limit = round_limit;
    launch_fast_init_reset_with_rules(batch, tables, base_seed, config, stream);
}

}  // namespace mahcu::fast
