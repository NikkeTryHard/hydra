// Native round reset for haitei discards. The hot kernel routes the final
// discard here instead of paying for a full State unpack/step/repack. Every
// field written below mirrors carry_over_in_place + init_round_from_prepared
// plus the noten settlement in abortive_draw_normal. Shared memory holds the
// shuffled wall and the four hands so the kernel needs zero local stack.
#include "fast_hand.hpp"

#include <cuda_runtime.h>

namespace h3sim::fast {
namespace {

constexpr unsigned int kResetBlockThreads = 64;

__device__ __forceinline__ void add_face_regs(u32 &hm, u32 &hp, u32 &hs, u32 &hz, int face) {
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

// Deal one player's 13 starting tiles into four packed hand words. The caller
// stores those words in the shared hand table so commit never re-deals a seat.
__device__ __forceinline__ void deal_player_regs(const u8 sh_deck[kPhysicalTiles][kResetBlockThreads],
                                                 int p, int tid, u32 &hm, u32 &hp, u32 &hs,
                                                 u32 &hz) {
    hm = 0U;
    hp = 0U;
    hs = 0U;
    hz = 0U;
#pragma unroll 1
    for (int t = 0; t < kInitialHandTiles; ++t) {
        const int face = static_cast<int>(
                sh_deck[kPhysicalTiles - kInitialHandTiles * kPlayers + p * kInitialHandTiles +
                        t][tid]);
        add_face_regs(hm, hp, hs, hz, face);
    }
}
__device__ __forceinline__ u32 face_count_after_draw(int type, u32 hm, u32 hp, u32 hs, u32 hz);

// A single fast_can_win_mask call compiles into one shared code path; the
// per-player specialisation below keeps the results in named registers.
__device__ __forceinline__ u64 reset_win_mask(const Tables &tables, u32 hm, u32 hp, u32 hs,
                                              u32 hz) {
    return fast_can_win_mask(tables, hm, hp, hs, hz);
}
__device__ __forceinline__ int noten_delta(int ten, int tc) {
    if (tc == 0 || tc == kPlayers) {
        return 0;
    }
    return ten != 0 ? kNotenPenaltyScore / tc : -kNotenPenaltyScore / (kPlayers - tc);
}

__global__ __launch_bounds__(kResetBlockThreads, 7) void fast_round_reset_kernel(
        DeviceBatch batch, Tables tables, u64 base_seed) {
    __shared__ u8 sh_deck[kPhysicalTiles][kResetBlockThreads];
    __shared__ u32 sh_h[16][kResetBlockThreads];

    const int tid = static_cast<int>(threadIdx.x);
    const u32 count = *batch.reset_count;
    const u32 chunk = (count + gridDim.x - 1U) / gridDim.x;
    const u32 start = blockIdx.x * chunk;
    const u32 end = (start + chunk < count) ? (start + chunk) : count;
    for (u32 idx = start + static_cast<u32>(tid); idx < end; idx += kResetBlockThreads) {
        const int lane = batch.reset_queue[idx];
        auto hidx = [lane](int f) -> u32 { return aosoa_idx(lane, kHotWords, f); };
        ColdMeta &cm = batch.cold[lane];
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
        if (s1 > best_score ||
            (s1 == best_score && cm.init_wind[1] < cm.init_wind[best_player])) {
            best_score = s1;
            best_player = 1;
        }
        if (s2 > best_score ||
            (s2 == best_score && cm.init_wind[2] < cm.init_wind[best_player])) {
            best_score = s2;
            best_player = 2;
        }
        if (s3 > best_score ||
            (s3 == best_score && cm.init_wind[3] < cm.init_wind[best_player])) {
            best_score = s3;
            best_player = 3;
        }
        const bool any_negative = s0 < 0 || s1 < 0 || s2 < 0 || s3 < 0;
        const bool final_round = cm.round >= cm.round_limit;
        const bool last_extra_round = cm.round >= cm.round_limit + kSuddenDeathRounds;
        const bool deal_passes = !dealer_continues || best_player == static_cast<int>(dealer);
        const bool game_end = any_won || any_negative ||
                              (last_extra_round && !dealer_continues) ||
                              (final_round && deal_passes && best_score >= kTargetScore);

        auto bounce_to_cold = [&]() {
            u32 dm = batch.hot[hidx(kDiscAndMeta)];
            dm = (dm & ~(7U << 29U)) | (kColdFullStep << 29U);
            batch.hot[hidx(kDiscAndMeta)] = dm;
            const u32 old_ca = batch.hot[hidx(kColdAction)];
            batch.hot[hidx(kColdAction)] = old_ca & ~0x00F00000U;
            const u32 pos = atomicAdd(batch.cold_count, 1U);
            batch.cold_queue[pos] = lane;
        };
        if (game_end) {
            bounce_to_cold();
            continue;
        }

        // Exact lazy wall generation: prepare_next_wall uses this seed and
        // deal, then start_next_round_or_end_game advances the deal counter.
        #pragma unroll 1
        for (int id = 0; id < kPhysicalTiles; ++id) {
            sh_deck[id][tid] = static_cast<u8>(tile_from_id(id));
        }
        const u64 seed = lane_seed(base_seed, lane);
        WallRng rng{seed ^ (static_cast<u64>(cm.deal) * 0x9E3779B97F4A7C15ULL)};
        #pragma unroll 1
        for (int i = kPhysicalTiles - 1; i > 0; --i) {
            const u32 other = rng_below(rng, static_cast<u32>(i + 1));
            const u8 tmp = sh_deck[i][tid];
            sh_deck[i][tid] = sh_deck[other][tid];
            sh_deck[other][tid] = tmp;
        }

        // next_dealer depends only on the carried tenpai bits, so it is known
        // before hands are dealt. Each seat's four hand words go into the shared
        // table sh_h, and commit reads them back with branch-free indexed loads.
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
            deal_player_regs(sh_deck, p, tid, hm, hp, hs, hz);
            sh_h[4 * p + 0][tid] = hm;
            sh_h[4 * p + 1][tid] = hp;
            sh_h[4 * p + 2][tid] = hs;
            sh_h[4 * p + 3][tid] = hz;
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
        u32 hmd = sh_h[dealer_base + 0U][tid];
        u32 hpd = sh_h[dealer_base + 1U][tid];
        u32 hsd = sh_h[dealer_base + 2U][tid];
        u32 hzd = sh_h[dealer_base + 3U][tid];

        u32 tenpai_new = 0U;
        tenpai_new |= (cw0 != 0ULL) ? 1U : 0U;
        tenpai_new |= (cw1 != 0ULL) ? 2U : 0U;
        tenpai_new |= (cw2 != 0ULL) ? 4U : 0U;
        tenpai_new |= (cw3 != 0ULL) ? 8U : 0U;

        const int new_tile = static_cast<int>(sh_deck[kFirstDrawIndex][tid]);
        const int new_type = fast_tile_type(new_tile);
        const u64 dealer_cw = (next_dealer == 0U)   ? cw0
                              : (next_dealer == 1U) ? cw1
                              : (next_dealer == 2U) ? cw2
                                                    : cw3;
        if (((dealer_cw >> static_cast<u32>(new_type)) & 1ULL) != 0ULL) {
            bounce_to_cold(); // tenhou needs the reference yaku judgement
            continue;
        }

        add_face_regs(hmd, hpd, hsd, hzd, new_tile);
        const int dealer_score = (next_dealer == 0U)   ? s0
                                 : (next_dealer == 1U) ? s1
                                 : (next_dealer == 2U) ? s2
                                                       : s3;
        if (dealer_score >= kRiichiBetScore &&
            !fast_prove_not_riichi(tables, hmd, hpd, hsd, hzd)) {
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
        const u64 kan34 =
                static_cast<u64>(pack9_step3((hmd >> 2U) & 0x01249249U)) |
                (static_cast<u64>(pack9_step3((hpd >> 2U) & 0x01249249U)) << 9U) |
                (static_cast<u64>(pack9_step3((hsd >> 2U) & 0x01249249U)) << 18U) |
                (static_cast<u64>(pack7_step3((hzd >> 2U) & 0x00049249U)) << 27U);
        m1 |= static_cast<u32>(kan34 << 5U);
        m2 |= static_cast<u32>(kan34 >> 27U);
        const int okinds = ((hmd & 7U) != 0U ? 1 : 0) + (((hmd >> 24U) & 7U) != 0U ? 1 : 0) +
                           ((hpd & 7U) != 0U ? 1 : 0) + (((hpd >> 24U) & 7U) != 0U ? 1 : 0) +
                           ((hsd & 7U) != 0U ? 1 : 0) + (((hsd >> 24U) & 7U) != 0U ? 1 : 0) +
                           popcnt32(pack7_step3((hzd | (hzd >> 1U) | (hzd >> 2U)) & 0x00049249U));
        if (okinds >= 9) {
            m2 |= 1U << static_cast<u32>(kActionKyuushu - 64);
        }

        // Commit the complete new round state. Every seat is written from the
        // shared hand table, and the dealer's words carry the drawn tile. The
        // select compiles to predicated moves, so no lane takes a branch here.
        const u32 kd = next_dealer;
        #pragma unroll
        for (int p = 0; p < kPlayers; ++p) {
            const bool is_dealer = static_cast<u32>(p) == kd;
            batch.hot[hidx(kHandM0 + p)] = is_dealer ? hmd : sh_h[4 * p + 0][tid];
            batch.hot[hidx(kHandP0 + p)] = is_dealer ? hpd : sh_h[4 * p + 1][tid];
            batch.hot[hidx(kHandS0 + p)] = is_dealer ? hsd : sh_h[4 * p + 2][tid];
            batch.hot[hidx(kHandZ0 + p)] = is_dealer ? hzd : sh_h[4 * p + 3][tid];
        }
        u32 *const pm = batch.pmask + aosoa_idx(lane, 12, 0);
        #pragma unroll 1
        for (int f = 0; f < 12; ++f) {
            pm[static_cast<u32>(f) << 5U] = 0U;
        }
        u32 *const pm_dealer = batch.pmask + aosoa_idx(lane, 12, static_cast<int>(next_dealer) * 3);
        pm_dealer[0] = m0;
        pm_dealer[32] = m1;
        pm_dealer[64] = m2;
        u16 *const mel = batch.melds + aosoa_idx(lane, 16, 0);
        #pragma unroll 1
        for (int f = 0; f < 16; ++f) {
            mel[static_cast<u32>(f) << 5U] = kEmptyMeld;
        }
        u8 *const deck = batch.deck + aosoa_idx(lane, kPhysicalTiles, 0);
        #pragma unroll 1
        for (int i = 0; i < kPhysicalTiles; ++i) {
            deck[static_cast<u32>(i) << 5U] = sh_deck[i][tid];
        }

        batch.hot[hidx(kEnvMask0)] = m0;
        batch.hot[hidx(kEnvMask1)] = m1;
        batch.hot[hidx(kEnvMask2)] = m2;
        batch.hot[hidx(kFlags0)] = 0x0F000000U; // only is_hand_concealed survives
        batch.hot[hidx(kFlags1)] = 0xFU | (next_dealer << 8U) | (next_dealer << 10U) |
                                   (static_cast<u32>(new_tile + 1) << 15U);
        batch.hot[hidx(kRoundPack)] = static_cast<u32>(kFirstDrawIndex - 1) |
                                      (static_cast<u32>(kDeadWallTiles) << 8U);
        u32 dmeta = 0U;
        if (s0 >= kRiichiBetScore) dmeta |= 1U << 20U;
        if (s1 >= kRiichiBetScore) dmeta |= 1U << 21U;
        if (s2 >= kRiichiBetScore) dmeta |= 1U << 22U;
        if (s3 >= kRiichiBetScore) dmeta |= 1U << 23U;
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
            cm.pending_rewards[p] = 0.0F;
            cm.seat_wind[p] = static_cast<i8>((p - static_cast<int>(next_dealer) + kPlayers) %
                                              kPlayers);
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                cm.has_yaku[p][c] = 0U;
                cm.fan[p][c] = 0;
                cm.fu[p][c] = 0;
            }
        }
        cm.score[0] = s0;
        cm.score[1] = s1;
        cm.score[2] = s2;
        cm.score[3] = s3;
        cm.rewards[0] = static_cast<float>(d0);
        cm.rewards[1] = static_cast<float>(d1);
        cm.rewards[2] = static_cast<float>(d2);
        cm.rewards[3] = static_cast<float>(d3);
        batch.hot[hidx(kStepCount)] += 1U;
        batch.hot[hidx(kDecDone)] += 1U;
        batch.hot[hidx(kColdAction)] = tenpai_new << 16U;

        cm.honba += 1;
        cm.deal += 1;
        cm.round = static_cast<i8>(cm.round + (dealer_continues ? 0 : 1));
        for (int i = 1; i < kMaxDoraIndicators; ++i) {
            cm.dora_indicators[i] = -1;
            cm.ura_dora_indicators[i] = -1;
        }
        cm.dora_indicators[0] = static_cast<i8>(sh_deck[9][tid]);
        cm.ura_dora_indicators[0] = static_cast<i8>(sh_deck[8][tid]);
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

// Zero-spill initial reset. Mirrors reset_with_seed(tables, state, seed, 0,
// config) followed by pack_state_to_fast(state, 1, batch, lane, false) bit for
// bit, but keeps the wall and the four dealt hands in shared memory. The rare
// opening hands whose first decision needs the reference rule code (kokushi
// candidate, tenhou, or a hand that might declare riichi) are tagged
// kColdResetOnly and pushed onto cold_queue; the cold fallback replays
// reset_with_seed from deal 0 with the full reference engine.
__global__ __launch_bounds__(kResetBlockThreads, 7) void fast_init_reset_kernel(
        DeviceBatch batch, Tables tables, u64 base_seed, i8 round_limit) {
    __shared__ u8 sh_deck[kPhysicalTiles][kResetBlockThreads];
    __shared__ u32 sh_h[16][kResetBlockThreads];

    const int tid = static_cast<int>(threadIdx.x);
    for (int lane = static_cast<int>(blockIdx.x * kResetBlockThreads) + tid; lane < batch.games;
         lane += static_cast<int>(gridDim.x * kResetBlockThreads)) {
        auto hidx = [lane](int f) -> u32 { return aosoa_idx(lane, kHotWords, f); };

        auto bounce_to_cold = [&]() {
            const u32 dm = batch.hot[hidx(kDiscAndMeta)];
            batch.hot[hidx(kDiscAndMeta)] = (dm & ~(7U << 29U)) | (kColdResetOnly << 29U);
            // The cold fallback replays reset_with_seed, which shuffles deal 0.
            batch.cold[lane].deal = 0U;
            const u32 pos = atomicAdd(batch.cold_count, 1U);
            batch.cold_queue[pos] = lane;
        };

        const u64 seed = lane_seed(base_seed, lane);
        WallRng drng{seed ^ 0xA5A5A5A5DEADBEEFULL};
        const u32 dealer = rng_below(drng, static_cast<u32>(kPlayers));

        #pragma unroll 1
        for (int id = 0; id < kPhysicalTiles; ++id) {
            sh_deck[id][tid] = static_cast<u8>(tile_from_id(id));
        }
        // A fresh game starts at deal 0, so the shuffle seed reduces to `seed`.
        WallRng rng{seed};
        #pragma unroll 1
        for (int i = kPhysicalTiles - 1; i > 0; --i) {
            const u32 other = rng_below(rng, static_cast<u32>(i + 1));
            const u8 tmp = sh_deck[i][tid];
            sh_deck[i][tid] = sh_deck[other][tid];
            sh_deck[other][tid] = tmp;
        }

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
            deal_player_regs(sh_deck, p, tid, hm, hp, hs, hz);
            sh_h[4 * p + 0][tid] = hm;
            sh_h[4 * p + 1][tid] = hp;
            sh_h[4 * p + 2][tid] = hs;
            sh_h[4 * p + 3][tid] = hz;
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

        const u32 dealer_base = 4U * dealer;
        u32 hmd = sh_h[dealer_base + 0U][tid];
        u32 hpd = sh_h[dealer_base + 1U][tid];
        u32 hsd = sh_h[dealer_base + 2U][tid];
        u32 hzd = sh_h[dealer_base + 3U][tid];

        u32 tenpai_new = 0U;
        tenpai_new |= (cw0 != 0ULL) ? 1U : 0U;
        tenpai_new |= (cw1 != 0ULL) ? 2U : 0U;
        tenpai_new |= (cw2 != 0ULL) ? 4U : 0U;
        tenpai_new |= (cw3 != 0ULL) ? 8U : 0U;

        const int new_tile = static_cast<int>(sh_deck[kFirstDrawIndex][tid]);
        const int new_type = fast_tile_type(new_tile);
        const u64 dealer_cw = (dealer == 0U)   ? cw0
                              : (dealer == 1U) ? cw1
                              : (dealer == 2U) ? cw2
                                               : cw3;
        if (((dealer_cw >> static_cast<u32>(new_type)) & 1ULL) != 0ULL) {
            bounce_to_cold(); // tenhou needs the reference yaku judgement
            continue;
        }

        add_face_regs(hmd, hpd, hsd, hzd, new_tile);
        // Every seat starts on kStartingScore, so the riichi bet is always
        // affordable and only the tenpai proof can decide the fallback.
        if (!fast_prove_not_riichi(tables, hmd, hpd, hsd, hzd)) {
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
        const u64 kan34 =
                static_cast<u64>(pack9_step3((hmd >> 2U) & 0x01249249U)) |
                (static_cast<u64>(pack9_step3((hpd >> 2U) & 0x01249249U)) << 9U) |
                (static_cast<u64>(pack9_step3((hsd >> 2U) & 0x01249249U)) << 18U) |
                (static_cast<u64>(pack7_step3((hzd >> 2U) & 0x00049249U)) << 27U);
        m1 |= static_cast<u32>(kan34 << 5U);
        m2 |= static_cast<u32>(kan34 >> 27U);
        const int okinds = ((hmd & 7U) != 0U ? 1 : 0) + (((hmd >> 24U) & 7U) != 0U ? 1 : 0) +
                           ((hpd & 7U) != 0U ? 1 : 0) + (((hpd >> 24U) & 7U) != 0U ? 1 : 0) +
                           ((hsd & 7U) != 0U ? 1 : 0) + (((hsd >> 24U) & 7U) != 0U ? 1 : 0) +
                           popcnt32(pack7_step3((hzd | (hzd >> 1U) | (hzd >> 2U)) & 0x00049249U));
        if (okinds >= 9) {
            m2 |= 1U << static_cast<u32>(kActionKyuushu - 64);
        }

        // Commit the complete initial FastBatch image. Every seat is written
        // from the shared hand table, and the dealer's words carry the drawn
        // tile; the select compiles to predicated moves, so no lane branches.
        #pragma unroll
        for (int p = 0; p < kPlayers; ++p) {
            const bool is_dealer = static_cast<u32>(p) == dealer;
            batch.hot[hidx(kHandM0 + p)] = is_dealer ? hmd : sh_h[4 * p + 0][tid];
            batch.hot[hidx(kHandP0 + p)] = is_dealer ? hpd : sh_h[4 * p + 1][tid];
            batch.hot[hidx(kHandS0 + p)] = is_dealer ? hsd : sh_h[4 * p + 2][tid];
            batch.hot[hidx(kHandZ0 + p)] = is_dealer ? hzd : sh_h[4 * p + 3][tid];
        }
        u32 *const pm = batch.pmask + aosoa_idx(lane, 12, 0);
        #pragma unroll 1
        for (int f = 0; f < 12; ++f) {
            pm[static_cast<u32>(f) << 5U] = 0U;
        }
        u32 *const pm_dealer =
                batch.pmask + aosoa_idx(lane, 12, static_cast<int>(dealer) * 3);
        pm_dealer[0] = m0;
        pm_dealer[32] = m1;
        pm_dealer[64] = m2;
        u16 *const mel = batch.melds + aosoa_idx(lane, 16, 0);
        #pragma unroll 1
        for (int f = 0; f < 16; ++f) {
            mel[static_cast<u32>(f) << 5U] = kEmptyMeld;
        }
        u8 *const deck = batch.deck + aosoa_idx(lane, kPhysicalTiles, 0);
        #pragma unroll 1
        for (int i = 0; i < kPhysicalTiles; ++i) {
            deck[static_cast<u32>(i) << 5U] = sh_deck[i][tid];
        }

        batch.hot[hidx(kEnvMask0)] = m0;
        batch.hot[hidx(kEnvMask1)] = m1;
        batch.hot[hidx(kEnvMask2)] = m2;
        batch.hot[hidx(kFlags0)] = 0x0F000000U; // only is_hand_concealed survives
        batch.hot[hidx(kFlags1)] = 0xFU | (dealer << 8U) | (dealer << 10U) |
                                   (static_cast<u32>(new_tile + 1) << 15U);
        batch.hot[hidx(kRoundPack)] = static_cast<u32>(kFirstDrawIndex - 1) |
                                      (static_cast<u32>(kDeadWallTiles) << 8U);
        batch.hot[hidx(kDiscAndMeta)] = 0xFU << 20U; // all four still hold the bet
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
        batch.hot[hidx(kStepCount)] = 0U;
        batch.hot[hidx(kDecDone)] = 0U;
        batch.hot[hidx(kColdAction)] = tenpai_new << 16U;

        ColdMeta &cm = batch.cold[lane];
        #pragma unroll
        for (int p = 0; p < kPlayers; ++p) {
            cm.score[p] = kStartingScore;
            cm.order_points[p] = 0;
            cm.rewards[p] = 0.0F;
            cm.pending_rewards[p] = 0.0F;
            const int wind = (p - static_cast<int>(dealer) + kPlayers) & 3;
            cm.init_wind[p] = static_cast<i8>(wind);
            cm.seat_wind[p] = static_cast<i8>(wind);
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                cm.has_yaku[p][c] = 0U;
                cm.fan[p][c] = 0;
                cm.fu[p][c] = 0;
            }
        }
        cm.honba = 0;
        cm.deal = 1U;
        cm.round = 0;
        cm.round_limit = round_limit;
        cm.kyotaku = 0;
        cm.dummy_count = 0;
        cm.dora_indicators[0] = static_cast<i8>(sh_deck[kFirstDoraIndicatorIndex][tid]);
        cm.ura_dora_indicators[0] =
                static_cast<i8>(sh_deck[kFirstDoraIndicatorIndex - 1][tid]);
        for (int i = 1; i < kMaxDoraIndicators; ++i) {
            cm.dora_indicators[i] = -1;
            cm.ura_dora_indicators[i] = -1;
        }
    }
}

} // namespace

void launch_fast_round_reset(DeviceBatch batch, Tables tables, u64 base_seed,
                             cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        (void)cudaFuncSetAttribute(fast_round_reset_kernel,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        configured = true;
    }
    constexpr unsigned int kMaxBlocks = 336; // 7 blocks/SM x 48 SMs on sm_120
    const unsigned int games_u = static_cast<unsigned int>(batch.games);
    const unsigned int blocks = (games_u < kMaxBlocks) ? games_u : kMaxBlocks;
    if (blocks == 0U) {
        return;
    }
    fast_round_reset_kernel<<<blocks, kResetBlockThreads, 0, stream>>>(batch, tables, base_seed);
}

void launch_fast_init_reset(DeviceBatch batch, Tables tables, u64 base_seed, i8 round_limit,
                            cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        (void)cudaFuncSetAttribute(fast_init_reset_kernel,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        configured = true;
    }
    // The kernel runs a grid-stride loop, so one block per 64 games fills every
    // wave without a host-side block cap.
    const unsigned int needed =
            (static_cast<unsigned int>(batch.games) + kResetBlockThreads - 1U) / kResetBlockThreads;
    if (needed == 0U) {
        return;
    }
    fast_init_reset_kernel<<<needed, kResetBlockThreads, 0, stream>>>(batch, tables, base_seed,
                                                                     round_limit);
}

} // namespace h3sim::fast
