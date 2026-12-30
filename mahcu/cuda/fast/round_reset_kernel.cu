// Native haitei, round, and abortive-draw reset kernel and launcher.
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>

#include "../fast_hand.hpp"
#include "../fast_launch.hpp"
#include "../fast_state.hpp"
#include "launch_utils.cuh"
#include "mahcu/engine.hpp"
#include "reset_detail.cuh"

namespace mahcu::fast {
namespace {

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

}  // namespace mahcu::fast
