// Imaginary-deal inter-kyoku reshuffle kernel and public async entry point.
#include <cuda_runtime.h>

#include <cstdint>

#include "../aivat_launch.hpp"
#include "../fast_state.hpp"
#include "api_util.cuh"
#include "config_detail.cuh"
#include "imag_detail.cuh"
#include "mahcu/aivat.hpp"
#include "mahcu/cuda_batch.hpp"

namespace mahcu::aivat_detail {
namespace {

struct ImagDealReshuffleArgs {
    fast::DeviceBatch batch;
    Tables tables;
    int count;
    u64 rng_seed;
    u64 rng_step;
    u32 draw_idx_m;
    u8 enable_ura_dora;
    u8 enable_special_abortive;
    u8 antithetic;
};

__global__ void __launch_bounds__(kImagBlockThreads, 4) imag_deal_reshuffle_kernel(
    ImagDealReshuffleArgs a
) {
    __shared__ ImagResetShared sh;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = static_cast<int>(blockIdx.x) * static_cast<int>(kImagBlockThreads) + tid;
    if (lane >= a.count) {
        return;
    }

    // 1) Independent Philox-4x32-10 Fisher-Yates shuffle over the canonical 136-tile wall.
    //    When antithetic != 0 and draw_idx_m >= 1, pairs (2j-1, 2j) share eff_m = ((m-1)>>1)+1
    //    and the odd replica applies the exact 68-swap involution swap(deck[i], deck[i+68])
    //    producing strictly disjoint opening hands + dora indicators ({8,9} U [83..135] vs
    //    {76,77} U [15..67]) with 0 extra shared memory and 0 extra registers (STACK: 0).
    const bool use_anti = (a.antithetic != 0U) && (a.draw_idx_m >= 1U);
    const u32 eff_m = use_anti ? (((a.draw_idx_m - 1U) >> 1U) + 1U) : a.draw_idx_m;
    const bool do_anti_swap = use_anti && (((a.draw_idx_m - 1U) & 1U) != 0U);
#pragma unroll 1
    for (int id = 0; id < kPhysicalTiles; ++id) {
        sh.deck[id][tid] = static_cast<u8>(tile_from_id(id));
    }
    const u64 mixed_key = mix_u64(a.rng_seed ^ mix_u64(a.rng_step ^ 0xA0761D6478BD642FULL));
    const u32 k0 = static_cast<u32>(mixed_key);
    const u32 k1 = static_cast<u32>(mixed_key >> 32U);
    const u32 c3_step = static_cast<u32>(a.rng_step);
    u32 rbuf0 = 0U;
    u32 rbuf1 = 0U;
    u32 rbuf2 = 0U;
    u32 rbuf3 = 0U;
    u32 blk_idx = 0U;
    int rpos = 4;
#pragma unroll 1
    for (int i = kPhysicalTiles - 1; i > 0; --i) {
        if (rpos == 4) {
            philox4x32_10_dev(
                static_cast<u32>(lane),
                eff_m,
                blk_idx,
                c3_step,
                k0,
                k1,
                rbuf0,
                rbuf1,
                rbuf2,
                rbuf3
            );
            ++blk_idx;
            rpos = 0;
        }
        const u32 r = (rpos == 0) ? rbuf0 : ((rpos == 1) ? rbuf1 : ((rpos == 2) ? rbuf2 : rbuf3));
        ++rpos;
        const u32 other = static_cast<u32>((static_cast<u64>(r) * static_cast<u64>(i + 1)) >> 32U);
        const u8 tmp = sh.deck[i][tid];
        sh.deck[i][tid] = sh.deck[other][tid];
        sh.deck[other][tid] = tmp;
    }
    if (do_anti_swap) {
#pragma unroll 1
        for (int i = 0; i < (kPhysicalTiles / 2); ++i) {
            const u8 tmp = sh.deck[i][tid];
            sh.deck[i][tid] = sh.deck[i + (kPhysicalTiles / 2)][tid];
            sh.deck[i + (kPhysicalTiles / 2)][tid] = tmp;
        }
    }

    // 2) Preserve pre-deal kyoku metadata (dealer, scores, winds, round, honba, kyotaku).
    auto hidx = [lane](int f) -> u32 {
        return fast::aosoa_idx(lane, fast::kHotWords, f);
    };
    const u32 old_f1 = a.batch.hot[hidx(fast::kFlags1)];
    const u32 dealer_u = (old_f1 >> 10U) & 3U;
    fast::ColdMeta& cm = a.batch.cold[lane];
    u32 score_ge_10 = 0U;
#pragma unroll
    for (int p = 0; p < kPlayers; ++p) {
        if (cm.score[p] >= kRiichiBetScore) {
            score_ge_10 |= (1U << static_cast<u32>(p));
        }
    }

    // 3) Deal exact 13-tile opening hands and exact wait masks (including Kokushi).
    u64 cw0 = 0ULL;
    u64 cw1 = 0ULL;
    u64 cw2 = 0ULL;
    u64 cw3 = 0ULL;
#pragma unroll 1
    for (int p = 0; p < kPlayers; ++p) {
        u32 hm = 0U;
        u32 hp = 0U;
        u32 hs = 0U;
        u32 hz = 0U;
#pragma unroll 1
        for (int t = 0; t < kInitialHandTiles; ++t) {
            const int face = static_cast<int>(
                sh.deck[kPhysicalTiles - kInitialHandTiles * kPlayers + p * kInitialHandTiles + t]
                       [tid]
            );
            imag_add_face_regs(hm, hp, hs, hz, face);
        }
        sh.h[4 * p + 0][tid] = hm;
        sh.h[4 * p + 1][tid] = hp;
        sh.h[4 * p + 2][tid] = hs;
        sh.h[4 * p + 3][tid] = hz;
        const u64 cw = imag_win_mask_13(a.tables, hm, hp, hs, hz);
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

    // 4) Dealer's 14th drawn tile + exact opening legal action mask (incl. Tenhou & Double Riichi).
    const u32 dealer_base = 4U * dealer_u;
    u32 hmd = sh.h[dealer_base + 0U][tid];
    u32 hpd = sh.h[dealer_base + 1U][tid];
    u32 hsd = sh.h[dealer_base + 2U][tid];
    u32 hzd = sh.h[dealer_base + 3U][tid];

    const u32 tenpai_new = ((cw0 != 0ULL) ? 1U : 0U) | ((cw1 != 0ULL) ? 2U : 0U) |
        ((cw2 != 0ULL) ? 4U : 0U) | ((cw3 != 0ULL) ? 8U : 0U);
    const int new_tile = static_cast<int>(sh.deck[kFirstDrawIndex][tid]);
    const int new_type = fast::fast_tile_type(new_tile);
    const u64 dealer_cw =
        (dealer_u == 0U) ? cw0 : ((dealer_u == 1U) ? cw1 : ((dealer_u == 2U) ? cw2 : cw3));
    const bool can_tenhou = ((dealer_cw >> static_cast<u32>(new_type)) & 1ULL) != 0ULL;

    imag_add_face_regs(hmd, hpd, hsd, hzd, new_tile);

    u32 m0 = 0U;
    u32 m1 = 0U;
    fast::build_discard_mask37(hmd, hpd, hsd, hzd, m0, m1);
    if (new_tile >= kTileTypes || imag_face_count_after_draw(new_tile, hmd, hpd, hsd, hzd) < 2U) {
        fast::clear_face_from_mask37(new_tile, m0, m1);
    }
    u32 m2 = 1U << static_cast<u32>(kActionTsumogiri - 64);
    const u64 kan34 = static_cast<u64>(swar::pack9_step3((hmd >> 2U) & 0x01249249U)) |
        (static_cast<u64>(swar::pack9_step3((hpd >> 2U) & 0x01249249U)) << 9U) |
        (static_cast<u64>(swar::pack9_step3((hsd >> 2U) & 0x01249249U)) << 18U) |
        (static_cast<u64>(swar::pack7_step3((hzd >> 2U) & 0x00049249U)) << 27U);
    m1 |= static_cast<u32>(kan34 << 5U);
    m2 |= static_cast<u32>(kan34 >> 27U);

    const int okinds = ((hmd & 7U) != 0U ? 1 : 0) + (((hmd >> 24U) & 7U) != 0U ? 1 : 0) +
        ((hpd & 7U) != 0U ? 1 : 0) + (((hpd >> 24U) & 7U) != 0U ? 1 : 0) +
        ((hsd & 7U) != 0U ? 1 : 0) + (((hsd >> 24U) & 7U) != 0U ? 1 : 0) +
        swar::popcnt32(swar::pack7_step3((hzd | (hzd >> 1U) | (hzd >> 2U)) & 0x00049249U));
    if (a.enable_special_abortive != 0U && okinds >= 9) {
        m2 |= 1U << static_cast<u32>(kActionKyuushu - 64);
    }
    if (can_tenhou) {
        m2 |= 1U << static_cast<u32>(kActionTsumo - 64);
    }
    if (cm.score[dealer_u] >= kRiichiBetScore &&
        !swar::fast_prove_not_riichi(a.tables, hmd, hpd, hsd, hzd)) {
        bool can_riichi = false;
#pragma unroll 1
        for (int f = 0; f < kTileTypes; ++f) {
            if (swar_face_cnt(hmd, hpd, hsd, hzd, f) > 0) {
                u32 tm = hmd;
                u32 tp = hpd;
                u32 ts = hsd;
                u32 tz = hzd;
                imag_sub_type34_regs(tm, tp, ts, tz, f);
                if (imag_win_mask_13(a.tables, tm, tp, ts, tz) != 0ULL) {
                    can_riichi = true;
                    break;
                }
            }
        }
        if (can_riichi) {
            m2 |= 1U << static_cast<u32>(kActionRiichi - 64);
        }
    }

    // 5) Commit opening state into fast::DeviceBatch (mirrors fast_reset::commit_fresh_round).
#pragma unroll
    for (int p = 0; p < kPlayers; ++p) {
        const bool is_dealer = static_cast<u32>(p) == dealer_u;
        a.batch.hot[hidx(fast::kHandM0 + p)] = is_dealer ? hmd : sh.h[4 * p + 0][tid];
        a.batch.hot[hidx(fast::kHandP0 + p)] = is_dealer ? hpd : sh.h[4 * p + 1][tid];
        a.batch.hot[hidx(fast::kHandS0 + p)] = is_dealer ? hsd : sh.h[4 * p + 2][tid];
        a.batch.hot[hidx(fast::kHandZ0 + p)] = is_dealer ? hzd : sh.h[4 * p + 3][tid];
    }
    u32* const pm = a.batch.pmask + fast::aosoa_idx(lane, 12, 0);
#pragma unroll 1
    for (int f = 0; f < 12; ++f) {
        pm[static_cast<u32>(f) << 5U] = 0U;
    }
    u32* const pm_dealer =
        a.batch.pmask + fast::aosoa_idx(lane, 12, static_cast<int>(dealer_u) * 3);
    pm_dealer[0] = m0;
    pm_dealer[32] = m1;
    pm_dealer[64] = m2;
    u16* const mel = a.batch.melds + fast::aosoa_idx(lane, 16, 0);
#pragma unroll 1
    for (int f = 0; f < 16; ++f) {
        mel[static_cast<u32>(f) << 5U] = kEmptyMeld;
    }

    a.batch.hot[hidx(fast::kEnvMask0)] = m0;
    a.batch.hot[hidx(fast::kEnvMask1)] = m1;
    a.batch.hot[hidx(fast::kEnvMask2)] = m2;
    a.batch.hot[hidx(fast::kFlags0)] = 0x0F000000U;
    a.batch.hot[hidx(fast::kFlags1)] =
        0xFU | (dealer_u << 8U) | (dealer_u << 10U) | (static_cast<u32>(new_tile + 1) << 15U);
    a.batch.hot[hidx(fast::kRoundPack)] =
        static_cast<u32>(kFirstDrawIndex - 1) | (static_cast<u32>(kDeadWallTiles) << 8U);
    a.batch.hot[hidx(fast::kDiscAndMeta)] = score_ge_10 << 20U;
    const u32 hi_cw = (static_cast<u32>(cw0 >> 32U) & 3U) |
        ((static_cast<u32>(cw1 >> 32U) & 3U) << 2U) | ((static_cast<u32>(cw2 >> 32U) & 3U) << 4U) |
        ((static_cast<u32>(cw3 >> 32U) & 3U) << 6U);
    a.batch.hot[hidx(fast::kHiMasksAndYaku)] = hi_cw | 0xFFFF0000U;
    a.batch.hot[hidx(fast::kClaimLo)] = 0U;
    a.batch.hot[hidx(fast::kClaimHi)] = 0U;
    a.batch.hot[hidx(fast::kFirstRiver)] = 0xFFFFFFFFU;
#pragma unroll
    for (int p = 0; p < kPlayers; ++p) {
        a.batch.hot[hidx(fast::kRiverMaskLo0 + p)] = 0U;
        const u64 cw = (p == 0) ? cw0 : ((p == 1) ? cw1 : ((p == 2) ? cw2 : cw3));
        a.batch.hot[hidx(fast::kCanWinLo0 + p)] = static_cast<u32>(cw);
    }
    a.batch.hot[hidx(fast::kColdAction)] = tenpai_new << 16U;

    u8* const lane_deck = a.batch.deck + static_cast<std::size_t>(lane) * fast::kDeckStride;
    const u8 ps_flag = lane_deck[kDeckPerSeatFlagOff];
    if (ps_flag != 0U) {
        sh.deck[kFirstDrawIndex][tid] = kDrawnDeckSentinel;
    }
    imag_flush_deck_lane(sh.deck, a.batch.deck, lane, tid);
    if (ps_flag != 0U) {
        lane_deck[kDeckSeatCntOff + 0] = 0U;
        lane_deck[kDeckSeatCntOff + 1] = 0U;
        lane_deck[kDeckSeatCntOff + 2] = 0U;
        lane_deck[kDeckSeatCntOff + 3] = 0U;
        lane_deck[kDeckSeatCntOff + static_cast<int>(dealer_u)] = 1U;
        lane_deck[kDeckPerSeatFlagOff] = 1U;
    }

    // 6) Update ONLY wall-derived ColdMeta fields (dora/ura/yaku); keep match state untouched!
#pragma unroll
    for (int i = 0; i < kMaxDoraIndicators; ++i) {
        cm.dora_indicators[i] = static_cast<i8>(-1);
        cm.ura_dora_indicators[i] = static_cast<i8>(-1);
    }
    cm.dora_indicators[0] = static_cast<i8>(sh.deck[kFirstDoraIndicatorIndex][tid]);
    cm.ura_dora_indicators[0] = (a.enable_ura_dora != 0U)
        ? static_cast<i8>(sh.deck[kFirstDoraIndicatorIndex - 1][tid])
        : static_cast<i8>(-1);
#pragma unroll
    for (int p = 0; p < kPlayers; ++p) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            cm.has_yaku[p][c] = 0U;
            cm.fan[p][c] = 0;
            cm.fu[p][c] = 0;
        }
    }
    if (can_tenhou) {
        // fu == 0 encodes the yakuman multiplier; tsumo() adds +1 for pure_first_turn.
        cm.has_yaku[dealer_u][0] = 1U;
        cm.fan[dealer_u][0] = 0;
        cm.fu[dealer_u][0] = 0;
    }
}

}  // namespace
}  // namespace mahcu::aivat_detail

namespace mahcu {

void imag_deal_reshuffle_async(
    CudaBatch& imag_batch,
    const ImagDealReshuffleDesc& desc,
    void* cuda_stream
) {
    if (desc.count <= 0) {
        return;
    }
    fast::DeviceBatch fb{};
    Tables tables{};
    imag_batch.get_fast_device_handles(&fb, &tables);
    const int n = (desc.count < fb.games) ? desc.count : fb.games;
    const unsigned int blocks =
        (static_cast<unsigned int>(n) + aivat_detail::kImagBlockThreads - 1U) /
        aivat_detail::kImagBlockThreads;
    if (blocks == 0U) {
        return;
    }
    auto stream = static_cast<cudaStream_t>(cuda_stream);
    aivat_detail::
        imag_deal_reshuffle_kernel<<<blocks, aivat_detail::kImagBlockThreads, 0U, stream>>>({
            fb,
            tables,
            n,
            desc.rng_seed,
            desc.rng_step,
            desc.draw_idx_m,
            desc.enable_ura_dora ? static_cast<u8>(1U) : static_cast<u8>(0U),
            desc.enable_special_abortive ? static_cast<u8>(1U) : static_cast<u8>(0U),
            desc.antithetic ? static_cast<u8>(1U) : static_cast<u8>(0U),
        });
    check_aivat_launch("imag_deal_reshuffle_kernel");
    imag_batch.mark_fast_dirty();
}

}  // namespace mahcu
