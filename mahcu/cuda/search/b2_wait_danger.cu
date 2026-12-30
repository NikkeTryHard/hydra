// Phase-2B wait-mask and danger-mask extraction kernels and launchers.
#include <cuda_runtime.h>

#include <cstdint>

#include "../detail/swar_helpers.cuh"
#include "../fast_state.hpp"
#include "../search_primitives_launch.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/search_primitives.hpp"
#include "primitives_detail.cuh"

namespace mahcu::cuda_detail {
namespace {

// Dedicated 5,248 B SMEM record for extract_v72_b2_wait_danger_kernel
// (4.1x smaller than DealInShared; avoids allocating unused deal-in point tables).
struct alignas(16) B2WaitDangerShared {
    i8 dora0[kSearchBlock][kTileTypes];
    i8 hand37[kSearchBlock][kHand37Stride];
    u16 melds[kSearchBlock][kMaxMelds];
};

struct B2WaitDangerArgs {
    int games = 0;
    bool use_red_fives = true;
    bool enable_ura_dora = true;
    bool enable_single_double_yakuman = false;
    u64* wait_u64_out = nullptr;  // optional [games, 3]
    u64* danger_u64_out = nullptr;  // optional [games, 3]
};

// Zero-spill kernel separating structural opponent tenpai waits (`b2_wait_u64`,
// including furiten/yakuless waits needed for exhaustive-draw tenpai/noten) from
// true legal Ron danger (`b2_danger_u64`: !furiten && has legal Ron yaku).
__global__ void __launch_bounds__(
    kSearchBlock,
    4
) extract_v72_b2_wait_danger_kernel(fast::DeviceBatch batch, Tables tables, B2WaitDangerArgs args) {
    const int tid = static_cast<int>(threadIdx.x);
    const int g = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (g >= args.games || g >= batch.games) {
        return;
    }

    __shared__ B2WaitDangerShared sh;

    const u32 f0 = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags0)];
    const u32 f1 = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags1)];
    const u32 rp = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kRoundPack)];
    const u32 hi_word = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHiMasksAndYaku)];
    const fast::ColdMeta& cm = batch.cold[g];
    const int hero = static_cast<int>((f1 >> 8U) & 3U);
    const bool kan_decl = ((f1 >> 28U) & 1U) != 0U;
    const int last_p = static_cast<int>((f1 >> 12U) & 7U) - 1;
    const int prev_wind = static_cast<int>(cm.round) / 4;
    const int nd = static_cast<int>(static_cast<i8>(rp & 0xFFU));
    const int ld = static_cast<int>(static_cast<i8>((rp >> 8U) & 0xFFU));
    const bool is_haitei = (nd < ld);

    i8* const dora0 = sh.dora0[tid];
#pragma unroll
    for (int t = 0; t < kTileTypes; ++t) {
        dora0[t] = 0;
    }
#pragma unroll
    for (int i = 0; i < kMaxDoraIndicators; ++i) {
        const int ind = static_cast<int>(cm.dora_indicators[i]);
        if (ind >= 0) {
            dora0[dora_of_indicator(to_tile_type(ind))] += 1;
        }
    }

#pragma unroll 1
    for (int rel = 1; rel <= 3; ++rel) {
        const int opp = (hero + rel) & 3;
        u64 cw = 0ULL;
        if (kan_decl && opp == last_p) {
            const u32 chm = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandM0 + opp)];
            const u32 chp = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandP0 + opp)];
            const u32 chs = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandS0 + opp)];
            const u32 chz = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + opp)];
            cw = swar::fast_can_win_mask(tables, chm, chp, chs, chz);
            if (((chz >> 24U) & 7U) == 0U) {
                cw |= kokushi_wait_mask_swar(chm, chp, chs, chz);
            }
        } else {
            const u32 cw_lo =
                batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kCanWinLo0 + opp)];
            const u32 cw_hi = (hi_word >> static_cast<u32>(opp * 2)) & 3U;
            cw = static_cast<u64>(cw_lo) | (static_cast<u64>(cw_hi) << 32U);
        }
        const std::size_t out_idx =
            static_cast<std::size_t>(g) * 3U + static_cast<std::size_t>(rel - 1);
        if (args.wait_u64_out != nullptr) {
            args.wait_u64_out[out_idx] = cw;
        }
        if (args.danger_u64_out == nullptr) {
            continue;
        }
        const bool furiten =
            (((f0 >> static_cast<u32>(16 + opp)) | (f0 >> static_cast<u32>(20 + opp))) & 1U) != 0U;
        if (furiten || cw == 0ULL) {
            args.danger_u64_out[out_idx] = 0ULL;
            continue;
        }
        const bool rii = ((f0 >> static_cast<u32>(opp)) & 1U) != 0U;
        if (rii || is_haitei) {
            // Riichi and Houtei guarantee a legal Ron yaku on every structural wait bit.
            args.danger_u64_out[out_idx] = cw;
            continue;
        }
        const u32 hm = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandM0 + opp)];
        const u32 hp = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandP0 + opp)];
        const u32 hs = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandS0 + opp)];
        const u32 hz = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + opp)];
        const int n_meld = static_cast<int>((hz >> 24U) & 7U);
        const int opp_wind = static_cast<int>(cm.seat_wind[opp]);
        i8* const h37 = sh.hand37[tid];
        expand_hand37_local(h37, hm, hp, hs, hz);
        u16* const melds = sh.melds[tid];
#pragma unroll
        for (int m = 0; m < kMaxMelds; ++m) {
            melds[m] = batch.melds[fast::aosoa_idx(g, 16, opp * kMaxMelds + m)];
        }
        u64 danger_mask = 0ULL;
        u64 rest = cw;
        while (rest != 0ULL) {
            const int t = __ffsll(static_cast<long long>(rest)) - 1;
            rest &= rest - 1ULL;
            if (t < 0 || t >= kTileTypes) {
                continue;
            }
            const YakuValue yv = yaku_evaluate(
                tables,
                h37,
                melds,
                n_meld,
                t,
                false,
                /*is_ron=*/true,
                prev_wind,
                opp_wind,
                dora0,
                args.use_red_fives,
                nullptr,
                args.enable_single_double_yakuman
            );
            if (yv.has_yaku) {
                danger_mask |= (1ULL << static_cast<u32>(t));
            }
        }
        args.danger_u64_out[out_idx] = danger_mask;
    }
}

__global__ void __launch_bounds__(kSearchBlock, 4) extract_v72_b2_wait_danger_state_kernel(
    const State* states,
    Tables tables,
    B2WaitDangerArgs args
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int g = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (g >= args.games) {
        return;
    }

    __shared__ B2WaitDangerShared sh;
    const State& st = states[g];
    const int hero = static_cast<int>(st.current_player) & 3;
    const int prev_wind = static_cast<int>(st.round.round) / 4;
    const bool is_haitei = (st.round.next_deck_ix < st.round.last_deck_ix);
    const bool kan_decl = st.round.kan_declared;
    const int last_p = static_cast<int>(st.round.last_player);

    i8* const dora0 = sh.dora0[tid];
#pragma unroll
    for (int t = 0; t < kTileTypes; ++t) {
        dora0[t] = 0;
    }
#pragma unroll
    for (int i = 0; i < kMaxDoraIndicators; ++i) {
        const int ind = static_cast<int>(st.round.dora_indicators[i]);
        if (ind >= 0) {
            dora0[dora_of_indicator(to_tile_type(ind))] += 1;
        }
    }

#pragma unroll 1
    for (int rel = 1; rel <= 3; ++rel) {
        const int opp = (hero + rel) & 3;
        u64 cw = 0ULL;
        if (kan_decl && opp == last_p) {
            u32 chm = 0U;
            u32 chp = 0U;
            u32 chs = 0U;
            u32 chz = 0U;
            u32 sm = 0U;
            u32 sp = 0U;
            u32 ss = 0U;
            for (int r = 0; r < 9; ++r) {
                const u32 cm_v = static_cast<u32>(st.players.hand[opp][r]);
                const u32 cp_v = static_cast<u32>(st.players.hand[opp][9 + r]);
                const u32 cs_v = static_cast<u32>(st.players.hand[opp][18 + r]);
                chm |= cm_v << static_cast<u32>(r * 3);
                chp |= cp_v << static_cast<u32>(r * 3);
                chs |= cs_v << static_cast<u32>(r * 3);
                sm += cm_v;
                sp += cp_v;
                ss += cs_v;
            }
            for (int h = 0; h < 7; ++h) {
                chz |= static_cast<u32>(st.players.hand[opp][27 + h]) << static_cast<u32>(h * 3);
            }
            chm |= sm << 27U;
            chp |= sp << 27U;
            chs |= ss << 27U;
            cw = swar::fast_can_win_mask(tables, chm, chp, chs, chz);
            if (st.players.meld_counts[opp] == 0) {
                cw |= kokushi_wait_mask_swar(chm, chp, chs, chz);
            }
        } else {
            for (int t = 0; t < kTileTypes; ++t) {
                if (st.players.can_win[opp][t]) {
                    cw |= 1ULL << static_cast<u32>(t);
                }
            }
        }
        const std::size_t out_idx =
            static_cast<std::size_t>(g) * 3U + static_cast<std::size_t>(rel - 1);
        if (args.wait_u64_out != nullptr) {
            args.wait_u64_out[out_idx] = cw;
        }
        if (args.danger_u64_out == nullptr) {
            continue;
        }
        const bool furiten = is_furiten(st.players, opp);
        if (furiten || cw == 0ULL) {
            args.danger_u64_out[out_idx] = 0ULL;
            continue;
        }
        if (st.players.riichi[opp] || is_haitei) {
            args.danger_u64_out[out_idx] = cw;
            continue;
        }
        const int n_meld = static_cast<int>(st.players.meld_counts[opp]);
        const int opp_wind = static_cast<int>(st.round.seat_wind[opp]);
        i8* const h37 = sh.hand37[tid];
        for (int f = 0; f < kTileTypesWithRed; ++f) {
            h37[f] = st.players.hand_with_red[opp][f];
        }
        u16* const melds = sh.melds[tid];
#pragma unroll
        for (int m = 0; m < kMaxMelds; ++m) {
            melds[m] = st.players.melds[opp][m];
        }
        u64 danger_mask = 0ULL;
        u64 rest = cw;
        while (rest != 0ULL) {
            const int t = __ffsll(static_cast<long long>(rest)) - 1;
            rest &= rest - 1ULL;
            if (t < 0 || t >= kTileTypes) {
                continue;
            }
            const YakuValue yv = yaku_evaluate(
                tables,
                h37,
                melds,
                n_meld,
                t,
                false,
                /*is_ron=*/true,
                prev_wind,
                opp_wind,
                dora0,
                args.use_red_fives,
                nullptr,
                args.enable_single_double_yakuman
            );
            if (yv.has_yaku) {
                danger_mask |= (1ULL << static_cast<u32>(t));
            }
        }
        args.danger_u64_out[out_idx] = danger_mask;
    }
}

}  // namespace

void launch_extract_v72_b2_wait_danger_state(
    const State* states,
    int games,
    const Tables& tables,
    const RuleConfig& rules,
    u64* d_wait_u64,
    u64* d_danger_u64,
    cudaStream_t stream
) {
    if (games <= 0 || states == nullptr || (d_wait_u64 == nullptr && d_danger_u64 == nullptr)) {
        return;
    }
    const unsigned int blocks =
        static_cast<unsigned int>((games + kSearchBlock - 1) / kSearchBlock);
    const B2WaitDangerArgs args{
        games,
        rules.use_red_fives,
        rules.enable_ura_dora,
        rules.enable_single_double_yakuman,
        d_wait_u64,
        d_danger_u64
    };
    extract_v72_b2_wait_danger_state_kernel<<<
        blocks,
        static_cast<unsigned int>(kSearchBlock),
        0U,
        stream>>>(states, tables, args);
}

void launch_extract_v72_b2_wait_danger(
    const fast::DeviceBatch& batch,
    const Tables& tables,
    const RuleConfig& rules,
    u64* d_wait_u64,
    u64* d_danger_u64,
    cudaStream_t stream
) {
    if (batch.games <= 0 || (d_wait_u64 == nullptr && d_danger_u64 == nullptr)) {
        return;
    }
    const unsigned int blocks =
        static_cast<unsigned int>((batch.games + kSearchBlock - 1) / kSearchBlock);
    const B2WaitDangerArgs args{
        batch.games,
        rules.use_red_fives,
        rules.enable_ura_dora,
        rules.enable_single_double_yakuman,
        d_wait_u64,
        d_danger_u64
    };
    extract_v72_b2_wait_danger_kernel<<<
        blocks,
        static_cast<unsigned int>(kSearchBlock),
        0U,
        stream>>>(batch, tables, args);
}

}  // namespace mahcu::cuda_detail
