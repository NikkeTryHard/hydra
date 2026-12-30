// Zero-spill v7.1 privileged feature and B1/B2 belief extractor kernel.
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "../fast_state.hpp"
#include "../game_view.hpp"
#include "core_types_detail.cuh"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/token_wire_v71.hpp"

namespace mahcu::cuda_detail {
namespace {

// Zero-spill warp-cooperative 160-float privileged + B1/B2a/B2b extractor.
struct alignas(16) PrivWarpScratch {
    u32 hw[fast::kHotWords];
    u32 pub_cnt[kTileTypes];
    u32 dora_mult[kTileTypes];
    u32 ura_mult[kTileTypes];
    u32 meld_ura[kPlayers];
    u32 pub_red_mask;
    u8 hand[kPlayers][kTileTypes];
    u8 hand_red[kPlayers];
    u64 cw[kPlayers];
    int actor;
    int ura_cnt;
    int last_player;
    u8 kan_declared;
    u8 pad[3];
};

template <bool kFromFast>
__global__ __launch_bounds__(kCoreBlockThreads, 4) void extract_v71_priv_and_belief_kernel(
    fast::DeviceBatch batch,
    const State* MAHCU_RESTRICT states,
    Tables tables,
    PrivBeliefV71Views views,
    int games
) {
    using namespace v71_detail;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int game = static_cast<int>(blockIdx.x) * kCoreWarpsPerBlock + warp;
    if (game >= games) {
        return;
    }
    __shared__ alignas(16) unsigned char raw_smem[kCoreWarpsPerBlock * sizeof(PrivWarpScratch)];
    auto& ws = *reinterpret_cast<PrivWarpScratch*>(
        raw_smem + static_cast<std::size_t>(warp) * sizeof(PrivWarpScratch)
    );
    for (int f = lane; f < kTileTypes; f += 32) {
        ws.pub_cnt[f] = 0U;
        ws.dora_mult[f] = 0U;
        ws.ura_mult[f] = 0U;
    }
    if (lane < kPlayers) {
        ws.meld_ura[lane] = 0U;
    }
    if (lane == 0) {
        ws.pub_red_mask = 0U;
        ws.ura_cnt = 0;
    }
    __syncwarp();

    if constexpr (kFromFast) {
        const u32 base = fast::aosoa_idx(game, fast::kHotWords, 0);
        ws.hw[lane] = batch.hot[base + (static_cast<u32>(lane) << 5U)];
        if (lane < fast::kHotWords - 32) {
            ws.hw[32 + lane] = batch.hot[base + (static_cast<u32>(32 + lane) << 5U)];
        }
        __syncwarp();
        const u32 dmeta = ws.hw[fast::kDiscAndMeta];
        const u32 hi = ws.hw[fast::kHiMasksAndYaku];
        if (lane == 0) {
            const u32 f1 = ws.hw[fast::kFlags1];
            ws.actor = static_cast<int>((f1 >> 8U) & 3U);
            ws.last_player = static_cast<int>((f1 >> 12U) & 7U) - 1;
            ws.kan_declared = static_cast<u8>((f1 >> 28U) & 1U);
        }
        if (lane < kPlayers) {
            const u32 hz = ws.hw[fast::kHandZ0 + lane];
            ws.hand_red[lane] = static_cast<u8>(__popc((hz >> 21U) & 7U));
            ws.cw[lane] = static_cast<u64>(ws.hw[fast::kCanWinLo0 + lane]) |
                (static_cast<u64>((hi >> static_cast<u32>(lane * 2)) & 3U) << 32U);
        }
        for (int i = lane; i < kPlayers * kTileTypes; i += 32) {
            const int p = i / kTileTypes;
            const int f = i - p * kTileTypes;
            const int g = f >= 27 ? 3 : f / 9;
            ws.hand[p][f] =
                static_cast<u8>((ws.hw[g * 4 + p] >> static_cast<u32>((f - g * 9) * 3)) & 7U);
        }
        if (lane < kMaxDoraIndicators) {
            const int ind = static_cast<int>(batch.cold[game].dora_indicators[lane]);
            if (ind >= 0) {
                const int f = to_tile_type(ind);
                atomicAdd(&ws.pub_cnt[f], 1U);
                atomicAdd(&ws.dora_mult[dora_of_indicator(f)], 1U);
                if (is_red_tile(ind)) {
                    atomicOr(&ws.pub_red_mask, 1U << static_cast<u32>(f / 9));
                }
            }
            const int ura = static_cast<int>(batch.cold[game].ura_dora_indicators[lane]);
            if (ura >= 0) {
                atomicAdd(&ws.ura_cnt, 1);
                atomicAdd(&ws.ura_mult[dora_of_indicator(to_tile_type(ura))], 1U);
            }
        }
        for (int i = lane; i < kPlayers * kMaxRiverTiles; i += 32) {
            const int p = i / kMaxRiverTiles;
            const int s = i - p * kMaxRiverTiles;
            if (s < static_cast<int>((dmeta >> static_cast<u32>(p * 5)) & 0x1FU)) {
                const u16 e = batch.river[fast::aosoa_idx(game, kPlayers * kMaxRiverTiles, i)];
                if (e != kEmptyRiver && (e & kRiverGrayBit) == 0U) {
                    const int t = static_cast<int>(e & kRiverTileMask);
                    const int f = to_tile_type(t);
                    atomicAdd(&ws.pub_cnt[f], 1U);
                    if (is_red_tile(t)) {
                        atomicOr(&ws.pub_red_mask, 1U << static_cast<u32>(f / 9));
                    }
                }
            }
        }
        __syncwarp();
        if (lane < kPlayers * kMaxMelds) {
            const u16 w = batch.melds[fast::aosoa_idx(game, kPlayers * kMaxMelds, lane)];
            if (w != kEmptyMeld) {
                const int p = lane >> 2;
                const int tgt = meld_target_type(w);
                if (meld_is_chi(w)) {
                    const int lo = clamp_int(tgt - chi_index(meld_action(w)), 0, 31);
                    atomicAdd(&ws.pub_cnt[lo], 1U);
                    atomicAdd(&ws.pub_cnt[lo + 1], 1U);
                    atomicAdd(&ws.pub_cnt[lo + 2], 1U);
                    atomicAdd(
                        &ws.meld_ura[p],
                        ws.ura_mult[lo] + ws.ura_mult[lo + 1] + ws.ura_mult[lo + 2]
                    );
                } else {
                    const u32 c = meld_is_kan(w) ? 4U : 3U;
                    atomicAdd(&ws.pub_cnt[tgt], c);
                    atomicAdd(&ws.meld_ura[p], c * ws.ura_mult[tgt]);
                }
                if (meld_contains_red(w) && tgt < 27) {
                    atomicOr(&ws.pub_red_mask, 1U << static_cast<u32>(tgt / 9));
                }
            }
        }
    } else {
        const State& st = states[game];
        if (lane == 0) {
            ws.actor = static_cast<int>(st.current_player);
            ws.last_player = static_cast<int>(st.round.last_player);
            ws.kan_declared = st.round.kan_declared != 0 ? 1U : 0U;
        }
        if (lane < kPlayers) {
            ws.hand_red[lane] = static_cast<u8>(
                st.players.hand_with_red[lane][34] + st.players.hand_with_red[lane][35] +
                st.players.hand_with_red[lane][36]
            );
            u64 cm = 0ULL;
            for (int f = 0; f < kTileTypes; ++f) {
                if (st.players.can_win[lane][f]) {
                    cm |= 1ULL << static_cast<u32>(f);
                }
            }
            ws.cw[lane] = cm;
        }
        for (int i = lane; i < kPlayers * kTileTypes; i += 32) {
            ws.hand[i / kTileTypes][i % kTileTypes] =
                static_cast<u8>(st.players.hand[i / kTileTypes][i % kTileTypes]);
        }
        if (lane < kMaxDoraIndicators) {
            const int ind = static_cast<int>(st.round.dora_indicators[lane]);
            if (ind >= 0) {
                const int f = to_tile_type(ind);
                atomicAdd(&ws.pub_cnt[f], 1U);
                atomicAdd(&ws.dora_mult[dora_of_indicator(f)], 1U);
                if (is_red_tile(ind)) {
                    atomicOr(&ws.pub_red_mask, 1U << static_cast<u32>(f / 9));
                }
            }
            const int ura = static_cast<int>(st.round.ura_dora_indicators[lane]);
            if (ura >= 0) {
                atomicAdd(&ws.ura_cnt, 1);
                atomicAdd(&ws.ura_mult[dora_of_indicator(to_tile_type(ura))], 1U);
            }
        }
        for (int i = lane; i < kPlayers * kMaxRiverTiles; i += 32) {
            const int p = i / kMaxRiverTiles;
            const int s = i - p * kMaxRiverTiles;
            if (s < static_cast<int>(st.players.discard_counts[p])) {
                const u16 e = st.players.river[p][s];
                if (e != kEmptyRiver && (e & kRiverGrayBit) == 0U) {
                    const int t = static_cast<int>(e & kRiverTileMask);
                    const int f = to_tile_type(t);
                    atomicAdd(&ws.pub_cnt[f], 1U);
                    if (is_red_tile(t)) {
                        atomicOr(&ws.pub_red_mask, 1U << static_cast<u32>(f / 9));
                    }
                }
            }
        }
        __syncwarp();
        if (lane < kPlayers * kMaxMelds) {
            const u16 w = st.players.melds[lane >> 2][lane & 3];
            if (w != kEmptyMeld) {
                const int p = lane >> 2;
                const int tgt = meld_target_type(w);
                if (meld_is_chi(w)) {
                    const int lo = clamp_int(tgt - chi_index(meld_action(w)), 0, 31);
                    atomicAdd(&ws.pub_cnt[lo], 1U);
                    atomicAdd(&ws.pub_cnt[lo + 1], 1U);
                    atomicAdd(&ws.pub_cnt[lo + 2], 1U);
                    atomicAdd(
                        &ws.meld_ura[p],
                        ws.ura_mult[lo] + ws.ura_mult[lo + 1] + ws.ura_mult[lo + 2]
                    );
                } else {
                    const u32 c = meld_is_kan(w) ? 4U : 3U;
                    atomicAdd(&ws.pub_cnt[tgt], c);
                    atomicAdd(&ws.meld_ura[p], c * ws.ura_mult[tgt]);
                }
                if (meld_contains_red(w) && tgt < 27) {
                    atomicOr(&ws.pub_red_mask, 1U << static_cast<u32>(tgt / 9));
                }
            }
        }
    }
    __syncwarp();

    // Refresh kan declarer's waits during Chankan (`kan_declared != 0`): at least 1 meld exists.
    if (lane == 0 && ws.kan_declared != 0U && ws.last_player >= 0 && ws.last_player < kPlayers &&
        ws.last_player != ws.actor) {
        const int lp = ws.last_player;
        if constexpr (kFromFast) {
            ws.cw[lp] = fast::fast_can_win_mask(
                tables,
                ws.hw[0 * 4 + lp],
                ws.hw[1 * 4 + lp],
                ws.hw[2 * 4 + lp],
                ws.hw[3 * 4 + lp]
            );
        } else {
            u32 hm = 0U, hp = 0U, hs = 0U, hz = 0U;
            u32 sm = 0U, sp = 0U, ss = 0U;
            for (int r = 0; r < 9; ++r) {
                const u32 cm = static_cast<u32>(ws.hand[lp][r]);
                const u32 cp = static_cast<u32>(ws.hand[lp][9 + r]);
                const u32 cs = static_cast<u32>(ws.hand[lp][18 + r]);
                hm |= cm << static_cast<u32>(r * 3);
                hp |= cp << static_cast<u32>(r * 3);
                hs |= cs << static_cast<u32>(r * 3);
                sm += cm;
                sp += cp;
                ss += cs;
            }
            for (int h = 0; h < 7; ++h) {
                hz |= static_cast<u32>(ws.hand[lp][27 + h]) << static_cast<u32>(h * 3);
            }
            ws.cw[lp] = fast::fast_can_win_mask(
                tables,
                hm | (sm << 27U),
                hp | (sp << 27U),
                hs | (ss << 27U),
                hz
            );
        }
    }
    __syncwarp();

    const int actor = ws.actor;
    if (views.b1_owner_u8 != nullptr) {
        u8* dst = views.b1_owner_u8 + static_cast<std::size_t>(game) * kTileTypes;
        for (int f = lane; f < kTileTypes; f += 32) {
            const int seen = clamp_int(
                static_cast<int>(ws.hand[actor][f]) + static_cast<int>(ws.pub_cnt[f]),
                0,
                4
            );
            if (seen >= 4) {
                dst[f] = 255U;
            } else {
                const int c1 = static_cast<int>(ws.hand[(actor + 1) & 3][f]);
                const int c2 = static_cast<int>(ws.hand[(actor + 2) & 3][f]);
                const int c3 = static_cast<int>(ws.hand[(actor + 3) & 3][f]);
                if (c1 == 0 && c2 == 0 && c3 == 0) {
                    dst[f] = 0U;
                } else {
                    u8 best = 1U;
                    int bc = c1;
                    if (c2 > bc) {
                        best = 2U;
                        bc = c2;
                    }
                    if (c3 > bc) {
                        best = 3U;
                    }
                    dst[f] = best;
                }
            }
        }
    }
    if (lane < 3) {
        const int opp = (actor + 1 + lane) & 3;
        const u64 wm = ws.cw[opp];
        if (views.b2a_tenpai_u8 != nullptr) {
            views.b2a_tenpai_u8
                [static_cast<std::size_t>(game) * 3U + static_cast<std::size_t>(lane)] =
                wm != 0ULL ? 1U : 0U;
        }
        if (views.b2b_waits_u64 != nullptr) {
            views.b2b_waits_u64
                [static_cast<std::size_t>(game) * 3U + static_cast<std::size_t>(lane)] = wm;
        }
    }
    if (views.priv_f32 != nullptr) {
        float* dst = views.priv_f32 + static_cast<std::size_t>(game) * kPrivFeatDimV71;
        for (int f = lane; f < kTileTypes; f += 32) {
            const int c0 = static_cast<int>(ws.hand[actor][f]);
            const int c1 = static_cast<int>(ws.hand[(actor + 1) & 3][f]);
            const int c2 = static_cast<int>(ws.hand[(actor + 2) & 3][f]);
            const int c3 = static_cast<int>(ws.hand[(actor + 3) & 3][f]);
            dst[0 * kTileTypes + f] = static_cast<float>(c1) * 0.25F;
            dst[1 * kTileTypes + f] = static_cast<float>(c2) * 0.25F;
            dst[2 * kTileTypes + f] = static_cast<float>(c3) * 0.25F;
            const int rem =
                clamp_int(4 - (c0 + c1 + c2 + c3) - static_cast<int>(ws.pub_cnt[f]), 0, 4);
            dst[102 + f] = static_cast<float>(rem) * 0.25F;
        }
        if (lane < kPlayers) {
            const int seat = (actor + lane) & 3;
            int uh = static_cast<int>(ws.meld_ura[seat]);
            for (int f = 0; f < kTileTypes; ++f) {
                uh += static_cast<int>(ws.hand[seat][f]) * static_cast<int>(ws.ura_mult[f]);
            }
            dst[136 + lane] = fmin_f32(2.0F, static_cast<float>(uh) * 0.125F);
        }
        if (lane == 0) {
            dst[140] = fdiv_exact(static_cast<float>(ws.ura_cnt), 5.0F);
            const int all_hr = static_cast<int>(ws.hand_red[0]) + static_cast<int>(ws.hand_red[1]) +
                static_cast<int>(ws.hand_red[2]) + static_cast<int>(ws.hand_red[3]);
            const int wred = clamp_int(3 - all_hr - __popc(ws.pub_red_mask & 7U), 0, 3);
            dst[159] = fdiv_exact(static_cast<float>(wred), 3.0F);
        }
        if (lane >= 1 && lane <= 3) {
            const int opp = (actor + lane) & 3;
            const int base = 141 + (lane - 1) * 6;
            int odora = 0;
            int lw = 0;
            int di = 0;
            const u64 wm = ws.cw[opp];
            for (int f = 0; f < kTileTypes; ++f) {
                odora += static_cast<int>(ws.hand[opp][f]) * static_cast<int>(ws.dora_mult[f]);
                if (((wm >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                    const int seen = clamp_int(
                        static_cast<int>(ws.hand[actor][f]) + static_cast<int>(ws.pub_cnt[f]),
                        0,
                        4
                    );
                    lw += 4 - seen;
                    di += static_cast<int>(ws.hand[actor][f]);
                }
            }
            bool fur = false;
            if constexpr (kFromFast) {
                const u32 f0 = ws.hw[fast::kFlags0];
                fur = (((f0 >> static_cast<u32>(16 + opp)) | (f0 >> static_cast<u32>(20 + opp))) &
                       1U) != 0U;
            } else {
                fur = is_furiten(states[game].players, opp);
            }
            dst[base + 0] = fdiv_exact(static_cast<float>(ws.hand_red[opp]), 3.0F);
            dst[base + 1] = fmin_f32(2.0F, static_cast<float>(odora) * 0.125F);
            dst[base + 2] = wm != 0ULL ? 1.0F : 0.0F;
            dst[base + 3] = fmin_f32(1.5F, static_cast<float>(lw) * (1.0F / 16.0F));
            dst[base + 4] = fur ? 1.0F : 0.0F;
            dst[base + 5] = fdiv_exact(static_cast<float>(di), 14.0F);
        }
    }
}

}  // namespace

void launch_extract_v71_priv_and_belief_fast(
    const fast::DeviceBatch& batch,
    Tables tables,
    const PrivBeliefV71Views& views,
    void* stream
) {
    const unsigned int blocks = (static_cast<unsigned int>(batch.games) +
                                 static_cast<unsigned int>(kCoreWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kCoreWarpsPerBlock);
    if (blocks == 0U) {
        return;
    }
    extract_v71_priv_and_belief_kernel<true>
        <<<blocks, kCoreBlockThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            batch,
            nullptr,
            tables,
            views,
            batch.games
        );
}

void launch_extract_v71_priv_and_belief_state(
    const State* states,
    int games,
    Tables tables,
    const PrivBeliefV71Views& views,
    void* stream
) {
    const unsigned int blocks =
        (static_cast<unsigned int>(games) + static_cast<unsigned int>(kCoreWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kCoreWarpsPerBlock);
    if (blocks == 0U) {
        return;
    }
    extract_v71_priv_and_belief_kernel<false>
        <<<blocks, kCoreBlockThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            fast::DeviceBatch{},
            states,
            tables,
            views,
            games
        );
}

}  // namespace mahcu::cuda_detail
