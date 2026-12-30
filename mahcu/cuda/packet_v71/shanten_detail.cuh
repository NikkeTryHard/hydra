// Shared state/scratch layout and loaders for the v7.1 shanten kernel.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "../detail/shanten_dp32.cuh"
#include "../fast_state.hpp"
#include "mahcu/common.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/river.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/token_wire_v71.hpp"

namespace mahcu::cuda_detail {

constexpr int kShWarpsPerBlock = 8;
constexpr unsigned int kShBlockThreads = static_cast<unsigned int>(kShWarpsPerBlock * 32);
constexpr unsigned int kFullWarp = 0xFFFFFFFFU;

struct alignas(16) ShantenWarpScratch {
    union {
        u32 hw[fast::kHotWords];

        struct {
            u32 s_minus[kTileTypes];
            u32 s_plus[kTileTypes];
        } lut;
    } u;

    u32 seen[kTileTypes];
    u32 dora_mult_u32[kTileTypes];
    ShDp32 pair_dp[6];
    ShDp32 other_dp[4];
    ShDp32 d_other_dp[3];
    int base_code[4];
    u32 packed_sh[4];
    u8 hand[kTileTypes];
    u8 tiles_seen[kTileTypes];
    u8 dora_mult[kTileTypes];
    u8 pad0[2];
    u64 own_river_mask;
    u32 own_red_mask;
    u32 pub_red_mask;
    int meld_count;
    u8 is_discard_node;
    u8 public_view;
    u8 pad1[10];
    ShantenOutV71 out;
};

static_assert(sizeof(ShantenWarpScratch) % 16U == 0U, "ShantenWarpScratch alignment");
static_assert(sizeof(ShantenOutV71) % sizeof(uint4) == 0U, "ShantenOutV71 uint4 flush");

__device__ __forceinline__ int complement_pair_idx(int g0, int g1) {
    const int a = g0 < g1 ? g0 : g1;
    const int b = g0 < g1 ? g1 : g0;
    const int p = (a == 0) ? (b - 1) : ((a == 1) ? (b + 1) : 5);
    return 5 - p;
}

__device__ __forceinline__ void count_meld_dev(u16 word, u32* seen, u32* pub_red_mask) {
    if (word == kEmptyMeld) {
        return;
    }
    const int tgt = meld_target_type(word);
    if (meld_is_chi(word)) {
        const int lo = clamp_int(tgt - chi_index(meld_action(word)), 0, 31);
        atomicAdd(&seen[lo], 1U);
        atomicAdd(&seen[lo + 1], 1U);
        atomicAdd(&seen[lo + 2], 1U);
    } else {
        atomicAdd(&seen[tgt], meld_is_kan(word) ? 4U : 3U);
    }
    if (meld_contains_red(word) && tgt < 27) {
        atomicOr(pub_red_mask, 1U << static_cast<u32>(tgt / 9));
    }
}

__device__ __forceinline__ void accumulate_dora_ind(int ind, ShantenWarpScratch& ws) {
    if (ind >= 0) {
        const int face = to_tile_type(ind);
        atomicAdd(&ws.seen[face], 1U);
        atomicAdd(&ws.dora_mult_u32[dora_of_indicator(face)], 1U);
        if (is_red_tile(ind)) {
            atomicOr(&ws.pub_red_mask, 1U << static_cast<u32>(face / 9));
        }
    }
}

struct ShFastLoader {
    fast::DeviceBatch batch;

    __device__ __forceinline__ void load(int game, ShantenWarpScratch& ws, int lane) const {
        const u32 base = fast::aosoa_idx(game, fast::kHotWords, 0);
        ws.u.hw[lane] = batch.hot[base + (static_cast<u32>(lane) << 5U)];
        if (lane < fast::kHotWords - 32) {
            ws.u.hw[32 + lane] = batch.hot[base + (static_cast<u32>(32 + lane) << 5U)];
        }
        __syncwarp();
        const u32 f1 = ws.u.hw[fast::kFlags1];
        const u32 rpack = ws.u.hw[fast::kRoundPack];
        const u32 dmeta = ws.u.hw[fast::kDiscAndMeta];
        const int cur = static_cast<int>((f1 >> 8U) & 3U);
        const u32 hz = ws.u.hw[fast::kHandZ0 + cur];
        const bool active = ((rpack >> 28U) & 3U) == 0U;
        const bool disc_m = (ws.u.hw[fast::kEnvMask0] != 0U) ||
            ((ws.u.hw[fast::kEnvMask1] & 0x1FU) != 0U) ||
            ((ws.u.hw[fast::kEnvMask2] & (1U << static_cast<u32>(kActionTsumogiri - 64))) != 0U);
        for (int f = lane; f < kTileTypes; f += 32) {
            const int grp = f >= 27 ? 3 : f / 9;
            ws.hand[f] = static_cast<u8>(
                (ws.u.hw[grp * 4 + cur] >> static_cast<u32>((f - grp * 9) * 3)) & 7U
            );
        }
        if (lane == 0) {
            ws.meld_count = static_cast<int>((hz >> 24U) & 7U);
            ws.own_red_mask = (hz >> 21U) & 7U;
            ws.is_discard_node = (active && disc_m) ? 1U : 0U;
        }
        if (lane < kPlayers * kMaxMelds) {
            count_meld_dev(
                batch.melds[fast::aosoa_idx(game, kPlayers * kMaxMelds, lane)],
                ws.seen,
                &ws.pub_red_mask
            );
        }
        u64 my_riv = 0ULL;
        for (int i = lane; i < kPlayers * kMaxRiverTiles; i += 32) {
            const int p = i / kMaxRiverTiles;
            const int s = i - p * kMaxRiverTiles;
            if (s < static_cast<int>((dmeta >> static_cast<u32>(p * 5)) & 0x1FU)) {
                const u16 e = batch.river[fast::aosoa_idx(game, kPlayers * kMaxRiverTiles, i)];
                if (e != kEmptyRiver) {
                    const int tile = static_cast<int>(e & kRiverTileMask);
                    const int face = to_tile_type(tile);
                    if (p == cur) {
                        my_riv |= 1ULL << static_cast<u32>(face);
                    }
                    if ((e & kRiverGrayBit) == 0U) {
                        atomicAdd(&ws.seen[face], 1U);
                        if (is_red_tile(tile)) {
                            atomicOr(&ws.pub_red_mask, 1U << static_cast<u32>(face / 9));
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            my_riv |= __shfl_xor_sync(kFullWarp, my_riv, off);
        }
        if (lane == 0) {
            ws.own_river_mask = my_riv;
        }
        if (lane < kMaxDoraIndicators) {
            accumulate_dora_ind(static_cast<int>(batch.cold[game].dora_indicators[lane]), ws);
        }
    }
};

struct ShStateLoader {
    const State* states;

    __device__ __forceinline__ void load(int game, ShantenWarpScratch& ws, int lane) const {
        const State& st = states[game];
        const int cur = static_cast<int>(st.current_player);
        for (int f = lane; f < kTileTypes; f += 32) {
            ws.hand[f] = static_cast<u8>(st.players.hand[cur][f]);
        }
        const u32 l0 = __ballot_sync(kFullWarp, st.legal_action_mask[lane] != 0U);
        const u32 l1 = __ballot_sync(kFullWarp, st.legal_action_mask[32 + lane] != 0U);
        const u32 l2 = __ballot_sync(
            kFullWarp,
            lane < kMaxActions - 64 && st.legal_action_mask[64 + lane] != 0U
        );
        if (lane == 0) {
            ws.meld_count = static_cast<int>(st.players.meld_counts[cur]);
            ws.own_red_mask = (st.players.hand_with_red[cur][34] > 0 ? 1U : 0U) |
                (st.players.hand_with_red[cur][35] > 0 ? 2U : 0U) |
                (st.players.hand_with_red[cur][36] > 0 ? 4U : 0U);
            const bool active = st.terminated == 0 && st.truncated == 0;
            const bool disc_m = (l0 != 0U) || ((l1 & 0x1FU) != 0U) ||
                ((l2 & (1U << static_cast<u32>(kActionTsumogiri - 64))) != 0U);
            ws.is_discard_node = (active && disc_m) ? 1U : 0U;
        }
        if (lane < kPlayers * kMaxMelds) {
            count_meld_dev(st.players.melds[lane >> 2][lane & 3], ws.seen, &ws.pub_red_mask);
        }
        u64 my_riv = 0ULL;
        for (int i = lane; i < kPlayers * kMaxRiverTiles; i += 32) {
            const int p = i / kMaxRiverTiles;
            const int s = i - p * kMaxRiverTiles;
            if (s < static_cast<int>(st.players.discard_counts[p])) {
                const u16 e = st.players.river[p][s];
                if (e != kEmptyRiver) {
                    const int tile = static_cast<int>(e & kRiverTileMask);
                    const int face = to_tile_type(tile);
                    if (p == cur) {
                        my_riv |= 1ULL << static_cast<u32>(face);
                    }
                    if ((e & kRiverGrayBit) == 0U) {
                        atomicAdd(&ws.seen[face], 1U);
                        if (is_red_tile(tile)) {
                            atomicOr(&ws.pub_red_mask, 1U << static_cast<u32>(face / 9));
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            my_riv |= __shfl_xor_sync(kFullWarp, my_riv, off);
        }
        if (lane == 0) {
            ws.own_river_mask = my_riv;
        }
        if (lane < kMaxDoraIndicators) {
            accumulate_dora_ind(static_cast<int>(st.round.dora_indicators[lane]), ws);
        }
    }
};

}  // namespace mahcu::cuda_detail
