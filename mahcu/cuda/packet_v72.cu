// Zero-spill warp-cooperative Hydra3 v7.2 [39, 96] public wire, PublicEventV72[<=72],
// stem-privileged [39, 104] wire, and [4, 37] B1_CD1 target kernels.
// 1 warp/game, 8 warps/CTA (__launch_bounds__(256, 4)), STACK: 0 on sm_90a and sm_120a.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "fast_state.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/packet_v72.hpp"
#include "mahcu/river.hpp"
#include "mahcu/swar_hand.hpp"

namespace mahcu::cuda_detail {
namespace {

constexpr int kV72WarpsPerBlock = 8;
constexpr unsigned int kV72BlockThreads = static_cast<unsigned int>(kV72WarpsPerBlock * 32);

__device__ __forceinline__ u16 f2bf(float v) noexcept {
    return __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

__device__ __forceinline__ float clamp01(float x) noexcept {
    return fminf(1.0F, fmaxf(0.0F, x));
}

__device__ __forceinline__ u32 pack2(u16 lo, u16 hi) noexcept {
    return static_cast<u32>(lo) | (static_cast<u32>(hi) << 16U);
}

__device__ __forceinline__ u64 kokushi_wait_mask_v72(u32 hm, u32 hp, u32 hs, u32 hz) noexcept {
    if (!swar::fast_kokushi_candidate(hm, hp, hs)) {
        return 0ULL;
    }
    int present = 0;
    int pairs = 0;
    int total = 0;
    int missing_face = -1;
    auto acc = [&](u32 c, int face) {
        total += static_cast<int>(c);
        if (c > 0U) {
            ++present;
            if (c == 2U) {
                ++pairs;
            }
        } else {
            missing_face = face;
        }
    };
    acc(hm & 7U, 0);
    acc((hm >> 24U) & 7U, 8);
    acc(hp & 7U, 9);
    acc((hp >> 24U) & 7U, 17);
    acc(hs & 7U, 18);
    acc((hs >> 24U) & 7U, 26);
    acc(hz & 7U, 27);
    acc((hz >> 3U) & 7U, 28);
    acc((hz >> 6U) & 7U, 29);
    acc((hz >> 9U) & 7U, 30);
    acc((hz >> 12U) & 7U, 31);
    acc((hz >> 15U) & 7U, 32);
    acc((hz >> 18U) & 7U, 33);
    if (total != 13) {
        return 0ULL;
    }
    if (present == 13) {
        return (1ULL << 0U) | (1ULL << 8U) | (1ULL << 9U) | (1ULL << 17U) | (1ULL << 18U) |
            (1ULL << 26U) | (0x7FULL << 27U);
    }
    if (present == 12 && pairs == 1 && missing_face >= 0) {
        return 1ULL << static_cast<u32>(missing_face);
    }
    return 0ULL;
}

struct ShDp32 {
    u32 w0;
    u32 w1;
};

__device__ __forceinline__ ShDp32 unpack_dp32(u32 packed) noexcept {
    u32 w0 = 0U;
    u32 s0 = 0U;
    u32 s1 = (packed >> 8U) & 3U;
    u32 w1 = s1;
#pragma unroll
    for (int s = 1; s <= 4; ++s) {
        s0 += (packed >> static_cast<u32>((s - 1) * 2)) & 3U;
        s1 += (packed >> static_cast<u32>((4 + s) * 2)) & 3U;
        w0 |= s0 << static_cast<u32>(s * 6);
        w1 |= s1 << static_cast<u32>(s * 6);
    }
    return ShDp32{w0, w1};
}

__device__ __forceinline__ ShDp32 merge_dp32(ShDp32 a, ShDp32 b) noexcept {
    u32 o0 = 0U;
    u32 o1 = 0U;
#pragma unroll
    for (int s = 0; s <= 4; ++s) {
        u32 best0 = 63U;
        u32 best1 = 63U;
#pragma unroll
        for (int k = 0; k <= s; ++k) {
            const u32 sa = static_cast<u32>((s - k) * 6);
            const u32 sb = static_cast<u32>(k * 6);
            const u32 a0 = (a.w0 >> sa) & 0x3FU;
            const u32 a1 = (a.w1 >> sa) & 0x3FU;
            const u32 b0 = (b.w0 >> sb) & 0x3FU;
            const u32 b1 = (b.w1 >> sb) & 0x3FU;
            const u32 c0 = a0 + b0;
            best0 = c0 < best0 ? c0 : best0;
            const u32 c1 = (a1 + b0) < (a0 + b1) ? (a1 + b0) : (a0 + b1);
            best1 = c1 < best1 ? c1 : best1;
        }
        o0 |= best0 << static_cast<u32>(s * 6);
        o1 |= best1 << static_cast<u32>(s * 6);
    }
    return ShDp32{o0, o1};
}

__device__ __forceinline__ int combine_dp32(ShDp32 a, ShDp32 b, int tsets) noexcept {
    u32 best = 63U;
    for (int k = 0; k <= tsets; ++k) {
        const u32 sa = static_cast<u32>((tsets - k) * 6);
        const u32 sb = static_cast<u32>(k * 6);
        const u32 a0 = (a.w0 >> sa) & 0x3FU;
        const u32 a1 = (a.w1 >> sa) & 0x3FU;
        const u32 b0 = (b.w0 >> sb) & 0x3FU;
        const u32 b1 = (b.w1 >> sb) & 0x3FU;
        const u32 c = (a1 + b0) < (a0 + b1) ? (a1 + b0) : (a0 + b1);
        best = c < best ? c : best;
    }
    return static_cast<int>(best);
}

__device__ __forceinline__ int pow5_dev(int e) noexcept {
    int r = 1;
    for (int i = e; i < 8; ++i) {
        r *= 5;
    }
    return r;
}

__device__ __forceinline__ int opp_shanten_dev(
    const Tables& tables,
    const u8 hand[kTileTypes],
    int meld_count
) noexcept {
    int c0 = 0;
    int c1 = 0;
    int c2 = 0;
    int c3 = static_cast<int>(kSuitCodeCount);
    int pairs = 0;
    int kinds = 0;
    int opairs = 0;
    int okinds = 0;
    for (int f = 0; f < kTileTypes; ++f) {
        const int c = static_cast<int>(hand[f]);
        if (f < 9) {
            c0 += c * pow5_dev(f);
        } else if (f < 18) {
            c1 += c * pow5_dev(f - 9);
        } else if (f < 27) {
            c2 += c * pow5_dev(f - 18);
        } else {
            c3 += c * pow5_dev(f - 27 + 2);
        }
        pairs += (c >= 2) ? 1 : 0;
        kinds += (c > 0) ? 1 : 0;
        if (f == 0 || f == 8 || f == 9 || f == 17 || f == 18 || f == 26 || f >= 27) {
            opairs += (c >= 2) ? 1 : 0;
            okinds += (c > 0) ? 1 : 0;
        }
    }
    const ShDp32 d0 = unpack_dp32(__ldg(&tables.shanten[c0]));
    const ShDp32 d1 = unpack_dp32(__ldg(&tables.shanten[c1]));
    const ShDp32 d2 = unpack_dp32(__ldg(&tables.shanten[c2]));
    const ShDp32 d3 = unpack_dp32(__ldg(&tables.shanten[c3]));
    const ShDp32 m01 = merge_dp32(d0, d1);
    const ShDp32 m23 = merge_dp32(d2, d3);
    const int tsets = clamp_int(4 - meld_count, 0, 4);
    const int dn = combine_dp32(m01, m23, tsets) - 1;
    const int mk = 7 - kinds;
    const int dp = (meld_count == 0) ? (7 - pairs + (mk > 0 ? mk : 0) - 1) : 14;
    const int dor = (meld_count == 0) ? (14 - okinds - (opairs > 0 ? 1 : 0) - 1) : 14;
    const int b1 = (dn < dp) ? dn : dp;
    return (dor < b1) ? dor : b1;
}

struct alignas(16) PubWarpScratch {
    u16 river[kPlayers][kMaxRiverTiles];  // 192 B
    u16 melds[kPlayers][kMaxMelds];  // 32 B
    u8 opp_disc_cnt[3][kTileTypes];  // 102 B
    i8 opp_first_slot[3][kTileTypes];  // 102 B
    u8 opp_pr_ted[3][kTileTypes];  // 102 B
    u8 opp_pr_tsumo[3][kTileTypes];  // 102 B
    u8 opp_red5[3][kTileTypes];  // 102 B
    u8 opp_pc_disc[3][kTileTypes];  // 102 B
    u8 uncalled_cnt[3][kTileTypes];  // 102 B
    u8 uncalled_min_age[3][kTileTypes];  // 102 B (replaces 408 B float + 72x __fdiv_rn!)
    i8 opp_riichi_decl[3];
    u8 pad0;
    i8 dora[kMaxDoraIndicators];
    i8 seat_wind[kPlayers];
    u8 dc[kPlayers];
    u8 mc[kPlayers];
    u8 riichi[kPlayers];
    u8 concealed[kPlayers];
    u8 ts_streak[kPlayers];
    u8 pc_streak[kPlayers];
    u8 pr_push[kPlayers];
    u8 red5_disc[kPlayers];
    int actor;
    int dealer;
    int round;
    int kyotaku;
    int wall_rem;
    int n_dora;
    int round_step;
    int any_riichi_turn;
};

template <bool kFromFast>
__global__ void __launch_bounds__(kV72BlockThreads, 4) v72_wire_extend_public_kernel(
    fast::DeviceBatch batch,
    const State* __restrict__ states,
    PacketV72Config cfg,
    PacketV72PublicViews views
) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int game = static_cast<int>(blockIdx.x) * kV72WarpsPerBlock + warp_in_blk;
    if (game >= cfg.games) {
        return;
    }

    __shared__ PubWarpScratch s_all[kV72WarpsPerBlock];
    PubWarpScratch& ws = s_all[warp_in_blk];

    // 1. Copy base v7.1 [39, 64] -> v7.2 [39, 96] cols 0..63 & zero cols 64..95 using ALL 32 lanes!
    const u16* src71 = views.tok_v71_bf16 + static_cast<std::size_t>(game) * kTokenFloatsV71;
    u16* dst72 = views.out_tok72_bf16 + static_cast<std::size_t>(game) * kTokenFloatsV72;
    const auto* src71_u4 = reinterpret_cast<const uint4*>(src71);
    auto* dst72_u4 = reinterpret_cast<uint4*>(dst72);
    const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);
    for (int idx = lane; idx < kTokenCountV72 * 12; idx += 32) {
        const int row = idx / 12;
        const int c4 = idx - row * 12;
        dst72_u4[idx] = (c4 < 8) ? src71_u4[row * 8 + c4] : z4;
    }

    // 2. Load minimal public state into warp SMEM.
    if constexpr (kFromFast) {
        for (int i = lane; i < kPlayers * kMaxRiverTiles; i += 32) {
            ws.river[i / kMaxRiverTiles][i % kMaxRiverTiles] =
                batch.river[fast::aosoa_idx(game, 96, i)];
        }
        if (lane < kPlayers * kMaxMelds) {
            ws.melds[lane >> 2][lane & 3] = batch.melds[fast::aosoa_idx(game, 16, lane)];
        }
        if (lane == 0) {
            const u32 f0 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kFlags0)];
            const u32 f1 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kFlags1)];
            const u32 rp = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kRoundPack)];
            const u32 dm = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kDiscAndMeta)];
            const fast::ColdMeta& cm = batch.cold[game];
            ws.actor = static_cast<int>((f1 >> 8U) & 3U);
            ws.dealer = static_cast<int>((f1 >> 10U) & 3U);
            ws.round = static_cast<int>(cm.round);
            ws.kyotaku = static_cast<int>(cm.kyotaku);
            const int nd = static_cast<int>(static_cast<i8>(rp & 0xFFU));
            const int ld = static_cast<int>(static_cast<i8>((rp >> 8U) & 0xFFU));
            ws.wall_rem = clamp_int(nd - ld + 1, 0, 70);
            ws.n_dora = clamp_int(1 + static_cast<int>((rp >> 24U) & 7U), 1, kMaxDoraIndicators);
            ws.round_step =
                clamp_int(static_cast<int>((rp >> 16U) & 0xFFU), 0, kActionHistoryLength);
            for (int d = 0; d < kMaxDoraIndicators; ++d) {
                ws.dora[d] = cm.dora_indicators[d];
            }
            for (int p = 0; p < kPlayers; ++p) {
                const u32 hz = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandZ0 + p)];
                ws.seat_wind[p] = cm.seat_wind[p];
                ws.dc[p] = static_cast<u8>((dm >> static_cast<u32>(p * 5)) & 31U);
                ws.mc[p] = static_cast<u8>((hz >> 24U) & 7U);
                ws.riichi[p] = static_cast<u8>((f0 >> static_cast<u32>(p)) & 1U);
                ws.concealed[p] = static_cast<u8>((f0 >> static_cast<u32>(24 + p)) & 1U);
            }
        }
    } else {
        const State& st = states[game];
        for (int i = lane; i < kPlayers * kMaxRiverTiles; i += 32) {
            ws.river[i / kMaxRiverTiles][i % kMaxRiverTiles] =
                st.players.river[i / kMaxRiverTiles][i % kMaxRiverTiles];
        }
        if (lane < kPlayers * kMaxMelds) {
            ws.melds[lane >> 2][lane & 3] = st.players.melds[lane >> 2][lane & 3];
        }
        if (lane == 0) {
            ws.actor = static_cast<int>(st.current_player);
            ws.dealer = static_cast<int>(st.round.dealer);
            ws.round = static_cast<int>(st.round.round);
            ws.kyotaku = static_cast<int>(st.round.kyotaku);
            ws.wall_rem = clamp_int(
                static_cast<int>(st.round.next_deck_ix) - static_cast<int>(st.round.last_deck_ix) +
                    1,
                0,
                70
            );
            ws.n_dora =
                clamp_int(1 + static_cast<int>(st.round.n_kan_doras), 1, kMaxDoraIndicators);
            ws.round_step =
                clamp_int(static_cast<int>(st.round.round_step), 0, kActionHistoryLength);
            for (int d = 0; d < kMaxDoraIndicators; ++d) {
                ws.dora[d] = st.round.dora_indicators[d];
            }
            for (int p = 0; p < kPlayers; ++p) {
                ws.seat_wind[p] = st.round.seat_wind[p];
                ws.dc[p] = static_cast<u8>(st.players.discard_counts[p]);
                ws.mc[p] = static_cast<u8>(st.players.meld_counts[p]);
                ws.riichi[p] = st.players.riichi[p] ? 1U : 0U;
                ws.concealed[p] = st.players.is_hand_concealed[p] ? 1U : 0U;
            }
        }
    }

    // Zero river analytics in parallel across all 32 lanes.
    for (int f = lane; f < kTileTypes; f += 32) {
        for (int o = 0; o < 3; ++o) {
            ws.opp_disc_cnt[o][f] = 0U;
            ws.opp_first_slot[o][f] = -1;
            ws.opp_pr_ted[o][f] = 0U;
            ws.opp_pr_tsumo[o][f] = 0U;
            ws.opp_red5[o][f] = 0U;
            ws.opp_pc_disc[o][f] = 0U;
            ws.uncalled_cnt[o][f] = 0U;
            ws.uncalled_min_age[o][f] = 255U;
        }
    }
    if (lane < 3) {
        ws.opp_riichi_decl[lane] = -1;
    }
    __syncwarp();

    // 3a. Find earliest Riichi turn in parallel across 4 players (lanes 0..3)!
    int my_rt = 999;
    if (lane < kPlayers) {
        const int dcp = static_cast<int>(ws.dc[lane]);
        for (int s = 0; s < dcp && s < kMaxRiverTiles; ++s) {
            if (river_is_riichi(ws.river[lane][s])) {
                my_rt = s;
                break;
            }
        }
    }
    my_rt = min(my_rt, __shfl_xor_sync(0xFFFFFFFFU, my_rt, 1));
    my_rt = min(my_rt, __shfl_xor_sync(0xFFFFFFFFU, my_rt, 2));
    const int any_rt = __shfl_sync(0xFFFFFFFFU, my_rt, 0);

    // 3b. Scan all 4 players' per-player river stats in PARALLEL on lanes 0..3 (4x faster!).
    if (lane < kPlayers) {
        const int rel = lane;
        const int p = (ws.actor + rel) & 3;
        const int dcp = static_cast<int>(ws.dc[p]);
        const int mcp = static_cast<int>(ws.mc[p]);
        int last_ted = -1;
        int pr_push = 0;
        int red_disc = 0;
        for (int s = 0; s < dcp && s < kMaxRiverTiles; ++s) {
            const u16 rv = ws.river[p][s];
            const int tile = river_tile(rv);
            if (tile < 0) {
                continue;
            }
            const int f = to_tile_type(tile);
            const bool tsumo = river_is_tsumogiri(rv);
            const bool rii = river_is_riichi(rv);
            const bool red = is_red_tile(tile);
            if (!tsumo) {
                last_ted = s;
            }
            if (red) {
                ++red_disc;
            }
            if (s > any_rt && !tsumo) {
                ++pr_push;
            }
            if (rel >= 1) {
                const int o = rel - 1;
                ws.opp_disc_cnt[o][f] += 1U;
                if (ws.opp_first_slot[o][f] < 0) {
                    ws.opp_first_slot[o][f] = static_cast<i8>(s);
                }
                if (s > any_rt) {
                    if (tsumo) {
                        ws.opp_pr_tsumo[o][f] += 1U;
                    } else {
                        ws.opp_pr_ted[o][f] += 1U;
                    }
                }
                if (red) {
                    ws.opp_red5[o][f] = 1U;
                }
                if (rii) {
                    ws.opp_riichi_decl[o] = static_cast<i8>(f);
                }
                if (mcp > 0 && s + 4 >= dcp) {
                    ws.opp_pc_disc[o][f] = 1U;
                }
            }
        }
        const int ts = (last_ted < 0) ? dcp : (dcp - 1 - last_ted);
        ws.ts_streak[p] = static_cast<u8>(ts);
        ws.pc_streak[p] = (mcp > 0) ? static_cast<u8>(ts) : 0U;
        ws.pr_push[p] = static_cast<u8>(pr_push);
        ws.red5_disc[p] = static_cast<u8>(red_disc);
    }

    // 3c. Compute strictly public Uncalled-Tile Exposure in PARALLEL across all 3 opponents (lanes 0..2)!
    if (lane < 3) {
        const int o = lane;
        const int op = (ws.actor + 1 + o) & 3;
        if (ws.riichi[op] == 0U) {
            for (int p = 0; p < kPlayers; ++p) {
                if (p == op) {
                    continue;
                }
                const bool is_shimo = (op == ((p + 1) & 3));
                const int dcp = static_cast<int>(ws.dc[p]);
                for (int s = 0; s < dcp && s < kMaxRiverTiles; ++s) {
                    const u16 rv = ws.river[p][s];
                    const int tile = river_tile(rv);
                    if (tile < 0 || river_is_called_away(rv)) {
                        continue;
                    }
                    const int f = to_tile_type(tile);
                    ws.uncalled_cnt[o][f] += (is_shimo && f < 27) ? 2U : 1U;
                    const u8 age = static_cast<u8>(dcp - 1 - s);
                    if (age < ws.uncalled_min_age[o][f]) {
                        ws.uncalled_min_age[o][f] = age;
                    }
                }
            }
        }
    }

    // 3d. Seat melds (lanes 0..3 in parallel) + Match row 38 (lane 0) + PublicEventV72 (lane 0).
    if (lane < kPlayers) {
        const int rel = lane;
        const int p = (ws.actor + rel) & 3;
        const int rw = (ws.round / 4) & 3;
        const int sw = static_cast<int>(ws.seat_wind[p]);
        const int mcp = static_cast<int>(ws.mc[p]);
        u16* r = dst72 + (kTileTypes + rel) * kTokenWidthV72;
        int yak_melds = 0;
        bool tan_ok = true;
        int smask = 0;
        for (int m = 0; m < kMaxMelds; ++m) {
            const int c0 = 65 + m * 6;
            if (m >= mcp || meld_is_empty(ws.melds[p][m])) {
                continue;
            }
            const u16 mw = ws.melds[p][m];
            const int tf = meld_target_type(mw);
            const float kv = meld_is_chi(mw)
                ? 0.25F
                : (meld_is_pon(mw) ? 0.50F : (meld_is_closed_kan(mw) ? 0.75F : 1.0F));
            const int suit = (tf < 27) ? (tf / 9) : 3;
            const int rank = (tf < 27) ? (tf % 9) : (tf - 27);
            const bool out_m = meld_has_outside(mw);
            r[c0 + 0] = f2bf(kv);
            r[c0 + 1] = f2bf(__fdiv_rn(static_cast<float>(suit), 3.0F));
            r[c0 + 2] = f2bf(static_cast<float>(rank) * 0.125F);
            r[c0 + 3] = f2bf(meld_contains_red(mw) ? 1.0F : 0.0F);
            r[c0 + 4] = f2bf(__fdiv_rn(static_cast<float>(meld_src(mw)), 3.0F));
            r[c0 + 5] = f2bf(out_m ? 1.0F : 0.0F);
            if (out_m) {
                tan_ok = false;
            }
            if (suit < 3) {
                smask |= (1 << suit);
            }
            if (tf >= 31 || (tf >= 27 && ((tf - 27) == rw || (tf - 27) == sw))) {
                ++yak_melds;
            }
        }
        const int n_suits = ((smask & 1) != 0) + ((smask & 2) != 0) + ((smask & 4) != 0);
        r[89] = f2bf(clamp01(static_cast<float>(yak_melds) * 0.25F));
        r[90] = f2bf((mcp > 0 && tan_ok) ? 1.0F : 0.0F);
        r[91] = f2bf((mcp > 0 && n_suits == 1) ? 1.0F : 0.0F);
        r[92] = f2bf((mcp > 0 && n_suits == 1 && yak_melds == 0 && !tan_ok) ? 1.0F : 0.0F);
        r[93] = f2bf(clamp01(static_cast<float>(mcp) * 0.25F));
        r[94] = f2bf(ws.riichi[p] != 0U ? 1.0F : 0.0F);
        r[95] = f2bf(ws.concealed[p] != 0U ? 1.0F : 0.0F);
    }
    if (lane == 0) {
        u16* r = dst72 + 38 * kTokenWidthV72;
        float rv12[kRuleVector12Width];
        float rv5[kRuleVectorExt5Width];
        encode_rule_vector_12(cfg.rules, cfg.meta.rule_meta, rv12);
        encode_rule_vector_ext5(cfg.rules, rv5);
        for (int i = 0; i < kRuleVector12Width; ++i) {
            r[64 + i] = f2bf(rv12[i]);
        }
        for (int i = 0; i < kRuleVectorExt5Width; ++i) {
            r[76 + i] = f2bf(rv5[i]);
        }
        const int lid = clamp_int(cfg.meta.lambda_id, 0, kLambdaChoicesV72 - 1);
        // Zero-then-indexed store avoids nvcc/ptxas 12.9 sm_90a VIMNMX.RELU dual-predicate
        // clobber (P3, P3) when folding (clamp_int(x, 0, 4) == 4) into a predicated FSEL.
        for (int i = 0; i < kLambdaChoicesV72; ++i) {
            r[81 + i] = 0U;
        }
        r[81 + lid] = f2bf(1.0F);
        r[86] = f2bf(fminf(1.5F, fmaxf(0.0F, __fdiv_rn(cfg.meta.lambda_val, 12.0F))));
        r[87] = f2bf(cfg.meta.rule_meta.era_year_norm);
        r[88] = f2bf(cfg.meta.rule_meta.lobby_skill_tier);
        r[89] = f2bf(__fdiv_rn(static_cast<float>(ws.wall_rem), 70.0F));
        r[90] = f2bf(clamp01(static_cast<float>(ws.kyotaku) * 0.125F));
    }
    if (views.out_events_u32 != nullptr) {
        u32* ev_dst = views.out_events_u32 + static_cast<std::size_t>(game) * kMaxEventsV72;
        for (int i = lane; i < kMaxEventsV72; i += 32) {
            ev_dst[i] = 0U;
        }
        __syncwarp();
        if (lane == 0) {
            int n_ev = 0;
            // Preserves initial dora indicator at slot 0 and keeps the most recent 71
            // chronological events whenever a round exceeds 72 events (never dropping late melds).
            auto push = [&](u32 rs, u32 kd, u32 t37, u32 pr, u32 tb, u32 lo) {
                const u32 packed = (rs & 3U) | ((kd & 15U) << 2U) | ((t37 & 63U) << 6U) |
                    ((pr & 1U) << 12U) | ((tb & 7U) << 13U) | ((lo & 63U) << 16U);
                if (n_ev < kMaxEventsV72) {
                    ev_dst[n_ev++] = packed;
                } else {
                    for (int k = 1; k + 1 < kMaxEventsV72; ++k) {
                        ev_dst[k] = ev_dst[k + 1];
                    }
                    ev_dst[kMaxEventsV72 - 1] = packed;
                }
            };
            if (ws.round_step > 0) {
                if (ws.n_dora > 0 && ws.dora[0] >= 0 && ws.dora[0] < kTileTypesWithRed) {
                    push(0U, kPubEvDoraReveal, static_cast<u32>(ws.dora[0]), 0U, 0U, 0U);
                }
                int dora_emitted = 1;
                int m_idx[kPlayers] = {0, 0, 0, 0};
                u32 any_rii = 0U;
                int disc_cnt = 0;
                bool pending_kan_dora = false;
                auto load_hist = [&](int stp, int& p_out, int& act_out, int& tg_out) {
                    if constexpr (kFromFast) {
                        const u16 w =
                            batch.history[fast::aosoa_idx(game, kActionHistoryLength, stp)];
                        p_out = static_cast<int>((w >> 9U) & 3U);
                        act_out = static_cast<int>(w & 0x7FU);
                        tg_out = static_cast<int>((w >> 7U) & 3U) - 1;
                    } else {
                        const State& st = states[game];
                        p_out = static_cast<int>(st.round.action_history[0][stp]) & 3;
                        act_out = static_cast<int>(st.round.action_history[1][stp]) & 0x7F;
                        tg_out = static_cast<int>(st.round.action_history[2][stp]);
                    }
                };
                for (int stp = 0; stp < ws.round_step; ++stp) {
                    int p = 0;
                    int act = 0;
                    int tg = -1;
                    load_hist(stp, p, act, tg);
                    const u32 rel = static_cast<u32>((p - ws.actor + kPlayers) & 3);
                    const u32 tb = static_cast<u32>(clamp_int(disc_cnt / 12, 0, 7));
                    if (act >= 0 && act < kTileTypesWithRed) {
                        const u32 kd = (tg == 1) ? kPubEvDiscTsumo : kPubEvDiscTed;
                        push(rel, kd, static_cast<u32>(act), any_rii, tb, 0U);
                        ++disc_cnt;
                        if (pending_kan_dora && dora_emitted < ws.n_dora) {
                            const int di = static_cast<int>(ws.dora[dora_emitted++]);
                            if (di >= 0 && di < kTileTypesWithRed) {
                                push(0U, kPubEvDoraReveal, static_cast<u32>(di), any_rii, tb, 0U);
                            }
                            pending_kan_dora = false;
                        }
                    } else if (act == kActionRiichi) {
                        u32 decl_t = 0U;
                        if (stp + 1 < ws.round_step) {
                            int np = 0;
                            int nact = 0;
                            int ntg = -1;
                            load_hist(stp + 1, np, nact, ntg);
                            if (np == p && nact >= 0 && nact < kTileTypesWithRed) {
                                decl_t = static_cast<u32>(nact);
                            }
                        }
                        push(rel, kPubEvRiichi, decl_t, any_rii, tb, 0U);
                        any_rii = 1U;
                    } else if (
                        is_self_kan_action(act) || (act >= kActionPon && act <= kActionChiRRed)
                    ) {
                        u32 kd = kPubEvPon;
                        u32 t37 = 0U;
                        u32 lo = 0U;
                        bool is_kakan_upgrade = false;
                        if (is_self_kan_action(act)) {
                            const int kf = act - kTileTypesWithRed;
                            const int mc = static_cast<int>(ws.mc[p]);
                            const int scan_lim = (m_idx[p] < mc) ? m_idx[p] : mc;
                            for (int sm = 0; sm < scan_lim && sm < kMaxMelds; ++sm) {
                                const u16 prev_mw = ws.melds[p][sm];
                                if (meld_is_added_kan(prev_mw) && meld_target_type(prev_mw) == kf) {
                                    is_kakan_upgrade = true;
                                    kd = kPubEvKakan;
                                    t37 = static_cast<u32>(kf);
                                    lo = static_cast<u32>(kf);
                                    break;
                                }
                            }
                        }
                        if (!is_kakan_upgrade) {
                            if (m_idx[p] < static_cast<int>(ws.mc[p]) && m_idx[p] < kMaxMelds) {
                                const u16 mw = ws.melds[p][m_idx[p]++];
                                if (!meld_is_empty(mw)) {
                                    const int tf = meld_target_type(mw);
                                    t37 = static_cast<u32>(meld_target_tile(mw));
                                    lo = static_cast<u32>(tf);
                                    if (meld_is_chi(mw)) {
                                        kd = kPubEvChi;
                                        lo = static_cast<u32>(
                                            clamp_int(tf - chi_index(meld_action(mw)), 0, 33)
                                        );
                                    } else if (meld_is_closed_kan(mw)) {
                                        kd = kPubEvAnkan;
                                    } else if (meld_is_added_kan(mw)) {
                                        kd = (act == kActionPon || act == kActionPonRed)
                                            ? kPubEvPon
                                            : kPubEvKakan;
                                    } else if (meld_is_kan(mw)) {
                                        kd = kPubEvDaiminkan;
                                    }
                                }
                            } else if (is_self_kan_action(act)) {
                                kd = kPubEvAnkan;
                                t37 = static_cast<u32>(act - kTileTypesWithRed);
                                lo = t37;
                            } else if (act == kActionOpenKan) {
                                kd = kPubEvDaiminkan;
                            } else if (is_chi_action(act)) {
                                kd = kPubEvChi;
                            }
                        }
                        push(rel, kd, t37, any_rii, tb, lo);
                        if (kd == kPubEvAnkan) {
                            if (dora_emitted < ws.n_dora) {
                                const int di = static_cast<int>(ws.dora[dora_emitted++]);
                                if (di >= 0 && di < kTileTypesWithRed) {
                                    push(
                                        0U,
                                        kPubEvDoraReveal,
                                        static_cast<u32>(di),
                                        any_rii,
                                        tb,
                                        0U
                                    );
                                }
                            }
                        } else if (kd == kPubEvKakan || kd == kPubEvDaiminkan) {
                            pending_kan_dora = true;
                        }
                    }
                }
                while (dora_emitted < ws.n_dora) {
                    const int di = static_cast<int>(ws.dora[dora_emitted++]);
                    if (di >= 0 && di < kTileTypesWithRed) {
                        const u32 tb = static_cast<u32>(clamp_int(disc_cnt / 12, 0, 7));
                        push(0U, kPubEvDoraReveal, static_cast<u32>(di), any_rii, tb, 0U);
                    }
                }
            } else {
                // Fallback for synthetic test States constructed without action_history.
                for (int d = 0; d < ws.n_dora; ++d) {
                    const int di = static_cast<int>(ws.dora[d]);
                    if (di >= 0 && di < kTileTypesWithRed) {
                        push(0U, kPubEvDoraReveal, static_cast<u32>(di), 0U, 0U, 0U);
                    }
                }
                int max_dc = 0;
                for (int p = 0; p < kPlayers; ++p) {
                    if (static_cast<int>(ws.dc[p]) > max_dc) {
                        max_dc = static_cast<int>(ws.dc[p]);
                    }
                }
                u32 any_rii = 0U;
                for (int s = 0; s < max_dc && s < kMaxRiverTiles; ++s) {
                    const u32 tb = static_cast<u32>(clamp_int(s / 3, 0, 7));
                    for (int off = 0; off < kPlayers; ++off) {
                        const int p = (ws.dealer + off) & 3;
                        if (s >= static_cast<int>(ws.dc[p])) {
                            continue;
                        }
                        const u16 rv = ws.river[p][s];
                        const int tile = river_tile(rv);
                        if (tile < 0) {
                            continue;
                        }
                        const u32 rel = static_cast<u32>((p - ws.actor + kPlayers) & 3);
                        if (river_is_riichi(rv)) {
                            push(rel, kPubEvRiichi, static_cast<u32>(tile), any_rii, tb, 0U);
                            any_rii = 1U;
                        }
                        const u32 kd = river_is_tsumogiri(rv) ? kPubEvDiscTsumo : kPubEvDiscTed;
                        push(rel, kd, static_cast<u32>(tile), any_rii, tb, 0U);
                    }
                }
                for (int off = 0; off < kPlayers; ++off) {
                    const int p = (ws.dealer + off) & 3;
                    const u32 rel = static_cast<u32>((p - ws.actor + kPlayers) & 3);
                    const int mcp = static_cast<int>(ws.mc[p]);
                    for (int m = 0; m < mcp && m < kMaxMelds; ++m) {
                        const u16 mw = ws.melds[p][m];
                        if (meld_is_empty(mw)) {
                            continue;
                        }
                        const int tf = meld_target_type(mw);
                        const u32 t37 = static_cast<u32>(meld_target_tile(mw));
                        u32 kd = kPubEvPon;
                        u32 lo = static_cast<u32>(tf);
                        if (meld_is_chi(mw)) {
                            kd = kPubEvChi;
                            lo =
                                static_cast<u32>(clamp_int(tf - chi_index(meld_action(mw)), 0, 33));
                        } else if (meld_is_closed_kan(mw)) {
                            kd = kPubEvAnkan;
                        } else if (meld_is_added_kan(mw)) {
                            kd = kPubEvKakan;
                        } else if (meld_is_kan(mw)) {
                            kd = kPubEvDaiminkan;
                        }
                        push(rel, kd, t37, any_rii, 7U, lo);
                    }
                }
            }
            if (views.out_event_lens != nullptr) {
                views.out_event_lens[game] = n_ev;
            }
        }
    }
    __syncwarp();

    // 4. Populate tile rows 0..33 cols 64..95 via 4 packed 16-byte uint4 stores (8x fewer store txns!).
    for (int f = lane; f < kTileTypes; f += 32) {
        u16 c64[3];
        u16 c67[3];
        u16 c70[6];
        u16 c76[3];
        u16 c79[6];
        u16 c85[6];
        u16 c91[3];
#pragma unroll
        for (int o = 0; o < 3; ++o) {
            c64[o] = f2bf(static_cast<float>(ws.opp_disc_cnt[o][f]) * 0.25F);
            const int fs = static_cast<int>(ws.opp_first_slot[o][f]);
            c67[o] =
                f2bf(fs >= 0 ? clamp01(1.0F - __fdiv_rn(static_cast<float>(fs), 18.0F)) : 0.0F);
            c70[2 * o] = f2bf(clamp01(static_cast<float>(ws.opp_pr_ted[o][f]) * 0.25F));
            c70[2 * o + 1] = f2bf(clamp01(static_cast<float>(ws.opp_pr_tsumo[o][f]) * 0.25F));
            c76[o] = f2bf(ws.opp_red5[o][f] != 0U ? 1.0F : 0.0F);
            c79[2 * o] = f2bf(clamp01(static_cast<float>(ws.uncalled_cnt[o][f]) * 0.25F));
            const u8 ma = ws.uncalled_min_age[o][f];
            c79[2 * o + 1] =
                f2bf(ma == 255U ? 0.0F : clamp01(1.0F - __fdiv_rn(static_cast<float>(ma), 18.0F)));
            const int rf = static_cast<int>(ws.opp_riichi_decl[o]);
            float is_outer = 0.0F;
            float is_matagi = 0.0F;
            if (rf >= 0 && rf < 27 && f < 27 && (rf / 9) == (f / 9)) {
                const int rr = rf % 9;
                const int fr = f % 9;
                const int diff = fr - rr;
                if ((rr <= 4 && fr < rr) || (rr >= 4 && fr > rr)) {
                    is_outer = 1.0F;
                }
                if (diff == -2 || diff == -1 || diff == 1 || diff == 2) {
                    is_matagi = 1.0F;
                }
            }
            c85[2 * o] = f2bf(is_outer);
            c85[2 * o + 1] = f2bf(is_matagi);
            c91[o] = f2bf(ws.opp_pc_disc[o][f] != 0U ? 1.0F : 0.0F);
        }
        const u16 c94 = f2bf(
            (ws.opp_pc_disc[0][f] | ws.opp_pc_disc[1][f] | ws.opp_pc_disc[2][f]) ? 1.0F : 0.0F
        );
        const u16 c95 = f2bf(v72_detail::is_green_face(f) ? 1.0F : 0.0F);
        auto* r4 = reinterpret_cast<uint4*>(dst72 + f * kTokenWidthV72 + 64);
        r4[0] = make_uint4(
            pack2(c64[0], c64[1]),
            pack2(c64[2], c67[0]),
            pack2(c67[1], c67[2]),
            pack2(c70[0], c70[1])
        );
        r4[1] = make_uint4(
            pack2(c70[2], c70[3]),
            pack2(c70[4], c70[5]),
            pack2(c76[0], c76[1]),
            pack2(c76[2], c79[0])
        );
        r4[2] = make_uint4(
            pack2(c79[1], c79[2]),
            pack2(c79[3], c79[4]),
            pack2(c79[5], c85[0]),
            pack2(c85[1], c85[2])
        );
        r4[3] = make_uint4(
            pack2(c85[3], c85[4]),
            pack2(c85[5], c91[0]),
            pack2(c91[1], c91[2]),
            pack2(c94, c95)
        );
    }

    // 5. Finalize seat cols 61..64 (river streak stats) on lanes 0..3.
    if (lane < kPlayers) {
        const int p = (ws.actor + lane) & 3;
        u16* r = dst72 + (kTileTypes + lane) * kTokenWidthV72;
        r[61] = f2bf(clamp01(__fdiv_rn(static_cast<float>(ws.ts_streak[p]), 18.0F)));
        r[62] = f2bf(clamp01(__fdiv_rn(static_cast<float>(ws.pc_streak[p]), 18.0F)));
        r[63] = f2bf(clamp01(__fdiv_rn(static_cast<float>(ws.pr_push[p]), 6.0F)));
        r[64] = f2bf(clamp01(__fdiv_rn(static_cast<float>(ws.red5_disc[p]), 3.0F)));
    }
}

struct alignas(16) PrivWarpScratch {
    u64 cw[kPlayers];
    u8 hand[kPlayers][kTileTypes];
    u8 hand_red_mask[kPlayers];
    u8 wall_bag[kTileTypes];
    u8 unseen_bag[kTileTypes];  // live wall + unseen dead wall (exact match to search/B-Net!)
    u8 wall_red_mask;
    u8 unseen_red_mask;
    u8 dora_mult[kTileTypes];
    u8 ura_mult[kTileTypes];
    u8 mc[kPlayers];
    u8 furiten[kPlayers];
    int actor;
    int wall_rem;
    int unseen_rem;
    int wall_red5;
    int hero_deal_in;
    int total_opp_tenpai;
};

template <bool kFromFast>
__global__ void __launch_bounds__(kV72BlockThreads, 4) v72_wire_extend_priv_kernel(
    fast::DeviceBatch batch,
    const State* __restrict__ states,
    Tables tables,
    PacketV72Config cfg,
    PacketV72PrivViews views
) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int game = static_cast<int>(blockIdx.x) * kV72WarpsPerBlock + warp_in_blk;
    if (game >= cfg.games) {
        return;
    }

    __shared__ PrivWarpScratch s_all[kV72WarpsPerBlock];
    PrivWarpScratch& ws = s_all[warp_in_blk];

    // 1. Copy public [39, 96] -> priv [39, 104] cols 0..95 & zero cols 96..103 using ALL 32 lanes!
    u16* dst104 = nullptr;
    if (views.out_priv72_bf16 != nullptr) {
        const u16* src96 = views.tok_v72_bf16 + static_cast<std::size_t>(game) * kTokenFloatsV72;
        dst104 = views.out_priv72_bf16 + static_cast<std::size_t>(game) * kPrivTokenFloatsV72;
        const auto* src96_u4 = reinterpret_cast<const uint4*>(src96);
        auto* dst104_u4 = reinterpret_cast<uint4*>(dst104);
        const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);
        for (int idx = lane; idx < kTokenCountV72 * 13; idx += 32) {
            const int row = idx / 13;
            const int c4 = idx - row * 13;
            dst104_u4[idx] = (c4 < 12) ? src96_u4[row * 12 + c4] : z4;
        }
    }

    // 2. Load hidden hands, unordered live wall bag, ura-dora, furiten, and exact waits.
    for (int f = lane; f < kTileTypes; f += 32) {
        ws.wall_bag[f] = 0U;
        ws.unseen_bag[f] = 0U;
        ws.dora_mult[f] = 0U;
        ws.ura_mult[f] = 0U;
    }
    __syncwarp();

    if constexpr (kFromFast) {
        if (lane < kPlayers) {
            const int p = lane;
            const u32 hm = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandM0 + p)];
            const u32 hp = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandP0 + p)];
            const u32 hs = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandS0 + p)];
            const u32 hz = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandZ0 + p)];
            for (int r = 0; r < 9; ++r) {
                ws.hand[p][r] = static_cast<u8>((hm >> static_cast<u32>(r * 3)) & 7U);
                ws.hand[p][9 + r] = static_cast<u8>((hp >> static_cast<u32>(r * 3)) & 7U);
                ws.hand[p][18 + r] = static_cast<u8>((hs >> static_cast<u32>(r * 3)) & 7U);
            }
            for (int h = 0; h < 7; ++h) {
                ws.hand[p][27 + h] = static_cast<u8>((hz >> static_cast<u32>(h * 3)) & 7U);
            }
            ws.hand_red_mask[p] = static_cast<u8>((hz >> 21U) & 7U);
            ws.mc[p] = static_cast<u8>((hz >> 24U) & 7U);
            u64 cw = fast::fast_can_win_mask(tables, hm, hp, hs, hz);
            if (ws.mc[p] == 0U) {
                cw |= kokushi_wait_mask_v72(hm, hp, hs, hz);
            }
            ws.cw[p] = cw;
        }
        if (lane == 0) {
            const u32 f0 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kFlags0)];
            const u32 f1 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kFlags1)];
            const u32 rp = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kRoundPack)];
            ws.actor = static_cast<int>((f1 >> 8U) & 3U);
            for (int p = 0; p < kPlayers; ++p) {
                ws.furiten[p] =
                    (((f0 >> static_cast<u32>(16 + p)) | (f0 >> static_cast<u32>(20 + p))) & 1U)
                    ? 1U
                    : 0U;
            }
            const int nd = static_cast<int>(static_cast<i8>(rp & 0xFFU));
            const int ld = static_cast<int>(static_cast<i8>((rp >> 8U) & 0xFFU));
            const int n_dora =
                clamp_int(1 + static_cast<int>((rp >> 24U) & 7U), 1, kMaxDoraIndicators);
            int total_kans = 0;
            for (int p = 0; p < kPlayers; ++p) {
                const u32 hz_p =
                    batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandZ0 + p)];
                total_kans += static_cast<int>((hz_p >> 27U) & 7U);
            }
            if (total_kans > kMaxKansPerRound) {
                total_kans = kMaxKansPerRound;
            }
            ws.wall_rem = clamp_int(nd - ld + 1, 0, 70);
            int wred = 0;
            u8 wrm = 0U;
            u8 urm = 0U;
            int urem = 0;
            const u8* dk = batch.deck + fast::deck_idx(game, 0);
            const int hi_ix = (dk[kDeckPerSeatFlagOff] != 0U) ? kFirstDrawIndex : nd;
            for (int ix = 0; ix <= hi_ix && ix < kPhysicalTiles; ++ix) {
                const bool is_rev_dora = (ix & 1) == 1 && ix <= kFirstDoraIndicatorIndex &&
                    ix >= kFirstDoraIndicatorIndex - 2 * (n_dora - 1);
                const bool is_drawn_rinshan =
                    ix >= kRinshanIndex && ix < kRinshanIndex + total_kans;
                if (is_rev_dora || is_drawn_rinshan) {
                    continue;
                }
                const int tile = static_cast<int>(dk[ix]);
                if (tile >= 0 && tile < kTileTypesWithRed) {
                    ws.unseen_bag[to_tile_type(tile)] += 1U;
                    ++urem;
                    if (is_red_tile(tile)) {
                        urm |= static_cast<u8>(1U << static_cast<u32>(tile - 34));
                    }
                    if (ix >= ld) {
                        ws.wall_bag[to_tile_type(tile)] += 1U;
                        if (is_red_tile(tile)) {
                            ++wred;
                            wrm |= static_cast<u8>(1U << static_cast<u32>(tile - 34));
                        }
                    }
                }
            }
            ws.wall_red5 = wred;
            ws.wall_red_mask = wrm;
            ws.unseen_red_mask = urm;
            ws.unseen_rem = urem;
            const fast::ColdMeta& cm = batch.cold[game];
            for (int d = 0; d < n_dora; ++d) {
                const int di = static_cast<int>(cm.dora_indicators[d]);
                if (di >= 0 && di < kTileTypesWithRed) {
                    ws.dora_mult[v72_detail::dora_next_face(to_tile_type(di))] += 1U;
                }
                if (!cfg.privq_factorization_a) {
                    const int ui = static_cast<int>(cm.ura_dora_indicators[d]);
                    if (ui >= 0 && ui < kTileTypesWithRed) {
                        ws.ura_mult[v72_detail::dora_next_face(to_tile_type(ui))] += 1U;
                    }
                }
            }
        }
    } else {
        const State& st = states[game];
        if (lane < kPlayers) {
            const int p = lane;
            u32 hm = 0U;
            u32 hp = 0U;
            u32 hs = 0U;
            u32 hz = 0U;
            u32 sm = 0U;
            u32 sp = 0U;
            u32 ss = 0U;
            for (int r = 0; r < 9; ++r) {
                const u32 cm = static_cast<u32>(st.players.hand[p][r]);
                const u32 cp = static_cast<u32>(st.players.hand[p][9 + r]);
                const u32 cs = static_cast<u32>(st.players.hand[p][18 + r]);
                ws.hand[p][r] = static_cast<u8>(cm);
                ws.hand[p][9 + r] = static_cast<u8>(cp);
                ws.hand[p][18 + r] = static_cast<u8>(cs);
                hm |= cm << static_cast<u32>(r * 3);
                hp |= cp << static_cast<u32>(r * 3);
                hs |= cs << static_cast<u32>(r * 3);
                sm += cm;
                sp += cp;
                ss += cs;
            }
            for (int h = 0; h < 7; ++h) {
                const u32 cz = static_cast<u32>(st.players.hand[p][27 + h]);
                ws.hand[p][27 + h] = static_cast<u8>(cz);
                hz |= cz << static_cast<u32>(h * 3);
            }
            ws.hand_red_mask[p] = static_cast<u8>(
                ((st.players.hand_with_red[p][34] > 0) ? 1U : 0U) |
                ((st.players.hand_with_red[p][35] > 0) ? 2U : 0U) |
                ((st.players.hand_with_red[p][36] > 0) ? 4U : 0U)
            );
            ws.mc[p] = static_cast<u8>(st.players.meld_counts[p]);
            ws.furiten[p] = is_furiten(st.players, p) ? 1U : 0U;
            const u32 hm_p = hm | (sm << 27U);
            const u32 hp_p = hp | (sp << 27U);
            const u32 hs_p = hs | (ss << 27U);
            u64 cw = fast::fast_can_win_mask(tables, hm_p, hp_p, hs_p, hz);
            if (ws.mc[p] == 0U) {
                cw |= kokushi_wait_mask_v72(hm_p, hp_p, hs_p, hz);
            }
            ws.cw[p] = cw;
        }
        if (lane == 0) {
            ws.actor = static_cast<int>(st.current_player);
            const int ld = static_cast<int>(st.round.last_deck_ix);
            const int nd = static_cast<int>(st.round.next_deck_ix);
            const int n_dora =
                clamp_int(1 + static_cast<int>(st.round.n_kan_doras), 1, kMaxDoraIndicators);
            int total_kans = 0;
            for (int p = 0; p < kPlayers; ++p) {
                total_kans += static_cast<int>(st.players.n_kan[p]);
            }
            if (total_kans > kMaxKansPerRound) {
                total_kans = kMaxKansPerRound;
            }
            ws.wall_rem = clamp_int(nd - ld + 1, 0, 70);
            int wred = 0;
            u8 wrm = 0U;
            u8 urm = 0U;
            int urem = 0;
            const int hi_ix = (st.round.per_seat_queues != 0U) ? kFirstDrawIndex : nd;
            for (int ix = 0; ix <= hi_ix && ix < kPhysicalTiles; ++ix) {
                const bool is_rev_dora = (ix & 1) == 1 && ix <= kFirstDoraIndicatorIndex &&
                    ix >= kFirstDoraIndicatorIndex - 2 * (n_dora - 1);
                const bool is_drawn_rinshan =
                    ix >= kRinshanIndex && ix < kRinshanIndex + total_kans;
                if (is_rev_dora || is_drawn_rinshan) {
                    continue;
                }
                const int tile = static_cast<int>(st.round.deck[ix]);
                if (tile >= 0 && tile < kTileTypesWithRed) {
                    ws.unseen_bag[to_tile_type(tile)] += 1U;
                    ++urem;
                    if (is_red_tile(tile)) {
                        urm |= static_cast<u8>(1U << static_cast<u32>(tile - 34));
                    }
                    if (ix >= ld) {
                        ws.wall_bag[to_tile_type(tile)] += 1U;
                        if (is_red_tile(tile)) {
                            ++wred;
                            wrm |= static_cast<u8>(1U << static_cast<u32>(tile - 34));
                        }
                    }
                }
            }
            ws.wall_red5 = wred;
            ws.wall_red_mask = wrm;
            ws.unseen_red_mask = urm;
            ws.unseen_rem = urem;
            for (int d = 0; d < n_dora; ++d) {
                const int di = static_cast<int>(st.round.dora_indicators[d]);
                if (di >= 0 && di < kTileTypesWithRed) {
                    ws.dora_mult[v72_detail::dora_next_face(to_tile_type(di))] += 1U;
                }
                if (!cfg.privq_factorization_a) {
                    const int ui = static_cast<int>(st.round.ura_dora_indicators[d]);
                    if (ui >= 0 && ui < kTileTypesWithRed) {
                        ws.ura_mult[v72_detail::dora_next_face(to_tile_type(ui))] += 1U;
                    }
                }
            }
        }
    }
    __syncwarp();

    const int actor = ws.actor;
    if (dst104 != nullptr) {
        if (lane == 0) {
            int hdi = 0;
            for (int f = 0; f < kTileTypes; ++f) {
                const bool any_w =
                    (((ws.cw[(actor + 1) & 3] | ws.cw[(actor + 2) & 3] | ws.cw[(actor + 3) & 3]) >>
                      static_cast<u32>(f)) &
                     1ULL) != 0ULL;
                if (any_w) {
                    hdi += static_cast<int>(ws.hand[actor][f]);
                }
            }
            ws.hero_deal_in = hdi;
            ws.total_opp_tenpai = (ws.cw[(actor + 1) & 3] != 0ULL ? 1 : 0) +
                (ws.cw[(actor + 2) & 3] != 0ULL ? 1 : 0) + (ws.cw[(actor + 3) & 3] != 0ULL ? 1 : 0);
        }
        __syncwarp();

        // 3. Tile rows 0..33 cols 96..103 via single packed 16-byte uint4 store (8x fewer store txns!).
        const bool fact_a = cfg.privq_factorization_a;
        for (int f = lane; f < kTileTypes; f += 32) {
            const int o0 = (actor + 1) & 3;
            const int o1 = (actor + 2) & 3;
            const int o2 = (actor + 3) & 3;
            const u16 h0 = f2bf(static_cast<float>(ws.hand[o0][f]) * 0.25F);
            const u16 h1 = f2bf(static_cast<float>(ws.hand[o1][f]) * 0.25F);
            const u16 h2 = f2bf(static_cast<float>(ws.hand[o2][f]) * 0.25F);
            const u8 bag_f = fact_a ? ws.unseen_bag[f] : ws.wall_bag[f];
            const u16 wb = f2bf(static_cast<float>(bag_f) * 0.25F);
            const u16 w0 = f2bf(((ws.cw[o0] >> static_cast<u32>(f)) & 1ULL) != 0ULL ? 1.0F : 0.0F);
            const u16 w1 = f2bf(((ws.cw[o1] >> static_cast<u32>(f)) & 1ULL) != 0ULL ? 1.0F : 0.0F);
            const u16 w2 = f2bf(((ws.cw[o2] >> static_cast<u32>(f)) & 1ULL) != 0ULL ? 1.0F : 0.0F);
            const u16 ur =
                fact_a ? static_cast<u16>(0U) : f2bf(static_cast<float>(ws.ura_mult[f]) * 0.25F);
            *reinterpret_cast<uint4*>(dst104 + f * kPrivTokenWidthV72 + 96) =
                make_uint4(pack2(h0, h1), pack2(h2, wb), pack2(w0, w1), pack2(w2, ur));
        }

        // 4. Opponent seat rows 35..37 cols 96..103 (lanes 0..2 in parallel!).
        if (lane < 3) {
            const int o = lane;
            const int op = (actor + 1 + o) & 3;
            u16* r = dst104 + (35 + o) * kPrivTokenWidthV72;
            const int opp_sh = opp_shanten_dev(tables, ws.hand[op], static_cast<int>(ws.mc[op]));
            int opp_dora = 0;
            int ura_cnt = 0;
            int wait_live = 0;
            const u64 wm = ws.cw[op];
            for (int f = 0; f < kTileTypes; ++f) {
                opp_dora += static_cast<int>(ws.hand[op][f]) * static_cast<int>(ws.dora_mult[f]);
                if (!fact_a) {
                    ura_cnt += static_cast<int>(ws.hand[op][f]) * static_cast<int>(ws.ura_mult[f]);
                }
                if (((wm >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                    wait_live += static_cast<int>(fact_a ? ws.unseen_bag[f] : ws.wall_bag[f]);
                }
            }
            const int red_cnt = __popc(static_cast<u32>(ws.hand_red_mask[op]) & 7U);
            r[96] = f2bf(clamp01(__fdiv_rn(static_cast<float>(opp_sh), 7.0F)));
            r[97] = f2bf(clamp01(static_cast<float>(wait_live) * (1.0F / 32.0F)));
            r[98] = f2bf(wm != 0ULL ? 1.0F : 0.0F);
            r[99] = f2bf(ws.furiten[op] != 0U ? 1.0F : 0.0F);
            r[100] = f2bf(clamp01(__fdiv_rn(static_cast<float>(red_cnt), 3.0F)));
            r[101] = f2bf(clamp01(static_cast<float>(opp_dora) * 0.125F));
            r[102] = fact_a ? static_cast<u16>(0U)
                            : f2bf(clamp01(static_cast<float>(ura_cnt) * 0.125F));
            r[103] = f2bf(clamp01(__fdiv_rn(static_cast<float>(ws.hero_deal_in), 14.0F)));
        }

        // 5. Hero seat row 34 & Match row 38 cols 96..103 on lane 3.
        if (lane == 3) {
            u16* r34 = dst104 + 34 * kPrivTokenWidthV72;
            u16* r38 = dst104 + 38 * kPrivTokenWidthV72;
            const int red5_cnt =
                fact_a ? __popc(static_cast<u32>(ws.unseen_red_mask) & 7U) : ws.wall_red5;
            r34[96] = f2bf(clamp01(__fdiv_rn(static_cast<float>(ws.hero_deal_in), 14.0F)));
            r34[100] = f2bf(__fdiv_rn(static_cast<float>(ws.total_opp_tenpai), 3.0F));
            r38[96] = f2bf(clamp01(__fdiv_rn(static_cast<float>(red5_cnt), 3.0F)));
            r38[97] = f2bf(__fdiv_rn(static_cast<float>(ws.total_opp_tenpai), 3.0F));
            r38[98] = f2bf(__fdiv_rn(static_cast<float>(ws.wall_rem), 70.0F));
        }
    }

    // 6. Optional unified [4, 37] B1_CD1 exact hidden ownership targets {Opp1, Opp2, Opp3, Wall}.
    if (views.out_b1_cd1_4x37 != nullptr) {
        float* b1 = views.out_b1_cd1_4x37 + static_cast<std::size_t>(game) * 4U * 37U;
        float* cs = (views.out_b1_col_sums_37 != nullptr)
            ? (views.out_b1_col_sums_37 + static_cast<std::size_t>(game) * 37U)
            : nullptr;
        for (int f37 = lane; f37 < 37; f37 += 32) {
            float col_tot = 0.0F;
            for (int z = 0; z < 4; ++z) {
                float cnt = 0.0F;
                if (f37 < 34) {
                    const int is_five = (f37 == 4) ? 0 : ((f37 == 13) ? 1 : ((f37 == 22) ? 2 : -1));
                    if (z < 3) {
                        const int op = (actor + 1 + z) & 3;
                        int raw = static_cast<int>(ws.hand[op][f37]);
                        if (is_five >= 0 &&
                            ((ws.hand_red_mask[op] >> static_cast<u32>(is_five)) & 1U)) {
                            raw = (raw > 0) ? (raw - 1) : 0;
                        }
                        cnt = static_cast<float>(raw);
                    } else {
                        // Unified unseen wall + unseen dead wall (matches search & B-Net!)
                        int raw = static_cast<int>(ws.unseen_bag[f37]);
                        if (is_five >= 0 &&
                            ((ws.unseen_red_mask >> static_cast<u32>(is_five)) & 1U)) {
                            raw = (raw > 0) ? (raw - 1) : 0;
                        }
                        cnt = static_cast<float>(raw);
                    }
                } else {
                    const u32 rb = static_cast<u32>(f37 - 34);
                    if (z < 3) {
                        const int op = (actor + 1 + z) & 3;
                        cnt = ((ws.hand_red_mask[op] >> rb) & 1U) ? 1.0F : 0.0F;
                    } else {
                        cnt = ((ws.unseen_red_mask >> rb) & 1U) ? 1.0F : 0.0F;
                    }
                }
                b1[z * 37 + f37] = cnt;
                col_tot += cnt;
            }
            if (cs != nullptr) {
                cs[f37] = col_tot;
            }
        }
        if (views.out_b1_row_sums_4 != nullptr && lane < 4) {
            float rs = 0.0F;
            if (lane < 3) {
                const int op = (actor + 1 + lane) & 3;
                for (int f = 0; f < kTileTypes; ++f) {
                    rs += static_cast<float>(ws.hand[op][f]);
                }
            } else {
                rs = static_cast<float>(ws.unseen_rem);
            }
            views.out_b1_row_sums_4[static_cast<std::size_t>(game) * 4U + lane] = rs;
        }
    }
}

}  // namespace

void launch_packet_v72_public_state(
    const State* states,
    const PacketV72Config& cfg,
    const PacketV72PublicViews& views,
    void* stream
) {
    const unsigned int blocks =
        (static_cast<unsigned int>(cfg.games) + kV72WarpsPerBlock - 1U) / kV72WarpsPerBlock;
    if (blocks == 0U) {
        return;
    }
    v72_wire_extend_public_kernel<false>
        <<<blocks, kV72BlockThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            fast::DeviceBatch{},
            states,
            cfg,
            views
        );
}

void launch_packet_v72_public_fast(
    const fast::DeviceBatch& batch,
    const PacketV72Config& cfg,
    const PacketV72PublicViews& views,
    void* stream
) {
    const unsigned int blocks =
        (static_cast<unsigned int>(cfg.games) + kV72WarpsPerBlock - 1U) / kV72WarpsPerBlock;
    if (blocks == 0U) {
        return;
    }
    v72_wire_extend_public_kernel<true>
        <<<blocks, kV72BlockThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            batch,
            nullptr,
            cfg,
            views
        );
}

namespace {
thread_local bool g_tls_privq_factorization_a = false;
}  // namespace

bool get_packet_v72_priv_factorization_a_tls() noexcept {
    return g_tls_privq_factorization_a;
}

void set_packet_v72_priv_factorization_a_tls(bool enabled) noexcept {
    g_tls_privq_factorization_a = enabled;
}

void launch_packet_v72_priv_state(
    const State* states,
    Tables tables,
    const PacketV72Config& cfg,
    const PacketV72PrivViews& views,
    void* stream
) {
    const unsigned int blocks =
        (static_cast<unsigned int>(cfg.games) + kV72WarpsPerBlock - 1U) / kV72WarpsPerBlock;
    if (blocks == 0U) {
        return;
    }
    PacketV72Config eff_cfg = cfg;
    eff_cfg.privq_factorization_a = cfg.privq_factorization_a || cfg.meta.privq_factorization_a ||
        g_tls_privq_factorization_a;
    v72_wire_extend_priv_kernel<false>
        <<<blocks, kV72BlockThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            fast::DeviceBatch{},
            states,
            tables,
            eff_cfg,
            views
        );
}

void launch_packet_v72_priv_fast(
    const fast::DeviceBatch& batch,
    Tables tables,
    const PacketV72Config& cfg,
    const PacketV72PrivViews& views,
    void* stream
) {
    const unsigned int blocks =
        (static_cast<unsigned int>(cfg.games) + kV72WarpsPerBlock - 1U) / kV72WarpsPerBlock;
    if (blocks == 0U) {
        return;
    }
    PacketV72Config eff_cfg = cfg;
    eff_cfg.privq_factorization_a = cfg.privq_factorization_a || cfg.meta.privq_factorization_a ||
        g_tls_privq_factorization_a;
    v72_wire_extend_priv_kernel<true>
        <<<blocks, kV72BlockThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            batch,
            nullptr,
            tables,
            eff_cfg,
            views
        );
}

}  // namespace mahcu::cuda_detail
