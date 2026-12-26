// Zero-spill warp-cooperative Hydra3 v7.2 [39, 128] public wire, PublicEventV72[<=72],
// stem-privileged [39, 144] wire, and [4, 37] B1_CD1 target kernels.
// 1 warp/game, 8 warps/CTA (__launch_bounds__(256, 4)) for extend kernels + gated 1-warp/game
// 4 warps/CTA (__launch_bounds__(128, 2)) Stage 2B offered-win, dama-yaku & claim-lookahead
// kernel; STACK: 0 on sm_90a & sm_120a.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "fast_state.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/packet_v72.hpp"
#include "mahcu/river.hpp"
#include "mahcu/s3_tiebreak.hpp"
#include "mahcu/swar_hand.hpp"
#include "mahcu/unseen_pool.hpp"
#include "mahcu/v72_wire_features_v2.hpp"

namespace mahcu::cuda_detail {
namespace {

constexpr int kV72WarpsPerBlock = 8;
constexpr unsigned int kV72BlockThreads = static_cast<unsigned int>(kV72WarpsPerBlock * 32);
constexpr int kV72Stage2BWarps = 4;
constexpr unsigned int kV72Stage2BThreads = static_cast<unsigned int>(kV72Stage2BWarps * 32);
constexpr unsigned int kV72FullWarpMask = 0xFFFFFFFFU;
constexpr int kV72Stage2BIntStride = 35;  // gcd(35, 32) = 1 -> zero SMEM bank conflicts
constexpr int kV72Stage2BHandStride = 40;
constexpr int kV72Stage2BDoraStride = 36;

__device__ __forceinline__ int stage2b_clamp_i32(int v, int lo, int hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

// Branchless O(1) bit-select: returns the bit index (0..63) of the `k`-th set bit in `mask`
// (0-indexed; requires 0 <= k < popcll(mask)). Compacts <=14 active faces (including Hatsu=32,
// Chun=33) into 1 single 32-lane parallel warp wave with zero 2nd-wave stragglers.
__device__ __forceinline__ int stage2b_select_bit64(u64 mask, int k) noexcept {
    int rem = k;
    int bit = 0;
    const u32 lo32 = static_cast<u32>(mask);
    int c = __popc(lo32);
    u32 m32 = lo32;
    if (rem >= c) {
        rem -= c;
        bit += 32;
        m32 = static_cast<u32>(mask >> 32U);
    }
    c = __popc(m32 & 0xFFFFU);
    if (rem >= c) {
        rem -= c;
        bit += 16;
        m32 >>= 16U;
    }
    c = __popc(m32 & 0xFFU);
    if (rem >= c) {
        rem -= c;
        bit += 8;
        m32 >>= 8U;
    }
    c = __popc(m32 & 0xFU);
    if (rem >= c) {
        rem -= c;
        bit += 4;
        m32 >>= 4U;
    }
    c = __popc(m32 & 0x3U);
    if (rem >= c) {
        rem -= c;
        bit += 2;
        m32 >>= 2U;
    }
    if (rem >= static_cast<int>(m32 & 1U)) {
        bit += 1;
    }
    return bit;
}

__device__ __forceinline__ u16 f2bf(float v) noexcept {
    return __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

__device__ __forceinline__ float clamp01(float x) noexcept {
    return fminf(1.0F, fmaxf(0.0F, x));
}

__device__ __forceinline__ u32 pack2(u16 lo, u16 hi) noexcept {
    return static_cast<u32>(lo) | (static_cast<u32>(hi) << 16U);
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
    u64 passed_mask[3];
    u64 own_disc_mask[kPlayers];
    u64 post_riichi_disc[kPlayers];
    u64 pf_ted_mask[kPlayers];
    u64 early_soto[3];
    u64 genbutsu_full[3];
    u64 dora_mask;
    i32 score[kPlayers];
    i32 honba;
    int actor;
    int dealer;
    int round;
    int kyotaku;
    int wall_rem;
    int n_dora;
    int round_step;
    int last_player;
    int target;
    u16 river[kPlayers][kMaxRiverTiles];  // 192 B
    u16 melds[kPlayers][kMaxMelds];  // 32 B
    i16 riichi_step[kPlayers];
    u8 opp_disc_cnt[3][kTileTypes];  // 102 B
    i8 opp_first_slot[3][kTileTypes];  // 102 B
    u8 opp_pr_ted[3][kTileTypes];  // 102 B
    u8 opp_pr_tsumo[3][kTileTypes];  // 102 B
    u8 opp_red5[3][kTileTypes];  // 102 B
    u8 opp_pc_disc[3][kTileTypes];  // 102 B
    u8 uncalled_cnt[3][kTileTypes];  // 102 B
    u8 uncalled_min_age[3][kTileTypes];  // 102 B
    u8 seen[kTileTypes];  // 34 B
    u8 suit_disc_cnt[kPlayers][4];  // 16 B
    i8 opp_riichi_decl[3];
    i8 dora[kMaxDoraIndicators];
    i8 seat_wind[kPlayers];
    i8 init_wind[kPlayers];
    i8 riichi_disc_slot[kPlayers];
    u8 dc[kPlayers];
    u8 mc[kPlayers];
    u8 open_mc[kPlayers];
    u8 n_kan[kPlayers];
    u8 riichi[kPlayers];
    u8 concealed[kPlayers];
    u8 ts_streak[kPlayers];
    u8 pc_streak[kPlayers];
    u8 pr_push[kPlayers];
    u8 red5_disc[kPlayers];
    u8 r_idx[kPlayers];
    u8 first_pr_slot[kPlayers];
    u8 seen_call[kPlayers];
    u8 streak_done[kPlayers];
    u8 pc_tsumo_streak[kPlayers];
    u8 has_pf_ted[kPlayers];
    u8 ev_m_idx[kPlayers];
    u8 kan_declared;
    u8 can_after_kan;
    u8 hero_is_tenpai_now;
    u8 round_limit;
    u8 active_nonpub;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
constexpr int kV72PubExtendMinBlocks = 3;  // CUDA 13.5 sm_120a needs ~68 regs -> STACK: 0
#else
constexpr int kV72PubExtendMinBlocks = 4;  // sm_90a / sm_80 stays 64 regs, 4 CTAs/SM
#endif

template <bool kFromFast>
__global__ void
__launch_bounds__(kV72BlockThreads, kV72PubExtendMinBlocks) v72_wire_extend_public_kernel(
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

    // 1. Copy base v7.1 [39, 64] -> v7.2 [39, 128] cols 0..63 & zero cols 64..127 using ALL 32 lanes!
    const u16* src71 = views.tok_v71_bf16 + static_cast<std::size_t>(game) * kTokenFloatsV71;
    u16* dst72 = views.out_tok72_bf16 + static_cast<std::size_t>(game) * kTokenFloatsV72;
    const auto* src71_u4 = reinterpret_cast<const uint4*>(src71);
    auto* dst72_u4 = reinterpret_cast<uint4*>(dst72);
    const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);
    constexpr int kPubU4 = kTokenWidthV72 / 8;  // 16
    for (int idx = lane; idx < kTokenCountV72 * kPubU4; idx += 32) {
        const int row = idx / kPubU4;
        const int c4 = idx - row * kPubU4;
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
            ws.last_player = static_cast<int>((f1 >> 12U) & 7U) - 1;
            ws.target = static_cast<int>((f1 >> 21U) & 0x3FU) - 1;
            ws.kan_declared = static_cast<u8>((f1 >> 28U) & 1U);
            ws.can_after_kan = static_cast<u8>((f1 >> 29U) & 1U);
            ws.round = static_cast<int>(cm.round);
            ws.round_limit = static_cast<u8>(cm.round_limit >= 0 ? cm.round_limit : 0);
            ws.active_nonpub =
                (src71[38 * kTokenWidthV71 + 63] == 0U && (((rp >> 28U) & 3U) == 0U)) ? 1U : 0U;
            ws.kyotaku = static_cast<int>(cm.kyotaku);
            ws.honba = cm.honba;
            const int nd = static_cast<int>(static_cast<i8>(rp & 0xFFU));
            const int ld = static_cast<int>(static_cast<i8>((rp >> 8U) & 0xFFU));
            ws.wall_rem = clamp_int(nd - ld + 1, 0, 70);
            ws.n_dora = clamp_int(1 + static_cast<int>((rp >> 24U) & 7U), 1, kMaxDoraIndicators);
            ws.round_step =
                clamp_int(static_cast<int>((rp >> 16U) & 0xFFU), 0, kActionHistoryLength);
            u64 dmask = 0ULL;
            for (int d = 0; d < kMaxDoraIndicators; ++d) {
                ws.dora[d] = cm.dora_indicators[d];
                if (d < ws.n_dora && ws.dora[d] >= 0 && ws.dora[d] < kTileTypesWithRed) {
                    dmask |= 1ULL << static_cast<u32>(
                                 v72_detail::dora_next_face(to_tile_type(ws.dora[d]))
                             );
                }
            }
            ws.dora_mask = dmask;
            for (int p = 0; p < kPlayers; ++p) {
                const u32 hz = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandZ0 + p)];
                ws.score[p] = cm.score[p];
                ws.init_wind[p] = cm.init_wind[p];
                ws.seat_wind[p] = cm.seat_wind[p];
                ws.dc[p] = static_cast<u8>((dm >> static_cast<u32>(p * 5)) & 31U);
                ws.mc[p] = static_cast<u8>((hz >> 24U) & 7U);
                ws.n_kan[p] = static_cast<u8>((hz >> 27U) & 7U);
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
            ws.last_player = static_cast<int>(st.round.last_player);
            ws.target = static_cast<int>(st.round.target);
            ws.kan_declared = st.round.kan_declared ? 1U : 0U;
            ws.can_after_kan = st.round.can_after_kan ? 1U : 0U;
            ws.round = static_cast<int>(st.round.round);
            ws.round_limit = static_cast<u8>(st.round.round_limit >= 0 ? st.round.round_limit : 0);
            ws.active_nonpub =
                (src71[38 * kTokenWidthV71 + 63] == 0U && st.terminated == 0 && st.truncated == 0)
                ? 1U
                : 0U;
            ws.kyotaku = static_cast<int>(st.round.kyotaku);
            ws.honba = st.round.honba;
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
            u64 dmask = 0ULL;
            for (int d = 0; d < kMaxDoraIndicators; ++d) {
                ws.dora[d] = st.round.dora_indicators[d];
                if (d < ws.n_dora && ws.dora[d] >= 0 && ws.dora[d] < kTileTypesWithRed) {
                    dmask |= 1ULL << static_cast<u32>(
                                 v72_detail::dora_next_face(to_tile_type(ws.dora[d]))
                             );
                }
            }
            ws.dora_mask = dmask;
            for (int p = 0; p < kPlayers; ++p) {
                ws.score[p] = st.round.score[p];
                ws.init_wind[p] = st.round.init_wind[p];
                ws.seat_wind[p] = st.round.seat_wind[p];
                ws.dc[p] = static_cast<u8>(st.players.discard_counts[p]);
                ws.mc[p] = static_cast<u8>(st.players.meld_counts[p]);
                ws.n_kan[p] = static_cast<u8>(st.players.n_kan[p]);
                ws.riichi[p] = st.players.riichi[p] ? 1U : 0U;
                ws.concealed[p] = st.players.is_hand_concealed[p] ? 1U : 0U;
            }
        }
    }

    // Zero river analytics & load seen[0..33] + hero_is_tenpai_now from v7.1 base in parallel!
    const u16 bf_sh0 = f2bf(1.0F);
    bool lane_hero_tp = false;
    for (int f = lane; f < kTileTypes; f += 32) {
        const u16* r71 = src71 + f * kTokenWidthV71;
        ws.seen[f] =
            static_cast<u8>(static_cast<int>(v72_detail::bf16_bits_to_float(r71[4]) * 4.0F + 0.5F));
        if (r71[16] != 0U || r71[18] == bf_sh0) {
            lane_hero_tp = true;
        }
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
    const u32 hero_tp_ballot = __ballot_sync(0xFFFFFFFFU, lane_hero_tp);
    if (lane == 0) {
        ws.hero_is_tenpai_now = (hero_tp_ballot != 0U) ? 1U : 0U;
    }
    if (lane < 3) {
        ws.opp_riichi_decl[lane] = -1;
        ws.passed_mask[lane] = 0ULL;
        ws.early_soto[lane] = 0ULL;
    }
    if (lane < kPlayers) {
        ws.own_disc_mask[lane] = 0ULL;
        ws.post_riichi_disc[lane] = 0ULL;
        ws.pf_ted_mask[lane] = 0ULL;
        ws.riichi_disc_slot[lane] = -1;
        ws.riichi_step[lane] = -1;
        ws.first_pr_slot[lane] = 255U;
        ws.open_mc[lane] = 0U;
        ws.seen_call[lane] = 0U;
        ws.streak_done[lane] = 0U;
        ws.pc_tsumo_streak[lane] = 0U;
        ws.has_pf_ted[lane] = 0U;
        for (int s = 0; s < 4; ++s) {
            ws.suit_disc_cnt[lane][s] = 0U;
        }
    }
    __syncwarp();

    // 3a. Single backward scan of action_history[0..round_step-1] on lane 0 (SMEM arrays -> STACK: 0!).
    // Computes exact per-seat causal first_pr_slot[0..3] (B-2a: captures same-turn ippatsu pushes and
    // Pon/Chi-desynchronized rivers) alongside passed_mask, riichi_step, post_riichi_disc, and pf_ted.
    if (lane == 0) {
        for (int p = 0; p < kPlayers; ++p) {
            ws.r_idx[p] = ws.dc[p];
        }
        u32 passed_done = 0U;
        u64 seen_discs = 0ULL;
        const int actor = ws.actor;
        const bool claim_disc_win =
            (ws.target >= 0 && ws.kan_declared == 0U && ws.last_player >= 0 &&
             ws.last_player < kPlayers);
        const int claim_last_p = claim_disc_win ? ws.last_player : -1;
        const int claim_dist_actor = claim_disc_win ? ((actor - claim_last_p) & 3) : 0;
        bool found_hist_riichi = false;
        for (int stp = ws.round_step - 1; stp >= 0; --stp) {
            int a = 0;
            int act = 0;
            int tg = -1;
            if constexpr (kFromFast) {
                const u16 w = batch.history[fast::aosoa_idx(game, kActionHistoryLength, stp)];
                a = static_cast<int>((w >> 9U) & 3U);
                act = static_cast<int>(w & 0x7FU);
                tg = static_cast<int>((w >> 7U) & 3U) - 1;
            } else {
                const State& st = states[game];
                a = static_cast<int>(st.round.action_history[0][stp]);
                act = static_cast<int>(st.round.action_history[1][stp]) & 0x7F;
                tg = static_cast<int>(st.round.action_history[2][stp]);
            }
            if (a < 0 || a >= kPlayers) {
                continue;
            }
            const bool is_disc = (act >= 0 && act < kTileTypesWithRed) || act == kActionTsumogiri;
            const bool is_call =
                (act >= kActionPon && act <= kActionChiRRed) || is_self_kan_action(act);
            if (is_disc) {
                int tile = -1;
                bool is_tsumo = (tg == 1 || act == kActionTsumogiri);
                if (ws.r_idx[a] > 0U) {
                    const u8 slot = static_cast<u8>(ws.r_idx[a] - 1U);
                    ws.r_idx[a] = slot;
                    if (static_cast<int>(slot) < kMaxRiverTiles) {
                        const u16 rv = ws.river[a][slot];
                        tile = river_tile(rv);
                        if (tile >= 0) {
                            is_tsumo = river_is_tsumogiri(rv);
                        }
                    }
                }
                if (tile < 0 && act >= 0 && act < kTileTypesWithRed) {
                    tile = act;
                }
                const bool is_live_claim_disc =
                    claim_disc_win && (stp == ws.round_step - 1) && (a == claim_last_p);
                if (a != actor) {
                    const int o_a = (a - actor + 3) & 3;
                    passed_done |= 1U << static_cast<u32>(o_a);
                }
                if (tile >= 0 && tile < kTileTypesWithRed) {
                    const int face = to_tile_type(tile);
                    const u64 fbit = 1ULL << static_cast<u32>(face);
#pragma unroll
                    for (int o = 0; o < 3; ++o) {
                        if (((passed_done >> static_cast<u32>(o)) & 1U) == 0U) {
                            if (is_live_claim_disc) {
                                const int op = (actor + 1 + o) & 3;
                                const int dist_op = (op - claim_last_p) & 3;
                                if (dist_op > 0 && dist_op < claim_dist_actor) {
                                    ws.passed_mask[o] |= fbit;
                                }
                            } else {
                                ws.passed_mask[o] |= fbit;
                            }
                        }
                    }
                    if (!is_live_claim_disc) {
                        seen_discs |= fbit;
                    }
                    if (ws.seen_call[a] == 0U) {
                        if (is_tsumo) {
                            if (ws.streak_done[a] == 0U) {
                                ws.pc_tsumo_streak[a] += 1U;
                            }
                        } else {
                            ws.streak_done[a] = 1U;
                            ws.has_pf_ted[a] = 1U;
                            ws.pf_ted_mask[a] |= fbit;
                        }
                    }
                }
            } else if (is_call) {
                if (a != actor) {
                    const int o_a = (a - actor + 3) & 3;
                    passed_done |= 1U << static_cast<u32>(o_a);
                }
                ws.seen_call[a] = 1U;
                ws.streak_done[a] = 1U;
            } else if (act == kActionRiichi) {
                if (ws.riichi_step[a] < 0) {
                    ws.riichi_step[a] = static_cast<i16>(stp);
                    ws.post_riichi_disc[a] = seen_discs;
                }
                found_hist_riichi = true;
#pragma unroll
                for (int q = 0; q < kPlayers; ++q) {
                    ws.first_pr_slot[q] = static_cast<u8>(ws.r_idx[q] + ((q == a) ? 1U : 0U));
                }
            }
        }
        if (!found_hist_riichi) {
            int best_rt = 255;
            int best_off = kPlayers;
            for (int off = 0; off < kPlayers; ++off) {
                const int p = (ws.dealer + off) & 3;
                const int dcp = static_cast<int>(ws.dc[p]);
                for (int s = 0; s < dcp && s < kMaxRiverTiles; ++s) {
                    if (river_is_riichi(ws.river[p][s])) {
                        if (s < best_rt) {
                            best_rt = s;
                            best_off = off;
                        }
                        break;
                    }
                }
            }
            if (best_rt < 255) {
                for (int off = 0; off < kPlayers; ++off) {
                    const int p = (ws.dealer + off) & 3;
                    ws.first_pr_slot[p] =
                        static_cast<u8>((off > best_off) ? best_rt : (best_rt + 1));
                }
            }
        }
    }
    __syncwarp();

    // 3b. Scan all 4 players' per-player river stats + open_mc in PARALLEL on lanes 0..3!
    if (lane < kPlayers) {
        const int rel = lane;
        const int p = (ws.actor + rel) & 3;
        const int dcp = static_cast<int>(ws.dc[p]);
        const int mcp = static_cast<int>(ws.mc[p]);
        const int fpr = static_cast<int>(ws.first_pr_slot[p]);
        int omc = 0;
        for (int m = 0; m < mcp && m < kMaxMelds; ++m) {
            const u16 mw = ws.melds[p][m];
            if (!meld_is_empty(mw) && !meld_is_closed_kan(mw)) {
                ++omc;
            }
        }
        ws.open_mc[p] = static_cast<u8>(omc);
        int last_ted = -1;
        int pr_push = 0;
        int red_disc = 0;
        u64 own_m = 0ULL;
        u64 esoto = 0ULL;
        int sc0 = 0;
        int sc1 = 0;
        int sc2 = 0;
        int sc3 = 0;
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
            own_m |= 1ULL << static_cast<u32>(f);
            if (f < 9) {
                ++sc0;
            } else if (f < 18) {
                ++sc1;
            } else if (f < 27) {
                ++sc2;
            } else {
                ++sc3;
            }
            if (rii) {
                ws.riichi_disc_slot[p] = static_cast<i8>(s);
            }
            if (!tsumo) {
                last_ted = s;
            }
            if (red) {
                ++red_disc;
            }
            if (s >= fpr && !tsumo) {
                ++pr_push;
            }
            if (rel >= 1) {
                const int o = rel - 1;
                ws.opp_disc_cnt[o][f] += 1U;
                if (ws.opp_first_slot[o][f] < 0) {
                    ws.opp_first_slot[o][f] = static_cast<i8>(s);
                }
                if (s < 6 && f < 27 && (ws.riichi[p] != 0U || omc >= 2)) {
                    const int rd = f % 9;
                    const int base = f - rd;
                    if (rd == 2) {
                        esoto |= (3ULL << static_cast<u32>(base));
                    } else if (rd == 3) {
                        esoto |= (7ULL << static_cast<u32>(base));
                    } else if (rd == 5) {
                        esoto |= (7ULL << static_cast<u32>(base + 6));
                    } else if (rd == 6) {
                        esoto |= (3ULL << static_cast<u32>(base + 7));
                    }
                }
                if (s >= fpr) {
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
        ws.own_disc_mask[p] = own_m;
        ws.suit_disc_cnt[p][0] = static_cast<u8>(sc0);
        ws.suit_disc_cnt[p][1] = static_cast<u8>(sc1);
        ws.suit_disc_cnt[p][2] = static_cast<u8>(sc2);
        ws.suit_disc_cnt[p][3] = static_cast<u8>(sc3);
        if (rel >= 1) {
            ws.early_soto[rel - 1] = esoto;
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

    if (views.out_events_u32 != nullptr) {
        const int ev_cap = (cfg.max_events > 1) ? cfg.max_events : kMaxEventsV72;
        u32* ev_dst = views.out_events_u32 +
            static_cast<std::size_t>(game) * static_cast<std::size_t>(ev_cap);
        for (int i = lane; i < ev_cap; i += 32) {
            ev_dst[i] = 0U;
        }
        __syncwarp();
        if (lane == 0) {
            int n_ev = 0;
            // Preserves initial dora indicator at slot 0 and keeps the most recent (ev_cap - 1)
            // chronological events whenever a round exceeds ev_cap events (never dropping late melds).
            auto push = [&](u32 rs, u32 kd, u32 t37, u32 pr, u32 tb, u32 lo) {
                const u32 packed = (rs & 3U) | ((kd & 15U) << 2U) | ((t37 & 63U) << 6U) |
                    ((pr & 1U) << 12U) | ((tb & 7U) << 13U) | ((lo & 63U) << 16U);
                if (n_ev < ev_cap) {
                    ev_dst[n_ev++] = packed;
                } else {
                    for (int k = 1; k + 1 < ev_cap; ++k) {
                        ev_dst[k] = ev_dst[k + 1];
                    }
                    ev_dst[ev_cap - 1] = packed;
                }
            };
            if (ws.round_step > 0) {
                if (ws.n_dora > 0 && ws.dora[0] >= 0 && ws.dora[0] < kTileTypesWithRed) {
                    push(0U, kPubEvDoraReveal, static_cast<u32>(ws.dora[0]), 0U, 0U, 0U);
                }
                int dora_emitted = 1;
                for (int p = 0; p < kPlayers; ++p) {
                    ws.ev_m_idx[p] = 0U;
                }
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
                            const int mi = static_cast<int>(ws.ev_m_idx[p]);
                            const int scan_lim = (mi < mc) ? mi : mc;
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
                            const int mi = static_cast<int>(ws.ev_m_idx[p]);
                            if (mi < static_cast<int>(ws.mc[p]) && mi < kMaxMelds) {
                                const u16 mw = ws.melds[p][mi];
                                ws.ev_m_idx[p] = static_cast<u8>(mi + 1);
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

    // Finalize post-call mask & genbutsu_full on lanes 0..3 before tile/seat/match stores.
    if (lane < kPlayers) {
        if (ws.open_mc[lane] == 0U) {
            ws.pc_tsumo_streak[lane] = 0U;
            ws.has_pf_ted[lane] = 0U;
            ws.pf_ted_mask[lane] = 0ULL;
        }
    }
    if (lane < 3) {
        const int op = (ws.actor + 1 + lane) & 3;
        ws.genbutsu_full[lane] = ws.own_disc_mask[op] |
            ((ws.riichi[op] != 0U) ? ws.post_riichi_disc[op] : 0ULL) | ws.passed_mask[lane];
    }
    __syncwarp();

    // 4. Populate tile rows 0..33 cols 64..111 via 6 packed 16-byte uint4 stores!
    // Emit r4[0..1], r4[2..3], r4[4], r4[5] sequentially to keep peak live regs well below 64 (STACK: 0!).
    for (int f = lane; f < kTileTypes; f += 32) {
        auto* r4 = reinterpret_cast<uint4*>(dst72 + f * kTokenWidthV72 + 64);
        {
            const u16 c64_0 = f2bf(static_cast<float>(ws.opp_disc_cnt[0][f]) * 0.25F);
            const u16 c64_1 = f2bf(static_cast<float>(ws.opp_disc_cnt[1][f]) * 0.25F);
            const u16 c64_2 = f2bf(static_cast<float>(ws.opp_disc_cnt[2][f]) * 0.25F);
            const int fs0 = static_cast<int>(ws.opp_first_slot[0][f]);
            const int fs1 = static_cast<int>(ws.opp_first_slot[1][f]);
            const int fs2 = static_cast<int>(ws.opp_first_slot[2][f]);
            const u16 c67_0 =
                f2bf(fs0 >= 0 ? clamp01(1.0F - __fdiv_rn(static_cast<float>(fs0), 18.0F)) : 0.0F);
            const u16 c67_1 =
                f2bf(fs1 >= 0 ? clamp01(1.0F - __fdiv_rn(static_cast<float>(fs1), 18.0F)) : 0.0F);
            const u16 c67_2 =
                f2bf(fs2 >= 0 ? clamp01(1.0F - __fdiv_rn(static_cast<float>(fs2), 18.0F)) : 0.0F);
            const u16 c70_0 = f2bf(clamp01(static_cast<float>(ws.opp_pr_ted[0][f]) * 0.25F));
            const u16 c70_1 = f2bf(clamp01(static_cast<float>(ws.opp_pr_tsumo[0][f]) * 0.25F));
            r4[0] = make_uint4(
                pack2(c64_0, c64_1),
                pack2(c64_2, c67_0),
                pack2(c67_1, c67_2),
                pack2(c70_0, c70_1)
            );
        }
        {
            const u16 c70_2 = f2bf(clamp01(static_cast<float>(ws.opp_pr_ted[1][f]) * 0.25F));
            const u16 c70_3 = f2bf(clamp01(static_cast<float>(ws.opp_pr_tsumo[1][f]) * 0.25F));
            const u16 c70_4 = f2bf(clamp01(static_cast<float>(ws.opp_pr_ted[2][f]) * 0.25F));
            const u16 c70_5 = f2bf(clamp01(static_cast<float>(ws.opp_pr_tsumo[2][f]) * 0.25F));
            const u16 c76_0 = f2bf(ws.opp_red5[0][f] != 0U ? 1.0F : 0.0F);
            const u16 c76_1 = f2bf(ws.opp_red5[1][f] != 0U ? 1.0F : 0.0F);
            const u16 c76_2 = f2bf(ws.opp_red5[2][f] != 0U ? 1.0F : 0.0F);
            const u16 c79_0 = f2bf(clamp01(static_cast<float>(ws.uncalled_cnt[0][f]) * 0.25F));
            r4[1] = make_uint4(
                pack2(c70_2, c70_3),
                pack2(c70_4, c70_5),
                pack2(c76_0, c76_1),
                pack2(c76_2, c79_0)
            );
        }
        {
            auto outer_matagi = [&](int o, u16& out_o, u16& out_m) {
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
                out_o = f2bf(is_outer);
                out_m = f2bf(is_matagi);
            };
            const u8 ma0 = ws.uncalled_min_age[0][f];
            const u8 ma1 = ws.uncalled_min_age[1][f];
            const u8 ma2 = ws.uncalled_min_age[2][f];
            const u16 c79_1 = f2bf(
                ma0 == 255U ? 0.0F : clamp01(1.0F - __fdiv_rn(static_cast<float>(ma0), 18.0F))
            );
            const u16 c79_2 = f2bf(clamp01(static_cast<float>(ws.uncalled_cnt[1][f]) * 0.25F));
            const u16 c79_3 = f2bf(
                ma1 == 255U ? 0.0F : clamp01(1.0F - __fdiv_rn(static_cast<float>(ma1), 18.0F))
            );
            const u16 c79_4 = f2bf(clamp01(static_cast<float>(ws.uncalled_cnt[2][f]) * 0.25F));
            const u16 c79_5 = f2bf(
                ma2 == 255U ? 0.0F : clamp01(1.0F - __fdiv_rn(static_cast<float>(ma2), 18.0F))
            );
            u16 c85_0 = 0U;
            u16 c85_1 = 0U;
            u16 c85_2 = 0U;
            u16 c85_3 = 0U;
            u16 c85_4 = 0U;
            u16 c85_5 = 0U;
            outer_matagi(0, c85_0, c85_1);
            outer_matagi(1, c85_2, c85_3);
            r4[2] = make_uint4(
                pack2(c79_1, c79_2),
                pack2(c79_3, c79_4),
                pack2(c79_5, c85_0),
                pack2(c85_1, c85_2)
            );
            outer_matagi(2, c85_4, c85_5);
            const u16 c91_0 = f2bf(ws.opp_pc_disc[0][f] != 0U ? 1.0F : 0.0F);
            const u16 c91_1 = f2bf(ws.opp_pc_disc[1][f] != 0U ? 1.0F : 0.0F);
            const u16 c91_2 = f2bf(ws.opp_pc_disc[2][f] != 0U ? 1.0F : 0.0F);
            const u16 c94 = f2bf(
                (ws.opp_pc_disc[0][f] | ws.opp_pc_disc[1][f] | ws.opp_pc_disc[2][f]) ? 1.0F : 0.0F
            );
            const u16 c95 = f2bf(v72_detail::is_green_face(f) ? 1.0F : 0.0F);
            r4[3] = make_uint4(
                pack2(c85_3, c85_4),
                pack2(c85_5, c91_0),
                pack2(c91_1, c91_2),
                pack2(c94, c95)
            );
        }

        const u64 fbit = 1ULL << static_cast<u32>(f);
        {
            const u16 c96 = f2bf((ws.passed_mask[0] & fbit) != 0ULL ? 1.0F : 0.0F);
            const u16 c97 = f2bf((ws.passed_mask[1] & fbit) != 0ULL ? 1.0F : 0.0F);
            const u16 c98 = f2bf((ws.passed_mask[2] & fbit) != 0ULL ? 1.0F : 0.0F);
            float adj_kabe = 0.0F;
            float no_chance = 0.0F;
            float one_chance = 0.0F;
            float pf_danger = 0.0F;
            if (f < 27) {
                const int r = f % 9;
                int n_sh = 0;
                int sum_sc = 0;
                if (r >= 2) {
                    ++n_sh;
                    const u8 s1 = ws.seen[f - 2];
                    const u8 s2 = ws.seen[f - 1];
                    sum_sc += (s1 >= 4U || s2 >= 4U) ? 2 : ((s1 >= 3U || s2 >= 3U) ? 1 : 0);
                }
                if (r <= 6) {
                    ++n_sh;
                    const u8 s1 = ws.seen[f + 1];
                    const u8 s2 = ws.seen[f + 2];
                    sum_sc += (s1 >= 4U || s2 >= 4U) ? 2 : ((s1 >= 3U || s2 >= 3U) ? 1 : 0);
                }
                adj_kabe = __fdiv_rn(static_cast<float>(sum_sc), static_cast<float>(2 * n_sh));
                if (r <= 2 || r >= 6) {
                    int k_min = 4;
                    if (r >= 2) {
                        const int s_lo = static_cast<int>(ws.seen[f - 2]);
                        const int s_hi = static_cast<int>(ws.seen[f - 1]);
                        const int b = (s_lo > s_hi) ? s_lo : s_hi;
                        if (b < k_min) {
                            k_min = b;
                        }
                    }
                    if (r >= 1 && r <= 7) {
                        const int s_lo = static_cast<int>(ws.seen[f - 1]);
                        const int s_hi = static_cast<int>(ws.seen[f + 1]);
                        const int b = (s_lo > s_hi) ? s_lo : s_hi;
                        if (b < k_min) {
                            k_min = b;
                        }
                    }
                    if (r <= 6) {
                        const int s_lo = static_cast<int>(ws.seen[f + 1]);
                        const int s_hi = static_cast<int>(ws.seen[f + 2]);
                        const int b = (s_lo > s_hi) ? s_lo : s_hi;
                        if (b < k_min) {
                            k_min = b;
                        }
                    }
                    no_chance = (k_min >= 4) ? 1.0F : 0.0F;
                    one_chance = (k_min == 3) ? 1.0F : 0.0F;
                }
                u64 adj_m = 0ULL;
                if (r >= 2) {
                    adj_m |= 1ULL << static_cast<u32>(f - 2);
                }
                if (r >= 1) {
                    adj_m |= 1ULL << static_cast<u32>(f - 1);
                }
                if (r <= 7) {
                    adj_m |= 1ULL << static_cast<u32>(f + 1);
                }
                if (r <= 6) {
                    adj_m |= 1ULL << static_cast<u32>(f + 2);
                }
                int pf_cnt = 0;
                const int a_loc = ws.actor;
#pragma unroll
                for (int o = 0; o < 3; ++o) {
                    const int op = (a_loc + 1 + o) & 3;
                    if (ws.open_mc[op] > 0U && (ws.pf_ted_mask[op] & adj_m) != 0ULL) {
                        ++pf_cnt;
                    }
                }
                pf_danger = __fdiv_rn(static_cast<float>(pf_cnt), 3.0F);
            } else {
                const u8 sf = ws.seen[f];
                adj_kabe = (sf >= 3U) ? 1.0F : ((sf == 2U) ? 0.5F : 0.0F);
            }
            const u64 soto = ws.early_soto[0] | ws.early_soto[1] | ws.early_soto[2];
            r4[4] = make_uint4(
                pack2(c96, c97),
                pack2(c98, f2bf(adj_kabe)),
                pack2(f2bf(no_chance), f2bf(one_chance)),
                pack2(f2bf((soto & fbit) != 0ULL ? 1.0F : 0.0F), f2bf(pf_danger))
            );
        }

        {
            const u16* r71 = src71 + f * kTokenWidthV71;
            const u16 sh0_b = f2bf(1.0F);
            const u16 sh1_b = f2bf(__fdiv_rn(6.0F, 7.0F));
            float v104 = 0.0F;
            if (r71[16] != 0U && ws.seen[f] < 4U) {
                v104 = 1.0F;
            } else if (r71[24] != 0U) {
                if (r71[18] == sh0_b) {
                    v104 = 1.0F;
                } else if (r71[18] == sh1_b) {
                    v104 = 0.5F;
                }
            }
            const u16 c104 = f2bf(v104);
            const u16 c105 = r71[22];
            const u16 c106 = f2bf(clamp01(v72_detail::bf16_bits_to_float(r71[24])));

            float dora_prox = 0.0F;
            const u64 dm = ws.dora_mask;
            if ((dm & fbit) != 0ULL) {
                dora_prox = 1.0F;
            } else if (f < 27) {
                const int r = f % 9;
                const bool lo = (r > 0) && ((dm & (1ULL << static_cast<u32>(f - 1))) != 0ULL);
                const bool hi = (r < 8) && ((dm & (1ULL << static_cast<u32>(f + 1))) != 0ULL);
                if (lo || hi) {
                    dora_prox = 0.5F;
                }
            }
            const u16 c107 = f2bf(dora_prox);

            float max_suji_d = 0.0F;
            const int a_loc = ws.actor;
#pragma unroll
            for (int o = 0; o < 3; ++o) {
                const int op = (a_loc + 1 + o) & 3;
                if (ws.riichi[op] == 0U && ws.open_mc[op] < 2U) {
                    continue;
                }
                const u64 gm = ws.genbutsu_full[o];
                float d = 0.0F;
                if ((gm & fbit) != 0ULL) {
                    d = 0.0F;
                } else if (f >= 27) {
                    const int sf = static_cast<int>(ws.seen[f]);
                    d = (sf >= 4) ? 0.0F : ((sf == 3) ? 0.15F : ((sf == 2) ? 0.5F : 1.0F));
                } else {
                    const int r = f % 9;
                    const int b = f - r;
                    if (r <= 2) {
                        d = ((gm >> static_cast<u32>(b + r + 3)) & 1ULL) != 0ULL ? 0.25F : 1.0F;
                    } else if (r >= 6) {
                        d = ((gm >> static_cast<u32>(b + r - 3)) & 1ULL) != 0ULL ? 0.25F : 1.0F;
                    } else {
                        const bool lo = ((gm >> static_cast<u32>(b + r - 3)) & 1ULL) != 0ULL;
                        const bool hi = ((gm >> static_cast<u32>(b + r + 3)) & 1ULL) != 0ULL;
                        d = (lo && hi) ? 0.25F : ((lo || hi) ? 0.5F : 1.0F);
                    }
                }
                if (d > max_suji_d) {
                    max_suji_d = d;
                }
            }
            r4[5] =
                make_uint4(pack2(c104, c105), pack2(c106, c107), pack2(f2bf(max_suji_d), 0U), 0U);
        }
    }

    const int actor = ws.actor;
    const int next_draw_seat =
        (ws.target >= 0 && ws.last_player >= 0) ? ((ws.last_player + 1) & 3) : ((actor + 1) & 3);
    const int hero_draws_left = (ws.wall_rem + 3 - ((actor - next_draw_seat) & 3)) / 4;
    const float hero_draws_norm = clamp01(__fdiv_rn(static_cast<float>(hero_draws_left), 18.0F));

    // 5a. Seat rows 34..37 melds + open-yaku signals (lanes 0..3).
    if (lane < kPlayers) {
        const int rel = lane;
        const int p = (actor + rel) & 3;
        const int rw = (ws.round / 4) & 3;
        const int sw = static_cast<int>(ws.seat_wind[p]);
        const int mcp = static_cast<int>(ws.mc[p]);
        const int omc = static_cast<int>(ws.open_mc[p]);
        u16* r = dst72 + (kTileTypes + rel) * kTokenWidthV72;
        r[61] = f2bf(clamp01(__fdiv_rn(static_cast<float>(ws.ts_streak[p]), 18.0F)));
        r[62] = f2bf(clamp01(__fdiv_rn(static_cast<float>(ws.pc_streak[p]), 18.0F)));
        r[63] = f2bf(clamp01(__fdiv_rn(static_cast<float>(ws.pr_push[p]), 6.0F)));
        r[64] = f2bf(clamp01(__fdiv_rn(static_cast<float>(ws.red5_disc[p]), 3.0F)));

        int yak_melds = 0;
        int dw_yak_han = 0;
        bool tan_ok = true;
        int smask = 0;
        bool has_honor_meld = false;
        int n_chi = 0;
        int n_pon_kan = 0;
        int chi_pos_sum = 0;
        for (int m = 0; m < kMaxMelds; ++m) {
            const int c0 = 65 + m * 6;
            if (m >= mcp || meld_is_empty(ws.melds[p][m])) {
                continue;
            }
            const u16 mw = ws.melds[p][m];
            const int tf = meld_target_type(mw);
            const bool is_chi_m = meld_is_chi(mw);
            const float kv = is_chi_m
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
            } else {
                has_honor_meld = true;
            }
            if (is_chi_m) {
                ++n_chi;
                chi_pos_sum += chi_index(meld_action(mw)) + 1;
            } else {
                ++n_pon_kan;
            }
            if (tf >= 31 || (tf >= 27 && ((tf - 27) == rw || (tf - 27) == sw))) {
                ++yak_melds;
            }
            if (tf >= 31 && tf <= 33) {
                ++dw_yak_han;
            } else if (tf >= 27 && tf < 31) {
                if ((tf - 27) == rw) {
                    ++dw_yak_han;
                }
                if ((tf - 27) == sw) {
                    ++dw_yak_han;
                }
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

        const int dcp = static_cast<int>(ws.dc[p]);
        const int s0 = static_cast<int>(ws.suit_disc_cnt[p][0]);
        const int s1 = static_cast<int>(ws.suit_disc_cnt[p][1]);
        const int s2 = static_cast<int>(ws.suit_disc_cnt[p][2]);
        const int suited_discs = s0 + s1 + s2;
        float other_suit_ratio = 0.0F;
        if (dcp > 0 && n_suits <= 1) {
            int keep_cnt = 0;
            if (n_suits == 1) {
                keep_cnt = ((smask & 1) != 0) ? s0 : (((smask & 2) != 0) ? s1 : s2);
            } else {
                keep_cnt = min(s0, min(s1, s2));
            }
            other_suit_ratio =
                __fdiv_rn(static_cast<float>(suited_discs - keep_cnt), static_cast<float>(dcp));
        }
        const float chinitsu_sig =
            ((omc >= 2 && n_suits == 1 && !has_honor_meld) ||
             (omc >= 1 && n_suits == 1 && !has_honor_meld && other_suit_ratio >= 0.70F))
            ? 1.0F
            : 0.0F;
        const float honitsu_sig =
            ((omc >= 2 && n_suits == 1 && has_honor_meld) ||
             (omc >= 1 && has_honor_meld && n_suits <= 1 && other_suit_ratio >= 0.65F))
            ? 1.0F
            : 0.0F;
        const float toitoi_sig =
            (omc >= 1 && n_chi == 0 && (omc >= 2 || n_pon_kan >= 1)) ? 1.0F : 0.0F;
        const float pc_tsumo_norm =
            omc > 0 ? clamp01(__fdiv_rn(static_cast<float>(ws.pc_tsumo_streak[p]), 12.0F)) : 0.0F;
        const float dw_yak_norm = clamp01(static_cast<float>(dw_yak_han) * 0.25F);

        if (rel == 0) {
            r[101] = f2bf(pc_tsumo_norm);
            r[102] = f2bf(dw_yak_norm);
            r[103] = f2bf(chinitsu_sig);
            r[104] = f2bf(honitsu_sig);
            r[105] = f2bf(toitoi_sig);
        } else {
            r[105] = f2bf(pc_tsumo_norm);
            r[106] = f2bf(dw_yak_norm);
            r[107] = f2bf(chinitsu_sig);
            r[108] = f2bf(honitsu_sig);
            r[109] = f2bf(toitoi_sig);
            r[110] = f2bf(
                n_chi > 0
                    ? __fdiv_rn(static_cast<float>(chi_pos_sum), 3.0F * static_cast<float>(n_chi))
                    : 0.0F
            );
            r[111] = f2bf((omc > 0 && ws.has_pf_ted[p] != 0U) ? 1.0F : 0.0F);
        }
    }
    // 5b. Hero cols 96..100,106..107 (lane 4) & Opp ScoreLadder + Riichi/Genbutsu cols 96..104 (lanes 5..7).
    if (lane == 4) {
        u16* r = dst72 + 34 * kTokenWidthV72;
        const int hrk = v72_detail::seat_rank_exact(ws.score, ws.init_wind, actor);
        float gap_ahead = 0.0F;
        float gap_behind = 0.0F;
#pragma unroll
        for (int q = 0; q < kPlayers; ++q) {
            const int qr = v72_detail::seat_rank_exact(ws.score, ws.init_wind, q);
            if (hrk > 0 && qr == hrk - 1) {
                gap_ahead =
                    clamp01(__fdiv_rn(static_cast<float>(ws.score[q] - ws.score[actor]), 300.0F));
            }
            if (hrk < 3 && qr == hrk + 1) {
                gap_behind =
                    clamp01(__fdiv_rn(static_cast<float>(ws.score[actor] - ws.score[q]), 300.0F));
            }
        }
        const float hero_live_w =
            clamp01(v72_detail::bf16_bits_to_float(src71[38 * kTokenWidthV71 + 55]));
        const bool hero_fur = (src71[34 * kTokenWidthV71 + 53] != 0U) ||
            (src71[34 * kTokenWidthV71 + 54] != 0U) || (src71[34 * kTokenWidthV71 + 55] != 0U);
        r[96] = f2bf(hero_draws_norm);
        r[97] = f2bf(__fdiv_rn(static_cast<float>(hrk), 3.0F));
        r[98] = f2bf(gap_ahead);
        r[99] = f2bf(gap_behind);
        r[100] = f2bf(hero_live_w);
        r[106] = f2bf(ws.hero_is_tenpai_now != 0U ? 1.0F : 0.0F);
        r[107] = f2bf(hero_fur ? 1.0F : 0.0F);
    }
    if (lane >= 5 && lane < 8) {
        const int o = lane - 5;
        const int p = (actor + 1 + o) & 3;
        u16* r = dst72 + (35 + o) * kTokenWidthV72;
        const auto sl = v72_detail::compute_score_ladder(
            ws.score,
            ws.init_wind,
            ws.dealer,
            ws.kyotaku,
            static_cast<int>(ws.honba),
            actor,
            p
        );
        r[96] = f2bf(__fdiv_rn(static_cast<float>(sl.by_direct_ron), 13.0F));
        r[97] = f2bf(__fdiv_rn(static_cast<float>(sl.by_other_ron), 13.0F));
        r[98] = f2bf(__fdiv_rn(static_cast<float>(sl.by_tsumo), 13.0F));
        r[99] = f2bf(__fdiv_rn(static_cast<float>(sl.passed_by_ron), 13.0F));
        r[100] = f2bf(__fdiv_rn(static_cast<float>(sl.passed_by_tsumo), 13.0F));

        const int rslot = static_cast<int>(ws.riichi_disc_slot[p]);
        const bool r_ok = (ws.riichi[p] != 0U) && rslot >= 0;
        r[101] = f2bf(r_ok ? clamp01(__fdiv_rn(static_cast<float>(rslot + 1), 18.0F)) : 0.0F);
        r[102] = f2bf(r_ok ? (river_is_tsumogiri(ws.river[p][rslot]) ? -1.0F : 1.0F) : 0.0F);
        const int rstp = static_cast<int>(ws.riichi_step[p]);
        r[103] = f2bf(
            (ws.riichi[p] != 0U && rstp >= 0)
                ? clamp01(__fdiv_rn(static_cast<float>(ws.round_step - rstp), 72.0F))
                : 0.0F
        );
        const int gcnt = v72_detail::popcnt64_v72(ws.genbutsu_full[o] & 0x3FFFFFFFFULL);
        r[104] = f2bf(__fdiv_rn(static_cast<float>(gcnt), 34.0F));
    }
    // 5c. Match row 38 cols 64..111 (lane 8, direct inline rule vector -> zero local stack arrays!).
    if (lane == 8) {
        u16* r = dst72 + 38 * kTokenWidthV72;
        r[64] = f2bf(cfg.meta.rule_meta.is_tenhou ? 1.0F : 0.0F);
        r[65] = f2bf(cfg.rules.enable_kiriage_mangan ? 1.0F : 0.0F);
        r[66] = f2bf(cfg.rules.enable_triple_ron_abort ? 1.0F : 0.0F);
        r[67] = f2bf(cfg.rules.enable_single_double_yakuman ? 1.0F : 0.0F);
        r[68] = f2bf(cfg.meta.rule_meta.raw_score_weight);
        r[69] = f2bf(cfg.meta.rule_meta.uma_norm[0]);
        r[70] = f2bf(cfg.meta.rule_meta.uma_norm[1]);
        r[71] = f2bf(cfg.meta.rule_meta.uma_norm[2]);
        r[72] = f2bf(cfg.meta.rule_meta.uma_norm[3]);
        r[73] = f2bf(cfg.meta.rule_meta.lobby_skill_tier);
        r[74] = f2bf(cfg.meta.rule_meta.era_year_norm);
        r[75] = f2bf(cfg.meta.rule_meta.human_vs_selfplay);
        r[76] = f2bf(cfg.rules.allow_double_ron ? 1.0F : 0.0F);
        r[77] = f2bf(cfg.rules.enable_tobi ? 1.0F : 0.0F);
        r[78] = f2bf(cfg.rules.enable_west_round ? 1.0F : 0.0F);
        r[79] = f2bf(cfg.rules.enable_agariyame ? 1.0F : 0.0F);
        r[80] = f2bf(cfg.rules.enable_special_abortive_draw ? 1.0F : 0.0F);
        const int lid = clamp_int(cfg.meta.lambda_id, 0, kLambdaChoicesV72 - 1);
        for (int i = 0; i < kLambdaChoicesV72; ++i) {
            r[81 + i] = 0U;
        }
        r[81 + lid] = f2bf(1.0F);
        r[86] = f2bf(fminf(1.5F, fmaxf(0.0F, __fdiv_rn(cfg.meta.lambda_val, 12.0F))));
        r[87] = f2bf(cfg.meta.rule_meta.era_year_norm);
        r[88] = f2bf(cfg.meta.rule_meta.lobby_skill_tier);
        r[89] = f2bf(__fdiv_rn(static_cast<float>(ws.wall_rem), 70.0F));
        r[90] = f2bf(clamp01(static_cast<float>(ws.kyotaku) * 0.125F));

        i32 sc0 = 0;
        i32 sc1 = 0;
        i32 sc2 = 0;
        i32 sc3 = 0;
        int dealer_rank = 0;
        int n_open_callers = 0;
        int total_kans = 0;
#pragma unroll
        for (int p = 0; p < kPlayers; ++p) {
            const int rk = v72_detail::seat_rank_exact(ws.score, ws.init_wind, p);
            if (rk == 0) {
                sc0 = ws.score[p];
            } else if (rk == 1) {
                sc1 = ws.score[p];
            } else if (rk == 2) {
                sc2 = ws.score[p];
            } else {
                sc3 = ws.score[p];
            }
            if (p == ws.dealer) {
                dealer_rank = rk;
            }
            if (ws.open_mc[p] > 0U) {
                ++n_open_callers;
            }
            total_kans += static_cast<int>(ws.n_kan[p]);
        }
        int max_opp_omc = 0;
        int opp_rii_cnt = 0;
        int min_opp_rt_slot = 999;
#pragma unroll
        for (int o = 0; o < 3; ++o) {
            const int op = (actor + 1 + o) & 3;
            const int om = static_cast<int>(ws.open_mc[op]);
            if (om > max_opp_omc) {
                max_opp_omc = om;
            }
            if (ws.riichi[op] != 0U) {
                ++opp_rii_cnt;
                const int rs = static_cast<int>(ws.riichi_disc_slot[op]);
                if (rs >= 0 && rs < min_opp_rt_slot) {
                    min_opp_rt_slot = rs;
                }
            }
        }
        const int r_idx = ws.round;
        r[96] = f2bf(hero_draws_norm);
        r[97] = f2bf((cfg.rules.enable_west_round && r_idx >= 7 && sc0 < 300) ? 1.0F : 0.0F);
        r[98] = f2bf((cfg.rules.enable_agariyame && r_idx >= 7 && dealer_rank == 0) ? 1.0F : 0.0F);
        r[99] = f2bf(static_cast<float>(n_open_callers) * 0.25F);
        r[100] = f2bf(clamp01(static_cast<float>(max_opp_omc) * 0.25F));
        r[101] = f2bf(__fdiv_rn(static_cast<float>(opp_rii_cnt), 3.0F));
        r[102] = f2bf(opp_rii_cnt > 0 ? 1.0F : 0.0F);
        r[103] = f2bf(
            min_opp_rt_slot < 999
                ? clamp01(__fdiv_rn(static_cast<float>(min_opp_rt_slot + 1), 18.0F))
                : 0.0F
        );
        r[104] = f2bf((ws.kan_declared != 0U || ws.can_after_kan != 0U) ? 1.0F : 0.0F);
        r[105] = f2bf(clamp01(static_cast<float>(total_kans) * 0.25F));
        r[106] = f2bf(fminf(2.0F, fmaxf(0.0F, __fdiv_rn(static_cast<float>(sc0 - sc3), 300.0F))));
        r[107] = f2bf(r_idx >= 7 ? 1.0F : 0.0F);
        r[108] = f2bf(r_idx >= 4 ? 1.0F : 0.0F);
        r[109] = f2bf((r_idx >= 7 && (sc2 - sc3) <= 80) ? 1.0F : 0.0F);
        r[110] = f2bf((r_idx >= 7 && (sc0 - sc1) <= 80) ? 1.0F : 0.0F);
    }
}

// Bit flags packed into Stage2BWarpScratch::flags (single 32-bit SMEM store on active warps).
constexpr u32 kS2bFlagActorRii = 1U << 0U;
constexpr u32 kS2bFlagActorConcealed = 1U << 1U;
constexpr u32 kS2bFlagCanTsumo = 1U << 2U;
constexpr u32 kS2bFlagCanRon = 1U << 3U;
constexpr u32 kS2bFlagCanPon = 1U << 4U;
constexpr u32 kS2bFlagCanPonRed = 1U << 5U;
constexpr u32 kS2bFlagCanChiL = 1U << 6U;
constexpr u32 kS2bFlagCanChiLRed = 1U << 7U;
constexpr u32 kS2bFlagCanChiM = 1U << 8U;
constexpr u32 kS2bFlagCanChiMRed = 1U << 9U;
constexpr u32 kS2bFlagCanChiR = 1U << 10U;
constexpr u32 kS2bFlagCanChiRRed = 1U << 11U;
constexpr u32 kS2bFlagNeedWin = 1U << 12U;
constexpr u32 kS2bFlagNeedClaim = 1U << 13U;
constexpr u32 kS2bFlagCheckTenpai = 1U << 14U;

// Per-warp SMEM staging for 1-warp/game v72_tenpai_dama_yaku_kernel (~2.1 KiB/warp, ~8.6 KiB/CTA).
// Keeps every dynamically indexed face34/hand37/omote_dora/claim array in SMEM so STACK == 0.
// Every member of union `u` is strictly trivial POD so raw_smem placement has zero non-trivial ctors.
struct alignas(16) Stage2BWarpScratch {
    int live_or_unseen[kV72Stage2BIntStride];
    u16 melds[kMaxMelds];
    i8 base_h37[kV72Stage2BHandStride];
    i8 omote_dora[kV72Stage2BDoraStride];
    DamaScoreCtxV72 sctx;
    u32 f0;
    u32 f1;
    u32 rp;
    u32 hm;
    u32 hp;
    u32 hs;
    u32 hz;
    u32 flags;
    int actor;
    int round_idx;
    int actor_sw;
    int actor_mc;
    int claim_target;
    int last_player;
    int unseen_total;
    u8 has_work;

    union {
        struct {
            int hero_full_face34[kV72Stage2BIntStride];
        } win;

        struct {
            i8 lane_h37[32][kV72Stage2BHandStride];
        } dama;

        struct {
            i8 lane_h37[32][kV72Stage2BHandStride];
            i8 slot_h37[kV72Stage2BHandStride];
            u32 s_plus[kV72Stage2BIntStride];
            u16 claim_melds[kMaxMelds];
            u8 claim_tile_uke[kV72Stage2BDoraStride];
            u8 best_tile_sh[kV72Stage2BDoraStride];
            int bc[4];
            int dc[4];
            stage2b_detail::Stage2BShDp32 bd[4];
            stage2b_detail::Stage2BShDp32 bd01;
            stage2b_detail::Stage2BShDp32 bd23;
            stage2b_detail::Stage2BShDp32 bm_no[4];
            stage2b_detail::Stage2BShDp32 dd[4];
            stage2b_detail::Stage2BShDp32 dd01;
            stage2b_detail::Stage2BShDp32 dd23;
            stage2b_detail::Stage2BShDp32 dm_no[4];
            float slot_sh_gain[4];
            float slot_uke_norm[4];
            float slot_yaku_ready[4];
            u64 best_pon_mask;
            u64 best_chi_mask;
            int base_sh;
            int best_chi_sh;
            int best_chi_uke;
            float best_chi_yaku;
        } claim;
    } u;
};

static_assert(sizeof(Stage2BWarpScratch) % 16U == 0U, "Stage2BWarpScratch 16B alignment");
static_assert(
    static_cast<std::size_t>(kV72Stage2BWarps) * sizeof(Stage2BWarpScratch) <= 16U * 1024U,
    "Stage2BWarpScratch must fit cleanly with high L1 residency"
);

// Warp-cooperative exact equivalent of compute_v72_claim_lookahead (bit-exact with CPU, STACK: 0).
// Parallelizes Pass 1 (34 discards), Pass 2 (1-wave compacted post-call tenpai waits or 34 ukeire
// draws with 75%-SMEM-cached s_plus), Pass 3 (1-wave compacted yaku_ready tie-breaks with exact
// lowest-d tie-break), and output stores.
__device__ __forceinline__ void compute_v72_claim_lookahead_warp(
    const PacketV72Config& cfg,
    Stage2BWarpScratch& ws,
    u16* dst72,
    int round_wind,
    int lane
) noexcept {
    auto& cl = ws.u.claim;
    const int actor_mc = ws.actor_mc;

    for (int f = lane; f < kTileTypes; f += 32) {
        cl.claim_tile_uke[f] = 0U;
        cl.best_tile_sh[f] = 0xFFU;
    }
    if (lane < kMaxMelds) {
        cl.claim_melds[lane] = (lane < actor_mc) ? ws.melds[lane] : kEmptyMeld;
    }
    if (lane < 4) {
        cl.slot_sh_gain[lane] = 0.0F;
        cl.slot_uke_norm[lane] = 0.0F;
        cl.slot_yaku_ready[lane] = 0.0F;
    }
    if (lane == 0) {
        cl.base_sh = stage2b_detail::full_shanten_13(cfg.tables, ws.base_h37, actor_mc);
        cl.best_pon_mask = 0ULL;
        cl.best_chi_mask = 0ULL;
        cl.best_chi_sh = 99;
        cl.best_chi_uke = -1;
        cl.best_chi_yaku = -1.0F;
    }
    __syncwarp();

    for (int slot = 0; slot < 4; ++slot) {
        const u32 fl = ws.flags;
        int act = -1;
        if (slot == 0) {
            act = ((fl & kS2bFlagCanPon) != 0U)
                ? kActionPon
                : (((fl & kS2bFlagCanPonRed) != 0U) ? kActionPonRed : -1);
        } else if (slot == 1) {
            act = ((fl & kS2bFlagCanChiL) != 0U)
                ? kActionChiL
                : (((fl & kS2bFlagCanChiLRed) != 0U) ? kActionChiLRed : -1);
        } else if (slot == 2) {
            act = ((fl & kS2bFlagCanChiM) != 0U)
                ? kActionChiM
                : (((fl & kS2bFlagCanChiMRed) != 0U) ? kActionChiMRed : -1);
        } else {
            act = ((fl & kS2bFlagCanChiR) != 0U)
                ? kActionChiR
                : (((fl & kS2bFlagCanChiRRed) != 0U) ? kActionChiRRed : -1);
        }
        if (act < 0) {
            continue;
        }

        const int claim_target = ws.claim_target;
        const int tgt_face = to_tile_type(claim_target);
        int rm1 = -1;
        int cnt1 = 0;
        int rm2 = -1;
        int cnt2 = 0;
        if (slot == 0) {
            if (act == kActionPon) {
                rm1 = tgt_face;
                cnt1 = 2;
            } else {
                if (!is_five_type(tgt_face)) {
                    continue;
                }
                rm1 = tgt_face;
                cnt1 = 1;
                rm2 = to_red(tgt_face);
                cnt2 = 1;
            }
        } else {
            if (tgt_face < 0 || tgt_face >= 27) {
                continue;
            }
            const int cidx = slot - 1;
            const int rank = tgt_face % 9;
            const int lo_rank = rank - cidx;
            if (lo_rank < 0 || lo_rank > 6) {
                continue;
            }
            const int base_f = tgt_face - cidx;
            const int f1 = (cidx == 0) ? (base_f + 1) : base_f;
            const int f2 = (cidx == 2) ? (base_f + 1) : (base_f + 2);
            if (is_red_chi_action(act)) {
                rm1 = hand_has_red_of(ws.base_h37, f1) ? to_red(f1) : f1;
                rm2 = hand_has_red_of(ws.base_h37, f2) ? to_red(f2) : f2;
            } else {
                rm1 = f1;
                rm2 = f2;
            }
            cnt1 = 1;
            cnt2 = 1;
        }
        if (rm1 < 0 || rm1 >= kTileTypesWithRed || static_cast<int>(ws.base_h37[rm1]) < cnt1) {
            continue;
        }
        if (cnt2 > 0 &&
            (rm2 < 0 || rm2 >= kTileTypesWithRed || static_cast<int>(ws.base_h37[rm2]) < cnt2)) {
            continue;
        }

        for (int t = lane; t < kTileTypesWithRed; t += 32) {
            i8 v = ws.base_h37[t];
            if (t == rm1) {
                v = static_cast<i8>(v - cnt1);
            }
            if (cnt2 > 0 && t == rm2) {
                v = static_cast<i8>(v - cnt2);
            }
            cl.slot_h37[t] = v;
        }
        if (lane == 0) {
            const int hero = ws.actor & 3;
            const int lp = ws.last_player;
            const int pon_src =
                (lp >= 0 && lp < kPlayers && lp != hero) ? ((lp - hero + kPlayers) & 3) : 1;
            cl.claim_melds[actor_mc] =
                meld_make(act, claim_target, (slot == 0) ? pon_src : (kPlayers - 1));
        }
        __syncwarp();

        u64 forbid = 1ULL << static_cast<u32>(tgt_face);
        if (slot > 0) {
            const int prohib = meld_prohibitive_tile_type_after_chi(act, claim_target);
            if (prohib >= 0 && prohib < kTileTypes) {
                forbid |= 1ULL << static_cast<u32>(prohib);
            }
        }
        const int new_mc = actor_mc + 1;
        const int new_tsets = stage2b_clamp_i32(4 - new_mc, 0, 4);

        // Compute base post-call group codes & 3-group complement merges across lanes 0..3.
        if (lane < 4) {
            int code = (lane == 3) ? static_cast<int>(kSuitCodeCount) : 0;
            const int base_f = lane * 9;
            const int span = (lane == 3) ? 7 : 9;
            for (int r = 0; r < span; ++r) {
                const int raw_c = stage2b_detail::h37_face_cnt(cl.slot_h37, base_f + r);
                const int c = stage2b_clamp_i32(raw_c, 0, 4);
                code += c * pow5(lane == 3 ? (r + 2) : r);
            }
            cl.bc[lane] = code;
            cl.bd[lane] = stage2b_detail::unpack_dp32(shanten_word(cfg.tables, code));
        }
        __syncwarp();
        if (lane == 0) {
            cl.bd01 = stage2b_detail::merge_dp32(cl.bd[0], cl.bd[1]);
        } else if (lane == 1) {
            cl.bd23 = stage2b_detail::merge_dp32(cl.bd[2], cl.bd[3]);
        }
        __syncwarp();
        if (lane < 4) {
            if (lane == 0) {
                cl.bm_no[0] = stage2b_detail::merge_dp32(cl.bd[1], cl.bd23);
            } else if (lane == 1) {
                cl.bm_no[1] = stage2b_detail::merge_dp32(cl.bd[0], cl.bd23);
            } else if (lane == 2) {
                cl.bm_no[2] = stage2b_detail::merge_dp32(cl.bd01, cl.bd[3]);
            } else {
                cl.bm_no[3] = stage2b_detail::merge_dp32(cl.bd01, cl.bd[2]);
            }
        }
        __syncwarp();

        // Pass 1: 32-lane parallel exact minimum regular post-call shanten across legal discards.
        int sh_d0 = 99;
        int sh_d1 = 99;
        for (int pass = 0; pass < 2; ++pass) {
            const int d = pass * 32 + lane;
            int sh_d = 99;
            if (d < kTileTypes && (((forbid >> static_cast<u32>(d)) & 1ULL) == 0ULL) &&
                stage2b_detail::h37_face_cnt(cl.slot_h37, d) > 0) {
                const int gd = (d >= 27) ? 3 : (d / 9);
                const int sub_r = (gd == 3) ? (d - 27 + 2) : (d - gd * 9);
                const auto dg =
                    stage2b_detail::unpack_dp32(shanten_word(cfg.tables, cl.bc[gd] - pow5(sub_r)));
                sh_d = stage2b_detail::combine_dp32(dg, cl.bm_no[gd], new_tsets) - 1;
            }
            if (pass == 0) {
                sh_d0 = sh_d;
            } else {
                sh_d1 = sh_d;
            }
        }
        int min_post_sh = (sh_d0 < sh_d1) ? sh_d0 : sh_d1;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const int ov = __shfl_xor_sync(kV72FullWarpMask, min_post_sh, off);
            if (ov < min_post_sh) {
                min_post_sh = ov;
            }
        }
        u64 min_sh_mask = 0ULL;
        if (min_post_sh < 99) {
            const u32 m_lo = __ballot_sync(kV72FullWarpMask, sh_d0 == min_post_sh);
            const u32 m_hi = __ballot_sync(
                                 kV72FullWarpMask,
                                 (lane + 32 < kTileTypes) && (sh_d1 == min_post_sh)
                             ) &
                3U;
            min_sh_mask = static_cast<u64>(m_lo) | (static_cast<u64>(m_hi) << 32U);
        }

        // Pass 2: 32-lane parallel exact live ukeire ONLY for discards achieving min_post_sh.
        int best_d = -1;
        int best_uke = -1;
        u64 best_uke_mask = 0ULL;
        const u8 slot_sh_u8 = static_cast<u8>(stage2b_clamp_i32(min_post_sh + 1, 0, 14));

        if (min_sh_mask != 0ULL) {
            if (min_post_sh <= 0) {
                const int n_min = __popcll(static_cast<unsigned long long>(min_sh_mask));
                int lane_best_u = -1;
                u64 lane_best_m = 0ULL;
                i8* const lh = cl.lane_h37[lane];
                for (int k = lane; k < n_min; k += 32) {
                    const int d = stage2b_select_bit64(min_sh_mask, k);
                    const int d_rm = (is_five_type(d) && cl.slot_h37[d] <= 0) ? to_red(d) : d;
                    if (cl.slot_h37[d_rm] <= 0) {
                        continue;
                    }
                    for (int t = 0; t < kTileTypesWithRed; ++t) {
                        lh[t] = cl.slot_h37[t];
                    }
                    lh[d_rm] = static_cast<i8>(lh[d_rm] - 1);
                    const u64 d_wm = stage2b_detail::open_wait_mask_13(cfg.tables, lh);
                    u64 wrem = d_wm & ((1ULL << 34U) - 1ULL);
                    int d_uke = 0;
                    while (wrem != 0ULL) {
                        const int w = __ffsll(static_cast<long long>(wrem)) - 1;
                        wrem &= (wrem - 1ULL);
                        d_uke += ws.live_or_unseen[w];
                    }
                    const u8 uke_u8 = static_cast<u8>(stage2b_clamp_i32(d_uke, 0, 255));
                    const u8 prev_sh = cl.best_tile_sh[d];
                    if (slot_sh_u8 < prev_sh ||
                        (slot_sh_u8 == prev_sh && uke_u8 > cl.claim_tile_uke[d])) {
                        cl.best_tile_sh[d] = slot_sh_u8;
                        cl.claim_tile_uke[d] = uke_u8;
                    }
                    if (d_uke > lane_best_u) {
                        lane_best_u = d_uke;
                        lane_best_m = 1ULL << static_cast<u32>(d);
                    } else if (d_uke == lane_best_u) {
                        lane_best_m |= 1ULL << static_cast<u32>(d);
                    }
                }
                int max_u = lane_best_u;
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    const int ov = __shfl_xor_sync(kV72FullWarpMask, max_u, off);
                    if (ov > max_u) {
                        max_u = ov;
                    }
                }
                if (max_u >= 0) {
                    best_uke = max_u;
                    u64 bm = (lane_best_u == best_uke) ? lane_best_m : 0ULL;
#pragma unroll
                    for (int off = 16; off >= 1; off >>= 1) {
                        bm |= __shfl_xor_sync(kV72FullWarpMask, bm, off);
                    }
                    best_uke_mask = bm;
                    best_d = __ffsll(static_cast<long long>(best_uke_mask)) - 1;
                }
                __syncwarp();
            } else {
                // Precompute s_plus[0..33] once per slot (eliminates 75% of tables.shanten reads).
                for (int u = lane; u < kTileTypes; u += 32) {
                    if (ws.live_or_unseen[u] > 0 &&
                        stage2b_detail::h37_face_cnt(cl.slot_h37, u) < 4) {
                        const int gu = (u >= 27) ? 3 : (u / 9);
                        const int ur = (gu == 3) ? (u - 27 + 2) : (u - gu * 9);
                        cl.s_plus[u] = shanten_word(cfg.tables, cl.bc[gu] + pow5(ur));
                    } else {
                        cl.s_plus[u] = 0U;
                    }
                }
                __syncwarp();

                u64 d_rem = min_sh_mask;
                while (d_rem != 0ULL) {
                    const int d = __ffsll(static_cast<long long>(d_rem)) - 1;
                    d_rem &= (d_rem - 1ULL);
                    const int d_rm = (is_five_type(d) && cl.slot_h37[d] <= 0) ? to_red(d) : d;
                    if (cl.slot_h37[d_rm] <= 0) {
                        continue;
                    }
                    const int gd = (d >= 27) ? 3 : (d / 9);
                    const int sub_r = (gd == 3) ? (d - 27 + 2) : (d - gd * 9);
                    if (lane < 4) {
                        const int c_val = (lane == gd) ? (cl.bc[lane] - pow5(sub_r)) : cl.bc[lane];
                        cl.dc[lane] = c_val;
                        cl.dd[lane] = (lane == gd)
                            ? stage2b_detail::unpack_dp32(shanten_word(cfg.tables, c_val))
                            : cl.bd[lane];
                    }
                    __syncwarp();
                    if (lane == 0) {
                        cl.dd01 =
                            (gd < 2) ? stage2b_detail::merge_dp32(cl.dd[0], cl.dd[1]) : cl.bd01;
                    } else if (lane == 1) {
                        cl.dd23 =
                            (gd >= 2) ? stage2b_detail::merge_dp32(cl.dd[2], cl.dd[3]) : cl.bd23;
                    }
                    __syncwarp();
                    if (lane < 4) {
                        if (lane == 0) {
                            cl.dm_no[0] = stage2b_detail::merge_dp32(cl.dd[1], cl.dd23);
                        } else if (lane == 1) {
                            cl.dm_no[1] = stage2b_detail::merge_dp32(cl.dd[0], cl.dd23);
                        } else if (lane == 2) {
                            cl.dm_no[2] = stage2b_detail::merge_dp32(cl.dd01, cl.dd[3]);
                        } else {
                            cl.dm_no[3] = stage2b_detail::merge_dp32(cl.dd01, cl.dd[2]);
                        }
                    }
                    __syncwarp();

                    int d_uke = 0;
                    for (int u = lane; u < kTileTypes; u += 32) {
                        const int lu = ws.live_or_unseen[u];
                        const int cnt_after =
                            stage2b_detail::h37_face_cnt(cl.slot_h37, u) - (u == d ? 1 : 0);
                        if (lu <= 0 || cnt_after >= 4) {
                            continue;
                        }
                        const int gu = (u >= 27) ? 3 : (u / 9);
                        stage2b_detail::Stage2BShDp32 ug{};
                        if (u == d) {
                            ug = cl.bd[gd];
                        } else if (gu != gd) {
                            ug = stage2b_detail::unpack_dp32(cl.s_plus[u]);
                        } else {
                            const int ur = (gu == 3) ? (u - 27 + 2) : (u - gu * 9);
                            ug = stage2b_detail::unpack_dp32(
                                shanten_word(cfg.tables, cl.dc[gu] + pow5(ur))
                            );
                        }
                        const int new_sh =
                            stage2b_detail::combine_dp32(ug, cl.dm_no[gu], new_tsets) - 1;
                        if (new_sh < min_post_sh) {
                            d_uke += lu;
                        }
                    }
#pragma unroll
                    for (int off = 16; off >= 1; off >>= 1) {
                        d_uke += __shfl_xor_sync(kV72FullWarpMask, d_uke, off);
                    }
                    if (lane == 0) {
                        const u8 uke_u8 = static_cast<u8>(stage2b_clamp_i32(d_uke, 0, 255));
                        const u8 prev_sh = cl.best_tile_sh[d];
                        if (slot_sh_u8 < prev_sh ||
                            (slot_sh_u8 == prev_sh && uke_u8 > cl.claim_tile_uke[d])) {
                            cl.best_tile_sh[d] = slot_sh_u8;
                            cl.claim_tile_uke[d] = uke_u8;
                        }
                    }
                    if (best_d < 0 || d_uke > best_uke) {
                        best_d = d;
                        best_uke = d_uke;
                        best_uke_mask = 1ULL << static_cast<u32>(d);
                    } else if (d_uke == best_uke) {
                        best_uke_mask |= 1ULL << static_cast<u32>(d);
                    }
                    // Warp barrier before next iteration overwrites cl.dc/cl.dd/cl.dm_no.
                    __syncwarp();
                }
            }
        }

        // Pass 3: 1-wave compacted parallel exact/structural open-yaku readiness (S_3-exact mask).
        if (best_d >= 0) {
            const int n_tie = __popcll(static_cast<unsigned long long>(best_uke_mask));
            float lane_y = -1.0F;
            u64 lane_mask = 0ULL;
            i8* const lh = cl.lane_h37[lane];
            for (int k = lane; k < n_tie; k += 32) {
                const int cand_d = stage2b_select_bit64(best_uke_mask, k);
                const int d_rm =
                    (is_five_type(cand_d) && cl.slot_h37[cand_d] <= 0) ? to_red(cand_d) : cand_d;
                if (cl.slot_h37[d_rm] <= 0) {
                    continue;
                }
                for (int t = 0; t < kTileTypesWithRed; ++t) {
                    lh[t] = cl.slot_h37[t];
                }
                lh[d_rm] = static_cast<i8>(lh[d_rm] - 1);
                float d_yaku = 0.0F;
                if (min_post_sh <= 0) {
                    const u64 cand_wm = stage2b_detail::open_wait_mask_13(cfg.tables, lh);
                    const DamaWaitV72Out dw = compute_v72_dama_yaku_for_waits(
                        cfg.tables,
                        lh,
                        cl.claim_melds,
                        new_mc,
                        false,
                        cand_wm,
                        ws.live_or_unseen,
                        round_wind,
                        ws.actor_sw,
                        ws.omote_dora,
                        cfg.rules.use_red_fives,
                        cfg.rules.enable_single_double_yakuman,
                        nullptr
                    );
                    d_yaku = dw.dama_yaku_live_frac;
                } else {
                    d_yaku = stage2b_detail::open_yaku_readiness_non_tenpai(
                        lh,
                        cl.claim_melds,
                        new_mc,
                        round_wind,
                        ws.actor_sw
                    );
                }
                accumulate_best_f32_mask(d_yaku, cand_d, lane_y, lane_mask);
            }
            float best_y = lane_y;
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                const float oy = __shfl_xor_sync(kV72FullWarpMask, best_y, off);
                if (oy > best_y) {
                    best_y = oy;
                }
            }
            const u64 my_win = (lane_mask != 0ULL && lane_y == best_y) ? lane_mask : 0ULL;
            u32 win_lo = static_cast<u32>(my_win);
            u32 win_hi = static_cast<u32>(my_win >> 32U);
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                win_lo |= __shfl_xor_sync(kV72FullWarpMask, win_lo, off);
                win_hi |= __shfl_xor_sync(kV72FullWarpMask, win_hi, off);
            }
            if (lane == 0) {
                const float yaku_ready = (best_y < 0.0F) ? 0.0F : best_y;
                u64 slot_best_mask = static_cast<u64>(win_lo) | (static_cast<u64>(win_hi) << 32U);
                if (slot_best_mask == 0ULL) {
                    slot_best_mask = 1ULL << static_cast<u32>(best_d);
                }
                cl.slot_sh_gain[slot] = v72_clamp_f32(
                    stage2b_detail::fmul_rn(static_cast<float>(cl.base_sh - min_post_sh), 0.5F),
                    -1.0F,
                    1.5F
                );
                cl.slot_uke_norm[slot] = v72_clamp_f32(
                    stage2b_detail::fmul_rn(static_cast<float>(best_uke), 1.0F / 32.0F),
                    0.0F,
                    2.0F
                );
                cl.slot_yaku_ready[slot] = yaku_ready;
                if (slot == 0) {
                    cl.best_pon_mask = slot_best_mask;
                } else {
                    const S3Cmp chi_cmp = compare_claim_slot_v72(
                        ClaimSlotKeyV72{min_post_sh, best_uke, yaku_ready},
                        ClaimSlotKeyV72{cl.best_chi_sh, cl.best_chi_uke, cl.best_chi_yaku}
                    );
                    if (chi_cmp == S3Cmp::kBetter) {
                        cl.best_chi_sh = min_post_sh;
                        cl.best_chi_uke = best_uke;
                        cl.best_chi_yaku = yaku_ready;
                        cl.best_chi_mask = slot_best_mask;
                    } else if (chi_cmp == S3Cmp::kTie) {
                        cl.best_chi_mask |= slot_best_mask;
                    }
                }
            }
        }
        // Warp barrier before next slot overwrites cl.slot_h37, cl.claim_melds, cl.bc/bd/bm_no.
        __syncwarp();
    }

    if (lane == 0) {
        u16* const r34 = dst72 + 34 * kTokenWidthV72;
        r34[116] = f2bf(cl.slot_sh_gain[0]);
        r34[117] = f2bf(cl.slot_uke_norm[0]);
        r34[118] = f2bf(cl.slot_yaku_ready[0]);
        r34[119] = f2bf(cl.slot_sh_gain[1]);
        r34[120] = f2bf(cl.slot_uke_norm[1]);
        r34[121] = f2bf(cl.slot_yaku_ready[1]);
        r34[122] = f2bf(cl.slot_sh_gain[2]);
        r34[123] = f2bf(cl.slot_uke_norm[2]);
        r34[124] = f2bf(cl.slot_yaku_ready[2]);
        r34[125] = f2bf(cl.slot_sh_gain[3]);
        r34[126] = f2bf(cl.slot_uke_norm[3]);
        r34[127] = f2bf(cl.slot_yaku_ready[3]);
    }
    for (int f = lane; f < kTileTypes; f += 32) {
        const u64 fbit = 1ULL << static_cast<u32>(f);
        if ((cl.best_pon_mask & fbit) != 0ULL) {
            dst72[f * kTokenWidthV72 + 123] = f2bf(1.0F);
        }
        if ((cl.best_chi_mask & fbit) != 0ULL) {
            dst72[f * kTokenWidthV72 + 124] = f2bf(1.0F);
        }
        if (cl.claim_tile_uke[f] > 0U) {
            dst72[f * kTokenWidthV72 + 125] = f2bf(v72_clamp_f32(
                __fmul_rn(static_cast<float>(cl.claim_tile_uke[f]), 1.0F / 32.0F),
                0.0F,
                2.0F
            ));
        }
    }
}

// Gated 1-warp/game Stage 2B / 2B+ kernel (wire_version=6, cols 112..127, 4 warps/CTA, STACK: 0):
//   - Ryukyoku tenpai-vs-noten swing (Match[38] 118..125, Seat[35..37] 112..114)
//   - Offered-win value/post-rank/CertBottom/CertTop (Seat[34] 112..115, Match[38] 112..116)
//   - 1-wave 32-lane parallel per-discard / 13-tile-claim Dama-vs-Riichi yaku & utility
//   - 32-lane parallel 13-tile post-call Pon/Chi lookahead (Seat[34] 116..127, Tile 123..125)
// Whole-warp early-exit eliminates inter-game warp divergence when public_view, terminal, or
// none of win/tenpai/claim.
template <bool kFromFast>
__global__ void __launch_bounds__(kV72Stage2BThreads, 2) v72_tenpai_dama_yaku_kernel(
    fast::DeviceBatch batch,
    const State* __restrict__ states,
    PacketV72Config cfg,
    PacketV72PublicViews views
) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int game = static_cast<int>(blockIdx.x) * kV72Stage2BWarps + warp_in_blk;
    if (game >= cfg.games || views.tok_v71_bf16 == nullptr || views.out_tok72_bf16 == nullptr) {
        return;
    }

    __shared__ alignas(16) unsigned char
        raw_smem[static_cast<std::size_t>(kV72Stage2BWarps) * sizeof(Stage2BWarpScratch)];
    auto& ws = *reinterpret_cast<Stage2BWarpScratch*>(
        raw_smem + static_cast<std::size_t>(warp_in_blk) * sizeof(Stage2BWarpScratch)
    );

    const u16* const src71 = views.tok_v71_bf16 + static_cast<std::size_t>(game) * kTokenFloatsV71;
    u16* const dst72 = views.out_tok72_bf16 + static_cast<std::size_t>(game) * kTokenFloatsV72;

    if (lane == 0) {
        // Public observer view: cols 112..127 stay strictly 0.0F (already zeroed by extend kernel).
        bool act_ok = (src71[38 * kTokenWidthV71 + 63] == 0U);
        bool can_tsumo = false;
        bool can_ron = false;
        bool can_pon = false;
        bool can_pon_red = false;
        bool can_chi_l = false;
        bool can_chi_l_red = false;
        bool can_chi_m = false;
        bool can_chi_m_red = false;
        bool can_chi_r = false;
        bool can_chi_r_red = false;
        int claim_target = -1;
        int actor = 0;
        bool actor_rii = false;
        u32 f0 = 0U;
        u32 f1 = 0U;
        u32 rp = 0U;

        if (act_ok) {
            if constexpr (kFromFast) {
                (void)states;
                rp = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kRoundPack)];
                if (((rp >> 28U) & 3U) != 0U) {
                    act_ok = false;
                } else {
                    const u32 m2 =
                        batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kEnvMask2)];
                    can_tsumo = ((m2 >> static_cast<u32>(kActionTsumo - 64)) & 1U) != 0U;
                    can_ron = ((m2 >> static_cast<u32>(kActionRon - 64)) & 1U) != 0U;
                    can_pon = ((m2 >> static_cast<u32>(kActionPon - 64)) & 1U) != 0U;
                    can_pon_red = ((m2 >> static_cast<u32>(kActionPonRed - 64)) & 1U) != 0U;
                    can_chi_l = ((m2 >> static_cast<u32>(kActionChiL - 64)) & 1U) != 0U;
                    can_chi_l_red = ((m2 >> static_cast<u32>(kActionChiLRed - 64)) & 1U) != 0U;
                    can_chi_m = ((m2 >> static_cast<u32>(kActionChiM - 64)) & 1U) != 0U;
                    can_chi_m_red = ((m2 >> static_cast<u32>(kActionChiMRed - 64)) & 1U) != 0U;
                    can_chi_r = ((m2 >> static_cast<u32>(kActionChiR - 64)) & 1U) != 0U;
                    can_chi_r_red = ((m2 >> static_cast<u32>(kActionChiRRed - 64)) & 1U) != 0U;
                    f0 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kFlags0)];
                    f1 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kFlags1)];
                    actor = static_cast<int>((f1 >> 8U) & 3U);
                    claim_target = static_cast<int>((f1 >> 21U) & 0x3FU) - 1;
                    actor_rii = ((f0 >> static_cast<u32>(actor)) & 1U) != 0U;
                }
            } else {
                (void)batch;
                const State& st_g = states[game];
                if (st_g.terminated != 0 || st_g.truncated != 0) {
                    act_ok = false;
                } else {
                    can_tsumo = (st_g.legal_action_mask[kActionTsumo] != 0U);
                    can_ron = (st_g.legal_action_mask[kActionRon] != 0U);
                    can_pon = (st_g.legal_action_mask[kActionPon] != 0U);
                    can_pon_red = (st_g.legal_action_mask[kActionPonRed] != 0U);
                    can_chi_l = (st_g.legal_action_mask[kActionChiL] != 0U);
                    can_chi_l_red = (st_g.legal_action_mask[kActionChiLRed] != 0U);
                    can_chi_m = (st_g.legal_action_mask[kActionChiM] != 0U);
                    can_chi_m_red = (st_g.legal_action_mask[kActionChiMRed] != 0U);
                    can_chi_r = (st_g.legal_action_mask[kActionChiR] != 0U);
                    can_chi_r_red = (st_g.legal_action_mask[kActionChiRRed] != 0U);
                    claim_target = static_cast<int>(st_g.round.target);
                    actor = static_cast<int>(st_g.current_player) & 3;
                    actor_rii = (st_g.players.riichi[actor] != 0);
                }
            }
        }

        u8 has_work = 0U;
        if (act_ok) {
            // Stage 2B+ Ryukyoku Tenpai-vs-Noten placement swing (runs for all active !public_view
            // games so v72_wire_extend_public stays STACK:0).
            RyukyokuV72In ry_in{};
            int ry_rlim = 7;
            int lp = -1;
            if constexpr (kFromFast) {
                const fast::ColdMeta& cm = batch.cold[game];
                ry_in.scores_pts[0] = static_cast<std::int32_t>(cm.score[0]) * 100;
                ry_in.scores_pts[1] = static_cast<std::int32_t>(cm.score[1]) * 100;
                ry_in.scores_pts[2] = static_cast<std::int32_t>(cm.score[2]) * 100;
                ry_in.scores_pts[3] = static_cast<std::int32_t>(cm.score[3]) * 100;
                ry_in.init_wind[0] = static_cast<std::uint8_t>(cm.init_wind[0] & 3);
                ry_in.init_wind[1] = static_cast<std::uint8_t>(cm.init_wind[1] & 3);
                ry_in.init_wind[2] = static_cast<std::uint8_t>(cm.init_wind[2] & 3);
                ry_in.init_wind[3] = static_cast<std::uint8_t>(cm.init_wind[3] & 3);
                ry_in.dealer = static_cast<int>((f1 >> 10U) & 3U);
                ry_in.round_num = static_cast<int>(cm.round);
                ry_rlim = static_cast<int>(cm.round_limit);
                lp = static_cast<int>((f1 >> 12U) & 7U) - 1;
            } else {
                const State& st_g = states[game];
                ry_in.scores_pts[0] = static_cast<std::int32_t>(st_g.round.score[0]) * 100;
                ry_in.scores_pts[1] = static_cast<std::int32_t>(st_g.round.score[1]) * 100;
                ry_in.scores_pts[2] = static_cast<std::int32_t>(st_g.round.score[2]) * 100;
                ry_in.scores_pts[3] = static_cast<std::int32_t>(st_g.round.score[3]) * 100;
                ry_in.init_wind[0] = static_cast<std::uint8_t>(st_g.round.init_wind[0] & 3);
                ry_in.init_wind[1] = static_cast<std::uint8_t>(st_g.round.init_wind[1] & 3);
                ry_in.init_wind[2] = static_cast<std::uint8_t>(st_g.round.init_wind[2] & 3);
                ry_in.init_wind[3] = static_cast<std::uint8_t>(st_g.round.init_wind[3] & 3);
                ry_in.dealer = static_cast<int>(st_g.round.dealer) & 3;
                ry_in.round_num = static_cast<int>(st_g.round.round);
                ry_rlim = static_cast<int>(st_g.round.round_limit);
                lp = static_cast<int>(st_g.round.last_player);
            }
            ry_in.actor = actor;
            ry_in.cert_rules =
                agari_cert_rules_from_rule_config(cfg.rules, ry_rlim, kTargetScore * 100);
            const RyukyokuV72Out ry = compute_v72_ryukyoku_swing(ry_in);
            u16* const r38 = dst72 + 38 * kTokenWidthV72;
            r38[118] = f2bf(ry.match38_118_tenpai_1v3_gain);
            r38[119] = f2bf(ry.match38_119_tenpai_2v2_gain);
            r38[120] = f2bf(ry.match38_120_tenpai_3v1_gain);
            r38[121] = f2bf(ry.match38_121_noten_1v3_loss);
            r38[122] = f2bf(ry.match38_122_noten_2v2_loss);
            r38[123] = f2bf(ry.match38_123_noten_3v1_loss);
            r38[124] = f2bf(ry.match38_124_noten_ends_4th);
            r38[125] = f2bf(ry.match38_125_noten_locks_1st_ends);
            u16* const r35 = dst72 + 35 * kTokenWidthV72;
            r35[112] = f2bf(ry.opp0_noten_drops_below_hero);
            r35[113] = f2bf(ry.opp0_tenpai_passes_hero);
            r35[114] = f2bf(ry.opp0_is_dealer_renchan_risk);
            u16* const r36 = dst72 + 36 * kTokenWidthV72;
            r36[112] = f2bf(ry.opp1_noten_drops_below_hero);
            r36[113] = f2bf(ry.opp1_tenpai_passes_hero);
            r36[114] = f2bf(ry.opp1_is_dealer_renchan_risk);
            u16* const r37 = dst72 + 37 * kTokenWidthV72;
            r37[112] = f2bf(ry.opp2_noten_drops_below_hero);
            r37[113] = f2bf(ry.opp2_tenpai_passes_hero);
            r37[114] = f2bf(ry.opp2_is_dealer_renchan_risk);

            const bool need_win = can_ron || can_tsumo;
            const bool any_claim = can_pon || can_pon_red || can_chi_l || can_chi_l_red ||
                can_chi_m || can_chi_m_red || can_chi_r || can_chi_r_red;
            const bool need_claim = any_claim && claim_target >= 0 &&
                claim_target < kTileTypesWithRed && cfg.tables.valid();
            const bool check_tenpai = !actor_rii && cfg.tables.valid() &&
                (src71[38 * kTokenWidthV71 + 56] != 0U || src71[38 * kTokenWidthV71 + 46] != 0U ||
                 src71[38 * kTokenWidthV71 + 47] != 0U);

            if (need_win || need_claim || check_tenpai) {
                has_work = 1U;
                u32 fl = 0U;
                if (actor_rii) {
                    fl |= kS2bFlagActorRii;
                }
                if (can_tsumo) {
                    fl |= kS2bFlagCanTsumo;
                }
                if (can_ron) {
                    fl |= kS2bFlagCanRon;
                }
                if (can_pon) {
                    fl |= kS2bFlagCanPon;
                }
                if (can_pon_red) {
                    fl |= kS2bFlagCanPonRed;
                }
                if (can_chi_l) {
                    fl |= kS2bFlagCanChiL;
                }
                if (can_chi_l_red) {
                    fl |= kS2bFlagCanChiLRed;
                }
                if (can_chi_m) {
                    fl |= kS2bFlagCanChiM;
                }
                if (can_chi_m_red) {
                    fl |= kS2bFlagCanChiMRed;
                }
                if (can_chi_r) {
                    fl |= kS2bFlagCanChiR;
                }
                if (can_chi_r_red) {
                    fl |= kS2bFlagCanChiRRed;
                }
                if (need_win) {
                    fl |= kS2bFlagNeedWin;
                }
                if (need_claim) {
                    fl |= kS2bFlagNeedClaim;
                }
                if (check_tenpai) {
                    fl |= kS2bFlagCheckTenpai;
                }
                ws.flags = fl;
                ws.f0 = f0;
                ws.f1 = f1;
                ws.rp = rp;
                ws.actor = actor;
                ws.round_idx = ry_in.round_num;
                ws.claim_target = claim_target;
                ws.last_player = lp;
            }
        }
        ws.has_work = has_work;
    }
    __syncwarp();
    if (ws.has_work == 0U) {
        return;
    }

    const u32 fl_init = ws.flags;
    u64 tenpai_disc_mask = 0ULL;
    u64 own_wait_mask = 0ULL;
    if ((fl_init & kS2bFlagCheckTenpai) != 0U) {
        u32 td_lo = 0U;
        u32 td_hi = 0U;
        u32 ow_lo = 0U;
        u32 ow_hi = 0U;
        for (int pass = 0; pass < 2; ++pass) {
            const int f = pass * 32 + lane;
            bool is_td = false;
            bool is_ow = false;
            if (f < kTileTypes) {
                const u16* const r71 = src71 + f * kTokenWidthV71;
                is_td = (r71[23] != 0U);
                is_ow = (r71[16] != 0U);
            }
            const u32 tb = __ballot_sync(kV72FullWarpMask, is_td);
            const u32 ob = __ballot_sync(kV72FullWarpMask, is_ow);
            if (pass == 0) {
                td_lo = tb;
                ow_lo = ob;
            } else {
                td_hi = tb & 3U;
                ow_hi = ob & 3U;
            }
        }
        tenpai_disc_mask = static_cast<u64>(td_lo) | (static_cast<u64>(td_hi) << 32U);
        own_wait_mask = static_cast<u64>(ow_lo) | (static_cast<u64>(ow_hi) << 32U);
    }

    const bool need_win = (fl_init & kS2bFlagNeedWin) != 0U;
    const bool need_dama = (tenpai_disc_mask != 0ULL) || (own_wait_mask != 0ULL);
    const bool need_claim = (fl_init & kS2bFlagNeedClaim) != 0U;
    if (!need_win && !need_dama && !need_claim) {
        return;
    }

    // Cooperatively load live_or_unseen[0..33], unseen_total, melds[0..3], and hero hand headers.
    int u_sum = 0;
    for (int f = lane; f < kTileTypes; f += 32) {
        const int sf = static_cast<int>(
            v72_detail::bf16_bits_to_float(src71[f * kTokenWidthV71 + 4]) * 4.0F + 0.5F
        );
        const int lv = stage2b_clamp_i32(4 - sf, 0, 4);
        ws.live_or_unseen[f] = lv;
        u_sum += lv;
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        u_sum += __shfl_xor_sync(kV72FullWarpMask, u_sum, off);
    }

    const int actor = ws.actor;
    if constexpr (kFromFast) {
        if (lane < kMaxMelds) {
            ws.melds[lane] = batch.melds[fast::aosoa_idx(game, 16, actor * kMaxMelds + lane)];
        }
        if (lane == 0) {
            ws.unseen_total = u_sum;
            ws.hm = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandM0 + actor)];
            ws.hp = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandP0 + actor)];
            ws.hs = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandS0 + actor)];
            ws.hz = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandZ0 + actor)];
            ws.actor_mc = static_cast<int>((ws.hz >> 24U) & 7U);
            if (((ws.f0 >> static_cast<u32>(24 + actor)) & 1U) != 0U) {
                ws.flags |= kS2bFlagActorConcealed;
            }
            ws.actor_sw = static_cast<int>(batch.cold[game].seat_wind[actor]) & 3;
        }
    } else {
        const State& st_g = states[game];
        if (lane < kMaxMelds) {
            ws.melds[lane] = st_g.players.melds[actor][lane];
        }
        if (lane == 0) {
            ws.unseen_total = u_sum;
            ws.actor_mc = static_cast<int>(st_g.players.meld_counts[actor]);
            if (st_g.players.is_hand_concealed[actor] != 0) {
                ws.flags |= kS2bFlagActorConcealed;
            }
            ws.actor_sw = static_cast<int>(st_g.round.seat_wind[actor]) & 3;
        }
    }
    __syncwarp();

    const int actor_mc = ws.actor_mc;
    const int actor_sw = ws.actor_sw;
    const int round_idx = ws.round_idx;
    const u32 fl = ws.flags;
    const bool actor_concealed = (fl & kS2bFlagActorConcealed) != 0U;
    const bool actor_rii = (fl & kS2bFlagActorRii) != 0U;

    if (need_win) {
        if constexpr (kFromFast) {
            const u32 hm = ws.hm;
            const u32 hp = ws.hp;
            const u32 hs = ws.hs;
            const u32 hz = ws.hz;
            for (int f = lane; f < kTileTypes; f += 32) {
                const u32 word = (f < 9) ? hm : ((f < 18) ? hp : ((f < 27) ? hs : hz));
                const int sh_b = (f < 27) ? ((f % 9) * 3) : ((f - 27) * 3);
                ws.u.win.hero_full_face34[f] =
                    static_cast<int>((word >> static_cast<u32>(sh_b)) & 7U);
            }
        } else {
            const State& st_g = states[game];
            for (int f = lane; f < kTileTypes; f += 32) {
                ws.u.win.hero_full_face34[f] = static_cast<int>(st_g.players.hand[actor][f]);
            }
        }
        __syncwarp();

        if (lane == 0) {
            int* const hero_full = ws.u.win.hero_full_face34;
            OfferedWinV72In ow_in{};
            int target_t = -1;
            int nd = 0;
            int ld = 0;
            int total_melds = 0;
            int round_limit = 7;
            int num_omote_dora = 0;
            int obs_ura_k = 0;
            const bool can_tsumo = (fl & kS2bFlagCanTsumo) != 0U;
            const bool can_ron = (fl & kS2bFlagCanRon) != 0U;

            if constexpr (kFromFast) {
                const u32 f0 = ws.f0;
                const u32 f1 = ws.f1;
                const u32 rp = ws.rp;
                target_t = static_cast<int>((f1 >> 21U) & 0x3FU) - 1;
                nd = static_cast<int>(static_cast<i8>(rp & 0xFFU));
                ld = static_cast<int>(static_cast<i8>((rp >> 8U) & 0xFFU));
#pragma unroll
                for (int p = 0; p < kPlayers; ++p) {
                    const u32 hz_p =
                        batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandZ0 + p)];
                    total_melds += static_cast<int>((hz_p >> 24U) & 7U);
                }
                v72_detail::v72_add_melds_face34(ws.melds, actor_mc, hero_full);
                const int win_face =
                    (target_t >= 0 && target_t < kTileTypesWithRed) ? to_tile_type(target_t) : -1;
                if (!can_tsumo && win_face >= 0 && win_face < kTileTypes) {
                    ++hero_full[win_face];
                }

                const fast::ColdMeta& cm = batch.cold[game];
                round_limit = static_cast<int>(cm.round_limit);
                for (int d = 0; d < kMaxDoraIndicators; ++d) {
                    const int di = static_cast<int>(cm.dora_indicators[d]);
                    if (di >= 0 && di < kTileTypesWithRed) {
                        ++num_omote_dora;
                        if (actor_rii && cfg.rules.enable_ura_dora) {
                            const int ui = static_cast<int>(cm.ura_dora_indicators[d]);
                            if (ui >= 0 && ui < kTileTypesWithRed) {
                                const int df = v72_detail::dora_next_face(to_tile_type(ui));
                                obs_ura_k += hero_full[df];
                            }
                        }
                    }
                }
#pragma unroll
                for (int p = 0; p < kPlayers; ++p) {
                    ow_in.scores_pts[p] = static_cast<std::int32_t>(cm.score[p]) * 100;
                    ow_in.init_wind[p] = static_cast<std::uint8_t>(cm.init_wind[p] & 3);
                }
                ow_in.dealer = static_cast<int>((f1 >> 10U) & 3U);
                ow_in.honba = static_cast<int>(cm.honba);
                ow_in.kyotaku = static_cast<int>(cm.kyotaku);
                ow_in.ron_target_seat = static_cast<int>((f1 >> 12U) & 7U) - 1;
                ow_in.fan_raw = static_cast<int>(cm.fan[actor][kWinCurrentTile]);
                ow_in.fu_raw = static_cast<int>(cm.fu[actor][kWinCurrentTile]);
                ow_in.actor_ippatsu = ((f0 >> static_cast<u32>(12 + actor)) & 1U) != 0U;
                ow_in.actor_double_riichi = ((f0 >> static_cast<u32>(8 + actor)) & 1U) != 0U;
                ow_in.after_kan = ((f1 >> 29U) & 1U) != 0U;
                ow_in.robbing_kan = ((f1 >> 28U) & 1U) != 0U;
                ow_in.is_haitei = ((f1 >> 30U) & 1U) != 0U;
            } else {
                const State& st_g = states[game];
                target_t = static_cast<int>(st_g.round.target);
                nd = static_cast<int>(st_g.round.next_deck_ix);
                ld = static_cast<int>(st_g.round.last_deck_ix);
#pragma unroll
                for (int p = 0; p < kPlayers; ++p) {
                    total_melds += static_cast<int>(st_g.players.meld_counts[p]);
                }
                v72_detail::v72_add_melds_face34(ws.melds, actor_mc, hero_full);
                const int win_face =
                    (target_t >= 0 && target_t < kTileTypesWithRed) ? to_tile_type(target_t) : -1;
                if (!can_tsumo && win_face >= 0 && win_face < kTileTypes) {
                    ++hero_full[win_face];
                }

                round_limit = static_cast<int>(st_g.round.round_limit);
                for (int d = 0; d < kMaxDoraIndicators; ++d) {
                    const int di = static_cast<int>(st_g.round.dora_indicators[d]);
                    if (di >= 0 && di < kTileTypesWithRed) {
                        ++num_omote_dora;
                        if (actor_rii && cfg.rules.enable_ura_dora) {
                            const int ui = static_cast<int>(st_g.round.ura_dora_indicators[d]);
                            if (ui >= 0 && ui < kTileTypesWithRed) {
                                const int df = v72_detail::dora_next_face(to_tile_type(ui));
                                obs_ura_k += hero_full[df];
                            }
                        }
                    }
                }
#pragma unroll
                for (int p = 0; p < kPlayers; ++p) {
                    ow_in.scores_pts[p] = static_cast<std::int32_t>(st_g.round.score[p]) * 100;
                    ow_in.init_wind[p] = static_cast<std::uint8_t>(st_g.round.init_wind[p] & 3);
                }
                ow_in.dealer = static_cast<int>(st_g.round.dealer);
                ow_in.honba = static_cast<int>(st_g.round.honba);
                ow_in.kyotaku = static_cast<int>(st_g.round.kyotaku);
                ow_in.ron_target_seat = static_cast<int>(st_g.round.last_player);
                ow_in.fan_raw = static_cast<int>(st_g.players.fan[actor][kWinCurrentTile]);
                ow_in.fu_raw = static_cast<int>(st_g.players.fu[actor][kWinCurrentTile]);
                ow_in.actor_ippatsu = (st_g.players.ippatsu[actor] != 0);
                ow_in.actor_double_riichi = (st_g.players.double_riichi[actor] != 0);
                ow_in.after_kan = (st_g.round.can_after_kan != 0);
                ow_in.robbing_kan = (st_g.round.kan_declared != 0);
                ow_in.is_haitei = (st_g.round.is_haitei != 0);
            }

            ow_in.actor = actor;
            ow_in.round_num = round_idx;
            ow_in.live_wall = stage2b_clamp_i32(nd - ld + 1, 0, 70);
            ow_in.can_ron = can_ron;
            ow_in.can_tsumo = can_tsumo;
            ow_in.obs_ura_k = obs_ura_k;
            ow_in.actor_riichi = actor_rii;
            ow_in.pure_first_turn = ((kFirstDrawIndex - nd) <= kPlayers) && (total_melds == 0);
            ow_in.pao_active = v72_detail::v72_pao_active_from_melds(ws.melds, actor_mc, cfg.rules);
            ow_in.num_ura_slots = cfg.rules.enable_ura_dora ? num_omote_dora : 0;
            ow_in.cert_rules =
                agari_cert_rules_from_rule_config(cfg.rules, round_limit, kTargetScore * 100);

            const OfferedWinV72Out ow =
                compute_v72_offered_win_features(ow_in, ws.live_or_unseen, hero_full);
            u16* const r34 = dst72 + 34 * kTokenWidthV72;
            u16* const r38 = dst72 + 38 * kTokenWidthV72;
            r34[112] = f2bf(ow.seat34_112_han_norm);
            r34[113] = f2bf(ow.seat34_113_pts_norm);
            r34[114] = f2bf(ow.seat34_114_post_rank);
            r34[115] = f2bf(ow.seat34_115_rank_gain);
            r38[112] = f2bf(ow.match38_112_ends_game);
            r38[113] = f2bf(ow.match38_113_escapes_4th);
            r38[114] = f2bf(ow.match38_114_is_cert_bottom);
            r38[115] = f2bf(ow.match38_115_wins_1st);
            r38[116] = f2bf(ow.match38_116_still_4th_ends);
        }
        // Warp barrier before subsequent dama/claim phases reuse ws.u.
        __syncwarp();
    }

    const bool run_claim = need_claim && (actor_mc >= 0 && actor_mc < kMaxMelds);
    if (need_dama || run_claim) {
        for (int f = lane; f < kTileTypes; f += 32) {
            ws.omote_dora[f] = 0;
        }
        if constexpr (kFromFast) {
            const u32 hm = ws.hm;
            const u32 hp = ws.hp;
            const u32 hs = ws.hs;
            const u32 hz = ws.hz;
            for (int f = lane; f < kTileTypes; f += 32) {
                const u32 word = (f < 9) ? hm : ((f < 18) ? hp : ((f < 27) ? hs : hz));
                const int sh_b = (f < 27) ? ((f % 9) * 3) : ((f - 27) * 3);
                ws.base_h37[f] = static_cast<i8>((word >> static_cast<u32>(sh_b)) & 7U);
            }
            __syncwarp();
            if (lane == 0) {
                const fast::ColdMeta& cm = batch.cold[game];
                for (int d = 0; d < kMaxDoraIndicators; ++d) {
                    const int di = static_cast<int>(cm.dora_indicators[d]);
                    if (di >= 0 && di < kTileTypesWithRed) {
                        const int df = v72_detail::dora_next_face(to_tile_type(di));
                        ws.omote_dora[df] = static_cast<i8>(ws.omote_dora[df] + 1);
                    }
                }
                const i8 rm = static_cast<i8>((hz >> 21U) & 1U);
                const i8 rp5 = static_cast<i8>((hz >> 22U) & 1U);
                const i8 rs = static_cast<i8>((hz >> 23U) & 1U);
                ws.base_h37[34] = rm;
                ws.base_h37[35] = rp5;
                ws.base_h37[36] = rs;
                if (rm != 0 && ws.base_h37[4] > 0) {
                    ws.base_h37[4] = static_cast<i8>(ws.base_h37[4] - 1);
                }
                if (rp5 != 0 && ws.base_h37[13] > 0) {
                    ws.base_h37[13] = static_cast<i8>(ws.base_h37[13] - 1);
                }
                if (rs != 0 && ws.base_h37[22] > 0) {
                    ws.base_h37[22] = static_cast<i8>(ws.base_h37[22] - 1);
                }
            }
        } else {
            const State& st_g = states[game];
            for (int f = lane; f < kTileTypesWithRed; f += 32) {
                ws.base_h37[f] = st_g.players.hand_with_red[actor][f];
            }
            __syncwarp();
            if (lane == 0) {
                for (int d = 0; d < kMaxDoraIndicators; ++d) {
                    const int di = static_cast<int>(st_g.round.dora_indicators[d]);
                    if (di >= 0 && di < kTileTypesWithRed) {
                        const int df = v72_detail::dora_next_face(to_tile_type(di));
                        ws.omote_dora[df] = static_cast<i8>(ws.omote_dora[df] + 1);
                    }
                }
            }
        }
        __syncwarp();

        const int round_wind = (round_idx / 4) & 3;
        if (need_dama) {
            if (lane == 0) {
                DamaScoreCtxV72& sctx = ws.sctx;
                sctx = DamaScoreCtxV72{};
                int nd_d = 0;
                int ld_d = 0;
                int rl_d = 7;
                if constexpr (kFromFast) {
                    const fast::ColdMeta& cm = batch.cold[game];
#pragma unroll
                    for (int p = 0; p < kPlayers; ++p) {
                        sctx.scores_pts[p] = static_cast<std::int32_t>(cm.score[p]) * 100;
                        sctx.init_wind[p] = static_cast<std::uint8_t>(cm.init_wind[p] & 3);
                    }
                    sctx.dealer = static_cast<int>((ws.f1 >> 10U) & 3U);
                    sctx.honba = static_cast<int>(cm.honba);
                    sctx.kyotaku = static_cast<int>(cm.kyotaku);
                    nd_d = static_cast<int>(static_cast<i8>(ws.rp & 0xFFU));
                    ld_d = static_cast<int>(static_cast<i8>((ws.rp >> 8U) & 0xFFU));
                    rl_d = static_cast<int>(cm.round_limit);
                } else {
                    const State& st_g = states[game];
#pragma unroll
                    for (int p = 0; p < kPlayers; ++p) {
                        sctx.scores_pts[p] = static_cast<std::int32_t>(st_g.round.score[p]) * 100;
                        sctx.init_wind[p] = static_cast<std::uint8_t>(st_g.round.init_wind[p] & 3);
                    }
                    sctx.dealer = static_cast<int>(st_g.round.dealer);
                    sctx.honba = static_cast<int>(st_g.round.honba);
                    sctx.kyotaku = static_cast<int>(st_g.round.kyotaku);
                    nd_d = static_cast<int>(st_g.round.next_deck_ix);
                    ld_d = static_cast<int>(st_g.round.last_deck_ix);
                    rl_d = static_cast<int>(st_g.round.round_limit);
                }
                sctx.actor = actor;
                sctx.round_num = round_idx;
                sctx.live_wall = stage2b_clamp_i32(nd_d - ld_d + 1, 0, 70);
                sctx.unseen_total = ws.unseen_total;
                sctx.cert_rules =
                    agari_cert_rules_from_rule_config(cfg.rules, rl_d, kTargetScore * 100);
            }
            __syncwarp();

            const bool is_disc_tenpai = (tenpai_disc_mask != 0ULL);
            const u64 active_mask = is_disc_tenpai ? tenpai_disc_mask : own_wait_mask;
            const int n_active = __popcll(static_cast<unsigned long long>(active_mask));
            float lane_best_dama_han = 0.0F;
            i8* const lh = ws.u.dama.lane_h37[lane];

            for (int k = lane; k < n_active; k += 32) {
                const int f = stage2b_select_bit64(active_mask, k);
                const i8* eval_h37 = ws.base_h37;
                u64 wm = 1ULL << static_cast<u32>(f);
                if (is_disc_tenpai) {
                    const int rm_idx = (is_five_type(f) && ws.base_h37[f] <= 0) ? to_red(f) : f;
                    if (ws.base_h37[rm_idx] <= 0) {
                        continue;
                    }
                    for (int t = 0; t < kTileTypesWithRed; ++t) {
                        lh[t] = ws.base_h37[t];
                    }
                    lh[rm_idx] = static_cast<i8>(lh[rm_idx] - 1);
                    eval_h37 = lh;
                    wm = v72_detail::v72_wait_mask_13(cfg.tables, lh, actor_mc);
                }
                const DamaWaitV72Out dw = compute_v72_dama_yaku_for_waits(
                    cfg.tables,
                    eval_h37,
                    ws.melds,
                    actor_mc,
                    actor_concealed,
                    wm,
                    ws.live_or_unseen,
                    round_wind,
                    actor_sw,
                    ws.omote_dora,
                    cfg.rules.use_red_fives,
                    cfg.rules.enable_single_double_yakuman,
                    &ws.sctx,
                    !is_disc_tenpai
                );
                u16* const rw = dst72 + f * kTokenWidthV72;
                rw[112] = f2bf(dw.dama_yaku_live_frac);
                rw[113] = f2bf(dw.dama_han_live_avg);
                rw[114] = f2bf(dw.riichi_han_live_avg);
                rw[115] = f2bf(dw.dama_ron_avg_rank_gain);
                rw[116] = f2bf(dw.dama_tsumo_avg_rank_gain);
                rw[117] = f2bf(dw.riichi_minus_dama_rank_gain);
                rw[118] = f2bf(dw.dama_win_ends_game_frac);
                rw[119] = f2bf(dw.dama_win_still_4th_ends_frac);
                rw[120] = f2bf(dw.riichi_stick_rank_risk);
                rw[121] = f2bf(dw.hit_within_1_draw);
                rw[122] = f2bf(dw.hit_within_3_draws);
                if (dw.dama_han_live_avg > lane_best_dama_han) {
                    lane_best_dama_han = dw.dama_han_live_avg;
                }
            }
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                const float ov = __shfl_xor_sync(kV72FullWarpMask, lane_best_dama_han, off);
                if (ov > lane_best_dama_han) {
                    lane_best_dama_han = ov;
                }
            }
            if (lane == 0) {
                dst72[38 * kTokenWidthV72 + 117] = f2bf(lane_best_dama_han);
            }
            // Warp barrier before run_claim reuses ws.u.
            __syncwarp();
        }

        if (run_claim) {
            compute_v72_claim_lookahead_warp(cfg, ws, dst72, round_wind, lane);
        }
    }
}

struct alignas(16) PrivWarpScratch {
    u64 cw[kPlayers];
    u16 melds[kPlayers][kMaxMelds];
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
    u8 riichi[kPlayers];
    u8 concealed[kPlayers];
    i8 opp_sh[3];
    u8 opp_dora[3];
    u8 opp_red[3];
    u8 opp_ura[3];
    u8 opp_deal_in_nf[3];
    u16 opp_wait_live[3];
    int actor;
    int wall_rem;
    int unseen_rem;
    int wall_red5;
    int hero_deal_in;
    int hero_nf_deal_in;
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

    // 1. Copy public [39, 128] -> priv [39, 144] cols 0..127 & zero cols 128..143 using ALL 32 lanes!
    u16* dst144 = nullptr;
    if (views.out_priv72_bf16 != nullptr) {
        const u16* src128 = views.tok_v72_bf16 + static_cast<std::size_t>(game) * kTokenFloatsV72;
        dst144 = views.out_priv72_bf16 + static_cast<std::size_t>(game) * kPrivTokenFloatsV72;
        const auto* src128_u4 = reinterpret_cast<const uint4*>(src128);
        auto* dst144_u4 = reinterpret_cast<uint4*>(dst144);
        const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);
        constexpr int kPubU4 = kTokenWidthV72 / 8;  // 16
        constexpr int kPrivU4 = kPrivTokenWidthV72 / 8;  // 18
        for (int idx = lane; idx < kTokenCountV72 * kPrivU4; idx += 32) {
            const int row = idx / kPrivU4;
            const int c4 = idx % kPrivU4;
            dst144_u4[idx] = (c4 < kPubU4) ? src128_u4[row * kPubU4 + c4] : z4;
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
        if (lane < kPlayers * kMaxMelds) {
            ws.melds[lane >> 2][lane & 3] = batch.melds[fast::aosoa_idx(game, 16, lane)];
        }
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
                cw |= v72_detail::v72_kokushi_wait_mask(hm, hp, hs, hz);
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
                ws.riichi[p] = static_cast<u8>((f0 >> static_cast<u32>(p)) & 1U);
                ws.concealed[p] = static_cast<u8>((f0 >> static_cast<u32>(24 + p)) & 1U);
            }
            const int nd = static_cast<int>(static_cast<i8>(rp & 0xFFU));
            const int ld = static_cast<int>(static_cast<i8>((rp >> 8U) & 0xFFU));
            const int n_kan_doras = static_cast<int>((rp >> 24U) & 7U);
            const int n_dora = revealed_omote_dora_count(n_kan_doras, cfg.rules.enable_kan_dora);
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
            const int raw_hi = (dk[kDeckPerSeatFlagOff] != 0U) ? kFirstDrawIndex : nd;
            const int hi_ix = (raw_hi < kPhysicalTiles) ? raw_hi : (kPhysicalTiles - 1);
            int live_left = ws.wall_rem;
            for (int ix = hi_ix; ix >= 0; --ix) {
                if (!deck_slot_is_unseen(
                        ix,
                        hi_ix,
                        n_kan_doras,
                        total_kans,
                        cfg.rules.enable_kan_dora
                    )) {
                    continue;
                }
                const int tile = static_cast<int>(dk[ix]);
                if (tile >= 0 && tile < kTileTypesWithRed) {
                    ws.unseen_bag[to_tile_type(tile)] += 1U;
                    ++urem;
                    if (is_red_tile(tile)) {
                        urm |= static_cast<u8>(1U << static_cast<u32>(tile - 34));
                    }
                    if (ix >= ld && live_left > 0) {
                        ws.wall_bag[to_tile_type(tile)] += 1U;
                        if (is_red_tile(tile)) {
                            ++wred;
                            wrm |= static_cast<u8>(1U << static_cast<u32>(tile - 34));
                        }
                        --live_left;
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
        if (lane < kPlayers * kMaxMelds) {
            ws.melds[lane >> 2][lane & 3] = st.players.melds[lane >> 2][lane & 3];
        }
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
            ws.riichi[p] = st.players.riichi[p] ? 1U : 0U;
            ws.concealed[p] = st.players.is_hand_concealed[p] ? 1U : 0U;
            const u32 hm_p = hm | (sm << 27U);
            const u32 hp_p = hp | (sp << 27U);
            const u32 hs_p = hs | (ss << 27U);
            u64 cw = fast::fast_can_win_mask(tables, hm_p, hp_p, hs_p, hz);
            if (ws.mc[p] == 0U) {
                cw |= v72_detail::v72_kokushi_wait_mask(hm_p, hp_p, hs_p, hz);
            }
            ws.cw[p] = cw;
        }
        if (lane == 0) {
            ws.actor = static_cast<int>(st.current_player);
            const int ld = static_cast<int>(st.round.last_deck_ix);
            const int nd = static_cast<int>(st.round.next_deck_ix);
            const int n_kan_doras = static_cast<int>(st.round.n_kan_doras);
            const int n_dora = revealed_omote_dora_count(n_kan_doras, cfg.rules.enable_kan_dora);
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
            const int raw_hi = (st.round.per_seat_queues != 0U) ? kFirstDrawIndex : nd;
            const int hi_ix = (raw_hi < kPhysicalTiles) ? raw_hi : (kPhysicalTiles - 1);
            int live_left = ws.wall_rem;
            for (int ix = hi_ix; ix >= 0; --ix) {
                if (!deck_slot_is_unseen(
                        ix,
                        hi_ix,
                        n_kan_doras,
                        total_kans,
                        cfg.rules.enable_kan_dora
                    )) {
                    continue;
                }
                const int tile = static_cast<int>(st.round.deck[ix]);
                if (tile >= 0 && tile < kTileTypesWithRed) {
                    ws.unseen_bag[to_tile_type(tile)] += 1U;
                    ++urem;
                    if (is_red_tile(tile)) {
                        urm |= static_cast<u8>(1U << static_cast<u32>(tile - 34));
                    }
                    if (ix >= ld && live_left > 0) {
                        ws.wall_bag[to_tile_type(tile)] += 1U;
                        if (is_red_tile(tile)) {
                            ++wred;
                            wrm |= static_cast<u8>(1U << static_cast<u32>(tile - 34));
                        }
                        --live_left;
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
    if (dst144 != nullptr) {
        constexpr int kP = kTokenWidthV72;
        const bool fact_a = cfg.privq_factorization_a;
        // 3a. Per-opponent summary stats in parallel (lanes 0..2) + hero deal-in (lane 3).
        if (lane < 3) {
            const int o = lane;
            const int op = (actor + 1 + o) & 3;
            const int opp_sh = opp_shanten_dev(tables, ws.hand[op], static_cast<int>(ws.mc[op]));
            int opp_dora = 0;
            int ura_cnt = 0;
            int wait_live = 0;
            int deal_in_nf = 0;
            const u64 wm = ws.cw[op];
            const bool fur = ws.furiten[op] != 0U;
            for (int f = 0; f < kTileTypes; ++f) {
                opp_dora += static_cast<int>(ws.hand[op][f]) * static_cast<int>(ws.dora_mult[f]);
                if (!fact_a) {
                    ura_cnt += static_cast<int>(ws.hand[op][f]) * static_cast<int>(ws.ura_mult[f]);
                }
                if (((wm >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                    wait_live += static_cast<int>(fact_a ? ws.unseen_bag[f] : ws.wall_bag[f]);
                    if (!fur) {
                        deal_in_nf += static_cast<int>(ws.hand[actor][f]);
                    }
                }
            }
            int red_cnt = __popc(static_cast<u32>(ws.hand_red_mask[op]) & 7U);
            const int op_mc = static_cast<int>(ws.mc[op]);
            const bool use_red = cfg.rules.use_red_fives;
            for (int m = 0; m < op_mc && m < kMaxMelds; ++m) {
                const u16 mw = ws.melds[op][m];
                if (meld_is_empty(mw)) {
                    continue;
                }
                const int tf = meld_target_type(mw);
                if (meld_is_chi(mw)) {
                    const int lo = clamp_int(tf - chi_index(meld_action(mw)), 0, 31);
                    opp_dora += static_cast<int>(ws.dora_mult[lo]) +
                        static_cast<int>(ws.dora_mult[lo + 1]) +
                        static_cast<int>(ws.dora_mult[lo + 2]);
                    if (!fact_a) {
                        ura_cnt += static_cast<int>(ws.ura_mult[lo]) +
                            static_cast<int>(ws.ura_mult[lo + 1]) +
                            static_cast<int>(ws.ura_mult[lo + 2]);
                    }
                } else if (tf >= 0 && tf < kTileTypes) {
                    const int mult = meld_is_kan(mw) ? 4 : 3;
                    opp_dora += mult * static_cast<int>(ws.dora_mult[tf]);
                    if (!fact_a) {
                        ura_cnt += mult * static_cast<int>(ws.ura_mult[tf]);
                    }
                }
                if (use_red && meld_contains_red(mw)) {
                    ++red_cnt;
                }
            }
            ws.opp_sh[o] = static_cast<i8>(opp_sh);
            ws.opp_dora[o] = static_cast<u8>(opp_dora);
            ws.opp_red[o] = static_cast<u8>(red_cnt);
            ws.opp_ura[o] = static_cast<u8>(ura_cnt);
            ws.opp_wait_live[o] = static_cast<u16>(wait_live);
            ws.opp_deal_in_nf[o] = static_cast<u8>(deal_in_nf);
        }
        if (lane == 3) {
            const int o0 = (actor + 1) & 3;
            const int o1 = (actor + 2) & 3;
            const int o2 = (actor + 3) & 3;
            const u64 any_w_mask = ws.cw[o0] | ws.cw[o1] | ws.cw[o2];
            const u64 any_nf_mask = ((ws.furiten[o0] == 0U) ? ws.cw[o0] : 0ULL) |
                ((ws.furiten[o1] == 0U) ? ws.cw[o1] : 0ULL) |
                ((ws.furiten[o2] == 0U) ? ws.cw[o2] : 0ULL);
            int hdi = 0;
            int hdi_nf = 0;
            for (int f = 0; f < kTileTypes; ++f) {
                const u64 fb = 1ULL << static_cast<u32>(f);
                if ((any_w_mask & fb) != 0ULL) {
                    hdi += static_cast<int>(ws.hand[actor][f]);
                }
                if ((any_nf_mask & fb) != 0ULL) {
                    hdi_nf += static_cast<int>(ws.hand[actor][f]);
                }
            }
            ws.hero_deal_in = hdi;
            ws.hero_nf_deal_in = hdi_nf;
            ws.total_opp_tenpai = (ws.cw[o0] != 0ULL ? 1 : 0) + (ws.cw[o1] != 0ULL ? 1 : 0) +
                (ws.cw[o2] != 0ULL ? 1 : 0);
        }
        __syncwarp();

        // 3b. Tile rows 0..33 cols 128..143 via TWO packed 16-byte uint4 stores!
        const int o0 = (actor + 1) & 3;
        const int o1 = (actor + 2) & 3;
        const int o2 = (actor + 3) & 3;
        const int dr0 = static_cast<int>(ws.opp_dora[0]) + static_cast<int>(ws.opp_red[0]);
        const int dr1 = static_cast<int>(ws.opp_dora[1]) + static_cast<int>(ws.opp_red[1]);
        const int dr2 = static_cast<int>(ws.opp_dora[2]) + static_cast<int>(ws.opp_red[2]);
        for (int f = lane; f < kTileTypes; f += 32) {
            const u64 fb = 1ULL << static_cast<u32>(f);
            const u16 h0 = f2bf(static_cast<float>(ws.hand[o0][f]) * 0.25F);
            const u16 h1 = f2bf(static_cast<float>(ws.hand[o1][f]) * 0.25F);
            const u16 h2 = f2bf(static_cast<float>(ws.hand[o2][f]) * 0.25F);
            const u8 bag_f = fact_a ? ws.unseen_bag[f] : ws.wall_bag[f];
            const u16 wb = f2bf(static_cast<float>(bag_f) * 0.25F);
            const bool bw0 = (ws.cw[o0] & fb) != 0ULL;
            const bool bw1 = (ws.cw[o1] & fb) != 0ULL;
            const bool bw2 = (ws.cw[o2] & fb) != 0ULL;
            const u16 w0 = f2bf(bw0 ? 1.0F : 0.0F);
            const u16 w1 = f2bf(bw1 ? 1.0F : 0.0F);
            const u16 w2 = f2bf(bw2 ? 1.0F : 0.0F);
            const u16 ur =
                fact_a ? static_cast<u16>(0U) : f2bf(static_cast<float>(ws.ura_mult[f]) * 0.25F);

            const bool nf0 = bw0 && (ws.furiten[o0] == 0U);
            const bool nf1 = bw1 && (ws.furiten[o1] == 0U);
            const bool nf2 = bw2 && (ws.furiten[o2] == 0U);
            int max_dw = 0;
            if (nf0 && dr0 > max_dw) {
                max_dw = dr0;
            }
            if (nf1 && dr1 > max_dw) {
                max_dw = dr1;
            }
            if (nf2 && dr2 > max_dw) {
                max_dw = dr2;
            }
            const bool any_rii_w = (bw0 && ws.riichi[o0] != 0U) || (bw1 && ws.riichi[o1] != 0U) ||
                (bw2 && ws.riichi[o2] != 0U);
            const bool any_dama_w = (bw0 && ws.riichi[o0] == 0U && ws.concealed[o0] != 0U) ||
                (bw1 && ws.riichi[o1] == 0U && ws.concealed[o1] != 0U) ||
                (bw2 && ws.riichi[o2] == 0U && ws.concealed[o2] != 0U);

            auto* r4 = reinterpret_cast<uint4*>(dst144 + f * kPrivTokenWidthV72 + kP);
            r4[0] = make_uint4(pack2(h0, h1), pack2(h2, wb), pack2(w0, w1), pack2(w2, ur));
            r4[1] = make_uint4(
                pack2(f2bf(nf0 ? 1.0F : 0.0F), f2bf(nf1 ? 1.0F : 0.0F)),
                pack2(f2bf(nf2 ? 1.0F : 0.0F), f2bf((nf0 || nf1 || nf2) ? 1.0F : 0.0F)),
                pack2(
                    f2bf(clamp01(static_cast<float>(max_dw) * 0.125F)),
                    f2bf(any_rii_w ? 1.0F : 0.0F)
                ),
                pack2(f2bf(any_dama_w ? 1.0F : 0.0F), 0U)
            );
        }

        // 4. Opponent seat rows 35..37 cols 128..143 (lanes 0..2 in parallel!).
        if (lane < 3) {
            const int o = lane;
            const int op = (actor + 1 + o) & 3;
            u16* r = dst144 + (35 + o) * kPrivTokenWidthV72;
            const int opp_sh = static_cast<int>(ws.opp_sh[o]);
            const int wait_live = static_cast<int>(ws.opp_wait_live[o]);
            const bool tenpai = ws.cw[op] != 0ULL;
            const bool fur = ws.furiten[op] != 0U;
            const int red_cnt = static_cast<int>(ws.opp_red[o]);
            const int opp_dora = static_cast<int>(ws.opp_dora[o]);
            const int ura_cnt = static_cast<int>(ws.opp_ura[o]);
            r[kP + 0] = f2bf(clamp01(__fdiv_rn(static_cast<float>(opp_sh), 7.0F)));
            r[kP + 1] = f2bf(clamp01(static_cast<float>(wait_live) * (1.0F / 32.0F)));
            r[kP + 2] = f2bf(tenpai ? 1.0F : 0.0F);
            r[kP + 3] = f2bf(fur ? 1.0F : 0.0F);
            r[kP + 4] = f2bf(clamp01(__fdiv_rn(static_cast<float>(red_cnt), 3.0F)));
            r[kP + 5] = f2bf(clamp01(static_cast<float>(opp_dora) * 0.125F));
            r[kP + 6] =
                fact_a ? static_cast<u16>(0U) : f2bf(clamp01(static_cast<float>(ura_cnt) * 0.125F));
            r[kP + 7] = f2bf(clamp01(__fdiv_rn(static_cast<float>(ws.hero_deal_in), 14.0F)));
            r[kP + 8] = f2bf(clamp01(__fdiv_rn(static_cast<float>(ws.opp_deal_in_nf[o]), 14.0F)));
            r[kP + 9] = f2bf(opp_sh == 1 ? 1.0F : 0.0F);
            r[kP + 10] =
                f2bf((tenpai && ws.riichi[op] == 0U && ws.concealed[op] != 0U) ? 1.0F : 0.0F);
            r[kP + 11] = f2bf(clamp01(static_cast<float>(opp_dora + red_cnt) * 0.125F));
            r[kP + 12] = !fur ? f2bf(clamp01(static_cast<float>(wait_live) * (1.0F / 32.0F))) : 0U;
        }

        // 5. Hero seat row 34 & Match row 38 cols 128..143 on lane 3.
        if (lane == 3) {
            u16* r34 = dst144 + 34 * kPrivTokenWidthV72;
            u16* r38 = dst144 + 38 * kPrivTokenWidthV72;
            const int red5_cnt =
                fact_a ? __popc(static_cast<u32>(ws.unseen_red_mask) & 7U) : ws.wall_red5;
            int n_ii = 0;
            int n_dama = 0;
            bool any_ft = false;
            int sum_dr = 0;
            int max_dr = 0;
            int min_sh = 14;
            int sum_wl = 0;
            int sum_r5 = 0;
#pragma unroll
            for (int o = 0; o < 3; ++o) {
                const int op = (actor + 1 + o) & 3;
                const int sh = static_cast<int>(ws.opp_sh[o]);
                const bool tp = ws.cw[op] != 0ULL;
                const int dr = static_cast<int>(ws.opp_dora[o]) + static_cast<int>(ws.opp_red[o]);
                if (sh == 1) {
                    ++n_ii;
                }
                if (tp && ws.riichi[op] == 0U && ws.concealed[op] != 0U) {
                    ++n_dama;
                }
                if (tp && ws.furiten[op] != 0U) {
                    any_ft = true;
                }
                sum_dr += dr;
                if (dr > max_dr) {
                    max_dr = dr;
                }
                if (sh < min_sh) {
                    min_sh = sh;
                }
                sum_wl += static_cast<int>(ws.opp_wait_live[o]);
                sum_r5 += static_cast<int>(ws.opp_red[o]);
            }
            r34[kP + 0] = f2bf(clamp01(__fdiv_rn(static_cast<float>(ws.hero_deal_in), 14.0F)));
            r34[kP + 4] = f2bf(__fdiv_rn(static_cast<float>(ws.total_opp_tenpai), 3.0F));
            r34[kP + 8] = f2bf(ws.hero_nf_deal_in > 0 ? 1.0F : 0.0F);
            r34[kP + 9] = f2bf(__fdiv_rn(static_cast<float>(n_ii), 3.0F));
            r34[kP + 10] = f2bf(clamp01(static_cast<float>(sum_dr) * 0.125F));
            r34[kP + 11] = f2bf(clamp01(__fdiv_rn(static_cast<float>(max_dr), 6.0F)));
            r34[kP + 12] = f2bf(__fdiv_rn(static_cast<float>(n_dama), 3.0F));
            r34[kP + 13] = f2bf(any_ft ? 1.0F : 0.0F);

            r38[kP + 0] = f2bf(clamp01(__fdiv_rn(static_cast<float>(red5_cnt), 3.0F)));
            r38[kP + 1] = f2bf(__fdiv_rn(static_cast<float>(ws.total_opp_tenpai), 3.0F));
            r38[kP + 2] = f2bf(__fdiv_rn(static_cast<float>(ws.wall_rem), 70.0F));
            r38[kP + 8] = f2bf(clamp01(__fdiv_rn(static_cast<float>(min_sh), 7.0F)));
            r38[kP + 9] = f2bf(clamp01(static_cast<float>(sum_wl) * (1.0F / 32.0F)));
            r38[kP + 10] = f2bf(clamp01(__fdiv_rn(static_cast<float>(sum_r5), 3.0F)));
            r38[kP + 11] = f2bf(__fdiv_rn(static_cast<float>(n_dama), 3.0F));
            r38[kP + 12] = f2bf(__fdiv_rn(static_cast<float>(n_ii), 3.0F));
            r38[kP + 13] = f2bf(any_ft ? 1.0F : 0.0F);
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
    auto* const s = static_cast<cudaStream_t>(stream);
    v72_wire_extend_public_kernel<false>
        <<<blocks, kV72BlockThreads, 0, s>>>(fast::DeviceBatch{}, states, cfg, views);
    const unsigned int s2b_blocks =
        (static_cast<unsigned int>(cfg.games) + static_cast<unsigned int>(kV72Stage2BWarps) - 1U) /
        static_cast<unsigned int>(kV72Stage2BWarps);
    v72_tenpai_dama_yaku_kernel<false>
        <<<s2b_blocks, kV72Stage2BThreads, 0, s>>>(fast::DeviceBatch{}, states, cfg, views);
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
    auto* const s = static_cast<cudaStream_t>(stream);
    v72_wire_extend_public_kernel<true>
        <<<blocks, kV72BlockThreads, 0, s>>>(batch, nullptr, cfg, views);
    const unsigned int s2b_blocks =
        (static_cast<unsigned int>(cfg.games) + static_cast<unsigned int>(kV72Stage2BWarps) - 1U) /
        static_cast<unsigned int>(kV72Stage2BWarps);
    v72_tenpai_dama_yaku_kernel<true>
        <<<s2b_blocks, kV72Stage2BThreads, 0, s>>>(batch, nullptr, cfg, views);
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
    eff_cfg.privq_factorization_a =
        cfg.privq_factorization_a || cfg.meta.privq_factorization_a || g_tls_privq_factorization_a;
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
    eff_cfg.privq_factorization_a =
        cfg.privq_factorization_a || cfg.meta.privq_factorization_a || g_tls_privq_factorization_a;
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
