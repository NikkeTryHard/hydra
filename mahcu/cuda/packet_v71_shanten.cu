// Zero-spill warp-cooperative v7.1 shanten + exact 1-step live ukeire kernel.
//
// Stage 1 of the 2-kernel v7.1 packet pipeline (`packet_v71_shanten` ->
// `packet_v71_core`). 8 warps/CTA (`__launch_bounds__(256, 4)`), 6-bit packed
// `ShDp32` registers (ZERO local arrays -> ironclad `STACK: 0`), exact
// L2-cached `__ldg` shanten & 1-step live ukeire covering same-group `(d, a)`
// pairs, `meld_count == 0` chiitoi/kokushi gate, `hand_after_d[a] < 4`
// carry/karaten guard, and `a == d` backstep into L2-resident `ShantenOutV71`.
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "fast_state.hpp"
#include "mahcu/common.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/river.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/token_wire_v71.hpp"

namespace mahcu::cuda_detail {
namespace {

constexpr int kShWarpsPerBlock = 8;
constexpr unsigned int kShBlockThreads = static_cast<unsigned int>(kShWarpsPerBlock * 32);
constexpr unsigned int kFullWarp = 0xFFFFFFFFU;

// Five 6-bit DP costs (0..63) packed into two scalar u32s -> zero local arrays!
struct ShDp32 {
    u32 w0;
    u32 w1;
};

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

__device__ __forceinline__ ShDp32 unpack_dp32(u32 packed) {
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

__device__ __forceinline__ ShDp32 merge_dp32(ShDp32 a, ShDp32 b) {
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
            const u32 c1a = a1 + b0;
            const u32 c1b = a0 + b1;
            const u32 c1 = c1a < c1b ? c1a : c1b;
            best1 = c1 < best1 ? c1 : best1;
        }
        o0 |= best0 << static_cast<u32>(s * 6);
        o1 |= best1 << static_cast<u32>(s * 6);
    }
    return ShDp32{o0, o1};
}

template <int kTarget>
__device__ __forceinline__ int combine_fixed32(ShDp32 a, ShDp32 b) {
    u32 best = 63U;
#pragma unroll
    for (int k = 0; k <= kTarget; ++k) {
        const u32 sa = static_cast<u32>((kTarget - k) * 6);
        const u32 sb = static_cast<u32>(k * 6);
        const u32 a0 = (a.w0 >> sa) & 0x3FU;
        const u32 a1 = (a.w1 >> sa) & 0x3FU;
        const u32 b0 = (b.w0 >> sb) & 0x3FU;
        const u32 b1 = (b.w1 >> sb) & 0x3FU;
        const u32 c1a = a1 + b0;
        const u32 c1b = a0 + b1;
        const u32 c1 = c1a < c1b ? c1a : c1b;
        best = c1 < best ? c1 : best;
    }
    return static_cast<int>(best);
}

__device__ __forceinline__ int combine_at_t32(ShDp32 a, ShDp32 b, int t) {
    switch (t) {
        case 0:
            return combine_fixed32<0>(a, b);
        case 1:
            return combine_fixed32<1>(a, b);
        case 2:
            return combine_fixed32<2>(a, b);
        case 3:
            return combine_fixed32<3>(a, b);
        default:
            return combine_fixed32<4>(a, b);
    }
}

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

template <typename Loader>
__global__ __launch_bounds__(kShBlockThreads, 4) void packet_v71_shanten_kernel(
    Loader loader,
    Tables tables,
    ShantenOutV71* MAHCU_RESTRICT out_global,
    const u8* MAHCU_RESTRICT public_view_mask,
    int games
) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int game = static_cast<int>(blockIdx.x) * kShWarpsPerBlock + warp;
    if (game >= games) {
        return;
    }
    __shared__ alignas(16) unsigned char raw_smem[kShWarpsPerBlock * sizeof(ShantenWarpScratch)];
    auto& ws = *reinterpret_cast<ShantenWarpScratch*>(
        raw_smem + static_cast<std::size_t>(warp) * sizeof(ShantenWarpScratch)
    );
    for (int f = lane; f < kTileTypes; f += 32) {
        ws.seen[f] = 0U;
        ws.dora_mult_u32[f] = 0U;
    }
    auto* out_q = reinterpret_cast<uint4*>(&ws.out);
    if (lane < static_cast<int>(sizeof(ShantenOutV71) / sizeof(uint4))) {
        out_q[lane] = make_uint4(0U, 0U, 0U, 0U);
    }
    if (lane == 0) {
        ws.pub_red_mask = 0U;
        ws.public_view = (public_view_mask != nullptr && public_view_mask[game] != 0U) ? 1U : 0U;
    }
    __syncwarp();
    for (int f = lane; f < kTileTypes; f += 32) {
        ws.out.d_min[f] = 14;
        ws.out.d_norm[f] = 14;
        ws.out.d_pairs[f] = 14;
        ws.out.d_orph[f] = 14;
    }
    if (lane == 0) {
        ws.out.full_sh = 14;
        ws.out.min_d_sh = 14;
    }
    if (ws.public_view != 0U) {
        __syncwarp();
        if (lane < static_cast<int>(sizeof(ShantenOutV71) / sizeof(uint4))) {
            reinterpret_cast<uint4*>(&out_global[game])[lane] = out_q[lane];
        }
        return;
    }

    loader.load(game, ws, lane);
    __syncwarp();
    for (int f = lane; f < kTileTypes; f += 32) {
        const u32 s = ws.seen[f] + static_cast<u32>(ws.hand[f]);
        ws.tiles_seen[f] = static_cast<u8>(s > 4U ? 4U : s);
        ws.dora_mult[f] = static_cast<u8>(ws.dora_mult_u32[f]);
    }
    __syncwarp();

    if (lane < 4) {
        int code = lane == 3 ? static_cast<int>(kSuitCodeCount) : 0;
        const int base_f = lane * 9;
        const int span = lane == 3 ? 7 : 9;
        for (int r = 0; r < span; ++r) {
            code += static_cast<int>(ws.hand[base_f + r]) * pow5(lane == 3 ? (r + 2) : r);
        }
        ws.base_code[lane] = code;
        ws.packed_sh[lane] = fast::table_ldg(tables.shanten + static_cast<std::size_t>(code));
    }
    u32 stats = 0U;
    auto acc_s = [&](int f) {
        const u32 c = static_cast<u32>(ws.hand[f]);
        u32 s = ((c >= 2U) ? 1U : 0U) + ((c > 0U) ? (1U << 5U) : 0U);
        if (is_orphan_tile(f)) {
            s += ((c >= 2U) ? (1U << 11U) : 0U) + ((c > 0U) ? (1U << 16U) : 0U);
        }
        stats += s;
    };
    acc_s(lane);
    if (lane + 32 < kTileTypes) {
        acc_s(lane + 32);
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        stats += __shfl_xor_sync(kFullWarp, stats, off);
    }
    const int base_pairs = static_cast<int>(stats & 0x1FU);
    const int base_kinds = static_cast<int>((stats >> 5U) & 0x3FU);
    const int base_opairs = static_cast<int>((stats >> 11U) & 0x1FU);
    const int base_okinds = static_cast<int>((stats >> 16U) & 0x1FU);
    const int meld_count = ws.meld_count;
    const int tsets = clamp_int(4 - meld_count, 0, 4);
    __syncwarp();

    for (int f = lane; f < kTileTypes; f += 32) {
        const int g = f >= 27 ? 3 : f / 9;
        const int delta = v71_detail::shanten_group_delta(f);
        const int bc = ws.base_code[g];
        ws.u.lut.s_minus[f] = (ws.hand[f] > 0U)
            ? fast::table_ldg(tables.shanten + static_cast<std::size_t>(bc - delta))
            : 0U;
        ws.u.lut.s_plus[f] = (ws.hand[f] < 4U)
            ? fast::table_ldg(tables.shanten + static_cast<std::size_t>(bc + delta))
            : 0U;
    }
    if (lane < 6) {
        const int ga = (lane < 3) ? 0 : ((lane < 5) ? 1 : 2);
        const int gb = (lane < 3) ? (lane + 1) : ((lane < 5) ? (lane - 1) : 3);
        ws.pair_dp[lane] = merge_dp32(unpack_dp32(ws.packed_sh[ga]), unpack_dp32(ws.packed_sh[gb]));
    }
    __syncwarp();
    if (lane < 4) {
        const int g1 = (lane + 1) & 3;
        const int g2 = (lane + 2) & 3;
        const int g3 = (lane + 3) & 3;
        const int pidx = 5 - complement_pair_idx(g1, g2);
        ws.other_dp[lane] = merge_dp32(ws.pair_dp[pidx], unpack_dp32(ws.packed_sh[g3]));
    }
    __syncwarp();

    if (lane == 0) {
        const int fn = combine_at_t32(ws.other_dp[0], unpack_dp32(ws.packed_sh[0]), tsets) - 1;
        int best = fn;
        if (meld_count == 0) {
            const int mk = 7 - base_kinds;
            const int fp = 7 - base_pairs + (mk > 0 ? mk : 0) - 1;
            const int fo = 14 - base_okinds - (base_opairs > 0 ? 1 : 0) - 1;
            best = fp < best ? fp : best;
            best = fo < best ? fo : best;
        }
        ws.out.full_sh = static_cast<i8>(best);
    }
    __syncwarp();
    const int full_sh = static_cast<int>(ws.out.full_sh);

    if (ws.is_discard_node == 0U) {
        u32 wait_lo = 0U, wait_hi = 0U, eff_lo = 0U, eff_hi = 0U;
        int uke_sum = 0, live_w_sum = 0;
        for (int pass = 0; pass < 2; ++pass) {
            const int a = pass * 32 + lane;
            bool is_w = false, is_e = false;
            if (a < kTileTypes && ws.hand[a] < 4U) {
                const int ga = a >= 27 ? 3 : a / 9;
                int nsh =
                    combine_at_t32(ws.other_dp[ga], unpack_dp32(ws.u.lut.s_plus[a]), tsets) - 1;
                if (meld_count == 0) {
                    const int ca = static_cast<int>(ws.hand[a]);
                    const int mka = 7 - (base_kinds + (ca == 0 ? 1 : 0));
                    const int np = 7 - (base_pairs + (ca == 1 ? 1 : 0)) + (mka > 0 ? mka : 0) - 1;
                    const bool ao = is_orphan_tile(a);
                    const int no = 14 - (base_okinds + ((ao && ca == 0) ? 1 : 0)) -
                        ((base_opairs + ((ao && ca == 1) ? 1 : 0)) > 0 ? 1 : 0) - 1;
                    nsh = np < nsh ? np : nsh;
                    nsh = no < nsh ? no : nsh;
                }
                is_w = (nsh == -1);
                is_e = (nsh < full_sh);
                const int live = 4 - static_cast<int>(ws.tiles_seen[a]);
                uke_sum += (is_e && live > 0) ? live : 0;
                live_w_sum += (is_w && full_sh == 0 && live > 0) ? live : 0;
            }
            const u32 wb = __ballot_sync(kFullWarp, is_w);
            const u32 eb = __ballot_sync(kFullWarp, is_e);
            if (pass == 0) {
                wait_lo = wb;
                eff_lo = eb;
            } else {
                wait_hi = wb & 3U;
                eff_hi = eb & 3U;
            }
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            uke_sum += __shfl_xor_sync(kFullWarp, uke_sum, off);
            live_w_sum += __shfl_xor_sync(kFullWarp, live_w_sum, off);
        }
        if (lane == 0) {
            ws.out.is_own_wait_mask =
                static_cast<u64>(wait_lo) | (static_cast<u64>(wait_hi) << 32U);
            ws.out.is_effective_mask = static_cast<u64>(eff_lo) | (static_cast<u64>(eff_hi) << 32U);
            ws.out.max_best_ukeire = static_cast<u8>(uke_sum > 255 ? 255 : uke_sum);
            ws.out.best_tenpai_wait_live = static_cast<u8>(live_w_sum > 255 ? 255 : live_w_sum);
        }
        __syncwarp();
        if (lane < static_cast<int>(sizeof(ShantenOutV71) / sizeof(uint4))) {
            reinterpret_cast<uint4*>(&out_global[game])[lane] = out_q[lane];
        }
        return;
    }

    int local_min = 14;
    u32 held_lo = 0U, held_hi = 0U;
    for (int pass = 0; pass < 2; ++pass) {
        const int d = pass * 32 + lane;
        const bool held = (d < kTileTypes) && (ws.hand[d] > 0U);
        const u32 hb = __ballot_sync(kFullWarp, held);
        if (pass == 0) {
            held_lo = hb;
        } else {
            held_hi = hb & 3U;
        }
        if (held) {
            const int gd = d >= 27 ? 3 : d / 9;
            const int dn =
                combine_at_t32(ws.other_dp[gd], unpack_dp32(ws.u.lut.s_minus[d]), tsets) - 1;
            int dp = 14, dor = 14;
            if (meld_count == 0) {
                const int cd = static_cast<int>(ws.hand[d]);
                const int mkd = 7 - (base_kinds - (cd == 1 ? 1 : 0));
                dp = 7 - (base_pairs - (cd == 2 ? 1 : 0)) + (mkd > 0 ? mkd : 0) - 1;
                const bool od = is_orphan_tile(d);
                dor = 14 - (base_okinds - ((od && cd == 1) ? 1 : 0)) -
                    ((base_opairs - ((od && cd == 2) ? 1 : 0)) > 0 ? 1 : 0) - 1;
            }
            int dm = dn < dp ? dn : dp;
            dm = dor < dm ? dor : dm;
            ws.out.d_norm[d] = static_cast<i8>(dn);
            ws.out.d_pairs[d] = static_cast<i8>(dp);
            ws.out.d_orph[d] = static_cast<i8>(dor);
            ws.out.d_min[d] = static_cast<i8>(dm);
            local_min = dm < local_min ? dm : local_min;
        }
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const int o = __shfl_xor_sync(kFullWarp, local_min, off);
        local_min = o < local_min ? o : local_min;
    }
    const int min_d_sh = local_min;
    if (lane == 0) {
        ws.out.min_d_sh = static_cast<i8>(min_d_sh);
    }
    __syncwarp();

    u64 held_mask = static_cast<u64>(held_lo) | (static_cast<u64>(held_hi) << 32U);
    const u64 own_river = ws.own_river_mask;
    const u32 red_seen_mask = ws.own_red_mask | ws.pub_red_mask;
    u64 riichi_mask = 0ULL, fur_mask = 0ULL, eff_mask = 0ULL;
    int max_best_uke = 0, best_tenpai_live = 0;

    while (held_mask != 0ULL) {
        const int d = __ffsll(static_cast<long long>(held_mask)) - 1;
        held_mask &= held_mask - 1ULL;
        const int gd = d >= 27 ? 3 : d / 9;
        const int dm = static_cast<int>(ws.out.d_min[d]);
        const int cd = static_cast<int>(ws.hand[d]);
        const int pd = base_pairs - (cd == 2 ? 1 : 0);
        const int kd = base_kinds - (cd == 1 ? 1 : 0);
        const bool od = is_orphan_tile(d);
        const int opd = base_opairs - ((od && cd == 2) ? 1 : 0);
        const int okd = base_okinds - ((od && cd == 1) ? 1 : 0);
        const int base_minus_d = ws.base_code[gd] - v71_detail::shanten_group_delta(d);

        if (lane < 3) {
            const int ga = lane < gd ? lane : (lane + 1);
            ws.d_other_dp[lane] = merge_dp32(
                unpack_dp32(ws.u.lut.s_minus[d]),
                ws.pair_dp[complement_pair_idx(gd, ga)]
            );
        }
        __syncwarp();

        int u_live = 0, u_kinds = 0, u_dora = 0;
        bool any_wait = false, any_fur = false;
        u32 d_eff_lo = 0U, d_eff_hi = 0U;
        for (int pass = 0; pass < 2; ++pass) {
            const int a = pass * 32 + lane;
            bool imp = false;
            if (a < kTileTypes) {
                const int ca_after = static_cast<int>(ws.hand[a]) - (a == d ? 1 : 0);
                if (ca_after < 4) {
                    int nsh = full_sh;
                    if (a != d) {
                        const int ga = a >= 27 ? 3 : a / 9;
                        if (ga == gd) {
                            const int code = base_minus_d + v71_detail::shanten_group_delta(a);
                            const u32 w =
                                fast::table_ldg(tables.shanten + static_cast<std::size_t>(code));
                            nsh = combine_at_t32(ws.other_dp[gd], unpack_dp32(w), tsets) - 1;
                        } else {
                            const int slot = ga < gd ? ga : (ga - 1);
                            nsh = combine_at_t32(
                                      ws.d_other_dp[slot],
                                      unpack_dp32(ws.u.lut.s_plus[a]),
                                      tsets
                                  ) -
                                1;
                        }
                        if (meld_count == 0) {
                            const int mk_da = 7 - (kd + (ca_after == 0 ? 1 : 0));
                            const int np =
                                7 - (pd + (ca_after == 1 ? 1 : 0)) + (mk_da > 0 ? mk_da : 0) - 1;
                            const bool ao = is_orphan_tile(a);
                            const int no = 14 - (okd + ((ao && ca_after == 0) ? 1 : 0)) -
                                ((opd + ((ao && ca_after == 1) ? 1 : 0)) > 0 ? 1 : 0) - 1;
                            nsh = np < nsh ? np : nsh;
                            nsh = no < nsh ? no : nsh;
                        }
                    }
                    if (nsh < dm) {
                        imp = true;
                        const int live = 4 - static_cast<int>(ws.tiles_seen[a]);
                        if (live > 0) {
                            u_live += live;
                            ++u_kinds;
                            int db = static_cast<int>(ws.dora_mult[a]) * live;
                            if (is_five_type(a) &&
                                ((red_seen_mask >> static_cast<u32>(a / 9)) & 1U) == 0U) {
                                ++db;
                            }
                            u_dora += db;
                        }
                    }
                    if (dm == 0 && nsh == -1) {
                        any_wait = true;
                        if (a == d || ((own_river >> static_cast<u32>(a)) & 1ULL) != 0ULL) {
                            any_fur = true;
                        }
                    }
                }
            }
            const u32 eb = __ballot_sync(kFullWarp, imp);
            if (pass == 0) {
                d_eff_lo = eb;
            } else {
                d_eff_hi = eb & 3U;
            }
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            u_live += __shfl_xor_sync(kFullWarp, u_live, off);
            u_kinds += __shfl_xor_sync(kFullWarp, u_kinds, off);
            u_dora += __shfl_xor_sync(kFullWarp, u_dora, off);
        }
        const bool w_any = __any_sync(kFullWarp, any_wait);
        const bool f_any = __any_sync(kFullWarp, any_fur);
        if (lane == 0) {
            ws.out.ukeire_live[d] = static_cast<u8>(u_live > 255 ? 255 : u_live);
            ws.out.ukeire_kinds[d] = static_cast<u8>(u_kinds);
            ws.out.ukeire_dora[d] = static_cast<u8>(u_dora > 255 ? 255 : u_dora);
            if (dm == min_d_sh) {
                eff_mask |= static_cast<u64>(d_eff_lo) | (static_cast<u64>(d_eff_hi) << 32U);
                max_best_uke = u_live > max_best_uke ? u_live : max_best_uke;
            }
            if (w_any) {
                riichi_mask |= 1ULL << static_cast<u32>(d);
                if (f_any) {
                    fur_mask |= 1ULL << static_cast<u32>(d);
                }
                best_tenpai_live = u_live > best_tenpai_live ? u_live : best_tenpai_live;
            }
        }
        __syncwarp();
    }

    if (lane == 0) {
        ws.out.riichi_tenpai_mask = riichi_mask;
        ws.out.disc_tenpai_furiten_mask = fur_mask;
        ws.out.is_effective_mask = eff_mask;
        ws.out.max_best_ukeire = static_cast<u8>(max_best_uke > 255 ? 255 : max_best_uke);
        ws.out.best_tenpai_wait_live =
            static_cast<u8>(best_tenpai_live > 255 ? 255 : best_tenpai_live);
        ws.out.has_clean_tenpai = ((riichi_mask & ~fur_mask) != 0ULL) ? 1U : 0U;
    }
    __syncwarp();
    if (lane < static_cast<int>(sizeof(ShantenOutV71) / sizeof(uint4))) {
        reinterpret_cast<uint4*>(&out_global[game])[lane] = out_q[lane];
    }
}

}  // namespace

void launch_packet_v71_shanten_fast(
    const fast::DeviceBatch& batch,
    Tables tables,
    ShantenOutV71* out,
    const u8* public_view_mask,
    void* stream
) {
    const unsigned int blocks = (static_cast<unsigned int>(batch.games) +
                                 static_cast<unsigned int>(kShWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kShWarpsPerBlock);
    if (blocks == 0U) {
        return;
    }
    packet_v71_shanten_kernel<<<blocks, kShBlockThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        ShFastLoader{batch},
        tables,
        out,
        public_view_mask,
        batch.games
    );
}

void launch_packet_v71_shanten_state(
    const State* states,
    int games,
    Tables tables,
    ShantenOutV71* out,
    const u8* public_view_mask,
    void* stream
) {
    const unsigned int blocks =
        (static_cast<unsigned int>(games) + static_cast<unsigned int>(kShWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kShWarpsPerBlock);
    if (blocks == 0U) {
        return;
    }
    packet_v71_shanten_kernel<<<blocks, kShBlockThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        ShStateLoader{states},
        tables,
        out,
        public_view_mask,
        games
    );
}

}  // namespace mahcu::cuda_detail
