#pragma once

namespace hydra3::tpu_host {
using namespace mahcu;

namespace vr2_detail {

inline constexpr int kShantenGroupDelta34[kTileTypes] = {
    390625, 78125, 15625, 3125, 625, 125, 25, 5, 1, 390625, 78125, 15625, 3125, 625, 125, 25, 5, 1,
    390625, 78125, 15625, 3125, 625, 125, 25, 5, 1, 15625,  3125,  625,   125,  25,  5,   1,
};
static_assert(
    kShantenGroupDelta34[0] == pow5(0) && kShantenGroupDelta34[8] == pow5(8) &&
        kShantenGroupDelta34[27] == pow5(2) && kShantenGroupDelta34[33] == pow5(8),
    "kShantenGroupDelta34 must match descending mahcu::pow5 encoding"
);

inline constexpr u64 kSuitFaceMask[4] = {
    0x1FFULL,
    0x1FFULL << 9U,
    0x1FFULL << 18U,
    0x7FULL << 27U,
};

inline constexpr u64 kMidSimpleMask = (0x1FULL << 2U) | (0x1FULL << 11U) | (0x1FULL << 20U);

struct AivatShantenImpCtx {
    const Tables* tables = nullptr;
    const int* base_c = nullptr;
    const u32 (*other_o0)[5] = nullptr;
    const u32 (*other_o1)[5] = nullptr;
    const int* u_face = nullptr;
    const i8* omote_dora34 = nullptr;
    u64 sh_cand_mask = 0ULL;
    u64 special_imp_mask = 0ULL;
    u64 yk_pair_mask = 0ULL;
    u32 base_sm = 0U;
    int sh0 = 0;
    int obs_f = -1;
    float inv_n = 0.0F;
    bool base_has_th = false;
    bool base_no_honors = false;
    bool base_yk = false;
};

template <int kTarget>
inline void eval_shanten_imp_loop_t(
    const AivatShantenImpCtx& ctx,
    float& exp_imp,
    float& obs_imp,
    u64* out_imp_mask = nullptr
) noexcept {
    const bool is_sh1 = (ctx.sh0 == 1);
    u64 imp_mask_acc = 0ULL;
    for (int g = 0; g < 4; ++g) {
        u64 gm = ctx.sh_cand_mask & kSuitFaceMask[g];
        if (gm == 0ULL) {
            continue;
        }
        const int base_cg = ctx.base_c[g];
        const u32* o0 = ctx.other_o0[g];
        const u32* o1 = ctx.other_o1[g];
        const u32 sm_g = (g < 3) ? (ctx.base_sm | (1U << static_cast<u32>(g))) : ctx.base_sm;
        const bool sm_single_g = (std::popcount(sm_g) == 1);
        const float sm_bonus_g = ((g < 3) && ctx.base_no_honors) ? 0.90F : 0.55F;

        while (gm != 0ULL) {
            const int f = std::countr_zero(gm);
            gm &= gm - 1ULL;
            const u64 fbit = 1ULL << static_cast<u32>(f);
            bool improves = ((ctx.special_imp_mask & fbit) != 0ULL);
            if (!improves) {
                const int best = combine_packed_fixed_cpu<kTarget>(
                    o0,
                    o1,
                    shanten_word(*ctx.tables, base_cg + kShantenGroupDelta34[f])
                );
                improves = (best <= ctx.sh0);
            }
            if (!improves) {
                continue;
            }
            imp_mask_acc |= fbit;
            float w = 1.0F + 0.45F * static_cast<float>(ctx.omote_dora34[f]);
            if (is_sh1) {
                const bool has_th = ctx.base_has_th || is_orphan_tile(f);
                if (!has_th) {
                    w += 0.25F;
                }
                if (sm_single_g) {
                    w += sm_bonus_g;
                }
                if (ctx.base_yk || ((ctx.yk_pair_mask & fbit) != 0ULL)) {
                    w += 0.30F;
                }
                if ((kMidSimpleMask & fbit) != 0ULL) {
                    w += 0.10F;
                }
            }
            const int u_cnt = ctx.u_face[f];
            if (u_cnt > 0) {
                exp_imp += (static_cast<float>(u_cnt) * ctx.inv_n) * w;
            }
            if (f == ctx.obs_f) {
                obs_imp += w;
            }
        }
    }
    if (out_imp_mask != nullptr) {
        *out_imp_mask = imp_mask_acc;
    }
}

// Fast hoisted 13-tile opening-deal ukeire count for AIVAT-28 DealUkeire (called once per kyoku).
inline int compute_ukeire_13_cpu(
    const Tables& tables,
    const i8 h34[kTileTypes],
    int mc,
    int sh0
) noexcept {
    if (sh0 <= 0) {
        return 0;
    }
    const int tsets = (mc <= 4) ? (4 - mc) : 0;
    int base_c[4] = {0, 0, 0, static_cast<int>(kSuitCodeCount)};
    for (int r = 0; r < 9; ++r) {
        const int p5 = pow5(r);
        base_c[0] += static_cast<int>(h34[r]) * p5;
        base_c[1] += static_cast<int>(h34[9 + r]) * p5;
        base_c[2] += static_cast<int>(h34[18 + r]) * p5;
    }
    for (int h = 0; h < 7; ++h) {
        base_c[3] += static_cast<int>(h34[27 + h]) * pow5(h + 2);
    }
    const ShDp32 d0 = unpack_dp32_cpu(shanten_word(tables, base_c[0]));
    const ShDp32 d1 = unpack_dp32_cpu(shanten_word(tables, base_c[1]));
    const ShDp32 d2 = unpack_dp32_cpu(shanten_word(tables, base_c[2]));
    const ShDp32 d3 = unpack_dp32_cpu(shanten_word(tables, base_c[3]));
    const ShDp32 m01 = merge_dp32_cpu(d0, d1);
    const ShDp32 m23 = merge_dp32_cpu(d2, d3);
    u32 other_o0[4][5];
    u32 other_o1[4][5];
    unpack_dp32_arrays(merge_dp32_cpu(d1, m23), other_o0[0], other_o1[0]);
    unpack_dp32_arrays(merge_dp32_cpu(d0, m23), other_o0[1], other_o1[1]);
    unpack_dp32_arrays(merge_dp32_cpu(m01, d3), other_o0[2], other_o1[2]);
    unpack_dp32_arrays(merge_dp32_cpu(m01, d2), other_o0[3], other_o1[3]);

    int pairs = 0;
    int kinds = 0;
    int opairs = 0;
    int okinds = 0;
    bool chk_ch = false;
    bool chk_ko = false;
    if (mc == 0) {
        for (int f = 0; f < kTileTypes; ++f) {
            const int c = static_cast<int>(h34[f]);
            if (c > 0) {
                ++kinds;
                if (c >= 2) {
                    ++pairs;
                }
                if (is_orphan_tile(f)) {
                    ++okinds;
                    if (c >= 2) {
                        ++opairs;
                    }
                }
            }
        }
        const int dp0 = 6 - pairs + ((kinds < 7) ? (7 - kinds) : 0);
        const int dor0 = 13 - okinds - ((opairs > 0) ? 1 : 0);
        chk_ch = (dp0 == sh0);
        chk_ko = (dor0 == sh0);
    }

    int ukeire = 0;
    for (int f = 0; f < kTileTypes; ++f) {
        const int c = static_cast<int>(h34[f]);
        if (c >= 4) {
            continue;
        }
        bool imp = (chk_ch && (c == 1 || (c == 0 && kinds < 7))) ||
            (chk_ko && is_orphan_tile(f) && (c == 0 || (c == 1 && opairs == 0)));
        if (!imp) {
            const int g = (f < 27) ? (f / 9) : 3;
            const u32 w = shanten_word(tables, base_c[g] + kShantenGroupDelta34[f]);
            int best = 100;
            switch (tsets) {
                case 0:
                    best = combine_packed_fixed_cpu<0>(other_o0[g], other_o1[g], w);
                    break;
                case 1:
                    best = combine_packed_fixed_cpu<1>(other_o0[g], other_o1[g], w);
                    break;
                case 2:
                    best = combine_packed_fixed_cpu<2>(other_o0[g], other_o1[g], w);
                    break;
                case 3:
                    best = combine_packed_fixed_cpu<3>(other_o0[g], other_o1[g], w);
                    break;
                default:
                    best = combine_packed_fixed_cpu<4>(other_o0[g], other_o1[g], w);
                    break;
            }
            imp = (best <= sh0);
        }
        if (imp) {
            ukeire += (4 - c);
        }
    }
    return ukeire;
}

// Fast O(34) strictly G^-_k-measurable tenpai wait-width after drawing non-winning face `draw_f`
// and picking the best discard (only runs on the ~3% sh0 == 0 && !actor_rii ticks).
inline int compute_tenpai_best_wait_width_cpu(
    const Tables& tables,
    const i8 pre_hand34[kTileTypes],
    int amc,
    const int u_face[kTileTypes],
    int draw_f
) noexcept {
    // Disconnected draw cannot upgrade wait width beyond pre_hand34.
    bool connected = (pre_hand34[draw_f] > 0);
    if (!connected && draw_f < 27) {
        const int r = draw_f % 9;
        const int b = draw_f - r;
        const int lo = std::max(0, r - 2);
        const int hi = std::min(8, r + 2);
        for (int nr = lo; nr <= hi; ++nr) {
            if (pre_hand34[b + nr] > 0) {
                connected = true;
                break;
            }
        }
    }
    if (!connected) {
        return 0;
    }

    i8 h14[kTileTypes];
    std::memcpy(h14, pre_hand34, sizeof(h14));
    ++h14[draw_f];
    u32 hm = 0U;
    u32 hp = 0U;
    u32 hs = 0U;
    u32 hz = 0U;
    u32 sm = 0U;
    u32 sp = 0U;
    u32 ss = 0U;
    for (int r = 0; r < 9; ++r) {
        const u32 sh = static_cast<u32>(r * 3);
        const u32 cm = static_cast<u32>(h14[r]);
        const u32 cp = static_cast<u32>(h14[9 + r]);
        const u32 cs = static_cast<u32>(h14[18 + r]);
        hm |= cm << sh;
        hp |= cp << sh;
        hs |= cs << sh;
        sm += cm;
        sp += cp;
        ss += cs;
    }
    hm |= sm << 27U;
    hp |= sp << 27U;
    hs |= ss << 27U;
    for (int h = 0; h < 7; ++h) {
        hz |= static_cast<u32>(h14[27 + h]) << static_cast<u32>(h * 3);
    }

    int best_w = 0;
    for (int d = 0; d < kTileTypes; ++d) {
        if (h14[d] <= 0 || d == draw_f) {
            continue;
        }
        u32 dm = hm;
        u32 dp = hp;
        u32 ds = hs;
        u32 dz = hz;
        if (d < 9) {
            dm -= (1U << static_cast<u32>(d * 3)) + (1U << 27U);
        } else if (d < 18) {
            dp -= (1U << static_cast<u32>((d - 9) * 3)) + (1U << 27U);
        } else if (d < 27) {
            ds -= (1U << static_cast<u32>((d - 18) * 3)) + (1U << 27U);
        } else {
            dz -= (1U << static_cast<u32>((d - 27) * 3));
        }
        u64 wmask = swar::fast_can_win_mask(tables, dm, dp, ds, dz);
        if (amc == 0 && swar::fast_kokushi_candidate(dm, dp, ds)) {
            static constexpr int kOrph[13] = {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33};
            int pres = 0;
            int opairs = 0;
            int osum = 0;
            int miss = -1;
            for (int f : kOrph) {
                const int c = static_cast<int>(h14[f]) - ((f == d) ? 1 : 0);
                osum += c;
                if (c > 0) {
                    ++pres;
                    if (c == 2) {
                        ++opairs;
                    }
                } else {
                    miss = f;
                }
            }
            if (osum == 13) {
                if (pres == 13) {
                    wmask |= (1ULL << 0U) | (1ULL << 8U) | (1ULL << 9U) | (1ULL << 17U) |
                        (1ULL << 18U) | (1ULL << 26U) | (0x7FULL << 27U);
                } else if (pres == 12 && opairs == 1 && miss >= 0) {
                    wmask |= (1ULL << static_cast<u32>(miss));
                }
            }
        }
        if (wmask == 0ULL) {
            continue;
        }
        int w_cnt = 0;
        while (wmask != 0ULL) {
            const int w = std::countr_zero(wmask);
            wmask &= wmask - 1ULL;
            int rem = u_face[w] - ((w == draw_f) ? 1 : 0);
            if (rem > 0) {
                w_cnt += rem;
            }
        }
        if (w_cnt > best_w) {
            best_w = w_cnt;
        }
    }
    return best_w;
}

// Standalone fallback genbutsu masks for actor's 3 opponents (used only when v73_shared is not
// passed from encode_game_into_scratch). Mirrors mahcu_tpu_wire.hpp exact river + post-riichi scan.
inline void compute_opp_genbutsu_masks_cpu(
    const State& s,
    int actor,
    u64 genbutsu_opp[3]
) noexcept {
    u64 own_disc[kPlayers] = {};
    int rii_slot[kPlayers] = {999, 999, 999, 999};
    for (int p = 0; p < kPlayers; ++p) {
        const int dc = std::min(static_cast<int>(s.players.discard_counts[p]), kMaxRiverTiles);
        for (int i = 0; i < dc; ++i) {
            const u16 rv = s.players.river[p][i];
            const int rt = river_tile(rv);
            if (rt >= 0 && rt < kTileTypesWithRed) {
                own_disc[p] |= (1ULL << static_cast<u32>(to_tile_type(rt)));
            }
            if (river_is_riichi(rv) && rii_slot[p] == 999) {
                rii_slot[p] = i;
            }
        }
    }
    const int dealer = static_cast<int>(s.round.dealer) & 3;
    for (int o = 0; o < 3; ++o) {
        const int op = (actor + 1 + o) & 3;
        u64 g = own_disc[op];
        if (s.players.riichi[op] && rii_slot[op] < 999) {
            const int op_off = (op - dealer + 4) & 3;
            for (int p = 0; p < kPlayers; ++p) {
                if (p == op) {
                    continue;
                }
                const int p_off = (p - dealer + 4) & 3;
                const int start = (p_off > op_off) ? rii_slot[op] : (rii_slot[op] + 1);
                const int dc =
                    std::min(static_cast<int>(s.players.discard_counts[p]), kMaxRiverTiles);
                for (int i = start; i < dc; ++i) {
                    const int rt = river_tile(s.players.river[p][i]);
                    if (rt >= 0 && rt < kTileTypesWithRed) {
                        g |= (1ULL << static_cast<u32>(to_tile_type(rt)));
                    }
                }
            }
        }
        genbutsu_opp[o] = g;
    }
}

inline bool is_suji_to_mask(u64 genbutsu_mask, int f) noexcept {
    if (f >= 27) {
        return false;
    }
    const int r = f % 9;
    const int b = f - r;
    if (r <= 2) {
        return ((genbutsu_mask >> static_cast<u32>(b + r + 3)) & 1ULL) != 0ULL;
    }
    if (r >= 6) {
        return ((genbutsu_mask >> static_cast<u32>(b + r - 3)) & 1ULL) != 0ULL;
    }
    return (((genbutsu_mask >> static_cast<u32>(b + r - 3)) & 1ULL) != 0ULL) &&
        (((genbutsu_mask >> static_cast<u32>(b + r + 3)) & 1ULL) != 0ULL);
}

}  // namespace vr2_detail
}  // namespace hydra3::tpu_host
