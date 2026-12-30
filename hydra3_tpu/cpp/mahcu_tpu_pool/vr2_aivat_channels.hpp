#pragma once

namespace hydra3::tpu_host {
using namespace mahcu;

namespace vr2_detail {

// Compute exact seen red-5 mask (bits 0..2 for 0m/0p/0s) across all 4 hands, unclaimed rivers,
// and melds (excluding dora_indicators, which are added separately).
inline u8 compute_seen_red_mask_base(const State& s, bool use_red) noexcept {
    if (!use_red) {
        return 0U;
    }
    u8 seen_red = 0U;
    for (int p = 0; p < kPlayers; ++p) {
        const i8* hr = s.players.hand_with_red[p];
        if (hr[34] > 0) {
            seen_red |= 1U;
        }
        if (hr[35] > 0) {
            seen_red |= 2U;
        }
        if (hr[36] > 0) {
            seen_red |= 4U;
        }
        const int dc = std::min(static_cast<int>(s.players.discard_counts[p]), kMaxRiverTiles);
        const u16* rv_p = s.players.river[p];
        for (int i = 0; i < dc; ++i) {
            const u16 rv = rv_p[i];
            if (rv != kEmptyRiver && !river_is_called_away(rv)) {
                const int rt = river_tile(rv);
                if (rt >= kTileTypes && rt < kTileTypesWithRed) {
                    seen_red |= static_cast<u8>(1U << static_cast<u32>(rt - kTileTypes));
                }
            }
        }
        const int mc = std::min(static_cast<int>(s.players.meld_counts[p]), kMaxMelds);
        for (int m = 0; m < mc; ++m) {
            const u16 mw = s.players.melds[p][m];
            if (!meld_is_empty(mw) && meld_contains_red(mw)) {
                const int tgt = meld_target_type(mw);
                if (tgt >= 0 && tgt < 27) {
                    seen_red |= static_cast<u8>(1U << static_cast<u32>(tgt / 9));
                }
            }
        }
    }
    return seen_red;
}

// Construct exact 37-tile unseen multiset U_k[0..36] at post-step state k as
// (unseen_at_k) U {obs_tile37} using zero deck reads. Explicitly counts unseen red-5s (34..36)
// minus all 4 hands, all 4 unclaimed rivers, all melds (meld_contains_red), and all revealed
// omote dora_indicators[0..n_dora-1] (respecting rules.use_red_fives), then adds +1 on obs_tile37.
// Handles Ankan simultaneous kan-dora + rinshan, Daiminkan/Kakan deferred kan-dora, Chankan,
// and per_seat_queues=1 identically. Returns sum_{t=0}^{36} out_u37[t].
inline int compute_draw_u37_post_step(
    const State& s,
    const RuleConfig& rules,
    int obs_tile37,
    u8 out_u37[kTileTypesWithRed]
) noexcept {
    const bool use_red = rules.use_red_fives;
    int vis34[kTileTypes];
    for (int f = 0; f < kTileTypes; ++f) {
        vis34[f] = static_cast<int>(s.players.hand[0][f]) + static_cast<int>(s.players.hand[1][f]) +
            static_cast<int>(s.players.hand[2][f]) + static_cast<int>(s.players.hand[3][f]);
    }
    u8 seen_red = 0U;
    for (int p = 0; p < kPlayers; ++p) {
        if (use_red) {
            const i8* hr = s.players.hand_with_red[p];
            if (hr[34] > 0) {
                seen_red |= 1U;
            }
            if (hr[35] > 0) {
                seen_red |= 2U;
            }
            if (hr[36] > 0) {
                seen_red |= 4U;
            }
        }
        const int dc = std::min(static_cast<int>(s.players.discard_counts[p]), kMaxRiverTiles);
        const u16* rv_p = s.players.river[p];
        for (int i = 0; i < dc; ++i) {
            const u16 rv = rv_p[i];
            if (rv != kEmptyRiver && !river_is_called_away(rv)) {
                const int rt = river_tile(rv);
                if (rt >= 0 && rt < kTileTypesWithRed) {
                    ++vis34[to_tile_type(rt)];
                    if (use_red && rt >= kTileTypes) {
                        seen_red |= static_cast<u8>(1U << static_cast<u32>(rt - kTileTypes));
                    }
                }
            }
        }
        const int mc = std::min(static_cast<int>(s.players.meld_counts[p]), kMaxMelds);
        for (int m = 0; m < mc; ++m) {
            const u16 mw = s.players.melds[p][m];
            if (meld_is_empty(mw)) {
                continue;
            }
            const int tgt = meld_target_type(mw);
            if (meld_is_chi(mw)) {
                const int lo = tgt - chi_index(meld_action(mw));
                for (int k = 0; k < 3; ++k) {
                    if (lo + k >= 0 && lo + k < kTileTypes) {
                        ++vis34[lo + k];
                    }
                }
            } else if (tgt >= 0 && tgt < kTileTypes) {
                vis34[tgt] += meld_is_kan(mw) ? 4 : 3;
            }
            if (use_red && meld_contains_red(mw) && tgt >= 0 && tgt < 27) {
                seen_red |= static_cast<u8>(1U << static_cast<u32>(tgt / 9));
            }
        }
    }
    const int n_kan_doras = clamp_int(static_cast<int>(s.round.n_kan_doras), 0, 4);
    const int n_dora = revealed_omote_dora_count(n_kan_doras, rules.enable_kan_dora);
    for (int d = 0; d < n_dora; ++d) {
        const int di = static_cast<int>(s.round.dora_indicators[d]);
        if (di >= 0 && di < kTileTypesWithRed) {
            ++vis34[to_tile_type(di)];
            if (use_red && di >= kTileTypes) {
                seen_red |= static_cast<u8>(1U << static_cast<u32>(di - kTileTypes));
            }
        }
    }

    for (int f = 0; f < kTileTypes; ++f) {
        const int rem = 4 - vis34[f];
        out_u37[f] = static_cast<u8>(rem > 0 ? rem : 0);
    }
    out_u37[34] = 0U;
    out_u37[35] = 0U;
    out_u37[36] = 0U;
    if (use_red) {
        const u8 unseen_red = static_cast<u8>(7U & ~seen_red);
        for (int r = 0; r < 3; ++r) {
            const int ff = 4 + r * 9;
            if (((unseen_red >> static_cast<u32>(r)) & 1U) != 0U && out_u37[ff] > 0U) {
                --out_u37[ff];
                out_u37[kTileTypes + r] = 1U;
            }
        }
    }
    if (obs_tile37 >= 0 && obs_tile37 < kTileTypesWithRed) {
        const int obs_t = use_red ? obs_tile37 : to_tile_type(obs_tile37);
        ++out_u37[obs_t];
    }
    int tot = 0;
    for (int t = 0; t < kTileTypesWithRed; ++t) {
        tot += static_cast<int>(out_u37[t]);
    }
    return tot;
}

inline int ceil100_cpu(int x) noexcept {
    return ((x + 99) / 100) * 100;
}

inline void apply_win_sc100_cpu(
    const i32 base[4],
    int winner,
    int target,
    int oya,
    int honba,
    int kyotaku,
    int bp,
    i32 out[4]
) noexcept {
    for (int p = 0; p < 4; ++p) {
        out[p] = base[p];
    }
    if (winner == target) {
        int tot = 0;
        if (winner == oya) {
            const int each = (ceil100_cpu(bp * 2) / 100) + honba;
            for (int p = 0; p < 4; ++p) {
                if (p == winner) {
                    continue;
                }
                out[p] -= each;
                tot += each;
            }
        } else {
            const int dpay = (ceil100_cpu(bp * 2) / 100) + honba;
            const int npay = (ceil100_cpu(bp) / 100) + honba;
            for (int p = 0; p < 4; ++p) {
                if (p == winner) {
                    continue;
                }
                const int pay = (p == oya) ? dpay : npay;
                out[p] -= pay;
                tot += pay;
            }
        }
        out[winner] += tot + 10 * kyotaku;
    } else {
        const int mult = (winner == oya) ? 6 : 4;
        const int pay = (ceil100_cpu(bp * mult) / 100) + 3 * honba;
        out[target] -= pay;
        out[winner] += pay + 10 * kyotaku;
    }
}

inline float binom_f32(int n, int r) noexcept {
    if (r < 0 || r > n) {
        return 0.0F;
    }
    float v = 1.0F;
    for (int i = 1; i <= r; ++i) {
        v = v * static_cast<float>(n - r + i) / static_cast<float>(i);
    }
    return v;
}

// Fast exact shanten matching mahcu/cuda/aivat_kernels.cu::shanten_swar_fast.
inline int shanten_counts34_fast(const Tables& tables, const i8* cnt34, int mc) noexcept {
    const int tsets = (mc <= 4) ? (4 - mc) : 0;
    int c0 = 0;
    int c1 = 0;
    int c2 = 0;
    for (int r = 0; r < 9; ++r) {
        const int p5 = pow5(r);
        c0 += static_cast<int>(cnt34[r]) * p5;
        c1 += static_cast<int>(cnt34[9 + r]) * p5;
        c2 += static_cast<int>(cnt34[18 + r]) * p5;
    }
    int c3 = static_cast<int>(kSuitCodeCount);
    for (int h = 0; h < 7; ++h) {
        c3 += static_cast<int>(cnt34[27 + h]) * pow5(h + 2);
    }
    const ShDp32 d0 = unpack_dp32_cpu(shanten_word(tables, c0));
    const ShDp32 d1 = unpack_dp32_cpu(shanten_word(tables, c1));
    const ShDp32 d2 = unpack_dp32_cpu(shanten_word(tables, c2));
    const ShDp32 d3 = unpack_dp32_cpu(shanten_word(tables, c3));
    int best = combine_at_t32_cpu(merge_dp32_cpu(d0, d1), merge_dp32_cpu(d2, d3), tsets) - 1;
    if (mc == 0) {
        int pairs = 0;
        int kinds = 0;
        int opairs = 0;
        int okinds = 0;
        for (int f = 0; f < kTileTypes; ++f) {
            const int c = static_cast<int>(cnt34[f]);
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
        const int mk = (kinds < 7) ? (7 - kinds) : 0;
        const int dp = 6 - pairs + mk;
        const int dor = 13 - okinds - ((opairs > 0) ? 1 : 0);
        if (dp < best) {
            best = dp;
        }
        if (dor < best) {
            best = dor;
        }
    }
    return best;
}

inline int exact_yaku_bp_no_ura_cpu(
    const Tables& tables,
    const State& s,
    int p,
    const i8* pre_hand37,
    int win_f,
    bool is_tsumo,
    const i8* omote_dora34,
    bool is_riichi,
    bool is_dbl_r,
    bool is_ippatsu,
    bool is_haitei
) noexcept {
    const int nm = static_cast<int>(s.players.meld_counts[p]);
    const int pw = static_cast<int>(s.round.round) / 4;
    const int sw = static_cast<int>(s.round.seat_wind[p]);
    const YakuValue yv = yaku_evaluate(
        tables,
        pre_hand37,
        s.players.melds[p],
        nm,
        win_f,
        is_riichi,
        !is_tsumo,
        pw,
        sw,
        omote_dora34,
        true,
        nullptr,
        false
    );
    if (yv.has_yaku && yv.fu == 0) {
        return yaku_score(yv.fan, 0, false);
    }
    const bool has_yaku = yv.has_yaku || is_dbl_r || is_ippatsu || is_haitei;
    if (!has_yaku) {
        return 0;
    }
    const i32 han = yv.fan + (is_dbl_r ? 1 : 0) + (is_ippatsu ? 1 : 0) + (is_haitei ? 1 : 0);
    return yaku_score(han, yv.fu, false);
}

inline u32 make_deal_key(const State& s, u32 deal) noexcept {
    return (deal << 8U) | static_cast<u32>(static_cast<u8>(s.round.round));
}

inline u32 make_draw_key(const State& s, u32 deal) noexcept {
    const u32 rp16 = static_cast<u32>(static_cast<u8>(static_cast<i8>(s.round.next_deck_ix))) |
        (static_cast<u32>(static_cast<u8>(s.round.last_deck_ix)) << 8U);
    return ((deal & 0xFFFFU) << 16U) | rp16;
}

inline void sync_aivat_lane_state(const State& s, u32 deal, AivatLaneState av4[4]) noexcept {
    const u32 deal_key = make_deal_key(s, deal);
    const u32 draw_key = make_draw_key(s, deal);
    const u8 n_kan_doras = static_cast<u8>(clamp_int(static_cast<int>(s.round.n_kan_doras), 0, 7));
    for (int seat = 0; seat < kPlayers; ++seat) {
        AivatLaneState& av = av4[seat];
        for (int c = 0; c < kAivatChannels; ++c) {
            av.accum[c] = 0.0F;
        }
        av.last_deal_key = deal_key;
        av.last_draw_key = draw_key;
        av.last_ura_deal_key = 0xFFFFFFFFU;
        av.last_n_kan_doras = n_kan_doras;
        av.hero_seat = static_cast<u8>(seat);
        av.pad0 = 0U;
        av.pad1 = 0U;
    }
}

}  // namespace vr2_detail
}  // namespace hydra3::tpu_host
