#pragma once

#include "mahcu/wire_v72/encode_context.hpp"

namespace mahcu {

inline void v72_encode_tile_tokens(V72EncodeContext& c) {
    using namespace token_wire_detail;
    using namespace v71_detail;

    const State& state = *c.state;
    const int actor = c.actor;
    const u16* base64 = c.base64;
    auto put = [&](int row, int col, float v) {
        c.put(row, col, v);
    };
    auto& seen = c.seen;
    const u16 bf_sh0 = c.bf_sh0;
    const u16 bf_sh1 = c.bf_sh1;
    const u64 dora_mask = c.dora_mask;
    auto& opp_disc_cnt = c.opp_disc_cnt;
    auto& opp_first_slot = c.opp_first_slot;
    auto& opp_post_riichi_ted = c.opp_post_riichi_ted;
    auto& opp_post_riichi_tsumo = c.opp_post_riichi_tsumo;
    auto& opp_disc_red5 = c.opp_disc_red5;
    auto& opp_post_call_disc = c.opp_post_call_disc;
    auto& opp_riichi_decl_face = c.opp_riichi_decl_face;
    auto& uncalled_pon_cnt = c.uncalled_pon_cnt;
    auto& uncalled_chi_cnt = c.uncalled_chi_cnt;
    auto& uncalled_recency = c.uncalled_recency;
    auto& passed_mask = c.passed_mask;
    auto& open_mc = c.open_mc;
    auto& pf_ted_mask = c.pf_ted_mask;
    auto& genbutsu_full = c.genbutsu_full;
    const u64 early_soto_mask = c.early_soto_mask;

    // 1. Tile tokens 0..33: cols 64..111.
    for (int f = 0; f < kTileTypes; ++f) {
        for (int o = 0; o < 3; ++o) {
            put(f, 64 + o, static_cast<float>(opp_disc_cnt[o][f]) * 0.25F);
            const int fs = opp_first_slot[o][f];
            put(f,
                67 + o,
                fs >= 0 ? clampf(1.0F - static_cast<float>(fs) / 18.0F, 0.0F, 1.0F) : 0.0F);
            put(f,
                70 + 2 * o,
                clampf(static_cast<float>(opp_post_riichi_ted[o][f]) * 0.25F, 0.0F, 1.0F));
            put(f,
                71 + 2 * o,
                clampf(static_cast<float>(opp_post_riichi_tsumo[o][f]) * 0.25F, 0.0F, 1.0F));
            put(f, 76 + o, opp_disc_red5[o][f] != 0U ? 1.0F : 0.0F);
            // Cols 79..84: strictly public Uncalled-Tile Exposure (Pon+Chi count & recency).
            const float exp_cnt = clampf(
                static_cast<float>(uncalled_pon_cnt[o][f] + uncalled_chi_cnt[o][f]) * 0.25F,
                0.0F,
                1.0F
            );
            put(f, 79 + 2 * o, exp_cnt);
            put(f, 80 + 2 * o, uncalled_recency[o][f]);
            // Cols 85..90: outer-suji & matagi-suji of opp's Riichi declaration tile.
            const int rf = opp_riichi_decl_face[o];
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
            put(f, 85 + 2 * o, is_outer);
            put(f, 86 + 2 * o, is_matagi);
            // Cols 91..93: post-call discard flags.
            put(f, 91 + o, opp_post_call_disc[o][f] != 0U ? 1.0F : 0.0F);
        }
        // Cols 94..95: tile-order-relative-to-last-meld summary.
        put(f,
            94,
            (opp_post_call_disc[0][f] | opp_post_call_disc[1][f] | opp_post_call_disc[2][f])
                ? 1.0F
                : 0.0F);
        put(f, 95, v72_detail::is_green_face(f) ? 1.0F : 0.0F);

        // Cols 96..98: PASSED_THIS_CYCLE[0..2][f].
        const u64 fbit = 1ULL << static_cast<u32>(f);
        for (int o = 0; o < 3; ++o) {
            put(f, 96 + o, (passed_mask[o] & fbit) != 0ULL ? 1.0F : 0.0F);
        }

        // Cols 99..101: ADJ_RYANMEN_KABE, NO_CHANCE_OUTER_KABE, ONE_CHANCE_KABE.
        float adj_kabe = 0.0F;
        float no_chance = 0.0F;
        float one_chance = 0.0F;
        if (f < 27) {
            const int r = f % 9;
            int n_sh = 0;
            int sum_sc = 0;
            if (r >= 2) {
                ++n_sh;
                const int s1 = seen[f - 2];
                const int s2 = seen[f - 1];
                sum_sc += (s1 >= 4 || s2 >= 4) ? 2 : ((s1 >= 3 || s2 >= 3) ? 1 : 0);
            }
            if (r <= 6) {
                ++n_sh;
                const int s1 = seen[f + 1];
                const int s2 = seen[f + 2];
                sum_sc += (s1 >= 4 || s2 >= 4) ? 2 : ((s1 >= 3 || s2 >= 3) ? 1 : 0);
            }
            adj_kabe = fdiv_exact(static_cast<float>(sum_sc), static_cast<float>(2 * n_sh));
            if (r <= 2 || r >= 6) {
                int k_min = 4;
                if (r >= 2) {
                    const int s_lo = seen[f - 2];
                    const int s_hi = seen[f - 1];
                    const int b = (s_lo > s_hi) ? s_lo : s_hi;
                    if (b < k_min) {
                        k_min = b;
                    }
                }
                if (r >= 1 && r <= 7) {
                    const int s_lo = seen[f - 1];
                    const int s_hi = seen[f + 1];
                    const int b = (s_lo > s_hi) ? s_lo : s_hi;
                    if (b < k_min) {
                        k_min = b;
                    }
                }
                if (r <= 6) {
                    const int s_lo = seen[f + 1];
                    const int s_hi = seen[f + 2];
                    const int b = (s_lo > s_hi) ? s_lo : s_hi;
                    if (b < k_min) {
                        k_min = b;
                    }
                }
                no_chance = (k_min >= 4) ? 1.0F : 0.0F;
                one_chance = (k_min == 3) ? 1.0F : 0.0F;
            }
        } else {
            adj_kabe = (seen[f] >= 3) ? 1.0F : ((seen[f] == 2) ? 0.5F : 0.0F);
        }
        put(f, 99, adj_kabe);
        put(f, 100, no_chance);
        put(f, 101, one_chance);

        // Col 102: EARLY_SOTOGAWA[f].
        put(f, 102, (early_soto_mask & fbit) != 0ULL ? 1.0F : 0.0F);

        // Col 103: POST_FUURO_TEDASHI_DANGER[f].
        float pf_danger = 0.0F;
        if (f < 27) {
            const int r = f % 9;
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
            for (int o = 0; o < 3; ++o) {
                const int op = (actor + 1 + o) & 3;
                if (open_mc[op] > 0 && (pf_ted_mask[op] & adj_m) != 0ULL) {
                    ++pf_cnt;
                }
            }
            pf_danger = fdiv_exact(static_cast<float>(pf_cnt), 3.0F);
        }
        put(f, 103, pf_danger);

        // Cols 104..106: HERO_TENPAI_OR_LIVE_WAIT, HERO_DISC_SHANTEN_KEEP, HERO_DISC_UKEIRE_NORM.
        const u16* r71 = base64 + f * kTokenWidthV71;
        float v104 = 0.0F;
        if (r71[16] != 0U && seen[f] < 4) {
            v104 = 1.0F;
        } else if (r71[24] != 0U) {
            if (r71[18] == bf_sh0) {
                v104 = 1.0F;
            } else if (r71[18] == bf_sh1) {
                v104 = 0.5F;
            }
        }
        put(f, 104, v104);
        c.out_bf16[f * kTokenWidthV72 + 105] = r71[22];
        put(f, 106, clampf(v72_detail::bf16_bits_to_float(r71[24]), 0.0F, 1.0F));

        // Col 107: TILE_DORA_PROXIMITY[f].
        float dora_prox = 0.0F;
        if ((dora_mask & fbit) != 0ULL) {
            dora_prox = 1.0F;
        } else if (f < 27) {
            const int r = f % 9;
            const bool lo = (r > 0) && ((dora_mask & (1ULL << static_cast<u32>(f - 1))) != 0ULL);
            const bool hi = (r < 8) && ((dora_mask & (1ULL << static_cast<u32>(f + 1))) != 0ULL);
            if (lo || hi) {
                dora_prox = 0.5F;
            }
        }
        put(f, 107, dora_prox);

        // Col 108: OPP_SUJI_DANGER_MAX[f].
        float max_suji_d = 0.0F;
        for (int o = 0; o < 3; ++o) {
            const int op = (actor + 1 + o) & 3;
            if (!state.players.riichi[op] && open_mc[op] < 2) {
                continue;
            }
            const u64 gm = genbutsu_full[o];
            float d = 0.0F;
            if ((gm & fbit) != 0ULL) {
                d = 0.0F;
            } else if (f >= 27) {
                const int sf = seen[f];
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
        put(f, 108, max_suji_d);
        // Cols 109..111 reserved (0.0F).
    }
}

}  // namespace mahcu
