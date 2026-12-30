#pragma once

namespace hydra3::tpu_host {
using namespace mahcu;

namespace vr2_detail {

inline void AivatObservePostStepState::run_kyoku() noexcept {
    // 1) Kyoku-start exact S_4 seat-permutation contrast (ch 18, 19; v28 ch 14, 15, 27)
    if (new_kyoku) {
        float sh_val[4] = {};
        float dora_val[4] = {};
        float uk_val[4] = {};
        const int d0 = static_cast<int>(s.round.dora_indicators[0]);
        const int d0_face =
            (d0 >= 0 && d0 < kTileTypesWithRed) ? dora_next_face(to_tile_type(d0)) : -1;
        const int pw_tile = 27 + ((round_i / 4) & 3);
        for (int p = 0; p < kPlayers; ++p) {
            i8 h34[kTileTypes];
            std::memcpy(h34, s.players.hand[p], sizeof(h34));
            int red_cnt = static_cast<int>(s.players.hand_with_red[p][34]) +
                static_cast<int>(s.players.hand_with_red[p][35]) +
                static_cast<int>(s.players.hand_with_red[p][36]);
            if (p == actor && last_draw >= 0 && last_draw < kTileTypesWithRed && target < 0) {
                const int lf = to_tile_type(last_draw);
                if (h34[lf] > 0) {
                    --h34[lf];
                }
                if (last_draw >= kTileTypes && red_cnt > 0) {
                    --red_cnt;
                }
            }
            const int pmc = static_cast<int>(s.players.meld_counts[p]);
            const int sh_init = shanten_counts34_fast(tables, h34, pmc);
            sh_val[p] = std::exp(-0.55F * static_cast<float>(sh_init));
            int dc = red_cnt;
            if (d0_face >= 0) {
                dc += static_cast<int>(h34[d0_face]);
            }
            dora_val[p] = static_cast<float>(dc);
            if (do_v28) {
                const int uk13 = compute_ukeire_13_cpu(tables, h34, pmc, sh_init);
                const int sw_tile = 27 + (static_cast<int>(s.round.seat_wind[p]) & 3);
                int yk_pairs = (h34[31] >= 2 ? 1 : 0) + (h34[32] >= 2 ? 1 : 0) +
                    (h34[33] >= 2 ? 1 : 0) + (h34[pw_tile] >= 2 ? 1 : 0);
                if (h34[sw_tile] >= 2) {
                    ++yk_pairs;
                }
                uk_val[p] =
                    std::log1p(static_cast<float>(uk13)) + 0.35F * static_cast<float>(yk_pairs);
            }
        }
        const float sh_all = sh_val[0] + sh_val[1] + sh_val[2] + sh_val[3];
        const float dr_all = dora_val[0] + dora_val[1] + dora_val[2] + dora_val[3];
        const float uk_all = uk_val[0] + uk_val[1] + uk_val[2] + uk_val[3];
        for (int hero = 0; hero < kPlayers; ++hero) {
            const float oya_m = (hero == oya) ? 1.25F : 1.0F;
            const float deal_mult = lev[hero] * oya_m;
            av4[hero].accum[kAivatDealShanten] += (0.25F * sh_all - sh_val[hero]) * deal_mult;
            av4[hero].accum[kAivatDealDora] += (0.25F * dr_all - dora_val[hero]) * deal_mult;
            if (do_v28) {
                const float dm28 = lev_vgrp[hero] * oya_m;
                v28_delta[hero][kAivat28DealShanten] += (0.25F * sh_all - sh_val[hero]) * dm28;
                v28_delta[hero][kAivat28DealDora] += (0.25F * dr_all - dora_val[hero]) * dm28;
                v28_delta[hero][kAivat28DealUkeire] += (0.25F * uk_all - uk_val[hero]) * dm28;
            }
            av4[hero].last_deal_key = deal_key;
            av4[hero].last_n_kan_doras = static_cast<u8>(n_kan_doras);
        }
        wrote_any = true;
    }
}

inline bool AivatObservePostStepState::run_visibility() noexcept {
    if (new_kan_dora) {
        int vis_base[kTileTypes];
        int p_full[kPlayers][kTileTypes];
        compute_vis_and_full(s, vis_base, p_full);

        // 2) Kan-dora flip exact zero-mean control variate (ch 17; v28 ch 13)
        const int end_d = std::min(1 + n_kan_doras, kMaxDoraIndicators);
        for (int kd = prev_n_kan + 1; kd < end_d; ++kd) {
            const int cur_nd = kd + 1;
            const int obs_di = static_cast<int>(s.round.dora_indicators[kd]);
            const int obs_f_kd =
                (obs_di >= 0 && obs_di < kTileTypesWithRed) ? to_tile_type(obs_di) : -1;
            int vis_d[kTileTypes];
            std::memcpy(vis_d, vis_base, sizeof(vis_d));
            for (int d = 0; d < cur_nd && d < kMaxDoraIndicators; ++d) {
                const int di = static_cast<int>(s.round.dora_indicators[d]);
                if (di >= 0 && di < kTileTypesWithRed) {
                    ++vis_d[to_tile_type(di)];
                }
            }
            int tot_u = 0;
            float exp_num[4] = {};
            for (int f = 0; f < kTileTypes; ++f) {
                int u = 4 - vis_d[f];
                if (f == obs_f_kd) {
                    ++u;
                }
                if (u <= 0) {
                    continue;
                }
                tot_u += u;
                const int df = dora_next_face(f);
                const int sum_all = p_full[0][df] + p_full[1][df] + p_full[2][df] + p_full[3][df];
                for (int hero = 0; hero < kPlayers; ++hero) {
                    const int hc = p_full[hero][df];
                    const int oc = sum_all - hc;
                    const float nd =
                        static_cast<float>(hc) - static_cast<float>(oc) * (1.0F / 3.0F);
                    exp_num[hero] += static_cast<float>(u) * nd;
                }
            }
            if (tot_u > 0 && obs_f_kd >= 0) {
                const float inv_tot = 1.0F / static_cast<float>(tot_u);
                const int obs_df = dora_next_face(obs_f_kd);
                const int sum_obs =
                    p_full[0][obs_df] + p_full[1][obs_df] + p_full[2][obs_df] + p_full[3][obs_df];
                for (int hero = 0; hero < kPlayers; ++hero) {
                    const int hc = p_full[hero][obs_df];
                    const int oc = sum_obs - hc;
                    const float obs_v =
                        static_cast<float>(hc) - static_cast<float>(oc) * (1.0F / 3.0F);
                    const float exp_v = exp_num[hero] * inv_tot;
                    av4[hero].accum[kAivatKanDora] += (exp_v - obs_v) * lev[hero];
                    if (do_v28) {
                        v28_delta[hero][kAivat28KanDora] += (exp_v - obs_v) * lev_vgrp[hero];
                    }
                }
                wrote_any = true;
            }
        }
        for (int hero = 0; hero < kPlayers; ++hero) {
            av4[hero].last_n_kan_doras = static_cast<u8>(n_kan_doras);
        }
        if (!is_new_draw) {
            return false;
        }
        std::memcpy(vis_draw, vis_base, sizeof(vis_draw));
        if (do_v28 || out_u37_opt != nullptr) {
            seen_red_mask = compute_seen_red_mask_base(s, use_red);
        }
    } else {
        // Fast single-pass visible count for the 99.5% !new_kan_dora draw path (skips p_full[4][34]).
        const bool track_red = use_red && (do_v28 || out_u37_opt != nullptr);
        for (int f = 0; f < kTileTypes; ++f) {
            vis_draw[f] = static_cast<int>(s.players.hand[0][f]) +
                static_cast<int>(s.players.hand[1][f]) + static_cast<int>(s.players.hand[2][f]) +
                static_cast<int>(s.players.hand[3][f]);
        }
        for (int p = 0; p < kPlayers; ++p) {
            if (track_red) {
                const i8* hr = s.players.hand_with_red[p];
                if (hr[34] > 0) {
                    seen_red_mask |= 1U;
                }
                if (hr[35] > 0) {
                    seen_red_mask |= 2U;
                }
                if (hr[36] > 0) {
                    seen_red_mask |= 4U;
                }
            }
            const int dc = std::min(static_cast<int>(s.players.discard_counts[p]), kMaxRiverTiles);
            const u16* rv_p = s.players.river[p];
            for (int i = 0; i < dc; ++i) {
                const u16 rv = rv_p[i];
                if (rv != kEmptyRiver && !river_is_called_away(rv)) {
                    const int rt = river_tile(rv);
                    if (rt >= 0 && rt < kTileTypesWithRed) {
                        ++vis_draw[to_tile_type(rt)];
                        if (track_red && rt >= kTileTypes) {
                            seen_red_mask |=
                                static_cast<u8>(1U << static_cast<u32>(rt - kTileTypes));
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
                            ++vis_draw[lo + k];
                        }
                    }
                } else if (tgt >= 0 && tgt < kTileTypes) {
                    vis_draw[tgt] += meld_is_kan(mw) ? 4 : 3;
                }
                if (track_red && meld_contains_red(mw) && tgt >= 0 && tgt < 27) {
                    seen_red_mask |= static_cast<u8>(1U << static_cast<u32>(tgt / 9));
                }
            }
        }
    }
    return true;
}

inline bool AivatObservePostStepState::prepare() noexcept {
    // 3) Post-draw exact zero-mean Luck Ledger (legacy ch 3..16; v28 ch 1..12, 16..26)
    obs_f = to_tile_type(last_draw);
    for (int d = 0; d < n_dora; ++d) {
        const int di = static_cast<int>(s.round.dora_indicators[d]);
        if (di >= 0 && di < kTileTypesWithRed) {
            const int dif = to_tile_type(di);
            ++vis_draw[dif];
            ++omote_dora34[dora_next_face(dif)];
            if (use_red && di >= kTileTypes) {
                seen_red_mask |= static_cast<u8>(1U << static_cast<u32>(di - kTileTypes));
            }
        }
    }

    int n_unseen = 0;
    unseen_or_obs_mask = 0ULL;
    if (do_v28 || out_u37_opt != nullptr) {
        for (int f = 0; f < kTileTypes; ++f) {
            const int u_post = 4 - vis_draw[f];
            u37[f] = static_cast<u8>(u_post > 0 ? u_post : 0);
        }
        if (use_red) {
            const u8 unseen_red_at_k = static_cast<u8>(7U & ~seen_red_mask);
            for (int r = 0; r < 3; ++r) {
                const int ff = 4 + r * 9;
                if (((unseen_red_at_k >> static_cast<u32>(r)) & 1U) != 0U && u37[ff] > 0U) {
                    --u37[ff];
                    u37[kTileTypes + r] = 1U;
                }
            }
        }
        const int obs_t37 = use_red ? last_draw : obs_f;
        if (obs_t37 >= 0 && obs_t37 < kTileTypesWithRed) {
            ++u37[obs_t37];
        }
        if (out_u37_opt != nullptr) {
            std::memcpy(out_u37_opt, u37, sizeof(u37));
            if (out_u37_filled != nullptr) {
                *out_u37_filled = true;
            }
        }
        for (int f = 0; f < kTileTypes; ++f) {
            const int rf = (f == 4) ? 34 : ((f == 13) ? 35 : ((f == 22) ? 36 : -1));
            const int uc = static_cast<int>(u37[f]) + ((rf >= 0) ? static_cast<int>(u37[rf]) : 0);
            u_face[f] = uc;
            n_unseen += uc;
            if (uc > 0 || f == obs_f) {
                unseen_or_obs_mask |= (1ULL << static_cast<u32>(f));
            }
        }
    } else {
        for (int f = 0; f < kTileTypes; ++f) {
            int u = 4 - vis_draw[f];
            if (f == obs_f) {
                ++u;
            }
            const int uc = (u > 0) ? u : 0;
            u_face[f] = uc;
            n_unseen += uc;
            if (uc > 0 || f == obs_f) {
                unseen_or_obs_mask |= (1ULL << static_cast<u32>(f));
            }
        }
    }
    if (n_unseen <= 0) {
        for (int hero = 0; hero < kPlayers; ++hero) {
            av4[hero].last_draw_key = draw_key;
        }
        return false;
    }
    inv_n = 1.0F / static_cast<float>(n_unseen);

    // Pre-draw 13-tile hand of actor (subtract last_draw!)
    std::memcpy(pre_hand37, s.players.hand_with_red[actor], sizeof(pre_hand37));
    if (last_draw >= 0 && last_draw < kTileTypesWithRed && pre_hand37[last_draw] > 0) {
        --pre_hand37[last_draw];
    }
    std::memcpy(pre_hand34, s.players.hand[actor], sizeof(pre_hand34));
    if (pre_hand34[obs_f] > 0) {
        --pre_hand34[obs_f];
    }

    amc = static_cast<int>(s.players.meld_counts[actor]);
    tsets = (amc <= 4) ? (4 - amc) : 0;
    const int pw_h = round_i / 4;
    const int sw_actor_h = static_cast<int>(s.round.seat_wind[actor]);
    pw_tile = 27 + (pw_h & 3);
    sw_tile = 27 + (sw_actor_h & 3);

    // Reuse post-step wire ShantenOutV71::d_min[obs_f] (exact shanten of hand - obs_f) when available;
    // on tenpai draws (sh0 == 0), this skips all 4-suit DP merges and shanten metadata completely!
    const bool have_post_sh0 = (post_sh != nullptr) && (obs_f >= 0) && (obs_f < kTileTypes) &&
        (s.players.hand[actor][obs_f] > 0) && (post_sh->d_min[obs_f] < 14);
    sh0 = 0;

    if (have_post_sh0) {
        sh0 = static_cast<int>(post_sh->d_min[obs_f]);
    } else {
        compute_base_dp();
        sh0 = combine_at_t32_cpu(m01, m23, tsets) - 1;
        if (amc == 0) {
            compute_pairs_meta();
            const int mk = (base_kinds < 7) ? (7 - base_kinds) : 0;
            const int dp = 6 - base_pairs + mk;
            const int dor = 13 - base_okinds - ((base_opairs > 0) ? 1 : 0);
            if (dp < sh0) {
                sh0 = dp;
            }
            if (dor < sh0) {
                sh0 = dor;
            }
        }
    }

    exp_imp = 0.0F;
    obs_imp = 0.0F;
    actor_val_w = 0.0F;
    sh_cand_mask = 0ULL;
    imp_mask = 0ULL;

    const int rem_wall = (s.round.next_deck_ix > static_cast<int>(s.round.last_deck_ix))
        ? (s.round.next_deck_ix - static_cast<int>(s.round.last_deck_ix))
        : 0;
    wall_w = std::fmin(1.25F, 0.35F + 0.015F * static_cast<float>(rem_wall));
    actor_closed = s.players.is_hand_concealed[actor];
    return true;
}

}  // namespace vr2_detail
}  // namespace hydra3::tpu_host
