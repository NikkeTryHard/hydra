#include "types.cuh"
#include "util.cuh"

namespace hydra3::aivat {

// Finalize pending kyoku (flush Ura AIVAT + Style Telemetry)
void GameCtx::flush_kyoku() {
    if (!in_kyoku)
        return;
    // 1. Style Telemetry for hero (challenger) and 3 champions
    auto add_style = [&](int p) -> StyleCounts& {
        return (p == hero) ? rec.chal_style : rec.champ_style;
    };
    for (int p = 0; p < 4; ++p) {
        auto& sc = add_style(p);
        ++sc.rounds;
        if (riichi_in_kyoku[p])
            ++sc.riichi;
        if (called_in_kyoku[p])
            ++sc.calls;
    }
    if (kyoku_had_ryukyoku) {
        update_can_win_all();
        // Detect exhaustive draw (wall_rem == 0) vs abortive draw
        if (wall_rem <= 0) {
            for (int p = 0; p < 4; ++p) {
                auto& sc = add_style(p);
                ++sc.exhaustive_draws;
                bool tp = false;
                for (int f = 0; f < 34; ++f) {
                    if (st.players.can_win[p][f]) {
                        tp = true;
                        break;
                    }
                }
                if (tp)
                    ++sc.tenpai_at_draw;
            }
        }
        for (int p = 0; p < 4; ++p) {
            if (riichi_in_kyoku[p]) {
                add_style(p).post_riichi_score_delta += ryukyoku_deltas[p] - 1000;
            }
        }
    }
    if (!pending_horas.empty()) {
        // Identify the head-bump (atamahane) winner who receives kyotaku riichi sticks.
        // For tsumo or single ron that is the sole winner; for double/triple ron it is the
        // winner closest clockwise from target (discarder), matching eval_multi below.
        int kyotaku_winner = pending_horas[0].actor;
        if (pending_horas.size() > 1U) {
            const int tgt = pending_horas[0].target;
            int best_off = 4;
            for (const auto& h : pending_horas) {
                const int off = (h.actor - tgt + 4) & 3;
                if (off >= 1 && off < best_off) {
                    best_off = off;
                    kyotaku_winner = h.actor;
                }
            }
        }
        // Style stats per hora
        for (const auto& h : pending_horas) {
            const int w = h.actor;
            const int t = h.target;
            auto& sw = add_style(w);
            ++sw.wins;
            const int ky_sub = (w == kyotaku_winner) ? (1000 * kyotaku) : 0;
            const int raw_gain = h.deltas[w] - ky_sub;
            const int win_pts = std::max(0, raw_gain);
            sw.win_pts_sum += win_pts;
            if (win_pts >= (w == oya ? 12000 : 8000))
                ++sw.mangan_plus;
            if (called_in_kyoku[w]) {
                ++sw.open_wins;
                ++sw.post_call_wins;
                sw.open_win_pts_sum += win_pts;
            } else if (!riichi_in_kyoku[w]) {
                ++sw.dama_wins;
                sw.dama_win_pts_sum += win_pts;
            }
            if (riichi_in_kyoku[w]) {
                ++sw.post_riichi_wins;
            }
            if (w != t && t >= 0 && t < 4) {
                auto& stg = add_style(t);
                ++stg.deal_ins;
                stg.dealin_pts_sum += std::max(0, -h.deltas[t]);
                if (called_in_kyoku[t])
                    ++stg.post_call_dealins;
                if (riichi_in_kyoku[t])
                    ++stg.post_riichi_dealins;
            }
        }
        // Net score delta for riichi seats across all simultaneous horas
        std::array<int, 4> tot_d = {0, 0, 0, 0};
        for (const auto& h : pending_horas) {
            for (int p = 0; p < 4; ++p)
                tot_d[p] += h.deltas[p];
        }
        for (int p = 0; p < 4; ++p) {
            if (riichi_in_kyoku[p]) {
                add_style(p).post_riichi_score_delta += tot_d[p] - 1000;
            }
        }

        // 2. Exact Analytical Tier-0A Ura-Dora AIVAT!
        // Pre-ura-flip gate: at least one winner is in riichi and non-yakuman with han_no_ura < 13.
        bool any_riichi_non_ym = false;
        const int D = std::clamp(n_dora_ind, 1, mahcu::kMaxDoraIndicators);
        struct WinInfo {
            int w = 0;
            int t = 0;
            bool in_riichi = false;
            bool is_ym = false;
            int han0 = 0;
            int fu0 = 0;
            int full34[34] = {};
        };
        std::vector<WinInfo> winfos;
        winfos.reserve(pending_horas.size());
        for (const auto& h : pending_horas) {
            WinInfo wi{};
            wi.w = h.actor;
            wi.t = h.target;
            wi.in_riichi = st.players.riichi[h.actor];
            const bool is_ts = (h.actor == h.target);
            const bool ok = eval_hand_no_ura(
                h.actor,
                h.win_tile,
                is_ts,
                wi.in_riichi,
                st.players.double_riichi[h.actor],
                st.players.ippatsu[h.actor],
                h.is_rinshan,
                h.is_chankan,
                h.is_haitei,
                h.is_houtei,
                h.is_tenhou,
                h.is_chiihou,
                wi.han0,
                wi.fu0,
                wi.is_ym
            );
            if (!ok) {
                wi.han0 = std::max(1, wi.han0);
                wi.fu0 = 30;
            }
            get_full_hand34(st, h.actor, wi.full34);
            // Add ron winning tile to full34 for ura counting!
            if (!is_ts && h.win_tile >= 0 && h.win_tile < 37) {
                ++wi.full34[tile_to_face(h.win_tile)];
            }
            if (wi.in_riichi && !wi.is_ym && wi.han0 < 13) {
                any_riichi_non_ym = true;
            }
            winfos.push_back(wi);
        }

        if (any_riichi_non_ym && !pending_horas[0].ura_markers.empty() && n_unseen >= D) {
            int unseen34[34] = {};
            for (int f = 0; f < 34; ++f)
                unseen34[f] = unseen37[f];
            unseen34[4] += unseen37[34];
            unseen34[13] += unseen37[35];
            unseen34[22] += unseen37[36];

            const auto& obs_uras = pending_horas[0].ura_markers;
            bool dealer_cont = false;
            for (const auto& wi : winfos) {
                if (wi.w == oya)
                    dealer_cont = true;
            }

            if (winfos.size() == 1U) {
                const auto& wi = winfos[0];
                int obs_k = 0;
                for (int u : obs_uras) {
                    if (u >= 0 && u < 37) {
                        obs_k += wi.full34[dora_next_face(tile_to_face(u))];
                    }
                }
                obs_k = std::min(20, obs_k);

                // Cross-check our pre-ura score calculation against actual log deltas!
                const int obs_bp = mahcu::yaku_score(wi.han0 + obs_k, wi.fu0, false);
                const auto pred_sc = apply_single_win_scores(
                    cur_scores,
                    wi.w,
                    wi.t,
                    oya,
                    honba,
                    kyotaku,
                    obs_bp
                );
                ++rec.ura_events;
                if (pred_sc[wi.w] - cur_scores[wi.w] == pending_horas[0].deltas[wi.w]) {
                    ++rec.ura_exact_matches;
                }

                double probs[21] = {};
                exact_uradora_hit_dist(
                    unseen34,
                    wi.full34,
                    static_cast<int>(obs_uras.size()),
                    probs
                );
                Util4 exp_u{};
                Util4 obs_u{};
                for (int k = 0; k < 21; ++k) {
                    if (probs[k] <= 0.0 && k != obs_k)
                        continue;
                    const int bp = mahcu::yaku_score(wi.han0 + k, wi.fu0, false);
                    const auto sc_k = apply_single_win_scores(
                        cur_scores,
                        wi.w,
                        wi.t,
                        oya,
                        honba,
                        kyotaku,
                        bp
                    );
                    const Util4 uk = eval_post_kyoku_util(
                        grp,
                        grand_kyoku,
                        oya,
                        honba,
                        dealer_cont,
                        0,
                        sc_k,
                        hero
                    );
                    if (probs[k] > 0.0) {
                        exp_u += uk * probs[k];
                    }
                    if (k == obs_k) {
                        obs_u = uk;
                    }
                }
                rec.c_ura += (exp_u - obs_u);
            } else {
                // Rare double/triple ron: exact 64-sample without-replacement MC over unseen34!
                auto eval_multi = [&](const std::vector<int>& uras) -> Util4 {
                    std::array<int, 4> sc = cur_scores;
                    // Head-bump order from target (discarder)
                    const int tgt = winfos[0].t;
                    bool gave_sticks = false;
                    for (int off = 1; off <= 3; ++off) {
                        const int seat = (tgt + off) & 3;
                        for (const auto& wi : winfos) {
                            if (wi.w != seat)
                                continue;
                            int k = 0;
                            if (wi.in_riichi && !wi.is_ym) {
                                for (int u : uras) {
                                    if (u >= 0 && u < 37) {
                                        k += wi.full34[dora_next_face(tile_to_face(u))];
                                    }
                                }
                            }
                            const int bp = wi.is_ym
                                ? mahcu::yaku_score(wi.han0, 0, false)
                                : mahcu::yaku_score(wi.han0 + k, wi.fu0, false);
                            const int mult = (wi.w == oya) ? 6 : 4;
                            const int hb_pay = gave_sticks ? 0 : (300 * honba);
                            const int ky_pay = gave_sticks ? 0 : (1000 * kyotaku);
                            const int pay = ceil100(bp * mult) + hb_pay;
                            sc[tgt] -= pay;
                            sc[wi.w] += pay + ky_pay;
                            gave_sticks = true;
                        }
                    }
                    return eval_post_kyoku_util(
                        grp,
                        grand_kyoku,
                        oya,
                        honba,
                        dealer_cont,
                        0,
                        sc,
                        hero
                    );
                };

                const Util4 obs_u = eval_multi(obs_uras);
                std::vector<int> pool;
                pool.reserve(static_cast<Sz>(n_unseen));
                for (int f = 0; f < 34; ++f) {
                    for (int c = 0; c < unseen34[f]; ++c)
                        pool.push_back(f);
                }
                constexpr int kMcUra = 64;
                Util4 exp_u{};
                const int du = static_cast<int>(obs_uras.size());
                std::vector<int> draw_u(static_cast<Sz>(du));
                for (int m = 0; m < kMcUra; ++m) {
                    // Partial Fisher-Yates of size du
                    for (int i = 0; i < du; ++i) {
                        const Sz j = static_cast<Sz>(i) +
                            (splitmix64(rng) % (pool.size() - static_cast<Sz>(i)));
                        std::swap(pool[static_cast<Sz>(i)], pool[j]);
                        draw_u[static_cast<Sz>(i)] = pool[static_cast<Sz>(i)];
                    }
                    exp_u += eval_multi(draw_u) * (1.0 / static_cast<double>(kMcUra));
                }
                ++rec.ura_events;
                rec.c_ura += (exp_u - obs_u);
            }
        }
    }
    in_kyoku = false;
}

}  // namespace hydra3::aivat
