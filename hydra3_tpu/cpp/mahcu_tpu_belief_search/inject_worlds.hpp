#pragma once

#include "inject_worlds_core.hpp"

namespace hydra3::tpu_host {

inline InjectWorldsBatchResult inject_worlds_priv_extra_and_dealin_batch(
    BeliefSearchPool& sp,
    const State* roots,
    int G,
    const u8* worlds_g_k_4x37,
    const u8* world_valid_g_k,
    int K,
    u64 seed = 0ULL,
    bool compute_dealin = true,
    const float payoff[4] = kDefaultPayoffPl120,
    bool compute_ron_util = true,
    bool encode_priv_extra = true
) {
    if (G < 0 || K < 0) {
        throw std::invalid_argument(
            "inject_worlds_priv_extra_and_dealin_batch: G and K must be >= 0"
        );
    }
    if (G > 0 && roots == nullptr) {
        throw std::invalid_argument("inject_worlds_priv_extra_and_dealin_batch: null roots");
    }
    if (G > 0 && K > 0 && worlds_g_k_4x37 == nullptr) {
        throw std::invalid_argument("inject_worlds_priv_extra_and_dealin_batch: null worlds_4x37");
    }
    InjectWorldsBatchResult out{};
    out.G = G;
    out.K = K;
    if (G == 0) {
        return out;
    }
    const auto gu_tot = static_cast<std::size_t>(G);
    out.deal_in_prob.allocate(gu_tot * 34U);
    out.expected_ron_pts.allocate(gu_tot * 34U);
    out.ron_util_delta.allocate(gu_tot * 34U);
    out.ron_util_delta_red5.allocate(gu_tot * 3U);
    out.oorasu_ron_ev.allocate(gu_tot * 34U);
    if (K == 0 || (!compute_dealin && !encode_priv_extra)) {
        return out;
    }
    const std::size_t total_u = gu_tot * static_cast<std::size_t>(K);
    if (encode_priv_extra) {
        out.priv_extra_u16.allocate(total_u * 39U * 16U);
    }

    const Tables& tables = sp.tables();
    const RuleConfig& rules = sp.rules();
    const int total = G * K;
    if (!compute_dealin) {
        std::vector<belief_detail::FastPrivExtraRootCtx> root_ctxs(gu_tot);
        auto build_ctxs = [&](int lo, int hi) {
            for (int g = lo; g < hi; ++g) {
                belief_detail::build_fast_priv_extra_root_ctx(
                    roots[g],
                    rules,
                    root_ctxs[static_cast<std::size_t>(g)]
                );
            }
        };
        if (G >= 8) {
            sp.pool().parallel_for_dynamic(
                G,
                belief_detail::compute_chunk(G, sp.num_threads(), 4),
                build_ctxs
            );
        } else {
            build_ctxs(0, G);
        }
        sp.pool().parallel_for_dynamic(
            total,
            belief_detail::compute_chunk(total, sp.num_threads(), (total <= 1024) ? 8 : 16),
            [&](int lo, int hi) {
                for (int idx = lo; idx < hi; ++idx) {
                    const int g = idx / K;
                    const auto gu = static_cast<std::size_t>(g);
                    const auto idx_u = static_cast<std::size_t>(idx);
                    u16* const dst_u16 = out.priv_extra_u16.ptr + idx_u * 39U * 16U;
                    if (world_valid_g_k != nullptr && world_valid_g_k[idx_u] == 0U) {
                        std::memset(
                            dst_u16,
                            0,
                            static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) *
                                sizeof(u16)
                        );
                        continue;
                    }
                    belief_detail::encode_priv_extra_from_world_fast(
                        tables,
                        rules,
                        roots[g],
                        root_ctxs[gu],
                        worlds_g_k_4x37 + idx_u * 148U,
                        dst_u16
                    );
                }
            }
        );
        return out;
    }

    const float* pf = (payoff != nullptr) ? payoff : kDefaultPayoffPl120;
    const H3Grp2Mlp& vgrp = sp.vgrp();
    const bool do_ron_u = compute_ron_util;

    if (!encode_priv_extra) {
        belief_detail::inject_worlds_dealin_no_priv_extra(
            sp,
            roots,
            G,
            K,
            gu_tot,
            total_u,
            total,
            worlds_g_k_4x37,
            world_valid_g_k,
            seed,
            pf,
            vgrp,
            do_ron_u,
            tables,
            rules,
            out
        );
        return out;
    }

    std::vector<int> valid_cnt(gu_tot, K);
    std::vector<u8> use_filt(gu_tot, 0U);
    std::vector<float> base_u(gu_tot, 0.0F);
    for (int g = 0; g < G; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        if (world_valid_g_k != nullptr) {
            int nv = 0;
            const u8* wv_g = world_valid_g_k + gu * static_cast<std::size_t>(K);
            for (int k = 0; k < K; ++k) {
                nv += (wv_g[k] != 0U) ? 1 : 0;
            }
            if (nv > 0) {
                use_filt[gu] = 1U;
                valid_cnt[gu] = nv;
            }
        }
        if (do_ron_u) {
            const State& r = roots[g];
            const int hero = r.current_player & 3;
            const AgariCertRuleParams cr_g = agari_cert_rules_from_rule_config(
                rules,
                static_cast<int>(r.round.round_limit),
                kTargetScore * 100
            );
            base_u[gu] = vgrp.eval_state(r, pf, cr_g).util[hero];
        }
    }

    std::vector<u64> world_dealin_mask(total_u, 0ULL);
    std::vector<float> world_pts;
    std::vector<float> world_du;
    std::vector<float> world_upost;
    std::vector<float> world_du_r5;
    if (do_ron_u) {
        world_pts.assign(total_u * 34U, 0.0F);
        world_du.assign(total_u * 34U, 0.0F);
        world_upost.assign(total_u * 34U, 0.0F);
        world_du_r5.assign(total_u * 3U, 0.0F);
    }

    sp.pool().parallel_for_dynamic(
        total,
        belief_detail::compute_chunk(total, sp.num_threads(), 8),
        [&](int lo, int hi) {
            for (int idx = lo; idx < hi; ++idx) {
                const int g = idx / K;
                const int k = idx % K;
                const auto gu = static_cast<std::size_t>(g);
                const auto idx_u = static_cast<std::size_t>(idx);
                const State& root = roots[g];
                const int hero = root.current_player & 3;
                const u64 g_seed = seed + static_cast<u64>(g) * 0xBF58476D1CE4E5B9ULL;
                const u64 wseed =
                    splitmix64(g_seed ^ (static_cast<u64>(k) * 0x9E3779B97F4A7C15ULL));

                State st = root;
                inject_world_into_state_cpu(
                    tables,
                    rules,
                    st,
                    hero,
                    worlds_g_k_4x37 + idx_u * 148U,
                    wseed,
                    false
                );
                encode_priv_extra_v72(
                    tables,
                    st,
                    out.priv_extra_u16.ptr + idx_u * 39U * 16U,
                    nullptr,
                    nullptr,
                    nullptr,
                    &rules,
                    true
                );

                if (world_valid_g_k != nullptr && use_filt[gu] != 0U &&
                    world_valid_g_k[idx_u] == 0U) {
                    continue;
                }
                i8 ind[kMaxDoraIndicators];
                i8 ura[kMaxDoraIndicators];
                i8 drows[2][kTileTypes] = {};
                dora_indicators_for_state(st, ind, ura);
                dora_rows(rules, ind, ura, drows);
                const bool is_houtei = root.round.is_haitei || live_wall_is_empty(root);
                if (!do_ron_u) {
                    u64 rm_any = 0ULL;
                    for (int o = 0; o < 3; ++o) {
                        const int op = (hero + 1 + o) & 3;
                        if (is_furiten(st.players, op)) {
                            continue;
                        }
                        i8 dora[kTileTypes];
                        select_dora(drows, st.players.riichi[op], dora);
                        for (int t = 0; t < 34; ++t) {
                            if (!st.players.can_win[op][t]) {
                                continue;
                            }
                            const u64 bit = 1ULL << static_cast<u32>(t);
                            if ((rm_any & bit) != 0ULL) {
                                continue;
                            }
                            if (!is_houtei) {
                                const YakuValue yv = belief_detail::eval_seat_yaku(
                                    tables,
                                    rules,
                                    st,
                                    op,
                                    st.players.hand_with_red[op],
                                    t,
                                    true,
                                    dora
                                );
                                if (!yv.has_yaku) {
                                    continue;
                                }
                            }
                            rm_any |= bit;
                        }
                    }
                    world_dealin_mask[idx_u] = rm_any;
                    continue;
                }

                const int dlr = root.round.dealer & 3;
                const int rnd = root.round.round;
                const int hb = root.round.honba;
                const int kyo = root.round.kyotaku;
                const AgariCertRuleParams cr_g = agari_cert_rules_from_rule_config(
                    rules,
                    static_cast<int>(root.round.round_limit),
                    kTargetScore * 100
                );
                u8 iw[4];
                for (int p = 0; p < 4; ++p) {
                    iw[p] = static_cast<u8>(root.round.init_wind[p] & 3);
                }
                u64 rm[3] = {};
                u64 yak_m[3] = {};
                i32 p100[3][34] = {};
                i32 p100r[3][3] = {};
                i32 yak_fan[3][34] = {};
                for (int o = 0; o < 3; ++o) {
                    const int op = (hero + 1 + o) & 3;
                    if (is_furiten(st.players, op)) {
                        continue;
                    }
                    const bool rii = st.players.riichi[op];
                    const bool dr = st.players.double_riichi[op];
                    const bool ipp = st.players.ippatsu[op] && rii;
                    const bool op_dlr = (op == dlr);
                    i8 dora[kTileTypes];
                    select_dora(drows, rii, dora);
                    for (int t = 0; t < 34; ++t) {
                        if (!st.players.can_win[op][t]) {
                            continue;
                        }
                        const YakuValue yv = belief_detail::eval_seat_yaku(
                            tables,
                            rules,
                            st,
                            op,
                            st.players.hand_with_red[op],
                            t,
                            true,
                            dora
                        );
                        if (!yv.has_yaku && !is_houtei) {
                            continue;
                        }
                        const bool yak = (yv.has_yaku && yv.fu == 0);
                        const i32 fu = yak ? 0 : ((yv.fu > 0) ? yv.fu : 30);
                        const i32 fan = yv.fan + (yak ? 0 : (ipp + dr + (is_houtei ? 1 : 0)));
                        p100[o][t] =
                            win_score(yaku_score(fan, fu, rules.enable_kiriage_mangan), op_dlr);
                        rm[o] |= 1ULL << static_cast<u32>(t);
                        if (yak) {
                            yak_m[o] |= 1ULL << static_cast<u32>(t);
                            yak_fan[o][t] = fan;
                        }
                        if (const int sr = belief_detail::red_suit(t); sr >= 0) {
                            const i32 fr = yak ? fan : (fan + (rules.use_red_fives ? 1 : 0));
                            p100r[o][sr] =
                                win_score(yaku_score(fr, fu, rules.enable_kiriage_mangan), op_dlr);
                        }
                    }
                }
                const u64 any_rm = rm[0] | rm[1] | rm[2];
                world_dealin_mask[idx_u] = any_rm;
                auto eval_ron = [&](int t, bool red5, int sr, float& paid, float& u_post) {
                    const u64 bit = 1ULL << static_cast<u32>(t);
                    const int nw =
                        ((rm[0] & bit) != 0ULL) + ((rm[1] & bit) != 0ULL) + ((rm[2] & bit) != 0ULL);
                    i32 sc[4];
                    for (int p = 0; p < 4; ++p) {
                        sc[p] = root.round.score[p] * 100;
                    }
                    if (nw >= 3 && rules.allow_double_ron && rules.enable_special_abortive_draw &&
                        rules.enable_triple_ron_abort) {
                        paid = 0.0F;
                        u_post = vgrp.eval_mlp_only(sc, iw, rnd, hb + 1, kyo, pf, cr_g).util[hero];
                        return;
                    }
                    bool first = true;
                    bool dw = false;
                    int tot = 0;
                    for (int o = 0; o < 3; ++o) {
                        if ((rm[o] & bit) == 0ULL) {
                            continue;
                        }
                        const int op = (hero + 1 + o) & 3;
                        const int score_pts = (red5 && sr >= 0 ? p100r[o][sr] : p100[o][t]) * 100;
                        const int hb_pts = (first || rules.multi_ron_all_honba) ? hb * 300 : 0;
                        const int kyo_pts = first ? kyo * 1000 : 0;
                        const bool is_yak = ((yak_m[o] & bit) != 0ULL);
                        tot += belief_detail::apply_analytical_ron_payment(
                            st,
                            rules,
                            op,
                            hero,
                            dlr,
                            score_pts,
                            hb_pts,
                            kyo_pts,
                            is_yak,
                            is_yak ? yak_fan[o][t] : 0,
                            sc
                        );
                        dw = dw || (op == dlr);
                        first = false;
                        if (!rules.allow_double_ron) {
                            break;
                        }
                    }
                    paid = static_cast<float>(tot);
                    u_post =
                        vgrp.eval_post_kyoku(sc, iw, dlr, rnd, dw, dw ? (hb + 1) : 0, 0, pf, cr_g)
                            .util[hero];
                };
                const float bu_g = base_u[gu];
                float* w_pts = world_pts.data() + idx_u * 34U;
                float* w_du = world_du.data() + idx_u * 34U;
                float* w_up = world_upost.data() + idx_u * 34U;
                float* w_dur = world_du_r5.data() + idx_u * 3U;
                for (u64 m = any_rm; m != 0ULL; m &= m - 1ULL) {
                    const int t = std::countr_zero(m);
                    float paid = 0.0F, up = 0.0F;
                    eval_ron(t, false, -1, paid, up);
                    w_pts[t] = paid;
                    w_up[t] = up;
                    w_du[t] = up - bu_g;
                    if (const int sr = belief_detail::red_suit(t); sr >= 0) {
                        float pr = 0.0F, upr = 0.0F;
                        eval_ron(t, true, sr, pr, upr);
                        w_dur[sr] = upr - bu_g;
                    }
                }
            }
        }
    );

    auto reduce_dealin = [&](int lo, int hi) {
        for (int g = lo; g < hi; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            int hits[34] = {};
            float pts_sum[34] = {};
            float du_sum[34] = {};
            float up_sum[34] = {};
            float dur_sum[3] = {};
            const std::size_t base = gu * static_cast<std::size_t>(K);
            for (int k = 0; k < K; ++k) {
                const std::size_t wk = base + static_cast<std::size_t>(k);
                const u64 mask = world_dealin_mask[wk];
                for (u64 m = mask; m != 0ULL; m &= m - 1ULL) {
                    const int t = std::countr_zero(m);
                    ++hits[t];
                    if (do_ron_u) {
                        pts_sum[t] += world_pts[wk * 34U + static_cast<std::size_t>(t)];
                        du_sum[t] += world_du[wk * 34U + static_cast<std::size_t>(t)];
                        up_sum[t] += world_upost[wk * 34U + static_cast<std::size_t>(t)];
                        if (const int sr = belief_detail::red_suit(t); sr >= 0) {
                            dur_sum[sr] += world_du_r5[wk * 3U + static_cast<std::size_t>(sr)];
                        }
                    }
                }
            }
            const float inv_k = 1.0F / static_cast<float>(std::max(1, valid_cnt[gu]));
            float* dst_di = out.deal_in_prob.ptr + gu * 34U;
            float* dst_pts = out.expected_ron_pts.ptr + gu * 34U;
            float* dst_du = out.ron_util_delta.ptr + gu * 34U;
            float* dst_ev = out.oorasu_ron_ev.ptr + gu * 34U;
            float* dst_dur = out.ron_util_delta_red5.ptr + gu * 3U;
            for (int t = 0; t < 34; ++t) {
                dst_di[t] = static_cast<float>(hits[t]) * inv_k;
                if (do_ron_u) {
                    dst_pts[t] = (hits[t] > 0) ? (pts_sum[t] / static_cast<float>(hits[t])) : 0.0F;
                    dst_du[t] = du_sum[t] * inv_k;
                    dst_ev[t] =
                        (hits[t] > 0) ? (up_sum[t] / static_cast<float>(hits[t])) : base_u[gu];
                } else {
                    dst_pts[t] = 0.0F;
                    dst_du[t] = 0.0F;
                    dst_ev[t] = 0.0F;
                }
            }
            for (int sr = 0; sr < 3; ++sr) {
                dst_dur[sr] = do_ron_u ? (dur_sum[sr] * inv_k) : 0.0F;
            }
        }
    };
    if (G >= 8) {
        sp.pool().parallel_for_dynamic(
            G,
            belief_detail::compute_chunk(G, sp.num_threads(), 4),
            reduce_dealin
        );
    } else {
        reduce_dealin(0, G);
    }
    return out;
}

}  // namespace hydra3::tpu_host
