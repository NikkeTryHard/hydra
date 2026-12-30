#pragma once

#include "worlds_sample.hpp"

namespace hydra3::tpu_host {

struct WorldsPrivAndDealInResult {
    int K = 0, valid_worlds = 0;
    AlignedSlab<u16> priv_extra_u16;
    float deal_in_prob[kTileTypes] = {}, expected_ron_pts[kTileTypes] = {},
          expected_ron_pts_red5[3] = {};
    float opp_ron_prob[kTileTypes][3] = {};
    // World-averaged immediate rank-payoff delta E[1_{Ron on t} *
    // (V_GRP(post_ron) - V_GRP(base))].
    float ron_util_delta[kTileTypes] = {}, ron_util_delta_red5[3] = {};
};

inline WorldsPrivAndDealInResult inject_worlds_priv_extra_and_dealin(
    const Tables& tables,
    const State& root,
    const RuleConfig& rules,
    const u8* worlds_4x37,
    const u8* world_valid,
    int K,
    u64 seed,
    const H3Grp2Mlp* vgrp_opt = nullptr,
    const float payoff[4] = kDefaultPayoffPl120
) {
    WorldsPrivAndDealInResult out{};
    out.K = K;
    if (K <= 0) {
        return out;
    }
    out.priv_extra_u16.allocate(static_cast<std::size_t>(K) * 39U * 16U);
    int nv = 0;
    for (int k = 0; k < K; ++k) {
        nv += (!world_valid || world_valid[k] != 0U) ? 1 : 0;
    }
    const bool filt = (world_valid != nullptr && nv > 0);
    out.valid_worlds = filt ? nv : K;
    const int hero = root.current_player & 3, dlr = root.round.dealer & 3, rnd = root.round.round;
    const int hb = root.round.honba, kyo = root.round.kyotaku;
    const AgariCertRuleParams cr =
        agari_cert_rules_from_rule_config(rules, root.round.round_limit, kTargetScore * 100);
    const float base_u = vgrp_opt ? vgrp_opt->eval_state(root, payoff, cr).util[hero] : 0.0F;
    u8 iw[4];
    for (int p = 0; p < 4; ++p) {
        iw[p] = static_cast<u8>(root.round.init_wind[p] & 3);
    }
    float hits[34] = {}, ps[34] = {}, prs[3] = {}, dus[34] = {}, durs[3] = {}, oc[34][3] = {};
    for (int k = 0; k < K; ++k) {
        State st = root;
        inject_world_into_state_cpu(
            tables,
            rules,
            st,
            hero,
            worlds_4x37 + static_cast<std::size_t>(k) * 148U,
            splitmix64(seed ^ (static_cast<u64>(k) * 0x9E3779B97F4A7C15ULL)),
            false
        );
        encode_priv_extra_v72(
            tables,
            st,
            out.priv_extra_u16.ptr + static_cast<std::size_t>(k) * 39U * 16U,
            nullptr,
            nullptr,
            nullptr,
            &rules,
            true
        );
        if (filt && world_valid[k] == 0U) {
            continue;
        }
        i8 ind[kMaxDoraIndicators], ura[kMaxDoraIndicators], drows[2][kTileTypes] = {};
        dora_indicators_for_state(st, ind, ura);
        dora_rows(rules, ind, ura, drows);
        const bool is_houtei = root.round.is_haitei || live_wall_is_empty(root);
        u64 rm[3] = {};
        u64 yak_m[3] = {};
        i32 p100[3][34] = {}, p100r[3][3] = {}, yak_fan[3][34] = {};
        for (int o = 0; o < 3; ++o) {
            const int op = (hero + 1 + o) & 3;
            if (is_furiten(st.players, op)) {
                continue;
            }
            const bool rii = st.players.riichi[op], dr = st.players.double_riichi[op];
            const bool ipp = st.players.ippatsu[op] && rii, op_dlr = (op == dlr);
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
                p100[o][t] = win_score(yaku_score(fan, fu, rules.enable_kiriage_mangan), op_dlr);
                rm[o] |= 1ULL << static_cast<u32>(t);
                if (yak) {
                    yak_m[o] |= 1ULL << static_cast<u32>(t);
                    yak_fan[o][t] = fan;
                }
                oc[t][o] += 1.0F;
                if (const int sr = belief_detail::red_suit(t); sr >= 0) {
                    const i32 fr = yak ? fan : (fan + (rules.use_red_fives ? 1 : 0));
                    p100r[o][sr] =
                        win_score(yaku_score(fr, fu, rules.enable_kiriage_mangan), op_dlr);
                }
            }
        }
        auto eval_ron = [&](int t, bool red5, int sr, float& paid, float& du) {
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
                du = vgrp_opt
                    ? (vgrp_opt->eval_mlp_only(sc, iw, rnd, hb + 1, kyo, payoff, cr).util[hero] -
                       base_u)
                    : 0.0F;
                return;
            }
            bool first = true, dw = false;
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
            du = vgrp_opt
                ? (vgrp_opt->eval_post_kyoku(sc, iw, dlr, rnd, dw, dw ? (hb + 1) : 0, 0, payoff, cr)
                       .util[hero] -
                   base_u)
                : 0.0F;
        };
        for (u64 any = rm[0] | rm[1] | rm[2]; any != 0ULL; any &= any - 1ULL) {
            const int t = __builtin_ctzll(any);
            hits[t] += 1.0F;
            float p_pts = 0.0F, du = 0.0F;
            eval_ron(t, false, -1, p_pts, du);
            ps[t] += p_pts;
            dus[t] += du;
            if (const int sr = belief_detail::red_suit(t); sr >= 0) {
                float pr = 0.0F, dur = 0.0F;
                eval_ron(t, true, sr, pr, dur);
                prs[sr] += pr;
                durs[sr] += dur;
            }
        }
    }
    const float inv_k = 1.0F / static_cast<float>(std::max(1, out.valid_worlds));
    for (int t = 0; t < 34; ++t) {
        out.deal_in_prob[t] = hits[t] * inv_k;
        out.expected_ron_pts[t] = (hits[t] > 0.0F) ? (ps[t] / hits[t]) : 0.0F;
        out.ron_util_delta[t] = dus[t] * inv_k;
        for (int o = 0; o < 3; ++o) {
            out.opp_ron_prob[t][o] = oc[t][o] * inv_k;
        }
        if (const int sr = belief_detail::red_suit(t); sr >= 0) {
            out.expected_ron_pts_red5[sr] = (hits[t] > 0.0F) ? (prs[sr] / hits[t]) : 0.0F;
            out.ron_util_delta_red5[sr] = durs[sr] * inv_k;
        }
    }
    return out;
}

}  // namespace hydra3::tpu_host
