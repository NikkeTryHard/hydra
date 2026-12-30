#pragma once

#include "pool_pack_boot.hpp"

namespace hydra3::tpu_host {

inline bool BeliefSearchPool::step_one_for_latch(
    State& s,
    int act,
    u64 seed,
    u32& deal
) const noexcept {
    if (s.round.round >= s.round.round_limit) {
        step_with_seed(tables_, s, act, seed, deal, ecfg_);
        return s.terminated || s.truncated;
    }
    if (act == kActionKyuushu && !s.terminated && !s.truncated &&
        s.legal_action_mask[kActionKyuushu] != 0U) {
        for (int player = 0; player < kPlayers; ++player) {
            s.rewards[player] = 0.0F;
        }
        s.current_player = s.round.dealer;
        s.round.honba += 1;
        s.step_count += 1;
        return true;
    }
    const int pr = s.round.round;
    const int ph = s.round.honba;
    const int plw = vr2_detail::compute_live_wall(s);
    step_with_seed(tables_, s, act, seed, deal, ecfg_latch_);
    if (s.round.terminated_round && !s.terminated) {
        finalize_kyoku_metadata_for_latch(s, rules_);
        return true;
    }
    return vr2_detail::detect_kyoku_boundary(
        s.terminated,
        pr,
        ph,
        plw,
        s.round.round,
        s.round.honba,
        vr2_detail::compute_live_wall(s)
    );
}

inline BeliefSearchPool::RiichiUraRbPre BeliefSearchPool::capture_riichi_ura_rb_pre(
    const State& s,
    int act
) const noexcept {
    RiichiUraRbPre pre{};
    if (!rules_.enable_ura_dora || s.terminated || s.truncated ||
        s.round.round >= s.round.round_limit || act < 0 || act >= kMaxActions ||
        s.legal_action_mask[act] == 0U) {
        return pre;
    }
    int w = -1;
    bool is_tsumo = false;
    if (act == kActionTsumo) {
        w = static_cast<int>(s.current_player) & 3;
        is_tsumo = true;
    } else if (act == kActionRon) {
        for (int p = 0; p < kPlayers; ++p) {
            if (s.pending_winners[p]) {
                return pre;
            }
        }
        w = static_cast<int>(s.current_player) & 3;
    } else if (act == kActionPass) {
        int n_pend = 0;
        for (int p = 0; p < kPlayers; ++p) {
            if (s.pending_winners[p]) {
                w = p;
                ++n_pend;
            }
        }
        if (n_pend != 1) {
            return pre;
        }
    } else {
        return pre;
    }
    if (!s.players.riichi[w] ||
        revealed_omote_dora_count(s.round.n_kan_doras, rules_.enable_kan_dora) != 1) {
        return pre;
    }
    const int u_sampled = static_cast<int>(s.round.ura_dora_indicators[0]);
    if (u_sampled < 0 || u_sampled >= kTileTypesWithRed ||
        s.round.deck[kFirstDoraIndicatorIndex - 1] != s.round.ura_dora_indicators[0]) {
        return pre;
    }
    for (int i = 1; i < kMaxDoraIndicators; ++i) {
        if (s.round.ura_dora_indicators[i] >= 0) {
            return pre;
        }
    }
    const i32 fu = s.players.fu[w][kWinCurrentTile];
    if (fu <= 0 || (is_tsumo && is_uninterrupted_first_turn(s, s.round.next_deck_ix)) ||
        (rules_.enable_pao && pao_info(s, w, rules_).active)) {
        return pre;
    }
    const int loser = is_tsumo ? -1 : static_cast<int>(s.round.last_player);
    const int win_tile = is_tsumo ? -1 : static_cast<int>(s.round.target);
    if (!is_tsumo &&
        (loser < 0 || loser >= kPlayers || loser == w || win_tile < 0 ||
         win_tile >= kTileTypesWithRed)) {
        return pre;
    }
    const bool ippatsu = s.players.ippatsu[w] && s.players.riichi[w];
    const bool double_riichi = s.players.double_riichi[w];
    i32 total_fan = s.players.fan[w][kWinCurrentTile];
    if (is_tsumo) {
        const bool can_after_kan = s.round.can_after_kan;
        const bool is_haitei = s.round.is_haitei && !can_after_kan;
        total_fan += (can_after_kan ? 1 : 0) + (ippatsu ? 1 : 0) + (double_riichi ? 1 : 0) +
            (is_haitei ? 1 : 0);
    } else {
        const bool robbing = s.round.kan_declared;
        const bool houtei = s.round.is_haitei && !robbing;
        total_fan +=
            (ippatsu ? 1 : 0) + (double_riichi ? 1 : 0) + (robbing ? 1 : 0) + (houtei ? 1 : 0);
    }
    int tot_kan = 0;
    for (int p = 0; p < kPlayers; ++p) {
        tot_kan += static_cast<int>(s.players.n_kan[p]);
        pre.pre_score[p] = s.round.score[p];
    }
    pre.eligible = true;
    pre.is_tsumo = is_tsumo;
    pre.winner = w;
    pre.loser = loser;
    pre.win_tile = win_tile;
    pre.u_sampled = u_sampled;
    pre.pre_dealer = static_cast<int>(s.round.dealer) & 3;
    pre.pre_round = static_cast<int>(s.round.round);
    pre.pre_round_limit = static_cast<int>(s.round.round_limit);
    pre.pre_honba = s.round.honba;
    pre.pre_kyotaku = static_cast<int>(s.round.kyotaku);
    pre.pre_n_kan_doras = static_cast<int>(s.round.n_kan_doras);
    pre.pre_tot_kan = tot_kan;
    pre.total_fan_sampled = total_fan;
    pre.fu = fu;
    return pre;
}

inline bool BeliefSearchPool::try_eval_riichi_ura_rb(
    const State& s,
    const BeliefSearchPool::RiichiUraRbPre& pre,
    int hero,
    const float pf[4],
    float out_util4[4],
    float out_rank4[4]
) const noexcept {
    if (!pre.eligible) {
        return false;
    }
    int n_won = 0;
    for (int p = 0; p < kPlayers; ++p) {
        n_won += s.players.has_won[p] ? 1 : 0;
    }
    if (n_won != 1 || !s.players.has_won[pre.winner]) {
        return false;
    }
    int winner_cnt[kTileTypes] = {};
    for (int t = 0; t < kTileTypesWithRed; ++t) {
        const int c = static_cast<int>(s.players.hand_with_red[pre.winner][t]);
        if (c > 0) {
            winner_cnt[to_tile_type(t)] += c;
        }
    }
    if (!pre.is_tsumo) {
        winner_cnt[to_tile_type(pre.win_tile)] += 1;
    }
    for (int slot = 0; slot < kMaxMelds; ++slot) {
        const u16 meld = s.players.melds[pre.winner][slot];
        if (meld_is_empty(meld)) {
            continue;
        }
        const int target = meld_target_type(meld);
        if (meld_is_pon(meld)) {
            winner_cnt[target] += 3;
        } else if (meld_is_kan(meld)) {
            winner_cnt[target] += 4;
        } else if (meld_is_chi(meld)) {
            const int start = clamp_int(target - chi_index(meld_action(meld)), 0, 31);
            for (int off = 0; off < 3; ++off) {
                winner_cnt[start + off] += 1;
            }
        }
    }
    const int u_hits = clamp_int(winner_cnt[dora_of_indicator(to_tile_type(pre.u_sampled))], 0, 4);
    const i32 base_fan = pre.total_fan_sampled - u_hits;
    if (base_fan < 1) {
        return false;
    }
    auto compute_post_scores_100 = [&](i32 basic, i32 out_sc100[kPlayers]) noexcept {
        if (pre.is_tsumo) {
            i32 pay100[kPlayers] = {};
            tsumo_payments(
                pre.winner,
                pre.pre_dealer,
                basic,
                pre.pre_honba * kHonbaPerPayer,
                pay100
            );
            pay100[pre.winner] += kRiichiBetScore * pre.pre_kyotaku;
            for (int p = 0; p < kPlayers; ++p) {
                out_sc100[p] = pre.pre_score[p] + pay100[p];
            }
        } else {
            const i32 pay100 =
                win_score(basic, pre.winner == pre.pre_dealer) + pre.pre_honba * kHonbaScore;
            for (int p = 0; p < kPlayers; ++p) {
                out_sc100[p] = pre.pre_score[p];
            }
            out_sc100[pre.loser] -= pay100;
            out_sc100[pre.winner] += pay100 + kRiichiBetScore * pre.pre_kyotaku;
        }
    };
    i32 chk_sc100[kPlayers];
    compute_post_scores_100(
        yaku_score(pre.total_fan_sampled, pre.fu, rules_.enable_kiriage_mangan),
        chk_sc100
    );
    if (!s.terminated) {
        for (int p = 0; p < kPlayers; ++p) {
            if (chk_sc100[p] != s.round.score[p]) {
                return false;
            }
        }
    } else {
        bool any_neg = false;
        for (int p = 0; p < kPlayers; ++p) {
            any_neg = any_neg || (chk_sc100[p] < 0);
        }
        if (!rules_.enable_tobi || !any_neg) {
            return false;
        }
    }
    const bool psq = (s.round.per_seat_queues != 0U);
    const int hi_c = psq
        ? kFirstDrawIndex
        : clamp_int(static_cast<int>(s.round.next_deck_ix), kDeadWallTiles - 1, kFirstDrawIndex);
    int hits_cnt[5] = {};
    int total_unseen = 0;
    for (int ix = 0; ix <= hi_c; ++ix) {
        const bool drn =
            psq && ix >= kDeadWallTiles && static_cast<u8>(s.round.deck[ix]) == kDrawnDeckSentinel;
        if (drn ||
            !deck_slot_is_unseen(
                ix,
                hi_c,
                pre.pre_n_kan_doras,
                pre.pre_tot_kan,
                rules_.enable_kan_dora
            )) {
            continue;
        }
        const int tile = static_cast<int>(s.round.deck[ix]);
        if (tile < 0 || tile >= kTileTypesWithRed) {
            return false;
        }
        const int d = clamp_int(winner_cnt[dora_of_indicator(to_tile_type(tile))], 0, 4);
        ++hits_cnt[d];
        ++total_unseen;
    }
    if (total_unseen <= 0) {
        return false;
    }
    i32 uniq_basic[5];
    int uniq_cnt[5];
    int n_uniq = 0;
    for (int d = 0; d <= 4; ++d) {
        if (hits_cnt[d] == 0) {
            continue;
        }
        const i32 b = yaku_score(base_fan + d, pre.fu, rules_.enable_kiriage_mangan);
        if (n_uniq > 0 && uniq_basic[n_uniq - 1] == b) {
            uniq_cnt[n_uniq - 1] += hits_cnt[d];
        } else {
            uniq_basic[n_uniq] = b;
            uniq_cnt[n_uniq] = hits_cnt[d];
            ++n_uniq;
        }
    }
    const bool dealer_cont = (pre.winner == pre.pre_dealer);
    const int next_honba = dealer_cont ? (pre.pre_honba + 1) : 0;
    u8 iw[4];
    for (int p = 0; p < kPlayers; ++p) {
        iw[p] = static_cast<u8>(s.round.init_wind[p] & 3);
    }
    const AgariCertRuleParams lane_cr =
        agari_cert_rules_from_rule_config(rules_, pre.pre_round_limit, kTargetScore * 100);
    const int hero_idx = hero & 3;
    const double inv_tot = 1.0 / static_cast<double>(total_unseen);
    double exp_u4[4] = {};
    double exp_r4[4] = {};
    for (int i = 0; i < n_uniq; ++i) {
        i32 sc100[kPlayers];
        compute_post_scores_100(uniq_basic[i], sc100);
        i32 sc_pts[kPlayers];
        for (int p = 0; p < kPlayers; ++p) {
            sc_pts[p] = sc100[p] * 100;
        }
        const GrpEvalResult ev_d = vgrp_.eval_post_kyoku(
            sc_pts,
            iw,
            pre.pre_dealer,
            pre.pre_round,
            dealer_cont,
            next_honba,
            0,
            pf,
            lane_cr
        );
        const double prob = static_cast<double>(uniq_cnt[i]) * inv_tot;
        for (int rel = 0; rel < 4; ++rel) {
            exp_u4[rel] += prob * static_cast<double>(ev_d.util[(hero_idx + rel) & 3]);
        }
        for (int r = 0; r < 4; ++r) {
            exp_r4[r] += prob * static_cast<double>(ev_d.probs[hero_idx][r]);
        }
    }
    for (int rel = 0; rel < 4; ++rel) {
        out_util4[rel] = static_cast<float>(exp_u4[rel]);
    }
    for (int r = 0; r < 4; ++r) {
        out_rank4[r] = static_cast<float>(exp_r4[r]);
    }
    return true;
}

}  // namespace hydra3::tpu_host
