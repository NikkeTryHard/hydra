#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <ranges>
#include <utility>
#include <vector>

#include "mahcu/action.hpp"
#include "v71_rung1_search_internal.hpp"

namespace hydra3::v71 {

namespace rung1_detail {

V71KyokuState kyoku_state_from_lane_meta(const mahcu::LaneRolloutMeta& m) noexcept {
    V71KyokuState ks{};
    ks.grand_kyoku = static_cast<std::uint8_t>(std::clamp<int>(m.round, 0, 15));
    ks.honba = static_cast<std::uint8_t>(std::clamp<int>(m.honba, 0, 255));
    ks.kyotaku = static_cast<std::uint8_t>(std::clamp<int>(m.kyotaku, 0, 255));
    for (int p = 0; p < 4; ++p) {
        const auto up = static_cast<std::size_t>(p);
        ks.scores[up] = static_cast<std::int32_t>(m.scores[p]) * 100;
        ks.init_wind[up] = static_cast<std::uint8_t>(std::clamp<int>(m.init_wind[p], 0, 3));
    }
    return ks;
}

V71KyokuState kyoku_state_from_mahcu(const mahcu::State& st) noexcept {
    V71KyokuState ks{};
    ks.grand_kyoku = static_cast<std::uint8_t>(std::clamp<int>(st.round.round, 0, 15));
    ks.honba = static_cast<std::uint8_t>(std::clamp<int>(st.round.honba, 0, 255));
    ks.kyotaku = static_cast<std::uint8_t>(std::clamp<int>(st.round.kyotaku, 0, 255));
    for (int p = 0; p < 4; ++p) {
        const auto up = static_cast<std::size_t>(p);
        ks.scores[up] = static_cast<std::int32_t>(st.round.score[p]) * 100;
        ks.init_wind[up] = static_cast<std::uint8_t>(std::clamp<int>(st.round.init_wind[p], 0, 3));
    }
    return ks;
}

V71KyokuState kyoku_start_state_from_mahcu(const mahcu::State& root) noexcept {
    V71KyokuState ks = kyoku_state_from_mahcu(root);
    int rii_this_kyoku = 0;
    for (int p = 0; p < 4; ++p) {
        if (root.players.riichi[p] != 0) {
            ks.scores[static_cast<std::size_t>(p)] += 1000;
            ++rii_this_kyoku;
        }
    }
    ks.kyotaku =
        static_cast<std::uint8_t>(std::max(0, static_cast<int>(ks.kyotaku) - rii_this_kyoku));
    return ks;
}

std::array<float, 4> residual_softmax4(
    const float* delta_z,
    const std::array<float, 4>& q_k
) noexcept {
    std::array<float, 4> z{};
    const float q_sum = q_k[0] + q_k[1] + q_k[2] + q_k[3];
    const bool use_res = std::isfinite(q_sum) && (q_sum > 0.5F);
    for (int r = 0; r < 4; ++r) {
        const auto ur = static_cast<std::size_t>(r);
        float zr = std::isfinite(delta_z[ur]) ? delta_z[ur] : 0.0F;
        if (use_res) {
            zr += std::log(std::max(q_k[ur], 0.0F) + 1.0e-5F);
        }
        z[ur] = zr;
    }
    const float mz = std::max({z[0], z[1], z[2], z[3]});
    std::array<float, 4> p{};
    float sum = 0.0F;
    for (int r = 0; r < 4; ++r) {
        const auto ur = static_cast<std::size_t>(r);
        p[ur] = std::exp(z[ur] - mz);
        sum += p[ur];
    }
    const float inv = (sum > 0.0F) ? (1.0F / sum) : 0.25F;
    for (float& v : p) {
        v *= inv;
    }
    return p;
}

V71OorasuDecisionMeta convert_oorasu_meta(const mahcu::MahcuOorasuMeta& src) noexcept {
    V71OorasuDecisionMeta dst{};
    dst.valid = src.valid;
    dst.is_all_last = src.is_all_last;
    dst.seat = src.seat;
    dst.dealer = src.dealer;
    dst.round_num = src.round_num;
    dst.kyotaku = src.kyotaku;
    dst.honba = src.honba;
    dst.live_wall = src.live_wall;
    dst.riichi_accepted = src.riichi_accepted;
    dst.can_ron = src.can_ron;
    dst.can_tsumo = src.can_tsumo;
    dst.ron_target_seat = src.ron_target_seat;
    for (int p = 0; p < 4; ++p) {
        dst.init_wind4[static_cast<std::size_t>(p)] = src.init_wind4[p];
        dst.scores4[static_cast<std::size_t>(p)] = src.scores4[p];
    }
    dst.ron_pts = src.ron_pts;
    dst.ron_pts_ura1 = src.ron_pts_ura1;
    dst.tsumo_basic_pts = src.tsumo_basic_pts;
    dst.tsumo_basic_ura1 = src.tsumo_basic_ura1;
    dst.win_han = src.win_han;
    dst.win_fu = src.win_fu;
    dst.win_yakuman = src.win_yakuman;
    return dst;
}

std::vector<float> log_softmax_vec(const std::vector<float>& z) {
    std::vector<float> out(z.size(), 0.0F);
    if (z.empty()) {
        return out;
    }
    float mz = -std::numeric_limits<float>::infinity();
    for (float v : z) {
        if (std::isfinite(v)) {
            mz = std::max(mz, v);
        }
    }
    double sum = 0.0;
    for (float v : z) {
        if (std::isfinite(v)) {
            sum += std::exp(static_cast<double>(v - mz));
        }
    }
    const auto lse = mz + static_cast<float>(std::log(std::max(sum, 1.0e-30)));
    for (std::size_t i = 0U; i < z.size(); ++i) {
        out[i] = std::isfinite(z[i]) ? (z[i] - lse) : -1.0e9F;
    }
    return out;
}

}  // namespace rung1_detail

namespace {

using rung1_detail::compute_paired_stats;
using rung1_detail::cp_async;
using rung1_detail::kyoku_start_state_from_mahcu;
using rung1_detail::RootEvalOut;

struct TurnGateFlags {
    int live_wall = 0;
    bool opp_likely_tenpai = false;
    bool want_vrpo = false;
    bool want_rollout = false;
    bool want_oorasu_disc = false;
    bool voi_skip = false;
};

[[nodiscard]] TurnGateFlags compute_turn_gate_flags(
    const mahcu::State& root,
    int hero,
    bool is_all_last,
    const RootEvalOut& re,
    bool has_vrpo_q,
    bool has_priv,
    const V71Rung1SearchConfig& cfg
) noexcept {
    TurnGateFlags g{};
    bool any_opp_riichi = false;
    for (int p = 0; p < 4; ++p) {
        if (p != hero && root.players.riichi[p] != 0) {
            any_opp_riichi = true;
        }
    }
    float max_b2a_prob = 0.0F;
    if (re.has_beliefs) {
        for (float z : re.b2a) {
            if (std::isfinite(z)) {
                const float p = (z >= 0.0F) ? (1.0F / (1.0F + std::exp(-z)))
                                            : (std::exp(z) / (1.0F + std::exp(z)));
                max_b2a_prob = std::max(max_b2a_prob, p);
            }
        }
    }
    g.live_wall = std::clamp<int>(
        root.round.next_deck_ix - static_cast<int>(root.round.last_deck_ix) + 1,
        0,
        70
    );
    const bool is_late_endgame =
        (cfg.exact_endgame_wall > 0 && g.live_wall <= cfg.exact_endgame_wall);
    g.opp_likely_tenpai = any_opp_riichi || (max_b2a_prob >= cfg.b2a_tactical_thresh);
    const bool tactical = is_all_last || is_late_endgame || g.opp_likely_tenpai || re.can_win ||
        re.has_call_or_riichi;
    const bool riichi_gate_ok =
        !cfg.riichi_only || any_opp_riichi || is_all_last || is_late_endgame;
    g.want_vrpo = has_vrpo_q && has_priv && (!cfg.tactical_only || tactical) && riichi_gate_ok;
    g.want_rollout = cfg.enable_1orbit_rollout && cfg.max_candidates >= 2 && has_priv &&
        (!cfg.tactical_only || tactical) && riichi_gate_ok;
    g.want_oorasu_disc = is_all_last && cfg.enable_oorasu_sashikomi && !re.can_win;
    const float eff_voi_thresh = (cfg.voi_z_thresh <= 0.0F)
        ? 0.0F
        : (tactical ? std::max(cfg.voi_z_thresh, cfg.voi_tactical_z_thresh) : cfg.voi_z_thresh);
    g.voi_skip = (!g.want_rollout && !g.want_vrpo && !g.want_oorasu_disc) ||
        (eff_voi_thresh > 0.0F && (re.top1_z - re.top2_z) > eff_voi_thresh);
    return g;
}

std::vector<int> build_rollout_shortlist(
    const RootEvalOut& re,
    const std::vector<float>& shortlist_logits,
    const std::vector<std::uint8_t>& cand_t37,
    const mahcu::DealInTable34& h_dealin,
    bool opp_likely_tenpai,
    bool include_safest_discard,
    int cap_m,
    float logit_gap = 0.0F
) {
    const auto lc_sz = static_cast<std::size_t>(re.lc);
    const int m_use = std::min(re.lc, std::max(2, cap_m));
    std::vector<int> order(lc_sz);
    std::ranges::iota(order, 0);
    std::ranges::sort(order, [&](int a, int b) {
        return shortlist_logits[static_cast<std::size_t>(a)] >
            shortlist_logits[static_cast<std::size_t>(b)];
    });
    std::vector<int> cands(order.begin(), order.begin() + m_use);
    if (cands.empty()) {
        return {re.top1};
    }
    auto it_top1 = std::ranges::find(cands, re.top1);
    if (it_top1 == cands.end()) {
        cands.back() = re.top1;
        it_top1 = cands.end() - 1;
    }
    std::iter_swap(cands.begin(), it_top1);
    int safest_k = -1;
    if (include_safest_discard && m_use >= 3 && opp_likely_tenpai) {
        float safest_p = 2.0F;
        for (int k = 0; k < re.lc; ++k) {
            const std::uint8_t t37 = cand_t37[static_cast<std::size_t>(k)];
            if (t37 < 37U) {
                const float pdi = h_dealin.deal_in_prob[mahcu::to_tile_type(static_cast<int>(t37))];
                if (pdi < safest_p) {
                    safest_p = pdi;
                    safest_k = k;
                }
            }
        }
        if (safest_k >= 0 && std::ranges::find(cands, safest_k) == cands.end()) {
            cands.back() = safest_k;
        }
    }
    if (logit_gap > 0.0F && cands.size() > 2U) {
        const float z0 = shortlist_logits[static_cast<std::size_t>(cands[0])];
        std::vector<int> pruned;
        pruned.reserve(cands.size());
        for (std::size_t i = 0U; i < cands.size(); ++i) {
            const int ck = cands[i];
            if (i < 2U || ck == safest_k ||
                (z0 - shortlist_logits[static_cast<std::size_t>(ck)]) <= logit_gap) {
                pruned.push_back(ck);
            }
        }
        cands = std::move(pruned);
    }
    return cands;
}

}  // namespace

std::vector<int> V71Rung1SearchRunner::Impl::run_stage1_halving(
    const mahcu::State& root,
    int hero,
    const RootEvalOut& re,
    const std::vector<float>& magnet_logp,
    const std::vector<int>& s1_cands,
    int init_k,
    int live_wall,
    std::uint64_t turn_seed,
    const V71Rung1SearchConfig& cfg,
    V71Rung1SearchStats& stats
) {
    const bool s1_multi = cfg.stage1_multi_opp && (effective_opp_groups(cfg) > 1);
    const int s1_groups = s1_multi ? effective_opp_groups(cfg) : 1;
    const std::vector<float> s1_w = compute_sir_riichi_weights(root, hero, init_k, cfg, stats);
    const std::vector<float> s1_util = run_1orbit_priv_rollout(
        root,
        hero,
        re,
        s1_cands,
        init_k,
        live_wall,
        turn_seed,
        /*hero_turns_override=*/0,
        cfg.stage1_max_plies,
        s1_multi,
        /*hero_plan=*/0,
        cfg
    );
    const auto s1_ps = compute_paired_stats(
        re.raw_logits,
        magnet_logp,
        cfg.magnet_alpha,
        s1_cands,
        s1_util,
        init_k,
        s1_w,
        s1_groups,
        init_k,
        /*crn_groups=*/1,
        s1_multi ? cfg.risk_beta : 0.0F,
        cfg.tau_search
    );
    const float tau = std::max(cfg.tau_search, 1.0e-3F);
    std::vector<int> ch_idx;
    for (int a = 1; std::cmp_less(a, s1_cands.size()); ++a) {
        const auto ua = static_cast<std::size_t>(a);
        const float ucb_z = s1_ps.z_god[ua] + cfg.stage1_ucb_z * s1_ps.dq_se[ua] / tau;
        const float ucb_dq = s1_ps.dq_mean[ua] + cfg.stage1_ucb_z * s1_ps.dq_se[ua];
        if (ucb_z > s1_ps.z_god[0] && ucb_dq > cfg.sparta_margin_pt) {
            ch_idx.push_back(a);
        }
    }
    if (ch_idx.empty()) {
        return {};
    }
    std::ranges::sort(ch_idx, [&](int a, int b) {
        return s1_ps.z_god[static_cast<std::size_t>(a)] > s1_ps.z_god[static_cast<std::size_t>(b)];
    });
    std::vector<int> out;
    out.push_back(s1_cands[0]);
    const int keep_ch = std::min<int>(static_cast<int>(ch_idx.size()), std::max(1, max_m - 1));
    for (int i = 0; i < keep_ch; ++i) {
        out.push_back(s1_cands[static_cast<std::size_t>(ch_idx[static_cast<std::size_t>(i)])]);
    }
    return out;
}

int V71Rung1SearchRunner::Impl::select_with_root(
    const mahcu::State& root,
    int hero,
    bool is_all_last,
    const RootEvalOut& re,
    std::uint64_t turn_seed,
    mahcu::DealInTable34* dealin_out,
    std::uint32_t ponder_slot,
    std::chrono::steady_clock::time_point t_start,
    const V71Rung1SearchConfig& cfg,
    V71Rung1SearchStats& stats
) {
    using Clock = std::chrono::steady_clock;
    if (re.lc <= 0) {
        return mahcu::kActionPass;
    }
    auto finish_return = [&](int chosen_k) noexcept -> int {
        stats.total_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
        return re.cand_act[static_cast<std::size_t>(std::clamp(chosen_k, 0, re.lc - 1))];
    };
    if (re.lc <= 1) {
        ++stats.voi_early_exits;
        return finish_return(0);
    }
    if (is_all_last && re.can_win && re.ometa.valid != 0U && re.ometa.is_all_last != 0U) {
        std::vector<float> ol = re.raw_logits;
        const std::array<V71OorasuDecisionMeta, 1> m_arr{re.ometa};
        const std::array<std::uint32_t, 1> off_arr{0U};
        const std::array<std::uint8_t, 1> lc_arr{static_cast<std::uint8_t>(re.lc)};
        if (oorasu.apply_host_logits(
                m_arr,
                off_arr,
                lc_arr,
                re.cand_kind,
                /*is_action_kind=*/true,
                static_cast<std::size_t>(re.lc),
                ol.data(),
                stream
            ) > 0U) {
            ++stats.oorasu_win_turns;
            const auto best_it = std::ranges::max_element(ol);
            return finish_return(static_cast<int>(best_it - ol.begin()));
        }
    }

    const TurnGateFlags gate =
        compute_turn_gate_flags(root, hero, is_all_last, re, has_vrpo_q, priv != nullptr, cfg);
    if (gate.voi_skip) {
        ++stats.voi_early_exits;
        return finish_return(re.top1);
    }

    const bool use_sh = gate.want_rollout && !gate.want_vrpo && cfg.stage1_worlds > 0 &&
        cfg.stage1_worlds < max_k && re.lc >= 2;
    const int init_k = use_sh ? std::clamp(cfg.stage1_worlds, 2, max_k) : max_k;
    bool r0_ponder_preloaded = false;
    mahcu::DealInTable34 h_dealin{};
    if (!use_sh && try_load_pondered_worlds(ponder_slot, root, hero, turn_seed, stats)) {
        r0_ponder_preloaded = true;
        worlds_batch.compute_analytical_dealin_table_async(hero, max_k, d_dealin, stream);
        cp_async(&h_dealin, d_dealin, sizeof(h_dealin), cudaMemcpyDeviceToHost, stream);
        cuda_check(cudaStreamSynchronize(stream), "r1 ponder dealin sync");
    } else {
        h_dealin = sample_inject_and_dealin(root, hero, re, turn_seed, init_k, stats);
    }
    if (dealin_out != nullptr) {
        *dealin_out = h_dealin;
    }

    std::vector<std::uint8_t> cand_t37(static_cast<std::size_t>(re.lc), 255U);
    for (int k = 0; k < re.lc; ++k) {
        cand_t37[static_cast<std::size_t>(k)] =
            v71_action_to_discard_tile37(re.cand_act[static_cast<std::size_t>(k)], root);
    }
    std::vector<float> shortlist_logits = re.raw_logits;
    bool oorasu_sashikomi_applied = false;
    int sashikomi_top1 = re.top1;
    if (gate.want_oorasu_disc && re.ometa.valid != 0U && re.ometa.is_all_last != 0U &&
        oorasu
            .apply_host_discard_sashikomi_logits(re.ometa, cand_t37, h_dealin, shortlist_logits)) {
        ++stats.oorasu_sashikomi_turns;
        oorasu_sashikomi_applied = true;
        sashikomi_top1 =
            static_cast<int>(std::ranges::max_element(shortlist_logits) - shortlist_logits.begin());
    }
    if (!gate.want_rollout && !gate.want_vrpo) {
        const auto best_it = std::ranges::max_element(shortlist_logits);
        return finish_return(static_cast<int>(best_it - shortlist_logits.begin()));
    }

    const auto t_ro0 = Clock::now();
    ++stats.rollout_turns;
    if (gate.want_vrpo) {
        const std::array<float, 4> qk_start = (!cfg.grp_path.empty() || is_all_last)
            ? oorasu.lookup_p4(kyoku_start_state_from_mahcu(root), hero)
            : std::array<float, 4>{0.25F, 0.25F, 0.25F, 0.25F};
        eval_vrpo_q_all_worlds(re, qk_start, cfg.ppo_lambda);
        if (!gate.want_rollout) {
            const int pick = select_vrpo_only_action(root, hero, re, cfg, stats);
            stats.rollout_ms +=
                std::chrono::duration<double, std::milli>(Clock::now() - t_ro0).count();
            return finish_return(pick);
        }
        add_vrpo_shortlist_boost(re, cfg.tau_search, shortlist_logits);
    }

    auto build_cands = [&](int cap_m, float gap) {
        return build_rollout_shortlist(
            re,
            shortlist_logits,
            cand_t37,
            h_dealin,
            gate.opp_likely_tenpai,
            cfg.include_safest_discard,
            cap_m,
            gap
        );
    };
    const std::vector<float> magnet_logp = (cfg.magnet_alpha > 0.0F && magnet_model)
        ? eval_magnet_root_logp(re.lc)
        : std::vector<float>{};

    std::vector<int> top_cands;
    if (use_sh) {
        // Score Stage-1 halving with Sashikomi-tilted shortlist_logits on All-Last, and disable
        // early-exit to un-tilted re.top1 whenever Sashikomi prefers another candidate.
        RootEvalOut re_s1{};
        const RootEvalOut* s1_re = &re;
        if (oorasu_sashikomi_applied) {
            re_s1 = re;
            // `build_cands` captures `shortlist_logits` by ref below, so copy without moving.
            re_s1.raw_logits.assign(shortlist_logits.begin(), shortlist_logits.end());
            s1_re = &re_s1;
        }
        top_cands = run_stage1_halving(
            root,
            hero,
            *s1_re,
            magnet_logp,
            build_cands(cfg.stage1_candidates, cfg.stage1_logit_gap),
            init_k,
            gate.live_wall,
            turn_seed,
            cfg,
            stats
        );
        if (top_cands.empty()) {
            if (oorasu_sashikomi_applied && sashikomi_top1 != re.top1) {
                top_cands = build_cands(max_m, 0.0F);
            } else {
                ++stats.sh_early_exits;
                stats.rollout_ms +=
                    std::chrono::duration<double, std::milli>(Clock::now() - t_ro0).count();
                return finish_return(re.top1);
            }
        } else if (
            oorasu_sashikomi_applied && sashikomi_top1 != re.top1 &&
            std::ranges::find(top_cands, sashikomi_top1) == top_cands.end()
        ) {
            if (std::cmp_less(top_cands.size(), max_m)) {
                top_cands.push_back(sashikomi_top1);
            } else if (top_cands.size() >= 2U) {
                top_cands.back() = sashikomi_top1;
            }
        }
        if (try_load_pondered_worlds(
                ponder_slot,
                root,
                hero,
                turn_seed ^ 0x9E3779B97F4A7C15ULL,
                stats
            )) {
            r0_ponder_preloaded = true;
        } else if (!cfg.crn_opp_groups || effective_opp_groups(cfg) <= 1) {
            static_cast<void>(sample_inject_and_dealin(
                root,
                hero,
                re,
                turn_seed ^ 0x9E3779B97F4A7C15ULL,
                max_k,
                stats
            ));
        }
    } else {
        top_cands = build_cands(max_m, 0.0F);
    }
    const int picked = run_stage2_anytime(
        root,
        hero,
        re,
        magnet_logp,
        top_cands,
        gate.live_wall,
        turn_seed ^ 0x9E3779B97F4A7C15ULL,
        gate.want_vrpo,
        r0_ponder_preloaded,
        t_start,
        cfg,
        stats
    );
    stats.rollout_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_ro0).count();
    return finish_return(picked);
}

V71Rung1SearchRunner::V71Rung1SearchRunner(
    const mahcu::Tables& tables,
    const V71PolicyParams& actor,
    const V71PolicyParams* priv_critic,
    V71Rung1SearchConfig cfg,
    cudaStream_t stream
)
    : cfg_(std::move(cfg)),
      impl_(std::make_unique<Impl>(tables, actor, priv_critic, cfg_, stream)) {}

V71Rung1SearchRunner::~V71Rung1SearchRunner() = default;

int V71Rung1SearchRunner::select_action(
    const mahcu::State& root,
    std::uint64_t turn_seed,
    mahcu::DealInTable34* dealin_out,
    std::uint32_t ponder_slot
) {
    const auto t_start = std::chrono::steady_clock::now();
    ++stats_.total_turns;
    const int hero = static_cast<int>(root.current_player) & 3;
    const bool is_all_last = (root.round.round >= root.round.round_limit);
    const RootEvalOut re = impl_->eval_root_with_beliefs(root, hero, is_all_last);
    return impl_->select_with_root(
        root,
        hero,
        is_all_last,
        re,
        turn_seed,
        dealin_out,
        ponder_slot,
        t_start,
        cfg_,
        stats_
    );
}

int V71Rung1SearchRunner::select_action_precomputed(
    const mahcu::State& root,
    const V71PrecomputedRoot& pre,
    std::uint64_t turn_seed,
    mahcu::DealInTable34* dealin_out,
    std::uint32_t ponder_slot
) {
    const auto t_start = std::chrono::steady_clock::now();
    ++stats_.total_turns;
    const int hero = static_cast<int>(root.current_player) & 3;
    const bool is_all_last = (root.round.round >= root.round.round_limit);
    // Hydrate root_gv.dst_tok_f32 whenever either magnet scoring OR VRPO Q-head evaluation needs
    // encoded root tokens (eval_vrpo_q_all_worlds copies root_gv.dst_tok_f32 into d_priv_tok_f32).
    const bool need_magnet = (cfg_.magnet_alpha > 0.0F && impl_->magnet_model != nullptr);
    const bool need_root_tok = need_magnet || (impl_->has_vrpo_q && impl_->priv != nullptr);
    const RootEvalOut re =
        impl_->hydrate_precomputed_root(root, hero, is_all_last, need_root_tok, pre);
    return impl_->select_with_root(
        root,
        hero,
        is_all_last,
        re,
        turn_seed,
        dealin_out,
        ponder_slot,
        t_start,
        cfg_,
        stats_
    );
}

int V71Rung1SearchRunner::ponder_step(
    std::uint32_t slot,
    const mahcu::State& pub_state,
    int mcmc_steps,
    std::uint64_t seed
) {
    return impl_->run_ponder_step(slot, pub_state, mcmc_steps, seed, cfg_, stats_);
}

void V71Rung1SearchRunner::clear_ponder_slot(std::uint32_t slot) noexcept {
    impl_->ponder_slots.erase(slot);
}

}  // namespace hydra3::v71
