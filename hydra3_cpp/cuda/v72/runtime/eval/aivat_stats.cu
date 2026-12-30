#include "v72_eval_context.cuh"

namespace hydra3::v72 {

void SearchStatsAccum::record(const V72SearchR34Result& sr, std::int32_t prior_act, double s_ms) {
    ++calls;
    if (sr.base.best_mahcu_action != prior_act) {
        ++overrides;
    }
    if (sr.voi_skipped) {
        ++voi_skips;
    }
    if (sr.oorasu_active) {
        ++oorasu_calls;
    }
    if (sr.stratified_used) {
        ++stratified_calls;
    }
    const int cpol = std::clamp(sr.best_continuation_policy, 0, 2);
    ++cont_counts[cpol];
    ms_sum += s_ms;
    ms_max = std::max(ms_max, s_ms);
    confirm_eb_sum += static_cast<double>(sr.confirm_eb_lower);
    sparta_z_sum += static_cast<double>(sr.sparta_z_vs_prior);
    if (ms_samples.size() < 262144U) {
        ms_samples.push_back(s_ms);
    }
}

void SearchStatsAccum::apply_to(V72EvalSummary& sum) {
    if (calls > 0ULL) {
        const double inv_c = 1.0 / static_cast<double>(calls);
        sum.search_calls = calls;
        sum.search_overrides = overrides;
        sum.search_voi_skips = voi_skips;
        sum.search_oorasu_calls = oorasu_calls;
        sum.search_stratified_calls = stratified_calls;
        for (int i = 0; i < 3; ++i) {
            sum.search_cont_policy_counts[i] = cont_counts[i];
            sum.search_cont_policy_fracs[i] = static_cast<double>(cont_counts[i]) * inv_c;
        }
        sum.search_override_rate = static_cast<double>(overrides) * inv_c;
        sum.search_voi_skip_rate = static_cast<double>(voi_skips) * inv_c;
        sum.search_oorasu_rate = static_cast<double>(oorasu_calls) * inv_c;
        sum.search_stratified_rate = static_cast<double>(stratified_calls) * inv_c;
        sum.search_ms_mean = ms_sum * inv_c;
        sum.search_ms_max = ms_max;
        sum.search_confirm_eb_mean = confirm_eb_sum * inv_c;
        sum.search_sparta_z_mean = sparta_z_sum * inv_c;
        if (!ms_samples.empty()) {
            std::ranges::sort(ms_samples);
            const Sz idx95 = std::min(
                ms_samples.size() - 1U,
                static_cast<Sz>(std::ceil(0.95 * static_cast<double>(ms_samples.size())) - 1.0)
            );
            sum.search_ms_p95 = ms_samples[idx95];
        }
    }
}

double eval_rates_to_pl120(const std::array<double, 4>& p) noexcept {
    return 90.0 * p[0] + 50.0 * p[1] - 10.0 * p[2] - 130.0 * p[3];
}

bool EvalRunContext::search_lane_is_cand(int g, bool swap_seats) const noexcept {
    const bool eq = (static_cast<int>(h_meta[static_cast<Sz>(g)].current_player) & 3) == (g & 3);
    return eq != swap_seats;
}

void EvalRunContext::apply_search_overrides(int quads_done, bool swap_seats) {
    if (s_eng == nullptr) {
        return;
    }
    ck(cudaMemcpyAsync(
           h_meta.data(),
           buf.meta,
           static_cast<Sz>(B) * sizeof(mahcu::LaneRolloutMeta),
           cudaMemcpyDeviceToHost,
           stream
       ),
       "eval s meta");
    ck(cudaMemcpyAsync(h_lc.data(), buf.lc, static_cast<Sz>(B), cudaMemcpyDeviceToHost, stream),
       "eval s lc");
    ck(cudaMemcpyAsync(
           h_latched.data(),
           buf.latched_done,
           static_cast<Sz>(B),
           cudaMemcpyDeviceToHost,
           stream
       ),
       "eval s latch");
    ck(cudaMemcpyAsync(
           h_merged_act.data(),
           buf.merged_act,
           static_cast<Sz>(B) * sizeof(std::int32_t),
           cudaMemcpyDeviceToHost,
           stream
       ),
       "eval s act");
    ck(cudaStreamSynchronize(stream), "eval s sync");
    bool any_cand = false;
    for (int g = 0; g < B; ++g) {
        if (h_latched[static_cast<Sz>(g)] == 0U && h_lc[static_cast<Sz>(g)] > 1U &&
            search_lane_is_cand(g, swap_seats)) {
            any_cand = true;
            break;
        }
    }
    if (any_cand) {
        batch->download_states_on_stream(h_states.data(), stream);
        ck(cudaStreamSynchronize(stream), "eval s dl");
        for (int g = 0; g < B; ++g) {
            if (h_latched[static_cast<Sz>(g)] == 0U && h_lc[static_cast<Sz>(g)] > 1U &&
                search_lane_is_cand(g, swap_seats)) {
                V72SearchR34Config scfg = resolved_scfg;
                scfg.rng_seed = cfg.seed ^
                    (static_cast<U64>(quads_done + (swap_seats ? 0x100000 : 0)) *
                     static_cast<U64>(0xBF58476D1CE4E5B9ULL)) ^
                    (rng_tick * static_cast<U64>(0x94D049BB133111EBULL)) ^
                    (static_cast<U64>(g) * static_cast<U64>(0x9E3779B97F4A7C15ULL));
                const auto t_s0 = std::chrono::steady_clock::now();
                const ScopedActiveAgariRuleConfig rc_guard(ecfg.rules);
                const auto sr = s_eng->search_state(
                    *cand_m.v72,
                    s_privq.get(),
                    s_bnet.get(),
                    s_fast.get(),
                    h_states[static_cast<Sz>(g)],
                    scfg,
                    stream
                );
                const double s_ms = std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() - t_s0
                )
                                        .count();
                const std::int32_t prior_act = h_merged_act[static_cast<Sz>(g)];
                h_merged_act[static_cast<Sz>(g)] = sr.base.best_mahcu_action;
                search_acc.record(sr, prior_act, s_ms);
            }
        }
        ck(cudaMemcpyAsync(
               buf.merged_act,
               h_merged_act.data(),
               static_cast<Sz>(B) * sizeof(std::int32_t),
               cudaMemcpyHostToDevice,
               stream
           ),
           "eval s h2d");
    }
}

void copy_block_to_summary(const EvalMetricsBlock& b, V72EvalSummary& s) {
    s.games_completed = b.games_completed;
    s.quads_completed = b.quads_completed;
    s.mean_rank = b.mean_rank;
    s.mean_rank_se = b.mean_rank_se;
    s.mean_pt = b.mean_pt;
    s.mean_pt_se = b.mean_pt_se;
    s.pt_7d = b.pt_7d;
    s.pt_7d_se = b.pt_7d_se;
    s.pt_9d = b.pt_9d;
    s.pt_9d_rel = b.pt_9d_rel;
    s.pt_9d_se = b.pt_9d_se;
    s.stable_dan_houou = b.stable_dan_houou;
    s.stable_dan_houou_se = b.stable_dan_houou_se;
    s.stable_dan_tokujou = b.stable_dan_tokujou;
    s.stable_dan_tokujou_se = b.stable_dan_tokujou_se;
    s.arena_pl_norm = b.arena_pl_norm;
    s.arena_pl_norm_se = b.arena_pl_norm_se;
    s.arena_pl_raw = b.arena_pl_raw;
    s.arena_pl_raw_se = b.arena_pl_raw_se;
    s.mean_score = b.mean_score;
    s.arena_pl_raw_ci95_lo = b.arena_pl_raw_ci95_lo;
    s.arena_pl_raw_ci95_hi = b.arena_pl_raw_ci95_hi;
    s.arena_pl120_cs95_lo = b.arena_pl120_cs95_lo;
    s.arena_pl120_cs95_hi = b.arena_pl120_cs95_hi;
    s.arena_pl_raw_p05 = b.arena_pl_raw_p05;
    s.arena_pl_raw_p95 = b.arena_pl_raw_p95;
    s.pt_7d_ci95_lo = b.pt_7d_ci95_lo;
    s.pt_7d_ci95_hi = b.pt_7d_ci95_hi;
    s.pt_7d_p05 = b.pt_7d_p05;
    s.pt_7d_p95 = b.pt_7d_p95;
    s.pt_9d_rel_ci95_lo = b.pt_9d_rel_ci95_lo;
    s.pt_9d_rel_ci95_hi = b.pt_9d_rel_ci95_hi;
    s.mean_rank_ci95_lo = b.mean_rank_ci95_lo;
    s.mean_rank_ci95_hi = b.mean_rank_ci95_hi;
    s.mean_rank_p05 = b.mean_rank_p05;
    s.mean_rank_p95 = b.mean_rank_p95;
    for (int i = 0; i < 4; ++i) {
        s.rank_rates[i] = b.rank_rates[i];
    }
    s.aivat_applied = b.aivat_applied;
    s.aivat_k_folds = b.aivat_k_folds;
    s.aivat_active_channels = b.aivat_active_channels;
    s.aivat_worst_channel = b.aivat_worst_channel;
    s.aivat_max_abs_z = b.aivat_max_abs_z;
    for (int c = 0; c < mahcu::kAivatChannels; ++c) {
        s.aivat_channel_z[c] = b.aivat_channel_z[c];
    }
    s.aivat_hotelling_t2 = b.aivat_hotelling_t2;
    s.aivat_hotelling_p = b.aivat_hotelling_p;
    s.aivat_hausman_z = b.aivat_hausman_z;
    s.aivat_vr_factor = b.aivat_vr_factor;
    s.raw_mean_rank = b.raw_mean_rank;
    s.raw_mean_rank_se = b.raw_mean_rank_se;
    s.raw_pt_7d = b.raw_pt_7d;
    s.raw_pt_7d_se = b.raw_pt_7d_se;
    s.raw_arena_pl_raw = b.raw_arena_pl_raw;
    s.raw_arena_pl_raw_se = b.raw_arena_pl_raw_se;
}

EvalCombatCounts extract_combat_counts(const unsigned long long* raw) noexcept {
    EvalCombatCounts cc{};
    cc.kyokus = static_cast<std::uint64_t>(raw[kCombatKyokus]);
    cc.wins = static_cast<std::uint64_t>(raw[kCombatWins]);
    cc.tsumos = static_cast<std::uint64_t>(raw[kCombatTsumos]);
    cc.dealins = static_cast<std::uint64_t>(raw[kCombatDealins]);
    cc.riichis = static_cast<std::uint64_t>(raw[kCombatRiichis]);
    cc.calls = static_cast<std::uint64_t>(raw[kCombatCalls]);
    cc.dama_wins = static_cast<std::uint64_t>(raw[kCombatDamaWins]);
    cc.win_pts_sum = static_cast<std::uint64_t>(raw[kCombatWinPtsSum]);
    cc.dealin_pts_sum = static_cast<std::uint64_t>(raw[kCombatDealinPtsSum]);
    cc.oorasu_4th_wins = static_cast<std::uint64_t>(raw[kCombatOorasu4thWins]);
    cc.cert_bottom_wins = static_cast<std::uint64_t>(raw[kCombatCertBottomWins]);
    cc.s1_2nd_count = static_cast<std::uint64_t>(raw[kCombatS1_2nd]);
    cc.s1_2nd_to_4th_count = static_cast<std::uint64_t>(raw[kCombatS1_2ndTo4th]);
    cc.s4_4th_count = static_cast<std::uint64_t>(raw[kCombatS4_4th]);
    cc.s4_4th_escape_count = static_cast<std::uint64_t>(raw[kCombatS4_4thEscape]);
    return cc;
}

EvalCombatCounts sum_combat_counts(const EvalCombatCounts& a, const EvalCombatCounts& b) noexcept {
    EvalCombatCounts out{};
    out.kyokus = a.kyokus + b.kyokus;
    out.wins = a.wins + b.wins;
    out.tsumos = a.tsumos + b.tsumos;
    out.dealins = a.dealins + b.dealins;
    out.riichis = a.riichis + b.riichis;
    out.calls = a.calls + b.calls;
    out.dama_wins = a.dama_wins + b.dama_wins;
    out.win_pts_sum = a.win_pts_sum + b.win_pts_sum;
    out.dealin_pts_sum = a.dealin_pts_sum + b.dealin_pts_sum;
    out.oorasu_4th_wins = a.oorasu_4th_wins + b.oorasu_4th_wins;
    out.cert_bottom_wins = a.cert_bottom_wins + b.cert_bottom_wins;
    out.s1_2nd_count = a.s1_2nd_count + b.s1_2nd_count;
    out.s1_2nd_to_4th_count = a.s1_2nd_to_4th_count + b.s1_2nd_to_4th_count;
    out.s4_4th_count = a.s4_4th_count + b.s4_4th_count;
    out.s4_4th_escape_count = a.s4_4th_escape_count + b.s4_4th_escape_count;
    return out;
}

}  // namespace hydra3::v72
