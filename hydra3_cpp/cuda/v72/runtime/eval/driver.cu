#include "v72_eval_context.cuh"

namespace hydra3::v72 {

V72EvalSummary run_v72_paired_eval(const V72EvalConfig& cfg) {
    EvalRunContext ctx(cfg);

    const auto t_start = std::chrono::steady_clock::now();
    std::vector<QuadEvalRecord> quads_1v3;
    std::vector<QuadEvalRecord> quads_3v1_opp;
    unsigned long long h_combat[2 * kEvalCombatSlots] = {};
    const bool pass1_agari =
        (!cfg.dual_agari_report) && cfg.enable_agari_certified_0ply && (cfg.search_rung == 0);
    ctx.run_eval_pass(pass1_agari, quads_1v3, quads_3v1_opp, h_combat);
    const double sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

    V72EvalSummary sum{};
    sum.bidirectional = cfg.bidirectional;
    const EvalCombatCounts cc_1v3 = extract_combat_counts(h_combat);
    const EvalCombatCounts cc_3v1 = extract_combat_counts(h_combat + kEvalCombatSlots);
    const EvalCombatCounts cc_all = sum_combat_counts(cc_1v3, cc_3v1);
    // Primary combat telemetry is pure 1v3 (matching non-bidirectional semantics and avoiding the
    // 75% 3v1 self-play seat-pooling bias); bidirectional JSON also emits combat_3v1 & combat_all.
    populate_eval_combat_telemetry(cc_1v3, sum);

    if (cfg.bidirectional) {
        std::vector<std::array<double, 4>> adj_net_rates;
        std::vector<std::array<double, 4>> raw_net_rates;
        EvalAivatFitDiag net_diag{};
        const EvalMetricsBlock net = combine_bidirectional_quads_with_diag(
            quads_1v3,
            quads_3v1_opp,
            static_cast<double>(cfg.uma_lambda),
            cfg.use_aivat,
            &sum.dir_1v3,
            &sum.dir_3v1_opp,
            &adj_net_rates,
            &raw_net_rates,
            cfg.indep_dir_seeds,
            &net_diag,
            &sum.dir_1v3_aivat_diag,
            &sum.dir_3v1_aivat_diag
        );
        copy_block_to_summary(net, sum);
        sum.aivat_oof_r2 = net_diag.oof_r2;
        sum.aivat_best_lambda = net_diag.best_lambda;
        sum.quad_pl120_net.reserve(adj_net_rates.size());
        for (const auto& p : adj_net_rates) {
            sum.quad_pl120_net.push_back(eval_rates_to_pl120(p));
        }
        sum.quad_raw_pl120_net.reserve(raw_net_rates.size());
        for (const auto& p : raw_net_rates) {
            sum.quad_raw_pl120_net.push_back(eval_rates_to_pl120(p));
        }
    } else {
        std::vector<std::array<double, 4>> adj_1v3_rates;
        const EvalMetricsBlock s1 = summarize_eval_quads_with_diag(
            quads_1v3,
            static_cast<double>(cfg.uma_lambda),
            cfg.use_aivat,
            &adj_1v3_rates,
            &sum.dir_1v3_aivat_diag
        );
        sum.dir_1v3 = s1;
        copy_block_to_summary(s1, sum);
        sum.aivat_oof_r2 = sum.dir_1v3_aivat_diag.oof_r2;
        sum.aivat_best_lambda = sum.dir_1v3_aivat_diag.best_lambda;
        sum.quad_pl120_net.reserve(adj_1v3_rates.size());
        for (const auto& p : adj_1v3_rates) {
            sum.quad_pl120_net.push_back(eval_rates_to_pl120(p));
        }
        sum.quad_raw_pl120_net.reserve(quads_1v3.size());
        for (const auto& q : quads_1v3) {
            sum.quad_raw_pl120_net.push_back(
                90.0 * q.p[0] + 50.0 * q.p[1] - 10.0 * q.p[2] - 130.0 * q.p[3]
            );
        }
    }
    sum.wall_sec = sec;
    sum.games_per_sec = (sec > 1.0e-9) ? (static_cast<double>(sum.games_completed) / sec) : 0.0;
    if (cfg.dual_agari_report && cfg.search_rung == 0) {
        std::vector<QuadEvalRecord> cert_1v3;
        std::vector<QuadEvalRecord> cert_3v1;
        unsigned long long h_combat_cert[2 * kEvalCombatSlots] = {};
        ctx.run_eval_pass(true, cert_1v3, cert_3v1, h_combat_cert);
        const EvalMetricsBlock cert_block = cfg.bidirectional
            ? combine_bidirectional_quads_with_diag(
                  cert_1v3,
                  cert_3v1,
                  static_cast<double>(cfg.uma_lambda),
                  cfg.use_aivat,
                  nullptr,
                  nullptr,
                  nullptr,
                  nullptr,
                  cfg.indep_dir_seeds
              )
            : summarize_eval_quads_with_diag(
                  cert_1v3,
                  static_cast<double>(cfg.uma_lambda),
                  cfg.use_aivat
              );
        const EvalCombatCounts cc_1v3_cert = extract_combat_counts(h_combat_cert);
        const double raw_pl120 = 120.0 * sum.arena_pl_raw;
        const double cert_pl120 = 120.0 * cert_block.arena_pl_raw;
        sum.dual_agari_reported = true;
        sum.agari_cert_0ply_aivat_pl120 = cert_pl120;
        sum.agari_cert_0ply_delta_pl120 = cert_pl120 - raw_pl120;
        sum.agari_cert_0ply_cb_share = (cc_1v3_cert.oorasu_4th_wins > 0ULL)
            ? (static_cast<double>(cc_1v3_cert.cert_bottom_wins) /
               static_cast<double>(cc_1v3_cert.oorasu_4th_wins))
            : 0.0;
    }
    ctx.search_acc.apply_to(sum);
    if (!cfg.json_out.empty()) {
        write_eval_json(
            cfg.json_out,
            cfg,
            sum,
            ctx.resolved_scfg,
            cc_1v3,
            cc_3v1,
            cc_all,
            ctx.eff_batch_games,
            ctx.fused_v72_mirror
        );
    }
    return sum;
}

}  // namespace hydra3::v72
