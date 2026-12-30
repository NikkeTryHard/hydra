#include "v72_eval_detail.cuh"

namespace hydra3::v72 {

void write_eval_json(
    const std::string& path,
    const V72EvalConfig& cfg,
    const V72EvalSummary& s,
    const V72SearchR34Config& resolved_scfg,
    const EvalCombatCounts& cc_1v3,
    const EvalCombatCounts& cc_3v1,
    const EvalCombatCounts& cc_all,
    int eff_batch_games,
    bool fused_v72_mirror
) {
    std::ofstream f(path);
    if (!f) {
        throw std::runtime_error("run_v72_paired_eval: failed to open json_out: " + path);
    }
    auto json_escape = [](const std::string& in) -> std::string {
        std::string out;
        out.reserve(in.size());
        for (const char ch : in) {
            if (ch == '\\' || ch == '"') {
                out.push_back('\\');
            }
            out.push_back(ch);
        }
        return out;
    };
    f << std::fixed << std::setprecision(6);
    auto emit_block = [&](const EvalMetricsBlock& b, const EvalAivatFitDiag& diag) {
        f << "{"
          << "\"games\":" << b.games_completed << ",\"quads\":" << b.quads_completed
          << ",\"mean_rank\":" << b.mean_rank << ",\"mean_rank_se\":" << b.mean_rank_se
          << ",\"pt_7d\":" << b.pt_7d << ",\"pt_7d_se\":" << b.pt_7d_se << ",\"pt_9d\":" << b.pt_9d
          << ",\"pt_9d_rel\":" << b.pt_9d_rel << ",\"pt_9d_se\":" << b.pt_9d_se
          << ",\"stable_dan_houou\":" << b.stable_dan_houou
          << ",\"stable_dan_houou_se\":" << b.stable_dan_houou_se
          << ",\"stable_dan_tokujou\":" << b.stable_dan_tokujou
          << ",\"stable_dan_tokujou_se\":" << b.stable_dan_tokujou_se
          << ",\"arena_pl_norm\":" << b.arena_pl_norm
          << ",\"arena_pl_norm_se\":" << b.arena_pl_norm_se
          << ",\"arena_pl_raw\":" << b.arena_pl_raw << ",\"arena_pl_raw_se\":" << b.arena_pl_raw_se
          << ",\"arena_pl_raw_ci95_lo\":" << b.arena_pl_raw_ci95_lo
          << ",\"arena_pl_raw_ci95_hi\":" << b.arena_pl_raw_ci95_hi
          << ",\"arena_pl120_cs95_lo\":" << b.arena_pl120_cs95_lo
          << ",\"arena_pl120_cs95_hi\":" << b.arena_pl120_cs95_hi
          << ",\"arena_pl_raw_p05\":" << b.arena_pl_raw_p05
          << ",\"arena_pl_raw_p95\":" << b.arena_pl_raw_p95
          << ",\"pt_7d_ci95_lo\":" << b.pt_7d_ci95_lo << ",\"pt_7d_ci95_hi\":" << b.pt_7d_ci95_hi
          << ",\"pt_7d_p05\":" << b.pt_7d_p05 << ",\"pt_7d_p95\":" << b.pt_7d_p95
          << ",\"pt_9d_rel_ci95_lo\":" << b.pt_9d_rel_ci95_lo
          << ",\"pt_9d_rel_ci95_hi\":" << b.pt_9d_rel_ci95_hi
          << ",\"mean_rank_ci95_lo\":" << b.mean_rank_ci95_lo
          << ",\"mean_rank_ci95_hi\":" << b.mean_rank_ci95_hi
          << ",\"mean_rank_p05\":" << b.mean_rank_p05 << ",\"mean_rank_p95\":" << b.mean_rank_p95
          << ",\"mean_score\":" << b.mean_score << ",\"rank_rates\":[" << b.rank_rates[0] << ","
          << b.rank_rates[1] << "," << b.rank_rates[2] << "," << b.rank_rates[3] << "]"
          << ",\"aivat_applied\":" << (b.aivat_applied ? "true" : "false")
          << ",\"aivat_k_folds\":" << b.aivat_k_folds
          << ",\"aivat_active_channels\":" << b.aivat_active_channels
          << ",\"aivat_worst_channel\":" << b.aivat_worst_channel
          << ",\"aivat_max_abs_z\":" << b.aivat_max_abs_z
          << ",\"aivat_hotelling_t2\":" << b.aivat_hotelling_t2
          << ",\"aivat_hotelling_p\":" << b.aivat_hotelling_p
          << ",\"aivat_hausman_z\":" << b.aivat_hausman_z
          << ",\"aivat_vr_factor\":" << b.aivat_vr_factor << ",\"aivat_oof_r2\":" << diag.oof_r2
          << ",\"aivat_best_lambda\":" << diag.best_lambda
          << ",\"raw_mean_rank\":" << b.raw_mean_rank
          << ",\"raw_mean_rank_se\":" << b.raw_mean_rank_se << ",\"raw_pt_7d\":" << b.raw_pt_7d
          << ",\"raw_pt_7d_se\":" << b.raw_pt_7d_se
          << ",\"raw_arena_pl_raw\":" << b.raw_arena_pl_raw
          << ",\"raw_arena_pl_raw_se\":" << b.raw_arena_pl_raw_se << "}";
    };
    auto emit_combat_obj = [&](const EvalCombatCounts& c) {
        V72EvalSummary tmp{};
        populate_eval_combat_telemetry(c, tmp);
        f << "{"
          << "\"rate_basis\":\"per_kyoku\""
          << ",\"kyokus\":" << tmp.combat_kyokus << ",\"wins\":" << tmp.combat_wins
          << ",\"tsumos\":" << tmp.combat_tsumos << ",\"dealins\":" << tmp.combat_dealins
          << ",\"riichis\":" << tmp.combat_riichis << ",\"calls\":" << tmp.combat_calls
          << ",\"dama_wins\":" << tmp.combat_dama_wins
          << ",\"oorasu_4th_wins\":" << tmp.combat_oorasu_4th_wins
          << ",\"cert_bottom_wins\":" << tmp.combat_cert_bottom_wins
          << ",\"s1_2nd_count\":" << tmp.combat_s1_2nd_count
          << ",\"s1_2nd_to_4th_count\":" << tmp.combat_s1_2nd_to_4th_count
          << ",\"s4_4th_count\":" << tmp.combat_s4_4th_count
          << ",\"s4_4th_escape_count\":" << tmp.combat_s4_4th_escape_count
          << ",\"win_rate\":" << tmp.win_rate << ",\"tsumo_rate\":" << tmp.tsumo_rate
          << ",\"dealin_rate\":" << tmp.dealin_rate << ",\"riichi_rate\":" << tmp.riichi_rate
          << ",\"riichi_per_kyoku\":" << tmp.riichi_rate << ",\"call_rate\":" << tmp.call_rate
          << ",\"fuuro_per_kyoku\":" << tmp.call_rate << ",\"dama_rate\":" << tmp.dama_rate
          << ",\"avg_win_pts\":" << tmp.avg_win_pts << ",\"avg_dealin_pts\":" << tmp.avg_dealin_pts
          << ",\"cert_bottom_win_share\":" << tmp.cert_bottom_win_share
          << ",\"s1_2nd_to_4th_rate\":" << tmp.s1_2nd_to_4th_rate
          << ",\"s4_4th_escape_rate\":" << tmp.s4_4th_escape_rate << "}";
    };
    const std::string cand_prec_out =
        (cfg.cand_fp32 && cfg.cand_prec == "auto") ? std::string("fp32") : cfg.cand_prec;
    const std::string opp_prec_out =
        (cfg.opp_fp32 && cfg.opp_prec == "auto") ? std::string("fp32") : cfg.opp_prec;
    const bool opp_fp32_out = cfg.opp_fp32 || (cfg.opp_prec == "fp32");
    f << "{\n"
      << "  \"cand_type\": \"" << json_escape(cfg.cand_type) << "\",\n"
      << "  \"cand_arch\": \"" << json_escape(cfg.cand_arch) << "\",\n"
      << "  \"cand_prec\": \"" << json_escape(cand_prec_out) << "\",\n"
      << "  \"cand_temp\": " << cfg.cand_temp << ",\n"
      << "  \"cand_ckpt\": \"" << json_escape(cfg.cand_ckpt) << "\",\n"
      << "  \"opp_type\": \"" << json_escape(cfg.opp_type) << "\",\n"
      << "  \"opp_prec\": \"" << json_escape(opp_prec_out) << "\",\n"
      << "  \"opp_fp32\": " << (opp_fp32_out ? "true" : "false") << ",\n"
      << "  \"opp_temp\": " << cfg.opp_temp << ",\n"
      << "  \"opp_ckpt\": \"" << json_escape(cfg.opp_ckpt) << "\",\n"
      << "  \"continuous_refill\": " << (cfg.continuous_refill ? "true" : "false") << ",\n"
      << "  \"eff_batch_games\": " << eff_batch_games << ",\n"
      << "  \"fused_v72_mirror\": " << (fused_v72_mirror ? "true" : "false") << ",\n"
      << "  \"utility_mode\": \"" << v72_utility_mode_name(cfg.utility_mode) << "\",\n"
      << "  \"seed\": " << cfg.seed << ",\n"
      << "  \"search_rung\": " << cfg.search_rung << ",\n"
      << "  \"search_worlds\": " << resolved_scfg.num_worlds << ",\n"
      << "  \"search_depth\": " << resolved_scfg.rollout_depth << ",\n"
      << "  \"search_tau\": " << resolved_scfg.tau << ",\n"
      << "  \"bidirectional\": " << (s.bidirectional ? "true" : "false") << ",\n"
      << "  \"indep_dir_seeds\": " << (cfg.indep_dir_seeds ? "true" : "false") << ",\n"
      << "  \"use_aivat\": " << (cfg.use_aivat ? "true" : "false") << ",\n"
      << "  \"games_completed\": " << s.games_completed << ",\n"
      << "  \"quads_completed\": " << s.quads_completed << ",\n"
      << "  \"wall_sec\": " << s.wall_sec << ",\n"
      << "  \"games_per_sec\": " << s.games_per_sec << ",\n"
      << "  \"mean_rank\": " << s.mean_rank << ",\n"
      << "  \"mean_rank_se\": " << s.mean_rank_se << ",\n"
      << "  \"mean_pt\": " << s.mean_pt << ",\n"
      << "  \"mean_pt_se\": " << s.mean_pt_se << ",\n"
      << "  \"pt_7d\": " << s.pt_7d << ",\n"
      << "  \"pt_7d_se\": " << s.pt_7d_se << ",\n"
      << "  \"pt_9d\": " << s.pt_9d << ",\n"
      << "  \"pt_9d_rel\": " << s.pt_9d_rel << ",\n"
      << "  \"pt_9d_se\": " << s.pt_9d_se << ",\n"
      << "  \"stable_dan_houou\": " << s.stable_dan_houou << ",\n"
      << "  \"stable_dan_houou_se\": " << s.stable_dan_houou_se << ",\n"
      << "  \"stable_dan_tokujou\": " << s.stable_dan_tokujou << ",\n"
      << "  \"stable_dan_tokujou_se\": " << s.stable_dan_tokujou_se << ",\n"
      << "  \"arena_pl_norm\": " << s.arena_pl_norm << ",\n"
      << "  \"arena_pl_norm_se\": " << s.arena_pl_norm_se << ",\n"
      << "  \"arena_pl_raw\": " << s.arena_pl_raw << ",\n"
      << "  \"arena_pl_raw_se\": " << s.arena_pl_raw_se << ",\n"
      << "  \"arena_pl_raw_ci95_lo\": " << s.arena_pl_raw_ci95_lo << ",\n"
      << "  \"arena_pl_raw_ci95_hi\": " << s.arena_pl_raw_ci95_hi << ",\n"
      << "  \"arena_pl120_cs95_lo\": " << s.arena_pl120_cs95_lo << ",\n"
      << "  \"arena_pl120_cs95_hi\": " << s.arena_pl120_cs95_hi << ",\n"
      << "  \"arena_pl_raw_p05\": " << s.arena_pl_raw_p05 << ",\n"
      << "  \"arena_pl_raw_p95\": " << s.arena_pl_raw_p95 << ",\n"
      << "  \"pt_7d_ci95_lo\": " << s.pt_7d_ci95_lo << ",\n"
      << "  \"pt_7d_ci95_hi\": " << s.pt_7d_ci95_hi << ",\n"
      << "  \"pt_7d_p05\": " << s.pt_7d_p05 << ",\n"
      << "  \"pt_7d_p95\": " << s.pt_7d_p95 << ",\n"
      << "  \"pt_9d_rel_ci95_lo\": " << s.pt_9d_rel_ci95_lo << ",\n"
      << "  \"pt_9d_rel_ci95_hi\": " << s.pt_9d_rel_ci95_hi << ",\n"
      << "  \"mean_rank_ci95_lo\": " << s.mean_rank_ci95_lo << ",\n"
      << "  \"mean_rank_ci95_hi\": " << s.mean_rank_ci95_hi << ",\n"
      << "  \"mean_rank_p05\": " << s.mean_rank_p05 << ",\n"
      << "  \"mean_rank_p95\": " << s.mean_rank_p95 << ",\n"
      << "  \"mean_score\": " << s.mean_score << ",\n"
      << "  \"rank_rates\": [" << s.rank_rates[0] << "," << s.rank_rates[1] << ","
      << s.rank_rates[2] << "," << s.rank_rates[3] << "],\n"
      << "  \"aivat_applied\": " << (s.aivat_applied ? "true" : "false") << ",\n"
      << "  \"aivat_k_folds\": " << s.aivat_k_folds << ",\n"
      << "  \"aivat_active_channels\": " << s.aivat_active_channels << ",\n"
      << "  \"aivat_worst_channel\": " << s.aivat_worst_channel << ",\n"
      << "  \"aivat_max_abs_z\": " << s.aivat_max_abs_z << ",\n"
      << "  \"aivat_hotelling_t2\": " << s.aivat_hotelling_t2 << ",\n"
      << "  \"aivat_hotelling_p\": " << s.aivat_hotelling_p << ",\n"
      << "  \"aivat_hausman_z\": " << s.aivat_hausman_z << ",\n"
      << "  \"aivat_channel_z\": [";
    for (int c = 0; c < mahcu::kAivatChannels; ++c) {
        if (c > 0) {
            f << ",";
        }
        f << s.aivat_channel_z[c];
    }
    f << "],\n"
      << "  \"aivat_vr_factor\": " << s.aivat_vr_factor << ",\n"
      << "  \"aivat_oof_r2\": " << s.aivat_oof_r2 << ",\n"
      << "  \"aivat_best_lambda\": " << s.aivat_best_lambda << ",\n"
      << "  \"combat_kyokus\": " << s.combat_kyokus << ",\n"
      << "  \"combat_wins\": " << s.combat_wins << ",\n"
      << "  \"combat_tsumos\": " << s.combat_tsumos << ",\n"
      << "  \"combat_dealins\": " << s.combat_dealins << ",\n"
      << "  \"combat_riichis\": " << s.combat_riichis << ",\n"
      << "  \"combat_calls\": " << s.combat_calls << ",\n"
      << "  \"combat_dama_wins\": " << s.combat_dama_wins << ",\n"
      << "  \"combat_oorasu_4th_wins\": " << s.combat_oorasu_4th_wins << ",\n"
      << "  \"combat_cert_bottom_wins\": " << s.combat_cert_bottom_wins << ",\n"
      << "  \"combat_s1_2nd_count\": " << s.combat_s1_2nd_count << ",\n"
      << "  \"combat_s1_2nd_to_4th_count\": " << s.combat_s1_2nd_to_4th_count << ",\n"
      << "  \"combat_s4_4th_count\": " << s.combat_s4_4th_count << ",\n"
      << "  \"combat_s4_4th_escape_count\": " << s.combat_s4_4th_escape_count << ",\n"
      << "  \"win_rate\": " << s.win_rate << ",\n"
      << "  \"tsumo_rate\": " << s.tsumo_rate << ",\n"
      << "  \"dealin_rate\": " << s.dealin_rate << ",\n"
      << "  \"riichi_rate\": " << s.riichi_rate << ",\n"
      << "  \"call_rate\": " << s.call_rate << ",\n"
      << "  \"dama_rate\": " << s.dama_rate << ",\n"
      << "  \"avg_win_pts\": " << s.avg_win_pts << ",\n"
      << "  \"avg_dealin_pts\": " << s.avg_dealin_pts << ",\n"
      << "  \"cert_bottom_win_share\": " << s.cert_bottom_win_share << ",\n"
      << "  \"s1_2nd_to_4th_rate\": " << s.s1_2nd_to_4th_rate << ",\n"
      << "  \"s4_4th_escape_rate\": " << s.s4_4th_escape_rate << ",\n"
      << "  \"enable_agari_certified_0ply\": "
      << (cfg.enable_agari_certified_0ply ? "true" : "false") << ",\n"
      << "  \"dual_agari_report\": " << (cfg.dual_agari_report ? "true" : "false") << ",\n"
      << "  \"dual_agari_reported\": " << (s.dual_agari_reported ? "true" : "false") << ",\n"
      << "  \"agari_cert_0ply_aivat_pl120\": " << s.agari_cert_0ply_aivat_pl120 << ",\n"
      << "  \"agari_cert_0ply_delta_pl120\": " << s.agari_cert_0ply_delta_pl120 << ",\n"
      << "  \"agari_cert_0ply_cb_share\": " << s.agari_cert_0ply_cb_share << ",\n"
      << "  \"search_calls\": " << s.search_calls << ",\n"
      << "  \"search_overrides\": " << s.search_overrides << ",\n"
      << "  \"search_override_rate\": " << s.search_override_rate << ",\n"
      << "  \"search_voi_skips\": " << s.search_voi_skips << ",\n"
      << "  \"search_voi_skip_rate\": " << s.search_voi_skip_rate << ",\n"
      << "  \"search_oorasu_calls\": " << s.search_oorasu_calls << ",\n"
      << "  \"search_oorasu_rate\": " << s.search_oorasu_rate << ",\n"
      << "  \"search_stratified_calls\": " << s.search_stratified_calls << ",\n"
      << "  \"search_stratified_rate\": " << s.search_stratified_rate << ",\n"
      << "  \"search_cont_policy_fracs\": [" << s.search_cont_policy_fracs[0] << ","
      << s.search_cont_policy_fracs[1] << "," << s.search_cont_policy_fracs[2] << "],\n"
      << "  \"search_ms_mean\": " << s.search_ms_mean << ",\n"
      << "  \"search_ms_p95\": " << s.search_ms_p95 << ",\n"
      << "  \"search_ms_max\": " << s.search_ms_max << ",\n"
      << "  \"search_confirm_eb_mean\": " << s.search_confirm_eb_mean << ",\n"
      << "  \"search_sparta_z_mean\": " << s.search_sparta_z_mean << ",\n"
      << "  \"raw_mean_rank\": " << s.raw_mean_rank << ",\n"
      << "  \"raw_mean_rank_se\": " << s.raw_mean_rank_se << ",\n"
      << "  \"raw_pt_7d\": " << s.raw_pt_7d << ",\n"
      << "  \"raw_pt_7d_se\": " << s.raw_pt_7d_se << ",\n"
      << "  \"raw_arena_pl_raw\": " << s.raw_arena_pl_raw << ",\n"
      << "  \"raw_arena_pl_raw_se\": " << s.raw_arena_pl_raw_se << ",\n"
      << "  \"dir_1v3\": ";
    emit_block(s.dir_1v3, s.dir_1v3_aivat_diag);
    f << ",\n  \"dir_3v1_opp\": ";
    emit_block(s.dir_3v1_opp, s.dir_3v1_aivat_diag);
    f << ",\n  \"combat\": ";
    emit_combat_obj(cc_1v3);
    if (s.bidirectional) {
        f << ",\n  \"combat_3v1\": ";
        emit_combat_obj(cc_3v1);
        f << ",\n  \"combat_all\": ";
        emit_combat_obj(cc_all);
    }
    auto emit_dbl_vec = [&](const char* key, const std::vector<double>& vec) {
        f << ",\n  \"" << key << "\": [";
        for (Sz i = 0U; i < vec.size(); ++i) {
            if (i > 0U) {
                f << ",";
            }
            f << vec[i];
        }
        f << "]";
    };
    if (!s.quad_pl120_net.empty()) {
        emit_dbl_vec("quad_pl120_net", s.quad_pl120_net);
    }
    if (!s.quad_raw_pl120_net.empty()) {
        emit_dbl_vec("quad_raw_pl120_net", s.quad_raw_pl120_net);
    }
    f << "\n}\n";
    f.flush();
    if (!f) {
        throw std::runtime_error("run_v72_paired_eval: failed to write eval json: " + path);
    }
}

}  // namespace hydra3::v72
