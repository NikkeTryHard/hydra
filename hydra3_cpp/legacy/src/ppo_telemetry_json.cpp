#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <print>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <type_traits>
#include <utility>

#include "cli_common.hpp"
#include "hydra3/build_info.hpp"

namespace hydra3::cli {

namespace {

// Format indices for Jw::w<M>: -1=auto, 0=.0f, 1=.2f, 2=.4f, 3=.6f, 4=.6g, 5=.8g, 6=.5f.
constexpr std::array<std::string_view, 7>
    kFmts{"{:.0f}", "{:.2f}", "{:.4f}", "{:.6f}", "{:.6g}", "{:.8g}", "{:.5f}"};

struct Jw {
    std::string s;
    std::string_view pfx;

    explicit Jw(std::string_view head, std::size_t cap = 1536U) : s(head) {
        s.reserve(cap);
    }

    void key(std::string_view k) {
        std::format_to(std::back_inserter(s), ",\"{}{}\":", pfx, k);
    }

    template <int M, typename T>
    void val(const T& v) {
        if constexpr (M < 0 && std::is_same_v<T, bool>) {
            s.append(v ? "true" : "false");
        } else if constexpr (M < 0 && std::is_same_v<T, std::filesystem::path>) {
            s.append(json_escape(v.string()));
        } else if constexpr (M < 0 && std::is_convertible_v<T, std::string_view>) {
            s.append(json_escape(std::string_view(v)));
        } else if constexpr (M < 0) {
            std::format_to(std::back_inserter(s), "{}", v);
        } else {
            const auto d = static_cast<double>(v);
            const auto fmt = kFmts[static_cast<std::size_t>(M)];
            std::vformat_to(std::back_inserter(s), fmt, std::make_format_args(d));
        }
    }

    template <int M = -1, typename... Args>
    void w(const Args&... args) {
        static_assert((sizeof...(Args) % 2U) == 0U);
        const auto tup = std::tie(args...);
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            ((key(std::get<2U * I>(tup)), val<M>(std::get<2U * I + 1U>(tup))), ...);
        }(std::make_index_sequence<sizeof...(Args) / 2U>{});
    }

    template <int M = -1, typename... Args>
    void p(std::string_view pf, const Args&... args) {
        pfx = pf;
        w<M>(args...);
        pfx = "";
    }

    template <int Prec, typename T>
    void arr(std::string_view k, std::span<const T> xs) {
        key(k);
        s.push_back('[');
        for (std::size_t i = 0U; i < xs.size(); ++i) {
            if (i > 0U) {
                s.push_back(',');
            }
            val<Prec>(xs[i]);
        }
        s.push_back(']');
    }

    void ci(std::string_view k, bool has, double lo, double hi) {
        key(k);
        s.append(has ? std::format("[{:.6f},{:.6f}]", lo, hi) : "null");
    }

    void flush() {
        s.push_back('}');
        std::println("{}", s);
        (void)std::fflush(stdout);
    }
};

void append_diag_json(Jw& j, const hydra3::kernels::PpoRolloutDiagStats& d) {
    j.s.append(std::format(R"(,"diag":{{"actor_dec":{})", d.actor_dec));
    j.w<2>("mean_legal_actions", d.mean_legal_actions);
    j.w<2>("mean_rounds_per_game", d.mean_rounds_per_game);
    j.w<3>("pred_u_mean", d.pred_u_mean, "pred_u_std", d.pred_u_std, "real_u_mean", d.real_u_mean);
    j.w<3>("real_u_std", d.real_u_std, "critic_bias", d.critic_bias, "critic_mse", d.critic_mse);
    j.w<3>("call_take_rate", d.call_take_rate, "riichi_take_rate", d.riichi_take_rate);
    j.w<3>("kan_take_rate", d.kan_take_rate, "disc_entropy", d.disc_entropy);
    j.w<3>("call_entropy", d.call_entropy, "riichi_entropy", d.riichi_entropy);
    j.w<3>("disc_anchor_kl", d.disc_anchor_kl, "call_anchor_kl", d.call_anchor_kl);
    j.w<3>("riichi_anchor_kl", d.riichi_anchor_kl, "disc_anchor_kl_abs", d.disc_anchor_kl_abs);
    j.w<3>("call_anchor_kl_abs", d.call_anchor_kl_abs);
    j.w<3>("riichi_anchor_kl_abs", d.riichi_anchor_kl_abs, "sp_riichi_rate", d.sp_riichi_rate);
    j.w("call_opps", d.call_opps, "riichi_opps", d.riichi_opps, "kan_opps", d.kan_opps);
    j.w("opp_riichi_dec", d.opp_riichi_dec);
    j.pfx = "sp_";
    j.w<1>("dec_per_game", d.sp_dec_per_game, "score_std", d.sp_score_std);
    j.w<1>("first_score_mean", d.sp_first_score_mean, "fourth_score_mean", d.sp_fourth_score_mean);
    j.w<3>("draw_rate", d.sp_draw_rate, "fourth_rate", d.sp_fourth_rate);
    j.w<3>("bust_rate", d.sp_bust_rate, "win_rate", d.sp_win_rate);
    j.w<3>("tsumo_rate", d.sp_tsumo_rate, "houjuu_rate", d.sp_houjuu_rate);
    j.pfx = "adv_";
    j.w<3>("abs_mean", d.adv_abs_mean, "max_abs", d.adv_max_abs, "min", d.adv_min);
    j.w<3>("max", d.adv_max, "skew", d.adv_skew, "frac_pos", d.adv_frac_pos);
    j.w<3>("kept_mean", d.adv_kept_mean, "kept_std", d.adv_kept_std);
    j.pfx = "anchor_kl_";
    j.w<3>("abs_mean", d.anchor_kl_abs_mean, "max_abs", d.anchor_kl_max_abs);
    j.w<3>("clip_frac", d.anchor_kl_clip_frac, "pos_frac", d.anchor_kl_pos_frac);
    j.pfx = "act_";
    j.w<3>("tedashi", d.act_tedashi_rate, "tsumogiri", d.act_tsumogiri_rate);
    j.w<3>("riichi", d.act_riichi_rate, "chi", d.act_chi_rate, "pon", d.act_pon_rate);
    j.w<3>("kan", d.act_kan_rate, "ron", d.act_ron_rate, "tsumo", d.act_tsumo_rate);
    j.w<3>("pass", d.act_pass_rate);
    j.pfx = "opp_riichi_";
    j.w<3>("call_take_rate", d.opp_riichi_call_take_rate);
    j.w<3>("riichi_take_rate", d.opp_riichi_riichi_take_rate);
    j.w<3>("tedashi_frac", d.opp_riichi_tedashi_frac, "anchor_kl_abs", d.opp_riichi_anchor_kl_abs);
    j.p<3>("critic_ev_", "east", d.critic_ev_east, "south", d.critic_ev_south);
    j.w<3>("critic_ev_s4", d.critic_ev_s4, "critic_bias_s4", d.critic_bias_s4);
    j.p<3>("critic_bias_", "east", d.critic_bias_east, "south", d.critic_bias_south);
    j.s.push_back('}');
}

void append_telemetry_json(Jw& j, std::uint64_t val_rows, int n_dec, const PpoPhaseTimings& t) {
    const double r_ms =
        t.sp_rollout_ms + t.league_rollout_ms + t.anchor_kl_ms + t.adv_ms + t.diag_ms;
    const double l_ms = t.ppo_learn_ms + t.chord_ms;
    const auto dps = [](double n, double ms) noexcept {
        return n / (std::max(ms, 1e-6) * 1e-3);
    };
    const auto nd = static_cast<double>(n_dec);
    const auto vr = static_cast<double>(val_rows);
    j.s.append(std::format(R"(,"telemetry":{{"rollout_ms":{:.2f})", r_ms));
    j.w<1>("learner_ms", l_ms, "checkpoint_ms", t.checkpoint_ms, "total_ms", t.total_ms);
    j.w<0>("rollout_dec_per_s", dps(nd, r_ms), "learner_dec_per_s", dps(vr, l_ms));
    j.w<0>("e2e_dec_per_s", dps(nd, r_ms + l_ms), "e2e_wall_dec_per_s", dps(nd, t.total_ms));
    j.w<1>("sp_rollout_ms", t.sp_rollout_ms, "league_rollout_ms", t.league_rollout_ms);
    j.w<1>("anchor_kl_ms", t.anchor_kl_ms, "adv_ms", t.adv_ms, "diag_ms", t.diag_ms);
    j.w<1>("ppo_learn_ms", t.ppo_learn_ms, "chord_ms", t.chord_ms, "eval_ms", t.eval_ms);
    j.s.push_back('}');
}

}  // namespace

std::string format_ppo_start_json(
    const PpoOptions& opt,
    const hydra3::OptimizerConfig& opt_cfg,
    std::uint64_t start_gen,
    std::uint32_t start_opt_step,
    std::size_t trainable_params,
    const PpoStartProvenance& prov
) {
    const auto& o = opt;
    const auto& c = opt_cfg;
    const auto& p = prov;
    Jw j(R"({"event":"ppo_start")", 2048U);
    const std::string_view prec =
        !o.precision_str.empty() ? std::string_view(o.precision_str) : (o.use_fp8 ? "fp8" : "bf16");
    j.w("ts_unix", unix_epoch_seconds(), "init", o.init_path, "out", o.out_path);
    j.w("trainable_parameters", trainable_params, "start_gen", start_gen);
    j.w("start_opt_step", start_opt_step, "reset_opt", o.reset_opt, "precision", prec);
    j.w("games", o.games, "generations", o.generations, "epochs", o.epochs);
    j.w("minibatch", o.minibatch, "grad_accum", c.grad_accum, "save_every", o.save_every);
    j.w("warmup_steps", c.warmup_steps, "total_steps", c.total_steps, "seed", o.seed);
    j.w("crn_group", o.crn_group, "kl_loss_mode", anchor_kl_mode_name(o.kl_loss_mode));
    j.w("critic_warmup_gens", o.critic_warmup_gens, "snapshot_every", o.snapshot_every);
    j.w("critic_detach_enc", o.critic_detach_enc, "league_rotate_every", o.league_rotate_every);
    j.w("adv_norm", o.adv_norm, "easyppo_norm", o.easyppo_norm, "opp_greedy", o.opp_greedy);
    j.w("league_opp_fp8", o.league_opp_fp8, "dinkelbach_adaptive", o.dinkelbach_adaptive);
    j.w("telemetry", o.telemetry, "verbose", o.verbose, "run_id", o.run_id);
    j.w("phase_idx", o.phase_idx, "tables_dir", o.tables_dir, "record_path", o.record_path);
    j.w("anchor_ckpt", o.anchor_ckpt, "best_out", o.best_out, "league_dir", o.league_dir);
    j.w<5>("lr", c.lr, "min_lr", c.min_lr, "critic_warmup_lr", o.critic_warmup_lr);
    j.w<4>("enc_lr_scale", c.enc_lr_scale, "beta2", c.beta2, "weight_decay", c.weight_decay);
    j.w<4>("anchor_wd", c.anchor_wd, "max_grad_norm", c.max_grad_norm);
    j.w<4>("ppo_clip", o.ppo_clip, "value_coef", o.value_coef, "entropy_coef", o.entropy_coef);
    j.w<4>("gae_lambda", o.gae_lambda, "gamma", o.gamma, "actor_keep_frac", o.actor_keep_frac);
    j.w<4>("lambda_min", o.lambda_min, "lambda_max", o.lambda_max, "lambda_ema", o.lambda_ema);
    j.w<4>("kl_coef", o.kl_coef, "kl_min_coef", o.kl_min_coef, "kl_loss_coef", o.kl_loss_coef);
    j.w<4>("kl_loss_min_coef", o.kl_loss_min_coef, "league_anchor_prob", o.league_anchor_prob);
    j.w<4>("league_frac", o.league_frac, "lambda", o.ppo_lambda);
    j.pfx = "chord_";
    j.w("bc_dir", o.chord_bc_dir, "dirs_csv", o.chord_dirs_csv, "manifest", o.chord_manifest);
    j.w("tenhou_00a9_only", o.chord_tenhou_00a9_only, "workers", o.chord_workers);
    j.w("decisions", o.chord_decisions, "parabolic", o.chord_parabolic);
    j.w<4>("coef", o.chord_coef, "min_coef", o.chord_min_coef, "value_coef", o.chord_value_coef);
    j.pfx = "val_bc_";
    j.w("dir", o.val_bc_dir, "dirs_csv", o.val_bc_dirs_csv, "manifest", o.val_bc_manifest);
    j.w("tenhou_00a9_only", o.val_bc_tenhou_00a9_only, "every", o.val_bc_every);
    j.w("decisions", o.val_bc_decisions, "workers", o.val_bc_workers);
    j.pfx = "eval_";
    j.w("every", o.eval_every, "blocks", o.eval_blocks, "cohort", o.eval_cohort);
    j.w("at_start", o.eval_at_start, "seed_val", o.eval_seed_val, "ladder", o.eval_ladder);
    j.w("audit_blocks", o.eval_audit_blocks, "prev_best", o.eval_prev_best);
    const hydra3::BuildInfo& bi = hydra3::get_build_info();
    auto nz = [](const char* s, std::string_view fb) noexcept {
        return s ? std::string_view(s) : fb;
    };
    auto sha = [](const std::string& g, const std::filesystem::path& f) {
        std::error_code ec;
        const bool ok = g.empty() && !f.empty() && std::filesystem::is_regular_file(f, ec) && !ec;
        return ok ? hydra3::compute_file_sha256(f) : g;
    };
    j.p("git_", "sha", nz(bi.git_sha, "unknown"), "branch", nz(bi.git_branch, "unknown"));
    j.p("git_", "dirty", bi.git_dirty, "diff_sha256", nz(bi.git_diff_sha256, ""));
    j.w("binary_sha256", hydra3::compute_self_binary_sha256(), "build_type", nz(bi.build_type, ""));
    j.w("cuda_archs", nz(bi.cuda_archs, ""), "gpu_name", p.gpu_name);
    j.w("init_ckpt_sha256", sha(p.init_ckpt_sha256, o.init_path));
    j.w("anchor_ckpt_sha256", sha(p.anchor_ckpt_sha256, o.anchor_ckpt));
    j.w("cuda_runtime", p.cuda_runtime, "cuda_driver", p.cuda_driver);
    j.arr<-1, std::string>("raw_argv", o.raw_argv);
    j.s.push_back('}');
    return std::move(j.s);
}

void print_ppo_start_json(
    const PpoOptions& opt,
    const hydra3::OptimizerConfig& opt_cfg,
    std::uint64_t start_gen,
    std::uint32_t start_opt_step,
    std::size_t trainable_params,
    const PpoStartProvenance& prov
) {
    const std::string line =
        format_ppo_start_json(opt, opt_cfg, start_gen, start_opt_step, trainable_params, prov);
    std::println("{}", line);
    (void)std::fflush(stdout);
}

void print_ppo_generation_json(
    std::uint64_t generation,
    const std::filesystem::path& out_path,
    int games,
    int epochs,
    int n_dec,
    const PpoGenMetrics& m,
    bool telemetry,
    const PpoPhaseTimings& timings
) {
    const double inv_a = m.total_actor_rows ? 1.0 / static_cast<double>(m.total_actor_rows) : 0.0;
    const double val_loss =
        m.total_val_rows ? m.sum_val / static_cast<double>(m.total_val_rows) : 0.0;
    const auto train_1ep =
        epochs > 0 ? m.total_actor_rows / static_cast<std::uint64_t>(epochs) : 0U;
    Jw j(std::format(R"({{"generation":{})", generation), 4096U);
    j.w("ts_unix", unix_epoch_seconds(), "checkpoint", out_path, "games", games);
    j.w("sp_games", m.sp_games, "lg_games", m.lg_games, "decisions", n_dec);
    j.w("trainable_decisions", train_1ep, "updates", m.total_updates, "opt_step", m.opt_step);
    j.w("nonfinite_skips", m.total_skips, "critic_only", m.critic_only, "saved_ckpt", m.saved_ckpt);
    j.w<5>("eff_lr", m.eff_lr);
    j.w<2>("lambda", m.effective_lambda);
    j.w<3>("grad_norm_critic_mean", m.grad_norm_critic_mean, "grad_clip_frac", m.grad_clip_frac);
    j.w<3>("policy_loss", m.sum_pol * inv_a, "value_loss", val_loss, "entropy", m.sum_ent * inv_a);
    j.w<3>("approx_kl", m.sum_kl * inv_a, "clip_fraction", m.sum_clip * inv_a);
    j.w<3>("clip_hi_frac", m.sum_clip_hi * inv_a, "clip_lo_frac", m.sum_clip_lo * inv_a);
    j.w<3>("ratio_min", m.ratio_min, "ratio_max", m.ratio_max, "kl_coef", m.cur_kl_coef);
    j.w<3>("kl_loss_coef", m.cur_kl_loss_coef, "chord_coef", m.cur_chord_coef);
    j.p<3>("grad_norm", "", m.grad_norm, "_mean", m.grad_norm_mean, "_max", m.grad_norm_max);
    j.p<3>("grad_norm_", "enc_mean", m.grad_norm_enc_mean, "actor_mean", m.grad_norm_actor_mean);
    if (m.has_ep0_stats) {
        j.p<3>("ep0_", "approx_kl", m.ep0_approx_kl, "clip_frac", m.ep0_clip_frac);
        j.w<3>("ep0_init_kl", m.ep0_init_kl);
    }
    if (m.has_ep1_stats) {
        j.w<3>("ep1_approx_kl", m.ep1_approx_kl, "ep1_clip_frac", m.ep1_clip_frac);
    }
    if (m.has_adv_stats) {
        j.w<3>("critic_ev", m.critic_ev, "actor_kept_frac", m.actor_kept_frac);
        j.w<3>("adv_mean", m.adv_mean, "adv_std", m.adv_std);
        j.w<2>("critic_w_min", m.critic_weight_min, "critic_w_max", m.critic_weight_max);
        j.w("actor_total", m.actor_total, "actor_kept", m.actor_kept);
    }
    if (m.has_regime_stats) {
        j.w<3>("sp_adv_mean", m.sp_adv_mean, "sp_adv_std", m.sp_adv_std);
        j.w<3>("lg_adv_mean", m.lg_adv_mean, "lg_adv_std", m.lg_adv_std);
        j.w<3>("sp_critic_bias", m.sp_critic_bias, "lg_critic_bias", m.lg_critic_bias);
    }
    if (m.has_anchor_kl) {
        j.w<3>("anchor_kl", m.anchor_kl);
    }
    if (m.has_exact_anchor_kl && m.total_actor_rows > 0U) {
        j.p<3>("exact_anchor_kl", "", m.sum_exact_kl * inv_a, "_gt01", m.sum_exact_kl_gt01 * inv_a);
        j.p<3>("exact_anchor_kl", "_gt05", m.sum_exact_kl_gt05 * inv_a, "_max", m.max_exact_kl);
    }
    if (m.fp8_diag.valid) {
        const auto& fd = m.fp8_diag;
        j.s.append(std::format(R"(,"fp8":{{"nonfinite_slots":{})", fd.nonfinite_slots));
        j.w("e5m2_active_slots", fd.e5m2_active_slots, "e4m3_sat_slots", fd.e4m3_sat_slots);
        j.w("e4m3_active_slots", fd.e4m3_active_slots);
        j.w<3>("rollout_scale_rel_diff_max", fd.rollout_scale_rel_diff_max);
        j.w<3>("e4m3_sat_ratio_max", fd.e4m3_sat_ratio_max);
        j.w<3>("e5m2_sat_ratio_max", fd.e5m2_sat_ratio_max);
        j.w<5>("e4m3_scale_min", fd.e4m3_scale_min, "e4m3_scale_max", fd.e4m3_scale_max);
        j.w<5>("e5m2_scale_min", fd.e5m2_scale_min, "e5m2_scale_max", fd.e5m2_scale_max);
        j.s.push_back('}');
    }
    if (m.has_diag) {
        append_diag_json(j, m.diag);
    }
    if (m.has_league) {
        j.pfx = "league_";
        j.w("opponent", m.league_opp, "turns", m.league_turns, "decisions", m.league_decisions);
        j.w<3>("delta_pt_10d", m.league_delta_pt_10d, "delta_pt_7d", m.league_delta_pt_7d);
        j.w<3>("mean_rank", m.league_mean_rank);
        if (m.has_league_dstar) {
            j.w<3>("d_star", m.league_d_star);
        }
        j.arr<-1, int>("placements", m.league_placements);
        j.pfx = "";
    }
    if (m.chord_ce >= 0.0) {
        j.p<3>("chord_", "ce", m.chord_ce, "value_loss", m.chord_value_loss);
        j.w<3>("chord_grad_norm", m.chord_grad_norm);
        j.w("chord_skips", m.chord_skips);
    }
    if (telemetry) {
        append_telemetry_json(j, m.total_val_rows, n_dec, timings);
    }
    j.flush();
}

void print_ppo_anchor_eval_json(
    std::uint64_t generation,
    std::uint32_t opt_step,
    const std::filesystem::path& opp_path,
    const hydra3::EvalResult& res,
    bool is_best,
    double best_delta_pt_10d
) {
    const auto& r = res;
    Jw j(R"({"event":"ppo_eval_anchor")", 1536U);
    j.w("ts_unix", unix_epoch_seconds(), "generation", generation, "opt_step", opt_step);
    j.w("opponent", opp_path, "wall_blocks", r.wall_blocks, "is_best", is_best);
    j.w("completed_hanchan", r.completed_hanchan, "p4_zero_replicates", r.p4_zero_replicates);
    j.w<3>("candidate_mean_rank", r.candidate_mean_rank, "rank_delta", r.rank_delta);
    j.arr<3, double>("rank_by_focal_seat", r.rank_by_focal_seat);
    j.arr<-1, int>("placements_first_to_fourth", r.placements_first_to_fourth);
    j.ci("ci_95", r.has_ci, r.ci_low, r.ci_high);
    j.key("d_star_phoenix");
    j.s.append(r.has_d_star ? std::format("{:.6f}", r.d_star_phoenix) : "null");
    j.ci("d_star_ci_95", r.has_d_star_ci, r.d_star_ci_low, r.d_star_ci_high);
    j.w<3>("delta_pt_7d", r.delta_pt_7d, "delta_pt_9d", r.delta_pt_9d);
    j.w<3>("delta_pt_10d", r.delta_pt_10d, "best_delta_pt_10d", best_delta_pt_10d);
    j.ci("pt10_ci_95", r.has_pt10_ci, r.pt10_ci_low, r.pt10_ci_high);
    j.w<1>("elapsed_ms", r.elapsed_ms);
    if (r.has_combat) {
        j.s.append(std::format(R"(,"combat":{{"cand_mean_score":{:.2f})", r.cand_mean_score));
        j.w<1>("ref_mean_score", r.ref_mean_score);
        j.pfx = "cand_";
        j.w<3>("bust_rate", r.cand_bust_rate, "ron_per_game", r.cand_ron_per_game);
        j.w<3>("tsumo_per_game", r.cand_tsumo_per_game, "houjuu_per_game", r.cand_houjuu_per_game);
        j.w<3>("riichi_rate", r.cand_riichi_rate, "call_rate", r.cand_call_rate);
        j.pfx = "ref_";
        j.w<3>("bust_rate", r.ref_bust_rate, "ron_per_game", r.ref_ron_per_game);
        j.w<3>("tsumo_per_game", r.ref_tsumo_per_game, "houjuu_per_game", r.ref_houjuu_per_game);
        j.w<3>("riichi_rate", r.ref_riichi_rate, "call_rate", r.ref_call_rate);
        j.pfx = "";
        j.w<3>("cand_tedashi_frac", r.cand_tedashi_frac, "ref_tedashi_frac", r.ref_tedashi_frac);
        j.s.push_back('}');
    }
    j.flush();
}

void print_ppo_val_bc_json(
    std::uint64_t generation,
    std::uint32_t opt_step,
    const BcEvalResult& ev
) {
    const auto& e = ev;
    Jw j(R"({"event":"ppo_val_bc")", 1024U);
    j.w("ts_unix", unix_epoch_seconds(), "generation", generation, "opt_step", opt_step);
    j.pfx = "val_";
    j.w("decisions", e.decisions, "discard_n", e.discard_n, "call_n", e.call_n);
    j.w("riichi_n", e.riichi_n);
    j.w<3>("ce", e.ce_loss, "top1", e.top1_acc, "top3", e.top3_acc, "entropy", e.entropy);
    j.w<3>("value_loss", e.value_loss, "brier", e.value_brier, "value_top1", e.value_top1);
    j.w<3>("mean_conf", e.mean_conf, "overconf", e.mean_conf - e.top1_acc);
    j.w<3>("logit_std", e.logit_std, "logit_range", e.logit_range);
    j.arr<6, double>("p_mean", e.value_p_mean);
    j.w<1>("ms", e.elapsed_ms);
    j.p<3>("val_discard_", "ce", e.discard_ce, "top1", e.discard_top1, "top3", e.discard_top3);
    j.p<3>("val_call_", "ce", e.call_ce, "top1", e.call_top1, "f1", e.call_f1);
    j.p<3>("val_call_", "prec", e.call_prec, "rec", e.call_rec);
    j.p<3>("val_riichi_", "ce", e.riichi_ce, "top1", e.riichi_top1, "f1", e.riichi_f1);
    j.p<3>("val_riichi_", "prec", e.riichi_prec, "rec", e.riichi_rec);
    j.flush();
}

ManifestHeaderInfo read_manifest_header(const std::filesystem::path& path) {
    ManifestHeaderInfo hdr{};
    std::error_code ec;
    if (path.empty() || !std::filesystem::is_regular_file(path, ec) || ec) {
        return hdr;
    }
    std::ifstream in(path);
    std::string line;
    std::string magic;
    std::istringstream iss(std::getline(in, line) ? line : std::string{});
    if (!(iss >> magic) ||
        (magic != "#hydra3.mjai.manifest.v1" && magic != "#hydra3.mjai.manifest.v2")) {
        return hdr;
    }
    hdr.version = (magic == "#hydra3.mjai.manifest.v2") ? 2 : 1;
    for (auto* d : {&hdr.total_files, &hdr.skipped, &hdr.dupes, &hdr.val_count, &hdr.train_count}) {
        std::string t;
        if (!(iss >> t)) {
            return ManifestHeaderInfo{};
        }
        const auto [p, err] = std::from_chars(t.data(), t.data() + t.size(), *d);
        if (err != std::errc{} || p != t.data() + t.size()) {
            return ManifestHeaderInfo{};
        }
    }
    if (hdr.version >= 2) {
        auto trim = [](std::string_view sv) noexcept {
            const std::size_t a = sv.find_first_not_of(" \t");
            return a == std::string_view::npos
                ? std::string_view{}
                : sv.substr(a, sv.find_last_not_of(" \t\r\n") - a + 1U);
        };
        for (std::string tok; iss >> tok;) {
            if (tok.starts_with("filter_sig=")) {
                hdr.filter_sig = tok.substr(11U);
            } else if (hdr.filter_sig.empty() && !tok.contains('=')) {
                hdr.filter_sig = tok;
            }
        }
        for (std::string ml; hdr.filter_sig.empty() && std::getline(in, ml);) {
            std::string_view sv = trim(ml);
            const bool comment = sv.starts_with('#');
            sv = comment ? trim(sv.substr(1U)) : sv;
            if (sv.starts_with("filter_sig=")) {
                hdr.filter_sig = std::string(trim(sv.substr(11U)));
            } else if (!comment) {
                break;
            }
        }
    }
    hdr.valid = true;
    return hdr;
}

bool validate_manifest_filter_sig(
    const ManifestHeaderInfo& hdr,
    std::string_view expected_filter_sig
) noexcept {
    return hdr.valid &&
        (hdr.version < 2 || expected_filter_sig.empty() || hdr.filter_sig == expected_filter_sig);
}

std::size_t read_manifest_val_count(const std::filesystem::path& path) {
    return read_manifest_header(path).val_count;
}

}  // namespace hydra3::cli
