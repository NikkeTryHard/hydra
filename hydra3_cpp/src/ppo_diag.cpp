#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <print>
#include <ranges>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/checkpoint.hpp"
#include "hydra3/seed.hpp"

namespace hydra3::cli {

namespace {

bool try_parse_ppo_eval_and_perf_opt(
    const std::vector<std::string>& args,
    std::size_t& i,
    std::string_view a,
    PpoOptions& opt
) {
    if (a == "--save-every") {
        opt.save_every = parse_pos_int(require_arg(args, i, "--save-every"), "--save-every");
    } else if (a == "--league-rotate-every") {
        opt.league_rotate_every =
            parse_pos_int(require_arg(args, i, "--league-rotate-every"), "--league-rotate-every");
    } else if (a == "--chord-manifest") {
        opt.chord_manifest = require_arg(args, i, "--chord-manifest");
    } else if (a == "--chord-workers") {
        opt.chord_workers =
            parse_pos_int(require_arg(args, i, "--chord-workers"), "--chord-workers");
    } else if (a == "--reset-opt") {
        opt.reset_opt = true;
    } else if (a == "--best-out") {
        opt.best_out = require_arg(args, i, "--best-out");
    } else if (a == "--eval-every") {
        opt.eval_every =
            static_cast<int>(parse_u64(require_arg(args, i, "--eval-every"), "--eval-every"));
    } else if (a == "--eval-blocks") {
        opt.eval_blocks = parse_pos_int(require_arg(args, i, "--eval-blocks"), "--eval-blocks");
    } else if (a == "--eval-cohort") {
        opt.eval_cohort = parse_pos_int(require_arg(args, i, "--eval-cohort"), "--eval-cohort");
    } else if (a == "--eval-at-start") {
        opt.eval_at_start = true;
    } else if (a == "--val-bc-dir") {
        opt.val_bc_dir = require_arg(args, i, "--val-bc-dir");
    } else if (a == "--val-bc-manifest") {
        opt.val_bc_manifest = require_arg(args, i, "--val-bc-manifest");
    } else if (a == "--val-bc-dirs") {
        opt.val_bc_dirs_csv = std::string(require_arg(args, i, "--val-bc-dirs"));
    } else if (a == "--val-bc-tenhou-00a9-only") {
        opt.val_bc_tenhou_00a9_only = true;
    } else if (a == "--val-bc-every") {
        opt.val_bc_every =
            static_cast<int>(parse_u64(require_arg(args, i, "--val-bc-every"), "--val-bc-every"));
    } else if (a == "--val-bc-decisions") {
        opt.val_bc_decisions = static_cast<std::size_t>(
            parse_pos_int(require_arg(args, i, "--val-bc-decisions"), "--val-bc-decisions")
        );
    } else if (a == "--val-bc-workers") {
        opt.val_bc_workers =
            parse_pos_int(require_arg(args, i, "--val-bc-workers"), "--val-bc-workers");
    } else if (a == "--grad-accum") {
        opt.grad_accum = parse_pos_int(require_arg(args, i, "--grad-accum"), "--grad-accum");
    } else if (a == "--critic-warmup-lr") {
        opt.critic_warmup_lr =
            parse_nonneg_float(require_arg(args, i, "--critic-warmup-lr"), "--critic-warmup-lr");
    } else if (a == "--ppo-clip") {
        opt.ppo_clip = parse_pos_float(require_arg(args, i, "--ppo-clip"), "--ppo-clip");
    } else if (a == "--value-coef") {
        opt.value_coef = parse_nonneg_float(require_arg(args, i, "--value-coef"), "--value-coef");
    } else if (a == "--entropy-coef") {
        opt.entropy_coef =
            parse_nonneg_float(require_arg(args, i, "--entropy-coef"), "--entropy-coef");
    } else if (a == "--chord-value-coef") {
        opt.chord_value_coef =
            parse_nonneg_float(require_arg(args, i, "--chord-value-coef"), "--chord-value-coef");
    } else if (a == "--beta2") {
        opt.beta2 = parse_pos_float(require_arg(args, i, "--beta2"), "--beta2");
        if (opt.beta2 >= 1.0F) {
            throw std::invalid_argument("--beta2 must be < 1.0");
        }
    } else if (a == "--weight-decay") {
        opt.weight_decay =
            parse_nonneg_float(require_arg(args, i, "--weight-decay"), "--weight-decay");
    } else if (a == "--max-grad-norm") {
        opt.max_grad_norm =
            parse_nonneg_float(require_arg(args, i, "--max-grad-norm"), "--max-grad-norm");
    } else {
        return false;
    }
    return true;
}

bool try_parse_ppo_v7_opt(
    const std::vector<std::string>& args,
    std::size_t& i,
    std::string_view a,
    PpoOptions& opt
) {
    if (a == "--min-lr") {
        opt.min_lr = parse_nonneg_float(require_arg(args, i, "--min-lr"), "--min-lr");
    } else if (a == "--warmup-steps") {
        opt.warmup_steps = static_cast<std::uint32_t>(
            parse_u64(require_arg(args, i, "--warmup-steps"), "--warmup-steps")
        );
    } else if (a == "--total-steps") {
        opt.total_steps = static_cast<std::uint32_t>(
            parse_u64(require_arg(args, i, "--total-steps"), "--total-steps")
        );
    } else if (a == "--crn-group") {
        opt.crn_group = parse_pos_int(require_arg(args, i, "--crn-group"), "--crn-group");
        if (opt.crn_group != 1 && opt.crn_group != 4) {
            throw std::invalid_argument("--crn-group must be 1 or 4");
        }
    } else if (a == "--gae-lambda") {
        opt.gae_lambda = parse_nonneg_float(require_arg(args, i, "--gae-lambda"), "--gae-lambda");
    } else if (a == "--gamma") {
        opt.gamma = parse_pos_float(require_arg(args, i, "--gamma"), "--gamma");
    } else if (a == "--adv-norm") {
        opt.adv_norm = true;
    } else if (a == "--easyppo-norm") {
        opt.easyppo_norm = true;
    } else if (a == "--actor-keep-frac") {
        opt.actor_keep_frac =
            parse_pos_float(require_arg(args, i, "--actor-keep-frac"), "--actor-keep-frac");
    } else if (a == "--critic-warmup-gens") {
        opt.critic_warmup_gens = static_cast<int>(
            parse_u64(require_arg(args, i, "--critic-warmup-gens"), "--critic-warmup-gens")
        );
    } else if (a == "--anchor-ckpt") {
        opt.anchor_ckpt = require_arg(args, i, "--anchor-ckpt");
    } else if (a == "--kl-coef") {
        opt.kl_coef = parse_nonneg_float(require_arg(args, i, "--kl-coef"), "--kl-coef");
    } else if (a == "--kl-min-coef") {
        opt.kl_min_coef =
            parse_nonneg_float(require_arg(args, i, "--kl-min-coef"), "--kl-min-coef");
    } else if (a == "--kl-loss-coef") {
        opt.kl_loss_coef =
            parse_nonneg_float(require_arg(args, i, "--kl-loss-coef"), "--kl-loss-coef");
    } else if (a == "--kl-loss-min-coef") {
        opt.kl_loss_min_coef =
            parse_nonneg_float(require_arg(args, i, "--kl-loss-min-coef"), "--kl-loss-min-coef");
    } else if (a == "--kl-loss-mode") {
        opt.kl_loss_mode = parse_kl_loss_mode(require_arg(args, i, "--kl-loss-mode"));
    } else if (a == "--enc-lr-scale") {
        opt.enc_lr_scale =
            parse_nonneg_float(require_arg(args, i, "--enc-lr-scale"), "--enc-lr-scale");
    } else if (a == "--anchor-wd") {
        opt.anchor_wd = parse_nonneg_float(require_arg(args, i, "--anchor-wd"), "--anchor-wd");
    } else if (a == "--critic-detach-enc") {
        opt.critic_detach_enc = true;
    } else if (a == "--league-dir") {
        opt.league_dir = require_arg(args, i, "--league-dir");
    } else if (a == "--league-frac") {
        opt.league_frac =
            parse_nonneg_float(require_arg(args, i, "--league-frac"), "--league-frac");
    } else if (a == "--league-anchor-prob") {
        opt.league_anchor_prob = parse_nonneg_float(
            require_arg(args, i, "--league-anchor-prob"),
            "--league-anchor-prob"
        );
        if (opt.league_anchor_prob > 1.0F) {
            throw std::invalid_argument("--league-anchor-prob must be <= 1.0");
        }
    } else if (a == "--snapshot-every") {
        opt.snapshot_every = static_cast<int>(
            parse_u64(require_arg(args, i, "--snapshot-every"), "--snapshot-every")
        );
    } else if (a == "--opp-greedy") {
        opt.opp_greedy = true;
    } else if (a == "--league-opp-fp8") {
        opt.league_opp_fp8 = true;
    } else if (a == "--chord-no-parabolic") {
        opt.chord_parabolic = false;
    } else if (a == "--dinkelbach-adaptive") {
        opt.dinkelbach_adaptive = true;
    } else if (a == "--lambda-min") {
        opt.lambda_min = parse_pos_float(require_arg(args, i, "--lambda-min"), "--lambda-min");
    } else if (a == "--lambda-max") {
        opt.lambda_max = parse_pos_float(require_arg(args, i, "--lambda-max"), "--lambda-max");
    } else if (a == "--lambda-ema") {
        opt.lambda_ema = parse_pos_float(require_arg(args, i, "--lambda-ema"), "--lambda-ema");
    } else if (a == "--chord-bc-dir") {
        opt.chord_bc_dir = require_arg(args, i, "--chord-bc-dir");
    } else if (a == "--chord-dirs") {
        opt.chord_dirs_csv = std::string(require_arg(args, i, "--chord-dirs"));
    } else if (a == "--chord-tenhou-00a9-only") {
        opt.chord_tenhou_00a9_only = true;
    } else if (a == "--chord-coef") {
        opt.chord_coef = parse_nonneg_float(require_arg(args, i, "--chord-coef"), "--chord-coef");
    } else if (a == "--chord-min-coef") {
        opt.chord_min_coef =
            parse_nonneg_float(require_arg(args, i, "--chord-min-coef"), "--chord-min-coef");
    } else if (a == "--chord-decisions") {
        opt.chord_decisions = static_cast<std::size_t>(
            parse_pos_int(require_arg(args, i, "--chord-decisions"), "--chord-decisions")
        );
    } else {
        return try_parse_ppo_eval_and_perf_opt(args, i, a, opt);
    }
    return true;
}

void print_diag_json(const hydra3::kernels::PpoRolloutDiagStats& d) {
    std::print(
        R"(,"diag":{{"actor_dec":{},"mean_legal_actions":{:.4f},"sp_dec_per_game":{:.2f},"mean_rounds_per_game":{:.4f},"sp_draw_rate":{:.6f},"sp_fourth_rate":{:.6f},"adv_abs_mean":{:.6f},"adv_max_abs":{:.6f},"adv_min":{:.6f},"adv_max":{:.6f},"adv_skew":{:.6f},"adv_frac_pos":{:.6f},"anchor_kl_abs_mean":{:.6f},"anchor_kl_max_abs":{:.6f},"anchor_kl_clip_frac":{:.6f},"anchor_kl_pos_frac":{:.6f},"pred_u_mean":{:.6f},"pred_u_std":{:.6f},"real_u_mean":{:.6f},"real_u_std":{:.6f},"critic_bias":{:.6f},"critic_mse":{:.6f},"sp_score_std":{:.2f},"sp_bust_rate":{:.6f},"sp_first_score_mean":{:.2f},"sp_fourth_score_mean":{:.2f},"act_tedashi":{:.6f},"act_tsumogiri":{:.6f},"act_riichi":{:.6f},"act_chi":{:.6f},"act_pon":{:.6f},"act_kan":{:.6f},"act_ron":{:.6f},"act_tsumo":{:.6f},"act_pass":{:.6f},"call_take_rate":{:.6f},"riichi_take_rate":{:.6f},"kan_take_rate":{:.6f},"call_opps":{},"riichi_opps":{},"kan_opps":{},"disc_entropy":{:.6f},"call_entropy":{:.6f},"riichi_entropy":{:.6f},"disc_anchor_kl":{:.6f},"call_anchor_kl":{:.6f},"riichi_anchor_kl":{:.6f},"disc_anchor_kl_abs":{:.6f},"call_anchor_kl_abs":{:.6f},"riichi_anchor_kl_abs":{:.6f},"sp_win_rate":{:.6f},"sp_tsumo_rate":{:.6f},"sp_houjuu_rate":{:.6f},"sp_riichi_rate":{:.6f},"opp_riichi_dec":{},"opp_riichi_call_take_rate":{:.6f},"opp_riichi_riichi_take_rate":{:.6f},"opp_riichi_tedashi_frac":{:.6f},"opp_riichi_anchor_kl_abs":{:.6f},"critic_ev_east":{:.6f},"critic_ev_south":{:.6f},"critic_ev_s4":{:.6f},"critic_bias_east":{:.6f},"critic_bias_south":{:.6f},"critic_bias_s4":{:.6f},"adv_kept_mean":{:.6f},"adv_kept_std":{:.6f}}})",
        d.actor_dec,
        d.mean_legal_actions,
        d.sp_dec_per_game,
        d.mean_rounds_per_game,
        d.sp_draw_rate,
        d.sp_fourth_rate,
        d.adv_abs_mean,
        d.adv_max_abs,
        d.adv_min,
        d.adv_max,
        d.adv_skew,
        d.adv_frac_pos,
        d.anchor_kl_abs_mean,
        d.anchor_kl_max_abs,
        d.anchor_kl_clip_frac,
        d.anchor_kl_pos_frac,
        d.pred_u_mean,
        d.pred_u_std,
        d.real_u_mean,
        d.real_u_std,
        d.critic_bias,
        d.critic_mse,
        d.sp_score_std,
        d.sp_bust_rate,
        d.sp_first_score_mean,
        d.sp_fourth_score_mean,
        d.act_tedashi_rate,
        d.act_tsumogiri_rate,
        d.act_riichi_rate,
        d.act_chi_rate,
        d.act_pon_rate,
        d.act_kan_rate,
        d.act_ron_rate,
        d.act_tsumo_rate,
        d.act_pass_rate,
        d.call_take_rate,
        d.riichi_take_rate,
        d.kan_take_rate,
        d.call_opps,
        d.riichi_opps,
        d.kan_opps,
        d.disc_entropy,
        d.call_entropy,
        d.riichi_entropy,
        d.disc_anchor_kl,
        d.call_anchor_kl,
        d.riichi_anchor_kl,
        d.disc_anchor_kl_abs,
        d.call_anchor_kl_abs,
        d.riichi_anchor_kl_abs,
        d.sp_win_rate,
        d.sp_tsumo_rate,
        d.sp_houjuu_rate,
        d.sp_riichi_rate,
        d.opp_riichi_dec,
        d.opp_riichi_call_take_rate,
        d.opp_riichi_riichi_take_rate,
        d.opp_riichi_tedashi_frac,
        d.opp_riichi_anchor_kl_abs,
        d.critic_ev_east,
        d.critic_ev_south,
        d.critic_ev_s4,
        d.critic_bias_east,
        d.critic_bias_south,
        d.critic_bias_s4,
        d.adv_kept_mean,
        d.adv_kept_std
    );
}

void print_telemetry_json(std::uint64_t total_val_rows, int n_dec, const PpoPhaseTimings& t) {
    const double roll_ms =
        t.sp_rollout_ms + t.league_rollout_ms + t.anchor_kl_ms + t.adv_ms + t.diag_ms;
    const double learn_ms = t.ppo_learn_ms + t.chord_ms;
    const double roll_dps = static_cast<double>(n_dec) / (std::max(roll_ms, 1e-6) * 1e-3);
    const double learn_dps =
        static_cast<double>(total_val_rows) / (std::max(learn_ms, 1e-6) * 1e-3);
    const double e2e_dps = static_cast<double>(n_dec) / (std::max(roll_ms + learn_ms, 1e-6) * 1e-3);
    const double e2e_wall_dps = static_cast<double>(n_dec) / (std::max(t.total_ms, 1e-6) * 1e-3);
    std::print(
        R"(,"telemetry":{{"rollout_ms":{:.2f},"learner_ms":{:.2f},"checkpoint_ms":{:.2f},"total_ms":{:.2f},"rollout_dec_per_s":{:.0f},"learner_dec_per_s":{:.0f},"e2e_dec_per_s":{:.0f},"e2e_wall_dec_per_s":{:.0f},"sp_rollout_ms":{:.2f},"league_rollout_ms":{:.2f},"anchor_kl_ms":{:.2f},"adv_ms":{:.2f},"diag_ms":{:.2f},"ppo_learn_ms":{:.2f},"chord_ms":{:.2f},"eval_ms":{:.2f}}})",
        roll_ms,
        learn_ms,
        t.checkpoint_ms,
        t.total_ms,
        roll_dps,
        learn_dps,
        e2e_dps,
        e2e_wall_dps,
        t.sp_rollout_ms,
        t.league_rollout_ms,
        t.anchor_kl_ms,
        t.adv_ms,
        t.diag_ms,
        t.ppo_learn_ms,
        t.chord_ms,
        t.eval_ms
    );
}

}  // namespace

PpoOptions parse_ppo_options(const std::vector<std::string>& args) {
    PpoOptions opt{};
    for (std::size_t i = 1U; i < args.size(); ++i) {
        const std::string_view a = args[i];
        if (a == "--games") {
            opt.games = parse_pos_int(require_arg(args, i, "--games"), "--games");
        } else if (a == "--generations") {
            opt.generations = parse_pos_int(require_arg(args, i, "--generations"), "--generations");
        } else if (a == "--epochs") {
            opt.epochs = parse_pos_int(require_arg(args, i, "--epochs"), "--epochs");
        } else if (a == "--minibatch") {
            opt.minibatch = parse_pos_int(require_arg(args, i, "--minibatch"), "--minibatch");
        } else if (a == "--lr") {
            opt.lr = parse_pos_float(require_arg(args, i, "--lr"), "--lr");
        } else if (a == "--lambda") {
            opt.ppo_lambda = parse_pos_float(require_arg(args, i, "--lambda"), "--lambda");
        } else if (a == "--precision") {
            opt.use_fp8 = parse_precision_fp8(require_arg(args, i, "--precision"));
        } else if (a == "--seed") {
            opt.seed = parse_u64(require_arg(args, i, "--seed"), "--seed");
        } else if (a == "--tables") {
            opt.tables_dir = std::string(require_arg(args, i, "--tables"));
        } else if (a == "--record") {
            opt.record_path = require_arg(args, i, "--record");
        } else if (a == "--telemetry") {
            opt.telemetry = true;
        } else if (a == "-v" || a == "--verbose") {
            opt.verbose = true;
            opt.telemetry = true;
        } else if (try_parse_ppo_v7_opt(args, i, a, opt)) {
            continue;
        } else if (a.starts_with('-')) {
            throw std::invalid_argument("unknown ppo option: " + std::string(a));
        } else if (opt.init_path.empty()) {
            opt.init_path = a;
        } else if (opt.out_path.empty()) {
            opt.out_path = a;
        } else {
            throw std::invalid_argument("unexpected positional argument: " + std::string(a));
        }
    }
    if (opt.init_path.empty() || opt.out_path.empty()) {
        throw std::invalid_argument("ppo requires <init.safetensors> <out.safetensors>");
    }
    if (opt.crn_group == 4 && (opt.games % 4) != 0) {
        throw std::invalid_argument("ppo --crn-group 4 requires --games divisible by 4");
    }
    if (opt.eval_every > 0 && opt.anchor_ckpt.empty()) {
        throw std::invalid_argument("ppo --eval-every requires --anchor-ckpt");
    }
    if (opt.val_bc_every > 0 && opt.val_bc_dir.empty() && opt.chord_bc_dir.empty()) {
        throw std::invalid_argument("ppo --val-bc-every requires --val-bc-dir or --chord-bc-dir");
    }
    return opt;
}

void print_ppo_start_json(
    const PpoOptions& opt,
    const hydra3::OptimizerConfig& opt_cfg,
    std::uint64_t start_gen,
    std::uint32_t start_opt_step,
    std::size_t trainable_params
) {
    std::println(
        R"({{"event":"ppo_start","ts_unix":{},"init":{},"out":{},"trainable_parameters":{},"start_gen":{},"start_opt_step":{},"reset_opt":{},"precision":"{}","games":{},"generations":{},"epochs":{},"minibatch":{},"grad_accum":{},"lr":{:.8g},"min_lr":{:.8g},"enc_lr_scale":{:.6g},"warmup_steps":{},"total_steps":{},"beta2":{:.6g},"weight_decay":{:.6g},"anchor_wd":{:.6g},"max_grad_norm":{:.6g},"ppo_clip":{:.6g},"value_coef":{:.6g},"entropy_coef":{:.6g},"critic_detach_enc":{},"critic_warmup_gens":{},"critic_warmup_lr":{:.8g},"gae_lambda":{:.6g},"gamma":{:.6g},"crn_group":{},"adv_norm":{},"easyppo_norm":{},"actor_keep_frac":{:.6g},"kl_coef":{:.6g},"kl_min_coef":{:.6g},"kl_loss_coef":{:.6g},"kl_loss_min_coef":{:.6g},"kl_loss_mode":"{}","league_frac":{:.6g},"league_anchor_prob":{:.6g},"opp_greedy":{},"league_opp_fp8":{},"league_rotate_every":{},"snapshot_every":{},"save_every":{},"chord_coef":{:.6g},"chord_min_coef":{:.6g},"chord_value_coef":{:.6g},"chord_decisions":{},"chord_parabolic":{},"dinkelbach_adaptive":{},"lambda":{:.6g}}})",
        unix_epoch_seconds(),
        json_escape(opt.init_path.string()),
        json_escape(opt.out_path.string()),
        trainable_params,
        start_gen,
        start_opt_step,
        opt.reset_opt ? "true" : "false",
        opt.use_fp8 ? "fp8" : "bf16",
        opt.games,
        opt.generations,
        opt.epochs,
        opt.minibatch,
        opt_cfg.grad_accum,
        static_cast<double>(opt_cfg.lr),
        static_cast<double>(opt_cfg.min_lr),
        static_cast<double>(opt_cfg.enc_lr_scale),
        opt_cfg.warmup_steps,
        opt_cfg.total_steps,
        static_cast<double>(opt_cfg.beta2),
        static_cast<double>(opt_cfg.weight_decay),
        static_cast<double>(opt_cfg.anchor_wd),
        static_cast<double>(opt_cfg.max_grad_norm),
        static_cast<double>(opt.ppo_clip),
        static_cast<double>(opt.value_coef),
        static_cast<double>(opt.entropy_coef),
        opt.critic_detach_enc ? "true" : "false",
        opt.critic_warmup_gens,
        static_cast<double>(opt.critic_warmup_lr),
        static_cast<double>(opt.gae_lambda),
        static_cast<double>(opt.gamma),
        opt.crn_group,
        opt.adv_norm ? "true" : "false",
        opt.easyppo_norm ? "true" : "false",
        static_cast<double>(opt.actor_keep_frac),
        static_cast<double>(opt.kl_coef),
        static_cast<double>(opt.kl_min_coef),
        static_cast<double>(opt.kl_loss_coef),
        static_cast<double>(opt.kl_loss_min_coef),
        anchor_kl_mode_name(opt.kl_loss_mode),
        static_cast<double>(opt.league_frac),
        static_cast<double>(opt.league_anchor_prob),
        opt.opp_greedy ? "true" : "false",
        opt.league_opp_fp8 ? "true" : "false",
        opt.league_rotate_every,
        opt.snapshot_every,
        opt.save_every,
        static_cast<double>(opt.chord_coef),
        static_cast<double>(opt.chord_min_coef),
        static_cast<double>(opt.chord_value_coef),
        opt.chord_decisions,
        opt.chord_parabolic ? "true" : "false",
        opt.dinkelbach_adaptive ? "true" : "false",
        static_cast<double>(opt.ppo_lambda)
    );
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
    const double pol_loss =
        (m.total_actor_rows > 0U) ? (m.sum_pol / static_cast<double>(m.total_actor_rows)) : 0.0;
    const double ent =
        (m.total_actor_rows > 0U) ? (m.sum_ent / static_cast<double>(m.total_actor_rows)) : 0.0;
    const double kl =
        (m.total_actor_rows > 0U) ? (m.sum_kl / static_cast<double>(m.total_actor_rows)) : 0.0;
    const double clip_frac =
        (m.total_actor_rows > 0U) ? (m.sum_clip / static_cast<double>(m.total_actor_rows)) : 0.0;
    const double clip_hi_frac =
        (m.total_actor_rows > 0U) ? (m.sum_clip_hi / static_cast<double>(m.total_actor_rows)) : 0.0;
    const double clip_lo_frac =
        (m.total_actor_rows > 0U) ? (m.sum_clip_lo / static_cast<double>(m.total_actor_rows)) : 0.0;
    const double val_loss =
        (m.total_val_rows > 0U) ? (m.sum_val / static_cast<double>(m.total_val_rows)) : 0.0;
    const std::uint64_t trainable_one_epoch =
        (epochs > 0) ? (m.total_actor_rows / static_cast<std::uint64_t>(epochs)) : 0U;

    std::print(
        R"({{"generation":{},"ts_unix":{},"checkpoint":{},"games":{},"sp_games":{},"lg_games":{},"decisions":{},"trainable_decisions":{},"updates":{},"opt_step":{},"eff_lr":{:.8g},"grad_norm":{:.6f},"grad_norm_mean":{:.6f},"grad_norm_max":{:.6f},"grad_clip_frac":{:.6f},"grad_norm_enc_mean":{:.6f},"grad_norm_actor_mean":{:.6f},"grad_norm_critic_mean":{:.6f},"policy_loss":{:.6f},"value_loss":{:.6f},"entropy":{:.6f},"approx_kl":{:.6f},"clip_fraction":{:.6f},"clip_hi_frac":{:.6f},"clip_lo_frac":{:.6f},"ratio_min":{:.6f},"ratio_max":{:.6f},"nonfinite_skips":{},"critic_only":{},"lambda":{:.4f},"kl_coef":{:.6f},"kl_loss_coef":{:.6f},"chord_coef":{:.6f},"saved_ckpt":{})",
        generation,
        unix_epoch_seconds(),
        json_escape(out_path.string()),
        games,
        m.sp_games,
        m.lg_games,
        n_dec,
        trainable_one_epoch,
        m.total_updates,
        m.opt_step,
        m.eff_lr,
        m.grad_norm,
        m.grad_norm_mean,
        m.grad_norm_max,
        m.grad_clip_frac,
        m.grad_norm_enc_mean,
        m.grad_norm_actor_mean,
        m.grad_norm_critic_mean,
        pol_loss,
        val_loss,
        ent,
        kl,
        clip_frac,
        clip_hi_frac,
        clip_lo_frac,
        m.ratio_min,
        m.ratio_max,
        m.total_skips,
        m.critic_only ? "true" : "false",
        static_cast<double>(m.effective_lambda),
        static_cast<double>(m.cur_kl_coef),
        static_cast<double>(m.cur_kl_loss_coef),
        static_cast<double>(m.cur_chord_coef),
        m.saved_ckpt ? "true" : "false"
    );
    if (m.has_ep0_stats) {
        std::print(
            R"(,"ep0_approx_kl":{:.6f},"ep0_clip_frac":{:.6f},"ep0_init_kl":{:.6f})",
            m.ep0_approx_kl,
            m.ep0_clip_frac,
            m.ep0_init_kl
        );
    }
    if (m.has_ep1_stats) {
        std::print(
            R"(,"ep1_approx_kl":{:.6f},"ep1_clip_frac":{:.6f})",
            m.ep1_approx_kl,
            m.ep1_clip_frac
        );
    }
    if (m.has_adv_stats) {
        std::print(
            R"(,"critic_ev":{:.6f},"actor_kept_frac":{:.6f},"adv_mean":{:.6f},"adv_std":{:.6f},"critic_w_min":{:.4f},"critic_w_max":{:.4f},"actor_total":{},"actor_kept":{})",
            m.critic_ev,
            m.actor_kept_frac,
            m.adv_mean,
            m.adv_std,
            m.critic_weight_min,
            m.critic_weight_max,
            m.actor_total,
            m.actor_kept
        );
    }
    if (m.has_regime_stats) {
        std::print(
            R"(,"sp_adv_mean":{:.6f},"sp_adv_std":{:.6f},"lg_adv_mean":{:.6f},"lg_adv_std":{:.6f},"sp_critic_bias":{:.6f},"lg_critic_bias":{:.6f})",
            m.sp_adv_mean,
            m.sp_adv_std,
            m.lg_adv_mean,
            m.lg_adv_std,
            m.sp_critic_bias,
            m.lg_critic_bias
        );
    }
    if (m.has_anchor_kl) {
        std::print(R"(,"anchor_kl":{:.6f})", m.anchor_kl);
    }
    if (m.has_exact_anchor_kl && m.total_actor_rows > 0U) {
        const double inv_a = 1.0 / static_cast<double>(m.total_actor_rows);
        const double exact_akl = m.sum_exact_kl * inv_a;
        const double gt01 = m.sum_exact_kl_gt01 * inv_a;
        const double gt05 = m.sum_exact_kl_gt05 * inv_a;
        std::print(
            R"(,"exact_anchor_kl":{:.6f},"exact_anchor_kl_gt01":{:.6f},"exact_anchor_kl_gt05":{:.6f},"exact_anchor_kl_max":{:.6f})",
            exact_akl,
            gt01,
            gt05,
            m.max_exact_kl
        );
    }
    if (m.fp8_diag.valid) {
        const auto& fd = m.fp8_diag;
        std::print(
            R"(,"fp8":{{"e4m3_scale_min":{:.8g},"e4m3_scale_max":{:.8g},"e4m3_sat_ratio_max":{:.6f},"e4m3_sat_slots":{},"e4m3_active_slots":{},"e5m2_scale_min":{:.8g},"e5m2_scale_max":{:.8g},"e5m2_sat_ratio_max":{:.6f},"e5m2_active_slots":{},"rollout_scale_rel_diff_max":{:.6f},"nonfinite_slots":{}}})",
            fd.e4m3_scale_min,
            fd.e4m3_scale_max,
            fd.e4m3_sat_ratio_max,
            fd.e4m3_sat_slots,
            fd.e4m3_active_slots,
            fd.e5m2_scale_min,
            fd.e5m2_scale_max,
            fd.e5m2_sat_ratio_max,
            fd.e5m2_active_slots,
            fd.rollout_scale_rel_diff_max,
            fd.nonfinite_slots
        );
    }
    if (m.has_diag) {
        print_diag_json(m.diag);
    }
    if (m.has_league) {
        std::print(
            R"(,"league_opponent":{},"league_delta_pt_10d":{:.6f},"league_delta_pt_7d":{:.6f},"league_mean_rank":{:.6f},"league_placements":[{},{},{},{}],"league_turns":{},"league_decisions":{})",
            json_escape(m.league_opp),
            m.league_delta_pt_10d,
            m.league_delta_pt_7d,
            m.league_mean_rank,
            m.league_placements[0],
            m.league_placements[1],
            m.league_placements[2],
            m.league_placements[3],
            m.league_turns,
            m.league_decisions
        );
        if (m.has_league_dstar) {
            std::print(R"(,"league_d_star":{:.6f})", m.league_d_star);
        }
    }
    if (m.chord_ce >= 0.0) {
        std::print(
            R"(,"chord_ce":{:.6f},"chord_value_loss":{:.6f},"chord_skips":{},"chord_grad_norm":{:.6f})",
            m.chord_ce,
            m.chord_value_loss,
            m.chord_skips,
            m.chord_grad_norm
        );
    }
    if (telemetry) {
        print_telemetry_json(m.total_val_rows, n_dec, timings);
    }
    std::println("}}");
    (void)std::fflush(stdout);
}

void print_ppo_anchor_eval_json(
    std::uint64_t generation,
    std::uint32_t opt_step,
    const std::filesystem::path& opp_path,
    const hydra3::EvalResult& res,
    bool is_best,
    double best_delta_pt_10d
) {
    std::print(
        R"({{"event":"ppo_eval_anchor","ts_unix":{},"generation":{},"opt_step":{},"opponent":{},"wall_blocks":{},"completed_hanchan":{},"candidate_mean_rank":{:.6f},"rank_by_focal_seat":[{:.6f},{:.6f},{:.6f},{:.6f}],"placements_first_to_fourth":[{},{},{},{}],"rank_delta":{:.6f},"ci_95":)",
        unix_epoch_seconds(),
        generation,
        opt_step,
        json_escape(opp_path.string()),
        res.wall_blocks,
        res.completed_hanchan,
        res.candidate_mean_rank,
        res.rank_by_focal_seat[0],
        res.rank_by_focal_seat[1],
        res.rank_by_focal_seat[2],
        res.rank_by_focal_seat[3],
        res.placements_first_to_fourth[0],
        res.placements_first_to_fourth[1],
        res.placements_first_to_fourth[2],
        res.placements_first_to_fourth[3],
        res.rank_delta
    );
    if (res.has_ci) {
        std::print("[{:.6f},{:.6f}]", res.ci_low, res.ci_high);
    } else {
        std::print("null");
    }
    std::print(R"(,"d_star_phoenix":)");
    if (res.has_d_star) {
        std::print("{:.6f}", res.d_star_phoenix);
    } else {
        std::print("null");
    }
    std::print(R"(,"d_star_ci_95":)");
    if (res.has_d_star_ci) {
        std::print("[{:.6f},{:.6f}]", res.d_star_ci_low, res.d_star_ci_high);
    } else {
        std::print("null");
    }
    std::print(
        R"(,"p4_zero_replicates":{},"delta_pt_7d":{:.6f},"delta_pt_9d":{:.6f},"delta_pt_10d":{:.6f},"pt10_ci_95":)",
        res.p4_zero_replicates,
        res.delta_pt_7d,
        res.delta_pt_9d,
        res.delta_pt_10d
    );
    if (res.has_pt10_ci) {
        std::print("[{:.6f},{:.6f}]", res.pt10_ci_low, res.pt10_ci_high);
    } else {
        std::print("null");
    }
    if (res.has_combat) {
        std::print(
            R"(,"combat":{{"cand_mean_score":{:.2f},"ref_mean_score":{:.2f},"cand_bust_rate":{:.6f},"ref_bust_rate":{:.6f},"cand_ron_per_game":{:.6f},"ref_ron_per_game":{:.6f},"cand_tsumo_per_game":{:.6f},"ref_tsumo_per_game":{:.6f},"cand_houjuu_per_game":{:.6f},"ref_houjuu_per_game":{:.6f},"cand_riichi_rate":{:.6f},"ref_riichi_rate":{:.6f},"cand_call_rate":{:.6f},"ref_call_rate":{:.6f},"cand_tedashi_frac":{:.6f},"ref_tedashi_frac":{:.6f}}})",
            res.cand_mean_score,
            res.ref_mean_score,
            res.cand_bust_rate,
            res.ref_bust_rate,
            res.cand_ron_per_game,
            res.ref_ron_per_game,
            res.cand_tsumo_per_game,
            res.ref_tsumo_per_game,
            res.cand_houjuu_per_game,
            res.ref_houjuu_per_game,
            res.cand_riichi_rate,
            res.ref_riichi_rate,
            res.cand_call_rate,
            res.ref_call_rate,
            res.cand_tedashi_frac,
            res.ref_tedashi_frac
        );
    }
    std::println(
        R"(,"is_best":{},"best_delta_pt_10d":{:.6f},"elapsed_ms":{:.2f}}})",
        is_best ? "true" : "false",
        best_delta_pt_10d,
        res.elapsed_ms
    );
    (void)std::fflush(stdout);
}

void print_ppo_val_bc_json(
    std::uint64_t generation,
    std::uint32_t opt_step,
    const BcEvalResult& ev
) {
    std::println(
        R"({{"event":"ppo_val_bc","ts_unix":{},"generation":{},"opt_step":{},"val_decisions":{},"val_ce":{:.6f},"val_top1":{:.6f},"val_top3":{:.6f},"val_entropy":{:.6f},"val_discard_ce":{:.6f},"val_discard_top1":{:.6f},"val_discard_top3":{:.6f},"val_discard_n":{},"val_call_ce":{:.6f},"val_call_top1":{:.6f},"val_call_f1":{:.6f},"val_call_prec":{:.6f},"val_call_rec":{:.6f},"val_call_n":{},"val_riichi_ce":{:.6f},"val_riichi_top1":{:.6f},"val_riichi_f1":{:.6f},"val_riichi_prec":{:.6f},"val_riichi_rec":{:.6f},"val_riichi_n":{},"val_value_loss":{:.6f},"val_brier":{:.6f},"val_value_top1":{:.6f},"val_p_mean":[{:.5f},{:.5f},{:.5f},{:.5f}],"val_mean_conf":{:.6f},"val_overconf":{:.6f},"val_logit_std":{:.6f},"val_logit_range":{:.6f},"val_ms":{:.2f}}})",
        unix_epoch_seconds(),
        generation,
        opt_step,
        ev.decisions,
        ev.ce_loss,
        ev.top1_acc,
        ev.top3_acc,
        ev.entropy,
        ev.discard_ce,
        ev.discard_top1,
        ev.discard_top3,
        ev.discard_n,
        ev.call_ce,
        ev.call_top1,
        ev.call_f1,
        ev.call_prec,
        ev.call_rec,
        ev.call_n,
        ev.riichi_ce,
        ev.riichi_top1,
        ev.riichi_f1,
        ev.riichi_prec,
        ev.riichi_rec,
        ev.riichi_n,
        ev.value_loss,
        ev.value_brier,
        ev.value_top1,
        ev.value_p_mean[0],
        ev.value_p_mean[1],
        ev.value_p_mean[2],
        ev.value_p_mean[3],
        ev.mean_conf,
        ev.mean_conf - ev.top1_acc,
        ev.logit_std,
        ev.logit_range,
        ev.elapsed_ms
    );
    (void)std::fflush(stdout);
}

std::size_t read_manifest_val_count(const std::filesystem::path& path) {
    if (path.empty() || !std::filesystem::is_regular_file(path)) {
        return 0U;
    }
    std::ifstream in(path);
    std::string header;
    if (!std::getline(in, header)) {
        return 0U;
    }
    std::istringstream iss(header);
    std::string magic;
    std::size_t total_files = 0U;
    std::size_t skipped = 0U;
    std::size_t dupes = 0U;
    std::size_t val_len = 0U;
    std::size_t train_len = 0U;
    if ((iss >> magic >> total_files >> skipped >> dupes >> val_len >> train_len) &&
        magic == "H3BC_MANIFEST_V1") {
        return val_len;
    }
    return 0U;
}

float cosine_decay_scalar(
    float hi,
    float lo,
    std::uint64_t gen,
    std::uint64_t total_gens
) noexcept {
    if (total_gens <= 1U || gen == 0U) {
        return hi;
    }
    if (gen >= total_gens - 1U) {
        return lo;
    }
    const double prog = static_cast<double>(gen) / static_cast<double>(total_gens - 1U);
    const double weight = 0.5 * (1.0 + std::cos(std::numbers::pi * prog));
    return lo + (hi - lo) * static_cast<float>(weight);
}

void fill_generation_seeds(
    std::vector<std::uint64_t>& lane_seeds,
    std::uint64_t gen_seed,
    const char* tag,
    int crn_group
) {
    const int n = static_cast<int>(lane_seeds.size());
    for (int g = 0; g < n; ++g) {
        const int key_idx = (crn_group == 4) ? (g / 4) : g;
        lane_seeds[static_cast<std::size_t>(g)] =
            hydra3::derive_seed(gen_seed, tag, static_cast<std::uint64_t>(key_idx));
    }
}

LeaguePool::LeaguePool(
    std::filesystem::path dir,
    const hydra3::PolicyParams* pinned_anchor,
    float anchor_prob
)
    : dir_(std::move(dir)),
      pinned_anchor_(pinned_anchor),
      anchor_prob_(std::clamp(anchor_prob, 0.0F, 1.0F)) {
    rescan();
}

LeaguePool::~LeaguePool() = default;

void LeaguePool::rescan() {
    snapshots_.clear();
    anchor_path_.clear();
    has_anchor_ = (pinned_anchor_ != nullptr);
    if (dir_.empty() || !std::filesystem::exists(dir_) || !std::filesystem::is_directory(dir_)) {
        return;
    }
    for (const auto& entry : std::filesystem::directory_iterator(dir_)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        const std::filesystem::path& p = entry.path();
        if (p.extension() != ".safetensors") {
            continue;
        }
        if (p.filename() == "bc_anchor.safetensors") {
            anchor_path_ = p;
            has_anchor_ = true;
        } else {
            snapshots_.push_back(p);
        }
    }
    std::ranges::sort(snapshots_);
}

bool LeaguePool::empty() const noexcept {
    return !has_anchor_ && snapshots_.empty();
}

const hydra3::PolicyParams* LeaguePool::pick_opponent(
    std::uint64_t seed,
    std::string& chosen_name_out,
    std::uint64_t rotation_idx
) {
    if (empty()) {
        chosen_name_out.clear();
        return nullptr;
    }
    bool pick_anchor = false;
    std::filesystem::path target;
    if (has_anchor_ && !snapshots_.empty()) {
        if (anchor_prob_ >= 0.999F) {
            pick_anchor = true;
        } else if (anchor_prob_ > 0.001F) {
            const auto p = static_cast<double>(anchor_prob_);
            const auto prev = static_cast<std::uint64_t>(
                std::floor(static_cast<double>(rotation_idx) * p + 1e-9)
            );
            const auto next = static_cast<std::uint64_t>(
                std::floor(static_cast<double>(rotation_idx + 1ULL) * p + 1e-9)
            );
            pick_anchor = (next > prev);
        }
        if (!pick_anchor) {
            const std::uint64_t idx =
                hydra3::derive_seed(seed, "league/pick_snap", 0ULL) % snapshots_.size();
            target = snapshots_[static_cast<std::size_t>(idx)];
        }
    } else if (has_anchor_) {
        pick_anchor = true;
    } else {
        const std::uint64_t idx =
            hydra3::derive_seed(seed, "league/pick_snap", 0ULL) % snapshots_.size();
        target = snapshots_[static_cast<std::size_t>(idx)];
    }

    if (pick_anchor) {
        if (pinned_anchor_ != nullptr) {
            chosen_name_out = anchor_path_.empty() ? std::string("bc_anchor.safetensors")
                                                   : anchor_path_.filename().string();
            return pinned_anchor_;
        }
        target = anchor_path_;
    }

    chosen_name_out = target.filename().string();
    if (cached_params_ != nullptr && cached_path_ == target) {
        return cached_params_.get();
    }
    cached_params_ = hydra3::load_checkpoint_v2_new(target);
    cached_path_ = std::move(target);
    return cached_params_.get();
}

}  // namespace hydra3::cli
