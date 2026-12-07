#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "cli_common.hpp"

namespace hydra3::cli {

namespace {

bool try_parse_ppo_core_opt(
    const std::vector<std::string>& args,
    std::size_t& i,
    std::string_view a,
    PpoOptions& opt
) {
    if (a == "--games") {
        opt.games = parse_pos_int(require_arg(args, i, "--games"), "--games");
    } else if (a == "--generations") {
        opt.generations = parse_pos_int(require_arg(args, i, "--generations"), "--generations");
    } else if (a == "--epochs") {
        opt.epochs = parse_pos_int(require_arg(args, i, "--epochs"), "--epochs");
    } else if (a == "--minibatch") {
        opt.minibatch = parse_pos_int(require_arg(args, i, "--minibatch"), "--minibatch");
    } else if (a == "--grad-accum") {
        opt.grad_accum = parse_pos_int(require_arg(args, i, "--grad-accum"), "--grad-accum");
    } else if (a == "--lr") {
        opt.lr = parse_pos_float(require_arg(args, i, "--lr"), "--lr");
    } else if (a == "--min-lr") {
        opt.min_lr = parse_nonneg_float(require_arg(args, i, "--min-lr"), "--min-lr");
    } else if (a == "--enc-lr-scale") {
        opt.enc_lr_scale =
            parse_nonneg_float(require_arg(args, i, "--enc-lr-scale"), "--enc-lr-scale");
    } else if (a == "--warmup-steps") {
        opt.warmup_steps = static_cast<std::uint32_t>(
            parse_u64(require_arg(args, i, "--warmup-steps"), "--warmup-steps")
        );
    } else if (a == "--total-steps") {
        opt.total_steps = static_cast<std::uint32_t>(
            parse_u64(require_arg(args, i, "--total-steps"), "--total-steps")
        );
    } else if (a == "--beta2") {
        opt.beta2 = parse_pos_float(require_arg(args, i, "--beta2"), "--beta2");
        if (opt.beta2 >= 1.0F) {
            throw std::invalid_argument("--beta2 must be < 1.0");
        }
    } else if (a == "--weight-decay") {
        opt.weight_decay =
            parse_nonneg_float(require_arg(args, i, "--weight-decay"), "--weight-decay");
    } else if (a == "--anchor-wd") {
        opt.anchor_wd = parse_nonneg_float(require_arg(args, i, "--anchor-wd"), "--anchor-wd");
    } else if (a == "--max-grad-norm") {
        opt.max_grad_norm =
            parse_nonneg_float(require_arg(args, i, "--max-grad-norm"), "--max-grad-norm");
    } else if (a == "--precision") {
        const CliPrecision prec = parse_precision_mode(require_arg(args, i, "--precision"));
        opt.precision_str = std::string(cli_precision_name(prec));
        opt.use_fp8 = (prec == CliPrecision::Fp8);
    } else if (a == "--seed") {
        opt.seed = parse_u64(require_arg(args, i, "--seed"), "--seed");
    } else if (a == "--tables") {
        opt.tables_dir = std::string(require_arg(args, i, "--tables"));
    } else if (a == "--record") {
        opt.record_path = require_arg(args, i, "--record");
    } else if (a == "--save-every") {
        opt.save_every = parse_pos_int(require_arg(args, i, "--save-every"), "--save-every");
    } else if (a == "--reset-opt") {
        opt.reset_opt = true;
    } else if (a == "--telemetry") {
        opt.telemetry = true;
    } else if (a == "-v" || a == "--verbose") {
        opt.verbose = true;
        opt.telemetry = true;
    } else if (a == "--run-id") {
        opt.run_id = std::string(require_arg(args, i, "--run-id"));
    } else if (a == "--phase-idx") {
        opt.phase_idx = static_cast<std::uint32_t>(
            parse_u64(require_arg(args, i, "--phase-idx"), "--phase-idx")
        );
    } else {
        return false;
    }
    return true;
}

bool try_parse_ppo_rl_opt(
    const std::vector<std::string>& args,
    std::size_t& i,
    std::string_view a,
    PpoOptions& opt
) {
    if (a == "--lambda") {
        opt.ppo_lambda = parse_pos_float(require_arg(args, i, "--lambda"), "--lambda");
    } else if (a == "--ppo-clip") {
        opt.ppo_clip = parse_pos_float(require_arg(args, i, "--ppo-clip"), "--ppo-clip");
    } else if (a == "--value-coef") {
        opt.value_coef = parse_nonneg_float(require_arg(args, i, "--value-coef"), "--value-coef");
    } else if (a == "--entropy-coef") {
        opt.entropy_coef =
            parse_nonneg_float(require_arg(args, i, "--entropy-coef"), "--entropy-coef");
    } else if (a == "--critic-detach-enc") {
        opt.critic_detach_enc = true;
    } else if (a == "--critic-warmup-gens") {
        opt.critic_warmup_gens = static_cast<int>(
            parse_u64(require_arg(args, i, "--critic-warmup-gens"), "--critic-warmup-gens")
        );
    } else if (a == "--critic-warmup-lr") {
        opt.critic_warmup_lr =
            parse_nonneg_float(require_arg(args, i, "--critic-warmup-lr"), "--critic-warmup-lr");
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
    } else if (a == "--dinkelbach-adaptive") {
        opt.dinkelbach_adaptive = true;
    } else if (a == "--lambda-min") {
        opt.lambda_min = parse_pos_float(require_arg(args, i, "--lambda-min"), "--lambda-min");
    } else if (a == "--lambda-max") {
        opt.lambda_max = parse_pos_float(require_arg(args, i, "--lambda-max"), "--lambda-max");
    } else if (a == "--lambda-ema") {
        opt.lambda_ema = parse_pos_float(require_arg(args, i, "--lambda-ema"), "--lambda-ema");
    } else {
        return false;
    }
    return true;
}

bool try_parse_ppo_league_chord_opt(
    const std::vector<std::string>& args,
    std::size_t& i,
    std::string_view a,
    PpoOptions& opt
) {
    if (a == "--league-dir") {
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
    } else if (a == "--league-rotate-every") {
        opt.league_rotate_every =
            parse_pos_int(require_arg(args, i, "--league-rotate-every"), "--league-rotate-every");
    } else if (a == "--snapshot-every") {
        opt.snapshot_every = static_cast<int>(
            parse_u64(require_arg(args, i, "--snapshot-every"), "--snapshot-every")
        );
    } else if (a == "--opp-greedy") {
        opt.opp_greedy = true;
    } else if (a == "--league-opp-fp8") {
        opt.league_opp_fp8 = true;
    } else if (a == "--chord-bc-dir") {
        opt.chord_bc_dir = require_arg(args, i, "--chord-bc-dir");
    } else if (a == "--chord-dirs") {
        opt.chord_dirs_csv = std::string(require_arg(args, i, "--chord-dirs"));
    } else if (a == "--chord-manifest") {
        opt.chord_manifest = require_arg(args, i, "--chord-manifest");
    } else if (a == "--chord-tenhou-00a9-only") {
        opt.chord_tenhou_00a9_only = true;
    } else if (a == "--chord-workers") {
        opt.chord_workers =
            parse_pos_int(require_arg(args, i, "--chord-workers"), "--chord-workers");
    } else if (a == "--chord-coef") {
        opt.chord_coef = parse_nonneg_float(require_arg(args, i, "--chord-coef"), "--chord-coef");
    } else if (a == "--chord-min-coef") {
        opt.chord_min_coef =
            parse_nonneg_float(require_arg(args, i, "--chord-min-coef"), "--chord-min-coef");
    } else if (a == "--chord-value-coef") {
        opt.chord_value_coef =
            parse_nonneg_float(require_arg(args, i, "--chord-value-coef"), "--chord-value-coef");
    } else if (a == "--chord-decisions") {
        opt.chord_decisions = static_cast<std::size_t>(
            parse_pos_int(require_arg(args, i, "--chord-decisions"), "--chord-decisions")
        );
    } else if (a == "--chord-no-parabolic") {
        opt.chord_parabolic = false;
    } else {
        return false;
    }
    return true;
}

bool try_parse_ppo_eval_opt(
    const std::vector<std::string>& args,
    std::size_t& i,
    std::string_view a,
    PpoOptions& opt
) {
    if (a == "--best-out") {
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
    } else if (a == "--eval-seed-val") {
        opt.eval_seed_val = parse_u64(require_arg(args, i, "--eval-seed-val"), "--eval-seed-val");
    } else if (a == "--eval-audit-blocks") {
        opt.eval_audit_blocks = static_cast<int>(
            parse_u64(require_arg(args, i, "--eval-audit-blocks"), "--eval-audit-blocks")
        );
    } else if (a == "--eval-prev-best") {
        opt.eval_prev_best = require_arg(args, i, "--eval-prev-best");
    } else if (a == "--eval-ladder") {
        opt.eval_ladder = std::string(require_arg(args, i, "--eval-ladder"));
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
    } else {
        return false;
    }
    return true;
}

}  // namespace

PpoOptions parse_ppo_options(const std::vector<std::string>& args) {
    PpoOptions opt{};
    opt.raw_argv = args;
    for (std::size_t i = 1U; i < args.size(); ++i) {
        const std::string_view a = args[i];
        if (try_parse_ppo_core_opt(args, i, a, opt) || try_parse_ppo_rl_opt(args, i, a, opt) ||
            try_parse_ppo_league_chord_opt(args, i, a, opt) ||
            try_parse_ppo_eval_opt(args, i, a, opt)) {
            continue;
        }
        if (a.starts_with('-')) {
            throw std::invalid_argument("unknown ppo option: " + std::string(a));
        }
        if (opt.init_path.empty()) {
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

}  // namespace hydra3::cli
