#include <stdexcept>
#include <string>
#include <vector>

#include "cli_ppo_v72_internal.hpp"

namespace hydra3::v72::cli_ppo_v72_detail {

bool parse_ppo_core_opt(
    const std::string& a,
    const std::vector<std::string>& args,
    std::size_t& i,
    V72RlConfig& cfg
) {
    auto need = [&] -> const std::string& {
        if (i + 1U >= args.size()) {
            throw std::invalid_argument("ppo-v72: missing value for " + a);
        }
        return args[++i];
    };
    if (parse_ppo_opt_hyper_flags(a, args, i, cfg)) {
        return true;
    }
    if (a == "--init-actor") {
        cfg.init_actor_ckpt = need();
    } else if (a == "--from-scratch") {
        cfg.from_scratch = true;
        if (cfg.init_actor_ckpt.empty()) {
            cfg.init_actor_ckpt = "__scratch__";
        }
        cfg.kl_bc_beta = 0.0F;
        cfg.actor_anchor_wd = 0.0F;
    } else if (a == "--init-privq") {
        cfg.init_privq_ckpt = need();
    } else if (a == "--init-actor-ema") {
        cfg.init_actor_ema_ckpt = need();
    } else if (a == "--init-actor-eval-ema") {
        cfg.init_actor_eval_ema_ckpt = need();
    } else if (a == "--init-privq-ema") {
        cfg.init_privq_ema_ckpt = need();
    } else if (a == "--resume-opt-state") {
        cfg.resume_opt_state_path = need();
    } else if (a == "--out-dir") {
        cfg.out_dir = need();
    } else if (a == "--assets-dir") {
        cfg.assets_dir = need();
    } else if (a == "--arch") {
        cfg.arch = need();
    } else if (a == "--critic-arch") {
        cfg.critic_arch = need();
    } else if (a == "--gens") {
        cfg.gens = std::stoi(need());
    } else if (a == "--start-gen") {
        cfg.start_gen = std::stoi(need());
    } else if (a == "--games") {
        cfg.games = std::stoi(need());
    } else if (a == "--horizon") {
        cfg.horizon = std::stoi(need());
    } else if (a == "--ppo-epochs") {
        cfg.ppo_epochs = std::stoi(need());
    } else if (a == "--critic-epochs") {
        cfg.critic_epochs = std::stoi(need());
    } else if (a == "--minibatch-steps") {
        cfg.minibatch_steps = std::stoi(need());
    } else if (a == "--rollout-accum") {
        cfg.rollout_accum = std::stoi(need());
    } else if (a == "--critic-replay-gens") {
        cfg.critic_replay_gens = std::stoi(need());
    } else if (a == "--critic-replay-passes") {
        cfg.critic_replay_passes = std::stoi(need());
    } else if (a == "--alpha-q-start") {
        cfg.alpha_q_start = std::stof(need());
    } else if (a == "--alpha-q-end") {
        cfg.alpha_q_end = std::stof(need());
    } else if (a == "--alpha-q-warmup") {
        cfg.alpha_q_warmup_gens = std::stoi(need());
    } else if (a == "--critic-warmup") {
        cfg.critic_warmup_gens = std::stoi(need());
    } else if (a == "--critic-warmup-lr") {
        cfg.critic_warmup_lr = std::stof(need());
    } else if (a == "--privq-ema-beta") {
        cfg.privq_ema_beta = std::stof(need());
    } else if (a == "--gate-alpha-q") {
        cfg.gate_alpha_q_on_calib = true;
    } else if (a == "--calib-min-sign") {
        cfg.calib_min_sign = std::stof(need());
    } else if (a == "--clip-lo") {
        cfg.clip_lo = std::stof(need());
    } else if (a == "--clip-hi") {
        cfg.clip_hi = std::stof(need());
    } else if (a == "--decay-clip") {
        cfg.decay_clip = true;
    } else if (a == "--no-decay-clip") {
        cfg.decay_clip = false;
    } else if (a == "--adv-fixed-scale") {
        cfg.adv_fixed_scale = std::stof(need());
    } else if (a == "--kl-ema" || a == "--kl-ema-beta") {
        cfg.kl_ema_beta = std::stof(need());
    } else if (a == "--kl-ema-forward") {
        cfg.kl_ema_forward = true;
    } else if (a == "--no-kl-ema-forward") {
        cfg.kl_ema_forward = false;
    } else if (a == "--kl-bc") {
        cfg.kl_bc_beta = std::stof(need());
    } else if (a == "--ent-scale") {
        cfg.ent_scale = std::stof(need());
    } else if (a == "--ent-scale-end") {
        cfg.ent_scale_end = std::stof(need());
    } else if (a == "--rollout-temp") {
        cfg.rollout_temp = std::stof(need());
    } else if (a == "--ema-beta") {
        cfg.ema_beta = std::stof(need());
    } else if (a == "--eval-ema-beta") {
        cfg.eval_ema_beta = std::stof(need());
    } else if (a == "--ref-reset-every") {
        cfg.ref_reset_every = std::stoi(need());
    } else {
        return false;
    }
    return true;
}

bool parse_ppo_frontier_opt(
    const std::string& a,
    const std::vector<std::string>& args,
    std::size_t& i,
    V72RlConfig& cfg
) {
    auto need = [&] -> const std::string& {
        if (i + 1U >= args.size()) {
            throw std::invalid_argument("ppo-v72: missing value for " + a);
        }
        return args[++i];
    };
    if (a == "--uma-lambda") {
        cfg.uma_lambda = std::stof(need());
    } else if (a == "--gamma") {
        cfg.gamma = std::stof(need());
    } else if (a == "--gae-lambda") {
        cfg.gae_lambda = std::stof(need());
    } else if (a == "--kl-old" || a == "--kl-old-beta") {
        cfg.kl_old_beta = std::stof(need());
    } else if (a == "--kl-unif" || a == "--kl-unif-start") {
        cfg.kl_unif_beta = std::stof(need());
    } else if (a == "--kl-unif-end") {
        cfg.kl_unif_end = std::stof(need());
    } else if (a == "--q-rk4-weight") {
        cfg.q_rk4_weight = std::stof(need());
    } else if (a == "--q-mse-weight") {
        cfg.q_mse_weight = std::stof(need());
    } else if (a == "--use-muon") {
        cfg.use_muon = true;
    } else if (a == "--no-muon") {
        cfg.use_muon = false;
    } else if (a == "--muon-lr-ratio") {
        cfg.muon_lr_ratio = std::stof(need());
    } else if (a == "--muon-wd") {
        cfg.muon_wd = std::stof(need());
    } else if (a == "--critic-muon-wd") {
        cfg.critic_muon_wd = std::stof(need());
    } else if (a == "--bf16-ns") {
        cfg.bf16_ns = true;
    } else if (a == "--no-bf16-ns") {
        cfg.bf16_ns = false;
    } else if (a == "--ns-mode") {
        const std::string& m = need();
        if (m != "polar5" && m != "polar" && m != "pion" && m != "pion32" && m != "pion23") {
            throw std::invalid_argument("ppo-v72: --ns-mode must be polar5|pion|pion32|pion23");
        }
        cfg.ns_mode = m;
    } else if (a == "--enable-hyperball") {
        cfg.enable_hyperball = true;
    } else if (a == "--no-enable-hyperball") {
        cfg.enable_hyperball = false;
    } else if (a == "--utility-mode") {
        cfg.utility_mode = v72_utility_mode_from_name(need());
    } else if (a == "--dist-q-rank4") {
        cfg.dist_q_rank4 = true;
    } else if (a == "--use-q-boost") {
        cfg.use_q_boost = true;
    } else if (a == "--no-q-boost") {
        cfg.use_q_boost = false;
    } else if (a == "--dr-control-variate") {
        cfg.dr_control_variate = true;
    } else if (a == "--score-shaping") {
        cfg.score_shaping_weight = std::stof(need());
    } else if (a == "--fork-audit-prob") {
        cfg.fork_audit_prob = std::stof(need());
    } else if (a == "--fork-max-count") {
        cfg.fork_max_count = std::stoi(need());
    } else if (a == "--fork-horizon") {
        cfg.fork_horizon = std::stoi(need());
    } else if (a == "--fork-pair-weight") {
        cfg.fork_pair_weight = std::stof(need());
    } else if (a == "--fork-dr-contrast") {
        cfg.fork_apply_dr_contrast = true;
    } else if (a == "--regret-head") {
        cfg.regret_head = true;
    } else if (a == "--regret-weight") {
        cfg.regret_weight = std::stof(need());
    } else if (a == "--regret-gauge-weight") {
        cfg.regret_gauge_weight = std::stof(need());
    } else if (a == "--regret-huber-delta") {
        cfg.regret_huber_delta = std::stof(need());
    } else if (a == "--regret-use-for-dr") {
        cfg.regret_head = true;
        cfg.regret_use_for_dr = true;
    } else if (a == "--regret-dr-blend") {
        cfg.regret_dr_blend = std::stof(need());
        if (cfg.regret_dr_blend > 0.0F) {
            cfg.regret_head = true;
            cfg.regret_use_for_dr = true;
        } else {
            cfg.regret_dr_blend = 0.0F;
            cfg.regret_use_for_dr = false;
        }
    } else if (a == "--tv-critic-slots") {
        cfg.tv_critic_slots = std::stoi(need());
    } else if (a == "--tv-critic-cap") {
        cfg.tv_critic_cap = std::stoi(need());
    } else if (a == "--tv-critic-passes") {
        cfg.tv_critic_passes = std::stoi(need());
    } else if (a == "--tv-critic-weight") {
        cfg.tv_critic_weight = std::stof(need());
    } else if (a == "--tv-c-scale" || a == "--tv-c-train") {
        cfg.tv_c_scale = std::stof(need());
    } else if (a == "--tv-p-calib") {
        cfg.tv_p_calib = std::stof(need());
    } else if (a == "--bc-transfer-to-ema") {
        cfg.bc_transfer_to_ema = true;
    } else if (a == "--bc-transfer-max") {
        cfg.bc_transfer_max = std::stof(need());
    } else if (a == "--kl-bc-decay-gens") {
        cfg.kl_bc_decay_gens = std::stoi(need());
    } else if (a == "--search-distill-every") {
        cfg.search_distill_every = std::stoi(need());
    } else if (a == "--search-distill-frac") {
        cfg.search_distill_frac = std::stof(need());
    } else if (a == "--search-distill-weight") {
        cfg.search_distill_weight = std::stof(need());
    } else if (a == "--search-distill-tau") {
        cfg.search_distill_tau = std::stof(need());
    } else {
        return false;
    }
    return true;
}

}  // namespace hydra3::v72::cli_ppo_v72_detail
