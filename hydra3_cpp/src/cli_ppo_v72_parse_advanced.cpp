#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "cli_ppo_v72_internal.hpp"

namespace hydra3::v72::cli_ppo_v72_detail {

bool parse_ppo_vr_opt(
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
    if (a == "--multi-lambda") {
        cfg.multi_lambda = true;
    } else if (a == "--league-ckpts") {
        const std::string& csv = need();
        std::size_t pos = 0U;
        while (pos < csv.size()) {
            const std::size_t comma = csv.find(',', pos);
            const std::size_t len =
                (comma == std::string::npos) ? (csv.size() - pos) : (comma - pos);
            if (len > 0U) {
                cfg.league_ckpts.push_back(csv.substr(pos, len));
            }
            if (comma == std::string::npos) {
                break;
            }
            pos = comma + 1U;
        }
    } else if (a == "--league-balanced-tables") {
        cfg.league_balanced_tables = true;
    } else if (a == "--league-1v3-frac") {
        cfg.league_1v3_frac = std::stof(need());
    } else if (a == "--league-self-frac") {
        cfg.league_self_frac = std::stof(need());
    } else if (a == "--log-every") {
        cfg.log_every = std::stoi(need());
    } else if (a == "--save-every") {
        cfg.save_every = std::stoi(need());
    } else if (a == "--eval-every") {
        cfg.eval_every = std::stoi(need());
    } else if (a == "--gpus") {
        cfg.gpus = std::stoi(need());
    } else if (a == "--seed") {
        cfg.seed = std::stoull(need());
    } else if (a == "--privq-factorization-a") {
        cfg.privq_factorization_a = true;
    } else if (a == "--live-vpi") {
        cfg.live_vpi = true;
    } else if (a == "--unify-trunc-head") {
        cfg.unify_trunc_head = true;
    } else if (a == "--no-unify-trunc-head") {
        cfg.unify_trunc_head = false;
    } else if (a == "--qboost-4seat") {
        cfg.qboost_4seat = true;
        cfg.dist_q_rank4 = true;
    } else if (a == "--adaptive-dr-cstar") {
        cfg.adaptive_dr_cstar = true;
    } else if (a == "--no-adaptive-dr-cstar") {
        cfg.adaptive_dr_cstar = false;
    } else if (a == "--kuba-baseline") {
        cfg.kuba_baseline = true;
    } else if (a == "--fix-qmse-jacobian") {
        cfg.fix_qmse_jacobian = true;
    } else if (a == "--bench-grad-snr") {
        cfg.bench_grad_snr = std::stoi(need());
    } else if (a == "--aivat-in-rl") {
        cfg.aivat_in_rl = true;
    } else if (a == "--imag-deal-m") {
        cfg.imag_deal_m = std::stoi(need());
        if (cfg.imag_deal_m < 0) {
            throw std::invalid_argument("ppo-v72: --imag-deal-m must be >= 0");
        }
    } else {
        return false;
    }
    return true;
}

std::vector<float> parse_csv_floats(
    const std::string& flag,
    const std::string& csv,
    std::size_t n
) {
    std::vector<float> out;
    std::size_t pos = 0U;
    while (pos <= csv.size()) {
        const std::size_t comma = csv.find(',', pos);
        const std::string tok =
            (comma == std::string::npos) ? csv.substr(pos) : csv.substr(pos, comma - pos);
        if (!tok.empty()) {
            const float val = std::stof(tok);
            if (!std::isfinite(val)) {
                std::string msg = "ppo-v72: non-finite value in ";
                msg += flag;
                msg += ": ";
                msg += csv;
                throw std::invalid_argument(msg);
            }
            out.push_back(val);
        }
        if (comma == std::string::npos) {
            break;
        }
        pos = comma + 1U;
    }
    if (out.size() != n) {
        throw std::invalid_argument(
            "ppo-v72: " + flag + " requires exactly " + std::to_string(n) +
            " comma-separated floats, got '" + csv + "'"
        );
    }
    return out;
}

bool parse_ppo_v73_arch_opt(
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
    if (a == "--wire-version") {
        const int wv = std::stoi(need());
        if (wv != 6 && wv != 7) {
            throw std::invalid_argument("ppo-v72: --wire-version must be 6 or 7");
        }
        cfg.wire_version = wv;
    } else if (a == "--max-events") {
        const int me = std::stoi(need());
        if (me < 0 || me > kV73MaxEvents) {
            throw std::invalid_argument("ppo-v72: --max-events must be in [0, 96]");
        }
        cfg.max_events = me;
    } else if (a == "--directed-graph-bias") {
        cfg.directed_graph_bias = true;
    } else if (a == "--no-directed-graph-bias") {
        cfg.directed_graph_bias = false;
    } else if (a == "--s3-equiv") {
        cfg.enable_s3_equiv = true;
    } else if (a == "--no-s3-equiv") {
        cfg.enable_s3_equiv = false;
    } else if (a == "--cand-direct") {
        cfg.enable_cand_direct = true;
    } else if (a == "--no-cand-direct") {
        cfg.enable_cand_direct = false;
    } else if (a == "--cand-target-weight") {
        cfg.cand_target_weight = std::stof(need());
    } else if (a == "--actor-rank4-weight") {
        cfg.actor_rank4_weight = std::stof(need());
        if (cfg.actor_rank4_weight >= 0.0F) {
            cfg.skip_actor_value_head = false;
        }
    } else if (a == "--actor-hlgauss-weight") {
        cfg.actor_hlgauss_weight = std::stof(need());
        if (cfg.actor_hlgauss_weight >= 0.0F) {
            cfg.skip_actor_value_head = false;
        }
    } else if (a == "--reading-target-weight") {
        cfg.reading_target_weight = std::stof(need());
    } else if (a == "--reading-target-end") {
        cfg.reading_target_end = std::stof(need());
    } else if (a == "--b1-weight") {
        cfg.b1_weight = std::stof(need());
    } else if (a == "--b2-weight") {
        cfg.b2_weight = std::stof(need());
    } else if (a == "--rank4-weight") {
        cfg.rank4_weight = std::stof(need());
    } else if (a == "--hlgauss-weight") {
        cfg.hlgauss_weight = std::stof(need());
    } else if (a == "--b2-pos-weight") {
        cfg.b2_pos_weight = std::stof(need());
    } else if (a == "--dr-p-gate-p0") {
        cfg.dr_p_gate_p0 = std::stof(need());
    } else if (a == "--q-huber-delta") {
        cfg.q_huber_delta = std::stof(need());
    } else if (a == "--adv-clip") {
        cfg.adv_clip = std::stof(need());
    } else if (a == "--max-grad-norm") {
        cfg.max_grad_norm = std::stof(need());
    } else if (a == "--critic-l2-init-wd") {
        cfg.critic_l2_init_wd = std::stof(need());
    } else if (a == "--actor-l2-init-wd") {
        cfg.actor_l2_init_wd = std::stof(need());
    } else if (a == "--v73-new-layer-lr-mult") {
        cfg.v73_new_layer_lr_mult = std::stof(need());
    } else if (a == "--event-gru-dw-lr-mult") {
        cfg.event_gru_dw_lr_mult = std::stof(need());
    } else {
        return false;
    }
    return true;
}

bool parse_ppo_v73_opt(
    const std::string& a,
    const std::vector<std::string>& args,
    std::size_t& i,
    V72RlConfig& cfg
) {
    if (parse_ppo_v73_arch_opt(a, args, i, cfg)) {
        return true;
    }
    auto need = [&] -> const std::string& {
        if (i + 1U >= args.size()) {
            throw std::invalid_argument("ppo-v72: missing value for " + a);
        }
        return args[++i];
    };
    if (a == "--kl-unif-fwd-cat-weights") {
        const auto w = parse_csv_floats(a, need(), 4U);
        for (std::size_t k = 0U; k < 4U; ++k) {
            if (w[k] < 0.0F) {
                throw std::invalid_argument("ppo-v72: --kl-unif-fwd-cat-weights must be >= 0");
            }
            cfg.kl_unif_fwd_w[k] = w[k];
        }
    } else if (a == "--kl-unif-power") {
        cfg.kl_unif_power = std::stof(need());
    } else if (a == "--kl-unif-fwd-scale-end") {
        cfg.kl_unif_fwd_scale_end = std::stof(need());
    } else if (a == "--kl-riichi-dama-beta") {
        cfg.kl_riichi_dama_beta = std::stof(need());
    } else if (a == "--p-dama-target") {
        cfg.p_dama_target = std::stof(need());
    } else if (a == "--kl-riichi-dama-one-sided") {
        cfg.kl_riichi_dama_one_sided = true;
    } else if (a == "--no-kl-riichi-dama-one-sided") {
        cfg.kl_riichi_dama_one_sided = false;
    } else if (a == "--clip-power") {
        cfg.clip_power = std::stof(need());
    } else if (a == "--clip-min") {
        cfg.clip_min = std::stof(need());
    } else if (a == "--kl-ema-end") {
        cfg.kl_ema_end = std::stof(need());
    } else if (a == "--kl-ema-power") {
        cfg.kl_ema_power = std::stof(need());
    } else if (a == "--wsd-stable-frac") {
        const float sf = std::stof(need());
        if (sf < 0.0F || sf > 1.0F) {
            throw std::invalid_argument("ppo-v72: --wsd-stable-frac must be in [0, 1]");
        }
        cfg.wsd_stable_frac = sf;
    } else if (a == "--enable-edm2-ema") {
        cfg.enable_edm2_ema = true;
    } else if (a == "--no-enable-edm2-ema") {
        cfg.enable_edm2_ema = false;
    } else if (a == "--edm2-sigmas") {
        const auto sig = parse_csv_floats(a, need(), 2U);
        constexpr float kMaxSigma = 0.28867513F;
        if (sig[0] <= 0.0F || sig[0] >= kMaxSigma || sig[1] <= 0.0F || sig[1] >= kMaxSigma ||
            std::fabs(sig[0] - sig[1]) <= 1.0e-7F) {
            throw std::invalid_argument(
                "ppo-v72: --edm2-sigmas values must be distinct and in (0, sqrt(1/12))"
            );
        }
        cfg.edm2_sigma0 = sig[0];
        cfg.edm2_sigma1 = sig[1];
    } else if (a == "--edm2-start-step") {
        cfg.edm2_start_step = std::stoi(need());
        if (cfg.edm2_start_step < 0) {
            throw std::invalid_argument("ppo-v72: --edm2-start-step must be >= 0");
        }
    } else if (a == "--shuffle-mb-ticks") {
        cfg.shuffle_mb_ticks = true;
    } else if (a == "--no-shuffle-mb-ticks") {
        cfg.shuffle_mb_ticks = false;
    } else if (a == "--init-privq-init-ckpt") {
        cfg.init_privq_init_ckpt = need();
    } else if (a == "--init-actor-init-ckpt") {
        cfg.init_actor_init_ckpt = need();
    } else if (a == "--init-actor-edm2-0-ckpt") {
        cfg.init_actor_edm2_0_ckpt = need();
    } else if (a == "--init-actor-edm2-1-ckpt") {
        cfg.init_actor_edm2_1_ckpt = need();
    } else {
        return false;
    }
    return true;
}

bool parse_ppo_wave4_opt(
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
    if (a == "--edm2-snap-every") {
        cfg.edm2_snap_every = std::stoi(need());
        if (cfg.edm2_snap_every < 0) {
            throw std::invalid_argument("ppo-v72: --edm2-snap-every must be >= 0");
        }
    } else if (a == "--edm2-max-snaps") {
        cfg.edm2_max_snaps = std::stoi(need());
        if (cfg.edm2_max_snaps < 1) {
            throw std::invalid_argument("ppo-v72: --edm2-max-snaps must be >= 1");
        }
    } else if (a == "--actor-qpub-rank4-weight") {
        cfg.actor_qpub_rank4_weight = std::stof(need());
        if (cfg.actor_qpub_rank4_weight < 0.0F) {
            throw std::invalid_argument("ppo-v72: --actor-qpub-rank4-weight must be >= 0");
        }
    } else if (a == "--actor-qpub-p0") {
        cfg.actor_qpub_p0 = std::stof(need());
        if (cfg.actor_qpub_p0 < 0.0F) {
            throw std::invalid_argument("ppo-v72: --actor-qpub-p0 must be >= 0");
        }
    } else if (a == "--actor-vh-priv-blend") {
        cfg.actor_vh_priv_blend = std::stof(need());
        if (cfg.actor_vh_priv_blend < 0.0F || cfg.actor_vh_priv_blend > 1.0F) {
            throw std::invalid_argument("ppo-v72: --actor-vh-priv-blend must be in [0, 1]");
        }
    } else if (a == "--imag-deal-anti") {
        cfg.imag_deal_anti = true;
    } else if (a == "--no-imag-deal-anti") {
        cfg.imag_deal_anti = false;
    } else if (a == "--actor-gpa-mu-x") {
        cfg.actor_gpa_mu_x = std::stof(need());
        if (cfg.actor_gpa_mu_x < 0.0F || cfg.actor_gpa_mu_x >= 1.0F) {
            throw std::invalid_argument("ppo-v72: --actor-gpa-mu-x must be in [0, 1)");
        }
    } else if (a == "--actor-gpa-mu-y") {
        cfg.actor_gpa_mu_y = std::stof(need());
        if (cfg.actor_gpa_mu_y < 0.0F || cfg.actor_gpa_mu_y > 1.0F) {
            throw std::invalid_argument("ppo-v72: --actor-gpa-mu-y must be in [0, 1]");
        }
    } else if (a == "--use-hbspo") {
        cfg.use_hbspo = true;
    } else if (a == "--no-use-hbspo") {
        cfg.use_hbspo = false;
    } else if (a == "--hbspo-eps-mult") {
        cfg.hbspo_eps_mult = std::stof(need());
        if (cfg.hbspo_eps_mult <= 0.0F) {
            throw std::invalid_argument("ppo-v72: --hbspo-eps-mult must be > 0");
        }
    } else if (a == "--hbspo-r-max") {
        cfg.hbspo_r_max = std::stof(need());
        if (cfg.hbspo_r_max <= 1.0F) {
            throw std::invalid_argument("ppo-v72: --hbspo-r-max must be > 1");
        }
    } else if (a == "--ema-beta-start") {
        cfg.ema_beta_start = std::stof(need());
        if (cfg.ema_beta_start >= 1.0F) {
            throw std::invalid_argument("ppo-v72: --ema-beta-start must be < 1");
        }
    } else if (a == "--ema-beta-ramp-gens") {
        cfg.ema_beta_ramp_gens = std::stoi(need());
        if (cfg.ema_beta_ramp_gens < 0) {
            throw std::invalid_argument("ppo-v72: --ema-beta-ramp-gens must be >= 0");
        }
    } else if (a == "--critic-rollout-weight") {
        const float w = std::stof(need());
        if (!std::isfinite(w) || w < 0.0F) {
            throw std::invalid_argument("ppo-v72: --critic-rollout-weight must be >= 0");
        }
        cfg.critic_rollout_weight = w;
    } else if (a == "--tv-every-mb") {
        cfg.tv_every_mb = true;
    } else if (a == "--no-tv-every-mb") {
        cfg.tv_every_mb = false;
    } else if (a == "--tv-uniform-train") {
        cfg.tv_uniform_train = true;
    } else if (a == "--no-tv-uniform-train") {
        cfg.tv_uniform_train = false;
    } else if (a == "--tv-min-fill") {
        cfg.tv_min_fill = std::stoi(need());
        if (cfg.tv_min_fill < 0) {
            throw std::invalid_argument("ppo-v72: --tv-min-fill must be >= 0");
        }
    } else if (a == "--tv-batch-size") {
        cfg.tv_batch_size = std::stoi(need());
        if (cfg.tv_batch_size < 0) {
            throw std::invalid_argument("ppo-v72: --tv-batch-size must be >= 0");
        }
    } else if (a == "--cand-target-stop-grad") {
        cfg.cand_target_stop_grad = true;
    } else if (a == "--no-cand-target-stop-grad") {
        cfg.cand_target_stop_grad = false;
    } else {
        return false;
    }
    return true;
}

}  // namespace hydra3::v72::cli_ppo_v72_detail
