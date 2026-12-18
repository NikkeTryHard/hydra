#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/v72/v72_ddp.hpp"
#include "hydra3/v72/v72_gpu_target.hpp"
#include "hydra3/v72/v72_rl.hpp"

namespace hydra3::v72 {
namespace {

void print_ppo_v72_usage() {
    std::puts(
        "Usage: hydra3 ppo-v72 --gpu <rtx5070|rtxpro6000|gh200|h100> "
        "[--init-actor <v72.safetensors> | --from-scratch] [options]\n"
        "  --gpu <target>            REQUIRED exact GPU target (rtx5070|rtxpro6000|gh200|h100)\n"
        "  --from-scratch            Pure Zero-RL from random weights (zero BC/distill, skips "
        "actor_bc)\n"
        "  --init-privq <ckpt>       Optional initial v7.2-PrivQCritic checkpoint\n"
        "  --init-actor-ema <ckpt>   Optional separate actor EMA checkpoint for resume\n"
        "  --init-actor-eval-ema <ckpt> Optional separate slow actor Eval EMA checkpoint for "
        "resume\n"
        "  --init-privq-ema <ckpt>   Optional separate PrivQCritic EMA checkpoint for resume\n"
        "  --resume-opt-state <path> Optional optimizer-state checkpoint (opt_state.bin) for "
        "resume\n"
        "  --out-dir <dir>           Output directory (default: v7/v7.2/runs/stage2a_rl_dev)\n"
        "  --assets-dir <dir>        MahCu lookup tables dir (default: mahcu/assets)\n"
        "  --arch <14m|14m_rec|mvp|18m|21m|27m|54m|fast12m> Actor preset (default: 54m)\n"
        "  --critic-arch <auto|14m|14m_rec|18m|21m|27m|54m|fast12m> PrivQCritic preset (default: "
        "auto)\n"
        "  --gens <N>                RL generations (default: 100)\n"
        "  --start-gen <G>           Starting generation index (1-based) for preemption resume\n"
        "  --games <B>               Parallel GPU self-play games (default: 128)\n"
        "  --horizon <T>             Rollout turns per gen (default: 16)\n"
        "  --ppo-epochs <E>          Actor PPO epochs per gen (default: 2)\n"
        "  --critic-epochs <E>       PrivQCritic epochs per gen (default: 2)\n"
        "  --minibatch-steps <M>     Horizon steps per minibatch (default: 4)\n"
        "  --rollout-accum <K>       Accumulate K on-policy rollout waves per actor step (default: "
        "1; requires ppo-epochs=1)\n"
        "  --critic-replay-gens <R>  On-GPU FIFO PrivQCritic replay window in waves (default: 0)\n"
        "  --critic-replay-passes <P> Extra shuffled PrivQCritic replay steps per gen (default: "
        "0)\n"
        "  --alpha-q-start <F>       Initial All-Actions QPriv blend (default: 0.0)\n"
        "  --alpha-q-end <F>         Target All-Actions QPriv blend (default: 0.50)\n"
        "  --alpha-q-warmup <N>      Gens to ramp alpha_q (default: 20)\n"
        "  --critic-warmup <N>       Freeze actor for first N gens to warm up PrivQCritic\n"
        "  --critic-warmup-lr <F>    PrivQCritic LR during warmup gens (0 => --critic-lr)\n"
        "  --privq-ema-beta <F>      PrivQCritic EMA decay (default: 0.95)\n"
        "  --gate-alpha-q            Gate alpha_q on counterfactual fork calibration\n"
        "  --calib-min-sign <F>      Min fork sign acc for calib gate (default: 0.505)\n"
        "  --actor-lr <F>            Actor CautiousAdamW LR (default: 3e-5)\n"
        "  --critic-lr <F>           PrivQCritic LR (default: 4e-5)\n"
        "  --critic-lr-exp <F>       VRPO v2 critic two-timescale decay exponent (default: 1.0; "
        "0.5 rec)\n"
        "  --lr-warmup-gens <N>      Linear RL LR warmup gens (default: 0)\n"
        "  --lr-min-ratio <F>        Cosine LR decay floor ratio (default: 1.0 constant)\n"
        "  --actor-anchor-wd <F>     Actor anchor WD toward init ckpt (default: 0.01)\n"
        "  --adam-wd <F>             Actor Region-B / Clean-AdamW decoupled WD (default: 0.01)\n"
        "  --adam-beta2 <F>          AdamW / Muon Region-B beta2 (default: 0.95)\n"
        "  --cautious-adamw / --no-cautious-adamw Enable/disable Cautious-AdamW masking (default: "
        "off)\n"
        "  --cautious-wd / --no-cautious-wd Enable/disable Cautious WD (default: off)\n"
        "  --skip-actor-value-head / --no-skip-actor-value-head Skip unread Actor ValueHead "
        "(default: on)\n"
        "  --critic-wd <F>           PrivQCritic WD (default: 0.03)\n"
        "  --clip-lo <F>             PPO lower clip epsilon (default: 0.20)\n"
        "  --clip-hi <F>             PPO upper clip epsilon (default: 0.28)\n"
        "  --decay-clip              Scale PPO clip bounds with actor lr_ratio (min 0.015)\n"
        "  --adv-fixed-scale <F>     Divide actor adv by fixed physical scale (0=off, e.g. 0.24)\n"
        "  --kl-ema <F>              EMA anchor KL weight (default: 0.04)\n"
        "  --kl-ema-forward          Use EMAgnet Forward-KL KL(pi_ema||pi_theta) (default ON)\n"
        "  --no-kl-ema-forward       Use legacy Reverse-KL KL(pi_theta||pi_ema)\n"
        "  --kl-bc <F>               Reverse-KL BC anchor weight (default: 0.015)\n"
        "  --kl-old <F>              Explicit KL(pi_theta || pi_old) trust-region weight (default: "
        "0.0)\n"
        "  --kl-unif-start <F>       Alias for --kl-unif initial Uniform KL weight\n"
        "  --kl-unif-end <F>         Cosine anneal target for Uniform KL (<0 = constant)\n"
        "  --ent-scale <F>           Multiplier on ADR-026 entropy bonus (default: 1.0)\n"
        "  --ent-scale-end <F>       Optional cosine anneal target for ent-scale (<0 = constant)\n"
        "  --rollout-temp <F>        Rollout sampling temperature (default: 1.0)\n"
        "  --ema-beta <F>            Actor EMA decay per gen (default: 0.995; e.g. 0.94 fast)\n"
        "  --eval-ema-beta <F>       Decoupled slower Eval EMA saved to actor.ema*.safetensors "
        "(0=off)\n"
        "  --use-muon / --no-muon    Enable/disable MuonV72 2D optimizer (default: off)\n"
        "  --muon-lr-ratio <F>       Muon 2D LR multiplier when --use-muon is active (default: "
        "3.0)\n"
        "  --muon-wd <F>             Cautious weight decay for Muon 2D matrices (default: 0.01)\n"
        "  --critic-muon-wd <F>      Dedicated PrivQ Muon 2D weight decay (<0 = inherit "
        "--muon-wd)\n"
        "  --bf16-ns / --no-bf16-ns  Run Muon NS in BF16 or FP32 (default: FP32 --no-bf16-ns)\n"
        "  --ns-mode <polar5|pion|pion32|pion23> Muon NS schedule (default: pion)\n"
        "  --enable-hyperball        Enable Frobenius-sphere Hyperball + Muown on w_sb1/2\n"
        "  --gamma <F>               Semi-MDP/fork discount (<0 = auto: 1.0 w/ dist-q-rank4, else "
        "0.995)\n"
        "  --gae-lambda <F>          Semi-MDP GAE / Q-Boosted Expected-SARSA(lambda) decay "
        "(default: 0.95)\n"
        "  --ref-reset-every <N>     NashPG periodic hard ref snapshot cadence in RL gens (0=EMA)\n"
        "  --uma-lambda <F>          Terminal placement Uma lambda (default: 8.5)\n"
        "  --utility-mode <tenhou|arena|mean_rank> Placement utility mode (default: tenhou)\n"
        "  --dist-q-rank4            Enable 4-rank distributional per-action PrivQCritic\n"
        "  --q-rk4-weight <F>        dist-q-rank4 CE loss weight (default: 0.25)\n"
        "  --q-mse-weight <F>        dist-q-rank4 Expected-SARSA utility MSE weight (default: "
        "1.50)\n"
        "  --no-q-boost              Disable Fan & Farina Q-boosting in Semi-MDP trace\n"
        "  --dr-control-variate      Enable Frontier §4.2 exact zero-bias DR PG (g = c*sum "
        "d(pi)*A_q + s_A*(adv - c*A_q[A]))\n"
        "  --score-shaping <F>       Non-terminal score-shaping multiplier (default: 0.0, 0=pure)\n"
        "  --fork-audit-prob <F>     Randomized 1-alt counterfactual fork prob (default: 0.0)\n"
        "  --fork-max-count <N>      Max counterfactual forks per GPU per gen (default: 256, <= "
        "games/2)\n"
        "  --fork-horizon <H>        Counterfactual CRN rollout horizon (default: 8)\n"
        "  --fork-pair-weight <F>    Direct pair-contrast loss weight on PrivQ (default: 0.25)\n"
        "  --fork-dr-contrast        Apply Theorem F2 doubly-robust contrast to actor PG\n"
        "  --regret-head             Enable G1-DR dedicated Decision-Regret head (scorer.w_out)\n"
        "  --regret-weight <F>       G1-DR paired CRN regret loss weight (default: 1.0)\n"
        "  --regret-gauge-weight <F> G1-DR zero-mean policy gauge weight (default: 0.05)\n"
        "  --regret-huber-delta <F>  G1-DR Huber residual delta (default: 1.0)\n"
        "  --regret-use-for-dr       Feed G1-DR D_regret into zero-bias DR PG control variate\n"
        "  --regret-dr-blend <F>     DR baseline blend: 0=Q_abs, 1=D_regret (default: 0.0)\n"
        "  --tv-critic-slots <S>     Enable G1-TV lock-free flat-pool Bernoulli TV critic\n"
        "  --tv-critic-cap <N>       G1-TV verified terminal ring capacity (default: 16384)\n"
        "  --tv-critic-passes <P>    G1-TV zero-bootstrap critic passes per gen (default: 1)\n"
        "  --tv-critic-weight <W>    G1-TV loss weight multiplier (default: 1.0)\n"
        "  --tv-c-scale <F>          G1-TV training Bernoulli base rate (default: 0.0012)\n"
        "  --tv-p-calib <F>          G1-TV held-out (g&7)==0 constant rate (default: 0.0075)\n"
        "  --bc-transfer-to-ema      Transfer BC anchor KL weight to EMA when calibrated\n"
        "  --bc-transfer-max <F>     Max fraction of kl_bc released to kl_ema (default: 1.0)\n"
        "  --kl-bc-decay-gens <N>    Linear BC->EMA release gens (works in 1-GPU & DDP; 0=off)\n"
        "  --search-distill-every <N> Stage-2B VoI search-distill cadence in gens (0=off)\n"
        "  --search-distill-frac <F> Top VoI state fraction for Stage-2B (default: 0.05)\n"
        "  --search-distill-weight <F> Stage-2B God-Equation KL weight (default: 0.25)\n"
        "  --search-distill-tau <F>  Stage-2B God-Equation tau (default: 0.15)\n"
        "  --multi-lambda            Stage-2C discrete multi-lambda {2.5,7.4,8.5,10,12}\n"
        "  --league-ckpts <a,b,c>    Phase-4 heterogeneous per-seat league ckpts (CSV)\n"
        "  --league-balanced-tables  Balanced 4x-self / 3v1 / 2v2 / 1v3 table mix\n"
        "  --league-1v3-frac <F>     Fraction of 1v3 tables when balanced (default: 0.25)\n"
        "  --privq-factorization-a   VR-1B: strip face-down ura_dora & unify live+dead wall U\n"
        "  --live-vpi                VR-1C: live stop-grad V^{pi_theta} baseline in All-Actions "
        "DR\n"
        "  --unify-trunc-head        VR-1C: Q_scorer V_exp truncation bootstrap at t=T\n"
        "  --qboost-4seat            VR-1C: full 4-seat all-ply Q-Boosting (+[12,W] opp head)\n"
        "  --adaptive-dr-cstar       VR-1D: lagged-EMA 4-category c*_kappa in Coupled-Clipping DR\n"
        "  --kuba-baseline           VR-1D: Kuba et al. optimal discrete baseline in actor DR\n"
        "  --fix-qmse-jacobian       VR-1D: fix softmax Jacobian vanishing on q_mse/fork pairs\n"
        "  --bench-grad-snr <K>      VR-1E: frozen split-batch Gradient SNR bench for K waves\n"
        "  --aivat-in-rl             VR-2A: lagged-ridge GPU Tier-0++ chance CV inside actor GAE\n"
        "  --imag-deal-m <M>         VR-2B: M i.i.d. imaginary opening deals at kyoku boundaries "
        "(0=off, 4 rec)\n"
        "  --log-every <N>           Log cadence in gens (default: 1)\n"
        "  --save-every <N>          Checkpoint cadence in gens (default: 25)\n"
        "  --eval-every <N>          Pause & handshake every N gens for external mid-eval (0=off)\n"
        "  --gpus <W>                Number of GPUs for NCCL DDP (default: 1)\n"
        "  --seed <U64>              RNG seed (default: 72201)"
    );
}

bool parse_ppo_opt_hyper_flags(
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
    if (a == "--actor-lr") {
        cfg.actor_lr = std::stof(need());
    } else if (a == "--critic-lr") {
        cfg.critic_lr = std::stof(need());
    } else if (a == "--critic-lr-exp") {
        cfg.critic_lr_exp = std::stof(need());
    } else if (a == "--lr-warmup-gens") {
        cfg.lr_warmup_gens = std::stoi(need());
    } else if (a == "--lr-min-ratio") {
        cfg.lr_min_ratio = std::stof(need());
    } else if (a == "--actor-anchor-wd") {
        cfg.actor_anchor_wd = std::stof(need());
    } else if (a == "--adam-wd") {
        cfg.adam_wd = std::stof(need());
    } else if (a == "--adam-beta2") {
        const float b2 = std::stof(need());
        if (b2 <= 0.0F || b2 >= 1.0F) {
            throw std::invalid_argument("ppo-v72: --adam-beta2 must be in (0, 1)");
        }
        cfg.adam_beta2 = b2;
    } else if (a == "--cautious-adamw") {
        cfg.cautious_adamw = true;
    } else if (a == "--no-cautious-adamw") {
        cfg.cautious_adamw = false;
    } else if (a == "--cautious-wd") {
        cfg.cautious_wd = true;
    } else if (a == "--no-cautious-wd") {
        cfg.cautious_wd = false;
    } else if (a == "--skip-actor-value-head") {
        cfg.skip_actor_value_head = true;
    } else if (a == "--no-skip-actor-value-head") {
        cfg.skip_actor_value_head = false;
    } else if (a == "--critic-wd") {
        cfg.critic_wd = std::stof(need());
    } else {
        return false;
    }
    return true;
}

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
    } else if (a == "--kl-ema") {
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
    } else if (a == "--kl-old") {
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
    } else if (a == "--tv-c-scale") {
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
    } else if (a == "--qboost-4seat") {
        cfg.qboost_4seat = true;
        cfg.dist_q_rank4 = true;
    } else if (a == "--adaptive-dr-cstar") {
        cfg.adaptive_dr_cstar = true;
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

}  // namespace

int cmd_ppo_v72(const std::vector<std::string>& args) {
    V72RlConfig cfg{};
    std::string gpu_target;
    bool saw_regret_blend = false;
    bool saw_fork_max_count = false;
    bool saw_fork_audit_prob = false;
    for (std::size_t i = 1U; i < args.size(); ++i) {
        const std::string& a = args[i];
        if (a == "-h" || a == "--help") {
            print_ppo_v72_usage();
            return 0;
        }
        if (a == "--gpu") {
            if (i + 1U >= args.size()) {
                throw std::invalid_argument("ppo-v72: missing value for --gpu");
            }
            gpu_target = args[++i];
            continue;
        }
        if (a == "--regret-dr-blend") {
            saw_regret_blend = true;
        } else if (a == "--fork-max-count") {
            saw_fork_max_count = true;
        } else if (a == "--fork-audit-prob") {
            saw_fork_audit_prob = true;
        }
        if (!parse_ppo_core_opt(a, args, i, cfg) && !parse_ppo_frontier_opt(a, args, i, cfg) &&
            !parse_ppo_vr_opt(a, args, i, cfg)) {
            throw std::invalid_argument("ppo-v72: unknown option " + a);
        }
    }
    if (cfg.regret_use_for_dr && !saw_regret_blend && cfg.regret_dr_blend <= 0.0F) {
        cfg.regret_dr_blend = 1.0F;
    }
    if (saw_fork_max_count && cfg.fork_max_count > 0 && !saw_fork_audit_prob &&
        cfg.fork_audit_prob <= 0.0F) {
        cfg.fork_audit_prob = 0.004F;
        std::println(
            stderr,
            "[ppo-v72] --fork-max-count={} specified without --fork-audit-prob; "
            "defaulting fork_audit_prob={:.4f}",
            cfg.fork_max_count,
            cfg.fork_audit_prob
        );
    }
    v72_select_gpu_target_by_name(gpu_target);
    const auto s = (cfg.bench_grad_snr > 0)
        ? run_v72_stage2a_ppo(cfg)
        : ((cfg.gpus > 1) ? run_v72_stage2a_ppo_ddp(cfg, false) : run_v72_stage2a_ppo(cfg));
    if (cfg.bench_grad_snr > 0) {
        return 0;
    }
    std::println(
        "[ppo-v72 DONE] gens={} decs={} max_ep0_kl={:.2e} kl_ema={:.4f} kl_bc={:.4f} ent={:.3f} "
        "q_mse={:.4f} {:.0f} dec/s",
        s.gens_done,
        s.total_decisions,
        s.max_ep0_init_kl,
        s.last_kl_ema,
        s.last_kl_bc,
        s.last_entropy,
        s.last_q_mse,
        s.decisions_per_sec
    );
    return 0;
}

}  // namespace hydra3::v72
