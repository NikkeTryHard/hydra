#include <cmath>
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
        "  --arch <4m|5m|5m_clean|5m_rec|6m|14m|14m_rec|mvp|18m|21m|27m|54m|fast12m> Actor preset "
        "(default: 54m)\n"
        "  --critic-arch <auto|4m|5m|5m_clean|5m_rec|6m|14m|14m_rec|18m|21m|27m|54m|fast12m> "
        "PrivQCritic preset (default: auto)\n"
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
        "  --kl-ema <F>              EMA anchor KL weight (alias: --kl-ema-beta; default: 0.04)\n"
        "  --kl-ema-forward          Use EMAgnet Forward-KL KL(pi_ema||pi_theta) (default ON)\n"
        "  --no-kl-ema-forward       Use legacy Reverse-KL KL(pi_theta||pi_ema)\n"
        "  --kl-bc <F>               Reverse-KL BC anchor weight (default: 0.015)\n"
        "  --kl-old <F>              Explicit KL(pi_theta || pi_old) weight (alias: "
        "--kl-old-beta)\n"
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
        "  --use-q-boost / --no-q-boost Enable/disable Fan & Farina Q-boosting (default: on)\n"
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
        "  --tv-c-scale <F>          G1-TV train Bernoulli rate (alias: --tv-c-train; 0.0012)\n"
        "  --tv-p-calib <F>          G1-TV held-out (g&7)==0 constant rate (default: 0.0075)\n"
        "  --tv-min-fill <N>         G1-TV min train fill to activate (0=auto min(2048,cap/4))\n"
        "  --tv-batch-size <N>       G1-TV gather batch size (0=auto min(games,1024))\n"
        "  --tv-every-mb / --no-tv-every-mb Run TV on every critic (ep,mb) (default: off)\n"
        "  --tv-uniform-train / --no-tv-uniform-train Uniform p=tv-c-scale on train lanes\n"
        "  --critic-rollout-weight <F> Rollout TD critic weight (0=pure terminal TV; default: 1)\n"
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
        "  --league-self-frac <F>    Explicit 4x-self fraction (default: -1 = 1/3 split)\n"
        "  --privq-factorization-a   VR-1B: strip face-down ura_dora & unify live+dead wall U\n"
        "  --live-vpi                VR-1C: live stop-grad V^{pi_theta} baseline in All-Actions "
        "DR\n"
        "  --[no-]unify-trunc-head   VR-1C: Q_scorer V_exp truncation bootstrap at t=T\n"
        "  --qboost-4seat            VR-1C: full 4-seat all-ply Q-Boosting (+[12,W] opp head)\n"
        "  --[no-]adaptive-dr-cstar  VR-1D: lagged-EMA 4-category c*_kappa in Coupled-Clip DR\n"
        "  --kuba-baseline           VR-1D: Kuba et al. optimal discrete baseline in actor DR\n"
        "  --fix-qmse-jacobian       VR-1D: fix softmax Jacobian vanishing on q_mse/fork pairs\n"
        "  --bench-grad-snr <K>      VR-1E: frozen split-batch Gradient SNR bench for K waves\n"
        "  --aivat-in-rl             VR-2A: lagged-ridge GPU Tier-0++ chance CV inside actor GAE\n"
        "  --imag-deal-m <M>         VR-2B: M i.i.d. imaginary opening deals at kyoku boundaries "
        "(0=off, 4 rec)\n"
        "  --wire-version <6|7>      Wire schema version (6=v7.2, 7=v7.3; auto 7 on 4m/5m/6m)\n"
        "  --max-events <N>          Event-GRU history stride (0=auto: 72 v6, 96 v7)\n"
        "  --directed-graph-bias     Enable M4a 24-edge directed S3-equivariant graph bias\n"
        "  --s3-equiv                Enable M1 Option S3-C 6x suit-symmetry projection\n"
        "  --cand-direct             Enable M4b FP32 [13,16] cand_feat direct skip residual\n"
        "  --cand-target-weight <F>  M4c candidate kyoku-outcome aux weight (default: 0.0)\n"
        "  --cand-target-stop-grad / --no-cand-target-stop-grad Stop-grad before cand_target\n"
        "  --actor-rank4-weight <F>  Decoupled Actor ValueHead rank4 weight (>=0 enables VH)\n"
        "  --actor-hlgauss-weight <F> Decoupled Actor ValueHead HL-Gauss weight (>=0 enables VH)\n"
        "  --reading-target-weight <F> Actor ReadingTarget aux weight (default: 0.0)\n"
        "  --reading-target-end <F>  Cosine anneal target for ReadingTarget (<0 = constant)\n"
        "  --b1-weight <F>           Actor B1 CD1 belief aux weight (default: 0.10)\n"
        "  --b2-weight <F>           Actor B2 wait/danger belief aux weight (default: 0.05)\n"
        "  --rank4-weight <F>        Critic/Actor 4-seat rank CE weight (default: 0.25)\n"
        "  --hlgauss-weight <F>      Critic/Actor HL-Gauss point-delta weight (default: 0.15)\n"
        "  --b2-pos-weight <F>       Positive-class BCE weight on sparse B2 (default: 4.0)\n"
        "  --dr-p-gate-p0 <F>        Symmetric DR per-action p0 gate (default: 0.0)\n"
        "  --q-huber-delta <F>       Huber delta on primary q_mse (>0 enables Huber, default: 0)\n"
        "  --adv-clip <F>            Advantage clip magnitude (default: 5.0)\n"
        "  --max-grad-norm <F>       Global gradient clip norm (default: 0.5)\n"
        "  --critic-l2-init-wd <F>   48h PrivQ L2-Init WD toward frozen W_0 (default: 0.0)\n"
        "  --actor-l2-init-wd <F>    48h Actor L2-Init WD toward frozen W_0 (default: 0.0)\n"
        "  --v73-new-layer-lr-mult <F> Warmup LR boost for zero-init v7.3 layers (default: 1.0)\n"
        "  --event-gru-dw-lr-mult <F> Fan-in LR mult on Event-GRU dw1_w/dw2_w (default: 5.0)\n"
        "  --kl-unif-fwd-cat-weights <w0,w1,w2,w3> 4-cat win-masked Forward-KL KL(U||pi)\n"
        "  --kl-unif-power <F>       Power-law decay exponent for kl_unif_fwd (default: 0.0)\n"
        "  --kl-unif-fwd-scale-end <F> Floor scale for kl_unif_fwd anneal (default: 1.0)\n"
        "  --kl-riichi-dama-beta <F> Conditional tenpai Dama-vs-Riichi KL weight (default: 0.0)\n"
        "  --p-dama-target <F>       Target dama probability for riichi-dama KL (default: 0.25)\n"
        "  --kl-riichi-dama-one-sided Gate riichi-dama KL on live dama yaku + one-sided ReLU\n"
        "  --clip-power <F>          Post-warmup power-law clip decay exponent (default: 0.0)\n"
        "  --clip-min <F>            Minimum clip floor for clip decay (default: 0.015)\n"
        "  --kl-ema-end <F>          Anneal floor/target for kl_ema (<0 = constant)\n"
        "  --kl-ema-power <F>        Post-warmup power-law decay exponent for kl_ema\n"
        "  --wsd-stable-frac <F>     WSD stable plateau fraction (>0 enables WSD cooldown)\n"
        "  --enable-edm2-ema         Enable Rank-0 in-run EDM2 dual power-function EMA\n"
        "  --edm2-sigmas <s0,s1>     Two EDM2 relative widths (default: 0.03,0.075)\n"
        "  --edm2-start-step <N>     Resumed EDM2 step counter (default: 0)\n"
        "  --shuffle-mb-ticks        Host-shuffle tick permutation perm_t[0..T-1] for mb>=2\n"
        "  --init-privq-init-ckpt <path> Frozen W_0 snapshot for PrivQ L2-Init resume\n"
        "  --init-actor-init-ckpt <path> Frozen W_0 snapshot for Actor L2-Init resume\n"
        "  --init-actor-edm2-0-ckpt <path> Resumed EDM2 sigma0 tracker checkpoint\n"
        "  --init-actor-edm2-1-ckpt <path> Resumed EDM2 sigma1 tracker checkpoint\n"
        "  --edm2-snap-every <N>     Persist step-tagged EDM2 snapshots every N gens (0=off)\n"
        "  --edm2-max-snaps <N>      Max retained step-tagged EDM2 snapshots per sigma (default: "
        "16)\n"
        "  --actor-qpub-rank4-weight <F> ABC-1b Actor Q_pub_rank4 aux weight (default: 0.0)\n"
        "  --actor-qpub-p0 <F>       ABC-1b behavior tail gate p0 (default: 0.05)\n"
        "  --actor-vh-priv-blend <F> ABC-2 ActorVH soft PrivV_ema blend in [0,1] (default: 0.0)\n"
        "  --imag-deal-anti / --no-imag-deal-anti VR-3 68-swap antithetic paired ImagDeal\n"
        "  --actor-gpa-mu-x <F>      MRG-2 Smooth GPA outer x-mixing in (0,1) (0=off)\n"
        "  --actor-gpa-mu-y <F>      MRG-2 Smooth GPA outer y-mixing in (0,1] (0=off)\n"
        "  --use-hbspo / --no-use-hbspo D2 coupled asymmetric Huber-Bounded SPO (mb >= 2)\n"
        "  --hbspo-eps-mult <F>      D2 SPO epsilon multiplier vs PPO clip (default: 1.4)\n"
        "  --hbspo-r-max <F>         D2 SPO upper ratio cap (default: 2.0)\n"
        "  --ema-beta-start <F>      Linear actor ema_beta ramp start (<0 = constant)\n"
        "  --ema-beta-ramp-gens <N>  Linear actor ema_beta ramp gens (default: 640)\n"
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
            !parse_ppo_vr_opt(a, args, i, cfg) && !parse_ppo_v73_opt(a, args, i, cfg) &&
            !parse_ppo_wave4_opt(a, args, i, cfg)) {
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
