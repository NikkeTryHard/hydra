#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "cli_ppo_v72_internal.hpp"

namespace hydra3::v72::cli_ppo_v72_detail {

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

}  // namespace hydra3::v72::cli_ppo_v72_detail
