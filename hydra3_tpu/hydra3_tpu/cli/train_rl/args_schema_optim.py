"""Core optimization, KL, and loss CLI argument definitions."""

from __future__ import annotations

import argparse


def add_optim_and_loss_args(p: argparse.ArgumentParser) -> None:
    """Add generation, optimizer, KL, and loss options to `p`."""

    p.add_argument("--gens", type=int, default=2560)
    p.add_argument("--start-gen", type=int, default=1)
    p.add_argument("--batch-per-cohort", type=int, default=512)
    p.add_argument("--num-cohorts", type=int, default=2)
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--pack-steps", type=int, default=4)
    p.add_argument("--ppo-epochs", type=int, default=1)
    p.add_argument(
        "--critic-epochs",
        type=int,
        default=0,
        help="0 => match ppo_epochs; >0 => independent critic epochs",
    )
    p.add_argument(
        "--num-minibatches", type=int, default=1, help="1 => TRUE 100%% on-policy 65,536 dec/step"
    )
    p.add_argument(
        "--actor-accum-gens",
        type=int,
        default=1,
        help="Accumulate exact on-policy actor grads over K gens",
    )
    p.add_argument("--critic-warmup-gens", type=int, default=15)
    p.add_argument("--lr-warmup-gens", type=int, default=40)
    p.add_argument("--actor-lr", type=float, default=8.0e-5)
    p.add_argument("--critic-lr", type=float, default=1.0e-4)
    p.add_argument(
        "--critic-lr-exp",
        type=float,
        default=1.0,
        help="Critic LR decay exponent (1.0 => matched v7.2.1; 0.5 => legacy two-timescale)",
    )
    p.add_argument("--lr-min-ratio", type=float, default=0.20)
    p.add_argument("--muon-lr-ratio", type=float, default=3.0)
    p.add_argument(
        "--core-muon-lr-mult",
        type=float,
        default=0.0,
        help="Tied-core Region-A/b_graph LR mult (0.0 => auto 1/sqrt(rec_loops) when looped, else 1.0)",
    )
    p.add_argument(
        "--loop-kd-weight",
        type=float,
        default=0.0,
        help="RLTT intermediate loop self-distillation KL(sg(pi^K)||pi^k) weight (0.0 => off)",
    )
    p.add_argument(
        "--muon-wd",
        type=float,
        default=0.01,
        help="Region-A Pion/Muon weight decay (automatically 0.0 when Soft-Hyperball is active)",
    )
    p.add_argument("--privq-ema-beta", type=float, default=0.95)
    p.add_argument("--clip-lo", type=float, default=0.04)
    p.add_argument("--clip-hi", type=float, default=0.06)
    p.add_argument(
        "--cispo-weight",
        type=float,
        default=0.0,
        help="CISPO detached clipped-IS surrogate blend in [0.0, 1.0] (0.0 => pure PPO/DAPO, 1.0 => pure CISPO)",
    )
    p.add_argument(
        "--cispo-eps-lo",
        type=float,
        default=-1.0,
        help="CISPO lower clip epsilon in (0.0, 1.0) (<0.0 => inherit --clip-lo)",
    )
    p.add_argument(
        "--cispo-eps-hi",
        type=float,
        default=-1.0,
        help="CISPO upper clip epsilon >= 0.0 (<0.0 => inherit --clip-hi)",
    )
    p.add_argument("--decay-clip", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument(
        "--clip-power",
        type=float,
        default=0.0,
        help="> 0.0 => Ataraxos post-warmup power-law clip decay (0.0 => legacy constant/decay-clip)",
    )
    p.add_argument(
        "--clip-min",
        type=float,
        default=0.015,
        help="Minimum clip floor for --decay-clip / --clip-power (default 0.015)",
    )
    p.add_argument(
        "--dual-clip",
        type=float,
        default=2.0,
        help="Dual-clip PPO lower bound c for negative adv (<= 1.0 disables dual-clip; default 2.0)",
    )
    p.add_argument("--kl-ema-beta", type=float, default=0.005)
    p.add_argument(
        "--kl-ema-end",
        type=float,
        default=-1.0,
        help=">= 0.0 => cosine-anneal kl_ema_beta -> kl_ema_end over stage gens (-1.0 => constant)",
    )
    p.add_argument(
        "--kl-ema-power",
        type=float,
        default=0.0,
        help="> 0.0 => Ataraxos post-warmup power-law kl_ema decay floored at kl_ema_end (0.0 => legacy)",
    )
    p.add_argument(
        "--kl-ema-g0",
        type=float,
        default=0.0,
        help="> 0.0 => characteristic scale g_0 in gens for v8 power-law annealed KL schedule (0.0 => legacy)",
    )
    p.add_argument(
        "--kl-ema-forward",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Forward-KL EMAgnet (default True)",
    )
    p.add_argument(
        "--kl-ref-frozen-bc",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Lock Reverse-KL anchor permanently to frozen BC checkpoint (zero extra forward pass vs --kl-ema-beta)",
    )
    p.add_argument(
        "--kl-ref-ckpt",
        type=str,
        default="",
        help="Optional explicit frozen BC anchor safetensors path (empty => default to --init-actor when --kl-ref-frozen-bc is set)",
    )
    p.add_argument("--kl-old-beta", type=float, default=0.0)
    p.add_argument(
        "--max-cohort-kl-rollback",
        type=float,
        default=0.0,
        help="> 0.0 => rollback actor step & halve LR once when cohort KL exceeds threshold (0.0 => off)",
    )
    p.add_argument(
        "--kl-cov-frac",
        type=float,
        default=0.0,
        help=(
            "Fraction of valid tokens with highest positive Cov(log pi, A) to guard "
            "(arXiv:2505.22617; 0.0 => disabled with 0%% overhead)"
        ),
    )
    p.add_argument(
        "--kl-cov-coef",
        type=float,
        default=0.0,
        help=(
            "KL-Cov / Clip-Cov strength: clip_cov damping in [0, 1] or KL weight >= 0 "
            "for ema/old (0.0 => disabled with 0%% overhead)"
        ),
    )
    p.add_argument(
        "--kl-cov-mode",
        type=str,
        default="clip_cov",
        choices=("clip_cov", "ema", "old"),
        help=(
            "KL-Cov guard mode: clip_cov (1-step PG damping), "
            "ema (D_KL(pi_ema || pi)), or old (multi-mb/epoch D_KL(pi_old || pi))"
        ),
    )
    p.add_argument(
        "--kl-unif-beta", "--kl-unif-start", dest="kl_unif_beta", type=float, default=0.0
    )
    p.add_argument("--kl-unif-end", type=float, default=0.0)
    p.add_argument(
        "--ent-scale-start", type=float, default=1.0, help="ADR-026 4-cat fixed entropy floor"
    )
    p.add_argument("--ent-scale-end", type=float, default=1.0)
    p.add_argument(
        "--ent-cat-weights",
        default="0.0004,0.0004,0.0006,0.0002",
        help="disc,riichi,meld,other entropy weights (1:1 CUDA v72_rl.hpp:55-58 default)",
    )
    p.add_argument(
        "--kl-unif-fwd-cat-weights",
        default="0.0,0.0,0.0,0.0",
        help="disc,riichi,meld,other win-masked Forward-KL KL(U||pi) weights (default off)",
    )
    p.add_argument(
        "--kl-unif-fwd-scale-end",
        type=float,
        default=1.0,
        help="!= 1.0 => anneal Forward-KL category weight multiplier from 1.0 to this end value",
    )
    p.add_argument(
        "--kl-riichi-dama-beta",
        type=float,
        default=0.0,
        help="Conditional log-space binary Tenpai-Dama-vs-Riichi FKL weight (v7.2.1: 2e-4)",
    )
    p.add_argument(
        "--p-dama-target",
        type=float,
        default=0.25,
        help="Target conditional Dama probability in Tenpai-Dama-vs-Riichi FKL (default 0.25)",
    )
    p.add_argument(
        "--kl-riichi-dama-one-sided",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Algo-BUG-2: gate kl_riichi_dama on dama_yaku_live_frac >= 0.5 and use one-sided floor",
    )
    p.add_argument(
        "--dr-p-gate-p0",
        type=float,
        default=0.0,
        help="Stage S2 symmetric per-action DR p-gate threshold p0 (e.g. 0.05; 0.0 => off)",
    )
    p.add_argument(
        "--q-beh-commit-floor",
        type=float,
        default=0.0,
        help="Stage S2 decoupled off-policy commitment-gate exploration floor (e.g. 0.025; 0.0 => off)",
    )
    p.add_argument(
        "--single-interv-eps",
        type=float,
        default=0.0,
        help=(
            "Report #5 §§2-5 Single-Intervention Pure-V PPO total hanchan budget eps in [0, 0.99) "
            "(e.g. 0.25; 0.0 => off, mutually exclusive with --q-beh-commit-floor)"
        ),
    )
    p.add_argument(
        "--single-interv-push-late-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Restrict Cat-2 Push-vs-Retreat single-intervention gate to South/West/Oorasu rounds",
    )
    p.add_argument(
        "--single-interv-require-dama-yaku",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require dama_yaku_live (tok col 112 >= 0.5) on Cat-0 Riichi-vs-Dama gate (default True)",
    )
    p.add_argument(
        "--rb-gate-kappa",
        type=float,
        default=0.0,
        help=(
            "Report #5 §5.4 natural-gradient RB gate replacement weight kappa >= 0 "
            "(requires --single-interv-eps > 0 and --no-kl-ema-forward; 0.0 => off)"
        ),
    )
    p.add_argument(
        "--rb-gate-c-scale",
        type=float,
        default=0.25,
        help="Report #5 §5.4 RB gate Fisher-cancelled scale c_scale > 0 (default 0.25)",
    )
    p.add_argument(
        "--rb-gate-delta-z-max",
        type=float,
        default=0.25,
        help="Report #5 §5.4 RB gate Trust-Region clamp |delta_z| <= delta_z_max > 0 (default 0.25)",
    )
    p.add_argument(
        "--privq-tql-attn-ent-beta",
        type=float,
        default=0.0,
        help="Stage S2 TQL PrivQ L2..L5 attention-entropy regularization weight (0.0 => off)",
    )
    p.add_argument(
        "--privq-tql-attn-ent-target",
        type=float,
        default=0.45,
        help="Stage S2 TQL target normalized PrivQ attention entropy H^l / ln(39) (default 0.45)",
    )
    p.add_argument(
        "--privq-tql-batch-size",
        type=int,
        default=64,
        help="Stage S2 TQL sub-batch size sliced from PrivQ minibatch (default 64)",
    )
    p.add_argument(
        "--b1-weight",
        type=float,
        default=0.10,
        help="Actor B1_CD1 belief auxiliary head loss weight (default 0.10)",
    )
    p.add_argument(
        "--b2-weight",
        type=float,
        default=0.05,
        help="Actor B2 wait/danger belief auxiliary head loss weight (default 0.05)",
    )
    p.add_argument(
        "--adv-clip",
        type=float,
        default=5.0,
        help="Symmetric clamp on scaled A_q advantages (default 5.0; raise to 8.0 at adv_fixed_scale=0.33)",
    )
    p.add_argument(
        "--reading-target-weight",
        type=float,
        default=0.0,
        help="Stage S2 zero-inference-cost Actor ReadingTarget aux head loss weight (0.0 => off)",
    )
    p.add_argument(
        "--reading-target-end",
        type=float,
        default=-1.0,
        help=">= 0.0 => cosine-anneal reading_target_weight -> reading_target_end over stage gens (-1.0 => constant)",
    )
    p.add_argument(
        "--hlgauss-weight",
        type=float,
        default=0.15,
        help="PrivQ/Pure-V HL-Gauss auxiliary loss weight (0.0 for pure 4-rank CE)",
    )
    p.add_argument(
        "--actor-rank4-weight",
        type=float,
        default=-1.0,
        help="Optional decoupled Actor ValueHead Rank4 weight (< 0 inherits --rank4-weight)",
    )
    p.add_argument(
        "--actor-hlgauss-weight",
        type=float,
        default=-1.0,
        help="Optional decoupled Actor ValueHead HL-Gauss weight (< 0 inherits --hlgauss-weight)",
    )
    p.add_argument(
        "--cand-target-weight",
        type=float,
        default=0.0,
        help="Optional train-only chosen-action kyoku outcome aux head weight (0 => off)",
    )
    p.add_argument(
        "--pion-s1-guard-beta",
        type=float,
        default=0.0,
        help="Stage S2 mild spectral-norm s_1 guard beta on w_o / w_down under Pion (0.0 => off)",
    )
    p.add_argument(
        "--b2-pos-weight",
        type=float,
        default=4.0,
        help="Positive-class BCE weight for sparse b2_wait/b2_danger belief heads (default 4.0)",
    )
    p.add_argument(
        "--ema-beta",
        type=float,
        default=0.9606,
        help="4-fleet decision-matched training EMA on 65k dec/gen",
    )
    p.add_argument(
        "--eval-ema-beta",
        type=float,
        default=0.996,
        help="Decoupled slow eval EMA (0 => share actor_ema)",
    )
    p.add_argument(
        "--ref-reset-every",
        type=int,
        default=0,
        help="NashPG periodic hard KL-reference snapshot cadence in gens (0 => track actor_ema)",
    )
    p.add_argument(
        "--ref-reset-early-every",
        type=int,
        default=0,
        help=(
            "Optional shorter early NashPG KL-reference reset cadence in gens while "
            "gen <= --ref-reset-early-until-gen (0 => disabled, always use --ref-reset-every)"
        ),
    )
    p.add_argument(
        "--ref-reset-early-until-gen",
        type=int,
        default=0,
        help=(
            "Inclusive generation threshold through which --ref-reset-early-every overrides "
            "--ref-reset-every (0 => disabled)"
        ),
    )
    p.add_argument(
        "--enable-edm2-ema",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable EDM2 power-function actor EMAs with checkpoint persistence",
    )
    p.add_argument(
        "--edm2-sigmas",
        default="0.05,0.10",
        help=(
            "Comma-separated EDM2 relative widths sigma_rel for live power-EMA tracking "
            "(default '0.05,0.10'; trainer.py currently supports 2 live slots; use "
            "scripts/make_edm2_v72.py for post-hoc synthesis of arbitrary target sigmas)"
        ),
    )
    p.add_argument(
        "--edm2-snap-every",
        type=int,
        default=0,
        help="MRG-0: >0 => persist step-tagged actor.edm2_<sig>.genXXXXX.safetensors snapshots",
    )
    p.add_argument(
        "--edm2-max-snaps",
        type=int,
        default=16,
        help="MRG-0: ring cap on retained step-tagged EDM2 snapshot timestamps (default 16)",
    )
    p.add_argument(
        "--actor-qpub-rank4-weight",
        type=float,
        default=0.0,
        help="ABC-1b: >0 (e.g. 0.05) => Actor [4, W] on-policy Q_pub rank4 aux head weight",
    )
    p.add_argument(
        "--actor-qpub-p0",
        type=float,
        default=0.05,
        help="ABC-1b: soft behavior tail gate threshold min(1, pi_old / p0) (default 0.05)",
    )
    p.add_argument(
        "--actor-qpub-mode",
        default="beh_p0",
        choices=("beh_p0", "taken_only"),
        help="ABC-1b: action weighting mode ('beh_p0' Rao-Blackwellized or 'taken_only')",
    )
    p.add_argument(
        "--actor-vh-priv-blend",
        type=float,
        default=0.0,
        help="ABC-2: >0 (e.g. 0.50) => soft PrivV_ema Rank4+HLGauss blend into ActorVH",
    )
    p.add_argument(
        "--imag-deal-anti",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="VR-3: 68-swap antithetic paired opening-deal reshuffle (M=8 -> M_eff~11)",
    )
    p.add_argument(
        "--aivat-v28",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="VR-3 A6a: pruned collinear 7d/Mr + 9 O(37) Red-5/shanten-neutral/genbutsu channels",
    )
    p.add_argument(
        "--aivat-use-vgrp",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="VR-3 A6a: strictly G^-_k-measurable H3GRP2 dV_grp/d_pts Oorasu Jacobian scaling",
    )
    p.add_argument(
        "--aivat-vgrp-ckpt",
        default="",
        help="VR-3 A6a: optional path to H3GRP2 binary for --aivat-use-vgrp",
    )
    p.add_argument(
        "--aivat-oos-shrink",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="VR-3 A6a: split lagged OOS shrinkage gate (gamma_chance vs gamma_state)",
    )
    p.add_argument(
        "--vr3-opp-cv-4cat",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="VR-3 A6b: 4-category joint score-weighted opp_cv inside VR-2 Ridge",
    )
    p.add_argument(
        "--vr3-otb-baseline",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="VR-3 A6a: opt-in OTB (2602.07078) post-scan state/Kuba baseline",
    )
    p.add_argument(
        "--draw-cv37-weight",
        type=float,
        default=0.0,
        help="VR-3 A6c: >0 (e.g. 0.25) => DrawCV-37 detached 37-tile next-draw CV head weight",
    )
    p.add_argument(
        "--draw-cv37-lr-mult",
        type=float,
        default=2.0,
        help="VR-3 A6c: Region-B AdamW LR multiplier on detached draw_cv37.* head (default 2.0)",
    )
    p.add_argument(
        "--s34-reset-prob",
        type=float,
        default=0.0,
        help="D3: >0 (e.g. 0.50) => seed completed non-heldout lanes from S3/4 archive (crn_group==1)",
    )
    p.add_argument(
        "--s34-archive-cap",
        type=int,
        default=8192,
        help="D3: bounded ring capacity of archived South-3/4 kyoku start specs (default 8192)",
    )
    p.add_argument(
        "--actor-gpa-mu-x",
        type=float,
        default=0.0,
        help="MRG-2: Smooth GPA outer mu_x in (0, 1) (e.g. 0.9866; <=0 disables GPA)",
    )
    p.add_argument(
        "--actor-gpa-mu-y",
        type=float,
        default=0.0,
        help="MRG-2: Smooth GPA outer mu_y in (0, 1] (e.g. 0.65; <=0 disables GPA)",
    )
    p.add_argument(
        "--use-hbspo",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="D2: coupled asymmetric Huber-bounded SPO surrogate (active on mb >= 2)",
    )
    p.add_argument(
        "--hbspo-eps-mult",
        type=float,
        default=1.4,
        help="D2: h_BSPO_v2 trust-region epsilon widening multiplier (default 1.4)",
    )
    p.add_argument(
        "--hbspo-r-max",
        type=float,
        default=2.0,
        help="D2: h_BSPO_v2 upper ratio cap r_max (default 2.0)",
    )
    p.add_argument(
        "--ema-beta-start",
        type=float,
        default=-1.0,
        help="D2: >=0 (e.g. 0.9606) => linearly ramp actor ema_beta_start -> ema_beta",
    )
    p.add_argument(
        "--ema-beta-ramp-gens",
        type=int,
        default=640,
        help="D2: linear ramp horizon in RL gens for --ema-beta-start -> --ema-beta (default 640)",
    )
    p.add_argument(
        "--adv-fixed-scale",
        type=float,
        default=0.0,
        help="Fixed physical advantage divisor (e.g. 0.24; 0 => off)",
    )
    p.add_argument("--alpha-q-start", type=float, default=0.0)
    p.add_argument("--alpha-q-end", type=float, default=1.0)
    p.add_argument("--alpha-q-warmup-gens", type=int, default=40)
    p.add_argument("--gae-lambda", type=float, default=0.98)
    p.add_argument(
        "--gae-lambda-critic",
        type=float,
        default=1.0,
        help="Decoupled-GAE critic lambda_V in [0.0, 1.0] (default 1.0 => unbiased MC)",
    )
    p.add_argument(
        "--gae-lam-inter-start",
        type=float,
        default=0.98,
        help="VC-PPO Decoupled-GAE inter-kyoku actor lambda start (default 0.98)",
    )
    p.add_argument(
        "--gae-lam-inter-end",
        type=float,
        default=0.98,
        help="VC-PPO Decoupled-GAE inter-kyoku actor lambda end (v7.2.1: 0.50)",
    )
    p.add_argument(
        "--gae-lam-inter-anneal-gens",
        type=int,
        default=320,
        help="Linear anneal horizon in gens for gae-lam-inter-start -> gae-lam-inter-end",
    )
