"""Production Pure Zero-RL v7.2 TPU Training Entrypoint (Full Post-Round-2.5 Feature Parity).

Supports:
- 1:1 CUDA-compatible F32 safetensors checkpoints (actor.ema / privq.ema).
- Full Tier-2 Pallas Mosaic TPU SOL kernels (16.4k dec/s EP1 / 9.7k dec/s EP2 on v6e-1).
- On-HBM Shuffled Critic Replay Ring (`--critic-replay-gens`, `--critic-replay-passes`).
- Mixed-Self Frozen League (`--league-ckpt`, `--frozen-league-frac`) + dynamic best-self pool.
- Co-Accumulated G1-TV Delayed Terminal-Verified Critic (`--tv-critic-slots`, `--tv-critic-weight`).
- Rollout-Wide Cross-Kyoku CRN Counterfactual Forks (`--fork-max-count`, `--fork-horizon`).
- Fast Duplicate-Deal Bidirectional TPU H2H Mid-Evals (`--eval-every`, `--eval-quads-per-dir`).
- Full ClearML-tailer-compatible JSONL metrics, alerts, and eval JSONs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import json
import os
import sys
import time
from pathlib import Path

_DEFAULT_SCOPED_VMEM_KIB = 73728
_scoped_vmem_kib = str(_DEFAULT_SCOPED_VMEM_KIB)
if "--scoped-vmem-kib" in sys.argv:
    idx = sys.argv.index("--scoped-vmem-kib")
    if idx + 1 < len(sys.argv):
        _scoped_vmem_kib = sys.argv[idx + 1]
_cur_libtpu = os.environ.get("LIBTPU_INIT_ARGS", "")
if "xla_tpu_scoped_vmem_limit_kib" not in _cur_libtpu:
    os.environ["LIBTPU_INIT_ARGS"] = (_cur_libtpu + f" --xla_tpu_scoped_vmem_limit_kib={_scoped_vmem_kib}").strip()

import jax
import jax.numpy as jnp
import numpy as np

from hydra3_tpu.config import (
    KernelBackend,
    V72ModelConfig,
    V72RlConfig,
    detect_tpu_kernel_config,
)
from hydra3_tpu.eval_tpu import evaluate_h2h_tpu
from hydra3_tpu.kernels.dispatch import make_kernel_ops
from hydra3_tpu.safetensors_io import (
    count_params,
    init_model_params,
    load_safetensors_params,
    params_to_numpy_f32,
    save_safetensors_numpy,
)
from hydra3_tpu.trainer import Hydra3TpuTrainer, make_initial_train_state


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hydra3 v7.2 Pure Zero-RL TPU Trainer (Post-Round-2.5)")
    p.add_argument("--preset", default="14m", choices=("14m", "14m_rec", "18m", "21m", "27m", "54m", "fast12m"))
    p.add_argument("--backend", default="tier2", choices=("xla", "tier15", "tier2"))
    p.add_argument("--tables-dir", required=True, help="Path to mahcu/assets")
    p.add_argument("--out-dir", required=True, help="Output directory for metrics, alerts, evals, checkpoints")
    p.add_argument("--init-actor", default="", help="Initial actor F32 safetensors")
    p.add_argument("--init-privq", default="", help="Initial privq F32 safetensors")
    p.add_argument("--league-ckpt", default="", help="Frozen anchor opponent safetensors (e.g. zero_rl_s1_14m)")
    p.add_argument("--frozen-league-frac", type=float, default=0.25)
    p.add_argument("--gens", type=int, default=2560)
    p.add_argument("--start-gen", type=int, default=1)
    p.add_argument("--batch-per-cohort", type=int, default=512)
    p.add_argument("--num-cohorts", type=int, default=2)
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--pack-steps", type=int, default=4)
    p.add_argument("--ppo-epochs", type=int, default=1)
    p.add_argument("--critic-epochs", type=int, default=0, help="0 => match ppo_epochs; >0 => independent critic epochs")
    p.add_argument("--num-minibatches", type=int, default=2)
    p.add_argument("--critic-warmup-gens", type=int, default=15)
    p.add_argument("--lr-warmup-gens", type=int, default=40)
    p.add_argument("--actor-lr", type=float, default=8.0e-5)
    p.add_argument("--critic-lr", type=float, default=1.0e-4)
    p.add_argument("--lr-min-ratio", type=float, default=0.20)
    p.add_argument("--clip-lo", type=float, default=0.04)
    p.add_argument("--clip-hi", type=float, default=0.06)
    p.add_argument("--kl-ema-beta", type=float, default=0.02)
    p.add_argument("--kl-old-beta", type=float, default=0.15)
    p.add_argument("--kl-unif-beta", type=float, default=0.0003)
    p.add_argument("--kl-unif-end", type=float, default=0.00015)
    p.add_argument("--ent-scale-start", type=float, default=0.0)
    p.add_argument("--ent-scale-end", type=float, default=0.0)
    p.add_argument("--ema-beta", type=float, default=0.98)
    p.add_argument("--alpha-q-start", type=float, default=0.5)
    p.add_argument("--alpha-q-end", type=float, default=1.0)
    p.add_argument("--alpha-q-warmup-gens", type=int, default=15)
    p.add_argument("--gae-lambda", type=float, default=0.98)
    p.add_argument("--utility-mode", default="arena", choices=("arena", "tenhou", "mean_rank"))
    # Production Round-2.5 Critic Signal & Replay
    p.add_argument("--critic-replay-gens", type=int, default=4)
    p.add_argument("--critic-replay-passes", type=int, default=3)
    p.add_argument("--fork-max-count", type=int, default=256)
    p.add_argument("--fork-horizon", type=int, default=16)
    p.add_argument("--fork-pair-weight", type=float, default=1.0)
    p.add_argument("--tv-critic-slots", type=int, default=4)
    p.add_argument("--tv-critic-cap", type=int, default=16384)
    p.add_argument("--tv-batch-size", type=int, default=2048)
    p.add_argument("--tv-min-fill", type=int, default=2048)
    p.add_argument("--tv-critic-weight", type=float, default=0.25)
    p.add_argument("--tv-critic-passes", type=int, default=1)
    # Inline fast TPU H2H eval & checkpointing
    p.add_argument("--eval-every", type=int, default=320)
    p.add_argument("--eval-quads-per-dir", type=int, default=256)
    p.add_argument("--eval-seed", type=int, default=81000)
    p.add_argument("--save-every", type=int, default=160)
    p.add_argument("--cpu-threads", type=int, default=22)
    p.add_argument("--seed", type=int, default=91000)
    p.add_argument("--scoped-vmem-kib", type=int, default=_DEFAULT_SCOPED_VMEM_KIB)
    # Wave-9 Algorithmic Breakthrough Pack (all opt-in; defaults preserve 100% Wave-8.5C behavior)
    p.add_argument("--wave9-vr-pack", action="store_true", help="Enable Rank #1-#5 Wave-9 VR/Fork bundle")
    p.add_argument("--privq-factorization-a", action="store_true", help="Enable PrivQ Factorization-A opp-hand encoding")
    p.add_argument("--live-vpi", action="store_true", help="VR-1A: live pi_theta expectation baseline for DR CV")
    p.add_argument("--kuba-baseline", action="store_true", help="VR-1B: Kuba optimal minimum-variance baseline")
    p.add_argument("--adaptive-dr-cstar", action="store_true", help="VR-1D: lagged-EMA per-category optimal c*_kappa")
    p.add_argument("--fix-qmse-jacobian", action="store_true", help="VR-1D: straight-through non-vanishing rank4 Jacobian")
    p.add_argument("--unify-trunc-head", action="store_true", help="VR-1C: unify horizon truncation bootstrap with Q_priv")
    p.add_argument("--fork-delta-p", action="store_true", help="Bet #1: 4D zero-sum delta-p CRN fork supervision")
    p.add_argument("--fork-delta-p-weight", type=float, default=1.0)
    p.add_argument("--fork-delta-u-weight", type=float, default=0.5)
    p.add_argument("--fork-triangle-k3", action="store_true", help="Bet #1: 3-action triangle (K=3) CRN forks")
    p.add_argument("--fork-stop-at-kyoku", action="store_true", help="Bet #1: freeze fork lanes at kyoku boundary")
    p.add_argument("--fork-asi-ppi", action="store_true", help="Bet #2: two-stage cost-aware ASI/PPI Madow PPS forks")
    p.add_argument("--fork-asi-cand-cap", type=int, default=1024)
    p.add_argument("--fork-asi-unif-frac", type=float, default=0.25)
    p.add_argument("--schedule-mode", default="cosine", choices=("cosine", "powerlaw"))
    p.add_argument("--lr-power", type=float, default=0.5)
    p.add_argument("--kl-unif-power", type=float, default=0.3)
    p.add_argument("--adv-spread-filter-q", type=float, default=0.0)
    p.add_argument("--adv-spread-filter-floor", type=float, default=0.0)
    p.add_argument("--adv-spread-min", type=float, default=0.0)
    args = p.parse_args()
    if args.wave9_vr_pack:
        args.live_vpi = True
        args.kuba_baseline = True
        args.adaptive_dr_cstar = True
        args.fix_qmse_jacobian = True
        args.unify_trunc_head = True
        args.fork_delta_p = True
        args.fork_triangle_k3 = True
        args.fork_asi_ppi = True
    return args


def _check_alerts(m: dict[str, float], hist: list[dict[str, float]] | None = None) -> list[dict]:
    alerts = []
    g = int(m["gen"])
    if m.get("nonfinite", 0.0) > 0.0:
        alerts.append({"level": "RED", "rule": "nonfinite_grad", "gen": g, "val": m["nonfinite"]})
    if m.get("ep0_init_kl", 0.0) > 1.0e-4:
        alerts.append({"level": "RED", "rule": "ep0_init_kl_spike", "gen": g, "val": m["ep0_init_kl"]})
    if "actor/entropy" in m:
        ent = m["actor/entropy"]
        if ent < 0.18:
            alerts.append({"level": "RED", "rule": "entropy_collapse", "gen": g, "val": ent})
        elif ent < 0.30:
            alerts.append({"level": "YELLOW", "rule": "entropy_low", "gen": g, "val": ent})
        elif ent > 2.5:
            alerts.append({"level": "RED", "rule": "entropy_explosion", "gen": g, "val": ent})
        elif ent > 2.2:
            alerts.append({"level": "YELLOW", "rule": "entropy_high", "gen": g, "val": ent})
    if "actor/approx_kl" in m:
        akl = m["actor/approx_kl"]
        if akl > 0.05:
            alerts.append({"level": "RED", "rule": "approx_kl_explode", "gen": g, "val": akl})
        elif akl > 0.02:
            alerts.append({"level": "YELLOW", "rule": "approx_kl_explode", "gen": g, "val": akl})
    if g > 50 and "kl_ema" in m:
        kle = m["kl_ema"]
        if kle > 0.09:
            alerts.append({"level": "RED", "rule": "kl_ema_spike", "gen": g, "val": kle})
        elif kle > 0.05:
            alerts.append({"level": "YELLOW", "rule": "kl_ema_spike", "gen": g, "val": kle})
    agn = m.get("actor_grad_norm", 0.0)
    cgn = m.get("critic_grad_norm", 0.0)
    if agn > 50.0 or cgn > 50.0:
        alerts.append({"level": "RED", "rule": "grad_norm_explode", "gen": g, "actor_gn": agn, "critic_gn": cgn})
    elif agn > 10.0 or cgn > 10.0:
        alerts.append({"level": "YELLOW", "rule": "grad_norm_spike", "gen": g, "actor_gn": agn, "critic_gn": cgn})
    if g > 20 and "adv_std" in m:
        astd = m["adv_std"]
        if astd < 1.0e-4 or astd > 20.0:
            alerts.append({"level": "RED", "rule": "adv_std_collapse_or_explode", "gen": g, "val": astd})
        elif astd < 0.01 or astd > 5.0:
            alerts.append({"level": "YELLOW", "rule": "adv_std_collapse_or_explode", "gen": g, "val": astd})
    # Rolling 10-gen fork calibration check (immune to single-gen 64-pair binomial noise!)
    recent = (hist[-9:] if hist else []) + [m]
    if g > 50 and len(recent) >= 5 and m.get("fork_unif_valid", 0.0) >= 16.0 and "fork_sign_acc" in m:
        fsa_mean = sum(x.get("fork_sign_acc", 0.5) for x in recent) / len(recent)
        fsl_mean = sum(x.get("fork_gap_slope", 0.0) for x in recent) / len(recent)
        if fsa_mean < 0.40 and fsl_mean < 0.0:
            alerts.append({"level": "RED", "rule": "fork_sign_inverted", "gen": g, "val": fsa_mean, "slope": fsl_mean})
        elif fsa_mean < 0.46:
            alerts.append({"level": "YELLOW", "rule": "fork_sign_low", "gen": g, "val": fsa_mean, "slope": fsl_mean})
    # Rolling 5-gen deal-in collapse check (catches defensive degradation like 0.40 -> 0.55)
    recent5 = recent[-5:]
    if g > 50 and len(recent5) >= 5 and "dealin_per_kyoku" in m:
        dl_mean = sum(x.get("dealin_per_kyoku", 0.4) for x in recent5) / len(recent5)
        if dl_mean > 0.54:
            alerts.append({"level": "RED", "rule": "dealin_spike", "gen": g, "val": dl_mean})
        elif dl_mean > 0.48:
            alerts.append({"level": "YELLOW", "rule": "dealin_spike", "gen": g, "val": dl_mean})
    if g > 50 and m.get("critic/q_act_rk4_ce", 0.0) > 1.45:
        alerts.append({"level": "RED", "rule": "critic_divergence", "gen": g, "val": m["critic/q_act_rk4_ce"]})
    if g > 50 and "tv_unif/tv_q_rk4_ce" in m:
        tv_ce = m["tv_unif/tv_q_rk4_ce"]
        tv_mse = m.get("tv_unif/tv_q_mse", 0.0)
        if tv_ce > 1.45:
            alerts.append({"level": "RED", "rule": "tv_critic_divergence", "gen": g, "val": tv_ce})
        elif tv_mse > 1.0:
            alerts.append({"level": "YELLOW", "rule": "tv_critic_divergence", "gen": g, "val": tv_mse})
        # TV ring memorization check: held-out uniform CE minus prioritized train CE
        tv_tr_ce = m.get("tv/tv_q_rk4_ce", m.get("tv_rk4_ce", 0.0))
        if tv_tr_ce > 0.0 and m.get("tv_active", 0.0) > 0.0:
            gaps = [
                (x.get("tv_unif/tv_q_rk4_ce", 0.0) - x.get("tv/tv_q_rk4_ce", x.get("tv_rk4_ce", 0.0)))
                for x in recent[-3:]
                if x.get("tv/tv_q_rk4_ce", x.get("tv_rk4_ce", 0.0)) > 0.0 and x.get("tv_unif/tv_q_rk4_ce", 0.0) > 0.0
            ]
            if len(gaps) >= 3:
                gap_mean = sum(gaps) / len(gaps)
                if gap_mean > 0.22:
                    alerts.append({"level": "RED", "rule": "tv_overfit_gap", "gen": g, "val": gap_mean, "train_ce": tv_tr_ce, "unif_ce": tv_ce})
                elif gap_mean > 0.12:
                    alerts.append({"level": "YELLOW", "rule": "tv_overfit_gap", "gen": g, "val": gap_mean, "train_ce": tv_tr_ce, "unif_ce": tv_ce})
    return alerts


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    eval_dir = out_dir / "evals"
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    alerts_path = out_dir / "tpu_alerts.jsonl"

    import _mahcu_tpu_ext as mext  # built by hydra3_tpu/cpp

    backend: KernelBackend = args.backend  # type: ignore[assignment]
    kcfg = detect_tpu_kernel_config(backend)
    if kcfg.platform != "tpu":
        backend = "xla"
    print(f"[TPU] Detected {kcfg} -> active backend={backend}", flush=True)

    actor_cfg = V72ModelConfig.from_preset(args.preset, is_priv_qcritic=False)
    privq_cfg = V72ModelConfig.from_preset(args.preset, is_priv_qcritic=True)
    rl_cfg = V72RlConfig(
        gens=args.gens,
        batch_per_cohort=args.batch_per_cohort,
        num_cohorts=args.num_cohorts,
        horizon=args.horizon,
        tc_mult=16,
        utility_mode=args.utility_mode,
        ppo_epochs=args.ppo_epochs,
        critic_epochs=args.critic_epochs,
        num_minibatches=args.num_minibatches,
        critic_warmup_gens=args.critic_warmup_gens,
        lr_warmup_gens=args.lr_warmup_gens,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        lr_min_ratio=args.lr_min_ratio,
        clip_lo=args.clip_lo,
        clip_hi=args.clip_hi,
        kl_ema_beta=args.kl_ema_beta,
        kl_old_beta=args.kl_old_beta,
        kl_unif_beta=args.kl_unif_beta,
        kl_unif_end=args.kl_unif_end,
        ent_scale_start=args.ent_scale_start,
        ent_scale_end=args.ent_scale_end,
        ema_beta=args.ema_beta,
        alpha_q_start=args.alpha_q_start,
        alpha_q_end=args.alpha_q_end,
        alpha_q_warmup_gens=args.alpha_q_warmup_gens,
        gae_lambda=args.gae_lambda,
        critic_replay_gens=args.critic_replay_gens,
        critic_replay_passes=args.critic_replay_passes,
        frozen_league_frac=args.frozen_league_frac,
        fork_max_count=args.fork_max_count,
        fork_horizon=args.fork_horizon,
        fork_pair_weight=args.fork_pair_weight,
        tv_critic_slots=args.tv_critic_slots,
        tv_critic_cap=args.tv_critic_cap,
        tv_batch_size=args.tv_batch_size,
        tv_min_fill=args.tv_min_fill,
        tv_critic_weight=args.tv_critic_weight,
        tv_critic_passes=args.tv_critic_passes,
        privq_factorization_a=args.privq_factorization_a,
        live_vpi=args.live_vpi,
        kuba_baseline=args.kuba_baseline,
        adaptive_dr_cstar=args.adaptive_dr_cstar,
        fix_qmse_jacobian=args.fix_qmse_jacobian,
        unify_trunc_head=args.unify_trunc_head,
        fork_delta_p=args.fork_delta_p,
        fork_delta_p_weight=args.fork_delta_p_weight,
        fork_delta_u_weight=args.fork_delta_u_weight,
        fork_triangle_k3=args.fork_triangle_k3,
        fork_stop_at_kyoku=args.fork_stop_at_kyoku,
        fork_asi_ppi=args.fork_asi_ppi,
        fork_asi_cand_cap=args.fork_asi_cand_cap,
        fork_asi_unif_frac=args.fork_asi_unif_frac,
        schedule_mode=args.schedule_mode,
        lr_power=args.lr_power,
        kl_unif_power=args.kl_unif_power,
        adv_spread_filter_q=args.adv_spread_filter_q,
        adv_spread_filter_floor=args.adv_spread_filter_floor,
        adv_spread_min=args.adv_spread_min,
    )

    dev = jax.devices()[0]
    ap = load_safetensors_params(args.init_actor, actor_cfg, strict=True) if args.init_actor else init_model_params(actor_cfg, seed=args.seed)
    qp = load_safetensors_params(args.init_privq, privq_cfg, strict=True) if args.init_privq else init_model_params(privq_cfg, seed=args.seed + 1)
    print(f"[MODEL] Actor={count_params(ap):,} | PrivQ={count_params(qp):,}", flush=True)

    # Frozen anchor league pool (committed to active device so rotating opponents never recompile!)
    s1_ref_raw = load_safetensors_params(args.league_ckpt, actor_cfg, strict=True) if args.league_ckpt else jax.tree.map(jnp.copy, ap)
    s1_ref = jax.device_put(s1_ref_raw, dev)
    league_pool = [s1_ref] if args.frozen_league_frac > 0.0 else []
    best_s1_pl120 = -1.0e9

    # Allocate 2 dedicated aux cohorts for 2-cohort CPU-TPU eval / CRN fork ping-pong!
    aux_cohorts = 2 if (args.eval_every > 0 or args.fork_max_count > 0) else 0
    pool = mext.MahCuTpuPool(
        args.tables_dir,
        args.batch_per_cohort,
        args.num_cohorts + aux_cohorts,
        args.cpu_threads,
        args.seed,
        0,
        16,
        privq_factorization_a=args.privq_factorization_a,
    )
    for c in range(args.num_cohorts):
        pool.reset_cohort(c, True)

    tr_ops, ro_ops = make_kernel_ops(backend)
    state = make_initial_train_state(ap, qp, actor_cfg, privq_cfg, seed=args.seed + 7, device=dev)
    trainer = Hydra3TpuTrainer(
        actor_cfg,
        privq_cfg,
        rl_cfg,
        pack_steps=args.pack_steps,
        kernel_ops=tr_ops,
        rollout_kernel_ops=ro_ops,
        device=dev,
        seed=args.seed,
    )

    total_decs = (args.start_gen - 1) * args.num_cohorts * args.horizon * args.batch_per_cohort
    t_run0 = time.perf_counter()

    # Single-worker background writer overlaps disk safetensors flush with the next TPU gen!
    save_executor = ThreadPoolExecutor(max_workers=1)
    pending_save: Future | None = None

    def _submit_async_save(
        file_blobs: list[tuple[Path, dict[str, np.ndarray]]],
        meta_payload: tuple[Path, str] | None = None,
    ) -> None:
        nonlocal pending_save
        if pending_save is not None:
            pending_save.result()

        def _write_all() -> None:
            for p_dst, np_blob in file_blobs:
                save_safetensors_numpy(p_dst, np_blob)
            if meta_payload is not None:
                m_path, m_txt = meta_payload
                tmp_m = m_path.with_name(m_path.name + ".tmp")
                tmp_m.write_text(m_txt)
                os.replace(tmp_m, m_path)

        pending_save = save_executor.submit(_write_all)

    alert_hist: list[dict[str, float]] = []
    try:
        for gen in range(args.start_gen, args.gens + 1):
            # Rotate frozen league opponent: 50% S1 anchor, 50% best Stage-2 snapshots once populated
            opp_p = None
            if league_pool:
                if len(league_pool) == 1 or (gen & 1) == 1:
                    opp_p = league_pool[0]
                else:
                    opp_p = league_pool[1 + ((gen // 2) % (len(league_pool) - 1))]

            state, m = trainer.run_generation(state, pool, gen=gen, league_opp=opp_p)
            total_decs += int(m["decisions"])
            m["total_decisions"] = float(total_decs)
            m["wall_s"] = time.perf_counter() - t_run0

            alerts = _check_alerts(m, alert_hist)
            alert_hist.append(m)
            if len(alert_hist) > 20:
                alert_hist.pop(0)
            with metrics_path.open("a") as f:
                f.write(json.dumps(m) + "\n")
            if alerts:
                with alerts_path.open("a") as f:
                    for a in alerts:
                        f.write(json.dumps(a) + "\n")

            print(
                f"[gen {gen:4d}/{args.gens}] {m['decisions_per_sec']:7,.0f} dec/s | "
                f"gen={m['gen_s']:.2f}s (r={m['rollout_s']:.2f} sw={m['sweep_gae_s']:.2f} "
                f"fk={m['fork_s']:.2f} a={m['actor_upd_s']:.2f} c={m['critic_upd_s']:.2f}) | "
                f"ent={m.get('actor/entropy', 0.0):.3f} q_ce={m.get('critic/q_act_rk4_ce', 0.0):.3f} "
                f"f_acc={m.get('fork_sign_acc', 0.0):.3f} f_sl={m.get('fork_gap_slope', 0.0):.2f} "
                f"tv_ce={m.get('tv_unif/tv_q_rk4_ce', 0.0):.3f} dealin={m.get('dealin_per_kyoku', 0.0):.3f} "
                f"gn={m['actor_grad_norm']:.2f}/{m['critic_grad_norm']:.2f} nf={int(m['nonfinite'])} al={len(alerts)}",
                flush=True,
            )

            # Non-blocking periodic & milestone checkpoint saves (host snapshot -> async atomic flush)
            if (args.save_every > 0 and gen % args.save_every == 0) or gen == args.gens:
                blobs = [
                    (out_dir / "actor.ema.safetensors", params_to_numpy_f32(state.actor_ema)),
                    (out_dir / "privq.ema.safetensors", params_to_numpy_f32(state.privq_ema)),
                    (out_dir / "actor.latest.safetensors", params_to_numpy_f32(state.actor)),
                    (out_dir / "privq.latest.safetensors", params_to_numpy_f32(state.privq)),
                ]
                meta_txt = json.dumps({"gen": int(gen), "total_decisions": int(total_decs), "ts": time.time()})
                _submit_async_save(blobs, (out_dir / "checkpoint_meta.json", meta_txt))

            # Fast duplicate-deal bidirectional TPU H2H mid-eval vs S1 anchor!
            if args.eval_every > 0 and (gen % args.eval_every == 0 or gen == args.gens):
                tag = f"gen{gen:04d}"
                a_ema_np = params_to_numpy_f32(state.actor_ema)
                q_ema_np = params_to_numpy_f32(state.privq_ema)
                _submit_async_save([
                    (out_dir / f"actor.ema.{tag}.safetensors", a_ema_np),
                    (out_dir / f"privq.ema.{tag}.safetensors", q_ema_np),
                ])
                ev_res = evaluate_h2h_tpu(
                    state.actor_ema,
                    s1_ref,
                    actor_cfg,
                    pool,
                    cohort=args.num_cohorts,
                    cohort2=args.num_cohorts + 1,
                    eval_seed=args.eval_seed,
                    num_quads_per_dir=args.eval_quads_per_dir,
                    rollout_kernel_ops=ro_ops,
                    device=dev,
                )
                ev_res["gen"] = int(gen)
                ev_res["opp_type"] = "s1_h2h"
                ev_res["opponent"] = "s1_h2h"
                ev_path = eval_dir / f"{tag}_vs_s1_h2h.json"
                ev_path.write_text(json.dumps(ev_res, indent=2))
                print(
                    f"  [EVAL {tag} vs S1] {ev_res['games']}g ({ev_res['games_per_sec']:.1f} g/s, {ev_res['wall_s']:.1f}s) | "
                    f"PL120={ev_res['arena_pl120']:+.2f}±{ev_res['arena_pl120_se']:.2f} "
                    f"[{ev_res['arena_pl120_ci95_lo']:+.2f}, {ev_res['arena_pl120_ci95_hi']:+.2f}] | "
                    f"pt7d={ev_res['pt7d']:+.2f} MR={ev_res['mean_rank']:.4f} "
                    f"call={ev_res['call_rate']:.3f} riichi={ev_res['riichi_rate']:.3f}",
                    flush=True,
                )
                if ev_res["arena_pl120"] > best_s1_pl120:
                    best_s1_pl120 = ev_res["arena_pl120"]
                    _submit_async_save([
                        (out_dir / "actor.ema.best.safetensors", a_ema_np),
                        (out_dir / "privq.ema.best.safetensors", q_ema_np),
                    ])
                    if league_pool and ev_res["arena_pl120"] > 2.0:
                        league_pool.append(jax.device_put(jax.tree.map(jnp.copy, state.actor_ema), dev))
                        if len(league_pool) > 5:
                            league_pool.pop(1)  # keep index 0 = S1 anchor + 4 latest best snapshots!
    finally:
        if pending_save is not None:
            pending_save.result()
        save_executor.shutdown(wait=True)


if __name__ == "__main__":
    main()
