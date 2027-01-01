"""Training loop orchestration and `main` entrypoint for v7.2 RL training."""

from __future__ import annotations

import atexit
import contextlib
import signal
import time
from pathlib import Path
from typing import Any

import jax
import numpy as np

from hydra3_tpu.cli.train_rl.alerts import _check_alerts
from hydra3_tpu.cli.train_rl.args import parse_args
from hydra3_tpu.cli.train_rl.checkpointing import CheckpointCoordinator
from hydra3_tpu.cli.train_rl.config_resolve import _resolve_actor_b2_meta
from hydra3_tpu.cli.train_rl.eval_hooks import (
    maybe_run_inline_eval,
    maybe_snapshot_edm2,
    maybe_snapshot_league,
    maybe_snapshot_soup,
)
from hydra3_tpu.cli.train_rl.io_utils import (
    _needs_preempt_flush,
    _should_flush_periodic_bundle,
)
from hydra3_tpu.cli.train_rl.league import (
    _DEFAULT_STYLE4,
    _compute_pfsp_weights,
    _extract_style4_from_metadata,
    _extract_style4_from_metrics,
    _find_proactive_purge_idx,
    _update_league_slot_stats,
)
from hydra3_tpu.cli.train_rl.league_runtime import LeagueRuntime, setup_league_runtime
from hydra3_tpu.cli.train_rl.model_setup import ModelArtifacts, load_model_artifacts
from hydra3_tpu.cli.train_rl.rl_config_builder import build_rl_config
from hydra3_tpu.cli.train_rl.startup import StartupState, prepare_startup
from hydra3_tpu.cli.train_rl.telemetry_log import (
    _prune_jsonl_from_gen,
    log_generation,
    log_startup_summary,
    record_generation_metrics,
)
from hydra3_tpu.cli.train_rl.trainer_setup import TrainerRuntime, build_trainer
from hydra3_tpu.config import V72RlConfig
from hydra3_tpu.optim import resolve_opt_mode
from hydra3_tpu.trainer.generation.kl_rollback import KLRollbackRepeatError


def run_training_loop(
    startup: StartupState,
    model: ModelArtifacts,
    league: LeagueRuntime,
    runtime: TrainerRuntime,
    rl_cfg: V72RlConfig,
    *,
    actor_b2_meta: dict[str, Any],
    resolved_opt: str,
) -> None:
    """Run the generation loop, inline evals/snapshots, checkpointing, and cleanup."""
    args = startup.args
    alerts_path = startup.alerts_path
    from_scratch = startup.from_scratch
    init_actor_path = startup.init_actor_path
    metrics_path = startup.metrics_path
    stage_start_gen = startup.stage_start_gen
    stage_target_gens = startup.stage_target_gens
    start_gen = startup.start_gen
    pool = runtime.pool
    state = runtime.state
    trainer = runtime.trainer
    total_decs = runtime.total_decs
    t_run0 = runtime.t_run0
    best_s1_pl120 = league.best_s1_pl120
    eff_anchor_weight = league.eff_anchor_weight
    league_pool = league.league_pool
    league_slot_eff_n = league.league_slot_eff_n
    league_slot_games = league.league_slot_games
    league_slot_pl_sum = league.league_slot_pl_sum
    league_slot_target_g = league.league_slot_target_g
    n_pinned_anchors = league.n_pinned_anchors
    pin_init_anchor = league.pin_init_anchor
    static_league_opp_weights = league.static_league_opp_weights
    preempt_requested = False

    def _on_signal(signum: int, _frame: Any) -> None:
        nonlocal preempt_requested
        preempt_requested = True
        print(
            f"[SIGNAL] Received signal {signum}; will flush preemption-proof resume_bundle after current gen.",
            flush=True,
        )

    for _sig in (signal.SIGTERM, signal.SIGINT):
        with contextlib.suppress(ValueError, OSError):
            signal.signal(_sig, _on_signal)

    coord = CheckpointCoordinator(
        startup,
        model,
        league,
        runtime,
        rl_cfg,
        actor_b2_meta=actor_b2_meta,
        resolved_opt=resolved_opt,
    )
    _evict_league_slot = coord.evict_league_slot
    latest_style4: list[float] = (
        _extract_style4_from_metadata(init_actor_path) if init_actor_path else list(_DEFAULT_STYLE4)
    )

    alert_hist: list[dict[str, float]] = []
    xprof_active = False
    last_saved_gen = start_gen - 1
    if start_gen > 1 and startup.same_out_dir_resume:
        pruned_m = _prune_jsonl_from_gen(metrics_path, start_gen)
        pruned_a = _prune_jsonl_from_gen(alerts_path, start_gen)
        if pruned_m > 0 or pruned_a > 0:
            print(
                f"[RESUME] Pruned uncommitted JSONL rows >= gen {start_gen}: "
                f"metrics={pruned_m}, alerts={pruned_a}",
                flush=True,
            )
    r12_dash: Any = None
    r12_panel_path = str(getattr(args, "r12_dashboard_panel", "") or "").strip()
    if r12_panel_path:
        from hydra3_tpu.cli.train_rl.r12_dashboard import R12DashboardRunner

        r12_dash = R12DashboardRunner(
            out_dir=startup.out_dir,
            panel_path=r12_panel_path,
            actor_cfg=startup.actor_cfg,
            init_actor_params=state.actor,
            bc_logits_path=str(getattr(args, "r12_dashboard_bc_logits", "") or "").strip(),
            bc_ckpt_path=str(getattr(args, "r12_dashboard_bc_ckpt", "") or "").strip(),
            every=int(getattr(args, "r12_dashboard_every", 0) or 0),
            explicit_gens=str(getattr(args, "r12_dashboard_gens", "") or ""),
            rank_rows=int(getattr(args, "r12_dashboard_rank_rows", 2048) or 2048),
            credit_audit=bool(getattr(args, "r12_dashboard_credit_audit", True)),
            kernel_ops=runtime.ro_ops,
            start_gen=start_gen,
        )
    try:
        for gen in range(start_gen, args.gens + 1):
            if args.xprof_dir and not xprof_active and gen == int(args.xprof_start_gen):
                jax.block_until_ready((state.actor, state.privq))
                Path(args.xprof_dir).mkdir(parents=True, exist_ok=True)
                jax.profiler.start_trace(args.xprof_dir)
                xprof_active = True
                print(
                    f"[XPROF] Started live TPU trace -> {args.xprof_dir} at gen {gen}", flush=True
                )
            eff_stage_len = (
                int(stage_target_gens)
                if int(stage_target_gens) > 0
                else max(1, int(args.gens) - int(stage_start_gen))
            )
            stage_prog = min(
                1.0,
                max(
                    0.0,
                    float(gen - int(stage_start_gen) - 1) / float(max(1, eff_stage_len - 1)),
                ),
            )
            lam_shor_cur = float(rl_cfg.league_pfsp_lam_shor_start) + stage_prog * (
                float(rl_cfg.league_pfsp_lam_shor_end) - float(rl_cfg.league_pfsp_lam_shor_start)
            )
            if league_pool:
                if static_league_opp_weights is not None:
                    if len(static_league_opp_weights) != len(league_pool):
                        raise RuntimeError(
                            f"Static --league-opp-weights count ({len(static_league_opp_weights)}) "
                            f"!= league_pool size ({len(league_pool)})"
                        )
                    pfsp_w: np.ndarray | None = static_league_opp_weights
                else:
                    pfsp_w = _compute_pfsp_weights(
                        len(league_pool),
                        anchor_weight=eff_anchor_weight,
                        has_anchor=pin_init_anchor,
                        n_anchors=n_pinned_anchors,
                        slot_pl_sum=league_slot_pl_sum,
                        slot_games=league_slot_eff_n,
                        mode=args.league_pfsp_mode,
                        eb_prior_n=float(rl_cfg.league_pfsp_prior_n),
                        pl_scale=float(rl_cfg.league_pfsp_t_pl),
                        pfsp_power=float(rl_cfg.league_pfsp_power),
                        c_ucb=float(rl_cfg.league_pfsp_c_ucb),
                        lam_shor=lam_shor_cur,
                        min_anchor_weight=float(rl_cfg.league_min_anchor_weight),
                        min_dynamic_weight=float(rl_cfg.league_min_dynamic_weight),
                        anchor_relax_pl=float(args.league_anchor_relax_pl),
                        anchor_weight_floor=float(args.league_anchor_weight_floor),
                    )
            else:
                pfsp_w = None
            league_slot_deficit = (
                np.array(
                    [
                        (
                            -1.0e12
                            if (pfsp_w is not None and float(pfsp_w[i]) <= 1.0e-12)
                            else (float(t) - float(g))
                        )
                        for i, (t, g) in enumerate(zip(league_slot_target_g, league_slot_games))
                    ],
                    dtype=np.float64,
                )
                if (league_pool and static_league_opp_weights is None)
                else None
            )
            league_live_active = bool(
                league_pool and (pfsp_w is not None) and (float(np.sum(pfsp_w)) > 1.0e-12)
            )
            run_r12_now = bool((r12_dash is not None) and r12_dash.should_run(gen))
            pre_audit_kw: dict[str, Any] = (
                {"pre_actor_audit_fn": r12_dash.make_pre_actor_audit_fn()}
                if (run_r12_now and r12_dash is not None)
                else {}
            )
            state, m = trainer.run_generation(
                state,
                pool,
                gen=gen,
                league_pool=league_pool if league_live_active else None,
                league_opp_weights=pfsp_w if league_live_active else None,
                league_slot_deficit=league_slot_deficit if league_live_active else None,
                **pre_audit_kw,
            )
            if xprof_active and gen >= int(args.xprof_end_gen):
                jax.block_until_ready((state.actor, state.privq))
                jax.profiler.stop_trace()
                xprof_active = False
                print(
                    f"[XPROF] Stopped live TPU trace at gen {gen} -> {args.xprof_dir}", flush=True
                )
            total_decs += int(m["decisions"])
            m["from_scratch"] = bool(from_scratch)
            m["total_decisions"] = float(total_decs)
            m["wall_s"] = time.perf_counter() - t_run0
            m["league_pool_size"] = float(len(league_pool))
            if float(m.get("hero_kyokus_done", m.get("kyokus_done", 0.0))) > 0.0:
                latest_style4 = _extract_style4_from_metrics(m)
            if league_pool:
                gen_total_opp_games = float(
                    sum(
                        float(cnt_g)
                        for _, cnt_g in trainer.last_league_slot_stats.values()
                        if float(cnt_g) > 0.0
                    )
                )
                _update_league_slot_stats(
                    league_slot_pl_sum,
                    league_slot_eff_n,
                    league_slot_games,
                    trainer.last_league_slot_stats,
                    max_eff_n=float(rl_cfg.league_pfsp_eff_n_cap),
                )
                assert pfsp_w is not None
                if gen_total_opp_games > 0.0:
                    pfsp_w_sum = max(float(np.sum(pfsp_w)), 1.0e-12)
                    for slot_i in range(len(league_pool)):
                        league_slot_target_g[slot_i] = (
                            float(league_slot_target_g[slot_i])
                            + (float(pfsp_w[slot_i]) / pfsp_w_sum) * gen_total_opp_games
                        )
                prior_n_eff = max(float(rl_cfg.league_pfsp_prior_n), 1.0e-6)
                for slot_i in range(len(league_pool)):
                    pl_hat_i = league_slot_pl_sum[slot_i] / (
                        league_slot_eff_n[slot_i] + prior_n_eff
                    )
                    m[f"league_slot_{slot_i}_pl120"] = float(pl_hat_i)
                    m[f"league_slot_{slot_i}_w"] = float(pfsp_w[slot_i])
                    m[f"league_slot_{slot_i}_games"] = float(league_slot_games[slot_i])
                    m[f"league_slot_{slot_i}_target_g"] = float(league_slot_target_g[slot_i])
                # P0-5 L2: Proactive purge of strongly dominated dynamic slots (eff_n >= 80, pl_hat > +25)
                n_pin_eff = n_pinned_anchors if pin_init_anchor else 0
                n_purged = 0
                while True:
                    purge_idx = _find_proactive_purge_idx(
                        league_slot_pl_sum,
                        league_slot_eff_n,
                        n_pin_eff,
                        eb_prior_n=float(rl_cfg.league_pfsp_prior_n),
                    )
                    if purge_idx is None:
                        break
                    _evict_league_slot(purge_idx)
                    n_purged += 1
                if n_purged > 0:
                    m["league_pool_size"] = float(len(league_pool))
                    m["league_purged_slots"] = float(n_purged)

            alerts = _check_alerts(
                m,
                alert_hist,
                kl_ref_frozen_bc=bool(rl_cfg.kl_ref_frozen_bc),
                ref_reset_every=int(rl_cfg.ref_reset_every),
            )
            if run_r12_now and r12_dash is not None:
                m.update(
                    r12_dash.run_cut(
                        gen=gen,
                        actor_params=state.actor,
                        total_decisions=total_decs,
                        metrics=m,
                    )
                )
            record_generation_metrics(metrics_path, alerts_path, m, alerts, alert_hist)
            log_generation(args, rl_cfg, gen, m, alerts)

            if float(m.get("kl_rollback_repeat_halt", 0.0)) > 0.5:
                if last_saved_gen != gen:
                    print(
                        f"[KL-ROLLBACK][REPEAT-HALT] Flushing synchronous resume_bundle at gen={gen} "
                        "before halting...",
                        flush=True,
                    )
                    coord.flush_checkpoint_bundle(
                        gen,
                        synchronous=True,
                        state=state,
                        total_decs=total_decs,
                        best_s1_pl120=best_s1_pl120,
                        latest_style4=latest_style4,
                    )
                    last_saved_gen = gen
                raise KLRollbackRepeatError(
                    f"Consecutive KL rollbacks triggered repeat-halt at gen={gen} "
                    f"(count={round(float(m.get('kl_rollback_count', 0.0)))}, "
                    f"consec={round(float(m.get('kl_rollback_consecutive', 0.0)))})"
                )

            maybe_snapshot_league(
                startup,
                league,
                runtime,
                rl_cfg,
                actor_b2_meta=actor_b2_meta,
                resolved_opt=resolved_opt,
                coord=coord,
                gen=gen,
                state=state,
                m=m,
                total_decs=total_decs,
            )

            ran_inline_eval, best_s1_pl120, best_improved = maybe_run_inline_eval(
                startup,
                league,
                runtime,
                rl_cfg,
                actor_b2_meta=actor_b2_meta,
                resolved_opt=resolved_opt,
                coord=coord,
                gen=gen,
                state=state,
                total_decs=total_decs,
                latest_style4=latest_style4,
                best_s1_pl120=best_s1_pl120,
                preempt_requested=preempt_requested,
            )
            maybe_snapshot_soup(
                startup,
                runtime,
                rl_cfg,
                actor_b2_meta=actor_b2_meta,
                resolved_opt=resolved_opt,
                coord=coord,
                gen=gen,
                state=state,
                total_decs=total_decs,
                latest_style4=latest_style4,
                ran_inline_eval=ran_inline_eval,
                preempt_requested=preempt_requested,
            )
            maybe_snapshot_edm2(
                startup,
                runtime,
                rl_cfg,
                actor_b2_meta=actor_b2_meta,
                resolved_opt=resolved_opt,
                coord=coord,
                gen=gen,
                total_decs=total_decs,
                latest_style4=latest_style4,
            )
            if _should_flush_periodic_bundle(
                gen,
                save_every=args.save_every,
                target_gens=args.gens,
                best_improved=best_improved,
                pin_resume_gens=startup.pin_resume_gens,
            ):
                coord.flush_checkpoint_bundle(
                    gen,
                    synchronous=(gen == args.gens or preempt_requested),
                    state=state,
                    total_decs=total_decs,
                    best_s1_pl120=best_s1_pl120,
                    latest_style4=latest_style4,
                )
                last_saved_gen = gen

            if preempt_requested:
                if _needs_preempt_flush(
                    gen, preempt_requested=preempt_requested, last_saved_gen=last_saved_gen
                ):
                    print(
                        f"[PREEMPT] Flushing synchronous preemption-proof resume_bundle at gen={gen}...",
                        flush=True,
                    )
                    coord.flush_checkpoint_bundle(
                        gen,
                        synchronous=True,
                        state=state,
                        total_decs=total_decs,
                        best_s1_pl120=best_s1_pl120,
                        latest_style4=latest_style4,
                    )
                    last_saved_gen = gen
                else:
                    coord.wait_pending_save()
                    print(
                        f"[PREEMPT] resume_bundle already flushed at gen={gen}; "
                        "skipping duplicate preempt flush to preserve resume_bundle.prev.",
                        flush=True,
                    )
                break
    finally:
        try:
            if xprof_active:
                with contextlib.suppress(Exception):
                    jax.block_until_ready((state.actor, state.privq))
                try:
                    jax.profiler.stop_trace()
                    print(
                        f"[XPROF] Stopped live TPU trace in finally -> {args.xprof_dir}", flush=True
                    )
                finally:
                    xprof_active = False
            if coord.pending_save is not None:
                coord.pending_save.result()
        finally:
            try:
                coord.shutdown()
            finally:
                atexit.unregister(trainer.close)
                trainer.close()


def main() -> None:
    args = parse_args()
    startup = prepare_startup(args)
    rl_cfg = build_rl_config(
        args,
        use_muon=startup.use_muon,
        ent_cat_w=startup.ent_cat_w,
        kl_unif_fwd_cat_w=startup.kl_unif_fwd_cat_w,
        league_mix=startup.league_mix,
        edm2_sigmas=startup.edm2_sigmas,
        eff_actor_anchor_wd=startup.eff_actor_anchor_wd,
        stage_start_gen=startup.stage_start_gen,
        stage_target_gens=startup.stage_target_gens,
        wire_version=startup.wire_version,
    )
    actor_b2_meta = _resolve_actor_b2_meta(rl_cfg, init_actor_path=startup.init_actor_path)
    resolved_opt = resolve_opt_mode(rl_cfg)
    log_startup_summary(
        args,
        rl_cfg,
        resolved_opt=resolved_opt,
        kcfg=startup.kcfg,
        backend=startup.backend,
        git_sha=startup.git_sha,
        actor_cfg=startup.actor_cfg,
        privq_cfg=startup.privq_cfg,
        privq_preset=startup.privq_preset,
    )
    model = load_model_artifacts(
        startup, rl_cfg, actor_b2_meta=actor_b2_meta, resolved_opt=resolved_opt
    )
    league = setup_league_runtime(
        startup, model, rl_cfg, actor_b2_meta=actor_b2_meta, resolved_opt=resolved_opt
    )
    runtime = build_trainer(
        startup, model, league, rl_cfg, actor_b2_meta=actor_b2_meta, resolved_opt=resolved_opt
    )
    run_training_loop(
        startup,
        model,
        league,
        runtime,
        rl_cfg,
        actor_b2_meta=actor_b2_meta,
        resolved_opt=resolved_opt,
    )
