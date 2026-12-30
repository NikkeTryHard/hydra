"""League snapshot, inline eval, soup, and EDM2 checkpoint hooks for v7.2 RL training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from hydra3_tpu.cli.train_rl.checkpointing import CheckpointCoordinator
from hydra3_tpu.cli.train_rl.config_resolve import _build_ckpt_metadata, _cfg_meta_flags
from hydra3_tpu.cli.train_rl.io_utils import (
    _atomic_write_text,
    _should_run_inline_eval,
    _should_save_soup_snapshot,
)
from hydra3_tpu.cli.train_rl.league import (
    _extract_style4_from_metrics,
    _is_league_mature,
    _select_league_evict_idx,
    create_mahcu_tpu_pool,
)
from hydra3_tpu.cli.train_rl.league_runtime import LeagueRuntime
from hydra3_tpu.cli.train_rl.startup import StartupState
from hydra3_tpu.cli.train_rl.trainer_setup import TrainerRuntime
from hydra3_tpu.config import V72RlConfig
from hydra3_tpu.eval_tpu import evaluate_h2h_tpu
from hydra3_tpu.safetensors_io import (
    compute_canary_logit_hash,
    params_to_numpy_f32,
    save_safetensors_numpy,
)
from hydra3_tpu.trainer import prune_edm2_step_snapshots


def maybe_snapshot_league(
    startup: StartupState,
    league: LeagueRuntime,
    runtime: TrainerRuntime,
    rl_cfg: V72RlConfig,
    *,
    actor_b2_meta: dict[str, Any],
    resolved_opt: str,
    coord: CheckpointCoordinator,
    gen: int,
    state: Any,
    m: dict[str, float],
    total_decs: int,
) -> None:
    """Grow or evict the PFSP league pool on snapshot cadence when mature."""
    args = startup.args
    actor_cfg = startup.actor_cfg
    backend = startup.backend
    dev = startup.dev
    from_scratch = startup.from_scratch
    git_sha = startup.git_sha
    league_dir = startup.league_dir
    out_dir = startup.out_dir
    use_muon = startup.use_muon
    wire_version = startup.wire_version
    eff_league_max_pool = league.eff_league_max_pool
    has_external_anchor = league.has_external_anchor
    league_ckpt_paths = league.league_ckpt_paths
    league_enabled = league.league_enabled
    league_pool = league.league_pool
    league_slot_eff_n = league.league_slot_eff_n
    league_slot_games = league.league_slot_games
    league_slot_pl_sum = league.league_slot_pl_sum
    league_slot_style4 = league.league_slot_style4
    league_slot_target_g = league.league_slot_target_g
    n_pinned_anchors = league.n_pinned_anchors
    pin_init_anchor = league.pin_init_anchor
    static_league_opp_weights = league.static_league_opp_weights
    trainer = runtime.trainer
    _actor_b2_meta = actor_b2_meta
    _evict_league_slot = coord.evict_league_slot
    league_mature = _is_league_mature(
        from_scratch=from_scratch,
        has_external_anchor=has_external_anchor,
        gen=gen,
        league_min_gen=int(args.league_min_gen),
        metrics=m,
    )
    if (
        league_enabled
        and static_league_opp_weights is None
        and league_mature
        and args.league_snapshot_every > 0
        and gen % args.league_snapshot_every == 0
    ):
        snap_actor = trainer.get_eval_actor(state)
        snap_path = league_dir / f"snap_gen{gen:04d}.safetensors"
        snap_np = params_to_numpy_f32(snap_actor)
        snap_style4 = _extract_style4_from_metrics(m)
        snap_meta = _build_ckpt_metadata(
            git_sha=git_sha,
            preset=args.preset,
            backend=backend,
            is_ema=True,
            ema_kind="league_snap",
            gen=gen,
            total_decisions=total_decs,
            opt_mode=resolved_opt,
            use_muon=use_muon,
            privq_factorization_a=bool(args.privq_factorization_a),
            canary_hash=compute_canary_logit_hash(snap_actor, actor_cfg),
            style4=snap_style4,
            wire_version=wire_version,
            **_actor_b2_meta,
            **_cfg_meta_flags(actor_cfg),
        )
        save_safetensors_numpy(snap_path, snap_np, metadata=snap_meta)
        league_pool.append(jax.device_put(jax.tree.map(jnp.copy, snap_actor), dev))
        try:
            rel_snap = str(snap_path.resolve().relative_to(out_dir.resolve()))
        except ValueError:
            rel_snap = str(snap_path)
        league_ckpt_paths.append(rel_snap)
        league_slot_pl_sum.append(0.0)
        league_slot_eff_n.append(0.0)
        league_slot_games.append(0.0)
        league_slot_target_g.append(0.0)
        league_slot_style4.append(snap_style4)
        if len(league_pool) > eff_league_max_pool:
            # P0-5 L2: Dominance-first eviction (eff_n>=40 & pl_hat>+15) before 4D style distance.
            evict_idx = _select_league_evict_idx(
                league_slot_pl_sum,
                league_slot_eff_n,
                league_slot_style4,
                n_pinned_anchors if pin_init_anchor else 0,
                eb_prior_n=float(rl_cfg.league_pfsp_prior_n),
            )
            _evict_league_slot(evict_idx)


def maybe_run_inline_eval(
    startup: StartupState,
    league: LeagueRuntime,
    runtime: TrainerRuntime,
    rl_cfg: V72RlConfig,
    *,
    actor_b2_meta: dict[str, Any],
    resolved_opt: str,
    coord: CheckpointCoordinator,
    gen: int,
    state: Any,
    total_decs: int,
    latest_style4: list[float],
    best_s1_pl120: float,
    preempt_requested: bool,
) -> tuple[bool, float, bool]:
    """Run inline H2H evaluation on cadence; return (ran, best_pl120, best_improved)."""
    args = startup.args
    actor_cfg = startup.actor_cfg
    privq_cfg = startup.privq_cfg
    privq_preset = startup.privq_preset
    backend = startup.backend
    dev = startup.dev
    eval_dir = startup.eval_dir
    git_sha = startup.git_sha
    out_dir = startup.out_dir
    use_muon = startup.use_muon
    wire_version = startup.wire_version
    eval_ref_cfg = league.eval_ref_cfg
    eval_ref_label = league.eval_ref_label
    s1_ref = league.s1_ref
    pool = runtime.pool
    ro_ops = runtime.ro_ops
    trainer = runtime.trainer
    _actor_b2_meta = actor_b2_meta
    _submit_async_save = coord.submit_async_save
    best_improved = False
    ran_inline_eval = _should_run_inline_eval(
        gen,
        eval_every=args.eval_every,
        target_gens=args.gens,
        preempt_requested=preempt_requested,
    )
    if ran_inline_eval:
        tag = f"gen{gen:04d}"
        eval_actor_p = trainer.get_eval_actor(state)
        a_eval_np = params_to_numpy_f32(eval_actor_p)
        q_ema_np = params_to_numpy_f32(state.privq_ema)
        eval_meta_a = _build_ckpt_metadata(
            git_sha=git_sha,
            preset=args.preset,
            backend=backend,
            is_ema=True,
            ema_kind="eval_ema" if rl_cfg.eval_ema_beta > 0.0 else "train_ema",
            gen=gen,
            total_decisions=total_decs,
            opt_mode=resolved_opt,
            use_muon=use_muon,
            privq_factorization_a=bool(args.privq_factorization_a),
            canary_hash=compute_canary_logit_hash(eval_actor_p, actor_cfg),
            style4=latest_style4,
            wire_version=wire_version,
            **_actor_b2_meta,
            **_cfg_meta_flags(actor_cfg),
        )
        eval_meta_q = _build_ckpt_metadata(
            git_sha=git_sha,
            preset=privq_preset,
            backend=backend,
            is_ema=True,
            ema_kind="privq_ema",
            gen=gen,
            total_decisions=total_decs,
            opt_mode=resolved_opt,
            use_muon=use_muon,
            privq_factorization_a=bool(args.privq_factorization_a),
            wire_version=wire_version,
            **_cfg_meta_flags(privq_cfg),
        )
        _submit_async_save(
            [
                (out_dir / f"actor.ema.{tag}.safetensors", a_eval_np, eval_meta_a),
                (out_dir / f"privq.ema.{tag}.safetensors", q_ema_np, eval_meta_q),
            ]
        )
        eval_pool = pool
        eval_cohort = args.num_cohorts
        eval_cohort2 = args.num_cohorts + 1
        if bool(getattr(pool, "packed_tok_pub", False)):
            cached_eval_pool = getattr(runtime, "_unpacked_eval_pool", None)
            if cached_eval_pool is None:
                cached_eval_pool = create_mahcu_tpu_pool(
                    startup.mext.MahCuTpuPool,
                    args.tables_dir,
                    args.batch_per_cohort,
                    2,
                    args.cpu_threads,
                    runtime.pool_seed,
                    0,
                    16,
                    privq_factorization_a=args.privq_factorization_a,
                    crn_group=args.crn_group,
                    fork_per_seat_draw_queues=rl_cfg.fork_per_seat_draw_queues,
                    enable_aivat_vr2=False,
                    wire_version=wire_version,
                    packed_tok_pub=False,
                )
                runtime._unpacked_eval_pool = cached_eval_pool  # type: ignore[attr-defined]
            eval_pool = cached_eval_pool
            eval_cohort = 0
            eval_cohort2 = 1
        ev_res = evaluate_h2h_tpu(
            eval_actor_p,
            s1_ref,
            actor_cfg,
            eval_pool,
            opp_cfg=eval_ref_cfg,
            cohort=eval_cohort,
            cohort2=eval_cohort2,
            eval_seed=args.eval_seed,
            num_quads_per_dir=args.eval_quads_per_dir,
            indep_dir_seeds=args.indep_dir_seeds,
            rollout_kernel_ops=ro_ops,
            device=dev,
        )
        ev_res["gen"] = int(gen)
        ev_res["opp_type"] = eval_ref_label
        ev_res["opponent"] = eval_ref_label
        ev_path = eval_dir / f"{tag}_vs_{eval_ref_label}.json"
        _atomic_write_text(ev_path, json.dumps(ev_res, indent=2))
        print(
            f"  [EVAL {tag} vs {eval_ref_label}] {ev_res['games']}g ({ev_res['games_per_sec']:.1f} g/s, {ev_res['wall_s']:.1f}s) | "
            f"PL120={ev_res['arena_pl120']:+.2f}±{ev_res['arena_pl120_se']:.2f} "
            f"[{ev_res['arena_pl120_ci95_lo']:+.2f}, {ev_res['arena_pl120_ci95_hi']:+.2f}] | "
            f"pt7d={ev_res['pt7d']:+.2f} MR={ev_res['mean_rank']:.4f} "
            f"call={ev_res['call_rate']:.3f} riichi={ev_res['riichi_rate']:.3f} "
            f"to={ev_res.get('games_timed_out', 0)}",
            flush=True,
        )
        if ev_res["arena_pl120"] > best_s1_pl120:
            best_s1_pl120 = ev_res["arena_pl120"]
            best_improved = True
            _submit_async_save(
                [
                    (out_dir / "actor.ema.best.safetensors", a_eval_np, eval_meta_a),
                    (out_dir / "privq.ema.best.safetensors", q_ema_np, eval_meta_q),
                ]
            )
    return ran_inline_eval, best_s1_pl120, best_improved


def maybe_snapshot_soup(
    startup: StartupState,
    runtime: TrainerRuntime,
    rl_cfg: V72RlConfig,
    *,
    actor_b2_meta: dict[str, Any],
    resolved_opt: str,
    coord: CheckpointCoordinator,
    gen: int,
    state: Any,
    total_decs: int,
    latest_style4: list[float],
    ran_inline_eval: bool,
    preempt_requested: bool,
) -> None:
    """Save raw endgame actor snapshots on the soup cadence."""
    args = startup.args
    actor_cfg = startup.actor_cfg
    backend = startup.backend
    git_sha = startup.git_sha
    out_dir = startup.out_dir
    use_muon = startup.use_muon
    wire_version = startup.wire_version
    _actor_b2_meta = actor_b2_meta
    _submit_async_save = coord.submit_async_save
    if _should_save_soup_snapshot(
        gen,
        soup_save_every=args.soup_save_every,
        soup_start_frac=args.soup_start_frac,
        target_gens=args.gens,
        ran_inline_eval=ran_inline_eval,
        preempt_requested=preempt_requested,
    ):
        tag = f"gen{gen:04d}"
        soup_actor_p = state.actor
        a_soup_np = params_to_numpy_f32(soup_actor_p)
        soup_meta_a = _build_ckpt_metadata(
            git_sha=git_sha,
            preset=args.preset,
            backend=backend,
            is_ema=False,
            ema_kind="latest",
            gen=gen,
            total_decisions=total_decs,
            opt_mode=resolved_opt,
            use_muon=use_muon,
            privq_factorization_a=bool(args.privq_factorization_a),
            canary_hash=compute_canary_logit_hash(soup_actor_p, actor_cfg),
            style4=latest_style4,
            wire_version=wire_version,
            **_actor_b2_meta,
            **_cfg_meta_flags(actor_cfg),
        )
        _submit_async_save([(out_dir / f"actor.latest.{tag}.safetensors", a_soup_np, soup_meta_a)])
        print(
            f"  [SOUP] Queued raw endgame actor snapshot actor.latest.{tag}.safetensors",
            flush=True,
        )


def maybe_snapshot_edm2(
    startup: StartupState,
    runtime: TrainerRuntime,
    rl_cfg: V72RlConfig,
    *,
    actor_b2_meta: dict[str, Any],
    resolved_opt: str,
    coord: CheckpointCoordinator,
    gen: int,
    total_decs: int,
    latest_style4: list[float],
) -> None:
    """Persist and prune step-tagged EDM2 EMA snapshots when enabled."""
    args = startup.args
    actor_cfg = startup.actor_cfg
    backend = startup.backend
    edm2_sigma_by_key = startup.edm2_sigma_by_key
    git_sha = startup.git_sha
    out_dir = startup.out_dir
    use_muon = startup.use_muon
    wire_version = startup.wire_version
    trainer = runtime.trainer
    _actor_b2_meta = actor_b2_meta
    _submit_async_save = coord.submit_async_save
    if (
        rl_cfg.enable_edm2_ema
        and int(rl_cfg.edm2_snap_every) > 0
        and (gen % int(rl_cfg.edm2_snap_every) == 0 or gen == args.gens)
    ):
        edm2_actors_step = trainer.get_edm2_actors()
        edm2_step_blobs: list[tuple[Path, dict[str, np.ndarray], dict[str, str]]] = []
        for edm2_k, edm2_p in edm2_actors_step.items():
            if edm2_p is None:
                continue
            edm2_s_meta = _build_ckpt_metadata(
                git_sha=git_sha,
                preset=args.preset,
                backend=backend,
                is_ema=True,
                ema_kind=str(edm2_k),
                gen=gen,
                total_decisions=total_decs,
                opt_mode=resolved_opt,
                use_muon=use_muon,
                privq_factorization_a=bool(args.privq_factorization_a),
                canary_hash=compute_canary_logit_hash(edm2_p, actor_cfg),
                style4=latest_style4,
                wire_version=wire_version,
                **_actor_b2_meta,
                **_cfg_meta_flags(actor_cfg),
            )
            if edm2_k in edm2_sigma_by_key:
                edm2_s_meta["edm2_sigma_rel"] = f"{edm2_sigma_by_key[edm2_k]:.6g}"
            edm2_s_meta["edm2_step"] = str(int(trainer._edm2_step))
            edm2_step_blobs.append(
                (
                    out_dir / f"actor.{edm2_k}.gen{gen:05d}.safetensors",
                    params_to_numpy_f32(edm2_p),
                    edm2_s_meta,
                )
            )
        if edm2_step_blobs:
            _submit_async_save(edm2_step_blobs, synchronous=True)
            pruned_edm2 = prune_edm2_step_snapshots(out_dir, int(rl_cfg.edm2_max_snaps))
            if pruned_edm2:
                print(
                    f"  [EDM2-SNAP] Saved gen{gen:05d} ({len(edm2_step_blobs)} tracks); "
                    f"pruned {len(pruned_edm2)} old snapshot(s) beyond max={rl_cfg.edm2_max_snaps}",
                    flush=True,
                )
