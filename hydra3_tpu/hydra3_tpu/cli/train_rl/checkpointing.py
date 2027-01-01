"""Async checkpoint staging and atomic resume_bundle coordination for v7.2 RL training."""

from __future__ import annotations

import shutil
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import jax
import numpy as np

from hydra3_tpu.cli.train_rl.config_resolve import _build_ckpt_metadata, _cfg_meta_flags
from hydra3_tpu.cli.train_rl.league import _STYLE4_VERSION
from hydra3_tpu.cli.train_rl.league_runtime import LeagueRuntime, evict_league_slot
from hydra3_tpu.cli.train_rl.model_setup import ModelArtifacts
from hydra3_tpu.cli.train_rl.resume_bundle import save_resume_bundle_atomic
from hydra3_tpu.cli.train_rl.startup import StartupState
from hydra3_tpu.cli.train_rl.trainer_setup import TrainerRuntime
from hydra3_tpu.config import V72RlConfig
from hydra3_tpu.safetensors_io import (
    compute_canary_logit_hash,
    opt_state_to_numpy,
    params_to_numpy_f32,
    save_safetensors_numpy,
)


class CheckpointCoordinator:
    """Own the async save executor, resume_bundle flush, and league-slot eviction."""

    def __init__(
        self,
        startup: StartupState,
        model: ModelArtifacts,
        league: LeagueRuntime,
        runtime: TrainerRuntime,
        rl_cfg: V72RlConfig,
        *,
        actor_b2_meta: dict[str, Any],
        resolved_opt: str,
    ) -> None:
        self.startup = startup
        self.model = model
        self.league = league
        self.runtime = runtime
        self.rl_cfg = rl_cfg
        self.resolved_opt = resolved_opt
        self.actor_b2_meta = actor_b2_meta
        self.save_executor = ThreadPoolExecutor(max_workers=1)
        self.pending_save: Future[Any] | None = None

    def submit_async_save(
        self,
        model_blobs: list[tuple[Path, dict[str, np.ndarray], dict[str, str]]],
        *,
        synchronous: bool = False,
    ) -> None:
        """Wait for any in-flight save and queue (or synchronously write) safetensors blobs."""
        if self.pending_save is not None:
            self.pending_save.result()
            self.pending_save = None

        def _write_standalone() -> None:
            for p_dst, np_blob, meta in model_blobs:
                save_safetensors_numpy(p_dst, np_blob, metadata=meta)

        if synchronous:
            _write_standalone()
        else:
            self.pending_save = self.save_executor.submit(_write_standalone)

    def wait_pending_save(self) -> None:
        """Block until the latest queued async save finishes, if any."""
        if self.pending_save is not None:
            self.pending_save.result()
            self.pending_save = None

    def shutdown(self) -> None:
        """Shut down the dedicated async save executor."""
        self.save_executor.shutdown(wait=True)

    def flush_checkpoint_bundle(
        self,
        cur_gen: int,
        *,
        synchronous: bool = False,
        state: Any,
        total_decs: int,
        best_s1_pl120: float,
        latest_style4: list[float],
    ) -> None:
        startup = self.startup
        args = startup.args
        actor_cfg = startup.actor_cfg
        privq_cfg = startup.privq_cfg
        privq_preset = startup.privq_preset
        out_dir = startup.out_dir
        bundle_dir = startup.bundle_dir
        league_dir = startup.league_dir
        backend = startup.backend
        git_sha = startup.git_sha
        from_scratch = startup.from_scratch
        stage_start_gen = startup.stage_start_gen
        stage_target_gens = startup.stage_target_gens
        pin_resume_gens = startup.pin_resume_gens
        wire_version = startup.wire_version
        edm2_sigma_by_key = startup.edm2_sigma_by_key
        use_actor_gpa = startup.use_actor_gpa
        use_muon = startup.use_muon
        rl_cfg = self.rl_cfg
        resolved_opt = self.resolved_opt
        _actor_b2_meta = self.actor_b2_meta
        league = self.league
        eval_ref_label = league.eval_ref_label
        eval_ref_root_path = league.eval_ref_root_path
        league_enabled = league.league_enabled
        static_league_opp_weights = league.static_league_opp_weights
        league_ckpt_paths = league.league_ckpt_paths
        league_slot_pl_sum = league.league_slot_pl_sum
        league_slot_eff_n = league.league_slot_eff_n
        league_slot_games = league.league_slot_games
        league_slot_target_g = league.league_slot_target_g
        league_slot_style4 = league.league_slot_style4
        model = self.model
        privq_init_np = model.privq_init_np
        actor_init_np = model.actor_init_np
        trainer = self.runtime.trainer
        if self.pending_save is not None:
            self.pending_save.result()
            self.pending_save = None
        eval_actor_p = trainer.get_eval_actor(state)
        a_ema_np = params_to_numpy_f32(state.actor_ema)
        q_ema_np = params_to_numpy_f32(state.privq_ema)
        a_lat_np = params_to_numpy_f32(state.actor)
        q_lat_np = params_to_numpy_f32(state.privq)
        a_eval_np = params_to_numpy_f32(eval_actor_p) if rl_cfg.eval_ema_beta > 0.0 else None
        a_kl_ref_np = (
            params_to_numpy_f32(trainer._actor_kl_ref)
            if (
                (rl_cfg.ref_reset_every > 0 or rl_cfg.kl_ref_frozen_bc)
                and trainer._actor_kl_ref is not None
            )
            else None
        )
        a_opt_np = opt_state_to_numpy(state.actor_opt)
        q_opt_np = opt_state_to_numpy(state.privq_opt)
        canary_ema = compute_canary_logit_hash(state.actor_ema, actor_cfg)
        canary_lat = compute_canary_logit_hash(state.actor, actor_cfg)
        canary_eval = (
            compute_canary_logit_hash(eval_actor_p, actor_cfg)
            if a_eval_np is not None
            else canary_ema
        )

        m_blobs: list[tuple[str, dict[str, np.ndarray], dict[str, str]]] = [
            (
                "actor.ema.safetensors",
                a_ema_np,
                _build_ckpt_metadata(
                    git_sha=git_sha,
                    preset=args.preset,
                    backend=backend,
                    is_ema=True,
                    ema_kind="train_ema",
                    gen=cur_gen,
                    total_decisions=total_decs,
                    opt_mode=resolved_opt,
                    use_muon=use_muon,
                    privq_factorization_a=bool(args.privq_factorization_a),
                    canary_hash=canary_ema,
                    style4=latest_style4,
                    wire_version=wire_version,
                    **_actor_b2_meta,
                    **_cfg_meta_flags(actor_cfg),
                ),
            ),
            (
                "privq.ema.safetensors",
                q_ema_np,
                _build_ckpt_metadata(
                    git_sha=git_sha,
                    preset=privq_preset,
                    backend=backend,
                    is_ema=True,
                    ema_kind="privq_ema",
                    gen=cur_gen,
                    total_decisions=total_decs,
                    opt_mode=resolved_opt,
                    use_muon=use_muon,
                    privq_factorization_a=bool(args.privq_factorization_a),
                    wire_version=wire_version,
                    **_cfg_meta_flags(privq_cfg),
                ),
            ),
            (
                "actor.latest.safetensors",
                a_lat_np,
                _build_ckpt_metadata(
                    git_sha=git_sha,
                    preset=args.preset,
                    backend=backend,
                    is_ema=False,
                    ema_kind="latest",
                    gen=cur_gen,
                    total_decisions=total_decs,
                    opt_mode=resolved_opt,
                    use_muon=use_muon,
                    privq_factorization_a=bool(args.privq_factorization_a),
                    canary_hash=canary_lat,
                    style4=latest_style4,
                    wire_version=wire_version,
                    **_actor_b2_meta,
                    **_cfg_meta_flags(actor_cfg),
                ),
            ),
            (
                "privq.latest.safetensors",
                q_lat_np,
                _build_ckpt_metadata(
                    git_sha=git_sha,
                    preset=privq_preset,
                    backend=backend,
                    is_ema=False,
                    ema_kind="latest",
                    gen=cur_gen,
                    total_decisions=total_decs,
                    opt_mode=resolved_opt,
                    use_muon=use_muon,
                    privq_factorization_a=bool(args.privq_factorization_a),
                    wire_version=wire_version,
                    **_cfg_meta_flags(privq_cfg),
                ),
            ),
        ]
        if a_eval_np is not None:
            m_blobs.append(
                (
                    "actor.eval_ema.safetensors",
                    a_eval_np,
                    _build_ckpt_metadata(
                        git_sha=git_sha,
                        preset=args.preset,
                        backend=backend,
                        is_ema=True,
                        ema_kind="eval_ema",
                        gen=cur_gen,
                        total_decisions=total_decs,
                        opt_mode=resolved_opt,
                        use_muon=use_muon,
                        privq_factorization_a=bool(args.privq_factorization_a),
                        canary_hash=canary_eval,
                        style4=latest_style4,
                        wire_version=wire_version,
                        **_actor_b2_meta,
                        **_cfg_meta_flags(actor_cfg),
                    ),
                )
            )
        if rl_cfg.enable_edm2_ema:
            edm2_actors = trainer.get_edm2_actors()
            for edm2_k, edm2_p in edm2_actors.items():
                if edm2_p is None:
                    continue
                edm2_meta = _build_ckpt_metadata(
                    git_sha=git_sha,
                    preset=args.preset,
                    backend=backend,
                    is_ema=True,
                    ema_kind=str(edm2_k),
                    gen=cur_gen,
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
                    edm2_meta["edm2_sigma_rel"] = f"{edm2_sigma_by_key[edm2_k]:.6g}"
                edm2_meta["edm2_step"] = str(int(trainer._edm2_step))
                m_blobs.append(
                    (
                        f"actor.{edm2_k}.safetensors",
                        params_to_numpy_f32(edm2_p),
                        edm2_meta,
                    )
                )
        gpa_x_p = trainer.get_gpa_primal_actor(state)
        if gpa_x_p is not None:
            m_blobs.append(
                (
                    "actor.gpa_x.safetensors",
                    params_to_numpy_f32(gpa_x_p),
                    _build_ckpt_metadata(
                        git_sha=git_sha,
                        preset=args.preset,
                        backend=backend,
                        is_ema=True,
                        ema_kind="gpa_x",
                        gen=cur_gen,
                        total_decisions=total_decs,
                        opt_mode=resolved_opt,
                        use_muon=use_muon,
                        privq_factorization_a=bool(args.privq_factorization_a),
                        canary_hash=compute_canary_logit_hash(gpa_x_p, actor_cfg),
                        style4=latest_style4,
                        wire_version=wire_version,
                        **_actor_b2_meta,
                        **_cfg_meta_flags(actor_cfg),
                    ),
                )
            )
        bundle_only_blobs: list[tuple[str, dict[str, np.ndarray], dict[str, str]]] = []
        if use_actor_gpa and state.actor_opt.gpa_z is not None:
            bundle_only_blobs.append(
                (
                    "actor.gpa_z.safetensors",
                    params_to_numpy_f32(state.actor_opt.gpa_z),
                    _build_ckpt_metadata(
                        git_sha=git_sha,
                        preset=args.preset,
                        backend=backend,
                        is_ema=False,
                        ema_kind="gpa_z",
                        gen=cur_gen,
                        total_decisions=total_decs,
                        opt_mode=resolved_opt,
                        use_muon=use_muon,
                        privq_factorization_a=bool(args.privq_factorization_a),
                        style4=latest_style4,
                        wire_version=wire_version,
                        **_actor_b2_meta,
                        **_cfg_meta_flags(actor_cfg),
                    ),
                )
            )
        if a_kl_ref_np is not None:
            bundle_only_blobs.append(
                (
                    "actor.kl_ref.safetensors",
                    a_kl_ref_np,
                    _build_ckpt_metadata(
                        git_sha=git_sha,
                        preset=args.preset,
                        backend=backend,
                        is_ema=not bool(rl_cfg.kl_ref_frozen_bc),
                        ema_kind="kl_ref_frozen_bc" if rl_cfg.kl_ref_frozen_bc else "kl_ref",
                        gen=0 if rl_cfg.kl_ref_frozen_bc else cur_gen,
                        total_decisions=0 if rl_cfg.kl_ref_frozen_bc else total_decs,
                        opt_mode=resolved_opt,
                        use_muon=use_muon,
                        privq_factorization_a=bool(args.privq_factorization_a),
                        style4=latest_style4,
                        wire_version=wire_version,
                        **_actor_b2_meta,
                        **_cfg_meta_flags(actor_cfg),
                    ),
                )
            )
        if privq_init_np is not None:
            bundle_only_blobs.append(
                (
                    "privq_init.safetensors",
                    privq_init_np,
                    _build_ckpt_metadata(
                        git_sha=git_sha,
                        preset=privq_preset,
                        backend=backend,
                        is_ema=False,
                        ema_kind="privq_init",
                        gen=0,
                        total_decisions=0,
                        opt_mode=resolved_opt,
                        use_muon=use_muon,
                        privq_factorization_a=bool(args.privq_factorization_a),
                        wire_version=wire_version,
                        **_cfg_meta_flags(privq_cfg),
                    ),
                )
            )
        if actor_init_np is not None:
            bundle_only_blobs.append(
                (
                    "actor_init.safetensors",
                    actor_init_np,
                    _build_ckpt_metadata(
                        git_sha=git_sha,
                        preset=args.preset,
                        backend=backend,
                        is_ema=False,
                        ema_kind="actor_init",
                        gen=0,
                        total_decisions=0,
                        opt_mode=resolved_opt,
                        use_muon=use_muon,
                        privq_factorization_a=bool(args.privq_factorization_a),
                        wire_version=wire_version,
                        **_cfg_meta_flags(actor_cfg),
                    ),
                )
            )
        opt_meta = {
            "git_sha": git_sha,
            "arch": args.preset,
            "gen": str(int(cur_gen)),
            "opt_mode": resolved_opt,
            "use_muon": "true" if use_muon else "false",
            "privq_factorization_a": "true" if args.privq_factorization_a else "false",
            "wire_version": str(wire_version),
            "max_events": str(int(actor_cfg.max_events)),
        }
        privq_opt_meta = {**opt_meta, "arch": privq_preset}
        o_blobs = [
            ("actor_opt.safetensors", a_opt_np, opt_meta),
            ("privq_opt.safetensors", q_opt_np, privq_opt_meta),
        ]
        rng_raw = (
            jax.random.key_data(state.rng_key)
            if hasattr(jax.random, "key_data")
            and jax.dtypes.issubdtype(state.rng_key.dtype, jax.dtypes.prng_key)
            else state.rng_key
        )
        rng_u32 = [
            int(x)
            for x in np.asarray(jax.device_get(rng_raw), dtype=np.uint32).reshape(-1).tolist()
        ]
        ts_dict = {
            "gen": int(cur_gen),
            "total_decisions": int(total_decs),
            "arch": args.preset,
            "privq_arch": privq_preset,
            "no_event_gru": bool(args.no_event_gru),
            "s3_equiv": bool(actor_cfg.enable_s3_equiv),
            "directed_graph_bias": bool(actor_cfg.directed_graph_bias),
            "enable_boardmix": bool(actor_cfg.enable_boardmix),
            "cand_direct": bool(actor_cfg.enable_cand_direct),
            "critic_perm24": bool(privq_cfg.critic_perm24),
            "critic_assign4x4": bool(privq_cfg.critic_assign4x4),
            "retro_event_pool": bool(actor_cfg.retro_event_pool),
            "retro_event_residual": bool(actor_cfg.retro_event_residual),
            "privq_factorization_a": bool(args.privq_factorization_a),
            "readout_mode": str(actor_cfg.readout_mode),
            "readout_tile_slots": int(actor_cfg.readout_tile_slots),
            "scorer_pre_rmsnorm": bool(actor_cfg.enable_scorer_pre_rmsnorm),
            "scorer_fp32_head": bool(actor_cfg.scorer_fp32_head),
            "stage_start_gen": int(stage_start_gen),
            "stage_target_gens": int(stage_target_gens),
            "best_s1_pl120": float(best_s1_pl120),
            "eval_ref_label": str(eval_ref_label),
            "from_scratch": bool(from_scratch),
            "jax_rng_key_u32": rng_u32,
            "league_ckpt_paths": list(league_ckpt_paths),
            "league_slot_pl_sum": [float(x) for x in league_slot_pl_sum],
            "league_slot_eff_n": [float(x) for x in league_slot_eff_n],
            "league_slot_games": [float(x) for x in league_slot_games],
            "league_slot_target_g": [float(x) for x in league_slot_target_g],
            "league_slot_style4": [[float(v) for v in row] for row in league_slot_style4],
            "league_slot_style4_version": _STYLE4_VERSION,
            "trainer_state": trainer.export_trainer_state(),
            "ts": time.time(),
        }
        if static_league_opp_weights is not None:
            ts_dict["league_opp_weights"] = [float(w) for w in static_league_opp_weights]
        meta_dict = {
            "gen": int(cur_gen),
            "total_decisions": int(total_decs),
            "git_sha": git_sha,
            "arch": args.preset,
            "privq_arch": privq_preset,
            "no_event_gru": bool(args.no_event_gru),
            "s3_equiv": bool(actor_cfg.enable_s3_equiv),
            "directed_graph_bias": bool(actor_cfg.directed_graph_bias),
            "enable_boardmix": bool(actor_cfg.enable_boardmix),
            "cand_direct": bool(actor_cfg.enable_cand_direct),
            "critic_perm24": bool(privq_cfg.critic_perm24),
            "critic_assign4x4": bool(privq_cfg.critic_assign4x4),
            "retro_event_pool": bool(actor_cfg.retro_event_pool),
            "retro_event_residual": bool(actor_cfg.retro_event_residual),
            "readout_mode": str(actor_cfg.readout_mode),
            "readout_tile_slots": int(actor_cfg.readout_tile_slots),
            "backend": backend,
            "opt_mode": resolved_opt,
            "use_muon": use_muon,
            "privq_factorization_a": bool(args.privq_factorization_a),
            "wire_version": int(wire_version),
            "max_events": int(actor_cfg.max_events),
            "from_scratch": bool(from_scratch),
            "b1_norm_unseen": True,
            "canary_logit_hash_ema": canary_ema,
            "canary_logit_hash_eval": canary_eval,
            "ts": time.time(),
        }
        if static_league_opp_weights is not None:
            meta_dict["league_opp_weights"] = [float(w) for w in static_league_opp_weights]
        if actor_cfg.enable_scorer_pre_rmsnorm:
            meta_dict["scorer_pre_rmsnorm"] = True
        if actor_cfg.scorer_fp32_head:
            meta_dict["scorer_fp32_head"] = True

        # Stage TV ring snapshot into resume_bundle.tmp/ on the main thread (zero in-place tearing!)
        stage_dir = bundle_dir.parent / f"{bundle_dir.name}.tmp"
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        stage_dir.mkdir(parents=True, exist_ok=True)
        tv_staged: Path | None = None
        if trainer._tv_ring is not None:
            tv_staged = stage_dir / "tv_ring_state.npz"
            trainer._tv_ring.save_state_npz(tv_staged)

        active_league_snap = list(league_ckpt_paths)
        pin_dir = (
            bundle_dir.parent / f"{bundle_dir.name}_gen{cur_gen:05d}"
            if cur_gen in pin_resume_gens
            else None
        )

        def _commit_bundle() -> None:
            save_resume_bundle_atomic(
                out_dir=out_dir,
                bundle_dir=bundle_dir,
                model_blobs=m_blobs,
                opt_blobs=o_blobs,
                ts_dict=ts_dict,
                meta_dict=meta_dict,
                stage_dir=stage_dir,
                tv_ring_staged_path=tv_staged,
                eval_ref_src=eval_ref_root_path if eval_ref_root_path.exists() else None,
                league_dir=league_dir if league_enabled else None,
                active_league_paths=active_league_snap if league_enabled else None,
                bundle_only_model_blobs=bundle_only_blobs or None,
                pin_dir=pin_dir,
            )

        if synchronous:
            _commit_bundle()
        else:
            self.pending_save = self.save_executor.submit(_commit_bundle)

    def evict_league_slot(self, evict_idx: int) -> None:
        evict_league_slot(
            self.league.league_pool,
            self.league.league_ckpt_paths,
            self.league.league_slot_pl_sum,
            self.league.league_slot_eff_n,
            self.league.league_slot_games,
            self.league.league_slot_target_g,
            self.league.league_slot_style4,
            self.runtime.trainer,
            self.startup.out_dir,
            self.startup.league_dir,
            wait_pending=self.wait_pending_save,
            evict_idx=evict_idx,
        )
