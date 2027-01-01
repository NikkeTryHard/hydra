"""Startup, resume, and model-config resolution for v7.2 RL training."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp

from hydra3_tpu.cli.train_rl.ckpt_resume import _resolve_new_stage_kl_ref_path
from hydra3_tpu.cli.train_rl.config_resolve import (
    _guard_init_privq_factorization_a,
    _validate_wave4_startup_args,
    resolve_rl_model_configs,
)
from hydra3_tpu.cli.train_rl.io_utils import (
    _REPO_ROOT,
    _parse_float4,
    _resolve_git_sha,
    parse_pin_resume_gens,
)
from hydra3_tpu.cli.train_rl.league import _sanitize_style4
from hydra3_tpu.cli.train_rl.resume_arch import _reconcile_resume_arch_flags
from hydra3_tpu.cli.train_rl.resume_bundle import (
    _KL_REF_BUNDLE_CANDIDATES,
    load_and_verify_resume_bundle,
)
from hydra3_tpu.config import (
    WIRE_VERSION_V8,
    WIRE_VERSION_V72,
    KernelBackend,
    V72ModelConfig,
    detect_tpu_kernel_config,
    edm2_key_for_sigma,
    parse_edm2_sigmas,
    resolve_default_vgrp_ckpt,
)


@dataclass
class StartupState:
    """Resolved paths, resume state, and model configs for one v7.2 RL run."""

    out_dir: Path
    eval_dir: Path
    bundle_dir: Path
    league_dir: Path
    metrics_path: Path
    alerts_path: Path
    backend: KernelBackend
    kcfg: Any
    git_sha: str
    ent_cat_w: tuple[float, float, float, float]
    kl_unif_fwd_cat_w: tuple[float, float, float, float]
    league_mix: tuple[float, float, float, float] | None
    use_muon: bool
    dev: Any
    start_gen: int
    best_s1_pl120: float
    resumed_rng_key: Any
    resumed_trainer_state: dict[str, Any] | None
    resumed_tv_npz: Path | None
    resumed_eval_ref_path: Path | None
    resumed_eval_ref_label: str
    resumed_league_paths: list[str]
    resumed_league_slot_pl_sum: list[float]
    resumed_league_slot_eff_n: list[float]
    resumed_league_slot_games: list[float]
    resumed_league_slot_target_g: list[float]
    resumed_league_slot_style4: list[list[float]]
    init_actor_path: str
    init_privq_path: str
    init_actor_ema_path: str
    init_privq_ema_path: str
    init_eval_ema_path: str
    init_kl_ref_path: str
    init_privq_init_path: str
    init_actor_init_path: str
    init_actor_gpa_z_path: str
    edm2_sigmas: tuple[float, float]
    edm2_sigma_by_key: dict[str, float]
    init_edm2_paths: dict[str, str]
    init_actor_opt_path: str
    init_privq_opt_path: str
    from_scratch: bool
    resumed_from_root: Path | None
    resumed_bundle_dir: Path | None
    resumed_verified_paths: dict[str, Path]
    stage_start_gen: int
    stage_target_gens: int
    resumed_total_decs: int
    same_out_dir_resume: bool
    do_new_stage_reset: bool
    is_hybrid_opd: bool
    use_actor_gpa: bool
    privq_preset: str
    want_actor_qpub: bool
    want_draw_cv37: bool
    actor_cfg: V72ModelConfig
    privq_cfg: V72ModelConfig
    wire_version: int
    eff_actor_anchor_wd: float
    mext: Any
    args: argparse.Namespace
    pin_resume_gens: frozenset[int] = frozenset()


def _resolve_stage_target_gens(
    *,
    has_resume_dir: bool,
    same_out_dir_resume: bool,
    do_new_stage_reset: bool,
    stage_start_gen: int,
    prev_stage_target_gens: int,
    bundle_gen: int,
    req_gens: int,
    req_stage_target_gens: int,
    allow_horizon_extend: bool,
) -> int:
    """Resolve `stage_target_gens` fail-closed against silent WSD horizon drift on resume."""
    req_gens_span = max(1, int(req_gens) - int(stage_start_gen))
    if do_new_stage_reset or (not has_resume_dir):
        return int(req_stage_target_gens) if int(req_stage_target_gens) > 0 else req_gens_span
    prev_tgt = int(prev_stage_target_gens)
    exp_tgt = int(req_stage_target_gens)
    if prev_tgt <= 0:
        return max(exp_tgt, req_gens_span)
    if exp_tgt > 0 and exp_tgt < prev_tgt:
        raise ValueError(
            f"[STAGE] Refusing to shrink saved stage_target_gens ({prev_tgt} -> {exp_tgt}) "
            f"on non---new-stage resume (stage_start_gen={stage_start_gen}, bundle_gen={bundle_gen}); "
            "keep --stage-target-gens matching the saved horizon or use --new-stage in a new --out-dir."
        )
    candidate = max(prev_tgt, exp_tgt, req_gens_span)
    if candidate > prev_tgt:
        if not allow_horizon_extend:
            mode = "same-dir" if same_out_dir_resume else "cross-dir non---new-stage"
            raise ValueError(
                f"[STAGE] Refusing silent horizon extension on {mode} resume: "
                f"saved stage_target_gens={prev_tgt} (stage_start_gen={stage_start_gen}, "
                f"bundle_gen={bundle_gen}), requested --gens={req_gens} "
                f"--stage-target-gens={exp_tgt} -> candidate={candidate}. "
                "Extending stage_target_gens shifts WSD decay forward and can cause a "
                "1/lr_min_ratio (e.g. 5x) LR jump on cooled optimizer moments. "
                "Pass --allow-horizon-extend explicitly (e.g. when branching from a pre-decay "
                "pinned resume_bundle_genXXXXX/ into a new --out-dir) or use --new-stage."
            )
        mode = "same-dir" if same_out_dir_resume else "cross-dir"
        print(
            f"[STAGE][ALLOW-HORIZON-EXTEND] Explicitly extending {mode} resume "
            f"stage_target_gens: {prev_tgt} -> {candidate} "
            f"(stage_start_gen={stage_start_gen}, bundle_gen={bundle_gen}, gens={req_gens})",
            flush=True,
        )
        return candidate
    return prev_tgt


def prepare_startup(args: argparse.Namespace) -> StartupState:
    """Resolve run paths, restore resume_bundle state, and build model configs."""
    out_dir = Path(args.out_dir)
    eval_dir = out_dir / "evals"
    bundle_dir = out_dir / "resume_bundle"
    league_dir = out_dir / "league"
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    league_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    alerts_path = out_dir / "tpu_alerts.jsonl"

    import _mahcu_tpu_ext as mext  # built by hydra3_tpu/cpp

    kcfg = detect_tpu_kernel_config(args.backend)
    backend: KernelBackend = kcfg.backend
    git_sha = _resolve_git_sha()

    ent_cat_w = _parse_float4(args.ent_cat_weights, allow_empty=False)
    kl_unif_fwd_cat_w = _parse_float4(args.kl_unif_fwd_cat_weights, allow_empty=False)
    assert ent_cat_w is not None
    league_mix = _parse_float4(args.league_table_mix, allow_empty=True)
    pin_resume_gens = parse_pin_resume_gens(str(getattr(args, "pin_resume_gens", "") or ""))
    use_muon = args.opt_mode != "adamw"
    dev = jax.devices()[0]
    start_gen = int(args.start_gen)
    best_s1_pl120 = -1.0e9
    resumed_rng_key: jax.Array | None = None
    resumed_trainer_state: dict[str, Any] | None = None
    resumed_tv_npz: Path | None = None
    resumed_eval_ref_path: Path | None = None
    resumed_eval_ref_label: str = ""
    resumed_league_paths: list[str] = []
    resumed_league_slot_pl_sum: list[float] = []
    resumed_league_slot_eff_n: list[float] = []
    resumed_league_slot_games: list[float] = []
    resumed_league_slot_target_g: list[float] = []
    resumed_league_slot_style4: list[list[float]] = []

    init_actor_path = args.init_actor
    init_privq_path = args.init_privq
    init_actor_ema_path = args.init_actor_ema
    init_privq_ema_path = args.init_privq_ema
    init_eval_ema_path = args.init_eval_ema
    init_kl_ref_path = str(args.kl_ref_ckpt).strip()
    init_privq_init_path = ""
    init_actor_init_path = ""
    init_actor_gpa_z_path = ""
    edm2_sigmas = parse_edm2_sigmas(args.edm2_sigmas, expected_count=2)
    edm2_sigma_by_key: dict[str, float] = {edm2_key_for_sigma(s): s for s in edm2_sigmas}
    init_edm2_paths: dict[str, str] = {}
    init_actor_opt_path = args.init_actor_opt
    init_privq_opt_path = args.init_privq_opt

    from_scratch = bool(args.from_scratch or (not args.init_actor and not args.resume_dir))
    resumed_from_root: Path | None = None
    resumed_bundle_dir: Path | None = None
    resumed_verified_paths: dict[str, Path] = {}
    resumed_bundle_gen: int = 0
    stage_start_gen: int = 0
    stage_target_gens: int = 0
    resumed_total_decs: int = 0
    same_out_dir_resume: bool = False
    do_new_stage_reset: bool = bool(args.new_stage)
    if args.resume_dir:
        bundle_info = load_and_verify_resume_bundle(args.resume_dir)
        r_root = Path(bundle_info["root"])
        resumed_from_root = r_root
        resumed_bundle_dir = Path(bundle_info["bundle_dir"])
        resumed_bundle_gen = int(bundle_info["gen"])
        start_gen = max(start_gen, resumed_bundle_gen + 1)
        from_scratch = bool(from_scratch or bundle_info["from_scratch"])
        ts_d = bundle_info["trainer_state"]
        meta_d = bundle_info["meta"]
        verified_paths: dict[str, Path] = bundle_info["verified_paths"]
        resumed_verified_paths = verified_paths
        # P2-08 Stage-Relative WSD & ProRL New-Stage Reset:
        # Only reset when --new-stage is passed AND NOT resuming an already-started run in the same out_dir!
        same_out_dir_resume = bool(r_root.resolve() == out_dir.resolve())
        do_new_stage_reset = bool(args.new_stage and (not same_out_dir_resume))
        _reconcile_resume_arch_flags(
            args,
            ts_d,
            meta_d,
            resume_dir=args.resume_dir,
            allow_critic_assign4x4_transition=do_new_stage_reset,
            privq_ckpt_path=verified_paths.get("privq.latest.safetensors"),
            actor_ckpt_path=verified_paths.get("actor.latest.safetensors"),
        )
        if ts_d:
            best_s1_pl120 = float(ts_d.get("best_s1_pl120", best_s1_pl120))
            resumed_eval_ref_label = str(ts_d.get("eval_ref_label", "") or "").strip()
            resumed_trainer_state = ts_d.get("trainer_state")
            resumed_total_decs = int(ts_d.get("total_decisions", 0) or 0)
            stage_start_gen = int(ts_d.get("stage_start_gen", 0) or 0)
            stage_target_gens = int(ts_d.get("stage_target_gens", 0) or 0)
            resumed_league_paths = list(ts_d.get("league_ckpt_paths", []))
            resumed_league_slot_pl_sum = [float(x) for x in ts_d.get("league_slot_pl_sum", [])]
            resumed_league_slot_eff_n = [float(x) for x in ts_d.get("league_slot_eff_n", [])]
            resumed_league_slot_games = [float(x) for x in ts_d.get("league_slot_games", [])]
            resumed_league_slot_target_g = [float(x) for x in ts_d.get("league_slot_target_g", [])]
            raw_s4_list = ts_d.get("league_slot_style4", [])
            resumed_s4_ver = str(ts_d.get("league_slot_style4_version", "") or "").strip()
            if isinstance(raw_s4_list, list):
                resumed_league_slot_style4 = [
                    _sanitize_style4([float(v) for v in row], style4_version=resumed_s4_ver)
                    for row in raw_s4_list
                    if isinstance(row, (list, tuple)) and len(row) == 4
                ]
            if "jax_rng_key_u32" in ts_d and len(ts_d["jax_rng_key_u32"]) == 2:
                raw_k = jnp.asarray(ts_d["jax_rng_key_u32"], dtype=jnp.uint32)
                if hasattr(jax.random, "wrap_key_data"):
                    raw_k = jax.random.wrap_key_data(raw_k)
                resumed_rng_key = jax.device_put(raw_k, dev)
        if "actor.latest.safetensors" in verified_paths:
            init_actor_path = str(verified_paths["actor.latest.safetensors"])
        if "privq.latest.safetensors" in verified_paths:
            init_privq_path = str(verified_paths["privq.latest.safetensors"])
        if "actor.ema.safetensors" in verified_paths:
            init_actor_ema_path = str(verified_paths["actor.ema.safetensors"])
        if "privq.ema.safetensors" in verified_paths:
            init_privq_ema_path = str(verified_paths["privq.ema.safetensors"])
        if "actor.eval_ema.safetensors" in verified_paths:
            init_eval_ema_path = str(verified_paths["actor.eval_ema.safetensors"])
        for _kl_ref_fn in _KL_REF_BUNDLE_CANDIDATES:
            if _kl_ref_fn in verified_paths:
                if not init_kl_ref_path:
                    init_kl_ref_path = str(verified_paths[_kl_ref_fn])
                break
        if "privq_init.safetensors" in verified_paths:
            init_privq_init_path = str(verified_paths["privq_init.safetensors"])
        if "actor_init.safetensors" in verified_paths:
            init_actor_init_path = str(verified_paths["actor_init.safetensors"])
        if "actor.gpa_z.safetensors" in verified_paths:
            init_actor_gpa_z_path = str(verified_paths["actor.gpa_z.safetensors"])
        for edm2_k in edm2_sigma_by_key:
            edm2_fn = f"actor.{edm2_k}.safetensors"
            if edm2_fn in verified_paths:
                init_edm2_paths[edm2_k] = str(verified_paths[edm2_fn])
        if "actor_opt.safetensors" in verified_paths:
            init_actor_opt_path = str(verified_paths["actor_opt.safetensors"])
        if "privq_opt.safetensors" in verified_paths:
            init_privq_opt_path = str(verified_paths["privq_opt.safetensors"])
        if "tv_ring_state.npz" in verified_paths:
            resumed_tv_npz = verified_paths["tv_ring_state.npz"]
        if "eval_ref.safetensors" in verified_paths:
            resumed_eval_ref_path = verified_paths["eval_ref.safetensors"]
        print(
            f"[RESUME] Verified bundle ({len(verified_paths)} sha256) from {r_root} -> "
            f"start_gen={start_gen} opt_resume={bool(init_actor_opt_path and init_privq_opt_path)} "
            f"tv_resume={resumed_tv_npz is not None} eval_ref={resumed_eval_ref_path is not None} "
            f"stage=({stage_start_gen},{stage_target_gens}) best_s1={best_s1_pl120:+.2f}",
            flush=True,
        )

    if from_scratch and (not getattr(args, "_explicit_league_min_gen", False)):
        args.league_min_gen = 1280

    if do_new_stage_reset:
        cur_stage_base = max(0, int(start_gen) - 1)
        stage_start_gen = cur_stage_base
        stage_target_gens = _resolve_stage_target_gens(
            has_resume_dir=bool(args.resume_dir),
            same_out_dir_resume=same_out_dir_resume,
            do_new_stage_reset=True,
            stage_start_gen=stage_start_gen,
            prev_stage_target_gens=stage_target_gens,
            bundle_gen=resumed_bundle_gen,
            req_gens=int(args.gens),
            req_stage_target_gens=int(args.stage_target_gens),
            allow_horizon_extend=bool(getattr(args, "allow_horizon_extend", False)),
        )
        if args.init_actor:
            init_actor_path = args.init_actor
        if args.init_privq:
            init_privq_path = args.init_privq
        init_actor_opt_path = ""
        init_privq_opt_path = ""
        init_actor_ema_path = ""
        init_privq_ema_path = ""
        init_eval_ema_path = str(args.init_eval_ema or "").strip()
        prev_kl_ref = init_kl_ref_path
        init_kl_ref_path, kl_ref_reason = _resolve_new_stage_kl_ref_path(
            init_kl_ref_path=init_kl_ref_path,
            explicit_kl_ref_ckpt=str(args.kl_ref_ckpt),
            kl_ref_frozen_bc=bool(args.kl_ref_frozen_bc),
            init_actor_path=str(args.init_actor),
        )
        if kl_ref_reason.startswith("rejected_stale_ema_kind:"):
            print(
                f"[STAGE] Ignored non-frozen KL-ref from --resume-dir ({prev_kl_ref}, "
                f"{kl_ref_reason}); falling back to --init-actor={init_kl_ref_path!r}",
                flush=True,
            )
        elif kl_ref_reason.startswith("rejected_scorer_mismatch:"):
            print(
                f"[STAGE] Ignored scorer-mismatched KL-ref from --resume-dir ({prev_kl_ref}, "
                f"{kl_ref_reason}); falling back to --init-actor={init_kl_ref_path!r}",
                flush=True,
            )
        init_privq_init_path = ""
        init_actor_init_path = ""
        init_actor_gpa_z_path = ""
        init_edm2_paths.clear()
        resumed_trainer_state = None
        print(
            f"[STAGE] --new-stage ProRL reset: stage_start_gen={stage_start_gen} "
            f"stage_target_gens={stage_target_gens} (opt & EMA refs reset cleanly)",
            flush=True,
        )
    else:
        stage_target_gens = _resolve_stage_target_gens(
            has_resume_dir=bool(args.resume_dir),
            same_out_dir_resume=same_out_dir_resume,
            do_new_stage_reset=False,
            stage_start_gen=stage_start_gen,
            prev_stage_target_gens=stage_target_gens,
            bundle_gen=resumed_bundle_gen,
            req_gens=int(args.gens),
            req_stage_target_gens=int(args.stage_target_gens),
            allow_horizon_extend=bool(getattr(args, "allow_horizon_extend", False)),
        )

    if bool(args.kl_ref_frozen_bc):
        if not init_kl_ref_path:
            init_kl_ref_path = str(args.init_actor).strip()
        if not init_kl_ref_path or not Path(init_kl_ref_path).is_file():
            raise ValueError(
                "--kl-ref-frozen-bc requires a valid --kl-ref-ckpt, --init-actor, or "
                f"persisted actor.kl_ref.safetensors inside --resume-dir (got {init_kl_ref_path!r})."
            )
    eff_actor_anchor_wd = 0.0 if from_scratch else float(args.actor_anchor_wd)
    if eff_actor_anchor_wd > 0.0:
        raise ValueError(
            f"--actor-anchor-wd={eff_actor_anchor_wd} is unsupported on TPU "
            "(no proximal BC anchor subtraction yet, and ignored under Muon/Pion); "
            "pass --actor-anchor-wd 0.0 and use --adam-wd instead."
        )
    is_hybrid_opd = str(args.opd_mode).strip().lower() == "hybrid_4ply"
    if (args.use_vgrp or args.vgrp_for_forks or is_hybrid_opd) and not args.vgrp_ckpt:
        repo_root = _REPO_ROOT
        args.vgrp_ckpt = resolve_default_vgrp_ckpt(
            preset=args.preset,
            opd_mode=args.opd_mode,
            repo_root=repo_root,
        )
    if args.aivat_use_vgrp and (not args.aivat_vgrp_ckpt) and (not args.vgrp_ckpt):
        repo_root = _REPO_ROOT
        args.aivat_vgrp_ckpt = resolve_default_vgrp_ckpt(
            preset=args.preset,
            opd_mode="hybrid_4ply",
            repo_root=repo_root,
        )
    use_actor_gpa = bool(float(args.actor_gpa_mu_x) > 0.0 and float(args.actor_gpa_mu_y) > 0.0)
    if init_privq_path:
        _guard_init_privq_factorization_a(args, init_privq_path=init_privq_path)
    _validate_wave4_startup_args(args)
    if is_hybrid_opd and args.vgrp_ckpt and Path(args.vgrp_ckpt).name == "grp_v71.bin":
        raise ValueError(
            "--opd-mode hybrid_4ply requires an H3GRP2 binary and never loads legacy "
            f"H3GRP1 {args.vgrp_ckpt!r}"
        )
    privq_preset = args.privq_preset or args.preset
    want_actor_qpub = float(args.actor_qpub_rank4_weight) > 0.0
    want_draw_cv37 = float(args.draw_cv37_weight) > 0.0
    actor_cfg, privq_cfg = resolve_rl_model_configs(
        args, init_actor_path=init_actor_path, init_privq_path=init_privq_path
    )
    wire_version = int(actor_cfg.wire_version)
    if args.packed_tok_pub and wire_version not in (WIRE_VERSION_V72, WIRE_VERSION_V8):
        raise ValueError(
            f"--packed-tok-pub requires --wire-version in (6, 8), got {wire_version!r}"
        )
    if args.packed_tok_pub and (
        float(args.frozen_league_frac) > 0.0
        or (league_mix is not None and sum(max(float(x), 0.0) for x in league_mix[1:4]) > 0.0)
    ):
        raise ValueError(
            "--packed-tok-pub does not support frozen league "
            "(--frozen-league-frac > 0 or non-self-play --league-table-mix)"
        )
    if args.enable_hyperball and wire_version >= 7:
        raise ValueError(
            "--enable-hyperball is forbidden with --wire-version >= 7 (v7.3 zero-init "
            "new layers have ||W_0|| = 0 and cannot be normalized onto a non-zero hypersphere)."
        )
    if from_scratch and args.enable_hyperball and int(args.hyperball_start_gen) <= 0:
        print(
            "[TPU WARN] --enable-hyperball with --from-scratch and --hyperball-start-gen 0 "
            "locks Gen-0 scratch radii (prefer --hyperball-start-gen 256 or disable on scratch).",
            flush=True,
        )
    if (
        float(args.cispo_weight) > 0.0
        and int(args.ppo_epochs) == 1
        and int(args.num_minibatches) == 1
    ):
        print(
            "[TPU WARN] --cispo-weight > 0 with --ppo-epochs 1 and --num-minibatches 1 is "
            "strictly on-policy (ratio == 1.0) and degenerate with standard PPO.",
            flush=True,
        )
    if int(args.nap_every) > 0 and (
        (str(args.nap_target) in ("actor", "both") and float(args.actor_l2_init_wd) > 0.0)
        or (str(args.nap_target) in ("critic", "both") and float(args.critic_l2_init_wd) > 0.0)
    ):
        print(
            "[TPU WARN] --nap-every > 0 combined with positive L2-Init WD on the same target "
            "applies conflicting norm constraints.",
            flush=True,
        )
    if (
        from_scratch
        and float(args.critic_rollout_weight) <= 0.0
        and int(args.critic_warmup_gens) == 0
    ):
        print(
            "[TPU WARN] --from-scratch with --critic-rollout-weight <= 0 and --critic-warmup-gens 0 "
            "risks early Pure-TV critic deadlock while tv_ring fills (prefer --critic-warmup-gens >= 24 "
            "or --critic-rollout-weight > 0).",
            flush=True,
        )
    return StartupState(
        out_dir=out_dir,
        eval_dir=eval_dir,
        bundle_dir=bundle_dir,
        league_dir=league_dir,
        metrics_path=metrics_path,
        alerts_path=alerts_path,
        backend=backend,
        kcfg=kcfg,
        git_sha=git_sha,
        ent_cat_w=ent_cat_w,
        kl_unif_fwd_cat_w=kl_unif_fwd_cat_w,
        league_mix=league_mix,
        use_muon=use_muon,
        dev=dev,
        start_gen=start_gen,
        best_s1_pl120=best_s1_pl120,
        resumed_rng_key=resumed_rng_key,
        resumed_trainer_state=resumed_trainer_state,
        resumed_tv_npz=resumed_tv_npz,
        resumed_eval_ref_path=resumed_eval_ref_path,
        resumed_eval_ref_label=resumed_eval_ref_label,
        resumed_league_paths=resumed_league_paths,
        resumed_league_slot_pl_sum=resumed_league_slot_pl_sum,
        resumed_league_slot_eff_n=resumed_league_slot_eff_n,
        resumed_league_slot_games=resumed_league_slot_games,
        resumed_league_slot_target_g=resumed_league_slot_target_g,
        resumed_league_slot_style4=resumed_league_slot_style4,
        init_actor_path=init_actor_path,
        init_privq_path=init_privq_path,
        init_actor_ema_path=init_actor_ema_path,
        init_privq_ema_path=init_privq_ema_path,
        init_eval_ema_path=init_eval_ema_path,
        init_kl_ref_path=init_kl_ref_path,
        init_privq_init_path=init_privq_init_path,
        init_actor_init_path=init_actor_init_path,
        init_actor_gpa_z_path=init_actor_gpa_z_path,
        edm2_sigmas=edm2_sigmas,
        edm2_sigma_by_key=edm2_sigma_by_key,
        init_edm2_paths=init_edm2_paths,
        init_actor_opt_path=init_actor_opt_path,
        init_privq_opt_path=init_privq_opt_path,
        from_scratch=from_scratch,
        resumed_from_root=resumed_from_root,
        resumed_bundle_dir=resumed_bundle_dir,
        resumed_verified_paths=resumed_verified_paths,
        stage_start_gen=stage_start_gen,
        stage_target_gens=stage_target_gens,
        resumed_total_decs=resumed_total_decs,
        same_out_dir_resume=same_out_dir_resume,
        do_new_stage_reset=do_new_stage_reset,
        is_hybrid_opd=is_hybrid_opd,
        use_actor_gpa=use_actor_gpa,
        privq_preset=privq_preset,
        want_actor_qpub=want_actor_qpub,
        want_draw_cv37=want_draw_cv37,
        actor_cfg=actor_cfg,
        privq_cfg=privq_cfg,
        wire_version=wire_version,
        eff_actor_anchor_wd=eff_actor_anchor_wd,
        mext=mext,
        args=args,
        pin_resume_gens=pin_resume_gens,
    )
