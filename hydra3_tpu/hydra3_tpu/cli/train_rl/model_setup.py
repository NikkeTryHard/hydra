"""Model/optimizer artifact loading and Gen-0 init persistence for v7.2 RL training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from hydra3_tpu.cli.train_rl.ckpt_resume import (
    _validate_actor_scorer_compat,
    maybe_rescale_privq_assign4x4_warmstart,
)
from hydra3_tpu.cli.train_rl.config_resolve import _build_ckpt_metadata, _cfg_meta_flags
from hydra3_tpu.cli.train_rl.startup import StartupState
from hydra3_tpu.config import V72RlConfig
from hydra3_tpu.s3_symmetry import project_s3_equiv_params
from hydra3_tpu.safetensors_io import (
    compute_canary_logit_hash,
    count_params,
    ensure_cand_target_params,
    ensure_reading_head_params,
    init_model_params,
    load_opt_state_safetensors,
    load_safetensors_params,
    params_to_numpy_f32,
    save_safetensors_numpy,
)
from hydra3_tpu.trainer import ensure_actor_qpub_params, ensure_draw_cv37_params


@dataclass
class ModelArtifacts:
    """Loaded actor/PrivQ weights, EMA/EDM2 variants, init copies, and optimizer states."""

    ap: dict[str, Any]
    qp: dict[str, Any]
    ap_ema: dict[str, Any] | None
    qp_ema: dict[str, Any] | None
    ap_eval_ema: dict[str, Any] | None
    ap_kl_ref: dict[str, Any] | None
    ap_edm2: dict[str, dict[str, Any]]
    privq_init_params: dict[str, Any] | None
    actor_init_params: dict[str, Any] | None
    privq_init_np: dict[str, Any] | None
    actor_init_np: dict[str, Any] | None
    pion_warmup_adam: bool
    a_opt_loaded: Any
    q_opt_loaded: Any
    want_reading_heads: bool
    want_cand_target: bool


def load_model_artifacts(
    startup: StartupState,
    rl_cfg: V72RlConfig,
    *,
    actor_b2_meta: dict[str, Any],
    resolved_opt: str,
) -> ModelArtifacts:
    """Load or initialize all model/optimizer artifacts for the run."""
    args = startup.args
    actor_cfg = startup.actor_cfg
    privq_cfg = startup.privq_cfg
    backend = startup.backend
    dev = startup.dev
    do_new_stage_reset = startup.do_new_stage_reset
    from_scratch = startup.from_scratch
    git_sha = startup.git_sha
    init_actor_ema_path = startup.init_actor_ema_path
    init_actor_gpa_z_path = startup.init_actor_gpa_z_path
    init_actor_init_path = startup.init_actor_init_path
    init_actor_opt_path = startup.init_actor_opt_path
    init_actor_path = startup.init_actor_path
    init_edm2_paths = startup.init_edm2_paths
    init_eval_ema_path = startup.init_eval_ema_path
    init_kl_ref_path = startup.init_kl_ref_path
    init_privq_ema_path = startup.init_privq_ema_path
    init_privq_init_path = startup.init_privq_init_path
    init_privq_opt_path = startup.init_privq_opt_path
    init_privq_path = startup.init_privq_path
    out_dir = startup.out_dir
    privq_preset = startup.privq_preset
    start_gen = startup.start_gen
    use_actor_gpa = startup.use_actor_gpa
    use_muon = startup.use_muon
    want_actor_qpub = startup.want_actor_qpub
    want_draw_cv37 = startup.want_draw_cv37
    wire_version = startup.wire_version
    _actor_b2_meta = actor_b2_meta
    want_reading_heads = bool(rl_cfg.reading_target_weight > 0.0 or rl_cfg.reading_target_end > 0.0)
    want_cand_target = bool(rl_cfg.cand_target_weight > 0.0)
    ap = (
        load_safetensors_params(
            init_actor_path,
            actor_cfg,
            strict=True,
            include_reading_heads=True if want_reading_heads else None,
            include_cand_target_head=True if want_cand_target else None,
        )
        if init_actor_path
        else init_model_params(
            actor_cfg,
            seed=args.seed,
            include_reading_heads=want_reading_heads,
            include_cand_target_head=want_cand_target,
            zero_init_v73=not bool(args.v73_scratch_init),
        )
    )
    qp = (
        load_safetensors_params(init_privq_path, privq_cfg, strict=True)
        if init_privq_path
        else init_model_params(
            privq_cfg,
            seed=args.seed + 1,
            zero_init_v73=not bool(args.v73_scratch_init),
        )
    )
    is_privq_resume = bool(args.resume_dir and (not do_new_stage_reset))
    if init_privq_path and privq_cfg.uses_critic_assign4x4:
        qp, _ = maybe_rescale_privq_assign4x4_warmstart(
            qp,
            privq_cfg,
            source_ckpt_path=init_privq_path,
            is_resume=is_privq_resume,
            label="INIT-PRIVQ",
        )
    if init_actor_ema_path:
        _validate_actor_scorer_compat(init_actor_ema_path, actor_cfg, label="INIT-ACTOR-EMA")
    ap_ema = (
        load_safetensors_params(
            init_actor_ema_path,
            actor_cfg,
            strict=True,
            include_reading_heads=True if want_reading_heads else None,
            include_cand_target_head=True if want_cand_target else None,
        )
        if init_actor_ema_path
        else None
    )
    qp_ema = (
        load_safetensors_params(init_privq_ema_path, privq_cfg, strict=True)
        if init_privq_ema_path
        else None
    )
    if (qp_ema is not None) and init_privq_ema_path and privq_cfg.uses_critic_assign4x4:
        qp_ema, _ = maybe_rescale_privq_assign4x4_warmstart(
            qp_ema,
            privq_cfg,
            source_ckpt_path=init_privq_ema_path,
            is_resume=is_privq_resume,
            label="INIT-PRIVQ-EMA",
        )
    if init_eval_ema_path:
        _validate_actor_scorer_compat(init_eval_ema_path, actor_cfg, label="INIT-EVAL-EMA")
    ap_eval_ema = (
        load_safetensors_params(
            init_eval_ema_path,
            actor_cfg,
            strict=True,
            include_reading_heads=True if want_reading_heads else None,
            include_cand_target_head=True if want_cand_target else None,
        )
        if init_eval_ema_path
        else None
    )
    if init_kl_ref_path:
        _validate_actor_scorer_compat(init_kl_ref_path, actor_cfg, label="KL-REF-CKPT")
    ap_kl_ref = (
        load_safetensors_params(
            init_kl_ref_path,
            actor_cfg,
            strict=True,
            include_reading_heads=True if want_reading_heads else None,
            include_cand_target_head=True if want_cand_target else None,
        )
        if init_kl_ref_path
        else None
    )
    ap_edm2: dict[str, dict[str, jax.Array]] = {}
    for edm2_k, edm2_p in init_edm2_paths.items():
        _validate_actor_scorer_compat(edm2_p, actor_cfg, label=f"INIT-EDM2-{edm2_k}")
        ap_edm2[edm2_k] = load_safetensors_params(
            edm2_p,
            actor_cfg,
            strict=True,
            include_reading_heads=True if want_reading_heads else None,
            include_cand_target_head=True if want_cand_target else None,
        )
    if want_reading_heads:
        ap = ensure_reading_head_params(ap, actor_cfg)
        if ap_ema is not None:
            ap_ema = ensure_reading_head_params(ap_ema, actor_cfg)
        if ap_eval_ema is not None:
            ap_eval_ema = ensure_reading_head_params(ap_eval_ema, actor_cfg)
        if ap_kl_ref is not None:
            ap_kl_ref = ensure_reading_head_params(ap_kl_ref, actor_cfg)
        ap_edm2 = {k: ensure_reading_head_params(v, actor_cfg) for k, v in ap_edm2.items()}
    if want_cand_target:
        ap = ensure_cand_target_params(ap, actor_cfg)
        if ap_ema is not None:
            ap_ema = ensure_cand_target_params(ap_ema, actor_cfg)
        if ap_eval_ema is not None:
            ap_eval_ema = ensure_cand_target_params(ap_eval_ema, actor_cfg)
        if ap_kl_ref is not None:
            ap_kl_ref = ensure_cand_target_params(ap_kl_ref, actor_cfg)
        ap_edm2 = {k: ensure_cand_target_params(v, actor_cfg) for k, v in ap_edm2.items()}
    if want_actor_qpub:
        ap = ensure_actor_qpub_params(ap, actor_cfg)
        if ap_ema is not None:
            ap_ema = ensure_actor_qpub_params(ap_ema, actor_cfg)
        if ap_eval_ema is not None:
            ap_eval_ema = ensure_actor_qpub_params(ap_eval_ema, actor_cfg)
        if ap_kl_ref is not None:
            ap_kl_ref = ensure_actor_qpub_params(ap_kl_ref, actor_cfg)
        ap_edm2 = {k: ensure_actor_qpub_params(v, actor_cfg) for k, v in ap_edm2.items()}
    if want_draw_cv37:
        qp = ensure_draw_cv37_params(qp, privq_cfg, seed=args.seed + 37)
        if qp_ema is not None:
            qp_ema = ensure_draw_cv37_params(qp_ema, privq_cfg, seed=args.seed + 37)
    if actor_cfg.enable_s3_equiv:
        ap = project_s3_equiv_params(ap)
        if ap_ema is not None:
            ap_ema = project_s3_equiv_params(ap_ema)
        if ap_eval_ema is not None:
            ap_eval_ema = project_s3_equiv_params(ap_eval_ema)
        if ap_kl_ref is not None:
            ap_kl_ref = project_s3_equiv_params(ap_kl_ref)
        ap_edm2 = {k: project_s3_equiv_params(v) for k, v in ap_edm2.items()}
    if privq_cfg.enable_s3_equiv:
        qp = project_s3_equiv_params(qp)
        if qp_ema is not None:
            qp_ema = project_s3_equiv_params(qp_ema)
    # Persist Gen-0 fresh random W_0 before Step 1 matching CUDA v72_ddp.cu filenames so
    # downstream GH200 handoffs can pass --init-{actor,privq}-init-ckpt and keep true L2-Init.
    if from_scratch and start_gen == 1:
        actor_init_root_path = out_dir / "actor.init.safetensors"
        if not actor_init_root_path.exists():
            actor_init_meta = _build_ckpt_metadata(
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
                canary_hash=compute_canary_logit_hash(ap, actor_cfg),
                wire_version=wire_version,
                **_actor_b2_meta,
                **_cfg_meta_flags(actor_cfg),
            )
            save_safetensors_numpy(
                actor_init_root_path, params_to_numpy_f32(ap), metadata=actor_init_meta
            )
        privq_init_root_path = out_dir / "privq.init.safetensors"
        if not privq_init_root_path.exists():
            privq_init_meta = _build_ckpt_metadata(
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
            )
            save_safetensors_numpy(
                privq_init_root_path, params_to_numpy_f32(qp), metadata=privq_init_meta
            )
    privq_init_params: dict[str, jax.Array] | None = None
    if rl_cfg.critic_l2_init_wd > 0.0:
        if init_privq_init_path:
            privq_init_params = load_safetensors_params(
                init_privq_init_path, privq_cfg, strict=True
            )
            if privq_cfg.enable_s3_equiv:
                privq_init_params = project_s3_equiv_params(privq_init_params)
        else:
            privq_init_params = jax.tree.map(jnp.copy, qp)
    actor_init_params: dict[str, jax.Array] | None = None
    if rl_cfg.actor_l2_init_wd > 0.0:
        if init_actor_init_path:
            _validate_actor_scorer_compat(init_actor_init_path, actor_cfg, label="INIT-ACTOR-INIT")
            actor_init_params = load_safetensors_params(
                init_actor_init_path,
                actor_cfg,
                strict=True,
                include_reading_heads=True if want_reading_heads else None,
                include_cand_target_head=True if want_cand_target else None,
            )
            if want_reading_heads:
                actor_init_params = ensure_reading_head_params(actor_init_params, actor_cfg)
            if want_cand_target:
                actor_init_params = ensure_cand_target_params(actor_init_params, actor_cfg)
            if want_actor_qpub:
                actor_init_params = ensure_actor_qpub_params(actor_init_params, actor_cfg)
            if actor_cfg.enable_s3_equiv:
                actor_init_params = project_s3_equiv_params(actor_init_params)
        else:
            actor_init_params = jax.tree.map(jnp.copy, ap)
    privq_init_np: dict[str, np.ndarray] | None = (
        params_to_numpy_f32(privq_init_params) if privq_init_params is not None else None
    )
    actor_init_np: dict[str, np.ndarray] | None = (
        params_to_numpy_f32(actor_init_params) if actor_init_params is not None else None
    )
    pion_warmup_adam = bool(resolved_opt == "pion" and int(rl_cfg.pion_start_gen) > 0)
    a_opt_loaded = (
        load_opt_state_safetensors(
            init_actor_opt_path,
            ap,
            actor_cfg,
            use_muon=use_muon,
            device=dev,
            enable_hyperball=bool(rl_cfg.enable_hyperball and use_muon),
            opt_mode=resolved_opt,
            pion_warmup_adam=pion_warmup_adam,
            enable_smooth_gpa=use_actor_gpa,
        )
        if init_actor_opt_path
        else None
    )
    q_opt_loaded = (
        load_opt_state_safetensors(
            init_privq_opt_path,
            qp,
            privq_cfg,
            use_muon=use_muon,
            device=dev,
            enable_hyperball=bool(rl_cfg.enable_hyperball and use_muon),
            opt_mode=resolved_opt,
            pion_warmup_adam=pion_warmup_adam,
        )
        if init_privq_opt_path
        else None
    )
    if a_opt_loaded is not None and use_actor_gpa:
        if init_actor_gpa_z_path:
            _validate_actor_scorer_compat(
                init_actor_gpa_z_path, actor_cfg, label="INIT-ACTOR-GPA-Z"
            )
            ap_gpa_z = load_safetensors_params(
                init_actor_gpa_z_path,
                actor_cfg,
                strict=True,
                include_reading_heads=True if want_reading_heads else None,
                include_cand_target_head=True if want_cand_target else None,
            )
            if want_reading_heads:
                ap_gpa_z = ensure_reading_head_params(ap_gpa_z, actor_cfg)
            if want_cand_target:
                ap_gpa_z = ensure_cand_target_params(ap_gpa_z, actor_cfg)
            if want_actor_qpub:
                ap_gpa_z = ensure_actor_qpub_params(ap_gpa_z, actor_cfg)
            if actor_cfg.enable_s3_equiv:
                ap_gpa_z = project_s3_equiv_params(ap_gpa_z)
            a_opt_loaded = a_opt_loaded._replace(
                gpa_z=jax.device_put(
                    {k: jnp.asarray(v, dtype=jnp.float32) for k, v in ap_gpa_z.items()},
                    dev,
                )
            )
        elif a_opt_loaded.gpa_z is None:
            a_opt_loaded = a_opt_loaded._replace(
                gpa_z=jax.device_put(
                    {k: jnp.array(v, dtype=jnp.float32, copy=True) for k, v in ap.items()},
                    dev,
                )
            )
    print(f"[MODEL] Actor={count_params(ap):,} | PrivQ={count_params(qp):,}", flush=True)
    return ModelArtifacts(
        ap=ap,
        qp=qp,
        ap_ema=ap_ema,
        qp_ema=qp_ema,
        ap_eval_ema=ap_eval_ema,
        ap_kl_ref=ap_kl_ref,
        ap_edm2=ap_edm2,
        privq_init_params=privq_init_params,
        actor_init_params=actor_init_params,
        privq_init_np=privq_init_np,
        actor_init_np=actor_init_np,
        pion_warmup_adam=pion_warmup_adam,
        a_opt_loaded=a_opt_loaded,
        q_opt_loaded=q_opt_loaded,
        want_reading_heads=want_reading_heads,
        want_cand_target=want_cand_target,
    )
