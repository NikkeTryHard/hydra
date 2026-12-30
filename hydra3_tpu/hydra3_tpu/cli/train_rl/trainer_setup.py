"""MahCu pool, initial trainer state, and trainer bootstrap for v7.2 RL training."""

from __future__ import annotations

import atexit
import time
from dataclasses import dataclass
from typing import Any

import jax

from hydra3_tpu.cli.train_rl.config_resolve import _resolve_initial_eval_ema_steps
from hydra3_tpu.cli.train_rl.io_utils import derive_pool_seed
from hydra3_tpu.cli.train_rl.league import create_mahcu_tpu_pool
from hydra3_tpu.cli.train_rl.league_runtime import LeagueRuntime
from hydra3_tpu.cli.train_rl.model_setup import ModelArtifacts
from hydra3_tpu.cli.train_rl.startup import StartupState
from hydra3_tpu.config import V72RlConfig, payoff_vector
from hydra3_tpu.kernels.dispatch import make_kernel_ops
from hydra3_tpu.trainer import Hydra3TpuTrainer, make_initial_train_state


@dataclass
class TrainerRuntime:
    """Initialized MahCu pool, trainer state, trainer, and kernel ops."""

    pool: Any
    state: Any
    trainer: Hydra3TpuTrainer
    tr_ops: Any
    ro_ops: Any
    pool_seed: int
    total_decs: int
    t_run0: float


def build_trainer(
    startup: StartupState,
    model: ModelArtifacts,
    league: LeagueRuntime,
    rl_cfg: V72RlConfig,
    *,
    actor_b2_meta: dict[str, Any],
    resolved_opt: str,
) -> TrainerRuntime:
    """Create the MahCu pool and Hydra3TpuTrainer, restoring resumed state/tv/EMA state."""
    args = startup.args
    actor_cfg = startup.actor_cfg
    privq_cfg = startup.privq_cfg
    backend = startup.backend
    dev = startup.dev
    do_new_stage_reset = startup.do_new_stage_reset
    init_kl_ref_path = startup.init_kl_ref_path
    mext = startup.mext
    resumed_rng_key = startup.resumed_rng_key
    resumed_total_decs = startup.resumed_total_decs
    resumed_trainer_state = startup.resumed_trainer_state
    resumed_tv_npz = startup.resumed_tv_npz
    start_gen = startup.start_gen
    use_actor_gpa = startup.use_actor_gpa
    use_muon = startup.use_muon
    want_actor_qpub = startup.want_actor_qpub
    want_draw_cv37 = startup.want_draw_cv37
    wire_version = startup.wire_version
    ap = model.ap
    qp = model.qp
    ap_ema = model.ap_ema
    qp_ema = model.qp_ema
    ap_edm2 = model.ap_edm2
    ap_eval_ema = model.ap_eval_ema
    ap_kl_ref = model.ap_kl_ref
    a_opt_loaded = model.a_opt_loaded
    q_opt_loaded = model.q_opt_loaded
    actor_init_params = model.actor_init_params
    privq_init_params = model.privq_init_params
    pion_warmup_adam = model.pion_warmup_adam
    want_reading_heads = model.want_reading_heads
    want_cand_target = model.want_cand_target
    eval_ref_is_gen0_random = league.eval_ref_is_gen0_random
    s1_ref_raw = league.s1_ref_raw
    static_league_opp_weights = league.static_league_opp_weights
    pool_seed = derive_pool_seed(args.seed, start_gen)
    aux_cohorts = 2 if (args.eval_every > 0 or args.fork_max_count > 0) else 0
    pool = create_mahcu_tpu_pool(
        mext.MahCuTpuPool,
        args.tables_dir,
        args.batch_per_cohort,
        args.num_cohorts + aux_cohorts,
        args.cpu_threads,
        pool_seed,
        0,
        16,
        privq_factorization_a=args.privq_factorization_a,
        crn_group=args.crn_group,
        fork_per_seat_draw_queues=rl_cfg.fork_per_seat_draw_queues,
        enable_aivat_vr2=rl_cfg.aivat_in_rl,
        wire_version=wire_version,
        packed_tok_pub=bool(rl_cfg.packed_tok_pub),
    )
    for c in range(args.num_cohorts):
        pool.reset_cohort(c, True)
    if rl_cfg.imag_deal_anti and hasattr(pool, "set_imag_deal_anti"):
        pool.set_imag_deal_anti(True)
    if rl_cfg.aivat_v28 and hasattr(pool, "set_aivat_v28"):
        pool.set_aivat_v28(True, str(rl_cfg.aivat_vgrp_ckpt or rl_cfg.vgrp_ckpt or ""))
        if hasattr(pool, "set_aivat_u4"):
            pool.set_aivat_u4(
                payoff_vector(
                    rl_cfg.utility_mode,
                    rl_cfg.lambda_4th,
                    entropic_risk_beta=rl_cfg.entropic_risk_beta,
                )
            )
    if want_draw_cv37 and hasattr(pool, "set_emit_draw_cv37"):
        pool.set_emit_draw_cv37(True)

    tr_ops, ro_ops = make_kernel_ops(backend, directed_graph_bias=actor_cfg.directed_graph_bias)
    state = make_initial_train_state(
        ap,
        qp,
        actor_cfg,
        privq_cfg,
        seed=args.seed + 7 + start_gen,
        device=dev,
        use_muon=use_muon,
        enable_hyperball=bool(rl_cfg.enable_hyperball and use_muon),
        opt_mode=resolved_opt,
        pion_warmup_adam=pion_warmup_adam,
        actor_ema=ap_ema,
        privq_ema=qp_ema,
        actor_opt=a_opt_loaded,
        privq_opt=q_opt_loaded,
        ensure_reading_heads=want_reading_heads,
        ensure_cand_target_head=want_cand_target,
        ensure_actor_qpub_head=want_actor_qpub,
        ensure_draw_cv37_head=want_draw_cv37,
        enable_smooth_gpa=use_actor_gpa,
        core_muon_lr_mult=float(args.core_muon_lr_mult),
    )
    if resumed_rng_key is not None:
        state = state._replace(rng_key=resumed_rng_key)

    trainer = Hydra3TpuTrainer(
        actor_cfg,
        privq_cfg,
        rl_cfg,
        pack_steps=args.pack_steps,
        kernel_ops=tr_ops,
        rollout_kernel_ops=ro_ops,
        device=dev,
        seed=pool_seed,
        tables_dir=args.tables_dir,
        core_muon_lr_mult=float(args.core_muon_lr_mult),
        loop_kd_weight=float(args.loop_kd_weight),
        init_actor_kl_ref=(
            ap_kl_ref if (rl_cfg.kl_ref_frozen_bc or rl_cfg.ref_reset_every > 0) else None
        ),
        league_opp_weights=static_league_opp_weights,
    )
    atexit.register(trainer.close)
    if rl_cfg.kl_ref_frozen_bc:
        print(
            f"[KL-BC-ANCHOR] Frozen Reverse-KL anchor locked to {init_kl_ref_path} "
            f"(alpha_0={rl_cfg.kl_ema_beta:g}, alpha_min={max(0.0, rl_cfg.kl_ema_end):g}, "
            f"power={rl_cfg.kl_ema_power:g}, g0={rl_cfg.kl_ema_g0:g})",
            flush=True,
        )
    init_eval_ema_steps = _resolve_initial_eval_ema_steps(ap_eval_ema, start_gen=start_gen)
    if ap_eval_ema is not None:
        trainer.set_eval_actor(ap_eval_ema, steps=init_eval_ema_steps)
    elif rl_cfg.eval_ema_beta > 0.0:
        trainer.set_eval_actor(state.actor_ema, steps=init_eval_ema_steps)
    if privq_init_params is not None or actor_init_params is not None:
        privq_init_d = (
            jax.device_put(privq_init_params, dev) if privq_init_params is not None else None
        )
        actor_init_d = (
            jax.device_put(actor_init_params, dev) if actor_init_params is not None else None
        )
        set_l2_fn = getattr(trainer, "set_l2_init_params", None)
        if callable(set_l2_fn):
            set_l2_fn(privq_init=privq_init_d, actor_init=actor_init_d)
        else:
            if privq_init_d is not None:
                trainer.__dict__["_privq_l2_init"] = privq_init_d
            if actor_init_d is not None:
                trainer.__dict__["_actor_l2_init"] = actor_init_d
    if resumed_trainer_state is not None:
        trainer.restore_trainer_state(resumed_trainer_state)
        # Fresh MahCuTpuPool above was reset to East-1; clear stale mid-hanchan SI table state.
        trainer.reset_single_interv_state()
    if rl_cfg.enable_edm2_ema:
        if do_new_stage_reset:
            trainer.reset_edm2_emas()
        elif ap_edm2:
            trainer.set_edm2_actors(ap_edm2)
    if trainer._init_dw1_d is None:
        trainer.set_init_event_gru_dw(
            s1_ref_raw if (eval_ref_is_gen0_random and not do_new_stage_reset) else ap
        )
    if resumed_tv_npz is not None and trainer._tv_ring is not None:
        trainer._tv_ring.load_state_npz(resumed_tv_npz)

    total_decs = (
        int(trainer.total_decisions)
        if (resumed_trainer_state is not None and trainer.total_decisions > 0)
        else (
            resumed_total_decs
            if resumed_total_decs > 0
            else (start_gen - 1) * args.num_cohorts * args.horizon * args.batch_per_cohort
        )
    )
    t_run0 = time.perf_counter()
    return TrainerRuntime(
        pool=pool,
        state=state,
        trainer=trainer,
        tr_ops=tr_ops,
        ro_ops=ro_ops,
        pool_seed=pool_seed,
        total_decs=total_decs,
        t_run0=t_run0,
    )
