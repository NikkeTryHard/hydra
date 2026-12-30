"""Model, optimizer, and schedule configuration builders for BC training."""

from __future__ import annotations

import argparse
import dataclasses
import math

from hydra3_tpu.cli.train_bc.types import BcTrainConfig
from hydra3_tpu.config import V72ModelConfig, V72RlConfig


def wsd_decay_start_step(
    warmup_frac: float,
    stable_frac: float,
    total_steps: int,
    decay_start_frac: float = -1.0,
) -> float:
    """Compute WSD decay-start step (`round(decay_start_frac * total)` if > 0, else legacy)."""
    tot = float(max(1, int(total_steps)))
    wf = min(0.5, max(0.0, float(warmup_frac)))
    dsf = float(decay_start_frac)
    if not math.isfinite(dsf):
        raise ValueError(f"wsd_decay_start_frac must be finite, got {decay_start_frac}")
    if dsf > 0.0:
        if not (wf < dsf < 1.0):
            raise ValueError(
                f"wsd_decay_start_frac must be in (warmup_frac={wf}, 1.0) when > 0, got {dsf}"
            )
        return float(round(dsf * tot))
    sf = min(1.0, max(0.0, float(stable_frac)))
    warmup_steps = max(0.0, math.floor(wf * tot))
    post_warmup = max(1.0, tot - warmup_steps)
    return warmup_steps + sf * post_warmup


def wsd_lr_bc(
    base_lr: float,
    min_ratio: float,
    warmup_frac: float,
    stable_frac: float,
    step: int,
    total_steps: int,
    decay_start_frac: float = -1.0,
) -> float:
    """Exact Warmup-Stable-Decay (WSD) schedule matching CUDA `v72_bc_trainer.cu:wsd_lr_bc`."""
    tot = float(max(1, int(total_steps)))
    wf = min(0.5, max(0.0, float(warmup_frac)))
    decay_start = wsd_decay_start_step(
        warmup_frac, stable_frac, total_steps, decay_start_frac=decay_start_frac
    )
    warmup_steps = max(0.0, math.floor(wf * tot))
    s = float(max(1, int(step)))
    if warmup_steps >= 1.0 and s <= warmup_steps:
        return float(base_lr) * min(1.0, max(0.01, s / warmup_steps))
    mr = min(1.0, max(0.0, float(min_ratio)))
    if mr >= 0.9999:
        return float(base_lr)
    if s <= decay_start:
        return float(base_lr)
    decay_len = max(1.0, tot - decay_start)
    tau = min(1.0, max(0.0, (s - decay_start) / decay_len))
    mult = mr + (1.0 - mr) * 0.5 * (1.0 + math.cos(math.pi * tau))
    return float(base_lr) * mult


def wsd_label_smoothing_bc(
    ls_start: float,
    ls_end: float,
    warmup_frac: float,
    stable_frac: float,
    step: int,
    total_steps: int,
    decay_start_frac: float = -1.0,
) -> float:
    """Hold `ls_start` through warmup+stable, then linearly decay to `ls_end` over WSD cooldown."""
    start_v = float(ls_start)
    end_v = float(ls_end)
    if end_v < 0.0:
        return start_v
    tot = float(max(1, int(total_steps)))
    s = float(max(1, int(step)))
    decay_start = wsd_decay_start_step(
        warmup_frac, stable_frac, total_steps, decay_start_frac=decay_start_frac
    )
    if s <= decay_start:
        return start_v
    decay_len = max(1.0, tot - decay_start)
    tau = min(1.0, max(0.0, (s - decay_start) / decay_len))
    return start_v + (end_v - start_v) * tau


def wsd_step_schedules_bc(
    bc_cfg: BcTrainConfig,
    step: int,
    total_steps: int,
) -> tuple[float, float, float | None]:
    """Compute `(actor_lr, critic_lr, cur_ls_or_none)` for BC training step `step`."""
    cur_a_lr = wsd_lr_bc(
        bc_cfg.actor_lr,
        bc_cfg.lr_min_ratio,
        bc_cfg.warmup_frac,
        bc_cfg.wsd_stable_frac,
        step,
        total_steps,
        decay_start_frac=bc_cfg.wsd_decay_start_frac,
    )
    cur_q_lr = wsd_lr_bc(
        bc_cfg.critic_lr,
        bc_cfg.lr_min_ratio,
        bc_cfg.warmup_frac,
        bc_cfg.wsd_stable_frac,
        step,
        total_steps,
        decay_start_frac=bc_cfg.wsd_decay_start_frac,
    )
    cur_ls = (
        wsd_label_smoothing_bc(
            bc_cfg.label_smoothing,
            bc_cfg.label_smoothing_end,
            bc_cfg.warmup_frac,
            bc_cfg.wsd_stable_frac,
            step,
            total_steps,
            decay_start_frac=bc_cfg.wsd_decay_start_frac,
        )
        if bc_cfg.label_smoothing_end >= 0.0
        else None
    )
    return cur_a_lr, cur_q_lr, cur_ls


def estimate_sched_total_steps(
    *,
    train_games: int,
    epochs: int,
    global_batch: int,
    max_steps: int = 0,
    sched_total_steps: int = 0,
    drop_forced: bool = True,
    max_active_decisions: int = 0,
) -> int:
    """Compute WSD schedule total steps using empirical dec/game (590 drop-forced, 620 raw)."""
    if int(sched_total_steps) > 0:
        return int(sched_total_steps)
    gb = max(1, int(global_batch))
    cap_steps = (
        max(1, (int(max_active_decisions) + gb - 1) // gb) if int(max_active_decisions) > 0 else 0
    )
    if int(max_steps) > 0:
        return min(int(max_steps), cap_steps) if cap_steps > 0 else int(max_steps)
    dec_per_game = 590 if bool(drop_forced) else 620
    est_decs = max(1, int(train_games)) * dec_per_game * max(1, int(epochs))
    corpus_steps = max(1, est_decs // gb)
    return min(corpus_steps, cap_steps) if cap_steps > 0 else corpus_steps


def build_model_configs(
    *,
    preset: str = "5m_clean",
    critic_preset: str = "auto",
    wire_version: int | None = None,
    enable_s3_equiv: bool | None = None,
    directed_graph_bias: bool | None = None,
    enable_cand_direct: bool | None = None,
    readout_mode: str | None = None,
    readout_tile_slots: int | None = None,
    enable_scorer_pre_rmsnorm: bool = False,
    scorer_fp32_head: bool = False,
    retro_event_pool: bool = False,
    retro_event_residual: bool = False,
    critic_perm24: bool = False,
    critic_assign4x4: bool = False,
) -> tuple[V72ModelConfig, V72ModelConfig]:
    """Construct aligned Actor and PrivQCritic `V72ModelConfig`s for Human BC."""
    if bool(critic_perm24) and bool(critic_assign4x4):
        raise ValueError("--critic-perm24 and --critic-assign4x4 are mutually exclusive.")
    actor_base = V72ModelConfig.from_preset(
        preset,
        is_priv_qcritic=False,
        wire_version=wire_version,
        enable_s3_equiv=enable_s3_equiv,
        directed_graph_bias=directed_graph_bias,
        enable_cand_direct=enable_cand_direct,
        readout_mode=readout_mode,
        readout_tile_slots=readout_tile_slots,
        enable_scorer_pre_rmsnorm=bool(enable_scorer_pre_rmsnorm),
        scorer_fp32_head=bool(scorer_fp32_head),
        retro_event_pool=bool(retro_event_pool),
        retro_event_residual=bool(retro_event_residual),
    )
    eff_cand_direct = bool(
        actor_base.enable_cand_direct
        and actor_base.has_cand_feat
        and (not actor_base.uses_per_tile_readout)
    )
    actor_cfg = (
        dataclasses.replace(actor_base, enable_cand_direct=eff_cand_direct)
        if actor_base.enable_cand_direct != eff_cand_direct
        else actor_base
    )

    c_preset = preset if str(critic_preset).strip().lower() in ("", "auto") else str(critic_preset)
    privq_cfg = V72ModelConfig.from_preset(
        c_preset,
        is_priv_qcritic=True,
        wire_version=actor_cfg.wire_version,
        enable_s3_equiv=actor_cfg.enable_s3_equiv,
        directed_graph_bias=actor_cfg.directed_graph_bias,
        enable_cand_direct=False,
        enable_scorer_pre_rmsnorm=False,
        scorer_fp32_head=False,
        critic_perm24=bool(critic_perm24),
        critic_assign4x4=bool(critic_assign4x4),
        retro_event_pool=bool(actor_cfg.retro_event_pool),
        retro_event_residual=bool(actor_cfg.retro_event_residual),
    )
    return actor_cfg, privq_cfg


def build_rl_opt_config(bc_cfg: BcTrainConfig, *, is_privq: bool) -> V72RlConfig:
    """Create `V72RlConfig` adapter reusing `optim.init_opt_state` and `optim.optimizer_step`."""
    opt_mode = str(bc_cfg.opt_mode).strip().lower()
    use_muon = opt_mode in ("muon", "pion")
    return V72RlConfig(
        utility_mode=bc_cfg.utility_mode,
        lambda_4th=float(bc_cfg.uma_lambda),
        use_muon=use_muon,
        opt_mode=opt_mode,
        cautious_adam_mask=False,
        cautious_wd=False,
        enable_hyperball=False,
        actor_lr=float(bc_cfg.actor_lr),
        critic_lr=float(bc_cfg.critic_lr),
        muon_lr_ratio=float(bc_cfg.muon_lr_ratio),
        muon_wd=float(bc_cfg.critic_muon_wd if is_privq else bc_cfg.muon_wd),
        critic_muon_wd=float(bc_cfg.critic_muon_wd),
        muon_beta1=float(bc_cfg.muon_beta1),
        muon_ns_iters=5,
        muon_rms_scale=0.2,
        muon_bf16_ns=bool(bc_cfg.muon_bf16_ns),
        adam_beta1=float(bc_cfg.adam_beta1),
        adam_beta2=float(bc_cfg.adam_beta2),
        adam_eps=1.0e-8,
        event_gru_dw_lr_mult=float(bc_cfg.event_gru_dw_lr_mult),
        region_b_wd=float(bc_cfg.critic_wd if is_privq else bc_cfg.adam_wd),
        critic_wd=float(bc_cfg.critic_wd),
        max_grad_norm=float(bc_cfg.max_grad_norm),
        wire_version=int(bc_cfg.wire_version),
    )


def build_run_configs_from_args(
    args: argparse.Namespace,
) -> tuple[V72ModelConfig, V72ModelConfig, BcTrainConfig]:
    """Build aligned Actor/PrivQ model configs and BC training config from parsed CLI args."""
    actor_cfg, privq_cfg = build_model_configs(
        preset=args.preset,
        critic_preset=args.critic_preset,
        wire_version=args.wire_version,
        enable_s3_equiv=args.s3_equiv,
        directed_graph_bias=args.directed_graph_bias,
        enable_cand_direct=args.cand_direct,
        readout_mode=args.readout_mode,
        readout_tile_slots=int(args.readout_tile_slots),
        enable_scorer_pre_rmsnorm=bool(getattr(args, "scorer_pre_rmsnorm", False)),
        scorer_fp32_head=bool(getattr(args, "scorer_fp32_head", False)),
        retro_event_pool=bool(args.retro_event_pool),
        retro_event_residual=bool(args.retro_event_residual),
        critic_perm24=bool(args.critic_perm24),
        critic_assign4x4=bool(args.critic_assign4x4),
    )
    if actor_cfg.uses_per_tile_readout and float(args.cand_target_weight) > 0.0:
        raise ValueError("--cand-target-weight > 0 is incompatible with readout_mode='per_tile'.")
    eff_max_events = int(args.max_events) if int(args.max_events) > 0 else int(actor_cfg.max_events)
    bc_cfg = BcTrainConfig(
        preset=actor_cfg.preset,
        critic_preset=privq_cfg.preset,
        wire_version=actor_cfg.wire_version,
        max_events=eff_max_events,
        privq_factorization_a=bool(args.privq_factorization_a),
        retro_event_residual=bool(actor_cfg.retro_event_residual),
        critic_assign4x4=bool(privq_cfg.critic_assign4x4),
        enable_scorer_pre_rmsnorm=bool(actor_cfg.enable_scorer_pre_rmsnorm),
        scorer_fp32_head=bool(actor_cfg.scorer_fp32_head),
        batch_size=int(args.batch_size),
        grad_accum=int(args.grad_accum),
        opt_mode=str(args.opt_mode),
        actor_lr=float(args.actor_lr),
        critic_lr=float(args.critic_lr),
        lr_min_ratio=float(args.lr_min_ratio),
        warmup_frac=float(args.warmup_frac),
        wsd_stable_frac=float(args.wsd_stable_frac),
        wsd_decay_start_frac=float(args.wsd_decay_start_frac),
        adam_beta1=float(args.adam_beta1),
        adam_beta2=float(args.adam_beta2),
        adam_wd=float(args.adam_wd),
        muon_lr_ratio=float(args.muon_lr_ratio),
        muon_wd=float(args.muon_wd),
        muon_beta1=float(args.muon_beta1),
        muon_bf16_ns=bool(args.muon_bf16_ns),
        critic_wd=float(args.critic_wd),
        critic_muon_wd=float(args.critic_muon_wd),
        max_grad_norm=float(args.max_grad_norm),
        event_gru_dw_lr_mult=float(args.event_gru_dw_lr_mult),
        ema_beta=float(args.ema_beta),
        privq_ema_beta=float(args.privq_ema_beta),
        label_smoothing=float(args.label_smoothing),
        label_smoothing_end=float(args.label_smoothing_end),
        b1_weight=float(args.b1_weight),
        b2_weight=float(args.b2_weight),
        b2_pos_weight=float(args.b2_pos_weight),
        b2_mean_weight=bool(args.b2_mean_weight),
        cand_target_weight=float(args.cand_target_weight),
        cand_target_stop_grad=bool(args.cand_target_stop_grad),
        cand_target_all_rows=bool(args.cand_target_all_rows),
        actor_rank4_weight=float(args.actor_rank4_weight),
        actor_hlgauss_weight=float(args.actor_hlgauss_weight),
        actor_vh_all_rows=bool(args.actor_vh_all_rows),
        hlgauss_mode=str(args.hlgauss_mode),
        train_privq=bool(args.train_privq),
        q_rk4_weight=float(args.q_rk4_weight),
        q_mse_weight=float(args.q_mse_weight),
        q_huber_delta=float(args.q_huber_delta),
        critic_rank4_weight=float(args.critic_rank4_weight),
        critic_hlgauss_weight=float(args.critic_hlgauss_weight),
        utility_mode=args.utility_mode,
        uma_lambda=float(args.uma_lambda),
    )
    return actor_cfg, privq_cfg, bc_cfg
