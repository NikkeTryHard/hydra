"""Model, optimizer, and schedule configuration builders for BC training."""

from __future__ import annotations

import argparse
import dataclasses
import math

from hydra3_tpu.cli.train_bc.types import BcTrainConfig
from hydra3_tpu.config import V72ModelConfig, V72RlConfig


def wsd_lr_bc(
    base_lr: float,
    min_ratio: float,
    warmup_frac: float,
    stable_frac: float,
    step: int,
    total_steps: int,
) -> float:
    """Exact Warmup-Stable-Decay (WSD) schedule matching CUDA `v72_bc_trainer.cu:wsd_lr_bc`."""
    tot = float(max(1, int(total_steps)))
    wf = min(0.5, max(0.0, float(warmup_frac)))
    sf = min(1.0, max(0.0, float(stable_frac)))
    warmup_steps = max(0.0, math.floor(wf * tot))
    s = float(max(1, int(step)))
    if warmup_steps >= 1.0 and s <= warmup_steps:
        return float(base_lr) * min(1.0, max(0.01, s / warmup_steps))
    mr = min(1.0, max(0.0, float(min_ratio)))
    if mr >= 0.9999:
        return float(base_lr)
    post_warmup = max(1.0, tot - warmup_steps)
    decay_start = warmup_steps + sf * post_warmup
    if s <= decay_start:
        return float(base_lr)
    decay_len = max(1.0, tot - decay_start)
    tau = min(1.0, max(0.0, (s - decay_start) / decay_len))
    mult = mr + (1.0 - mr) * 0.5 * (1.0 + math.cos(math.pi * tau))
    return float(base_lr) * mult


def estimate_sched_total_steps(
    *,
    train_games: int,
    epochs: int,
    global_batch: int,
    max_steps: int = 0,
    sched_total_steps: int = 0,
    drop_forced: bool = True,
) -> int:
    """Compute WSD schedule total steps using empirical dec/game (590 drop-forced, 620 raw)."""
    if int(sched_total_steps) > 0:
        return int(sched_total_steps)
    if int(max_steps) > 0:
        return int(max_steps)
    dec_per_game = 590 if bool(drop_forced) else 620
    est_decs = max(1, int(train_games)) * dec_per_game * max(1, int(epochs))
    return max(1, est_decs // max(1, int(global_batch)))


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
        batch_size=int(args.batch_size),
        grad_accum=int(args.grad_accum),
        opt_mode=str(args.opt_mode),
        actor_lr=float(args.actor_lr),
        critic_lr=float(args.critic_lr),
        lr_min_ratio=float(args.lr_min_ratio),
        warmup_frac=float(args.warmup_frac),
        wsd_stable_frac=float(args.wsd_stable_frac),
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
        b1_weight=float(args.b1_weight),
        b2_weight=float(args.b2_weight),
        b2_pos_weight=float(args.b2_pos_weight),
        cand_target_weight=float(args.cand_target_weight),
        cand_target_stop_grad=bool(args.cand_target_stop_grad),
        actor_rank4_weight=float(args.actor_rank4_weight),
        actor_hlgauss_weight=float(args.actor_hlgauss_weight),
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
