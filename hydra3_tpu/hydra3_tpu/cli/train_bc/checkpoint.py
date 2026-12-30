"""Checkpoint metadata and safetensors save helpers for BC training."""

from __future__ import annotations

from pathlib import Path

from hydra3_tpu.cli.train_bc.types import (
    BcPrivqTrainState,
    BcTrainConfig,
    BcTrainState,
)
from hydra3_tpu.config import V72ModelConfig
from hydra3_tpu.model import ParamsDict
from hydra3_tpu.safetensors_io import (
    compute_canary_logit_hash,
    params_to_numpy_f32,
    save_safetensors_numpy,
)


def build_bc_ckpt_metadata(
    *,
    cfg: V72ModelConfig,
    bc_cfg: BcTrainConfig,
    git_sha: str,
    step: int,
    total_decisions: int,
    is_ema: bool,
    ema_kind: str,
    has_cand_target: bool = False,
    canary_hash: str = "",
) -> dict[str, str]:
    """Build full v7.2/v7.3/v7.4 safetensors `__metadata__` compatible with TPU & CUDA loaders."""
    opt_mode = str(bc_cfg.opt_mode).strip().lower()
    use_muon = opt_mode in ("muon", "pion")
    privq_fa = bool(bc_cfg.privq_factorization_a) if cfg.is_priv_qcritic else False
    meta: dict[str, str] = {
        "arch": cfg.preset,
        "wire_version": str(int(cfg.wire_version)),
        "max_events": str(int(bc_cfg.max_events)),
        "enable_event_gru": "true" if cfg.enable_event_gru else "false",
        "enable_attn_res": "true" if cfg.enable_attn_res else "false",
        "enable_s3_equiv": "true" if cfg.enable_s3_equiv else "false",
        "directed_graph_bias": "true" if cfg.directed_graph_bias else "false",
        "enable_cand_direct": "true" if cfg.enable_cand_direct else "false",
        "privq_factorization_a": "true" if privq_fa else "false",
        "enable_dist_q_rank4": "true"
        if (cfg.is_priv_qcritic and cfg.enable_dist_q_rank4)
        else "false",
        "backend": "tpu",
        "git_sha": git_sha,
        "utility_mode": str(bc_cfg.utility_mode),
        "opt_mode": opt_mode,
        "use_muon": "true" if use_muon else "false",
        "is_ema": "true" if is_ema else "false",
        "ema_kind": str(ema_kind),
        "step": str(int(step)),
        "gen": str(int(step)),
        "total_decisions": str(int(total_decisions)),
        "wire_features_v2": "true",
        "b1_norm_unseen": "true",
        "b1_norm_90": "exact_n_unseen",
        "b2_pos_weight": str(float(bc_cfg.b2_pos_weight)),
    }
    if cfg.uses_per_tile_readout:
        meta["readout_mode"] = str(cfg.readout_mode)
        meta["readout_tile_slots"] = str(int(cfg.readout_tile_slots))
    if cfg.enable_scorer_pre_rmsnorm:
        meta["enable_scorer_pre_rmsnorm"] = "true"
    if cfg.scorer_fp32_head:
        meta["scorer_fp32_head"] = "true"
    if cfg.is_priv_qcritic and cfg.critic_perm24:
        meta["critic_perm24"] = "1"
    if cfg.uses_critic_assign4x4:
        meta["critic_assign4x4"] = "true"
    if cfg.retro_event_pool:
        meta["retro_event_pool"] = "true"
    if cfg.retro_event_residual:
        meta["retro_event_residual"] = "true"
    if (not cfg.is_priv_qcritic) and has_cand_target:
        meta["enable_cand_target"] = "true"
    hlg_mode = str(bc_cfg.hlgauss_mode).strip().lower()
    if hlg_mode != "legacy_24k":
        meta["hlgauss_mode"] = hlg_mode
    if canary_hash:
        meta["canary_logit_hash"] = canary_hash
    return meta


def save_bc_checkpoint(
    path: Path,
    params: ParamsDict,
    cfg: V72ModelConfig,
    bc_cfg: BcTrainConfig,
    *,
    git_sha: str,
    step: int,
    total_decisions: int,
    is_ema: bool,
    ema_kind: str,
    compute_canary: bool = True,
) -> str:
    """Atomically write F32 safetensors checkpoint with full v7.2/v7.3 metadata and canary hash."""
    np_dict = params_to_numpy_f32(params)
    canary = compute_canary_logit_hash(np_dict, cfg) if compute_canary else ""
    meta = build_bc_ckpt_metadata(
        cfg=cfg,
        bc_cfg=bc_cfg,
        git_sha=git_sha,
        step=step,
        total_decisions=total_decisions,
        is_ema=is_ema,
        ema_kind=ema_kind,
        has_cand_target=("cand_target.w" in np_dict),
        canary_hash=canary,
    )
    privq_fa = bool(bc_cfg.privq_factorization_a) if cfg.is_priv_qcritic else False
    # Preserve explicit max_events override when it differs from cfg.max_events.
    cfg_for_save = cfg if int(bc_cfg.max_events) == int(cfg.max_events) else None
    save_safetensors_numpy(
        path,
        np_dict,
        metadata=meta,
        privq_factorization_a=privq_fa,
        cfg=cfg_for_save,
    )
    return canary


def save_final_bc_checkpoints(
    out_dir: Path,
    *,
    state: BcTrainState,
    privq_state: BcPrivqTrainState | None,
    actor_cfg: V72ModelConfig,
    privq_cfg: V72ModelConfig,
    bc_cfg: BcTrainConfig,
    git_sha: str,
    step: int,
    total_decisions: int,
) -> None:
    """Write final latest/EMA checkpoints (+ fallback *.best when no validation ran)."""
    final_privq_params = privq_state.privq_params if privq_state is not None else state.privq_params
    final_privq_ema = privq_state.privq_ema if privq_state is not None else state.privq_ema
    save_bc_checkpoint(
        out_dir / "actor.latest.safetensors",
        state.actor_params,
        actor_cfg,
        bc_cfg,
        git_sha=git_sha,
        step=step,
        total_decisions=total_decisions,
        is_ema=False,
        ema_kind="latest",
    )
    save_bc_checkpoint(
        out_dir / "actor.ema.safetensors",
        state.actor_ema,
        actor_cfg,
        bc_cfg,
        git_sha=git_sha,
        step=step,
        total_decisions=total_decisions,
        is_ema=True,
        ema_kind="ema",
    )
    if not (out_dir / "actor.best.safetensors").exists():
        save_bc_checkpoint(
            out_dir / "actor.best.safetensors",
            state.actor_ema,
            actor_cfg,
            bc_cfg,
            git_sha=git_sha,
            step=step,
            total_decisions=total_decisions,
            is_ema=True,
            ema_kind="best",
        )
    if bc_cfg.train_privq and final_privq_params is not None and final_privq_ema is not None:
        save_bc_checkpoint(
            out_dir / "privq.latest.safetensors",
            final_privq_params,
            privq_cfg,
            bc_cfg,
            git_sha=git_sha,
            step=step,
            total_decisions=total_decisions,
            is_ema=False,
            ema_kind="latest",
        )
        save_bc_checkpoint(
            out_dir / "privq.ema.safetensors",
            final_privq_ema,
            privq_cfg,
            bc_cfg,
            git_sha=git_sha,
            step=step,
            total_decisions=total_decisions,
            is_ema=True,
            ema_kind="ema",
        )
        if not (out_dir / "privq.best.safetensors").exists():
            save_bc_checkpoint(
                out_dir / "privq.best.safetensors",
                final_privq_ema,
                privq_cfg,
                bc_cfg,
                git_sha=git_sha,
                step=step,
                total_decisions=total_decisions,
                is_ema=True,
                ema_kind="best",
            )


def save_best_bc_checkpoints(
    out_dir: Path,
    *,
    val_res: dict[str, float] | None,
    state: BcTrainState,
    cur_privq_ema: ParamsDict | None,
    actor_cfg: V72ModelConfig,
    privq_cfg: V72ModelConfig,
    bc_cfg: BcTrainConfig,
    git_sha: str,
    step: int,
    total_decisions: int,
    best_val_ce: float,
    best_val_critic: float,
) -> tuple[float, float]:
    """Save `*.best` checkpoints when validation improves, returning updated best scores."""
    if val_res is None:
        return best_val_ce, best_val_critic
    if val_res["val_ce"] < best_val_ce:
        best_val_ce = val_res["val_ce"]
        save_bc_checkpoint(
            out_dir / "actor.best.safetensors",
            state.actor_ema,
            actor_cfg,
            bc_cfg,
            git_sha=git_sha,
            step=step,
            total_decisions=total_decisions,
            is_ema=True,
            ema_kind="best",
        )
    if (
        bc_cfg.train_privq
        and cur_privq_ema is not None
        and 0.0 < val_res["val_critic_score"] < best_val_critic
    ):
        best_val_critic = val_res["val_critic_score"]
        save_bc_checkpoint(
            out_dir / "privq.best.safetensors",
            cur_privq_ema,
            privq_cfg,
            bc_cfg,
            git_sha=git_sha,
            step=step,
            total_decisions=total_decisions,
            is_ema=True,
            ema_kind="best",
        )
    return best_val_ce, best_val_critic


def save_periodic_bc_checkpoints(
    out_dir: Path,
    *,
    state: BcTrainState,
    cur_privq_params: ParamsDict | None,
    cur_privq_ema: ParamsDict | None,
    actor_cfg: V72ModelConfig,
    privq_cfg: V72ModelConfig,
    bc_cfg: BcTrainConfig,
    git_sha: str,
    step: int,
    total_decisions: int,
) -> None:
    """Save periodic latest/EMA checkpoints mid-run."""
    save_bc_checkpoint(
        out_dir / "actor.latest.safetensors",
        state.actor_params,
        actor_cfg,
        bc_cfg,
        git_sha=git_sha,
        step=step,
        total_decisions=total_decisions,
        is_ema=False,
        ema_kind="latest",
    )
    save_bc_checkpoint(
        out_dir / "actor.ema.safetensors",
        state.actor_ema,
        actor_cfg,
        bc_cfg,
        git_sha=git_sha,
        step=step,
        total_decisions=total_decisions,
        is_ema=True,
        ema_kind="ema",
    )
    if bc_cfg.train_privq and cur_privq_params is not None and cur_privq_ema is not None:
        save_bc_checkpoint(
            out_dir / "privq.latest.safetensors",
            cur_privq_params,
            privq_cfg,
            bc_cfg,
            git_sha=git_sha,
            step=step,
            total_decisions=total_decisions,
            is_ema=False,
            ema_kind="latest",
        )
        save_bc_checkpoint(
            out_dir / "privq.ema.safetensors",
            cur_privq_ema,
            privq_cfg,
            bc_cfg,
            git_sha=git_sha,
            step=step,
            total_decisions=total_decisions,
            is_ema=True,
            ema_kind="ema",
        )


def save_swa_snapshot_checkpoint(
    out_dir: Path,
    *,
    snapshot_idx: int,
    actor_params: ParamsDict,
    actor_cfg: V72ModelConfig,
    bc_cfg: BcTrainConfig,
    git_sha: str,
    step: int,
    total_decisions: int,
) -> Path:
    """Save raw `actor_params` SWA snapshot preserving exact checkpoint metadata."""
    path = out_dir / f"actor.swa_k{int(snapshot_idx):02d}_step{int(step)}.safetensors"
    save_bc_checkpoint(
        path,
        actor_params,
        actor_cfg,
        bc_cfg,
        git_sha=git_sha,
        step=step,
        total_decisions=total_decisions,
        is_ema=False,
        ema_kind="swa_snapshot",
    )
    return path
