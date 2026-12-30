"""Checkpoint metadata, startup guards, and model-config resolution for v7.2 RL training."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from safetensors import safe_open as st_safe_open

from hydra3_tpu.cli.train_rl.ckpt_resume import (
    _parse_meta_bool,
    resolve_actor_readout_cfg,
    resolve_privq_critic_assign4x4,
    resolve_privq_critic_perm24,
    resolve_retro_event_pool,
    resolve_retro_event_residual,
)
from hydra3_tpu.cli.train_rl.league import _STYLE4_VERSION, _sanitize_style4
from hydra3_tpu.config import (
    GRAPH_EDGE_TYPES_DIRECTED,
    READOUT_MODE_PER_TILE,
    WIRE_VERSION_V8,
    WIRE_VERSION_V72,
    WIRE_VERSION_V73,
    V72ModelConfig,
    V72RlConfig,
    default_max_events_for_wire,
)
from hydra3_tpu.safetensors_io import load_safetensors_metadata


def _cfg_meta_flags(cfg: V72ModelConfig) -> dict[str, Any]:
    """Extract canonical P1-1 safetensors architecture flags from a `V72ModelConfig`."""
    flags: dict[str, Any] = {
        "enable_event_gru": bool(cfg.enable_event_gru),
        "enable_s3_equiv": bool(cfg.enable_s3_equiv),
        "directed_graph_bias": bool(cfg.directed_graph_bias),
        "enable_boardmix": bool(cfg.enable_boardmix),
        "enable_cand_direct": bool(cfg.enable_cand_direct),
    }
    if cfg.uses_per_tile_readout:
        flags["readout_mode"] = str(cfg.readout_mode)
        flags["readout_tile_slots"] = int(cfg.readout_tile_slots)
    if cfg.uses_critic_perm24:
        flags["critic_perm24"] = True
    if cfg.uses_critic_assign4x4:
        flags["critic_assign4x4"] = True
    if cfg.retro_event_pool:
        flags["retro_event_pool"] = True
    if cfg.retro_event_residual:
        flags["retro_event_residual"] = True
    if cfg.enable_scorer_pre_rmsnorm:
        flags["enable_scorer_pre_rmsnorm"] = True
    if cfg.scorer_fp32_head:
        flags["scorer_fp32_head"] = True
    return flags


def _guard_init_privq_factorization_a(args: argparse.Namespace, *, init_privq_path: str) -> None:
    """Reconcile `--privq-factorization-a` against `--init-privq` safetensors metadata."""
    ckpt_path = str(init_privq_path or "").strip()
    if not ckpt_path or not Path(ckpt_path).is_file():
        return
    try:
        pq_meta = load_safetensors_metadata(ckpt_path)
    except (OSError, ValueError, RuntimeError):
        return
    if "privq_factorization_a" not in pq_meta:
        return
    meta_fact_a = str(pq_meta["privq_factorization_a"]).strip().lower() in ("1", "true", "yes")
    if meta_fact_a and (not bool(args.privq_factorization_a)):
        args.privq_factorization_a = True
        print(
            f"[INIT-PRIVQ] Auto-enabled --privq-factorization-a=True from checkpoint "
            f"metadata ({ckpt_path}, privq_factorization_a={pq_meta['privq_factorization_a']!r})",
            flush=True,
        )
    elif (not meta_fact_a) and bool(args.privq_factorization_a):
        raise ValueError(
            f"[INIT-PRIVQ] --privq-factorization-a=True conflicts with checkpoint metadata "
            f"privq_factorization_a={pq_meta['privq_factorization_a']!r} in {ckpt_path}; "
            f"refusing to feed Factorization-A features into a Factorization-B checkpoint."
        )


def _validate_wave4_startup_args(args: argparse.Namespace) -> None:
    """Enforce fail-fast Wave-4 startup invariants (after parse_args auto-clear of skip_actor_value_head)."""
    use_actor_gpa = bool(float(args.actor_gpa_mu_x) > 0.0 and float(args.actor_gpa_mu_y) > 0.0)
    if use_actor_gpa and args.enable_hyperball:
        raise ValueError("Smooth GPA incompatible with Soft-Hyperball")
    if float(args.s34_reset_prob) > 0.0 and int(args.crn_group) != 1:
        raise ValueError(
            f"--s34-reset-prob={args.s34_reset_prob} requires --crn-group 1 "
            f"(got --crn-group {args.crn_group})"
        )
    if float(args.draw_cv37_weight) > 0.0 and (not bool(args.privq_factorization_a)):
        raise ValueError(
            "--draw-cv37-weight > 0 requires --privq-factorization-a "
            "to prevent future-wall leakage in PrivQ features."
        )
    if float(args.actor_vh_priv_blend) > 0.0 and bool(args.skip_actor_value_head):
        raise ValueError(
            "--actor-vh-priv-blend > 0 conflicts with --skip-actor-value-head; "
            "pass --no-skip-actor-value-head or positive --actor-rank4-weight / "
            "--actor-hlgauss-weight."
        )
    ks_beta = float(getattr(args, "kickstart_beta_start", 0.0))
    ks_decay = int(getattr(args, "kickstart_decay_gens", 0))
    ks_ckpt = str(getattr(args, "kickstart_teacher_ckpt", "") or "").strip()
    if ks_beta > 0.0 and ks_decay > 0 and not ks_ckpt:
        raise ValueError(
            "--kickstart-beta-start > 0 and --kickstart-decay-gens > 0 require "
            "--kickstart-teacher-ckpt to be non-empty."
        )


def _build_ckpt_metadata(
    *,
    git_sha: str,
    preset: str,
    backend: str,
    is_ema: bool,
    ema_kind: str,
    gen: int,
    total_decisions: int,
    opt_mode: str,
    use_muon: bool,
    privq_factorization_a: bool = False,
    canary_hash: str = "",
    style4: list[float] | tuple[float, ...] | None = None,
    wire_version: int = 6,
    enable_event_gru: bool = True,
    enable_s3_equiv: bool = False,
    directed_graph_bias: bool = False,
    enable_boardmix: bool = False,
    enable_cand_direct: bool = False,
    readout_mode: str | None = None,
    readout_tile_slots: int | None = None,
    critic_perm24: bool = False,
    critic_assign4x4: bool = False,
    retro_event_pool: bool = False,
    retro_event_residual: bool = False,
    enable_scorer_pre_rmsnorm: bool = False,
    scorer_fp32_head: bool = False,
    b2_mode: str | None = None,
    b2_pos_weight: float | None = None,
    b2_danger_pos_weight: float | None = None,
) -> dict[str, str]:
    wv_i = int(wire_version)
    max_ev_i = default_max_events_for_wire(wv_i)
    meta = {
        "git_sha": git_sha,
        "arch": preset,
        "backend": backend,
        "is_ema": "true" if is_ema else "false",
        "ema_kind": ema_kind,
        "gen": str(int(gen)),
        "total_decisions": str(int(total_decisions)),
        "opt_mode": opt_mode,
        "use_muon": "true" if use_muon else "false",
        "privq_factorization_a": "true" if privq_factorization_a else "false",
        "wire_version": str(wv_i),
        "max_events": str(max_ev_i),
        "enable_event_gru": "1" if enable_event_gru else "0",
        "enable_s3_equiv": "1" if enable_s3_equiv else "0",
        "directed_graph_bias": "1" if directed_graph_bias else "0",
        "enable_boardmix": "1" if enable_boardmix else "0",
        "enable_cand_direct": "1" if enable_cand_direct else "0",
        "wire_features_v2": "true",
        "b1_norm_unseen": "true",
        "b1_norm_90": "exact_n_unseen",
    }
    if readout_mode == READOUT_MODE_PER_TILE:
        meta["readout_mode"] = str(readout_mode)
        if readout_tile_slots is not None:
            meta["readout_tile_slots"] = str(int(readout_tile_slots))
    if critic_perm24:
        meta["critic_perm24"] = "1"
    if critic_assign4x4:
        meta["critic_assign4x4"] = "true"
    if retro_event_pool:
        meta["retro_event_pool"] = "true"
    if retro_event_residual:
        meta["retro_event_residual"] = "true"
    if enable_scorer_pre_rmsnorm:
        meta["enable_scorer_pre_rmsnorm"] = "true"
    if scorer_fp32_head:
        meta["scorer_fp32_head"] = "true"
    if b2_mode is not None and str(b2_mode).strip():
        meta["b2_mode"] = str(b2_mode).strip()
    if b2_pos_weight is not None:
        meta["b2_pos_weight"] = str(float(b2_pos_weight))
    if b2_danger_pos_weight is not None:
        meta["b2_danger_pos_weight"] = str(float(b2_danger_pos_weight))
    if canary_hash:
        meta["canary_logit_hash"] = canary_hash
    if style4 is not None and len(style4) == 4:
        clean_s4 = _sanitize_style4(style4, style4_version=_STYLE4_VERSION)
        meta["style4"] = json.dumps([round(float(v), 6) for v in clean_s4])
        meta["style4_version"] = _STYLE4_VERSION
    return meta


def _resolve_actor_b2_meta(rl_cfg: V72RlConfig, *, init_actor_path: str) -> dict[str, Any]:
    """Resolve Actor B2 metadata; preserve base ckpt B2 fields whenever `rl_cfg.b2_weight == 0`."""
    if float(rl_cfg.b2_weight) > 0.0:
        return {"b2_pos_weight": float(rl_cfg.b2_pos_weight)}
    ckpt_path = str(init_actor_path or "").strip()
    if not ckpt_path or not Path(ckpt_path).is_file():
        return {}
    try:
        base_meta = load_safetensors_metadata(ckpt_path)
    except (OSError, ValueError, RuntimeError):
        return {}
    out: dict[str, Any] = {}
    raw_mode = str(base_meta.get("b2_mode", "")).strip()
    if raw_mode:
        out["b2_mode"] = raw_mode
    for k in ("b2_pos_weight", "b2_danger_pos_weight"):
        raw_v = str(base_meta.get(k, "")).strip()
        if raw_v:
            try:
                v_f = float(raw_v)
            except ValueError:
                v_f = None
            if v_f is not None and math.isfinite(v_f) and v_f > 0.0:
                out[k] = v_f
    return out


def _resolve_initial_eval_ema_steps(
    ap_eval_ema: Mapping[str, Any] | None,
    *,
    start_gen: int = 1,
) -> int:
    """Return initial `_eval_ema_steps` prior to optional `restore_trainer_state`.

    Standalone `--init-eval-ema` checkpoints lack a resumed `trainer_state` to
    restore `eval_ema_steps`; starting at `steps=0` would apply `beta=0.10` on
    Gen 1 and overwrite 90% of the pre-warmed EMA weights. Floor at
    `max(1000, int(start_gen))` when `ap_eval_ema` is loaded, and keep `0` when
    initializing fresh from `state.actor_ema` so stale Gen-0 weights decay smoothly.
    """
    if ap_eval_ema is not None:
        return max(1000, int(start_gen))
    return 0


def resolve_rl_model_configs(
    args: argparse.Namespace,
    *,
    init_actor_path: str = "",
    init_privq_path: str = "",
) -> tuple[V72ModelConfig, V72ModelConfig]:
    """Build Actor & PrivQCritic configs while honoring preset defaults for unset CLI flags."""
    privq_preset = str(args.privq_preset or args.preset)
    want_actor_qpub = float(args.actor_qpub_rank4_weight) > 0.0
    want_draw_cv37 = float(args.draw_cv37_weight) > 0.0
    eff_readout_mode, eff_readout_tile_slots = resolve_actor_readout_cfg(
        args, init_actor_path=init_actor_path
    )
    eff_critic_perm24 = resolve_privq_critic_perm24(args, init_privq_path=init_privq_path)
    eff_critic_assign4x4 = resolve_privq_critic_assign4x4(args, init_privq_path=init_privq_path)
    if eff_critic_perm24 and eff_critic_assign4x4:
        raise ValueError(
            "--critic-perm24 and --critic-assign4x4 are mutually exclusive "
            f"(resolved from CLI and --init-privq={init_privq_path!r})."
        )
    eff_retro_event_pool = resolve_retro_event_pool(
        args, init_actor_path=init_actor_path, init_privq_path=init_privq_path
    )
    eff_retro_event_residual = resolve_retro_event_residual(
        args, init_actor_path=init_actor_path, init_privq_path=init_privq_path
    )
    if eff_readout_mode == READOUT_MODE_PER_TILE and bool(args.cand_direct):
        raise ValueError("--cand-direct is incompatible with per_tile actor readout.")
    if eff_readout_mode == READOUT_MODE_PER_TILE and (
        bool(getattr(args, "scorer_pre_rmsnorm", False))
        or bool(getattr(args, "scorer_fp32_head", False))
    ):
        raise ValueError(
            "--scorer-pre-rmsnorm and --scorer-fp32-head are incompatible with "
            "per_tile actor readout."
        )
    if eff_readout_mode == READOUT_MODE_PER_TILE and float(args.cand_target_weight) > 0.0:
        raise ValueError("--cand-target-weight > 0 is incompatible with per_tile actor readout.")
    if eff_readout_mode == READOUT_MODE_PER_TILE and want_actor_qpub:
        raise ValueError(
            "--actor-qpub-rank4-weight > 0 is incompatible with per_tile actor readout."
        )
    wv_arg = None if args.wire_version is None else int(args.wire_version)
    s3_arg = None if args.s3_equiv is None else bool(args.s3_equiv)
    dgb_arg = None if args.directed_graph_bias is None else bool(args.directed_graph_bias)
    bm_arg = bool(args.enable_boardmix)
    cd_arg = (
        False
        if eff_readout_mode == READOUT_MODE_PER_TILE
        else (None if args.cand_direct is None else bool(args.cand_direct))
    )
    raw_pre_rms = getattr(args, "scorer_pre_rmsnorm", None)
    raw_fp32_h = getattr(args, "scorer_fp32_head", None)
    pre_rms_arg: bool | None = (
        False
        if eff_readout_mode == READOUT_MODE_PER_TILE
        else (None if raw_pre_rms is None else bool(raw_pre_rms))
    )
    fp32_h_arg: bool | None = (
        False
        if eff_readout_mode == READOUT_MODE_PER_TILE
        else (None if raw_fp32_h is None else bool(raw_fp32_h))
    )

    explicit: frozenset[str] = frozenset(getattr(args, "_explicit_arch_flags", ()))
    ckpt_str = str(init_actor_path or "").strip()
    if ckpt_str and Path(ckpt_str).is_file():
        actor_meta: dict[str, str] = {}
        key_set: set[str] = set()
        shapes: dict[str, tuple[int, ...]] = {}
        st_open_ok = False
        try:
            with st_safe_open(ckpt_str, framework="numpy") as fh:
                key_set = set(fh.keys())
                shapes = {k: tuple(int(d) for d in fh.get_slice(k).get_shape()) for k in key_set}
                raw_meta = fh.metadata()
                if raw_meta:
                    actor_meta = dict(raw_meta)
                st_open_ok = True
        except (OSError, ValueError, RuntimeError):
            actor_meta = {}
            key_set = set()
            shapes = {}

        preset_defaults = V72ModelConfig.from_preset(args.preset)
        has_real_weights = "stem.w" in key_set
        synced: list[str] = []

        if wv_arg is None and "wire_version" not in explicit:
            raw_wv = str(actor_meta.get("wire_version", "") or "").strip()
            meta_wv: int | None = None
            has_v73_scorer_keys = (
                ("scorer.w_cand_feat" in key_set)
                or ("scorer.w_hero_seat" in key_set)
                or ("scorer.chi_geom_emb" in key_set)
            )
            if has_real_weights and has_v73_scorer_keys:
                meta_wv = WIRE_VERSION_V73
            elif has_real_weights and ("stem.w_ext" in key_set):
                meta_wv = WIRE_VERSION_V73 if raw_wv == str(WIRE_VERSION_V73) else WIRE_VERSION_V8
            elif raw_wv.isdigit() and int(raw_wv) in (
                WIRE_VERSION_V72,
                WIRE_VERSION_V73,
                WIRE_VERSION_V8,
            ):
                meta_wv = int(raw_wv)
            if meta_wv is not None:
                wv_arg = meta_wv
                if meta_wv != int(preset_defaults.wire_version):
                    synced.append(f"wire_version={meta_wv}")

        if s3_arg is None and "s3_equiv" not in explicit:
            s3_key = (
                "enable_s3_equiv"
                if "enable_s3_equiv" in actor_meta
                else ("s3_equiv" if "s3_equiv" in actor_meta else "")
            )
            if s3_key:
                meta_s3 = _parse_meta_bool(actor_meta[s3_key])
                s3_arg = meta_s3
                if meta_s3 != bool(preset_defaults.enable_s3_equiv):
                    synced.append(f"enable_s3_equiv={meta_s3}")

        if dgb_arg is None and "directed_graph_bias" not in explicit:
            meta_dgb: bool | None = None
            if "directed_graph_bias" in actor_meta:
                meta_dgb = _parse_meta_bool(actor_meta["directed_graph_bias"])
            elif has_real_weights:
                bg_sh = shapes.get("layers.0.b_graph")
                if bg_sh is not None and len(bg_sh) >= 2:
                    meta_dgb = int(bg_sh[-1]) == GRAPH_EDGE_TYPES_DIRECTED
            if meta_dgb is not None:
                dgb_arg = meta_dgb
                if meta_dgb != bool(preset_defaults.directed_graph_bias):
                    synced.append(f"directed_graph_bias={meta_dgb}")

        if (not bm_arg) and "enable_boardmix" not in explicit:
            meta_bm: bool | None = None
            if "enable_boardmix" in actor_meta:
                meta_bm = _parse_meta_bool(actor_meta["enable_boardmix"])
            elif has_real_weights:
                meta_bm = "stem.bm_in" in key_set
            if meta_bm is True:
                bm_arg = True
                if not bool(preset_defaults.enable_boardmix):
                    synced.append("enable_boardmix=True")

        eff_wv_sync = wv_arg if wv_arg is not None else int(preset_defaults.wire_version)
        if (
            eff_readout_mode != READOUT_MODE_PER_TILE
            and eff_wv_sync == WIRE_VERSION_V73
            and cd_arg is None
            and "cand_direct" not in explicit
        ):
            cd_key = (
                "enable_cand_direct"
                if "enable_cand_direct" in actor_meta
                else ("cand_direct" if "cand_direct" in actor_meta else "")
            )
            meta_cd: bool | None = None
            if cd_key:
                meta_cd = _parse_meta_bool(actor_meta[cd_key])
            elif has_real_weights:
                meta_cd = "scorer.w_cand_direct" in key_set
            if meta_cd is not None:
                cd_arg = meta_cd
                if meta_cd != bool(preset_defaults.enable_cand_direct):
                    synced.append(f"enable_cand_direct={meta_cd}")

        if st_open_ok and eff_readout_mode != READOUT_MODE_PER_TILE:
            pr_key = (
                "enable_scorer_pre_rmsnorm"
                if "enable_scorer_pre_rmsnorm" in actor_meta
                else ("scorer_pre_rmsnorm" if "scorer_pre_rmsnorm" in actor_meta else "")
            )
            meta_pre_rms = _parse_meta_bool(actor_meta[pr_key]) if pr_key else False
            if pre_rms_arg is None and "scorer_pre_rmsnorm" not in explicit:
                pre_rms_arg = meta_pre_rms
                if meta_pre_rms != bool(preset_defaults.enable_scorer_pre_rmsnorm):
                    synced.append(f"enable_scorer_pre_rmsnorm={meta_pre_rms}")
            elif pre_rms_arg is not None and bool(pre_rms_arg) != meta_pre_rms:
                raise ValueError(
                    f"[INIT-ACTOR] Explicit --scorer-pre-rmsnorm={bool(pre_rms_arg)} conflicts "
                    f"with checkpoint metadata enable_scorer_pre_rmsnorm={meta_pre_rms} in "
                    f"{ckpt_str}; refusing to silently mismatch EditScorer Pre-RMSNorm."
                )

            meta_fp32_h = (
                _parse_meta_bool(actor_meta["scorer_fp32_head"])
                if "scorer_fp32_head" in actor_meta
                else False
            )
            if fp32_h_arg is None and "scorer_fp32_head" not in explicit:
                fp32_h_arg = meta_fp32_h
                if meta_fp32_h != bool(preset_defaults.scorer_fp32_head):
                    synced.append(f"scorer_fp32_head={meta_fp32_h}")
            elif fp32_h_arg is not None and bool(fp32_h_arg) != meta_fp32_h:
                raise ValueError(
                    f"[INIT-ACTOR] Explicit --scorer-fp32-head={bool(fp32_h_arg)} conflicts "
                    f"with checkpoint metadata scorer_fp32_head={meta_fp32_h} in {ckpt_str}; "
                    "refusing to silently mismatch EditScorer FP32-head / centering numerics."
                )

        if synced:
            print(
                f"[INIT-ACTOR] Auto-synced {', '.join(synced)} from checkpoint "
                f"metadata ({ckpt_str})",
                flush=True,
            )

    actor_base = V72ModelConfig.from_preset(
        args.preset,
        is_priv_qcritic=False,
        wire_version=wv_arg,
        enable_s3_equiv=s3_arg,
        directed_graph_bias=dgb_arg,
        enable_boardmix=bm_arg,
        enable_cand_direct=cd_arg,
        enable_actor_q_pub_rank4=want_actor_qpub,
        retro_event_pool=eff_retro_event_pool,
        retro_event_residual=eff_retro_event_residual,
        readout_mode=eff_readout_mode,
        readout_tile_slots=eff_readout_tile_slots,
        enable_scorer_pre_rmsnorm=pre_rms_arg,
        scorer_fp32_head=fp32_h_arg,
    )
    eff_cd = bool(
        actor_base.enable_cand_direct
        and actor_base.has_cand_feat
        and (eff_readout_mode != READOUT_MODE_PER_TILE)
    )
    actor_cfg = (
        dataclasses.replace(actor_base, enable_cand_direct=eff_cd)
        if actor_base.enable_cand_direct != eff_cd
        else actor_base
    )
    privq_cfg = V72ModelConfig.from_preset(
        privq_preset,
        is_priv_qcritic=True,
        enable_qboost_4seat=bool(args.qboost_4seat),
        wire_version=actor_cfg.wire_version,
        enable_s3_equiv=actor_cfg.enable_s3_equiv,
        directed_graph_bias=actor_cfg.directed_graph_bias,
        enable_boardmix=actor_cfg.enable_boardmix,
        enable_cand_direct=False,
        enable_scorer_pre_rmsnorm=False,
        scorer_fp32_head=False,
        enable_draw_cv37_head=want_draw_cv37,
        critic_perm24=eff_critic_perm24,
        critic_assign4x4=eff_critic_assign4x4,
        retro_event_pool=eff_retro_event_pool,
        retro_event_residual=eff_retro_event_residual,
    )
    if args.no_event_gru:
        actor_cfg = dataclasses.replace(actor_cfg, enable_event_gru=False)
        privq_cfg = dataclasses.replace(privq_cfg, enable_event_gru=False)
    return actor_cfg, privq_cfg
