"""Checkpoint config inference and architecture-flag resolution helpers for v7.2 RL training."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
from safetensors import SafetensorError
from safetensors import safe_open as st_safe_open

from hydra3_tpu.config import (
    READOUT_MODE_EDIT,
    READOUT_MODE_PER_TILE,
    V72ModelConfig,
    infer_model_cfg_from_ckpt,
)
from hydra3_tpu.safetensors_io import load_safetensors_metadata


def _read_ckpt_scorer_flags(meta: Mapping[str, Any]) -> tuple[bool, bool]:
    """Read `(enable_scorer_pre_rmsnorm, scorer_fp32_head)` from safetensors metadata."""
    if "enable_scorer_pre_rmsnorm" in meta:
        pre_rms = _parse_meta_bool(meta["enable_scorer_pre_rmsnorm"])
    elif "scorer_pre_rmsnorm" in meta:
        pre_rms = _parse_meta_bool(meta["scorer_pre_rmsnorm"])
    else:
        pre_rms = False
    fp32_head = _parse_meta_bool(meta["scorer_fp32_head"]) if "scorer_fp32_head" in meta else False
    return pre_rms, fp32_head


def _validate_actor_scorer_compat(
    ckpt_path: str | Path,
    actor_cfg: V72ModelConfig,
    *,
    label: str,
) -> None:
    """Fail closed if a secondary actor checkpoint mismatches `actor_cfg` scorer flags.

    `enable_scorer_pre_rmsnorm` and `scorer_fp32_head` are parameter-free (identical tensor
    keys/shapes), so `load_safetensors_params(..., strict=True)` cannot detect mismatches alone.
    Legacy checkpoints lacking both metadata keys resolve cleanly to `(False, False)`.
    """
    ckpt_str = str(ckpt_path or "").strip()
    if not ckpt_str or not Path(ckpt_str).is_file():
        return
    meta = load_safetensors_metadata(ckpt_str)
    ckpt_pre_rms, ckpt_fp32_head = _read_ckpt_scorer_flags(meta)
    act_pre_rms = bool(actor_cfg.enable_scorer_pre_rmsnorm)
    act_fp32_head = bool(actor_cfg.scorer_fp32_head)
    mismatches: list[str] = []
    if ckpt_pre_rms != act_pre_rms:
        mismatches.append(f"enable_scorer_pre_rmsnorm: ckpt={ckpt_pre_rms} != actor={act_pre_rms}")
    if ckpt_fp32_head != act_fp32_head:
        mismatches.append(f"scorer_fp32_head: ckpt={ckpt_fp32_head} != actor={act_fp32_head}")
    if mismatches:
        raise ValueError(
            f"[{label}] Secondary actor checkpoint {ckpt_str!r} mismatches active actor_cfg "
            f"EditScorer flags ({', '.join(mismatches)}); refusing to silently load "
            "parameter-free mismatched EditScorer weights."
        )


def _resolve_new_stage_kl_ref_path(
    *,
    init_kl_ref_path: str,
    explicit_kl_ref_ckpt: str,
    kl_ref_frozen_bc: bool,
    init_actor_path: str,
    actor_cfg: V72ModelConfig | None = None,
) -> tuple[str, str]:
    """Resolve `init_kl_ref_path` on a cross-dir `--new-stage` reset.

    Returns ``(resolved_path, reason)``. When ``kl_ref_frozen_bc=True`` and
    ``--kl-ref-ckpt`` is empty, only reuses a carried-over ``actor.kl_ref.safetensors``
    whose metadata declares ``ema_kind == "kl_ref_frozen_bc"`` and matches target
    EditScorer flags (`actor_cfg` if given, else `init_actor_path` metadata); otherwise
    falls back cleanly to ``init_actor_path`` so an old NashPG/R-NaD or scorer-mismatched
    reference cannot silently corrupt a new Frozen-BC stage.
    """
    if not kl_ref_frozen_bc:
        return "", "cleared_non_frozen"
    explicit = str(explicit_kl_ref_ckpt).strip()
    if explicit:
        return explicit, "explicit_kl_ref_ckpt"
    init_actor_str = str(init_actor_path).strip()
    cand = str(init_kl_ref_path).strip()
    if cand and Path(cand).is_file():
        try:
            meta = load_safetensors_metadata(cand)
        except (OSError, ValueError, RuntimeError, SafetensorError):
            meta = {}
        ema_kind = str(meta.get("ema_kind", "") or "").strip()
        if ema_kind == "kl_ref_frozen_bc":
            cand_flags = _read_ckpt_scorer_flags(meta)
            target_flags: tuple[bool, bool] | None = None
            if actor_cfg is not None:
                target_flags = (
                    bool(actor_cfg.enable_scorer_pre_rmsnorm),
                    bool(actor_cfg.scorer_fp32_head),
                )
            elif init_actor_str and Path(init_actor_str).is_file():
                try:
                    init_meta = load_safetensors_metadata(init_actor_str)
                except (OSError, ValueError, RuntimeError, SafetensorError):
                    init_meta = {}
                target_flags = _read_ckpt_scorer_flags(init_meta)
            if target_flags is not None and cand_flags != target_flags:
                return (
                    init_actor_str,
                    f"rejected_scorer_mismatch:kl_ref={cand_flags}!=target={target_flags}",
                )
            return cand, "reused_frozen_bc_kl_ref"
        return init_actor_str, f"rejected_stale_ema_kind:{ema_kind or 'missing'}"
    return init_actor_str, "fallback_init_actor"


_PRESET_CHOICES: tuple[str, ...] = (
    "14m",
    "14m_rec",
    "18m",
    "21m",
    "27m",
    "54m",
    "fast12m",
    "5m",
    "5m_clean",
    "5m_rec",
    "5m_loop222",
    "w384_loop220",
    "5m_d8",
    "6m",
    "4m",
    "4m_nogru",
)


def _parse_meta_bool(raw: Any) -> bool:
    """Parse a boolean flag stored in safetensors metadata or JSON (`'1'`/`'true'`/`'yes'`)."""
    if isinstance(raw, str):
        return raw.strip().lower() in ("1", "true", "yes")
    return bool(raw)


def _infer_ckpt_model_cfg(
    ckpt_path: str | Path,
    *,
    preset: str = "auto",
    is_priv_qcritic: bool = False,
) -> V72ModelConfig:
    """Infer full `V72ModelConfig` (preset, wire, S3, directed_graph_bias, readout, etc.) from safetensors."""
    with st_safe_open(str(ckpt_path), framework="numpy") as fh:
        keys = list(fh.keys())
        shapes = {k: tuple(int(d) for d in fh.get_slice(k).get_shape()) for k in keys}
        raw_meta = fh.metadata()
        metadata = dict(raw_meta) if raw_meta else {}
    if "enable_s3_equiv" not in metadata and "s3_equiv" in metadata:
        metadata["enable_s3_equiv"] = metadata["s3_equiv"]
    if "enable_scorer_pre_rmsnorm" not in metadata and "scorer_pre_rmsnorm" in metadata:
        metadata["enable_scorer_pre_rmsnorm"] = metadata["scorer_pre_rmsnorm"]
    return infer_model_cfg_from_ckpt(
        keys,
        shapes,
        preset=preset,
        is_priv_qcritic=is_priv_qcritic,
        metadata=metadata,
    )


def _validate_league_anchor_cfg_compat(
    anc_path: str | Path,
    actor_cfg: V72ModelConfig,
    *,
    label: str = "--league-ckpt anchor",
) -> None:
    """Fail closed if a `--league-ckpt` / `--league-ckpts` or resumed snapshot mismatches `actor_cfg`.

    League rollouts execute frozen anchors under the live actor's `actor_cfg`, so any
    architecture, readout, wire, or Event-GRU pooling mismatch would either crash or silently
    run wrong math; cross-architecture opponents must use `--eval-ref-ckpt` instead.
    """
    anc_str = str(anc_path)
    try:
        anc_cfg = _infer_ckpt_model_cfg(anc_str, preset="auto", is_priv_qcritic=False)
    except ValueError as exc:
        raise ValueError(
            f"[LEAGUE] Failed to infer compatible model config for {label}={anc_str!r} "
            f"(actor preset={actor_cfg.preset!r}): {exc}. League rollouts execute anchors under "
            "actor_cfg, so cross-arch anchors cannot be loaded into --league-ckpt / "
            "--league-ckpts; use --eval-ref-ckpt for cross-arch H2H evaluation."
        ) from exc

    raw_meta = load_safetensors_metadata(anc_str)
    meta_max_ev_raw = str(raw_meta.get("max_events", "") or "").strip()
    anc_max_events = int(meta_max_ev_raw) if meta_max_ev_raw.isdigit() else int(anc_cfg.max_events)

    checks: list[tuple[str, Any, Any]] = [
        ("width", int(anc_cfg.width), int(actor_cfg.width)),
        ("depth", int(anc_cfg.depth), int(actor_cfg.depth)),
        ("heads", int(anc_cfg.heads), int(actor_cfg.heads)),
        ("ff_dim", int(anc_cfg.ff_dim), int(actor_cfg.ff_dim)),
        ("enable_event_gru", bool(anc_cfg.enable_event_gru), bool(actor_cfg.enable_event_gru)),
        ("enable_attn_res", bool(anc_cfg.enable_attn_res), bool(actor_cfg.enable_attn_res)),
        ("enable_graph_bias", bool(anc_cfg.enable_graph_bias), bool(actor_cfg.enable_graph_bias)),
        ("rec_core_start", int(anc_cfg.rec_core_start), int(actor_cfg.rec_core_start)),
        ("rec_core_len", int(anc_cfg.rec_core_len), int(actor_cfg.rec_core_len)),
        ("rec_loops", int(anc_cfg.rec_loops), int(actor_cfg.rec_loops)),
        ("untie_loop_norms", bool(anc_cfg.untie_loop_norms), bool(actor_cfg.untie_loop_norms)),
        (
            "attnres_max_sources",
            int(anc_cfg.attnres_max_sources),
            int(actor_cfg.attnres_max_sources),
        ),
        (
            "pin_prelude_attnres",
            bool(anc_cfg.pin_prelude_attnres),
            bool(actor_cfg.pin_prelude_attnres),
        ),
        ("wire_version", int(anc_cfg.wire_version), int(actor_cfg.wire_version)),
        ("max_events", int(anc_max_events), int(actor_cfg.max_events)),
        ("enable_s3_equiv", bool(anc_cfg.enable_s3_equiv), bool(actor_cfg.enable_s3_equiv)),
        (
            "directed_graph_bias",
            bool(anc_cfg.directed_graph_bias),
            bool(actor_cfg.directed_graph_bias),
        ),
        ("enable_boardmix", bool(anc_cfg.enable_boardmix), bool(actor_cfg.enable_boardmix)),
        (
            "enable_cand_direct",
            bool(anc_cfg.enable_cand_direct),
            bool(actor_cfg.enable_cand_direct),
        ),
        (
            "enable_scorer_pre_rmsnorm",
            bool(anc_cfg.enable_scorer_pre_rmsnorm),
            bool(actor_cfg.enable_scorer_pre_rmsnorm),
        ),
        (
            "scorer_fp32_head",
            bool(anc_cfg.scorer_fp32_head),
            bool(actor_cfg.scorer_fp32_head),
        ),
        (
            "retro_event_pool",
            bool(anc_cfg.retro_event_pool) and (not bool(anc_cfg.retro_event_residual)),
            bool(actor_cfg.retro_event_pool) and (not bool(actor_cfg.retro_event_residual)),
        ),
        ("readout_mode", str(anc_cfg.readout_mode), str(actor_cfg.readout_mode)),
    ]
    if (bool(anc_cfg.retro_event_residual) != bool(actor_cfg.retro_event_residual)) and (
        bool(anc_cfg.retro_event_residual) or bool(anc_cfg.retro_event_pool)
    ):
        checks.append(
            (
                "retro_event_residual",
                bool(anc_cfg.retro_event_residual),
                bool(actor_cfg.retro_event_residual),
            )
        )
    if READOUT_MODE_PER_TILE in (anc_cfg.readout_mode, actor_cfg.readout_mode):
        checks.append(
            (
                "readout_tile_slots",
                int(anc_cfg.readout_tile_slots),
                int(actor_cfg.readout_tile_slots),
            )
        )

    mismatches = [
        f"{name}: anchor={anc_val!r} != actor={act_val!r}"
        for name, anc_val, act_val in checks
        if anc_val != act_val
    ]
    if abs(float(anc_cfg.logit_softcap) - float(actor_cfg.logit_softcap)) > 1.0e-6:
        mismatches.append(
            f"logit_softcap: anchor={anc_cfg.logit_softcap!r} != actor={actor_cfg.logit_softcap!r}"
        )
    if mismatches:
        raise ValueError(
            f"[LEAGUE] Incompatible {label} {anc_str!r} "
            f"(anchor preset={anc_cfg.preset!r} vs actor preset={actor_cfg.preset!r}); "
            f"mismatched fields: {', '.join(mismatches)}. "
            "League rollouts execute anchors under actor_cfg, so cross-arch anchors cannot be "
            "loaded into --league-ckpt / --league-ckpts; use --eval-ref-ckpt for cross-arch H2H."
        )


def resolve_privq_critic_perm24(
    args: argparse.Namespace,
    *,
    init_privq_path: str = "",
) -> bool:
    """Resolve effective PrivQ `critic_perm24` from CLI `--critic-perm24` and `--init-privq`."""
    want_perm24 = bool(getattr(args, "critic_perm24", False))
    ckpt_str = str(init_privq_path or "").strip()
    if not ckpt_str or not Path(ckpt_str).is_file():
        return want_perm24
    try:
        ckpt_cfg = _infer_ckpt_model_cfg(ckpt_str, preset="auto", is_priv_qcritic=True)
    except ValueError:
        preset_fb = str(getattr(args, "privq_preset", "") or getattr(args, "preset", "")).strip()
        if preset_fb:
            ckpt_cfg = _infer_ckpt_model_cfg(ckpt_str, preset=preset_fb, is_priv_qcritic=True)
        else:
            raise
    if ckpt_cfg.critic_perm24 and (not want_perm24):
        args.critic_perm24 = True
        print(
            f"[INIT-PRIVQ] Auto-enabled --critic-perm24=True from checkpoint "
            f"keys/metadata ({ckpt_str})",
            flush=True,
        )
        return True
    return want_perm24


CRITIC_ASSIGN4X4_WARMSTART_SCALE: float = 0.65


def resolve_privq_critic_assign4x4(
    args: argparse.Namespace,
    *,
    init_privq_path: str = "",
) -> bool:
    """Resolve effective PrivQ `critic_assign4x4` from CLI `--critic-assign4x4` and `--init-privq`."""
    want_assign4x4 = bool(getattr(args, "critic_assign4x4", False))
    ckpt_str = str(init_privq_path or "").strip()
    if not ckpt_str or not Path(ckpt_str).is_file():
        return want_assign4x4
    try:
        ckpt_cfg = _infer_ckpt_model_cfg(ckpt_str, preset="auto", is_priv_qcritic=True)
    except ValueError:
        preset_fb = str(getattr(args, "privq_preset", "") or getattr(args, "preset", "")).strip()
        if preset_fb:
            ckpt_cfg = _infer_ckpt_model_cfg(ckpt_str, preset=preset_fb, is_priv_qcritic=True)
        else:
            raise
    if ckpt_cfg.critic_assign4x4 and (not want_assign4x4):
        args.critic_assign4x4 = True
        print(
            f"[INIT-PRIVQ] Auto-enabled --critic-assign4x4=True from checkpoint "
            f"metadata ({ckpt_str})",
            flush=True,
        )
        return True
    return want_assign4x4


def maybe_rescale_privq_assign4x4_warmstart(
    privq_params: dict[str, jax.Array],
    privq_cfg: V72ModelConfig,
    *,
    source_ckpt_path: str = "",
    source_metadata: Mapping[str, Any] | None = None,
    is_resume: bool = False,
    scale: float = CRITIC_ASSIGN4X4_WARMSTART_SCALE,
    label: str = "INIT-PRIVQ",
) -> tuple[dict[str, jax.Array], bool]:
    """Apply one-time 0.65x warm-start rescale to `critic.{w,b}_rank4` on non-assign4x4 ckpt load.

    Reduces initial permanent-family logit overshoot when warm-starting `--critic-assign4x4` from a
    standard independent-rank4 PrivQ checkpoint. Strictly a no-op on resume, from-scratch init,
    when `critic_assign4x4` is disabled, or when the source checkpoint already has
    `critic_assign4x4="true"` metadata.
    """
    if (not privq_cfg.uses_critic_assign4x4) or is_resume:
        return privq_params, False
    ckpt_str = str(source_ckpt_path or "").strip()
    if source_metadata is None:
        if not ckpt_str or not Path(ckpt_str).is_file():
            return privq_params, False
        meta: Mapping[str, Any] = load_safetensors_metadata(ckpt_str)
    else:
        meta = source_metadata
    if _parse_meta_bool(meta.get("critic_assign4x4", False)):
        return privq_params, False
    if ("critic.w_rank4" not in privq_params) or ("critic.b_rank4" not in privq_params):
        return privq_params, False
    out = dict(privq_params)
    s_f = jnp.float32(scale)
    out["critic.w_rank4"] = (out["critic.w_rank4"].astype(jnp.float32) * s_f).astype(
        out["critic.w_rank4"].dtype
    )
    out["critic.b_rank4"] = (out["critic.b_rank4"].astype(jnp.float32) * s_f).astype(
        out["critic.b_rank4"].dtype
    )
    print(
        f"[{label}] Applied one-time {float(scale):.2f}x critic_assign4x4 warm-start rescale "
        f"to critic.w_rank4 & critic.b_rank4 (source={ckpt_str or '<metadata>'})",
        flush=True,
    )
    return out, True


def resolve_retro_event_pool(
    args: argparse.Namespace,
    *,
    init_actor_path: str = "",
    init_privq_path: str = "",
) -> bool:
    """Resolve effective `retro_event_pool` from CLI `--retro-event-pool` and init checkpoints."""
    want_retro = bool(getattr(args, "retro_event_pool", False))
    if want_retro:
        return True
    for label, ckpt_raw, is_pq in (
        ("INIT-ACTOR", init_actor_path, False),
        ("INIT-PRIVQ", init_privq_path, True),
    ):
        ckpt_str = str(ckpt_raw or "").strip()
        if not ckpt_str or not Path(ckpt_str).is_file():
            continue
        try:
            ckpt_cfg = _infer_ckpt_model_cfg(ckpt_str, preset="auto", is_priv_qcritic=is_pq)
        except ValueError:
            preset_fb = (
                str(getattr(args, "privq_preset", "") or getattr(args, "preset", "")).strip()
                if is_pq
                else str(getattr(args, "preset", "") or "").strip()
            )
            if preset_fb:
                ckpt_cfg = _infer_ckpt_model_cfg(ckpt_str, preset=preset_fb, is_priv_qcritic=is_pq)
            else:
                raise
        if ckpt_cfg.retro_event_pool:
            args.retro_event_pool = True
            print(
                f"[{label}] Auto-enabled --retro-event-pool=True from checkpoint "
                f"metadata ({ckpt_str})",
                flush=True,
            )
            return True
    return False


def resolve_retro_event_residual(
    args: argparse.Namespace,
    *,
    init_actor_path: str = "",
    init_privq_path: str = "",
) -> bool:
    """Resolve effective `retro_event_residual` from CLI `--retro-event-residual` and init ckpts."""
    want_retro_res = bool(getattr(args, "retro_event_residual", False))
    if want_retro_res:
        return True
    for label, ckpt_raw, is_pq in (
        ("INIT-ACTOR", init_actor_path, False),
        ("INIT-PRIVQ", init_privq_path, True),
    ):
        ckpt_str = str(ckpt_raw or "").strip()
        if not ckpt_str or not Path(ckpt_str).is_file():
            continue
        try:
            ckpt_cfg = _infer_ckpt_model_cfg(ckpt_str, preset="auto", is_priv_qcritic=is_pq)
        except ValueError:
            preset_fb = (
                str(getattr(args, "privq_preset", "") or getattr(args, "preset", "")).strip()
                if is_pq
                else str(getattr(args, "preset", "") or "").strip()
            )
            if preset_fb:
                ckpt_cfg = _infer_ckpt_model_cfg(ckpt_str, preset=preset_fb, is_priv_qcritic=is_pq)
            else:
                raise
        if ckpt_cfg.retro_event_residual:
            args.retro_event_residual = True
            print(
                f"[{label}] Auto-enabled --retro-event-residual=True from checkpoint "
                f"keys/metadata ({ckpt_str})",
                flush=True,
            )
            return True
    return False


def resolve_actor_readout_cfg(
    args: argparse.Namespace,
    *,
    init_actor_path: str = "",
) -> tuple[str, int]:
    """Resolve effective Actor `(readout_mode, readout_tile_slots)` from CLI and `--init-actor`."""
    explicit: frozenset[str] = frozenset(getattr(args, "_explicit_arch_flags", ()))
    req_mode = str(getattr(args, "readout_mode", "auto") or "auto").strip().lower()
    req_slots = int(getattr(args, "readout_tile_slots", 20))
    if req_mode not in ("auto", READOUT_MODE_EDIT, READOUT_MODE_PER_TILE):
        raise ValueError(
            f"Unsupported --readout-mode={req_mode!r}; expected 'auto', "
            f"{READOUT_MODE_EDIT!r}, or {READOUT_MODE_PER_TILE!r}"
        )
    if req_slots not in (16, 20):
        raise ValueError(f"Unsupported --readout-tile-slots={req_slots!r}; expected 16 or 20")

    ckpt_str = str(init_actor_path or "").strip()
    ckpt_cfg: V72ModelConfig | None = None
    if ckpt_str and Path(ckpt_str).is_file():
        try:
            ckpt_cfg = _infer_ckpt_model_cfg(ckpt_str, preset="auto")
        except ValueError:
            preset_fb = str(getattr(args, "preset", "") or "").strip()
            if preset_fb:
                ckpt_cfg = _infer_ckpt_model_cfg(ckpt_str, preset=preset_fb)
            else:
                raise

    if req_mode == "auto":
        if ckpt_cfg is not None and ckpt_cfg.uses_per_tile_readout:
            ckpt_slots = int(ckpt_cfg.readout_tile_slots)
            if "readout_tile_slots" in explicit and req_slots != ckpt_slots:
                raise ValueError(
                    f"Explicit --readout-tile-slots={req_slots} conflicts with checkpoint "
                    f"readout_tile_slots={ckpt_slots} in {ckpt_str}"
                )
            eff_mode, eff_slots = READOUT_MODE_PER_TILE, ckpt_slots
        else:
            eff_mode, eff_slots = READOUT_MODE_EDIT, req_slots
    elif req_mode == READOUT_MODE_PER_TILE:
        if ckpt_cfg is not None and ckpt_cfg.uses_per_tile_readout:
            ckpt_slots = int(ckpt_cfg.readout_tile_slots)
            if "readout_tile_slots" in explicit and req_slots != ckpt_slots:
                raise ValueError(
                    f"Explicit --readout-tile-slots={req_slots} conflicts with checkpoint "
                    f"readout_tile_slots={ckpt_slots} in {ckpt_str}"
                )
            eff_mode, eff_slots = READOUT_MODE_PER_TILE, ckpt_slots
        else:
            eff_mode, eff_slots = READOUT_MODE_PER_TILE, req_slots
    else:
        eff_mode, eff_slots = READOUT_MODE_EDIT, req_slots

    if eff_mode == READOUT_MODE_PER_TILE:
        if float(getattr(args, "cand_target_weight", 0.0)) > 0.0:
            raise ValueError(
                "--cand-target-weight > 0 is incompatible with per_tile actor readout."
            )
        if float(getattr(args, "actor_qpub_rank4_weight", 0.0)) > 0.0:
            raise ValueError(
                "--actor-qpub-rank4-weight > 0 is incompatible with per_tile actor readout."
            )
        if bool(getattr(args, "scorer_pre_rmsnorm", False)) or bool(
            getattr(args, "scorer_fp32_head", False)
        ):
            raise ValueError(
                "--scorer-pre-rmsnorm and --scorer-fp32-head are incompatible with "
                "per_tile actor readout."
            )
    return eff_mode, eff_slots
