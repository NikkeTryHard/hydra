"""Resume architecture flag reconciliation helpers for v7.2 RL training."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from safetensors import SafetensorError

from hydra3_tpu.cli.train_rl.ckpt_resume import _parse_meta_bool
from hydra3_tpu.config import READOUT_MODE_EDIT, READOUT_MODE_PER_TILE
from hydra3_tpu.safetensors_io import load_safetensors_metadata


def _cli_flag_explicit(argv: Sequence[str], *flags: str) -> bool:
    """Return True if any CLI option in `flags` was explicitly passed (exact or `--flag=val`)."""
    for tok in argv:
        if tok == "--":
            break
        for fl in flags:
            if tok == fl or tok.startswith(f"{fl}="):
                return True
    return False


def _reconcile_resume_arch_flags(
    args: argparse.Namespace,
    ts_d: dict[str, Any],
    meta_d: dict[str, Any],
    *,
    resume_dir: str | Path,
    allow_critic_assign4x4_transition: bool = False,
    privq_ckpt_path: str | Path | None = None,
    actor_ckpt_path: str | Path | None = None,
) -> None:
    """Restore saved arch flags on `--resume-dir` or fail closed on explicit CLI conflict (P1-4)."""
    explicit: frozenset[str] = frozenset(getattr(args, "_explicit_arch_flags", ()))

    def _saved(key: str) -> tuple[bool, Any]:
        if key in ts_d and ts_d[key] is not None:
            return True, ts_d[key]
        if key in meta_d and meta_d[key] is not None:
            return True, meta_d[key]
        return False, None

    restored: list[str] = []

    has_arch, saved_arch_raw = _saved("arch")
    if has_arch:
        saved_arch = str(saved_arch_raw).strip()
        if saved_arch:
            if "preset" in explicit and str(args.preset) != saved_arch:
                raise ValueError(
                    f"[RESUME] Explicit --preset={args.preset!r} conflicts with checkpoint "
                    f"arch={saved_arch!r} in {resume_dir}"
                )
            if "preset" not in explicit and str(args.preset) != saved_arch:
                args.preset = saved_arch
                restored.append(f"preset={saved_arch}")

    has_privq, saved_privq_raw = _saved("privq_arch")
    if has_privq:
        saved_privq = str(saved_privq_raw).strip()
        if saved_privq:
            eff_privq = str(args.privq_preset).strip() or str(args.preset)
            if "privq_preset" in explicit and eff_privq != saved_privq:
                raise ValueError(
                    f"[RESUME] Explicit --privq-preset={args.privq_preset!r} conflicts with "
                    f"checkpoint privq_arch={saved_privq!r} in {resume_dir}"
                )
            if "privq_preset" not in explicit:
                target_privq_arg = "" if saved_privq == str(args.preset) else saved_privq
                if str(args.privq_preset) != target_privq_arg:
                    args.privq_preset = target_privq_arg
                    restored.append(f"privq_preset={saved_privq}")

    has_wv, saved_wv_raw = _saved("wire_version")
    if has_wv:
        saved_wv = int(saved_wv_raw)
        cur_wv = None if args.wire_version is None else int(args.wire_version)
        if "wire_version" in explicit and cur_wv != saved_wv:
            raise ValueError(
                f"[RESUME] Explicit --wire-version={args.wire_version} conflicts with checkpoint "
                f"wire_version={saved_wv} in {resume_dir}"
            )
        if "wire_version" not in explicit and cur_wv != saved_wv:
            args.wire_version = saved_wv
            restored.append(f"wire_version={saved_wv}")

    bool_specs: tuple[tuple[str, str, str], ...] = (
        ("no_event_gru", "no_event_gru", "--no-event-gru"),
        ("s3_equiv", "s3_equiv", "--s3-equiv"),
        ("directed_graph_bias", "directed_graph_bias", "--directed-graph-bias"),
        ("enable_boardmix", "enable_boardmix", "--enable-boardmix"),
        ("cand_direct", "cand_direct", "--cand-direct"),
        ("critic_perm24", "critic_perm24", "--critic-perm24"),
        ("retro_event_pool", "retro_event_pool", "--retro-event-pool"),
        ("retro_event_residual", "retro_event_residual", "--retro-event-residual"),
        ("privq_factorization_a", "privq_factorization_a", "--privq-factorization-a"),
    )
    for saved_key, attr_name, cli_flag in bool_specs:
        has_flag, saved_raw = _saved(saved_key)
        if not has_flag:
            continue
        saved_val = _parse_meta_bool(saved_raw)
        cur_raw = getattr(args, attr_name, None)
        cur_val = None if cur_raw is None else bool(cur_raw)
        if attr_name in explicit and cur_val != saved_val:
            raise ValueError(
                f"[RESUME] Explicit {cli_flag}={cur_val} conflicts with checkpoint "
                f"{saved_key}={saved_val} in {resume_dir}"
            )
        if attr_name not in explicit and cur_val != saved_val:
            setattr(args, attr_name, saved_val)
            restored.append(f"{attr_name}={saved_val}")

    actor_meta_cache: dict[str, str] | None = None

    def _resume_actor_meta() -> dict[str, str]:
        nonlocal actor_meta_cache
        if actor_meta_cache is not None:
            return actor_meta_cache
        if actor_ckpt_path is not None and str(actor_ckpt_path).strip():
            candidates: tuple[Path, ...] = (Path(actor_ckpt_path),)
        else:
            r_dir_p = Path(resume_dir)
            candidates = (
                r_dir_p / "resume_bundle" / "actor.latest.safetensors",
                r_dir_p / "resume_bundle.prev" / "actor.latest.safetensors",
                r_dir_p / "actor.latest.safetensors",
            )
        for cand in candidates:
            if not cand.is_file():
                continue
            try:
                actor_meta_cache = load_safetensors_metadata(cand)
                return actor_meta_cache
            except (OSError, ValueError, RuntimeError, SafetensorError):
                continue
        actor_meta_cache = {}
        return actor_meta_cache

    has_init_actor_override = bool(str(getattr(args, "init_actor", "") or "").strip())
    for attr_name, saved_keys, st_key, cli_flag in (
        (
            "scorer_pre_rmsnorm",
            ("scorer_pre_rmsnorm", "enable_scorer_pre_rmsnorm"),
            "enable_scorer_pre_rmsnorm",
            "--scorer-pre-rmsnorm",
        ),
        ("scorer_fp32_head", ("scorer_fp32_head",), "scorer_fp32_head", "--scorer-fp32-head"),
    ):
        if allow_critic_assign4x4_transition and has_init_actor_override:
            # Explicit --init-actor replaces actor/EMA/opt on cross-dir --new-stage;
            # let resolve_rl_model_configs(..., init_actor_path=args.init_actor) be
            # the single fail-closed authority against the effective actor checkpoint.
            continue
        has_saved_key = False
        saved_raw: Any = None
        for sk in saved_keys:
            has_k, raw_v = _saved(sk)
            if has_k:
                has_saved_key = True
                saved_raw = raw_v
                break
        if has_saved_key:
            saved_val = _parse_meta_bool(saved_raw)
        else:
            st_meta = _resume_actor_meta()
            if st_key in st_meta:
                saved_val = _parse_meta_bool(st_meta[st_key])
            elif attr_name in st_meta:
                saved_val = _parse_meta_bool(st_meta[attr_name])
            else:
                saved_val = False
        cur_raw = getattr(args, attr_name, None)
        cur_val = None if cur_raw is None else bool(cur_raw)
        is_explicit = attr_name in explicit
        if is_explicit and cur_val != saved_val:
            raise ValueError(
                f"[RESUME] Explicit {cli_flag}={cur_val} conflicts with checkpoint "
                f"{attr_name}={saved_val} in {resume_dir}"
            )
        if (not is_explicit) and cur_val != saved_val:
            setattr(args, attr_name, saved_val)
            if has_saved_key or saved_val:
                restored.append(f"{attr_name}={saved_val}")

    has_assign4x4, saved_assign4x4_raw = _saved("critic_assign4x4")
    if has_assign4x4:
        saved_assign4x4 = _parse_meta_bool(saved_assign4x4_raw)
    else:
        ckpt_cand: Path | None = None
        if privq_ckpt_path is not None and str(privq_ckpt_path).strip():
            cand = Path(privq_ckpt_path)
            if cand.is_file():
                ckpt_cand = cand
        else:
            r_dir_p = Path(resume_dir)
            for rel in (
                Path("resume_bundle") / "privq.latest.safetensors",
                Path("resume_bundle.prev") / "privq.latest.safetensors",
                Path("privq.latest.safetensors"),
            ):
                cand = r_dir_p / rel
                if cand.is_file():
                    ckpt_cand = cand
                    break
        if ckpt_cand is not None:
            saved_assign4x4 = _parse_meta_bool(
                load_safetensors_metadata(ckpt_cand).get("critic_assign4x4", False)
            )
        else:
            saved_assign4x4 = False

    cur_assign4x4 = bool(getattr(args, "critic_assign4x4", False))
    explicit_assign4x4 = "critic_assign4x4" in explicit
    has_init_privq_override = bool(str(getattr(args, "init_privq", "") or "").strip())
    if allow_critic_assign4x4_transition:
        if explicit_assign4x4:
            if cur_assign4x4 != saved_assign4x4:
                print(
                    f"[RESUME] Allowing --new-stage transition critic_assign4x4: "
                    f"{saved_assign4x4} -> {cur_assign4x4} from {resume_dir}",
                    flush=True,
                )
        elif has_init_privq_override:
            # Explicit --init-privq overrides the bundle's PrivQ weights on --new-stage;
            # let resolve_privq_critic_assign4x4() inspect the effective init_privq_path.
            pass
        elif cur_assign4x4 != saved_assign4x4:
            args.critic_assign4x4 = saved_assign4x4
            restored.append(f"critic_assign4x4={saved_assign4x4}")
    else:
        if explicit_assign4x4 and cur_assign4x4 != saved_assign4x4:
            raise ValueError(
                f"[RESUME] Explicit --critic-assign4x4={cur_assign4x4} conflicts with checkpoint "
                f"critic_assign4x4={saved_assign4x4} in {resume_dir}"
            )
        if (not explicit_assign4x4) and cur_assign4x4 != saved_assign4x4:
            args.critic_assign4x4 = saved_assign4x4
            restored.append(f"critic_assign4x4={saved_assign4x4}")

    if bool(getattr(args, "critic_perm24", False)) and bool(
        getattr(args, "critic_assign4x4", False)
    ):
        raise ValueError(
            f"[RESUME] --critic-perm24 and --critic-assign4x4 are mutually exclusive in {resume_dir}"
        )

    has_rm, saved_rm_raw = _saved("readout_mode")
    if has_rm:
        saved_rm = str(saved_rm_raw).strip().lower()
        if saved_rm in (READOUT_MODE_EDIT, READOUT_MODE_PER_TILE):
            cur_rm = str(getattr(args, "readout_mode", "auto")).strip().lower()
            if "readout_mode" in explicit and cur_rm != "auto" and cur_rm != saved_rm:
                raise ValueError(
                    f"[RESUME] Explicit --readout-mode={args.readout_mode!r} conflicts with "
                    f"checkpoint readout_mode={saved_rm!r} in {resume_dir}"
                )
            if cur_rm != saved_rm:
                args.readout_mode = saved_rm
                restored.append(f"readout_mode={saved_rm}")

    has_rts, saved_rts_raw = _saved("readout_tile_slots")
    if has_rts:
        saved_rts = int(saved_rts_raw)
        if saved_rts in (16, 20):
            cur_rts = int(getattr(args, "readout_tile_slots", 20))
            if "readout_tile_slots" in explicit and cur_rts != saved_rts:
                raise ValueError(
                    f"[RESUME] Explicit --readout-tile-slots={cur_rts} conflicts with checkpoint "
                    f"readout_tile_slots={saved_rts} in {resume_dir}"
                )
            if "readout_tile_slots" not in explicit and cur_rts != saved_rts:
                args.readout_tile_slots = saved_rts
                restored.append(f"readout_tile_slots={saved_rts}")

    if restored:
        print(f"[RESUME] Restored arch flags from checkpoint: {', '.join(restored)}", flush=True)


def _normalize_optional_ckpt_path(raw: Any) -> str:
    """Normalize empty / 'none' / 'null' (case-insensitive) optional checkpoint CLI values to ''."""
    s = str(raw or "").strip()
    return "" if s.lower() in ("", "none", "null") else s
