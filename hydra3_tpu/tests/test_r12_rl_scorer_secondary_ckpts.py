"""CPU regression tests for RL scorer P1-1, P1-2, P1-3, 044 Leg-2 resume, and P2-3 alias."""

# ruff: noqa: E402
from __future__ import annotations

import contextlib
import io
import os
import shutil
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPO = Path(__file__).resolve().parents[2]
os.environ.update({"JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": ""})
for _ek, _ev in (
    ("JAX_COMPILATION_CACHE_DIR", str(REPO / ".pixi/jax-cache-tpu-v1")),
    ("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0"),
    ("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1"),
    ("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all"),
):
    os.environ.setdefault(_ek, _ev)
if str(REPO / "hydra3_tpu") not in sys.path:
    sys.path.insert(0, str(REPO / "hydra3_tpu"))

import jax
from hydra3_tpu.cli.train_rl.args import parse_args
from hydra3_tpu.cli.train_rl.checkpointing import CheckpointCoordinator
from hydra3_tpu.cli.train_rl.ckpt_resume import (
    _resolve_new_stage_kl_ref_path,
    _validate_actor_scorer_compat,
)
from hydra3_tpu.cli.train_rl.config_resolve import resolve_rl_model_configs
from hydra3_tpu.cli.train_rl.league_runtime import setup_league_runtime
from hydra3_tpu.cli.train_rl.model_setup import load_model_artifacts
from hydra3_tpu.cli.train_rl.resume_arch import _reconcile_resume_arch_flags
from hydra3_tpu.cli.train_rl.resume_bundle import load_and_verify_resume_bundle
from hydra3_tpu.config import (
    WIRE_VERSION_V73,
    V72ModelConfig,
    V72RlConfig,
    infer_model_cfg_from_ckpt,
)
from hydra3_tpu.ext.eval_ext.model_loaders import _resolve_v72_cfg_from_ckpt
from hydra3_tpu.optim import init_opt_state
from hydra3_tpu.safetensors_io import (
    init_model_params,
    params_to_numpy_f32,
    save_safetensors_numpy,
)

BASE_ARGV: list[str] = ["--tables-dir", "mahcu/assets", "--out-dir", "/tmp/r12_rl_sec_test"]


def _assert_val_err(substr: str, fn: Callable[[], Any]) -> str:
    try:
        fn()
    except ValueError as exc:
        msg = str(exc)
        if substr and substr not in msg:
            raise AssertionError(f"ValueError {msg!r} missing expected text {substr!r}") from exc
        return msg
    raise AssertionError(f"Expected ValueError containing {substr!r}, but call succeeded")


def _args(out_dir: Path, *extra: str) -> Any:
    return parse_args([*BASE_ARGV[:2], "--out-dir", str(out_dir), "--preset", "4m_nogru", *extra])


def _make_model_startup(
    out_dir: Path, actor_cfg: V72ModelConfig, privq_cfg: V72ModelConfig, **overrides: Any
) -> SimpleNamespace:
    args = overrides.pop("args", _args(out_dir))
    path_keys = (
        "init_actor_ema_path",
        "init_actor_gpa_z_path",
        "init_actor_init_path",
        "init_actor_opt_path",
        "init_actor_path",
        "init_eval_ema_path",
        "init_kl_ref_path",
        "init_privq_ema_path",
        "init_privq_init_path",
        "init_privq_opt_path",
        "init_privq_path",
    )
    false_keys = (
        "do_new_stage_reset",
        "from_scratch",
        "use_actor_gpa",
        "use_muon",
        "want_actor_qpub",
        "want_draw_cv37",
    )
    fields: dict[str, Any] = {
        **dict.fromkeys(path_keys, ""),
        **dict.fromkeys(false_keys, False),
        "args": args,
        "actor_cfg": actor_cfg,
        "privq_cfg": privq_cfg,
        "backend": "xla",
        "dev": jax.devices()[0],
        "git_sha": "deadbeef",
        "init_edm2_paths": {},
        "out_dir": out_dir,
        "bundle_dir": out_dir / "resume_bundle",
        "league_dir": out_dir / "league",
        "privq_preset": "4m_nogru",
        "start_gen": 1,
        "stage_start_gen": 0,
        "stage_target_gens": 64,
        "edm2_sigma_by_key": {},
        "wire_version": int(actor_cfg.wire_version),
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _flush_bundle(out_dir: Path, *, pre_rms: bool, fp32_head: bool) -> None:
    extra = ["--wire-version", "7", "--no-muon", "--opt-mode", "adamw"]
    if pre_rms:
        extra.append("--scorer-pre-rmsnorm")
    if fp32_head:
        extra.append("--scorer-fp32-head")
    args = _args(out_dir, *extra)
    actor_cfg, privq_cfg = resolve_rl_model_configs(args)
    ap, qp = init_model_params(actor_cfg, seed=51), init_model_params(privq_cfg, seed=52)
    rl_cfg = V72RlConfig(
        opt_mode="adamw", use_muon=False, eval_ema_beta=0.0, enable_edm2_ema=False, wire_version=7
    )
    a_opt = init_opt_state(ap, actor_cfg, use_muon=False, rl_cfg=rl_cfg)
    q_opt = init_opt_state(qp, privq_cfg, use_muon=False, rl_cfg=rl_cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    startup = _make_model_startup(
        out_dir, actor_cfg, privq_cfg, args=args, wire_version=WIRE_VERSION_V73
    )
    league = SimpleNamespace(
        eval_ref_label="bc_h2h",
        eval_ref_root_path=out_dir / "eval_ref.safetensors",
        league_enabled=False,
        static_league_opp_weights=None,
        league_ckpt_paths=[],
        league_slot_pl_sum=[],
        league_slot_eff_n=[],
        league_slot_games=[],
        league_slot_target_g=[],
        league_slot_style4=[],
    )
    trainer = SimpleNamespace(
        get_eval_actor=lambda st: st.actor_ema,
        get_gpa_primal_actor=lambda _st: None,
        export_trainer_state=lambda: {"eval_ema_steps": 8},
        _actor_kl_ref=None,
        _tv_ring=None,
    )
    state = SimpleNamespace(
        actor=ap,
        actor_ema=ap,
        privq=qp,
        privq_ema=qp,
        actor_opt=a_opt,
        privq_opt=q_opt,
        rng_key=jax.random.PRNGKey(9),
    )
    coord = CheckpointCoordinator(
        startup,  # type: ignore[arg-type]
        SimpleNamespace(privq_init_np=None, actor_init_np=None),  # type: ignore[arg-type]
        league,  # type: ignore[arg-type]
        SimpleNamespace(trainer=trainer),  # type: ignore[arg-type]
        rl_cfg,
        actor_b2_meta={},
        resolved_opt="adamw",
    )
    try:
        coord.flush_checkpoint_bundle(
            4,
            synchronous=True,
            state=state,
            total_decs=4096,
            best_s1_pl120=0.0,
            latest_style4=[0.25, 0.20, 0.15, 0.10],
        )
    finally:
        coord.shutdown()


def test_p1_1_new_stage_init_actor_explicit_scorer_flags() -> None:
    """`--new-stage --init-actor` with explicit scorer flags defers solely to `--init-actor`."""
    with tempfile.TemporaryDirectory(prefix="r12_p1_1_") as td:
        tmp = Path(td)
        off_dir, on_dir = tmp / "old_off", tmp / "new_on"
        _flush_bundle(off_dir, pre_rms=False, fp32_head=False)
        _flush_bundle(on_dir, pre_rms=True, fp32_head=True)
        off_info = load_and_verify_resume_bundle(off_dir)
        on_info = load_and_verify_resume_bundle(on_dir)
        p_on = on_info["verified_paths"]["actor.latest.safetensors"]
        p_off = off_info["verified_paths"]["actor.latest.safetensors"]
        base = [*BASE_ARGV, "--preset", "4m_nogru", "--new-stage"]

        def _rec(ns: Any, info: dict[str, Any], d: Path, act: Path, *, trans: bool = True) -> None:
            _reconcile_resume_arch_flags(
                ns,
                info["trainer_state"],
                info["meta"],
                resume_dir=d,
                allow_critic_assign4x4_transition=trans,
                actor_ckpt_path=act,
            )

        # 1. Cross-dir --new-stage --init-actor <on> + explicit matching flags succeeds cleanly.
        args_ok = parse_args(
            [*base, "--init-actor", str(p_on), "--scorer-pre-rmsnorm", "--scorer-fp32-head"]
        )
        _rec(args_ok, off_info, off_dir, p_off)
        a_cfg, q_cfg = resolve_rl_model_configs(args_ok, init_actor_path=str(p_on))
        assert a_cfg.enable_scorer_pre_rmsnorm is True and a_cfg.scorer_fp32_head is True
        assert q_cfg.enable_scorer_pre_rmsnorm is False and q_cfg.scorer_fp32_head is False

        # 2. Conflicting explicit --no-* still fails closed in resolve_rl_model_configs.
        for bad_fl, tok in (
            ("--no-scorer-pre-rmsnorm", "scorer-pre-rmsnorm"),
            ("--no-scorer-fp32-head", "scorer-fp32-head"),
        ):
            args_bad = parse_args([*base, "--init-actor", str(p_on), bad_fl])
            _rec(args_bad, off_info, off_dir, p_off)
            _assert_val_err(
                tok, lambda ab=args_bad: resolve_rl_model_configs(ab, init_actor_path=str(p_on))
            )

        # 3. Reverse direction: old ON bundle -> --new-stage --init-actor <off> + explicit --no-*.
        args_rev = parse_args(
            [*base, "--init-actor", str(p_off), "--no-scorer-pre-rmsnorm", "--no-scorer-fp32-head"]
        )
        _rec(args_rev, on_info, on_dir, p_on)
        a_rev, _ = resolve_rl_model_configs(args_rev, init_actor_path=str(p_off))
        assert a_rev.enable_scorer_pre_rmsnorm is False and a_rev.scorer_fp32_head is False

        # 4. Without --init-actor OR on same-dir resume (transition=False), old bundle still guards.
        for argv_tail, trans in (
            (["--scorer-pre-rmsnorm"], True),
            (["--init-actor", str(p_on), "--scorer-pre-rmsnorm"], False),
        ):
            ag = parse_args([*base, *argv_tail])
            _assert_val_err(
                "scorer-pre-rmsnorm",
                lambda a=ag, tr=trans: _rec(a, off_info, off_dir, p_off, trans=tr),
            )


def test_p1_2_secondary_actor_ckpts_and_kl_ref_guard() -> None:
    """Secondary actor ckpts (`ema`/`eval_ema`/`kl_ref`/`edm2`/`w0`) & new-stage KL-ref guard."""
    cfg_on = V72ModelConfig.from_preset(
        "4m_nogru", enable_scorer_pre_rmsnorm=True, scorer_fp32_head=True
    )
    cfg_pre = V72ModelConfig.from_preset(
        "4m_nogru", enable_scorer_pre_rmsnorm=True, scorer_fp32_head=False
    )
    cfg_off = V72ModelConfig.from_preset("4m_nogru")
    privq_cfg = V72ModelConfig.from_preset("4m_nogru", is_priv_qcritic=True)
    base_np = params_to_numpy_f32(init_model_params(cfg_off, seed=61))
    rl_cfg = V72RlConfig(opt_mode="adamw", use_muon=False)

    with tempfile.TemporaryDirectory(prefix="r12_p1_2_sec_") as td:
        tmp = Path(td)
        p_on, p_leg = tmp / "actor_on.safetensors", tmp / "actor_legacy.safetensors"
        p_alias = tmp / "actor_alias_pre.safetensors"
        p_kl_off, p_kl_on = tmp / "kl_off.safetensors", tmp / "kl_on.safetensors"
        p_kl_al = tmp / "kl_alias_pre.safetensors"
        kl_base = {"arch": "4m_nogru", "ema_kind": "kl_ref_frozen_bc"}

        save_safetensors_numpy(p_on, base_np, metadata={"arch": "4m_nogru"}, cfg=cfg_on)
        save_safetensors_numpy(p_leg, base_np, metadata={"arch": "4m_nogru"})
        save_safetensors_numpy(
            p_alias, base_np, metadata={"arch": "4m_nogru", "scorer_pre_rmsnorm": "true"}
        )
        save_safetensors_numpy(p_kl_off, base_np, metadata=kl_base)
        save_safetensors_numpy(p_kl_on, base_np, metadata=kl_base, cfg=cfg_on)
        save_safetensors_numpy(p_kl_al, base_np, metadata={**kl_base, "scorer_pre_rmsnorm": "true"})

        # Direct helper checks: matching (incl. legacy without keys & alias) pass; mismatches raise.
        _validate_actor_scorer_compat(p_leg, cfg_off, label="LEGACY")
        _validate_actor_scorer_compat(p_on, cfg_on, label="ON")
        _validate_actor_scorer_compat(p_alias, cfg_pre, label="ALIAS")
        _assert_val_err(
            "enable_scorer_pre_rmsnorm",
            lambda: _validate_actor_scorer_compat(p_leg, cfg_on, label="TEST"),
        )
        _assert_val_err(
            "scorer_fp32_head",
            lambda: _validate_actor_scorer_compat(p_alias, cfg_on, label="TEST"),
        )

        # load_model_artifacts fails closed on mismatched secondary actor paths (both directions).
        rl_l2 = V72RlConfig(opt_mode="adamw", use_muon=False, actor_l2_init_wd=1e-4)
        bad_cases: tuple[tuple[V72ModelConfig, Path, dict[str, Any], V72RlConfig, str], ...] = (
            (cfg_on, p_on, {"init_actor_ema_path": str(p_leg)}, rl_cfg, "INIT-ACTOR-EMA"),
            (cfg_on, p_on, {"init_eval_ema_path": str(p_leg)}, rl_cfg, "INIT-EVAL-EMA"),
            (cfg_on, p_on, {"init_kl_ref_path": str(p_leg)}, rl_cfg, "KL-REF-CKPT"),
            (cfg_on, p_on, {"init_edm2_paths": {"e05": str(p_leg)}}, rl_cfg, "INIT-EDM2-e05"),
            (cfg_off, p_leg, {"init_kl_ref_path": str(p_on)}, rl_cfg, "KL-REF-CKPT"),
            (cfg_on, p_on, {"init_actor_init_path": str(p_leg)}, rl_l2, "INIT-ACTOR-INIT"),
        )
        for idx, (c_a, act_p, extra_kw, rc, exp_lbl) in enumerate(bad_cases):
            st = _make_model_startup(
                tmp / f"bad_{idx}", c_a, privq_cfg, init_actor_path=str(act_p), **extra_kw
            )
            _assert_val_err(
                exp_lbl,
                lambda s=st, r=rc: load_model_artifacts(
                    s, r, actor_b2_meta={}, resolved_opt="adamw"
                ),
            )

        # Matching ON and legacy (False, False) secondary checkpoints load cleanly.
        for cfg_m, p_m in ((cfg_on, p_on), (cfg_off, p_leg)):
            st_ok = _make_model_startup(
                tmp / f"ok_{int(cfg_m.scorer_fp32_head)}",
                cfg_m,
                privq_cfg,
                init_actor_path=str(p_m),
                init_actor_ema_path=str(p_m),
                init_eval_ema_path=str(p_m),
                init_kl_ref_path=str(p_m),
            )
            arts = load_model_artifacts(
                st_ok,  # type: ignore[arg-type]
                rl_cfg,
                actor_b2_meta={},
                resolved_opt="adamw",
            )
            assert arts.ap_ema is not None and arts.ap_eval_ema is not None
            assert arts.ap_kl_ref is not None

        # _resolve_new_stage_kl_ref_path guards carried-over frozen KL-ref scorer metadata.
        for kl_p, act_s, c_opt, exp_p, exp_pref in (
            (p_kl_off, str(p_on), None, str(p_on), "rejected_scorer_mismatch:"),
            (p_kl_off, "", cfg_on, "", "rejected_scorer_mismatch:"),
            (p_kl_on, str(p_on), None, str(p_kl_on), "reused_frozen_bc_kl_ref"),
            (p_kl_al, str(p_alias), None, str(p_kl_al), "reused_frozen_bc_kl_ref"),
            (p_kl_al, str(p_on), None, str(p_on), "rejected_scorer_mismatch:"),
        ):
            rp, rsn = _resolve_new_stage_kl_ref_path(
                init_kl_ref_path=str(kl_p),
                explicit_kl_ref_ckpt="",
                kl_ref_frozen_bc=True,
                init_actor_path=act_s,
                actor_cfg=c_opt,
            )
            assert rp == exp_p and rsn.startswith(exp_pref)


def test_p1_2_resumed_dynamic_league_snapshots() -> None:
    """Resumed league snapshots fail closed on normal resume and skip loudly on `--new-stage`."""
    cfg_on = V72ModelConfig.from_preset(
        "4m_nogru", enable_scorer_pre_rmsnorm=True, scorer_fp32_head=True
    )
    cfg_off = V72ModelConfig.from_preset("4m_nogru")
    ap_on, ap_off = init_model_params(cfg_on, seed=71), init_model_params(cfg_off, seed=72)
    np_on, np_off = params_to_numpy_f32(ap_on), params_to_numpy_f32(ap_off)
    rl_cfg = V72RlConfig(opt_mode="adamw", use_muon=False)

    with tempfile.TemporaryDirectory(prefix="r12_p1_2_league_") as td:
        tmp = Path(td)
        snap_dir = tmp / "src_league"
        snap_dir.mkdir()
        p_off = snap_dir / "snap_off.safetensors"
        p_on = snap_dir / "snap_on.safetensors"
        p_ref = snap_dir / "eval_ref.safetensors"
        save_safetensors_numpy(p_off, np_off, metadata={"arch": "4m_nogru"})
        save_safetensors_numpy(p_on, np_on, metadata={"arch": "4m_nogru"}, cfg=cfg_on)
        save_safetensors_numpy(p_ref, np_on, metadata={"arch": "4m_nogru"}, cfg=cfg_on)

        def _run_setup(
            name: str,
            *,
            actor_cfg: V72ModelConfig,
            ap: dict[str, Any],
            do_new_stage_reset: bool,
            resumed_paths: list[str],
            verified: dict[str, Path],
        ) -> Any:
            out_d = tmp / name
            (out_d / "league").mkdir(parents=True, exist_ok=True)
            args = _args(out_d, "--frozen-league-frac", "0.25")
            startup = _make_model_startup(
                out_d,
                actor_cfg,
                actor_cfg,
                args=args,
                do_new_stage_reset=do_new_stage_reset,
                league_mix=None,
                resumed_bundle_dir=snap_dir,
                resumed_eval_ref_label="bc_h2h",
                resumed_eval_ref_path=p_ref,
                resumed_from_root=tmp,
                resumed_league_paths=["", *resumed_paths],
                resumed_league_slot_eff_n=[10.0, 20.0],
                resumed_league_slot_games=[10.0, 20.0],
                resumed_league_slot_pl_sum=[1.5, -2.5],
                resumed_league_slot_style4=[[0.2] * 4, [0.3] * 4],
                resumed_league_slot_target_g=[10.0, 20.0],
                resumed_verified_paths=verified,
                best_s1_pl120=0.0,
            )
            return setup_league_runtime(
                startup,  # type: ignore[arg-type]
                SimpleNamespace(ap=ap),  # type: ignore[arg-type]
                rl_cfg,
                actor_b2_meta={},
                resolved_opt="adamw",
            )

        # 1. Normal resume with mismatched dynamic snapshot FAILS CLOSED & writes no league file.
        _assert_val_err(
            "enable_scorer_pre_rmsnorm",
            lambda: _run_setup(
                "fail_resume",
                actor_cfg=cfg_on,
                ap=ap_on,
                do_new_stage_reset=False,
                resumed_paths=["league/snap_off.safetensors"],
                verified={"league/snap_off.safetensors": p_off},
            ),
        )
        assert not (tmp / "fail_resume" / "league" / "snap_off.safetensors").exists()

        # 2. --new-stage reset skips mismatched snapshot loudly, keeps compatible one, resets stats.
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            lr_ns = _run_setup(
                "new_stage_skip",
                actor_cfg=cfg_on,
                ap=ap_on,
                do_new_stage_reset=True,
                resumed_paths=["league/snap_off.safetensors", "league/snap_on.safetensors"],
                verified={"league/snap_off.safetensors": p_off, "league/snap_on.safetensors": p_on},
            )
        assert "[LEAGUE][NEW-STAGE] Skipping incompatible snapshot" in buf.getvalue()
        assert len(lr_ns.league_pool) == 2 and lr_ns.league_slot_games == [0.0, 0.0]
        assert not (tmp / "new_stage_skip" / "league" / "snap_off.safetensors").exists()
        assert (tmp / "new_stage_skip" / "league" / "snap_on.safetensors").exists()

        # 3. Matching snapshots (both ON and legacy OFF without scorer keys) resume cleanly.
        for nm, c_a, ap_a, sn, sp in (
            ("ok_on", cfg_on, ap_on, "league/snap_on.safetensors", p_on),
            ("ok_legacy", cfg_off, ap_off, "league/snap_off.safetensors", p_off),
        ):
            lr = _run_setup(
                nm,
                actor_cfg=c_a,
                ap=ap_a,
                do_new_stage_reset=False,
                resumed_paths=[sn],
                verified={sn: sp},
            )
            assert len(lr.league_pool) == 2 and lr.league_slot_games == [10.0, 20.0]


def test_p1_3_resume_actor_meta_verified_paths_and_corrupt_fallback() -> None:
    """`_resume_actor_meta` inspects `actor_ckpt_path` first and skips corrupt candidates."""
    with tempfile.TemporaryDirectory(prefix="r12_p1_3_") as td:
        run_dir = Path(td) / "run_prev"
        _flush_bundle(run_dir, pre_rms=True, fp32_head=True)

        # Simulate torn resume_bundle/ where load_and_verify_resume_bundle falls back to .prev.
        shutil.move(str(run_dir / "resume_bundle"), str(run_dir / "resume_bundle.prev"))
        torn_dir = run_dir / "resume_bundle"
        torn_dir.mkdir()
        (torn_dir / "actor.latest.safetensors").write_bytes(b"corrupt-truncated-header")

        info = load_and_verify_resume_bundle(run_dir)
        prev_actor = info["verified_paths"]["actor.latest.safetensors"]
        assert prev_actor.parent.name == "resume_bundle.prev"

        strip = {"scorer_pre_rmsnorm", "enable_scorer_pre_rmsnorm", "scorer_fp32_head"}
        ts_s = {k: v for k, v in info["trainer_state"].items() if k not in strip}
        meta_s = {k: v for k, v in info["meta"].items() if k not in strip}

        # 1. Passing verified actor_ckpt_path reads resume_bundle.prev directly & guards conflicts.
        args_v = parse_args([*BASE_ARGV, "--preset", "4m_nogru"])
        _reconcile_resume_arch_flags(
            args_v, ts_s, meta_s, resume_dir=run_dir, actor_ckpt_path=prev_actor
        )
        assert args_v.scorer_pre_rmsnorm is True and args_v.scorer_fp32_head is True
        args_bad = parse_args([*BASE_ARGV, "--preset", "4m_nogru", "--no-scorer-pre-rmsnorm"])
        _assert_val_err(
            "scorer-pre-rmsnorm",
            lambda: _reconcile_resume_arch_flags(
                args_bad, ts_s, meta_s, resume_dir=run_dir, actor_ckpt_path=prev_actor
            ),
        )

        # 2. Even with actor_ckpt_path=None, corrupt resume_bundle/ is skipped to read .prev!
        args_fb = parse_args([*BASE_ARGV, "--preset", "4m_nogru"])
        _reconcile_resume_arch_flags(args_fb, ts_s, meta_s, resume_dir=run_dir)
        assert args_fb.scorer_pre_rmsnorm is True and args_fb.scorer_fp32_head is True

        # 3. Even if resume_bundle/ contains a valid OFF actor, explicit actor_ckpt_path wins.
        off_np = params_to_numpy_f32(
            init_model_params(V72ModelConfig.from_preset("4m_nogru"), seed=81)
        )
        save_safetensors_numpy(
            torn_dir / "actor.latest.safetensors", off_np, metadata={"arch": "4m_nogru"}
        )
        args_pin = parse_args([*BASE_ARGV, "--preset", "4m_nogru"])
        _reconcile_resume_arch_flags(
            args_pin, ts_s, meta_s, resume_dir=run_dir, actor_ckpt_path=prev_actor
        )
        assert args_pin.scorer_pre_rmsnorm is True and args_pin.scorer_fp32_head is True


def test_044_leg2_resume_bundle_direct_path_and_p2_3_alias() -> None:
    """044 Leg-2 `--resume-dir <rl_dir>/resume_bundle` roundtrip and P2-3 `model_ckpt` alias."""
    with tempfile.TemporaryDirectory(prefix="r12_044_p2_3_") as td:
        tmp = Path(td)
        rl_dir = tmp / "v8_044_leg1"
        _flush_bundle(rl_dir, pre_rms=True, fp32_head=True)
        direct_bundle = rl_dir / "resume_bundle"

        info = load_and_verify_resume_bundle(direct_bundle)
        actor_p = info["verified_paths"]["actor.latest.safetensors"]
        argv_l2 = [
            *BASE_ARGV,
            *["--preset", "4m_nogru", "--scorer-pre-rmsnorm", "--scorer-fp32-head", "--resume-dir"],
            str(direct_bundle),
        ]
        for ts_d, meta_d in ((info["trainer_state"], info["meta"]), ({"arch": "4m_nogru"}, {})):
            for act_arg in (actor_p, None):
                args_l2 = parse_args(argv_l2)
                _reconcile_resume_arch_flags(
                    args_l2, ts_d, meta_d, resume_dir=direct_bundle, actor_ckpt_path=act_arg
                )
                a_cfg, q_cfg = resolve_rl_model_configs(args_l2, init_actor_path=str(actor_p))
                assert a_cfg.enable_scorer_pre_rmsnorm is True and a_cfg.scorer_fp32_head is True
                assert q_cfg.enable_scorer_pre_rmsnorm is False and q_cfg.scorer_fp32_head is False

        # P2-3: infer_model_cfg_from_ckpt and eval_ext loader support `scorer_pre_rmsnorm` alias.
        np_p = params_to_numpy_f32(
            init_model_params(V72ModelConfig.from_preset("4m_nogru"), seed=91)
        )
        keys, shapes = list(np_p), {k: tuple(int(d) for d in v.shape) for k, v in np_p.items()}
        for meta, expected in (
            ({"enable_scorer_pre_rmsnorm": "true"}, True),
            ({"scorer_pre_rmsnorm": "true"}, True),
            ({"scorer_pre_rmsnorm": "1"}, True),
            ({"scorer_pre_rmsnorm": "yes"}, True),
            ({"scorer_pre_rmsnorm": "YES"}, True),
            ({"enable_scorer_pre_rmsnorm": "false", "scorer_pre_rmsnorm": "true"}, False),
            ({"scorer_pre_rmsnorm": "true", "readout_mode": "per_tile"}, False),
        ):
            cfg_inf = infer_model_cfg_from_ckpt(keys, shapes, metadata=meta)
            assert cfg_inf.enable_scorer_pre_rmsnorm is expected

        alias_ckpt = tmp / "eval_alias_pre.safetensors"
        save_safetensors_numpy(
            alias_ckpt,
            np_p,
            metadata={"arch": "4m_nogru", "scorer_pre_rmsnorm": "true", "scorer_fp32_head": "true"},
        )
        eval_cfg = _resolve_v72_cfg_from_ckpt(str(alias_ckpt), "auto")
        assert eval_cfg.enable_scorer_pre_rmsnorm is True and eval_cfg.scorer_fp32_head is True


def main() -> None:
    tests = (
        test_p1_1_new_stage_init_actor_explicit_scorer_flags,
        test_p1_2_secondary_actor_ckpts_and_kl_ref_guard,
        test_p1_2_resumed_dynamic_league_snapshots,
        test_p1_3_resume_actor_meta_verified_paths_and_corrupt_fallback,
        test_044_leg2_resume_bundle_direct_path_and_p2_3_alias,
    )
    t0 = time.perf_counter()
    for fn in tests:
        ts = time.perf_counter()
        fn()
        print(f"[PASS] {fn.__name__} ({time.perf_counter() - ts:.2f}s)", flush=True)
    print(f"ALL {len(tests)}/{len(tests)} tests PASSED in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
