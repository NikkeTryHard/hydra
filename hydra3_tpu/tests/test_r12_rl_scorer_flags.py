"""Fast CPU unit tests for RL `--scorer-pre-rmsnorm` and `--scorer-fp32-head` wiring (P0-1)."""

# ruff: noqa: E402
from __future__ import annotations

import contextlib
import io
import os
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
    _infer_ckpt_model_cfg,
    _validate_league_anchor_cfg_compat,
    resolve_actor_readout_cfg,
)
from hydra3_tpu.cli.train_rl.config_resolve import (
    _build_ckpt_metadata,
    _cfg_meta_flags,
    resolve_rl_model_configs,
)
from hydra3_tpu.cli.train_rl.resume_arch import _reconcile_resume_arch_flags
from hydra3_tpu.cli.train_rl.resume_bundle import load_and_verify_resume_bundle
from hydra3_tpu.cli.train_rl.telemetry_log import log_startup_summary
from hydra3_tpu.config import (
    READOUT_MODE_PER_TILE,
    WIRE_VERSION_V73,
    V72ModelConfig,
    V72RlConfig,
    infer_model_cfg_from_ckpt,
)
from hydra3_tpu.optim import init_opt_state
from hydra3_tpu.safetensors_io import (
    init_model_params,
    load_safetensors_metadata,
    load_safetensors_params,
    params_to_numpy_f32,
    save_safetensors_numpy,
)
from safetensors import safe_open as st_safe_open

BASE_ARGV: list[str] = ["--tables-dir", "mahcu/assets", "--out-dir", "/tmp/r12_rl_scorer_test"]


def _assert_val_err(substr: str, fn: Callable[[], Any]) -> None:
    try:
        fn()
    except ValueError as exc:
        if substr and substr not in str(exc):
            raise AssertionError(
                f"ValueError {str(exc)!r} missing expected text {substr!r}"
            ) from exc
        return
    raise AssertionError(f"Expected ValueError containing {substr!r}, but call succeeded")


def _infer_with_meta(path: Path, meta: dict[str, str]) -> V72ModelConfig:
    with st_safe_open(str(path), framework="numpy") as fh:
        keys = list(fh.keys())
        shapes = {k: tuple(int(d) for d in fh.get_slice(k).get_shape()) for k in keys}
    return infer_model_cfg_from_ckpt(keys, shapes, metadata=meta)


def test_cli_parse_tristate_and_per_tile_fail_closed() -> None:
    """Tri-state CLI parsing, explicit tracking, default-OFF resolution, and `per_tile` guards."""
    ns0 = parse_args(BASE_ARGV)
    assert ns0.scorer_pre_rmsnorm is None and ns0.scorer_fp32_head is None
    assert "scorer_pre_rmsnorm" not in ns0._explicit_arch_flags
    assert "scorer_fp32_head" not in ns0._explicit_arch_flags
    a0, q0 = resolve_rl_model_configs(ns0)
    assert a0.enable_scorer_pre_rmsnorm is False and a0.scorer_fp32_head is False
    assert q0.enable_scorer_pre_rmsnorm is False and q0.scorer_fp32_head is False

    ns_on = parse_args([*BASE_ARGV, "--scorer-pre-rmsnorm", "--scorer-fp32-head"])
    assert ns_on.scorer_pre_rmsnorm is True and ns_on.scorer_fp32_head is True
    assert {"scorer_pre_rmsnorm", "scorer_fp32_head"} <= ns_on._explicit_arch_flags
    a_on, q_on = resolve_rl_model_configs(ns_on)
    assert a_on.enable_scorer_pre_rmsnorm is True and a_on.scorer_fp32_head is True
    assert q_on.enable_scorer_pre_rmsnorm is False and q_on.scorer_fp32_head is False

    ns_off = parse_args([*BASE_ARGV, "--no-scorer-pre-rmsnorm", "--no-scorer-fp32-head"])
    assert ns_off.scorer_pre_rmsnorm is False and ns_off.scorer_fp32_head is False
    assert {"scorer_pre_rmsnorm", "scorer_fp32_head"} <= ns_off._explicit_arch_flags

    pt_off = ["--readout-mode", "per_tile", "--no-scorer-pre-rmsnorm", "--no-scorer-fp32-head"]
    assert parse_args([*BASE_ARGV, *pt_off]).readout_mode == READOUT_MODE_PER_TILE
    assert (
        parse_args([*BASE_ARGV, "--readout-mode", "per_tile"]).readout_mode == READOUT_MODE_PER_TILE
    )

    for bad_flag in ("--scorer-pre-rmsnorm", "--scorer-fp32-head"):
        _assert_val_err(
            "per_tile",
            lambda bf=bad_flag: parse_args([*BASE_ARGV, "--readout-mode", "per_tile", bf]),
        )
    _assert_val_err(
        "per_tile",
        lambda: parse_args(
            [*BASE_ARGV, "--readout-mode", "per_tile", "--scorer-pre-rmsnorm", "--scorer-fp32-head"]
        ),
    )

    # Auto-resolved per_tile checkpoint must also fail closed when scorer flags are enabled.
    pt_cfg = V72ModelConfig.from_preset("4m_nogru", readout_mode=READOUT_MODE_PER_TILE)
    pt_np = params_to_numpy_f32(init_model_params(pt_cfg, seed=11))
    with tempfile.TemporaryDirectory(prefix="r12_rl_pt_") as td:
        pt_path = Path(td) / "actor_pt.safetensors"
        save_safetensors_numpy(pt_path, pt_np, metadata={"arch": "4m_nogru"}, cfg=pt_cfg)
        for bad_flag in ("--scorer-pre-rmsnorm", "--scorer-fp32-head"):
            ns_auto = parse_args([*BASE_ARGV, "--preset", "4m_nogru", bad_flag])
            _assert_val_err(
                "per_tile",
                lambda ns=ns_auto: resolve_actor_readout_cfg(ns, init_actor_path=str(pt_path)),
            )
            _assert_val_err(
                "per_tile",
                lambda ns=ns_auto: resolve_rl_model_configs(ns, init_actor_path=str(pt_path)),
            )
        ns_auto_ok = parse_args([*BASE_ARGV, "--preset", "4m_nogru"])
        a_pt, q_pt = resolve_rl_model_configs(ns_auto_ok, init_actor_path=str(pt_path))
        assert a_pt.uses_per_tile_readout is True
        assert a_pt.enable_scorer_pre_rmsnorm is False and a_pt.scorer_fp32_head is False
        assert q_pt.enable_scorer_pre_rmsnorm is False and q_pt.scorer_fp32_head is False


def test_init_actor_autosync_privq_isolation_and_conflict_fail_closed() -> None:
    """BC-to-RL `--init-actor` auto-sync, PrivQ `(False, False)` isolation, and conflict rejection."""
    bc_actor_cfg = V72ModelConfig.from_preset(
        "4m_nogru",
        wire_version=WIRE_VERSION_V73,
        directed_graph_bias=True,
        enable_cand_direct=True,
        enable_scorer_pre_rmsnorm=True,
        scorer_fp32_head=True,
    )
    legacy_actor_cfg = V72ModelConfig.from_preset(
        "4m_nogru",
        wire_version=WIRE_VERSION_V73,
        directed_graph_bias=True,
        enable_cand_direct=True,
        enable_scorer_pre_rmsnorm=False,
        scorer_fp32_head=False,
    )
    bc_privq_cfg = V72ModelConfig.from_preset(
        "4m_nogru",
        is_priv_qcritic=True,
        wire_version=WIRE_VERSION_V73,
        directed_graph_bias=True,
        enable_cand_direct=False,
        enable_scorer_pre_rmsnorm=False,
        scorer_fp32_head=False,
    )
    bc_actor_np = params_to_numpy_f32(init_model_params(bc_actor_cfg, seed=21))
    bc_privq_np = params_to_numpy_f32(init_model_params(bc_privq_cfg, seed=22))

    with tempfile.TemporaryDirectory(prefix="r12_rl_sync_") as td:
        tmp = Path(td)
        p_bc = tmp / "bc_actor_w7_r12.safetensors"
        p_leg = tmp / "bc_actor_w7_legacy.safetensors"
        p_pq = tmp / "bc_privq_w7.safetensors"
        p_alias = tmp / "bc_actor_alias.safetensors"
        save_safetensors_numpy(p_bc, bc_actor_np, metadata={"arch": "4m_nogru"}, cfg=bc_actor_cfg)
        save_safetensors_numpy(
            p_leg, bc_actor_np, metadata={"arch": "4m_nogru"}, cfg=legacy_actor_cfg
        )
        save_safetensors_numpy(p_pq, bc_privq_np, metadata={"arch": "4m_nogru"}, cfg=bc_privq_cfg)
        save_safetensors_numpy(
            p_alias,
            bc_actor_np,
            metadata={"arch": "4m_nogru", "wire_version": "7", "scorer_pre_rmsnorm": "true"},
        )

        # 1. Omitted flags auto-sync from `--init-actor` while isolating PrivQ to (False, False).
        ns_auto = parse_args([*BASE_ARGV, "--preset", "4m_nogru"])
        assert ns_auto.scorer_pre_rmsnorm is None and ns_auto.scorer_fp32_head is None
        a_cfg, q_cfg = resolve_rl_model_configs(
            ns_auto, init_actor_path=str(p_bc), init_privq_path=str(p_pq)
        )
        assert a_cfg.wire_version == WIRE_VERSION_V73
        assert a_cfg.enable_cand_direct is True
        assert a_cfg.enable_scorer_pre_rmsnorm is True and a_cfg.scorer_fp32_head is True
        assert q_cfg.enable_scorer_pre_rmsnorm is False and q_cfg.scorer_fp32_head is False
        loaded_a = load_safetensors_params(p_bc, a_cfg, strict=True)
        loaded_q = load_safetensors_params(p_pq, q_cfg, strict=True)
        assert set(loaded_a) == set(bc_actor_np) and set(loaded_q) == set(bc_privq_np)

        # 2. Explicit matching flags (044 launch pattern) pass and keep PrivQ isolated.
        ns_match = parse_args(
            [
                *BASE_ARGV,
                "--preset",
                "4m_nogru",
                "--wire-version",
                "7",
                "--directed-graph-bias",
                "--cand-direct",
                "--scorer-pre-rmsnorm",
                "--scorer-fp32-head",
            ]
        )
        a_m, q_m = resolve_rl_model_configs(
            ns_match, init_actor_path=str(p_bc), init_privq_path=str(p_pq)
        )
        assert a_m.enable_scorer_pre_rmsnorm is True and a_m.scorer_fp32_head is True
        assert q_m.enable_scorer_pre_rmsnorm is False and q_m.scorer_fp32_head is False

        # 3. Alias metadata key `scorer_pre_rmsnorm="true"` auto-syncs cleanly.
        ns_al = parse_args([*BASE_ARGV, "--preset", "4m_nogru"])
        a_al, q_al = resolve_rl_model_configs(ns_al, init_actor_path=str(p_alias))
        assert a_al.enable_scorer_pre_rmsnorm is True and a_al.scorer_fp32_head is False
        assert q_al.enable_scorer_pre_rmsnorm is False and q_al.scorer_fp32_head is False

        # 4. Explicit conflicting flags fail closed in BOTH directions.
        for bad_flags, ckpt, expected_tok in (
            (["--no-scorer-pre-rmsnorm"], p_bc, "scorer-pre-rmsnorm"),
            (["--no-scorer-fp32-head"], p_bc, "scorer-fp32-head"),
            (["--scorer-pre-rmsnorm"], p_leg, "scorer-pre-rmsnorm"),
            (["--scorer-fp32-head"], p_leg, "scorer-fp32-head"),
        ):
            ns_bad = parse_args([*BASE_ARGV, "--preset", "4m_nogru", *bad_flags])
            _assert_val_err(
                expected_tok,
                lambda ns=ns_bad, cp=ckpt: resolve_rl_model_configs(ns, init_actor_path=str(cp)),
            )

        # 5. Explicit `--no-*` on legacy default-OFF checkpoint succeeds cleanly.
        ns_leg_off = parse_args(
            [*BASE_ARGV, "--preset", "4m_nogru", "--no-scorer-pre-rmsnorm", "--no-scorer-fp32-head"]
        )
        a_lo, q_lo = resolve_rl_model_configs(ns_leg_off, init_actor_path=str(p_leg))
        assert a_lo.enable_scorer_pre_rmsnorm is False and a_lo.scorer_fp32_head is False
        assert q_lo.enable_scorer_pre_rmsnorm is False and q_lo.scorer_fp32_head is False


def _flush_test_bundle(
    out_dir: Path, *, pre_rms: bool, fp32_head: bool
) -> tuple[V72ModelConfig, V72ModelConfig]:
    argv = [
        "--tables-dir",
        "mahcu/assets",
        "--out-dir",
        str(out_dir),
        "--preset",
        "4m_nogru",
        "--wire-version",
        "7",
        "--no-muon",
        "--opt-mode",
        "adamw",
        *(["--scorer-pre-rmsnorm"] if pre_rms else []),
        *(["--scorer-fp32-head"] if fp32_head else []),
    ]
    args = parse_args(argv)
    actor_cfg, privq_cfg = resolve_rl_model_configs(args)
    ap, qp = init_model_params(actor_cfg, seed=31), init_model_params(privq_cfg, seed=32)
    rl_cfg = V72RlConfig(
        opt_mode="adamw", use_muon=False, eval_ema_beta=0.0, enable_edm2_ema=False, wire_version=7
    )
    a_opt = init_opt_state(ap, actor_cfg, use_muon=False, rl_cfg=rl_cfg)
    q_opt = init_opt_state(qp, privq_cfg, use_muon=False, rl_cfg=rl_cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    startup = SimpleNamespace(
        args=args,
        actor_cfg=actor_cfg,
        privq_cfg=privq_cfg,
        privq_preset="4m_nogru",
        out_dir=out_dir,
        bundle_dir=out_dir / "resume_bundle",
        league_dir=out_dir / "league",
        backend="xla",
        git_sha="deadbeef1234",
        from_scratch=False,
        stage_start_gen=0,
        stage_target_gens=64,
        wire_version=WIRE_VERSION_V73,
        edm2_sigma_by_key={},
        use_actor_gpa=False,
        use_muon=False,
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
        export_trainer_state=lambda: {"eval_ema_steps": 12},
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
        rng_key=jax.random.PRNGKey(7),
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
    return actor_cfg, privq_cfg


def test_ckpt_metadata_default_off_omission_and_bundle_resume_roundtrip() -> None:
    """Default-OFF omits metadata keys; enabled persists & round-trips through bundle & resume."""
    for pre_rms, fp32_h in ((False, False), (True, False), (False, True), (True, True)):
        cfg = V72ModelConfig.from_preset(
            "4m_nogru", enable_scorer_pre_rmsnorm=pre_rms, scorer_fp32_head=fp32_h
        )
        cflags = _cfg_meta_flags(cfg)
        assert ("enable_scorer_pre_rmsnorm" in cflags) is pre_rms
        assert ("scorer_fp32_head" in cflags) is fp32_h
        built = _build_ckpt_metadata(
            git_sha="deadbeef",
            preset="4m_nogru",
            backend="xla",
            is_ema=True,
            ema_kind="train_ema",
            gen=8,
            total_decisions=8192,
            opt_mode="adamw",
            use_muon=False,
            **cflags,
        )
        assert ("enable_scorer_pre_rmsnorm" in built) is pre_rms
        assert (built.get("enable_scorer_pre_rmsnorm") == "true") is pre_rms
        assert ("scorer_fp32_head" in built) is fp32_h
        assert (built.get("scorer_fp32_head") == "true") is fp32_h

    with tempfile.TemporaryDirectory(prefix="r12_rl_bundle_") as td:
        tmp = Path(td)
        # 1. Default-OFF bundle omits scorer keys in safetensors metadata and checkpoint_meta.json.
        off_dir = tmp / "run_off"
        _flush_test_bundle(off_dir, pre_rms=False, fp32_head=False)
        off_info = load_and_verify_resume_bundle(off_dir)
        assert "scorer_pre_rmsnorm" not in off_info["meta"]
        assert "scorer_fp32_head" not in off_info["meta"]
        assert off_info["trainer_state"]["scorer_pre_rmsnorm"] is False
        assert off_info["trainer_state"]["scorer_fp32_head"] is False
        for fn in ("actor.latest.safetensors", "actor.ema.safetensors", "privq.latest.safetensors"):
            smeta = load_safetensors_metadata(off_info["verified_paths"][fn])
            assert "enable_scorer_pre_rmsnorm" not in smeta and "scorer_fp32_head" not in smeta

        # 2. Enabled (True, True) bundle writes actor metadata, omits PrivQ metadata, round-trips.
        on_dir = tmp / "run_on"
        exp_a_cfg, exp_q_cfg = _flush_test_bundle(on_dir, pre_rms=True, fp32_head=True)
        on_info = load_and_verify_resume_bundle(on_dir)
        assert on_info["trainer_state"]["scorer_pre_rmsnorm"] is True
        assert on_info["trainer_state"]["scorer_fp32_head"] is True
        assert on_info["meta"]["scorer_pre_rmsnorm"] is True
        assert on_info["meta"]["scorer_fp32_head"] is True
        for fn in ("actor.latest.safetensors", "actor.ema.safetensors"):
            ap = on_info["verified_paths"][fn]
            smeta = load_safetensors_metadata(ap)
            assert smeta.get("enable_scorer_pre_rmsnorm") == "true"
            assert smeta.get("scorer_fp32_head") == "true"
            assert _infer_with_meta(ap, smeta) == exp_a_cfg
            assert _infer_ckpt_model_cfg(ap) == exp_a_cfg
        for fn in ("privq.latest.safetensors", "privq.ema.safetensors"):
            qp = on_info["verified_paths"][fn]
            qmeta = load_safetensors_metadata(qp)
            assert "enable_scorer_pre_rmsnorm" not in qmeta and "scorer_fp32_head" not in qmeta
            assert _infer_ckpt_model_cfg(qp, is_priv_qcritic=True) == exp_q_cfg

        # 3. Resume reconciliation: auto-restore when omitted, pass on match, fail on conflict.
        res_auto = parse_args([*BASE_ARGV, "--preset", "4m_nogru"])
        _reconcile_resume_arch_flags(
            res_auto, on_info["trainer_state"], on_info["meta"], resume_dir=on_dir
        )
        assert res_auto.scorer_pre_rmsnorm is True and res_auto.scorer_fp32_head is True
        ra_cfg, rq_cfg = resolve_rl_model_configs(
            res_auto, init_actor_path=str(on_info["verified_paths"]["actor.latest.safetensors"])
        )
        assert ra_cfg.enable_scorer_pre_rmsnorm is True and ra_cfg.scorer_fp32_head is True
        assert rq_cfg.enable_scorer_pre_rmsnorm is False and rq_cfg.scorer_fp32_head is False

        res_match = parse_args(
            [*BASE_ARGV, "--preset", "4m_nogru", "--scorer-pre-rmsnorm", "--scorer-fp32-head"]
        )
        _reconcile_resume_arch_flags(
            res_match, on_info["trainer_state"], on_info["meta"], resume_dir=on_dir
        )
        assert res_match.scorer_pre_rmsnorm is True and res_match.scorer_fp32_head is True

        for bad_fl, tok in (
            ("--no-scorer-pre-rmsnorm", "scorer-pre-rmsnorm"),
            ("--no-scorer-fp32-head", "scorer-fp32-head"),
        ):
            res_bad = parse_args([*BASE_ARGV, "--preset", "4m_nogru", bad_fl])
            _assert_val_err(
                tok,
                lambda rb=res_bad: _reconcile_resume_arch_flags(
                    rb, on_info["trainer_state"], on_info["meta"], resume_dir=on_dir
                ),
            )

        # 4. Fallback to actor.latest.safetensors metadata when ts_d and meta_d omit both keys.
        res_fb = parse_args([*BASE_ARGV, "--preset", "4m_nogru"])
        _reconcile_resume_arch_flags(res_fb, {"arch": "4m_nogru"}, {}, resume_dir=on_dir)
        assert res_fb.scorer_pre_rmsnorm is True and res_fb.scorer_fp32_head is True

        # 5. Legacy train_state.json without scorer keys defaults cleanly to False & rejects True.
        empty_dir = tmp / "legacy_empty"
        empty_dir.mkdir()
        res_leg = parse_args([*BASE_ARGV, "--preset", "4m_nogru"])
        _reconcile_resume_arch_flags(res_leg, {"arch": "4m_nogru"}, {}, resume_dir=empty_dir)
        assert res_leg.scorer_pre_rmsnorm is False and res_leg.scorer_fp32_head is False

        res_leg_off = parse_args(
            [*BASE_ARGV, "--preset", "4m_nogru", "--no-scorer-pre-rmsnorm", "--no-scorer-fp32-head"]
        )
        _reconcile_resume_arch_flags(res_leg_off, {"arch": "4m_nogru"}, {}, resume_dir=empty_dir)
        assert res_leg_off.scorer_pre_rmsnorm is False and res_leg_off.scorer_fp32_head is False

        for bad_fl, tok in (
            ("--scorer-pre-rmsnorm", "scorer-pre-rmsnorm"),
            ("--scorer-fp32-head", "scorer-fp32-head"),
        ):
            res_leg_bad = parse_args([*BASE_ARGV, "--preset", "4m_nogru", bad_fl])
            _assert_val_err(
                tok,
                lambda rb=res_leg_bad: _reconcile_resume_arch_flags(
                    rb, {"arch": "4m_nogru"}, {}, resume_dir=empty_dir
                ),
            )

        # 6. `--new-stage` with explicit `--init-actor` defers omitted flags to init_actor metadata.
        ns_init_p = str(on_dir / "actor.latest.safetensors")
        res_ns = parse_args([*BASE_ARGV, "--preset", "4m_nogru", "--init-actor", ns_init_p])
        _reconcile_resume_arch_flags(
            res_ns,
            off_info["trainer_state"],
            off_info["meta"],
            resume_dir=off_dir,
            allow_critic_assign4x4_transition=True,
        )
        assert res_ns.scorer_pre_rmsnorm is None and res_ns.scorer_fp32_head is None


def test_league_anchor_compat_scorer_flags() -> None:
    """`_validate_league_anchor_cfg_compat` fails closed on scorer flag mismatch and passes match."""
    base_cfg = V72ModelConfig.from_preset("4m_nogru")
    base_np = params_to_numpy_f32(init_model_params(base_cfg, seed=41))
    cfgs = {
        (pr, fp): V72ModelConfig.from_preset(
            "4m_nogru", enable_scorer_pre_rmsnorm=pr, scorer_fp32_head=fp
        )
        for pr in (False, True)
        for fp in (False, True)
    }

    with tempfile.TemporaryDirectory(prefix="r12_rl_league_") as td:
        tmp = Path(td)
        paths: dict[tuple[bool, bool], Path] = {}
        for key, cfg in cfgs.items():
            p = tmp / f"anc_{int(key[0])}_{int(key[1])}.safetensors"
            save_safetensors_numpy(p, base_np, metadata={"arch": "4m_nogru"}, cfg=cfg)
            paths[key] = p

        # Alias key `scorer_pre_rmsnorm="true"` in anchor metadata must also be detected.
        p_alias = tmp / "anc_alias_pre.safetensors"
        save_safetensors_numpy(
            p_alias, base_np, metadata={"arch": "4m_nogru", "scorer_pre_rmsnorm": "true"}
        )

        for key, cfg in cfgs.items():
            _validate_league_anchor_cfg_compat(paths[key], cfg)
        _validate_league_anchor_cfg_compat(p_alias, cfgs[(True, False)])
        _assert_val_err(
            "enable_scorer_pre_rmsnorm",
            lambda: _validate_league_anchor_cfg_compat(p_alias, cfgs[(False, False)]),
        )

        for k_anc, p_anc in paths.items():
            for k_act, c_act in cfgs.items():
                if k_anc == k_act:
                    continue
                exp_field = (
                    "enable_scorer_pre_rmsnorm" if k_anc[0] != k_act[0] else "scorer_fp32_head"
                )
                try:
                    _validate_league_anchor_cfg_compat(p_anc, c_act)
                except ValueError as exc:
                    msg = str(exc)
                    assert exp_field in msg and "--eval-ref-ckpt" in msg, msg
                else:
                    raise AssertionError(
                        f"Expected mismatch ValueError for anchor={k_anc} vs actor={k_act}"
                    )


def test_startup_telemetry_banner_scorer_tags() -> None:
    """`log_startup_summary` prints `pre_rms=1` / `fp32_head=1` only when active."""
    args = parse_args([*BASE_ARGV, "--preset", "4m_nogru"])
    rl_cfg = V72RlConfig()
    privq_cfg = V72ModelConfig.from_preset("4m_nogru", is_priv_qcritic=True)
    for pre_rms, fp32_h in ((False, False), (True, False), (False, True), (True, True)):
        actor_cfg = V72ModelConfig.from_preset(
            "4m_nogru", enable_scorer_pre_rmsnorm=pre_rms, scorer_fp32_head=fp32_h
        )
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            log_startup_summary(
                args,
                rl_cfg,
                resolved_opt="adamw",
                kcfg="cpu-test",
                backend="xla",
                git_sha="deadbeef",
                actor_cfg=actor_cfg,
                privq_cfg=privq_cfg,
                privq_preset="4m_nogru",
            )
        txt = buf.getvalue()
        assert ("pre_rms=1" in txt) is pre_rms, f"pre_rms={pre_rms}: {txt}"
        assert ("fp32_head=1" in txt) is fp32_h, f"fp32_head={fp32_h}: {txt}"


def main() -> None:
    tests = (
        test_cli_parse_tristate_and_per_tile_fail_closed,
        test_init_actor_autosync_privq_isolation_and_conflict_fail_closed,
        test_ckpt_metadata_default_off_omission_and_bundle_resume_roundtrip,
        test_league_anchor_compat_scorer_flags,
        test_startup_telemetry_banner_scorer_tags,
    )
    t0 = time.perf_counter()
    for fn in tests:
        ts = time.perf_counter()
        fn()
        print(f"[PASS] {fn.__name__} ({time.perf_counter() - ts:.2f}s)", flush=True)
    print(f"ALL {len(tests)}/{len(tests)} tests PASSED in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
