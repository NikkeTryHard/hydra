from __future__ import annotations

try:
    from _v80b_per_tile_readout_common import (
        READOUT_MODE_EDIT,
        READOUT_MODE_PER_TILE,
        Path,
        V72ModelConfig,
        _load_module_from_path,
        init_model_params,
        save_safetensors_params,
        tarfile,
        tempfile,
    )
except ModuleNotFoundError:
    from tests._v80b_per_tile_readout_common import (
        READOUT_MODE_EDIT,
        READOUT_MODE_PER_TILE,
        Path,
        V72ModelConfig,
        _load_module_from_path,
        init_model_params,
        save_safetensors_params,
        tarfile,
        tempfile,
    )


def test_cli_parsing_and_bootstrap_with_bc() -> None:
    """Verify CLI flags on `train_bc_tpu_v72.py`, `train_tpu_v72.py`, and `bootstrap_v8_tpu.py`."""
    bc_mod = _load_module_from_path(
        "_train_bc_tpu_v72_test", "hydra3_tpu/scripts/train_bc_tpu_v72.py"
    )
    rl_mod = _load_module_from_path("_train_tpu_v72_test", "hydra3_tpu/scripts/train_tpu_v72.py")
    boot_mod = _load_module_from_path("_bootstrap_v8_tpu_test", "v8/infra/bootstrap_v8_tpu.py")

    # 1. train_bc_tpu_v72.py CLI flags + build_model_configs + metadata + augment_mode fallback.
    bc_def = bc_mod.parse_args([])
    assert bc_def.readout_mode == READOUT_MODE_EDIT
    assert bc_def.readout_tile_slots == 20
    assert bc_def.augment_mode == 0

    bc_pt = bc_mod.parse_args(
        [
            "--preset",
            "5m_clean",
            "--wire-version",
            "7",
            "--readout-mode",
            "per_tile",
            "--readout-tile-slots",
            "16",
            "--augment-mode",
            "2",
        ]
    )
    assert bc_pt.readout_mode == READOUT_MODE_PER_TILE
    assert bc_pt.readout_tile_slots == 16
    assert bc_pt.augment_mode == 2

    a_cfg, q_cfg = bc_mod.build_model_configs(
        preset=bc_pt.preset,
        critic_preset=bc_pt.critic_preset,
        wire_version=bc_pt.wire_version,
        readout_mode=bc_pt.readout_mode,
        readout_tile_slots=bc_pt.readout_tile_slots,
    )
    assert a_cfg.uses_per_tile_readout is True
    assert a_cfg.readout_tile_slots == 16
    assert a_cfg.enable_cand_direct is False
    assert q_cfg.is_priv_qcritic is True
    assert q_cfg.uses_per_tile_readout is False

    bc_train_cfg = bc_mod.BcTrainConfig(preset="5m_clean", wire_version=7)
    a_meta = bc_mod.build_bc_ckpt_metadata(
        cfg=a_cfg,
        bc_cfg=bc_train_cfg,
        git_sha="deadbeef",
        step=10,
        total_decisions=1000,
        is_ema=True,
        ema_kind="ema",
    )
    q_meta = bc_mod.build_bc_ckpt_metadata(
        cfg=q_cfg,
        bc_cfg=bc_train_cfg,
        git_sha="deadbeef",
        step=10,
        total_decisions=1000,
        is_ema=True,
        ema_kind="ema",
    )
    assert a_meta["readout_mode"] == READOUT_MODE_PER_TILE
    assert a_meta["readout_tile_slots"] == "16"
    assert "readout_mode" not in q_meta

    try:
        bc_mod.parse_args(["--readout-mode", "per_tile", "--cand-target-weight", "0.1"])
        raise AssertionError(
            "Expected ValueError for BC --cand-target-weight > 0 + --readout-mode per_tile"
        )
    except ValueError:
        pass

    class _ModernPrefetcher:
        def __init__(self, *, is_val: bool = False, augment_mode: int = 0) -> None:
            self.is_val = is_val
            self.augment_mode = augment_mode

    class _LegacyPrefetcher:
        def __init__(self, *, is_val: bool = False) -> None:
            self.is_val = is_val

    pf_mod = bc_mod.create_bc_train_prefetcher(_ModernPrefetcher, is_val=False, augment_mode=2)
    assert pf_mod.augment_mode == 2

    pf_leg = bc_mod.create_bc_train_prefetcher(_LegacyPrefetcher, is_val=False, augment_mode=0)
    assert pf_leg.is_val is False

    try:
        bc_mod.create_bc_train_prefetcher(_LegacyPrefetcher, is_val=False, augment_mode=1)
        raise AssertionError("Expected RuntimeError when augment_mode > 0 on legacy prefetcher")
    except RuntimeError:
        pass

    try:
        bc_mod.create_bc_train_prefetcher(_ModernPrefetcher, is_val=True, augment_mode=1)
        raise AssertionError("Expected ValueError when is_val=True and augment_mode > 0")
    except ValueError:
        pass

    # 2. train_tpu_v72.py CLI flags + auto-infer from --init-actor + scratch override + resume.
    rl_base_argv = ["--tables-dir", "mahcu/assets", "--out-dir", "/tmp/out_rl_test"]
    rl_def = rl_mod.parse_args(rl_base_argv)
    assert rl_def.readout_mode == "auto"
    assert rl_def.readout_tile_slots == 20
    assert rl_mod.resolve_actor_readout_cfg(rl_def, init_actor_path="") == (READOUT_MODE_EDIT, 20)

    rl_scratch_pt = rl_mod.parse_args(
        [
            *rl_base_argv,
            "--from-scratch",
            "--readout-mode",
            "per_tile",
            "--readout-tile-slots",
            "16",
        ]
    )
    assert rl_mod.resolve_actor_readout_cfg(rl_scratch_pt, init_actor_path="") == (
        READOUT_MODE_PER_TILE,
        16,
    )

    try:
        rl_mod.parse_args(
            [
                *rl_base_argv,
                "--wire-version",
                "7",
                "--cand-direct",
                "--readout-mode",
                "per_tile",
            ]
        )
        raise AssertionError("Expected ValueError for --cand-direct + --readout-mode per_tile")
    except ValueError:
        pass

    try:
        rl_mod.parse_args(
            [
                *rl_base_argv,
                "--readout-mode",
                "per_tile",
                "--cand-target-weight",
                "0.1",
            ]
        )
        raise AssertionError(
            "Expected ValueError for RL --cand-target-weight > 0 + --readout-mode per_tile"
        )
    except ValueError:
        pass

    try:
        rl_mod.parse_args(
            [
                *rl_base_argv,
                "--readout-mode",
                "per_tile",
                "--actor-qpub-rank4-weight",
                "0.05",
            ]
        )
        raise AssertionError(
            "Expected ValueError for RL --actor-qpub-rank4-weight > 0 + --readout-mode per_tile"
        )
    except ValueError:
        pass

    rl_hlg0 = rl_mod.parse_args([*rl_base_argv, "--hlgauss-weight", "0.0"])
    assert rl_hlg0.hlgauss_weight == 0.0
    try:
        rl_mod.parse_args([*rl_base_argv, "--hlgauss-weight", "-0.1"])
        raise AssertionError("Expected ValueError for negative --hlgauss-weight")
    except ValueError:
        pass

    with tempfile.TemporaryDirectory() as td:
        pt_cfg = V72ModelConfig.from_preset(
            "5m_clean", readout_mode=READOUT_MODE_PER_TILE, readout_tile_slots=16
        )
        ed_cfg = V72ModelConfig.from_preset("5m_clean")
        pt_ckpt = Path(td) / "actor_pt_k16.safetensors"
        ed_ckpt = Path(td) / "actor_edit.safetensors"
        save_safetensors_params(pt_ckpt, init_model_params(pt_cfg, seed=1), cfg=pt_cfg)
        save_safetensors_params(ed_ckpt, init_model_params(ed_cfg, seed=2), cfg=ed_cfg)

        assert rl_mod.resolve_actor_readout_cfg(rl_def, init_actor_path=str(pt_ckpt)) == (
            READOUT_MODE_PER_TILE,
            16,
        )
        assert rl_mod.resolve_actor_readout_cfg(rl_def, init_actor_path=str(ed_ckpt)) == (
            READOUT_MODE_EDIT,
            20,
        )

        rl_conflict = rl_mod.parse_args([*rl_base_argv, "--readout-tile-slots", "20"])
        try:
            rl_mod.resolve_actor_readout_cfg(rl_conflict, init_actor_path=str(pt_ckpt))
            raise AssertionError("Expected ValueError on explicit readout_tile_slots conflict")
        except ValueError:
            pass

        rl_auto_ct = rl_mod.parse_args([*rl_base_argv, "--cand-target-weight", "0.1"])
        assert rl_mod.resolve_actor_readout_cfg(rl_auto_ct, init_actor_path=str(ed_ckpt)) == (
            READOUT_MODE_EDIT,
            20,
        )
        try:
            rl_mod.resolve_actor_readout_cfg(rl_auto_ct, init_actor_path=str(pt_ckpt))
            raise AssertionError(
                "Expected ValueError when auto-resolved per_tile combines with --cand-target-weight > 0"
            )
        except ValueError:
            pass

        rl_auto_qpub = rl_mod.parse_args([*rl_base_argv, "--actor-qpub-rank4-weight", "0.05"])
        assert rl_mod.resolve_actor_readout_cfg(rl_auto_qpub, init_actor_path=str(ed_ckpt)) == (
            READOUT_MODE_EDIT,
            20,
        )
        try:
            rl_mod.resolve_actor_readout_cfg(rl_auto_qpub, init_actor_path=str(pt_ckpt))
            raise AssertionError(
                "Expected ValueError when auto-resolved per_tile combines with --actor-qpub-rank4-weight > 0"
            )
        except ValueError:
            pass

    rl_res = rl_mod.parse_args(rl_base_argv)
    rl_mod._reconcile_resume_arch_flags(
        rl_res,
        {"readout_mode": READOUT_MODE_PER_TILE, "readout_tile_slots": 16},
        {},
        resume_dir="/tmp/resume_test",
    )
    assert rl_res.readout_mode == READOUT_MODE_PER_TILE
    assert rl_res.readout_tile_slots == 16

    rl_meta_pt = rl_mod._build_ckpt_metadata(
        git_sha="deadbeef",
        preset="5m_clean",
        backend="xla",
        is_ema=True,
        ema_kind="ema",
        gen=1,
        total_decisions=1024,
        opt_mode="adamw",
        use_muon=False,
        **rl_mod._cfg_meta_flags(a_cfg),
    )
    assert rl_meta_pt["readout_mode"] == READOUT_MODE_PER_TILE
    assert rl_meta_pt["readout_tile_slots"] == "16"

    rl_meta_q = rl_mod._build_ckpt_metadata(
        git_sha="deadbeef",
        preset="5m_clean",
        backend="xla",
        is_ema=True,
        ema_kind="ema",
        gen=1,
        total_decisions=1024,
        opt_mode="adamw",
        use_muon=False,
        **rl_mod._cfg_meta_flags(q_cfg),
    )
    assert "readout_mode" not in rl_meta_q

    # 3. bootstrap_v8_tpu.py --with-bc CLI, remote script syntax, and tarball contents.
    b_def = boot_mod.parse_args([])
    assert b_def.with_bc is False
    b_bc = boot_mod.parse_args(["--with-bc", "--code-only"])
    assert b_bc.with_bc is True and b_bc.code_only is True

    script_def = boot_mod._build_remote_script(git_sha="abc1234", with_bc=False)
    script_bc = boot_mod._build_remote_script(git_sha="abc1234", with_bc=True)
    compile(script_def, "<bootstrap_default>", "exec")
    compile(script_bc, "<bootstrap_with_bc>", "exec")
    assert "HYDRA3_TPU_ENABLE_BC_RUST" not in script_def
    assert "cargo build" not in script_def
    assert "-DHYDRA3_TPU_ENABLE_BC_RUST=ON" in script_bc
    assert 'RUSTFLAGS"] = "-C target-cpu=native"' in script_bc
    assert "sh.rustup.rs" in script_bc
    assert "test_mahcu_tpu_bc_host" in script_bc

    with tempfile.TemporaryDirectory() as td:
        tar_def = Path(td) / "def.tar.gz"
        tar_bc = Path(td) / "bc.tar.gz"
        n_def = boot_mod._make_code_tarball(tar_def, with_bc=False)
        n_bc = boot_mod._make_code_tarball(tar_bc, with_bc=True)
        assert n_bc > n_def
        with tarfile.open(tar_def, "r:gz") as tf_d:
            names_def = set(tf_d.getnames())
        with tarfile.open(tar_bc, "r:gz") as tf_b:
            names_bc = set(tf_b.getnames())
        assert not any(n.startswith("native/bc/") for n in names_def)
        assert "native/bc/Cargo.toml" in names_bc
        assert "hydra3_cpp/include/hydra3/hydra3_bc.h" in names_bc
        assert "hydra3_cpp/src/v72_bc_state_bridge.hpp" in names_bc
        assert "hydra3_cpp/src/v72_bc_state_bridge.cpp" in names_bc
        assert not any(n.startswith("native/bc/target/") for n in names_bc)
