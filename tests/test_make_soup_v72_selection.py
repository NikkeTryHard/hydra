from __future__ import annotations

try:
    from _make_soup_v72_common import (
        _REPO_ROOT,
        Path,
        _load_ckpt,
        _load_tpu_config_module,
        _make_meta,
        _write_ckpt,
        edm2_mod,
        json,
        np,
        pytest,
    )
except ModuleNotFoundError:
    from tests._make_soup_v72_common import (
        _REPO_ROOT,
        Path,
        _load_ckpt,
        _load_tpu_config_module,
        _make_meta,
        _write_ckpt,
        edm2_mod,
        json,
        np,
        pytest,
    )


def test_make_edm2_max_w_l2_and_dual_sigma_routing(tmp_path: Path) -> None:
    """Verify --max-w-l2 trust-region cap/warning and --dual-sigma body/head key coverage."""
    # 1. --max-w-l2 caps ||w||_2 <= 1.50 while preserving exact sum(w) == 1.0 and emitting warning.
    src_steps = [float(g) for g in range(320, 2561, 320) for _ in range(2)]
    src_sigmas = [0.05, 0.075] * 8
    w_cap, diag_cap = edm2_mod.solve_edm2_posthoc_weights(
        src_sigmas,
        [0.04, 0.10],
        src_steps=src_steps,
        max_w_l2=1.50,
    )
    np.testing.assert_allclose(np.sum(w_cap, axis=0), np.ones(2), atol=1e-9)
    assert diag_cap["weight_l2_capped"] == [True, False]
    assert diag_cap["weight_l2_norms"][0] <= 1.50 + 1e-7
    assert diag_cap["uncapped_weight_l2_norms"][0] > 1.50
    assert len(diag_cap["warnings"]) == 1

    # 2. Dual-sigma routing explicitly assigns final_norm.gamma & rec.* to w_body, heads to w_head.
    full_keys = [
        "stem.w",
        "event_gru.gru_wx",
        "layers.0.w_qgkv",
        "attnres.q.0",
        "rec.loop_emb.1",
        "final_norm.gamma",
        "scorer.w_out",
        "critic.w_sb1",
        "belief.w_b1_red5",
        "reading.w_opp_seat",
        "cand_target.w",
    ]
    body_keys, head_keys = edm2_mod.partition_dual_sigma_keys(full_keys)
    assert set(body_keys) == {
        "stem.w",
        "event_gru.gru_wx",
        "layers.0.w_qgkv",
        "attnres.q.0",
        "rec.loop_emb.1",
        "final_norm.gamma",
    }
    assert set(head_keys) == {
        "scorer.w_out",
        "critic.w_sb1",
        "belief.w_b1_red5",
        "reading.w_opp_seat",
        "cand_target.w",
    }
    with pytest.raises(ValueError, match="Unclassified"):
        edm2_mod.partition_dual_sigma_keys([*full_keys, "mystery_module.w"])

    # 3. End-to-end dual-sigma synthesis writes exact body/head blends and renorms critic.w_sb1.
    snaps: list[Path] = []
    sb_unit = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    sb_rot = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float32)
    for step_idx, gen in enumerate((640, 1280)):
        for sig_idx, sig in enumerate((0.05, 0.075)):
            s_str = edm2_mod.edm2_sigma_str(sig)
            v = float(step_idx * 10 + sig_idx + 1)
            sb = sb_unit if (step_idx + sig_idx) % 2 == 0 else sb_rot
            tensors = {
                "stem.w": np.full((4, 4), v, dtype=np.float32),
                "event_gru.gru_wx": np.full((4, 4), v, dtype=np.float32),
                "layers.0.w_qgkv": np.full((4, 4), v, dtype=np.float32),
                "attnres.q.0": np.full((4,), v, dtype=np.float32),
                "rec.loop_emb.1": np.full((4,), v, dtype=np.float32),
                "final_norm.gamma": np.full((4,), v, dtype=np.float32),
                "scorer.w_out": np.full((4,), v * 2.0, dtype=np.float32),
                "critic.w_sb1": sb,
                "belief.w_b1_red5": np.full((6, 4), v * 2.0, dtype=np.float32),
                "reading.w_opp_seat": np.full((4, 4), v * 2.0, dtype=np.float32),
                "cand_target.w": np.full((4, 4), v * 2.0, dtype=np.float32),
            }
            snaps.append(
                _write_ckpt(
                    tmp_path / f"actor.edm2_{s_str}.gen{gen:05d}.safetensors",
                    tensors,
                    _make_meta(
                        gen=gen,
                        total_decisions=gen * 65536,
                        ema_kind=f"edm2_{s_str}",
                        is_ema="true",
                        extra={"edm2_sigma_rel": f"{sig:g}"},
                    ),
                )
            )

    dual_out = tmp_path / "actor.edm2_dual_10_04.safetensors"
    rc = edm2_mod.main(
        [str(p) for p in snaps]
        + [
            "--target-sigmas",
            "0.10",
            "--out-dir",
            str(tmp_path),
            "--out-prefix",
            "actor.edm2_synth",
            "--dual-sigma",
            "0.10,0.04",
            "--dual-out",
            str(dual_out),
            "--max-w-l2",
            "1.50",
        ]
    )
    assert rc == 0
    assert (tmp_path / "actor.edm2_synth_010.safetensors").is_file()
    assert dual_out.is_file()

    d_tensors, d_meta = _load_ckpt(dual_out)
    assert d_meta["ema_kind"] == "edm2_dual_010_004"
    assert d_meta["soup_renorm_simbav2_rows"] == "true"
    w_body = np.asarray(json.loads(d_meta["edm2_body_weights"]), dtype=np.float64)
    w_head = np.asarray(json.loads(d_meta["edm2_head_weights"]), dtype=np.float64)
    assert np.linalg.norm(w_body) <= 1.50 + 1e-6
    assert np.linalg.norm(w_head) <= 1.50 + 1e-6
    vals = np.array([1.0, 2.0, 11.0, 12.0], dtype=np.float64)
    exp_body = float(np.dot(w_body, vals))
    exp_head = float(np.dot(w_head, vals * 2.0))
    np.testing.assert_allclose(d_tensors["final_norm.gamma"], exp_body, atol=1e-5)
    np.testing.assert_allclose(d_tensors["rec.loop_emb.1"], exp_body, atol=1e-5)
    np.testing.assert_allclose(d_tensors["scorer.w_out"], exp_head, atol=1e-5)
    np.testing.assert_allclose(d_tensors["cand_target.w"], exp_head, atol=1e-5)
    np.testing.assert_allclose(
        np.linalg.norm(d_tensors["critic.w_sb1"], axis=-1), np.ones(2), atol=1e-5
    )


def test_tpu_config_edm2_sigmas_vgrp_autodetect_and_train_wiring(tmp_path: Path) -> None:
    """Verify config.py EDM2/vgrp helpers and train_tpu_v72.py Soup-P1-1/P1-2/OPD-P1-8 fixes."""
    cfg_mod = _load_tpu_config_module()

    assert cfg_mod.edm2_key_for_sigma(0.03) == "edm2_003"
    assert cfg_mod.edm2_key_for_sigma(0.05) == "edm2_005"
    assert cfg_mod.edm2_key_for_sigma(0.075) == "edm2_0075"
    assert cfg_mod.edm2_key_for_sigma(0.10) == "edm2_010"

    assert cfg_mod.parse_edm2_sigmas("0.05,0.10") == (0.05, 0.10)
    assert cfg_mod.parse_edm2_sigmas("0.03, 0.075") == (0.03, 0.075)
    with pytest.raises(ValueError, match="exactly 2"):
        cfg_mod.parse_edm2_sigmas("0.03,0.05,0.10", expected_count=2)
    with pytest.raises(ValueError, match="distinct"):
        cfg_mod.parse_edm2_sigmas("0.05,0.05", expected_count=2)
    with pytest.raises(ValueError, match="sqrt"):
        cfg_mod.parse_edm2_sigmas("0.05,0.35", expected_count=2)

    rl_cfg = cfg_mod.V72RlConfig(enable_edm2_ema=True, edm2_sigmas=(0.03, 0.075))
    assert rl_cfg.edm2_sigmas == (0.03, 0.075)
    with pytest.raises(ValueError, match="exactly 2"):
        cfg_mod.V72RlConfig(enable_edm2_ema=True, edm2_sigmas=(0.03, 0.05, 0.10))

    # V_GRP auto-detection precedence for 21m vs 14m vs hybrid_4ply.
    repo = tmp_path / "repo"
    colab_assets = tmp_path / "colab_assets"
    v72_assets = repo / "v7" / "v7.2" / "assets"
    v71_assets = repo / "v7" / "v7.1" / "assets"
    colab_assets.mkdir(parents=True)
    v72_assets.mkdir(parents=True)
    v71_assets.mkdir(parents=True)

    (v71_assets / "grp_v71.bin").write_bytes(b"v71")
    # Without any H3GRP2 binary: non-hybrid falls back to grp_v71.bin; hybrid_4ply NEVER does.
    assert cfg_mod.resolve_default_vgrp_ckpt(
        preset="21m", opd_mode="off", repo_root=repo, colab_assets_dir=colab_assets
    ) == str(v71_assets / "grp_v71.bin")
    assert (
        cfg_mod.resolve_default_vgrp_ckpt(
            preset="21m", opd_mode="hybrid_4ply", repo_root=repo, colab_assets_dir=colab_assets
        )
        == ""
    )

    # With legacy vgrp_h3grp2.bin present: 21m falls back to it if v2_21m_s1 is absent.
    (v72_assets / "vgrp_h3grp2.bin").write_bytes(b"v2_14m")
    assert cfg_mod.resolve_default_vgrp_ckpt(
        preset="21m", opd_mode="hybrid_4ply", repo_root=repo, colab_assets_dir=colab_assets
    ) == str(v72_assets / "vgrp_h3grp2.bin")

    # With vgrp_h3grp2_v2_21m_s1.bin in repo: 21m picks it BEFORE vgrp_h3grp2.bin; 14m keeps legacy.
    (v72_assets / "vgrp_h3grp2_v2_21m_s1.bin").write_bytes(b"v2_21m")
    assert cfg_mod.resolve_default_vgrp_ckpt(
        preset="21m", opd_mode="hybrid_4ply", repo_root=repo, colab_assets_dir=colab_assets
    ) == str(v72_assets / "vgrp_h3grp2_v2_21m_s1.bin")
    assert cfg_mod.resolve_default_vgrp_ckpt(
        preset="14m", opd_mode="hybrid_4ply", repo_root=repo, colab_assets_dir=colab_assets
    ) == str(v72_assets / "vgrp_h3grp2.bin")

    # /content/assets/ takes precedence over repo v7/v7.2/assets/ for 21m.
    (colab_assets / "vgrp_h3grp2_v2_21m_s1.bin").write_bytes(b"colab_v2_21m")
    assert cfg_mod.resolve_default_vgrp_ckpt(
        preset="21m", opd_mode="hybrid_4ply", repo_root=repo, colab_assets_dir=colab_assets
    ) == str(colab_assets / "vgrp_h3grp2_v2_21m_s1.bin")

    # Source-level wiring verification on cli/train_rl (runs without safetensors installed).
    train_rl_dir = _REPO_ROOT / "hydra3_tpu" / "hydra3_tpu" / "cli" / "train_rl"
    train_src = "\n".join(
        path.read_text(encoding="utf-8") for path in sorted(train_rl_dir.glob("*.py"))
    )
    assert '"--edm2-sigmas"' in train_src
    assert "actor.latest.{tag}.safetensors" in train_src
    assert "soup_actor_p = state.actor" in train_src
    assert "resolve_default_vgrp_ckpt(" in train_src
    assert 'edm2_meta["edm2_sigma_rel"]' in train_src
