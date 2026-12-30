"""Fast CPU unit tests for Stage-3 model soup, post-hoc EDM2 synthesis, and vgrp/EDM2 config."""

from __future__ import annotations

try:
    from _make_soup_v72_common import (
        _SCRIPTS_DIR,
        Path,
        _load_ckpt,
        _make_meta,
        _write_ckpt,
        edm2_mod,
        json,
        math,
        np,
        pytest,
        soup_mod,
        sys,
    )
except ModuleNotFoundError:
    from tests._make_soup_v72_common import (
        _SCRIPTS_DIR,
        Path,
        _load_ckpt,
        _make_meta,
        _write_ckpt,
        edm2_mod,
        json,
        math,
        np,
        pytest,
        soup_mod,
        sys,
    )


def test_basin_step_delta_cos_turning_pass_vs_linear_fail(tmp_path: Path) -> None:
    """Orthogonal/turning steps pass (<0.35) while linear climb fails (~1.0), despite raw_cos~1."""
    base = np.full((16,), 100.0, dtype=np.float32)
    e0 = np.zeros((16,), dtype=np.float32)
    e1 = np.zeros((16,), dtype=np.float32)
    e2 = np.zeros((16,), dtype=np.float32)
    e0[0] = 1.0
    e1[1] = 1.0
    e2[2] = 1.0

    # Turning / orthogonal trajectory in a settled basin: consecutive step deltas are orthogonal.
    turn_pts = [
        base,
        base + 0.5 * e0,
        base + 0.5 * e0 + 0.5 * e1,
        base + 0.5 * e0 + 0.5 * e1 + 0.5 * e2,
    ]
    turn_paths = [
        _write_ckpt(
            tmp_path / f"turn_gen{100 + 20 * i:04d}.safetensors",
            {"w": pt},
            _make_meta(gen=100 + 20 * i),
        )
        for i, pt in enumerate(turn_pts)
    ]
    # Pass out of order to verify chronological gen sorting.
    turn_diag = soup_mod.compute_basin_diagnostics(
        [turn_paths[2], turn_paths[0], turn_paths[3], turn_paths[1]]
    )
    assert turn_diag["ordered_gens"] == [100, 120, 140, 160]
    assert turn_diag["status"] == "PASS"
    assert turn_diag["basin_gate_passed"] is True
    assert turn_diag["warning"] is None
    assert len(turn_diag["step_delta_cos_values"]) == 2
    assert abs(turn_diag["mean_step_delta_cos"]) < 1.0e-5
    assert abs(turn_diag["min_step_delta_cos"]) < 1.0e-5
    assert abs(turn_diag["max_step_delta_cos"]) < 1.0e-5
    # Raw parameter cosine stays near 1.0, proving why raw cosine could not gate the basin.
    assert all(row["raw_param_cos"] > 0.999 for row in turn_diag["pairs"])

    # Arrow-straight uphill trajectory: consecutive step deltas point in the same direction (~1.0).
    line_paths = [
        _write_ckpt(
            tmp_path / f"line_gen{200 + 20 * i:04d}.safetensors",
            {"w": base + float(i) * 0.5 * e0},
            _make_meta(gen=200 + 20 * i),
        )
        for i in range(4)
    ]
    line_diag = soup_mod.compute_basin_diagnostics(line_paths)
    assert line_diag["status"] == "FAIL"
    assert line_diag["basin_gate_passed"] is False
    assert line_diag["warning"] is not None
    assert line_diag["mean_step_delta_cos"] > 0.999
    assert all(row["raw_param_cos"] > 0.999 for row in line_diag["pairs"])

    # CLI --require-basin-gate passes on turning trajectory and aborts on linear trajectory.
    assert soup_mod.main([str(p) for p in turn_paths] + ["--dry-run", "--require-basin-gate"]) == 0
    with pytest.raises(SystemExit):
        soup_mod.main([str(p) for p in line_paths] + ["--dry-run", "--require-basin-gate"])


def test_basin_diagnostics_insufficient_and_zero_step_fail(tmp_path: Path) -> None:
    """Basin gate fails with clear status/warning for <3 checkpoints or identical steps."""
    c0 = _write_ckpt(tmp_path / "c0.safetensors", {"w": np.ones(8)}, _make_meta(gen=10))
    c1 = _write_ckpt(tmp_path / "c1.safetensors", {"w": np.ones(8) * 1.1}, _make_meta(gen=20))
    diag2 = soup_mod.compute_basin_diagnostics([c0, c1])
    assert diag2["status"] == "INSUFFICIENT_CHECKPOINTS"
    assert diag2["basin_gate_passed"] is False
    assert diag2["mean_step_delta_cos"] is None
    assert diag2["step_delta_cos_values"] == []
    assert diag2["warning"] is not None and ">= 3" in diag2["warning"]

    c2_dup = _write_ckpt(tmp_path / "c2.safetensors", {"w": np.ones(8) * 1.1}, _make_meta(gen=30))
    diag_dup = soup_mod.compute_basin_diagnostics([c0, c1, c2_dup])
    assert diag_dup["status"] == "FAIL"
    assert diag_dup["basin_gate_passed"] is False
    assert diag_dup["warning"] is not None and "Zero parameter movement" in diag_dup["warning"]


def test_strict_metadata_validation_and_anchor_meta_preservation(tmp_path: Path) -> None:
    """Reject missing keys on any candidate, ema_kind mismatches, eval_ema; keep metas[0]."""
    c_anchor = _write_ckpt(
        tmp_path / "actor.latest.gen0100.safetensors",
        {"w": np.array([1.0, 2.0], dtype=np.float32)},
        _make_meta(gen=100, git_sha="anchor_sha_0", ema_kind="latest", is_ema="false"),
    )
    c_second = _write_ckpt(
        tmp_path / "actor.latest.gen0120.safetensors",
        {"w": np.array([3.0, 4.0], dtype=np.float32)},
        _make_meta(gen=120, git_sha="second_sha_1", ema_kind="latest", is_ema="false"),
    )

    # Missing required COMPAT_META_KEYS on paths[0] must fail (never silently skipped).
    bad_first_meta = _make_meta(gen=100)
    bad_first_meta.pop("wire_version")
    c_missing_first = _write_ckpt(
        tmp_path / "missing_first.safetensors",
        {"w": np.array([1.0, 2.0], dtype=np.float32)},
        bad_first_meta,
    )
    with pytest.raises(ValueError, match="wire_version"):
        soup_mod.validate_v72_candidates([c_missing_first, c_second])

    # Empty required COMPAT_META_KEYS on paths[1] must also fail.
    bad_second_meta = _make_meta(gen=120)
    bad_second_meta["wire_features_v2"] = ""
    c_empty_second = _write_ckpt(
        tmp_path / "empty_second.safetensors",
        {"w": np.array([3.0, 4.0], dtype=np.float32)},
        bad_second_meta,
    )
    with pytest.raises(ValueError, match="wire_features_v2"):
        soup_mod.validate_v72_candidates([c_anchor, c_empty_second])

    # Mismatched ema_kind rejected by default, allowed with allow_mixed_ema=True.
    c_train_ema = _write_ckpt(
        tmp_path / "train_ema.safetensors",
        {"w": np.array([3.0, 4.0], dtype=np.float32)},
        _make_meta(gen=120, ema_kind="train_ema", is_ema="true"),
    )
    with pytest.raises(ValueError, match="ema_kind"):
        soup_mod.validate_v72_candidates([c_anchor, c_train_ema])
    soup_mod.validate_v72_candidates([c_anchor, c_train_ema], allow_mixed_ema=True)

    # eval_ema rejected by default, allowed only with allow_eval_ema=True.
    c_eval1 = _write_ckpt(
        tmp_path / "eval1.safetensors",
        {"w": np.array([1.0, 2.0], dtype=np.float32)},
        _make_meta(gen=100, ema_kind="eval_ema", is_ema="true"),
    )
    c_eval2 = _write_ckpt(
        tmp_path / "eval2.safetensors",
        {"w": np.array([3.0, 4.0], dtype=np.float32)},
        _make_meta(gen=120, ema_kind="eval_ema", is_ema="true"),
    )
    with pytest.raises(ValueError, match="eval_ema"):
        soup_mod.validate_v72_candidates([c_eval1, c_eval2])
    soup_mod.validate_v72_candidates([c_eval1, c_eval2], allow_eval_ema=True)

    # Averaging preserves PRESERVE_META_KEYS from metas[0] (anchor), never metas[-1], strips canary.
    out_p = tmp_path / "out_uniform.safetensors"
    soup_mod.average_v72_checkpoints([c_anchor, c_second], out_p)
    out_tensors, out_meta = _load_ckpt(out_p)
    np.testing.assert_allclose(out_tensors["w"], np.array([2.0, 3.0], dtype=np.float32), atol=1e-6)
    assert out_meta["git_sha"] == "anchor_sha_0"
    assert "canary_logit_hash" not in out_meta
    assert out_meta["ema_kind"] == "soup_uniform"
    assert out_meta["is_ema"] == "true"


def test_allow_negative_weights_and_simbav2_renorm(tmp_path: Path) -> None:
    """Negative weights require opt-in + affine sum==1; PrivQ auto-renorms SimBaV2 rows."""
    a_t = {"w": np.array([10.0, 20.0], dtype=np.float32)}
    b_t = {"w": np.array([4.0, 8.0], dtype=np.float32)}
    c_a = _write_ckpt(tmp_path / "a.safetensors", a_t, _make_meta(gen=100))
    c_b = _write_ckpt(tmp_path / "b.safetensors", b_t, _make_meta(gen=100))

    with pytest.raises(ValueError, match="non-negative"):
        soup_mod.average_v72_checkpoints(
            [c_a, c_b], tmp_path / "neg_fail.safetensors", weights=[1.5, -0.5]
        )

    with pytest.raises(ValueError, match=r"sum to 1\.0"):
        soup_mod.average_v72_checkpoints(
            [c_a, c_b],
            tmp_path / "neg_bad_sum.safetensors",
            weights=[1.5, -0.4],
            allow_negative_weights=True,
        )

    out_neg = tmp_path / "neg_ok.safetensors"
    soup_mod.average_v72_checkpoints(
        [c_a, c_b],
        out_neg,
        weights=[1.5, -0.5],
        allow_negative_weights=True,
    )
    t_neg, _ = _load_ckpt(out_neg)
    np.testing.assert_allclose(t_neg["w"], np.array([13.0, 26.0], dtype=np.float32), atol=1e-6)

    # PrivQ checkpoints containing scorer.w_q_rank4 + critic.w_sb1/w_sb2 auto-renorm rows to unit L2.
    sb_a = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    sb_b = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float32)
    pq_a = _write_ckpt(
        tmp_path / "pq_a.safetensors",
        {"scorer.w_q_rank4": np.ones((4, 4)), "critic.w_sb1": sb_a, "critic.w_sb2": sb_a},
        _make_meta(gen=100, ema_kind="privq_ema", is_ema="true"),
    )
    pq_b = _write_ckpt(
        tmp_path / "pq_b.safetensors",
        {"scorer.w_q_rank4": np.ones((4, 4)), "critic.w_sb1": sb_b, "critic.w_sb2": sb_b},
        _make_meta(gen=120, ema_kind="privq_ema", is_ema="true"),
    )
    pq_out = tmp_path / "pq_soup.safetensors"
    soup_mod.average_v72_checkpoints([pq_a, pq_b], pq_out)
    pq_t, pq_meta = _load_ckpt(pq_out)
    assert pq_meta.get("soup_renorm_simbav2_rows") == "true"
    for k in ("critic.w_sb1", "critic.w_sb2"):
        norms = np.linalg.norm(pq_t[k], axis=-1)
        np.testing.assert_allclose(norms, np.ones_like(norms), atol=1e-5)

    # M4c Actor checkpoints with non-zero ActorVH critic.w_sb1/w_sb2 auto-renorm rows to unit L2.
    act_a = _write_ckpt(
        tmp_path / "act_a.safetensors",
        {"critic.w_sb1": sb_a, "critic.w_sb2": sb_a},
        _make_meta(gen=100, ema_kind="latest", is_ema="false"),
    )
    act_b = _write_ckpt(
        tmp_path / "act_b.safetensors",
        {"critic.w_sb1": sb_b, "critic.w_sb2": sb_b},
        _make_meta(gen=120, ema_kind="latest", is_ema="false"),
    )
    act_out = tmp_path / "act_soup.safetensors"
    soup_mod.average_v72_checkpoints([act_a, act_b], act_out)
    act_t, act_meta = _load_ckpt(act_out)
    assert act_meta.get("soup_renorm_simbav2_rows") == "true"
    for k in ("critic.w_sb1", "critic.w_sb2"):
        norms = np.linalg.norm(act_t[k], axis=-1)
        np.testing.assert_allclose(norms, np.ones_like(norms), atol=1e-5)

    # Explicit renorm_simbav2_rows=False skips unit-sphere re-projection.
    act_raw_out = tmp_path / "act_soup_raw.safetensors"
    soup_mod.average_v72_checkpoints([act_a, act_b], act_raw_out, renorm_simbav2_rows=False)
    act_raw_t, act_raw_meta = _load_ckpt(act_raw_out)
    assert "soup_renorm_simbav2_rows" not in act_raw_meta
    np.testing.assert_allclose(act_raw_t["critic.w_sb1"], 0.5 * (sb_a + sb_b), atol=1e-6)

    # All-zero critic.w_sb1 (disabled ActorVH) does NOT trigger auto-renorm.
    zero_sb = np.zeros_like(sb_a)
    z_a = _write_ckpt(
        tmp_path / "z_a.safetensors",
        {"critic.w_sb1": zero_sb},
        _make_meta(gen=100, ema_kind="latest", is_ema="false"),
    )
    z_b = _write_ckpt(
        tmp_path / "z_b.safetensors",
        {"critic.w_sb1": zero_sb},
        _make_meta(gen=120, ema_kind="latest", is_ema="false"),
    )
    z_out = tmp_path / "z_soup.safetensors"
    soup_mod.average_v72_checkpoints([z_a, z_b], z_out)
    z_t, z_meta = _load_ckpt(z_out)
    assert "soup_renorm_simbav2_rows" not in z_meta
    np.testing.assert_array_equal(z_t["critic.w_sb1"], zero_sb)


def test_cuda_and_tpu_boolean_metadata_normalization(tmp_path: Path) -> None:
    """CUDA '1'/'0' and TPU 'true'/'false' bools match across COMPAT_META_KEYS and EMA_META_KEYS."""
    cuda_meta = _make_meta(
        gen=100,
        ema_kind="edm2_0075",
        is_ema="1",
        extra={
            "backend": "cuda",
            "privq_factorization_a": "1",
            "wire_features_v2": "1",
            "enable_event_gru": "1",
            "enable_s3_equiv": "1",
            "directed_graph_bias": "1",
            "enable_boardmix": "0",
            "enable_cand_direct": "1",
        },
    )
    tpu_meta = _make_meta(
        gen=120,
        ema_kind="edm2_0075",
        is_ema="true",
        extra={
            "backend": "tier2",
            "privq_factorization_a": "true",
            "wire_features_v2": "true",
            "enable_event_gru": "true",
            "enable_s3_equiv": "true",
            "directed_graph_bias": "true",
            "enable_boardmix": "false",
            "enable_cand_direct": "true",
        },
    )
    c_cuda = _write_ckpt(tmp_path / "cuda.safetensors", {"w": np.array([1.0, 3.0])}, cuda_meta)
    c_tpu = _write_ckpt(tmp_path / "tpu.safetensors", {"w": np.array([3.0, 5.0])}, tpu_meta)

    metas, _ = soup_mod.validate_v72_candidates([c_cuda, c_tpu])
    assert len(metas) == 2

    out_p = tmp_path / "cross_backend_soup.safetensors"
    soup_mod.average_v72_checkpoints([c_cuda, c_tpu], out_p)
    out_t, out_m = _load_ckpt(out_p)
    np.testing.assert_allclose(out_t["w"], np.array([2.0, 4.0], dtype=np.float32), atol=1e-6)
    assert out_m["privq_factorization_a"] == "true"
    assert out_m["enable_boardmix"] == "false"
    assert out_m["is_ema"] == "true"

    # Genuine bool mismatch on is_ema ('0' vs 'true') MUST still fail when allow_mixed_ema=False.
    false_meta = dict(cuda_meta)
    false_meta["is_ema"] = "0"
    c_false = _write_ckpt(
        tmp_path / "cuda_non_ema.safetensors",
        {"w": np.array([3.0, 5.0])},
        false_meta,
    )
    with pytest.raises(ValueError, match="is_ema"):
        soup_mod.validate_v72_candidates([c_cuda, c_false])


def test_greedy_soup_work_dir_cleanup_and_min_gain_default(tmp_path: Path) -> None:
    """Greedy soup cleans all trial_step_*.safetensors, defaults min_gain=0.35, preserves anchor."""
    # Individual scores will be derived deterministically from tensor mean * 10:
    # c_best: mean=1.0 -> score=10.0; c_mid: mean=0.8 -> trial mean=0.9 -> score=10.2 (+0.20 < 0.35)
    # c_boost: mean=0.6 -> trial mean=0.8 -> score=10.5 (+0.50 >= 0.35)
    c_best = _write_ckpt(
        tmp_path / "c_best.safetensors",
        {"w": np.array([1.0], dtype=np.float32)},
        _make_meta(gen=100, git_sha="best_anchor_sha"),
    )
    c_mid = _write_ckpt(
        tmp_path / "c_mid.safetensors",
        {"w": np.array([0.8], dtype=np.float32)},
        _make_meta(gen=120, git_sha="mid_sha"),
    )
    c_boost = _write_ckpt(
        tmp_path / "c_boost.safetensors",
        {"w": np.array([0.6], dtype=np.float32)},
        _make_meta(gen=140, git_sha="boost_sha"),
    )

    eval_script = tmp_path / "mock_eval.py"
    eval_script.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(_SCRIPTS_DIR)!r})\n"
        "from _common.safetensors_io import read_safetensors_header, read_tensor_f32\n"
        "ckpt = Path(sys.argv[1])\n"
        "jout = Path(sys.argv[2])\n"
        "info, _meta, base = read_safetensors_header(ckpt)\n"
        "with ckpt.open('rb') as fh:\n"
        "    val = float(read_tensor_f32(fh, base, info['w'], 'w', ckpt)[0])\n"
        "# Map exact checkpoint values to controlled PL120 scores\n"
        "if ckpt.name == 'c_best.safetensors': score = 10.0\n"
        "elif ckpt.name == 'c_mid.safetensors': score = 9.5\n"
        "elif ckpt.name == 'c_boost.safetensors': score = 9.0\n"
        "elif abs(val - 0.9) < 1e-4: score = 10.20\n"
        "elif abs(val - 0.8) < 1e-4: score = 10.50\n"
        "else: score = 10.10\n"
        "jout.write_text(json.dumps({'arena_pl120': score, 'arena_pl120_se': 0.5}))\n",
        encoding="utf-8",
    )
    eval_cmd = f"{sys.executable} {eval_script} {{ckpt}} {{json_out}}"

    work_dir = tmp_path / "custom_work"
    out_default = tmp_path / "greedy_default.safetensors"
    assert soup_mod.DEFAULT_MIN_GAIN == pytest.approx(0.35)
    summary_def = soup_mod.run_greedy_soup(
        [c_mid, c_boost, c_best],
        out_default,
        eval_cmd,
        work_dir=work_dir,
    )
    # Default min_gain=0.35 rejects +0.20 (c_mid) and accepts +0.50 (c_boost).
    assert [s["file"] for s in summary_def["sources"]] == [
        "c_best.safetensors",
        "c_boost.safetensors",
    ]
    assert list(work_dir.rglob("trial_step_*.safetensors")) == []
    _, meta_def = _load_ckpt(out_default)
    assert meta_def["git_sha"] == "best_anchor_sha"

    # Explicit --min-gain 0.0 accepts +0.20 (c_mid).
    out_zero = tmp_path / "greedy_zero.safetensors"
    rc = soup_mod.main(
        [
            str(c_mid),
            str(c_boost),
            str(c_best),
            "--greedy",
            "--eval-cmd",
            eval_cmd,
            "--min-gain",
            "0.0",
            "--work-dir",
            str(work_dir),
            "--out",
            str(out_zero),
        ]
    )
    assert rc == 0
    assert list(work_dir.rglob("trial_step_*.safetensors")) == []
    out_z_t, _ = _load_ckpt(out_zero)
    # Selected c_best (1.0) + c_mid (0.8) -> average 0.9; next trial (1.0+0.8+0.6)/3 = 0.8 -> 10.50 accepted.
    np.testing.assert_allclose(out_z_t["w"], np.array([0.8], dtype=np.float32), atol=1e-6)


def test_make_edm2_exact_recovery_and_negative_synthesis(tmp_path: Path) -> None:
    """Verify exact Karras EDM2 power-EMA synthesis on synthetic trajectory & atomic safetensors."""
    # 1. Exact identity and negative-weight sanity check on 2 same-step sources (0.05, 0.10).
    for method in ("constrained", "karras"):
        w_mat, diag = edm2_mod.solve_edm2_posthoc_weights(
            [0.05, 0.10],
            [0.03, 0.05, 0.075, 0.10],
            method=method,
        )
        assert w_mat.shape == (2, 4)
        np.testing.assert_allclose(np.sum(w_mat, axis=0), np.ones(4), atol=1e-12)
        np.testing.assert_allclose(w_mat[:, 1], np.array([1.0, 0.0]), atol=1e-12)
        np.testing.assert_allclose(w_mat[:, 3], np.array([0.0, 1.0]), atol=1e-12)
        assert w_mat[0, 0] > 1.0 and w_mat[1, 0] < 0.0
        assert w_mat[0, 2] > 0.0 and w_mat[1, 2] > 0.0
        assert diag["rel_l2_errors"][1] < 1e-12
        assert diag["rel_l2_errors"][3] < 1e-12

    # 2. Simulate exact discrete EDM2 power-EMA trajectories over T=400 steps on multi-tensor weights.
    rng = np.random.default_rng(42)
    src_sigmas_live = (0.05, 0.10)
    target_sigmas = (0.03, 0.05, 0.075, 0.10)
    all_sigmas = sorted(set(src_sigmas_live) | set(target_sigmas))
    gammas = {s: edm2_mod.edm2_sigma_rel_to_gamma(s) for s in all_sigmas}

    # Smooth drifting parameter trajectory + mild stochastic jitter.
    w_cur = np.zeros((32,), dtype=np.float64)
    b_cur = np.zeros((8,), dtype=np.float64)
    emas_w = {s: np.zeros_like(w_cur) for s in all_sigmas}
    emas_b = {s: np.zeros_like(b_cur) for s in all_sigmas}
    snap_steps = (100, 200, 300, 400)
    snap_paths: list[Path] = []

    for step in range(1, 401):
        u = step / 400.0
        w_cur = np.sin(2.5 * u + np.linspace(0.0, 1.5, 32)) + 0.02 * rng.standard_normal(32)
        b_cur = np.cos(1.8 * u + np.linspace(0.0, 1.0, 8)) + 0.02 * rng.standard_normal(8)
        for s in all_sigmas:
            beta = edm2_mod.edm2_power_ema_beta(step, gammas[s])
            emas_w[s] = beta * emas_w[s] + (1.0 - beta) * w_cur
            emas_b[s] = beta * emas_b[s] + (1.0 - beta) * b_cur
        if step in snap_steps:
            for s in src_sigmas_live:
                s_str = edm2_mod.edm2_sigma_str(s)
                p = _write_ckpt(
                    tmp_path / f"actor.edm2_{s_str}.gen{step:04d}.safetensors",
                    {"w": emas_w[s], "b": emas_b[s]},
                    _make_meta(
                        gen=step,
                        total_decisions=step * 65536,
                        ema_kind=f"edm2_{s_str}",
                        is_ema="true",
                        git_sha=f"sha_{step}_{s_str}",
                        extra={"edm2_sigma_rel": f"{s:g}"},
                    ),
                )
                snap_paths.append(p)

    out_dir = tmp_path / "edm2_out"
    rc = edm2_mod.main(
        [str(p) for p in snap_paths]
        + [
            "--target-sigmas",
            "0.03,0.05,0.075,0.10",
            "--max-w-l2",
            "0",
            "--out-dir",
            str(out_dir),
            "--json-report",
            str(out_dir / "report.json"),
        ]
    )
    assert rc == 0
    assert list(out_dir.glob("*.tmp")) == []
    assert (out_dir / "report.json").is_file()

    expected_suffixes = {0.03: "003", 0.05: "005", 0.075: "0075", 0.10: "010"}
    for s in target_sigmas:
        suf = expected_suffixes[s]
        out_p = out_dir / f"actor.edm2_posthoc_{suf}.safetensors"
        assert out_p.is_file()
        t_syn, m_syn = _load_ckpt(out_p)
        assert m_syn["is_ema"] == "true"
        assert m_syn["ema_kind"] == f"edm2_posthoc_{suf}"
        assert float(m_syn["edm2_target_sigma_rel"]) == pytest.approx(s)
        w_list = json.loads(m_syn["edm2_synthesis_weights"])
        assert len(w_list) == len(snap_paths)
        assert abs(sum(w_list) - 1.0) < 1e-6

        # Verify anchor metadata came from step 400 (closest step; highest sigma on 0.075 tie).
        if s in (0.03, 0.05):
            assert m_syn["git_sha"] == "sha_400_005"
        else:
            assert m_syn["git_sha"] == "sha_400_010"

        # Check accurate recovery against true live power-EMA trajectory at step 400.
        err_w = float(np.max(np.abs(t_syn["w"] - emas_w[s].astype(np.float32))))
        err_b = float(np.max(np.abs(t_syn["b"] - emas_b[s].astype(np.float32))))
        if s in src_sigmas_live:
            assert err_w < 1e-5 and err_b < 1e-5
        elif math.isclose(s, 0.075):
            assert err_w < 5e-3 and err_b < 5e-3
        else:
            # Extrapolating 0.03 from (0.05, 0.10) across 4 steps still closely tracks ground truth.
            assert err_w < 2.5e-2 and err_b < 2.5e-2
