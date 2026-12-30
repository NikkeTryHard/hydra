from __future__ import annotations

try:
    from _matched_bank_decomp_common import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        DESC_COL_PRIMARY_RED,
        KIND_DISCARD,
        Any,
        Path,
        _decode_defensive_mis_true_events,
        _pack_phys_seat,
        _recover_dep_phys_scale_np,
        bfe,
        build_arg_parser,
        evaluate_runtime_ess_tempered_oof,
        fit_dep_phys_frozen_scale,
        fit_deployment_pool_residual,
        fit_infonce_safebayes_calibration,
        math,
        np,
        pytest,
        run_diagnose_gap,
        sys,
        types,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._matched_bank_decomp_common import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        DESC_COL_PRIMARY_RED,
        KIND_DISCARD,
        Any,
        Path,
        _decode_defensive_mis_true_events,
        _pack_phys_seat,
        _recover_dep_phys_scale_np,
        bfe,
        build_arg_parser,
        evaluate_runtime_ess_tempered_oof,
        fit_dep_phys_frozen_scale,
        fit_deployment_pool_residual,
        fit_infonce_safebayes_calibration,
        math,
        np,
        pytest,
        run_diagnose_gap,
        sys,
        types,
    )


def test_diagnose_gap_wires_matched_bank_decomp_defensive_mis_and_dep_phys(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test 4: end-to-end mocked `diagnose-gap` emits matched_bank_decomp with symmetric X* scoring."""
    n_roots = 8
    bank_p = tmp_path / "gap_mis_bank.npz"
    desc = np.full((n_roots, 32, 16), -1, dtype=np.int8)
    desc[:, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 4, 0]
    desc[:, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 5, 0]

    pt = np.zeros((n_roots, 3, 4), dtype=np.uint32)
    w_true = np.zeros((n_roots, 4, 37), dtype=np.uint8)
    # Roots 0..1: true HV Ron on face 4 (code 2); Roots 2..5: safe (code 0);
    # Root 6: w_true_valid == 0; Root 7: C++ w_true_valid_u8 == 0.
    w_true[0:2, 0, 0] = 2
    pt[0:2, 0] = _pack_phys_seat([4], [4], opp_riichi=True, dora_red=4, bp10=200)
    wtv = np.array([1, 1, 1, 1, 1, 1, 0, 1], dtype=np.uint8)
    np.savez(
        bank_p,
        state_bytes=np.zeros((n_roots, 8), dtype=np.uint8),
        tok_pub=np.zeros((n_roots, 39, 128), dtype=np.uint16),
        events_u32=np.zeros((n_roots, 72), dtype=np.uint32),
        event_lens=np.zeros((n_roots,), dtype=np.int32),
        desc_bk=desc,
        legal_counts=np.full((n_roots,), 2, dtype=np.int32),
        cand_actions=np.tile(np.array([10, 20] + [0] * 30, dtype=np.int32), (n_roots, 1)),
        w_true=w_true,
        w_true_valid=wtv,
        phys_true=pt,
        quad_id=np.array([10, 10, 20, 20, 30, 30, 40, 40], dtype=np.int64),
        match_cluster_id=np.array([10, 10, 20, 20, 30, 30, 40, 40], dtype=np.int64),
        margin=np.array([0.3, 0.4, 0.5, 0.6, 3.0, 3.5, 0.2, 0.2], dtype=np.float32),
        is_threat=np.ones((n_roots,), dtype=np.uint8),
        opp_riichi=np.zeros((n_roots, 3), dtype=np.uint8),
        meta_json=np.asarray('{"margin_thr": 2.0}'),
    )

    class _MisGapMext:
        def __init__(self) -> None:
            self.mis_calls = 0

        def sample_defensive_mis_worlds_batch(
            self,
            _sp: Any,
            sb_list: list[bytes],
            *_a: Any,
            k_ordinary: int,
            k_marked_ron: int,
            k_marked_hv: int,
            w_true_u8: np.ndarray | None = None,
            **_kw: Any,
        ) -> dict[str, Any]:
            self.mis_calls += 1
            assert w_true_u8 is not None
            g = len(sb_list)
            k_tot = k_ordinary + k_marked_ron + k_marked_hv
            w = np.zeros((g, k_tot, 4, 37), dtype=np.uint8)
            w[:, k_ordinary : k_ordinary + k_marked_ron, 0, 0] = 1
            w[:, k_ordinary + k_marked_ron :, 0, 0] = 2
            bid_m = np.zeros((g, k_tot), dtype=np.uint8)
            bid_m[:, k_ordinary : k_ordinary + k_marked_ron] = 1
            bid_m[:, k_ordinary + k_marked_ron :] = 2
            lam = np.array([k_ordinary, k_marked_ron, k_marked_hv], dtype=np.float64) / float(k_tot)
            p_e, p_v = 0.05, 0.01
            r00 = lam[0]
            r10 = lam[0] + lam[1] / p_e
            r11 = r10 + lam[2] / p_v
            lw_base = np.zeros((g, k_tot), dtype=np.float64)
            lw_mis = np.where(
                bid_m == 2,
                -math.log(r11),
                np.where(bid_m == 1, -math.log(r10), -math.log(r00)),
            )
            wt_code = w_true_u8[:, 0, 0]
            wt_lwb = np.zeros((g,), dtype=np.float64)
            wt_lwm = np.where(
                wt_code == 2,
                -math.log(r11),
                np.where(wt_code == 1, -math.log(r10), -math.log(r00)),
            )
            wt_val = np.ones((g,), dtype=np.uint8)
            if g >= 8:
                wt_val[7] = 0  # Root 7 rejected by C++ eval_3seat_defensive_mis_world.
            return {
                "worlds_4x37": w,
                "world_valid": np.ones((g, k_tot), dtype=np.uint8),
                "log_w_mis_f64": lw_mis,
                "log_w_base_f64": lw_base,
                "branch_id_u8": bid_m,
                "in_e_u8": (bid_m >= 1).astype(np.uint8),
                "in_v_u8": (bid_m == 2).astype(np.uint8),
                "p_e_f64": np.full((g,), p_e, dtype=np.float64),
                "p_v_f64": np.full((g,), p_v, dtype=np.float64),
                "target_seat_i32": np.zeros((g,), dtype=np.int32),
                "eff_g_mask_u64": np.zeros((g,), dtype=np.uint64),
                "lam_f64": np.broadcast_to(lam[None, :], (g, 3)).copy(),
                "w_true_log_w_base_f64": wt_lwb,
                "w_true_log_w_mis_f64": wt_lwm,
                "w_true_valid_u8": wt_val,
            }

        def compute_world_physics_batch(
            self, _sp: Any, sb_list: list[bytes], worlds: np.ndarray, *_a: Any
        ) -> np.ndarray:
            g, k = len(sb_list), int(worlds.shape[1])
            out = np.zeros((g, k, 3, 4), dtype=np.uint32)
            for r in range(g):
                for j in range(k):
                    code = int(worlds[r, j, 0, 0])
                    if code == 1:
                        out[r, j, 0] = _pack_phys_seat(
                            [4], [4], opp_riichi=True, dora_red=1, bp10=50
                        )
                    elif code == 2:
                        out[r, j, 0] = _pack_phys_seat(
                            [4], [4], opp_riichi=True, dora_red=4, bp10=200
                        )
            return out

        def inject_worlds_priv_extra_and_dealin_batch(
            self, _sp: Any, sb_list: list[bytes], worlds: np.ndarray, *_a: Any, **_kw: Any
        ) -> dict[str, Any]:
            g = len(sb_list)
            return {
                "deal_in_prob": np.zeros((g, 34), dtype=np.float32),
                "expected_ron_pts": np.zeros((g, 34), dtype=np.float32),
                "ron_util_delta": np.zeros((g, 34), dtype=np.float32),
                "ron_util_delta_red5": np.zeros((g, 3), dtype=np.float32),
            }

    class _FakeMod:
        def __init__(self) -> None:
            self.wave_cap = 16
            self.sharding = None
            self.infonce_jit = object()
            self.infonce_params = object()
            self.infonce_use_physics = True
            self.hero_meta: dict[str, str] = {}
            self.infonce_meta = {
                "score_offset_mode": "log_w_mis_exact",
                "proposal_mode": "defensive_mis",
            }
            self.b2_is_nwm = False

    class _FakeSP:
        def load_vgrp(self, _p: str) -> None:
            return None

    fake_pkg = types.ModuleType("hydra3_tpu")
    fake_cfg = types.ModuleType("hydra3_tpu.config")
    fake_cfg.payoff_vector = lambda _m="arena": np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32)  # type: ignore[attr-defined]
    fake_ext_pkg = types.ModuleType("hydra3_tpu.ext")
    fake_ext_mod = types.ModuleType("hydra3_tpu.ext.eval_ext_tpu")
    saved_json: dict[str, Any] = {}
    fake_ext_mod.atomic_write_json = lambda _p, d: saved_json.update(d)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "hydra3_tpu", fake_pkg)
    monkeypatch.setitem(sys.modules, "hydra3_tpu.config", fake_cfg)
    monkeypatch.setitem(sys.modules, "hydra3_tpu.ext", fake_ext_pkg)
    monkeypatch.setitem(sys.modules, "hydra3_tpu.ext.eval_ext_tpu", fake_ext_mod)

    mext_mock = _MisGapMext()
    monkeypatch.setattr(bfe, "_tpu_ext", lambda: mext_mock)
    monkeypatch.setattr(bfe.rt, "resolve_vgrp_ckpt_path", lambda _p: Path("vgrp.bin"))
    monkeypatch.setattr(bfe.rt, "load_tpu_search_models", lambda **_kw: _FakeMod())
    monkeypatch.setattr(bfe.rt, "create_belief_search_pool", lambda *_a, **_kw: _FakeSP())
    logits_mock = np.tile(np.array([0.6, 0.5] + [-9.0] * 30, dtype=np.float32), (n_roots, 1))
    logits_mock[4:6, 0] = 5.0  # Roots 4..5 have margin 4.5 > margin_thr=2.0 (outside hard gate).
    logits_mock[4:6, 1] = 0.5
    monkeypatch.setattr(
        bfe,
        "_run_root_actor_batched",
        lambda *_a, **_kw: {
            "action_logits": logits_mock,
            "b1_probs": np.full((n_roots, 4, 37), 0.25, dtype=np.float32),
            "b2_wait_probs": np.full((n_roots, 3, 34), 0.1, dtype=np.float32),
            "b2_danger_probs": np.full((n_roots, 3, 34), 0.1, dtype=np.float32),
            "encoded": np.zeros((n_roots, 39, 8), dtype=np.float32),
        },
    )
    score_calls: list[int] = []

    def _fake_score_infonce(
        _jit: Any, _params: Any, _enc: Any, worlds: np.ndarray, *_a: Any, **_kw: Any
    ) -> np.ndarray:
        score_calls.append(int(worlds.shape[1]))
        # Candidate-level score depends ONLY on world code (100% symmetric between B and X*).
        return (worlds[:, :, 0, 0].astype(np.float32)) * np.float32(0.5)

    monkeypatch.setattr(bfe.rt, "score_worlds_infonce_batched", _fake_score_infonce)

    ap = build_arg_parser()
    a_gap = ap.parse_args(
        [
            "diagnose-gap",
            "--bank",
            str(bank_p),
            "--cand-ckpt",
            "c.st",
            "--proposal-mode",
            "defensive_mis",
            "--config",
            '{"k_prop": 12, "k_worlds": 4, "infonce_temp": 1.25, "dep_phys_gamma": [-0.2, 0.0, 0.0, 0.0, 0.0, -0.3]}',
            "--json-out",
            str(tmp_path / "gap.json"),
        ]
    )
    out = run_diagnose_gap(a_gap)
    # Sampled K_prop bank B ONCE (zero double-sampling, zero rollouts); scored X* (K=1) and B (K=12).
    assert mext_mock.mis_calls == 1
    assert 1 in score_calls and 12 in score_calls
    mb = out["matched_bank_decomp"]
    assert mb["mode"] == "defensive_mis"
    assert mb["clustered_by"] == "quad_id"
    assert mb["k_bank"] == 12
    assert mb["n_roots_total"] == 8
    # Roots 6 (w_true_valid=0) and 7 (C++ w_true_valid_u8=0) cleanly excluded!
    assert mb["n_roots_valid"] == 6
    assert mb["n_roots_dropped_invalid_true"] == 2
    assert set(mb["moments"].keys()) == {
        "legal_ron",
        "high_value_ron",
        "ron_pts",
        "any_opp_ron",
        "opp_tenpai",
    }
    for mk, mv in mb["moments"].items():
        assert mv["conservation_err"] < 1.0e-12, f"{mk} failed conservation"
        assert math.isfinite(mv["neg_cov_z_f"])
    for rk, rv in mb["conditional_ratios"].items():
        assert rv["conservation_err"] < 1.0e-12, f"{rk} failed ratio conservation"
    assert "matched_bank_decomp" in saved_json
    assert "matched_bank_decomp_hard_gate" in out
    assert out["matched_bank_decomp_hard_gate"]["n_roots_valid"] == 4

    # Helper checks: _recover_dep_phys_scale_np and _decode_defensive_mis_true_events ratio refinement.
    base_lw = np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    delta = np.array([[0.0, 1.0, -0.5, 0.25]], dtype=np.float64)
    c_rec = _recover_dep_phys_scale_np(
        base_lw, base_lw + 0.625 * delta, np.ones((1, 4), np.uint8), delta
    )
    assert math.isclose(float(c_rec[0]), 0.625, abs_tol=1.0e-12)

    # C++ ratio refinement detects in_v=True even when dora_red in phys_true lacked meld dora.
    pt_meld = np.zeros((1, 3, 4), dtype=np.uint32)
    pt_meld[0, 0] = _pack_phys_seat([4], [4], dora_red=2)  # < 3 in phys alone
    lam_1 = np.array([[0.7, 0.15, 0.15]], dtype=np.float64)
    r11_v = 0.7 + 0.15 / 0.1 + 0.15 / 0.02
    in_e_r, in_v_r = _decode_defensive_mis_true_events(
        pt_meld,
        np.zeros((1, 3, 34), dtype=np.uint8),
        np.array([[4]], dtype=np.int32),
        np.array([0], dtype=np.int32),
        wt_lw_base=np.array([0.0]),
        wt_lw_mis=np.array([-math.log(r11_v)]),
        wt_valid=np.array([1], dtype=np.uint8),
        lam_f64=lam_1,
        p_e_f64=np.array([0.1]),
        p_v_f64=np.array([0.02]),
    )
    assert bool(in_e_r[0]) is True and bool(in_v_r[0]) is True


def test_wave86c_base_offset_eliminates_mis_alpha_and_dep_phys_bias() -> None:
    """Wave-86C: fixed 1.0 `base_offset` restores unbiased alpha*=1.0, Bayes NLL, and zero gamma."""
    rng = np.random.default_rng(20268601)
    n_rows, k_tot = 800, 65
    quad_ids = np.repeat(np.arange(n_rows // 4, dtype=np.int64), 4)

    # Synthetic defensive_mis bank: cols 0..32 ordinary, 33..48 oversampled Ron (-3.5),
    # 49..64 oversampled HV Ron (-5.0), shifted by arbitrary per-root constants.
    in_e_raw = np.zeros((n_rows, k_tot), dtype=np.float64)
    in_v_raw = np.zeros((n_rows, k_tot), dtype=np.float64)
    in_e_raw[:, 33:] = 1.0
    in_v_raw[:, 49:] = 1.0
    per_root_c = rng.uniform(-80.0, 80.0, size=(n_rows, 1))
    log_w_mis_raw = per_root_c - 3.5 * in_e_raw - 1.5 * in_v_raw

    # Exact residual g_psi (alpha_true=1.0, beta_true=0.0, gamma_true=0.0) correlated with in_e/in_v.
    s_raw = rng.normal(0.0, 1.0, size=(n_rows, k_tot)) + 1.0 * in_e_raw + 0.5 * in_v_raw
    phi_raw = np.zeros((n_rows, k_tot, 6), dtype=np.float64)
    phi_raw[:, :, 0] = in_e_raw
    phi_raw[:, :, 1] = in_v_raw
    phi_raw[:, :, 2:] = rng.uniform(0.0, 1.0, size=(n_rows, k_tot, 4))

    # Draw true world H* from exact Bayes posterior p*(k) proportional to exp(log_w_mis + 1.0 * g_psi).
    z_true = log_w_mis_raw + 1.0 * s_raw
    z_true -= np.max(z_true, axis=1, keepdims=True)
    p_true = np.exp(z_true)
    p_true /= np.sum(p_true, axis=1, keepdims=True)
    pos = np.clip(np.sum(rng.random((n_rows, 1)) > np.cumsum(p_true, axis=1), axis=1), 0, k_tot - 1)
    rows = np.arange(n_rows)
    s_cat = s_raw.copy()
    o_cat = log_w_mis_raw.copy()
    phi_cat = phi_raw.copy()
    s_cat[rows, 0], s_cat[rows, pos] = s_raw[rows, pos], s_raw[rows, 0]
    o_cat[rows, 0], o_cat[rows, pos] = log_w_mis_raw[rows, pos], log_w_mis_raw[rows, 0]
    phi_cat[rows, 0], phi_cat[rows, pos] = phi_raw[rows, pos], phi_raw[rows, 0]

    # Per-root median-centered base_offset matching `run_calibrate_sb`.
    base_off = o_cat - np.median(o_cat, axis=1, keepdims=True)
    l_cat = np.zeros_like(s_cat, dtype=np.float64)
    vp_cat = np.ones((n_rows, k_tot - 1), dtype=np.uint8)
    pf4_cat = phi_cat[:, :, :4]

    z_opt = base_off + s_cat
    mx_opt = np.max(z_opt, axis=1, keepdims=True)
    true_nll = float(
        np.mean(mx_opt[:, 0] + np.log(np.sum(np.exp(z_opt - mx_opt), axis=1)) - z_opt[:, 0])
    )

    # WITHOUT base_offset: biased alpha* != 1.0, inflated NLL, and spurious all-negative dep_phys gamma!
    cal_no = fit_infonce_safebayes_calibration(s_cat, l_cat, group_ids=quad_ids)
    dep6_no = fit_dep_phys_frozen_scale(
        s_cat,
        l_cat,
        phi_cat,
        vp_cat,
        alpha_star=cal_no["alpha_star"],
        beta_star=cal_no["beta_star"],
        group_ids=quad_ids,
    )
    dep_cv_no = fit_deployment_pool_residual(
        s_cat, l_cat, pf4_cat, vp_cat, k_folds=5, ridge_l2=0.1, group_ids=quad_ids
    )
    rt_oof_no = evaluate_runtime_ess_tempered_oof(
        s_cat, l_cat, vp_cat, group_ids=quad_ids, k_folds=5, ess_floor=0.05, target_k_worlds=64
    )
    assert cal_no["alpha_star"] < 0.70
    assert cal_no["configs"]["optimal"]["nll"] > true_nll + 0.30
    assert dep6_no["accepted"] is True
    assert dep6_no["gamma"][0] < -0.8
    assert dep6_no["gamma"][1] < -0.2

    # WITH fixed 1.0 base_offset: recovers alpha* ~= 1.0, Bayes NLL, and zero spurious negative gamma!
    cal_yes = fit_infonce_safebayes_calibration(
        s_cat, l_cat, group_ids=quad_ids, base_offset=base_off
    )
    dep6_yes = fit_dep_phys_frozen_scale(
        s_cat,
        l_cat,
        phi_cat,
        vp_cat,
        alpha_star=cal_yes["alpha_star"],
        beta_star=cal_yes["beta_star"],
        group_ids=quad_ids,
        base_offset=base_off,
    )
    dep_cv_yes = fit_deployment_pool_residual(
        s_cat,
        l_cat,
        pf4_cat,
        vp_cat,
        k_folds=5,
        ridge_l2=0.1,
        group_ids=quad_ids,
        base_offset=base_off,
    )
    rt_oof_yes = evaluate_runtime_ess_tempered_oof(
        s_cat,
        l_cat,
        vp_cat,
        group_ids=quad_ids,
        k_folds=5,
        ess_floor=0.05,
        target_k_worlds=64,
        base_offset=base_off,
    )
    assert abs(cal_yes["alpha_star"] - 1.0) < 0.08
    assert abs(cal_yes["beta_star"]) < 1.0e-12
    assert cal_yes["grad_norm"] < 1.0e-8
    assert abs(cal_yes["configs"]["optimal"]["nll"] - true_nll) < 0.01
    assert cal_yes["configs"]["optimal"]["nll"] < cal_no["configs"]["optimal"]["nll"] - 0.30
    assert cal_yes["oof_cv"]["nll"] < cal_no["oof_cv"]["nll"] - 0.30
    assert max(abs(x) for x in dep6_yes["gamma"]) < 0.15
    assert dep_cv_yes["cv_arms"]["infonce_plus_sb"]["nll"] < (
        dep_cv_no["cv_arms"]["infonce_plus_sb"]["nll"] - 0.30
    )
    assert abs(dep_cv_yes["full_fit"]["dep_2d"]["alpha"] - 1.0) < 0.10
    assert max(abs(x) for x in dep_cv_yes["full_fit"]["dep_phys"]["gamma"]) < 0.20
    assert rt_oof_yes["oof_nll"] < rt_oof_no["oof_nll"] - 0.30
    assert abs(rt_oof_yes["oof_nll"] - true_nll) < 0.02

    # Exact per-root shift invariance across all 4 calibration functions.
    shift = np.linspace(-120.0, 240.0, n_rows, dtype=np.float64)[:, None]
    cal_sh = fit_infonce_safebayes_calibration(
        s_cat, l_cat, group_ids=quad_ids, base_offset=base_off + shift
    )
    dep6_sh = fit_dep_phys_frozen_scale(
        s_cat,
        l_cat,
        phi_cat,
        vp_cat,
        alpha_star=cal_sh["alpha_star"],
        beta_star=cal_sh["beta_star"],
        group_ids=quad_ids,
        base_offset=base_off + shift,
    )
    dep_cv_sh = fit_deployment_pool_residual(
        s_cat,
        l_cat,
        pf4_cat,
        vp_cat,
        k_folds=5,
        ridge_l2=0.1,
        group_ids=quad_ids,
        base_offset=base_off + shift,
    )
    rt_oof_sh = evaluate_runtime_ess_tempered_oof(
        s_cat,
        l_cat,
        vp_cat,
        group_ids=quad_ids,
        k_folds=5,
        ess_floor=0.05,
        target_k_worlds=64,
        base_offset=base_off + shift,
    )
    assert math.isclose(cal_sh["alpha_star"], cal_yes["alpha_star"], abs_tol=1.0e-10)
    assert math.isclose(
        cal_sh["configs"]["optimal"]["nll"], cal_yes["configs"]["optimal"]["nll"], abs_tol=1.0e-10
    )
    assert np.allclose(dep6_sh["gamma"], dep6_yes["gamma"], atol=1.0e-10)
    assert math.isclose(
        dep_cv_sh["cv_arms"]["dep_phys"]["nll"],
        dep_cv_yes["cv_arms"]["dep_phys"]["nll"],
        abs_tol=1.0e-10,
    )
    assert math.isclose(rt_oof_sh["oof_nll"], rt_oof_yes["oof_nll"], abs_tol=1.0e-10)

    # Validation checks: mismatched shape raises ValueError; non-finite col-0 row is dropped cleanly.
    bad_off = base_off[:, :-1]
    with pytest.raises(ValueError, match="base_offset shape"):
        fit_infonce_safebayes_calibration(s_cat, l_cat, base_offset=bad_off)
    with pytest.raises(ValueError, match="base_offset shape"):
        fit_deployment_pool_residual(s_cat, l_cat, pf4_cat, vp_cat, base_offset=bad_off)
    with pytest.raises(ValueError, match="base_offset shape"):
        fit_dep_phys_frozen_scale(
            s_cat, l_cat, phi_cat, vp_cat, alpha_star=1.0, beta_star=0.0, base_offset=bad_off
        )
    with pytest.raises(ValueError, match="base_offset shape"):
        evaluate_runtime_ess_tempered_oof(s_cat, l_cat, vp_cat, base_offset=bad_off)

    o_nan = base_off.copy()
    o_nan[0, 0] = np.nan
    cal_nan = fit_infonce_safebayes_calibration(s_cat, l_cat, base_offset=o_nan, k_folds=1)
    assert cal_nan["n_roots"] == n_rows - 1
