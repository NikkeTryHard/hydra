from __future__ import annotations

try:
    from _blind_fork_eval_common import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        DESC_COL_PRIMARY_RED,
        KIND_DISCARD,
        KIND_TSUMOGIRI,
        Any,
        _condition_worlds_on_truth_mask,
        _eval_config_on_bank,
        _pack_phys_seat,
        fit_dep_phys_frozen_scale,
        fit_infonce_safebayes_calibration,
        math,
        np,
        pytest,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._blind_fork_eval_common import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        DESC_COL_PRIMARY_RED,
        KIND_DISCARD,
        KIND_TSUMOGIRI,
        Any,
        _condition_worlds_on_truth_mask,
        _eval_config_on_bank,
        _pack_phys_seat,
        fit_dep_phys_frozen_scale,
        fit_infonce_safebayes_calibration,
        math,
        np,
        pytest,
    )


def test_wave18_blind_fork_config_plumbing() -> None:
    """Verify Blind-Fork config dict plumbs collapse_red5_dominated & stratify_defensive cleanly."""
    import types

    from hydra3_v8.search_v8_tpu import V8SearchConfig

    bank = {
        "tok_pub": np.zeros((1, 39, 128), dtype=np.uint16),
        "desc_bk": np.full((1, 32, 16), -1, dtype=np.int8),
        "legal_counts": np.array([2], dtype=np.int32),
        "cand_actions": np.array([[10, 20] + [0] * 30], dtype=np.int32),
        "phys_true": np.zeros((1, 3, 4), dtype=np.uint32),
        "opp_riichi": np.zeros((1, 3), dtype=np.uint8),
    }
    bank["desc_bk"][0, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
        KIND_DISCARD,
        4,
        1,
    ]
    bank["desc_bk"][0, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
        KIND_TSUMOGIRI,
        4,
        0,
    ]
    actor_out = {"action_logits": np.array([[2.0, 1.8] + [-9.0] * 30], dtype=np.float32)}
    mod_min = types.SimpleNamespace(
        hero_meta={},
        infonce_meta={},
        b2_is_nwm=False,
        infonce_jit=None,
        infonce_params=None,
        infonce_use_physics=False,
        portfolio_cfgs=("c0",),
        portfolio_infs=(None,),
        jits_by_cfg={"c0": {}},
        pub_splits={},
        rollout_buckets=(4,),
        wave_cap=16,
        is_cpu=True,
        sharding=None,
        root_jit=None,
    )
    base_cfg = V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", k_worlds=0)
    u4 = np.array([1.0, 0.0, 0.0, -1.0], dtype=np.float32)

    a_off, _ = _eval_config_on_bank(
        "off",
        {"k_worlds": 0, "collapse_red5_dominated": False},
        base_cfg,
        bank,
        [b"S0"],
        actor_out,
        mod_min,
        None,
        None,
        u4,
    )
    a_on, _ = _eval_config_on_bank(
        "on",
        {"k_worlds": 0, "collapse_red5_dominated": True},
        base_cfg,
        bank,
        [b"S0"],
        actor_out,
        mod_min,
        None,
        None,
        u4,
    )
    assert a_off.tolist() == [10]
    assert a_on.tolist() == [20]


def test_wave20_blind_fork_validation_and_oracle_b2_danger_parity() -> None:
    """Verify Wave-20 unknown-key rejection, validate_v8_config fail-fast, and Oracle b2_danger parity."""
    import types
    from unittest.mock import patch

    import hydra3_v8.blind_fork_eval as bfe
    from hydra3_v8._runtime import TOK_OPP_SEAT_SLICE, TOK_SEAT_COL_RIICHI
    from hydra3_v8.search_v8_tpu import V8SearchConfig

    tok = np.zeros((1, 39, 128), dtype=np.uint16)
    # bf16 1.0 -> opponent 0 in Riichi
    tok[0, TOK_OPP_SEAT_SLICE.start, TOK_SEAT_COL_RIICHI] = np.uint16(0x3F80)
    desc = np.full((1, 32, 16), -1, dtype=np.int8)
    desc[0, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 4]
    desc[0, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 5]
    desc[0, 2, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 6]
    bank = {
        "tok_pub": tok,
        "desc_bk": desc,
        "legal_counts": np.array([3], dtype=np.int32),
        "cand_actions": np.array([[10, 20, 30] + [0] * 29], dtype=np.int32),
        "phys_true": np.zeros((1, 3, 4), dtype=np.uint32),
        "opp_riichi": np.array([[1, 0, 0]], dtype=np.uint8),
    }
    b2d = np.full((1, 3, 34), 0.5, dtype=np.float32)
    b2d[0, 0, 6] = 0.01  # Face 6 (slot 2) is lowest b2_danger outside top-2 shortlist [0, 1]
    actor_out = {
        "action_logits": np.array([[1.0, 0.9, -4.0] + [-10.0] * 29], dtype=np.float32),
        "b2_danger_probs": b2d,
    }
    mod_min = types.SimpleNamespace(
        hero_meta={},
        infonce_meta={},
        b2_is_nwm=False,
        infonce_jit=None,
        infonce_params=None,
        infonce_use_physics=False,
        portfolio_cfgs=("c0",),
        portfolio_infs=(None,),
        jits_by_cfg={"c0": {}},
        pub_splits={},
        rollout_buckets=(4,),
        wave_cap=16,
        is_cpu=True,
        sharding=None,
        root_jit=None,
    )
    base_cfg = V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", k_worlds=4, shortlist_m=2)
    u4 = np.array([1.0, 0.0, 0.0, -1.0], dtype=np.float32)

    # 1) Unknown key typo raises ValueError immediately.
    with pytest.raises(ValueError, match="Unknown Blind-Fork config key"):
        _eval_config_on_bank(
            "typo",
            {"safebayes_etta": 0.35},
            base_cfg,
            bank,
            [b"S0"],
            actor_out,
            mod_min,
            None,
            None,
            u4,
        )

    # 2) Invalid V8SearchConfig combination fails fast via validate_v8_config.
    with pytest.raises(ValueError, match="mutually exclusive"):
        _eval_config_on_bank(
            "invalid_combo",
            {"adaptive_k": True, "seq_halving": True},
            base_cfg,
            bank,
            [b"S0"],
            actor_out,
            mod_min,
            None,
            None,
            u4,
        )

    # 3) Oracle parity: oracle_belief=True passes b2_danger_3x34=None even when actor_out has b2_danger_probs!
    seen_b2d: list[Any] = []
    orig_sel = bfe.rt.select_hard_turn_shortlists_np

    def _spy_sel(*a: Any, **kw: Any) -> tuple[list[int], list[np.ndarray], list[np.ndarray], int]:
        seen_b2d.append(kw.get("b2_danger_3x34"))
        res = orig_sel(*a, **kw)
        # Return empty hard-turn list to stop before mock rollouts while verifying shortlist injection.
        return [], res[1], res[2], res[3]

    with patch.object(bfe.rt, "select_hard_turn_shortlists_np", side_effect=_spy_sel):
        _eval_config_on_bank(
            "oracle_arm",
            {"oracle_belief": True, "inject_safe_shortlist": True, "margin_thr": 2.0},
            base_cfg,
            bank,
            [b"S0"],
            actor_out,
            mod_min,
            None,
            None,
            u4,
        )
        _eval_config_on_bank(
            "belief_arm",
            {"oracle_belief": False, "inject_safe_shortlist": True, "margin_thr": 2.0},
            base_cfg,
            bank,
            [b"S0"],
            actor_out,
            mod_min,
            None,
            None,
            u4,
        )
    assert seen_b2d[0] is None
    assert seen_b2d[1] is b2d


def test_wave22_fit_infonce_safebayes_drops_nonfinite_col0_rows() -> None:
    """Verify fit_infonce_safebayes_calibration drops non-finite col-0 rows instead of zeroing."""
    rng = np.random.default_rng(2201)
    n_clean, k_tot = 120, 12
    s_raw = rng.normal(0.0, 1.0, size=(n_clean, k_tot))
    l_raw = rng.normal(0.0, 1.0, size=(n_clean, k_tot))
    z = 1.2 * s_raw + 0.5 * l_raw
    z -= np.max(z, axis=1, keepdims=True)
    p = np.exp(z)
    p /= np.sum(p, axis=1, keepdims=True)
    pos = np.clip(np.sum(rng.random((n_clean, 1)) > np.cumsum(p, axis=1), axis=1), 0, k_tot - 1)
    rows = np.arange(n_clean)
    s_clean, l_clean = s_raw.copy(), l_raw.copy()
    s_clean[rows, 0], s_clean[rows, pos] = s_raw[rows, pos], s_raw[rows, 0]
    l_clean[rows, 0], l_clean[rows, pos] = l_raw[rows, pos], l_raw[rows, 0]
    dup_clean = np.zeros((n_clean, k_tot), dtype=bool)
    dup_clean[:20, -1] = True

    cal_clean = fit_infonce_safebayes_calibration(s_clean, l_clean, dup_mask=dup_clean)

    # Inject 6 corrupted rows with NaN / +Inf / -Inf in col 0 of s or ll and extreme negatives.
    s_bad = np.full((6, k_tot), 10.0, dtype=np.float64)
    l_bad = np.full((6, k_tot), 10.0, dtype=np.float64)
    s_bad[0, 0], l_bad[0, 0] = np.nan, 1.0
    s_bad[1, 0], l_bad[1, 0] = np.inf, 1.0
    s_bad[2, 0], l_bad[2, 0] = -np.inf, 1.0
    s_bad[3, 0], l_bad[3, 0] = 1.0, np.nan
    s_bad[4, 0], l_bad[4, 0] = 1.0, np.inf
    s_bad[5, 0], l_bad[5, 0] = 1.0, -np.inf
    dup_bad = np.zeros((6, k_tot), dtype=bool)
    dup_bad[:, -1] = True

    s_mix = np.concatenate([s_bad[:3], s_clean, s_bad[3:]], axis=0)
    l_mix = np.concatenate([l_bad[:3], l_clean, l_bad[3:]], axis=0)
    dup_mix = np.concatenate([dup_bad[:3], dup_clean, dup_bad[3:]], axis=0)

    cal_mix = fit_infonce_safebayes_calibration(s_mix, l_mix, dup_mask=dup_mix)
    assert cal_mix["n_roots"] == cal_clean["n_roots"] == n_clean
    assert cal_mix["n_masked_neg"] == cal_clean["n_masked_neg"] == 20
    assert math.isclose(cal_mix["alpha_star"], cal_clean["alpha_star"], abs_tol=1.0e-12)
    assert math.isclose(cal_mix["beta_star"], cal_clean["beta_star"], abs_tol=1.0e-12)
    assert math.isclose(cal_mix["grad_norm"], cal_clean["grad_norm"], abs_tol=1.0e-12)
    for cfg_name in ("infonce_only", "safebayes_only", "naive_sum", "optimal"):
        for mk in ("alpha", "beta", "nll", "top1", "top5", "top16", "mean_rank", "ess", "ess_frac"):
            assert math.isclose(
                cal_mix["configs"][cfg_name][mk],
                cal_clean["configs"][cfg_name][mk],
                abs_tol=1.0e-12,
            )

    # All-corrupted-col0 edge case returns clean zero-row schema without NaN or crash.
    cal_all_bad = fit_infonce_safebayes_calibration(s_bad, l_bad, dup_mask=dup_bad)
    assert cal_all_bad == {
        "alpha_star": 0.0,
        "beta_star": 0.0,
        "grad_norm": 0.0,
        "n_roots": 0,
        "configs": {},
    }


def test_wave27a_fit_dep_phys_frozen_scale_recovery_ridge_and_guardrails() -> None:
    """Verify frozen-scale 6D fitter recovers true bias sign, shrinks under ridge, freezes (a*, b*)."""
    rng = np.random.default_rng(270127)
    n_rows, k_tot = 400, 32
    alpha_frozen, beta_frozen = 0.88, 0.61
    gamma_true = np.array([-0.8, 0.7, 0.6, -0.5, 0.9, 0.4], dtype=np.float64)

    s_raw = rng.normal(0.0, 0.8, size=(n_rows, k_tot))
    l_raw = rng.normal(0.0, 0.8, size=(n_rows, k_tot))
    phi_raw = rng.uniform(0.0, 1.0, size=(n_rows, k_tot, 6))
    logits = (
        alpha_frozen * s_raw + beta_frozen * l_raw + np.einsum("nkd,d->nk", phi_raw, gamma_true)
    )
    logits -= np.max(logits, axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= np.sum(probs, axis=1, keepdims=True)
    pos = np.clip(np.sum(rng.random((n_rows, 1)) > np.cumsum(probs, axis=1), axis=1), 0, k_tot - 1)
    rows = np.arange(n_rows)
    s_in, l_in, phi_in = s_raw.copy(), l_raw.copy(), phi_raw.copy()
    s_in[rows, 0], s_in[rows, pos] = s_raw[rows, pos], s_raw[rows, 0]
    l_in[rows, 0], l_in[rows, pos] = l_raw[rows, pos], l_raw[rows, 0]
    phi_in[rows, 0], phi_in[rows, pos] = phi_raw[rows, pos], phi_raw[rows, 0]
    vp = np.ones((n_rows, k_tot - 1), dtype=np.uint8)

    res = fit_dep_phys_frozen_scale(
        s_in,
        l_in,
        phi_in,
        vp,
        alpha_star=alpha_frozen,
        beta_star=beta_frozen,
        k_folds=5,
        lam_grid=(0.2, 0.5, 1.0, 2.0),
    )
    # Strictly preserves frozen (alpha*, beta*).
    assert res["alpha_star"] == alpha_frozen and res["beta_star"] == beta_frozen
    assert res["n_roots"] == n_rows and res["d_phi"] == 6
    assert res["accepted"] is True and res["selected_lam"] in (0.2, 0.5, 1.0, 2.0)

    # Exact sign recovery across all 6 features + OOF L_dep and NLL strictly improved.
    g_fit = np.asarray(res["gamma"], dtype=np.float64)
    assert np.all(np.sign(g_fit) == np.sign(gamma_true)), f"sign mismatch: {g_fit} vs {gamma_true}"
    assert res["selected_oof"]["l_dep"] < res["base_cv"]["l_dep"] - 0.05
    assert res["selected_oof"]["nll"] <= res["base_cv"]["nll"] + 0.01
    assert res["selected_oof"]["ess"] >= 0.85 * res["base_cv"]["ess"] - 1.0e-12

    # Strict L2 ridge norm shrinkage across lam_grid = (0.2, 0.5, 1.0, 2.0) and Newton convergence.
    norms = [float(np.linalg.norm(res["grid"][str(lv)]["gamma"])) for lv in (0.2, 0.5, 1.0, 2.0)]
    assert norms[0] > norms[1] > norms[2] > norms[3] > 0.0
    for lv in (0.2, 0.5, 1.0, 2.0):
        assert res["grid"][str(lv)]["grad_norm"] < 1.0e-8

    # Overfit-only opposing folds (train signal opposes val on every fold) -> rejected to zero!
    phi_flip = np.zeros((100, k_tot, 6), dtype=np.float64)
    for i in range(100):
        phi_flip[i, 0, :] = 1.0 if (i % 2) == 0 else 0.0
        phi_flip[i, 1:, :] = 0.0 if (i % 2) == 0 else 1.0
    s_n = np.zeros((100, k_tot), dtype=np.float64)
    l_n = np.zeros((100, k_tot), dtype=np.float64)
    res_flip = fit_dep_phys_frozen_scale(
        s_n,
        l_n,
        phi_flip,
        np.ones((100, k_tot - 1), dtype=np.uint8),
        alpha_star=0.88,
        beta_star=0.61,
        k_folds=2,
        lam_grid=(0.2, 0.5, 1.0, 2.0),
    )
    assert res_flip["accepted"] is False
    assert res_flip["selected_lam"] is None
    assert res_flip["gamma"] == [0.0] * 6
    assert all(
        res_flip["grid"][str(lv)]["oof"]["l_dep"] > res_flip["base_cv"]["l_dep"]
        for lv in (0.2, 0.5, 1.0, 2.0)
    )

    # CRITICAL SAFEGUARD: wp == wt (col 1 identical to col 0) MUST NOT be masked out of pool C!
    s_dup = np.full((30, 10), -10.0, dtype=np.float64)
    s_dup[:, 0] = 3.0
    s_dup[:, 1] = 3.0
    l_dup = np.zeros((30, 10), dtype=np.float64)
    phi_dup = np.zeros((30, 10, 6), dtype=np.float64)
    phi_dup[:, 0, :] = 0.5
    phi_dup[:, 1, :] = 0.5
    res_dup = fit_dep_phys_frozen_scale(
        s_dup,
        l_dup,
        phi_dup,
        np.ones((30, 9), dtype=np.uint8),
        alpha_star=1.0,
        beta_star=0.0,
        k_folds=5,
        lam_grid=(0.2, 0.5, 1.0, 2.0),
    )
    assert math.isclose(res_dup["base_cv"]["mean_rank"], 1.5, abs_tol=1.0e-12)
    assert res_dup["base_cv"]["l_dep"] >= -1.0e-6

    # Tight ESS guardrail (min_ess_ratio=1.01) blocks acceptance even with strong signal.
    res_blocked = fit_dep_phys_frozen_scale(
        s_in,
        l_in,
        phi_in,
        vp,
        alpha_star=alpha_frozen,
        beta_star=beta_frozen,
        k_folds=5,
        lam_grid=(0.2, 0.5, 1.0, 2.0),
        min_ess_ratio=1.01,
    )
    assert res_blocked["accepted"] is False and res_blocked["gamma"] == [0.0] * 6


def test_wave27a_condition_worlds_on_truth_mask_all_three_modes() -> None:
    """Verify _condition_worlds_on_truth_mask across all 3 modes + support-hole w_true fallback."""
    # G=3 roots, K=5 proposal worlds.
    g_sz, k_sz = 3, 5
    w_prop = np.zeros((g_sz, k_sz, 4, 37), dtype=np.uint8)
    for g in range(g_sz):
        for k in range(k_sz):
            w_prop[g, k, 0, 0] = g * 10 + k + 1
    w_true = np.full((g_sz, 4, 37), 99, dtype=np.uint8)
    wv_prop = np.ones((g_sz, k_sz), dtype=np.uint8)
    base_lw = np.array(
        [
            [0.1, 0.5, -0.2, 0.8, 0.3],
            [0.4, 0.2, 0.9, -0.1, 0.0],
            [0.2, 0.3, 0.4, 0.5, 0.6],
        ],
        dtype=np.float64,
    )

    # Shortlisted discard faces: root 0 -> {4, 32}, root 1 -> {10}, root 2 -> {5}.
    cand_m = np.zeros((g_sz, 34), dtype=np.float32)
    cand_m[0, 4] = 1.0
    cand_m[0, 32] = 1.0
    cand_m[1, 10] = 1.0
    cand_m[2, 5] = 1.0

    # True physics:
    #   Root 0: opp0 Riichi (lr {32}, dora=4 Mangan+), opp1 non-Riichi tenpai (lr {4}, dora=1), opp2 noten.
    #   Root 1: opp0 non-Riichi tenpai (lr {10}, dora=4 Mangan+), opp1 noten, opp2 noten.
    #   Root 2: opp0 Riichi (lr {8}, NOT in shortlist {5}!), opp1 noten, opp2 noten.
    pt = np.zeros((g_sz, 3, 4), dtype=np.uint32)
    pt[0, 0] = _pack_phys_seat([32], [32], opp_riichi=True, dora_red=4)
    pt[0, 1] = _pack_phys_seat([4], [4], opp_riichi=False, dora_red=1)
    pt[1, 0] = _pack_phys_seat([10], [10], opp_riichi=False, dora_red=4)
    pt[2, 0] = _pack_phys_seat([8], [8], opp_riichi=True, dora_red=2)

    pp = np.zeros((g_sz, k_sz, 3, 4), dtype=np.uint32)
    # Root 0 proposals:
    #   k=0: matches tenpai_non_rii ONLY (opp1 tenpai, opp2 noten; opp0 lr wrong face 1)
    pp[0, 0, 0] = _pack_phys_seat([1], [1], opp_riichi=True, dora_red=4)
    pp[0, 0, 1] = _pack_phys_seat([9], [9], opp_riichi=False, dora_red=1)
    #   k=1: matches tenpai_non_rii + lr_shortlist ONLY (opp0 lr {32} dora=0 cheap != Mangan+!)
    pp[0, 1, 0] = _pack_phys_seat([32], [32], opp_riichi=True, dora_red=0)
    pp[0, 1, 1] = _pack_phys_seat([4], [4], opp_riichi=False, dora_red=1)
    #   k=2: matches ALL 3 modes (opp0 lr {32} dora=3 Mangan+, opp1 lr {4} dora=2 medium -> same tiers!)
    pp[0, 2, 0] = _pack_phys_seat([32], [32], opp_riichi=True, dora_red=3)
    pp[0, 2, 1] = _pack_phys_seat([4], [4], opp_riichi=False, dora_red=2)
    #   k=3: fails tenpai_non_rii (opp2 is falsely tenpai!)
    pp[0, 3, 0] = _pack_phys_seat([32], [32], opp_riichi=True, dora_red=4)
    pp[0, 3, 1] = _pack_phys_seat([4], [4], opp_riichi=False, dora_red=1)
    pp[0, 3, 2] = _pack_phys_seat([11], [11], opp_riichi=False, dora_red=1)
    #   k=4: matches tenpai_non_rii (even though opp0 Riichi not tenpai — Riichi ignored in mode 1!)
    pp[0, 4, 1] = _pack_phys_seat([20], [20], opp_riichi=False, dora_red=0)

    # Root 1 proposals: k=0 matches tenpai_non_rii + lr_shortlist (dora=1 != 4), ZERO worlds match value!
    pp[1, 0, 0] = _pack_phys_seat([10], [10], opp_riichi=False, dora_red=1)
    # Root 2 proposals: safe on shortlist {5}; k=0,1 match all 3 modes (k=1 has lr on non-shortlist 9!).
    pp[2, 0, 0] = _pack_phys_seat([8], [8], opp_riichi=True, dora_red=0)
    pp[2, 1, 0] = _pack_phys_seat([9], [9], opp_riichi=True, dora_red=5)
    pp[2, 2, 1] = _pack_phys_seat([5], [5], opp_riichi=False, dora_red=1)  # fails non-Riichi tenpai
    pp[2, 3, 0] = _pack_phys_seat([5], [5], opp_riichi=True, dora_red=1)  # fails lr_shortlist!
    pp[2, 4, 0] = _pack_phys_seat([5], [5], opp_riichi=True, dora_red=4)  # fails lr_shortlist!

    # Mode 1: tenpai_non_rii
    w1, wv1, lw1, st1 = _condition_worlds_on_truth_mask(
        w_prop, wv_prop, pp, base_lw, w_true, pt, cand_m, "tenpai_non_rii"
    )
    assert wv1[0].tolist() == [1, 1, 1, 0, 1]
    assert wv1[1].tolist() == [1, 0, 0, 0, 0]
    assert wv1[2].tolist() == [1, 1, 0, 1, 1]
    assert st1["matched_root_rate"] == 1.0 and st1["fallback_true_rate"] == 0.0
    # Preserves exact base_lw on matched worlds and -inf on non-matched; zero w_true leakage!
    np.testing.assert_array_equal(lw1[0, [0, 1, 2, 4]], base_lw[0, [0, 1, 2, 4]])
    assert math.isinf(lw1[0, 3]) and lw1[0, 3] < 0.0
    np.testing.assert_array_equal(w1, w_prop)

    # Mode 2: lr_shortlist (strict subset of Mode 1)
    w2, wv2, lw2, st2 = _condition_worlds_on_truth_mask(
        w_prop, wv_prop, pp, base_lw, w_true, pt, cand_m, "lr_shortlist"
    )
    assert wv2[0].tolist() == [0, 1, 1, 0, 0]
    assert wv2[1].tolist() == [1, 0, 0, 0, 0]
    assert wv2[2].tolist() == [1, 1, 0, 0, 0]
    assert bool(np.all(wv2 <= wv1))
    assert st2["fallback_true_rate"] == 0.0
    np.testing.assert_array_equal(lw2[0, [1, 2]], base_lw[0, [1, 2]])
    np.testing.assert_array_equal(w2, w_prop)

    # Mode 3: lr_shortlist_value (root 0 -> k=2 only; root 1 -> 0 match -> injects w_true at slot 0!;
    #   root 2 -> safe shortlist, so k=0,1 remain identical to Mode 2!)
    w3, wv3, lw3, st3 = _condition_worlds_on_truth_mask(
        w_prop, wv_prop, pp, base_lw, w_true, pt, cand_m, "lr_shortlist_value"
    )
    assert wv3[0].tolist() == [0, 0, 1, 0, 0]
    assert wv3[1].tolist() == [1, 0, 0, 0, 0]
    np.testing.assert_array_equal(w3[1, 0], w_true[1])
    assert lw3[1, 0] == 0.0 and bool(np.all(np.isneginf(lw3[1, 1:])))
    assert wv3[2].tolist() == [1, 1, 0, 0, 0]
    assert math.isclose(st3["fallback_true_rate"], 1.0 / 3.0, abs_tol=1.0e-12)
    assert math.isclose(st3["matched_root_rate"], 2.0 / 3.0, abs_tol=1.0e-12)

    with pytest.raises(ValueError, match="Unsupported semi-oracle mode"):
        _condition_worlds_on_truth_mask(
            w_prop, wv_prop, pp, base_lw, w_true, pt, cand_m, "bad_mode"
        )
