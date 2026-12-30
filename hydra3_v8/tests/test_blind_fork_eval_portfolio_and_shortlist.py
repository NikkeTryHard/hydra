from __future__ import annotations

try:
    from _blind_fork_eval_common import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_DISCARD,
        Any,
        Path,
        _eval_config_on_bank,
        _pack_phys_seat,
        build_arg_parser,
        extract_world_summary_physics_4d,
        fit_deployment_pool_residual,
        grade_paired_disagreements_symmetric,
        infonce_systematic_resample_np,
        math,
        np,
        pytest,
        resolve_eval_rollout_portfolio,
        run_compare,
        shortlist_proposal_capacity_stages,
        sys,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._blind_fork_eval_common import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_DISCARD,
        Any,
        Path,
        _eval_config_on_bank,
        _pack_phys_seat,
        build_arg_parser,
        extract_world_summary_physics_4d,
        fit_deployment_pool_residual,
        grade_paired_disagreements_symmetric,
        infonce_systematic_resample_np,
        math,
        np,
        pytest,
        resolve_eval_rollout_portfolio,
        run_compare,
        shortlist_proposal_capacity_stages,
        sys,
    )


def test_symmetric_eval_portfolio_and_arm_order_independence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Fix 4: arm-independent `--eval-rollout-ckpts` + exact `compare(A, B) == -compare(B, A)`."""
    ap = build_arg_parser()
    parsed_def = ap.parse_args(["compare", "--bank", "b.npz", "--cand-ckpt", "champ.st"])
    assert parsed_def.eval_rollout_ckpts == ""
    assert resolve_eval_rollout_portfolio("champ.st", parsed_def.eval_rollout_ckpts) == (
        "champ.st",
    )
    parsed_exp = ap.parse_args(
        [
            "compare",
            "--bank",
            "b.npz",
            "--cand-ckpt",
            "champ.st",
            "--eval-rollout-ckpts",
            "g1.st, g2.st",
        ]
    )
    assert resolve_eval_rollout_portfolio("champ.st", parsed_exp.eval_rollout_ckpts) == (
        "g1.st",
        "g2.st",
    )

    # Canonicalized pair grading is bit-for-bit anti-symmetric even with slot-order-biased noise!
    act_a = np.array([10, 5, 8, 12, 3, 9], dtype=np.int32)
    act_b = np.array([4, 5, 19, 2, 7, 1], dtype=np.int32)
    w_tv = np.array([1, 1, 1, 1, 0, 1], dtype=np.uint8)

    def _biased_slot_rollout(dis_idx: np.ndarray, rca: list[np.ndarray]) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for gi, pair in zip(dis_idx.tolist(), rca):
            # Deliberately add slot-0 vs slot-1 asymmetric term; canonical [min, max] neutralizes it!
            a0, a1 = int(pair[0]), int(pair[1])
            q0 = np.array([0.01 * a0 + 0.003 * gi, 0.02 * a0 - 0.001 * gi], dtype=np.float64)
            q1 = np.array([0.01 * a1 + 0.007 * gi, 0.02 * a1 + 0.005 * gi], dtype=np.float64)
            out.append(np.stack([q0, q1], axis=0))
        return out

    d_ab, dm_ab = grade_paired_disagreements_symmetric(act_a, act_b, w_tv, _biased_slot_rollout)
    d_ba, dm_ba = grade_paired_disagreements_symmetric(act_b, act_a, w_tv, _biased_slot_rollout)
    np.testing.assert_array_equal(dm_ab, dm_ba)
    np.testing.assert_array_equal(d_ba, -d_ab)
    assert d_ab[4] == 0.0 and not bool(dm_ab[4])

    # End-to-end run_compare symmetry test across two DIFFERENT arm portfolios!
    bank_p = tmp_path / "mini_bank.npz"
    n_roots = 6
    np.savez(
        bank_p,
        state_bytes=np.zeros((n_roots, 8), dtype=np.uint8),
        w_true=np.zeros((n_roots, 4, 37), dtype=np.uint8),
        w_true_valid=np.array([1, 1, 1, 1, 1, 0], dtype=np.uint8),
        phys_true=np.zeros((n_roots, 3, 4), dtype=np.uint32),
        match_cluster_id=np.array([10, 10, 20, 20, 30, 40], dtype=np.int64),
        margin=np.array([0.5, 1.0, 2.5, 3.0, 0.8, 0.4], dtype=np.float32),
        is_threat=np.array([0, 1, 1, 0, 1, 0], dtype=np.uint8),
        opp_riichi=np.zeros((n_roots, 3), dtype=np.uint8),
        stratum_id=np.array([0, 0, 1, 2, 0, 0], dtype=np.uint8),
        stratum_seen_cnt=np.array([100, 50, 350], dtype=np.int64),
        stratum_kept_cnt=np.array([4, 1, 1], dtype=np.int64),
        meta_json=np.asarray('{"margin_thr": 2.0}'),
    )
    champ = str(tmp_path / "champ.st")
    pf_a = str(tmp_path / "pf_a.st")
    pf_b = str(tmp_path / "pf_b.st")

    class _FakeMod:
        def __init__(self, pf: tuple[str, ...]) -> None:
            self.portfolio_paths = pf
            self.portfolio_cfgs = ()
            self.portfolio_infs = ()
            self.jits_by_cfg: dict[Any, Any] = {}
            self.pub_splits: dict[int, tuple[int, int]] = {}
            self.rollout_buckets = (16,)
            self.wave_cap = 16
            self.sharding = None
            self.infonce_jit = None
            self.infonce_params = None
            self.infonce_use_physics = False
            self.is_cpu = True
            self.hero_meta: dict[str, str] = {}
            self.infonce_meta = None
            self.hero_fwd_p: dict[str, Any] = {}

    class _FakeSP:
        def load_vgrp(self, _path: str) -> None:
            return None

    eval_mods_seen: list[tuple[str, ...]] = []

    class _FakeEng:
        def __init__(self, mod: _FakeMod) -> None:
            self._mod = mod

        def _run_stage_rollouts(
            self,
            sb_c: Any,
            w_d: Any,
            wv_d: Any,
            rcp: Any,
            rca: list[np.ndarray],
            ws: int,
            we: int,
            seed: int,
            q_d: list[np.ndarray],
        ) -> None:
            del sb_c, w_d, wv_d, rcp, ws, we, seed
            eval_mods_seen.append(self._mod.portfolio_paths)
            pf_bias = 1.0 if self._mod.portfolio_paths == (champ,) else 10.0
            for j, pair in enumerate(rca):
                q_d[j][0, :] = pf_bias * (0.05 * float(pair[0]))
                q_d[j][1, :] = pf_bias * (0.05 * float(pair[1]))

        def close(self) -> None:
            return None

    import types

    import hydra3_v8.blind_fork_eval as bfe

    fake_pkg = types.ModuleType("hydra3_tpu")
    fake_cfg = types.ModuleType("hydra3_tpu.config")
    fake_cfg.payoff_vector = lambda _m="arena": np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32)  # type: ignore[attr-defined]
    fake_ext_pkg = types.ModuleType("hydra3_tpu.ext")
    fake_ext_mod = types.ModuleType("hydra3_tpu.ext.eval_ext_tpu")
    fake_ext_mod.atomic_write_json = lambda _p, _d: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "hydra3_tpu", fake_pkg)
    monkeypatch.setitem(sys.modules, "hydra3_tpu.config", fake_cfg)
    monkeypatch.setitem(sys.modules, "hydra3_tpu.ext", fake_ext_pkg)
    monkeypatch.setitem(sys.modules, "hydra3_tpu.ext.eval_ext_tpu", fake_ext_mod)
    monkeypatch.setattr(bfe, "_tpu_ext", lambda: object())
    monkeypatch.setattr(bfe.rt, "resolve_vgrp_ckpt_path", lambda _p: Path("vgrp.bin"))
    monkeypatch.setattr(
        bfe.rt,
        "load_tpu_search_models",
        lambda **kw: _FakeMod(tuple(kw["portfolio_paths"])),
    )
    monkeypatch.setattr(bfe.rt, "create_belief_search_pool", lambda *_a, **_kw: _FakeSP())
    monkeypatch.setattr(bfe, "_run_root_actor_batched", lambda *_a, **_kw: {})
    monkeypatch.setattr(bfe, "_make_engine", lambda _c, _m, _s, mod, _u, _b=0.0: _FakeEng(mod))

    def _fake_eval_cfg(
        label: str, cfg_d: dict[str, Any], *_a: Any
    ) -> tuple[np.ndarray, dict[str, Any]]:
        is_pfa = cfg_d.get("rollout_ckpts") == pf_a
        acts = np.array([1, 2, 9, 4, 7, 8] if is_pfa else [5, 2, 3, 6, 1, 0], dtype=np.int32)
        return acts, {"label": label, "n_hard": 6, "coverage": {}, "danger": {}}

    monkeypatch.setattr(bfe, "_eval_config_on_bank", _fake_eval_cfg)

    args_ab = ap.parse_args(
        [
            "compare",
            "--bank",
            str(bank_p),
            "--cand-ckpt",
            champ,
            "--config-a",
            f'{{"rollout_ckpts": "{pf_a}"}}',
            "--config-b",
            f'{{"rollout_ckpts": "{pf_b}"}}',
            "--k-eval",
            "4",
        ]
    )
    args_ba = ap.parse_args(
        [
            "compare",
            "--bank",
            str(bank_p),
            "--cand-ckpt",
            champ,
            "--config-a",
            f'{{"rollout_ckpts": "{pf_b}"}}',
            "--config-b",
            f'{{"rollout_ckpts": "{pf_a}"}}',
            "--k-eval",
            "4",
        ]
    )
    res_ab = run_compare(args_ab)
    res_ba = run_compare(args_ba)

    # Both orders graded strictly with shared champion portfolio `(champ,)`, NEVER arm A's pf_a/pf_b!
    assert eval_mods_seen == [(champ,), (champ,)]
    assert res_ab["eval_rollout_portfolio"] == [champ]
    assert res_ba["eval_rollout_portfolio"] == [champ]
    assert res_ab["metric"] == "paired_decision_utility_delta"
    assert "Performance Difference Lemma" in res_ab["metric_note"]
    assert res_ab["ht_deployment"] is not None and res_ba["ht_deployment"] is not None
    for view in ("bank_mixture", "ht_deployment"):
        for stratum in ("all", "inside_gate", "outside_gate", "threat"):
            s_ab, s_ba = res_ab[view][stratum], res_ba[view][stratum]
            assert math.isclose(
                s_ab["paired_decision_utility_delta"],
                -s_ba["paired_decision_utility_delta"],
                abs_tol=1.0e-12,
            )
            assert math.isclose(
                s_ab["paired_decision_utility_se"],
                s_ba["paired_decision_utility_se"],
                abs_tol=1.0e-12,
            )
            assert math.isclose(s_ab["z_score"], -s_ba["z_score"], abs_tol=1.0e-12)


def test_wave14_deployment_pool_residual_coercivity_and_no_wp_eq_wt_mask() -> None:
    """Wave-12B: full-vector ridge coercivity on separable data + `wp == wt` NEVER masked."""
    rng = np.random.default_rng(141212)
    n_rows, k_tot = 100, 20

    # 1) Completely linearly separable data: col 0 strictly dominates cols 1..K-1 on ALL features!
    #    Without full-vector ridge on (a, b), L_dep -> -inf and (a, b) diverge to +inf!
    s_sep = np.full((n_rows, k_tot), -2.0, dtype=np.float64)
    s_sep[:, 0] = 4.0
    l_sep = np.full((n_rows, k_tot), -1.5, dtype=np.float64)
    l_sep[:, 0] = 2.5
    pf_sep = rng.uniform(0.0, 0.2, size=(n_rows, k_tot, 4))
    pf_sep[:, 0, :] = 1.0
    vp_sep = np.ones((n_rows, k_tot - 1), dtype=np.uint8)

    res_lo = fit_deployment_pool_residual(s_sep, l_sep, pf_sep, vp_sep, k_folds=5, ridge_l2=0.5)
    res_hi = fit_deployment_pool_residual(s_sep, l_sep, pf_sep, vp_sep, k_folds=5, ridge_l2=5.0)
    assert res_lo["n_roots"] == n_rows and res_lo["k_pool"] == k_tot - 1
    assert set(res_lo["cv_arms"].keys()) == {
        "infonce_only",
        "infonce_plus_sb",
        "dep_2d",
        "dep_phys",
    }
    for arm_nm, st in res_lo["cv_arms"].items():
        for mk in ("l_dep", "nll", "top1", "top5", "top16", "mean_rank", "ess"):
            assert math.isfinite(st[mk]), f"non-finite {arm_nm}.{mk}={st[mk]}"
        assert st["ess"] >= 1.0
    # Strict coercivity: all fitted params finite and stronger ridge shrinks strictly toward (1, 0, 0).
    f2_lo, f2_hi = res_lo["full_fit"]["dep_2d"], res_hi["full_fit"]["dep_2d"]
    fp_lo, fp_hi = res_lo["full_fit"]["dep_phys"], res_hi["full_fit"]["dep_phys"]
    assert abs(f2_lo["alpha"]) < 50.0 and abs(f2_lo["beta"]) < 50.0
    assert abs(f2_hi["alpha"] - 1.0) < abs(f2_lo["alpha"] - 1.0)
    assert abs(f2_hi["beta"]) < abs(f2_lo["beta"])
    assert np.linalg.norm(fp_hi["gamma"]) < np.linalg.norm(fp_lo["gamma"])

    # 2) CRITICAL SAFEGUARD: wp == wt (col 1 identical to col 0) MUST NOT be masked out of pool C!
    s_dup = np.full((40, 10), -10.0, dtype=np.float64)
    s_dup[:, 0] = 3.0
    s_dup[:, 1] = 3.0  # Exact copy of w* inside deployment pool C!
    l_dup = np.full((40, 10), -10.0, dtype=np.float64)
    l_dup[:, 0] = 2.0
    l_dup[:, 1] = 2.0
    pf_dup = np.zeros((40, 10, 4), dtype=np.float64)
    pf_dup[:, 0, :] = 0.5
    pf_dup[:, 1, :] = 0.5
    vp_dup = np.ones((40, 9), dtype=np.uint8)
    vp_dup[:, -1] = 0  # Last pool world invalid (must be masked)
    res_dup = fit_deployment_pool_residual(s_dup, l_dup, pf_dup, vp_dup, k_folds=5, ridge_l2=0.1)
    assert res_dup["n_invalid_prop"] == 40
    # Because col 1 == col 0 is kept in C, infonce_only ties col 1 -> rank == 1.5 and L_dep >= 0!
    io = res_dup["cv_arms"]["infonce_only"]
    assert math.isclose(io["mean_rank"], 1.5, abs_tol=1.0e-12)
    assert io["l_dep"] >= -1.0e-6 and io["l_dep"] < 0.05

    # Also verify extract_world_summary_physics_4d shapes and [0, 1] bounds.
    phys = np.zeros((2, 3, 3, 4), dtype=np.uint32)
    phys[0, 0, 0] = _pack_phys_seat([4, 5], [4], wait_live=6, dora_red=4)
    pf4 = extract_world_summary_physics_4d(phys)
    assert pf4.shape == (2, 3, 4)
    assert float(np.min(pf4)) >= 0.0 and float(np.max(pf4)) <= 1.0
    assert math.isclose(float(pf4[0, 0, 0]), 1.0 / 3.0, abs_tol=1e-12)
    assert math.isclose(float(pf4[0, 0, 1]), 1.0 / 3.0, abs_tol=1e-12)
    assert math.isclose(float(pf4[0, 0, 2]), (6.0 / 12.0) / 3.0, abs_tol=1e-12)
    assert math.isclose(float(pf4[0, 0, 3]), 1.0 / 3.0, abs_tol=1e-12)


def test_wave14_shortlist_proposal_capacity_stages_ot_bound() -> None:
    """Wave-12B: 3-stage OT capacity bound `P_sel <= P_cov` and nested stage monotonicity."""
    rng = np.random.default_rng(14333)
    g_cnt, k_pre, k_post = 6, 192, 64
    pt = np.zeros((g_cnt, 3, 4), dtype=np.uint32)
    pp_pre = np.zeros((g_cnt, k_pre, 3, 4), dtype=np.uint32)
    desc = np.full((g_cnt, 32, 16), -1, dtype=np.int8)
    cands: list[np.ndarray] = []

    for g in range(g_cnt):
        # 2 shortlisted discard actions per root: face 4 and face 10.
        desc[g, 0, DESC_COL_KIND], desc[g, 0, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 4
        desc[g, 1, DESC_COL_KIND], desc[g, 1, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 10
        cands.append(np.array([0, 1], dtype=np.int32))
        if g < 4:
            pt[g, 0] = _pack_phys_seat([4], [4], opp_riichi=True, dora_red=4 if g < 2 else 1)
        # Put legal Ron hits at specific strata so prefix_16 <= prefix_32 <= post_64 <= pre_192!
        if g == 0:
            pp_pre[g, 5, 0] = _pack_phys_seat([4], [4], dora_red=4)  # inside prefix_16
        elif g == 1:
            pp_pre[g, 20, 0] = _pack_phys_seat([4], [4], dora_red=4)  # inside prefix_32 only
        elif g == 2:
            pp_pre[g, 45, 0] = _pack_phys_seat([4], [4], dora_red=1)  # inside post_64 only
        elif g == 3:
            pp_pre[g, 150, 0] = _pack_phys_seat([4], [4], dora_red=1)  # inside pre_192 only

    pp_post = pp_pre[:, :k_post].copy()
    w_post = rng.dirichlet(np.ones(k_post), size=g_cnt)
    cap = shortlist_proposal_capacity_stages(
        pp_pre, pp_post, pt, desc, cands, weights_post=w_post, sh_prefixes=(32, 16)
    )
    assert cap["n_pairs"] == 12
    st = cap["stages"]
    assert set(st.keys()) == {"pre_resample", "post_resample", "prefix_32", "prefix_16"}
    for tag in ("legal_ron", "high_value_ron"):
        for s_nm in ("pre_resample", "post_resample", "prefix_32", "prefix_16"):
            m = st[s_nm][tag]
            assert 0.0 <= m["p_sel"] <= m["p_cov"] + 1.0e-12
            assert math.isclose(m["ot_floor"], m["p_event"] - m["p_cov"], abs_tol=1.0e-12)
            assert math.isclose(m["ot_floor_pos"], max(0.0, m["ot_floor"]), abs_tol=1.0e-12)
        assert (
            st["prefix_16"][tag]["p_cov"]
            <= st["prefix_32"][tag]["p_cov"]
            <= st["post_resample"][tag]["p_cov"]
            <= st["pre_resample"][tag]["p_cov"]
        )
    # Exact check on legal_ron prevalence & strict drops across nested budgets:
    # True events: 4/12; pre covers 4/12, post_64 covers 3/12, prefix_32 covers 2/12, prefix_16 covers 1/12!
    assert math.isclose(st["pre_resample"]["legal_ron"]["p_event"], 4.0 / 12.0, abs_tol=1e-12)
    assert math.isclose(st["pre_resample"]["legal_ron"]["p_cov"], 4.0 / 12.0, abs_tol=1e-12)
    assert math.isclose(st["post_resample"]["legal_ron"]["p_cov"], 3.0 / 12.0, abs_tol=1e-12)
    assert math.isclose(st["prefix_32"]["legal_ron"]["p_cov"], 2.0 / 12.0, abs_tol=1e-12)
    assert math.isclose(st["prefix_16"]["legal_ron"]["p_cov"], 1.0 / 12.0, abs_tol=1e-12)
    assert math.isclose(st["prefix_16"]["legal_ron"]["ot_floor"], 3.0 / 12.0, abs_tol=1e-12)


def test_wave16_lean_conformance_resample_capacity_and_seb_guard() -> None:
    """Wave-16 P0/P1: uint32 physics resampling, capacity validation/no-clone, SEB fail-fast."""
    # 1) P0: infonce_systematic_resample_np preserves arbitrary trailing shape (3, 4) & uint32 bits.
    n_roots, k_pre, k_post = 4, 96, 32
    p_pre = np.zeros((n_roots, k_pre, 3, 4), dtype=np.uint32)
    p_true = np.zeros((n_roots, 3, 4), dtype=np.uint32)
    desc = np.full((n_roots, 32, 16), -1, dtype=np.int8)
    cands: list[np.ndarray] = []
    for g in range(n_roots):
        desc[g, 0, DESC_COL_KIND], desc[g, 0, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 19
        cands.append(np.array([0], dtype=np.int32))
        # High-bit face 19 + dora_red=5 (bits 24..31) would corrupt under uint8 truncation!
        word_hv = _pack_phys_seat([19], [19], opp_riichi=True, dora_red=5)
        p_true[g, 0] = word_hv
        p_pre[g, 0, 0] = word_hv
    wv = np.ones((n_roots, k_pre), dtype=np.uint8)
    scores = np.full((n_roots, k_pre), -20.0, dtype=np.float64)
    scores[:, 0] = 20.0  # Concentrates mass on world 0 with high-bit uint32 word_hv.
    p_post, wv_post, ess = infonce_systematic_resample_np(p_pre, wv, scores, k_post, 1.0, seed=1616)
    assert p_post.shape == (n_roots, k_post, 3, 4) and p_post.dtype == np.uint32
    assert wv_post.shape == (n_roots, k_post) and int(np.sum(wv_post)) == n_roots * k_post
    assert bool(np.all(np.isfinite(ess)))
    np.testing.assert_array_equal(p_post[:, 0, 0], p_true[:, 0])
    # End-to-end calibrate-sb capacity check on resampled uint32 physics:
    cap_cal = shortlist_proposal_capacity_stages(
        p_pre, p_post, p_true, desc, cands, sh_prefixes=(16,)
    )
    assert math.isclose(
        cap_cal["stages"]["post_resample"]["high_value_ron"]["p_cov"], 1.0, abs_tol=1.0e-12
    )
    # Also verify float32 payload preservation with arbitrary trailing shape (2,).
    f_in = np.arange(2 * 8 * 2, dtype=np.float32).reshape(2, 8, 2) + np.float32(0.25)
    f_out, _, _ = infonce_systematic_resample_np(
        f_in, np.ones((2, 8), dtype=np.uint8), np.zeros((2, 8)), 4, 1.0, seed=7
    )
    assert f_out.shape == (2, 4, 2) and f_out.dtype == np.float32

    # 2) P1: shortlist_proposal_capacity_stages omits pre_resample when phys_pre_u32 is None
    # and rejects negative / non-finite / mismatched weights_post or shapes.
    cap_none = shortlist_proposal_capacity_stages(
        None, p_post, p_true, desc, cands, sh_prefixes=(16,)
    )
    assert "pre_resample" not in cap_none["stages"]
    assert set(cap_none["stages"].keys()) == {"post_resample", "prefix_16"}

    w_neg = np.ones((n_roots, k_post), dtype=np.float64)
    w_neg[0, 3] = -1.0e-6
    with pytest.raises(ValueError, match="weights_post"):
        shortlist_proposal_capacity_stages(
            None, p_post, p_true, desc, cands, weights_post=w_neg, sh_prefixes=(16,)
        )
    w_nan = np.ones((n_roots, k_post), dtype=np.float64)
    w_nan[1, 0] = math.nan
    with pytest.raises(ValueError, match="weights_post"):
        shortlist_proposal_capacity_stages(
            None, p_post, p_true, desc, cands, weights_post=w_nan, sh_prefixes=(16,)
        )
    with pytest.raises(ValueError, match="weights_post"):
        shortlist_proposal_capacity_stages(
            None,
            p_post,
            p_true,
            desc,
            cands,
            weights_post=np.ones((n_roots, k_post + 1), dtype=np.float64),
        )
    with pytest.raises(ValueError, match="phys_pre_u32"):
        shortlist_proposal_capacity_stages(
            np.zeros((n_roots + 1, k_pre, 3, 4), dtype=np.uint32), p_post, p_true, desc, cands
        )

    # 3) P1: _eval_config_on_bank fails fast if seb_lam > 0.0 and b2_danger_probs is absent.
    import types

    from hydra3_v8.search_v8_tpu import V8SearchConfig

    class _DummyMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb_list: list[bytes], *_a: Any, K: int, **_kw: Any
        ) -> dict[str, Any]:
            g = len(sb_list)
            return {
                "worlds_4x37": np.zeros((g, K, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

        def compute_world_physics_batch(
            self, _sp: Any, sb_list: list[bytes], worlds: np.ndarray, *_a: Any
        ) -> np.ndarray:
            return np.zeros((len(sb_list), int(worlds.shape[1]), 3, 4), dtype=np.uint32)

    bank_min = {
        "tok_pub": np.zeros((1, 39, 128), dtype=np.uint16),
        "desc_bk": np.zeros((1, 32, 16), dtype=np.int8),
        "legal_counts": np.array([2], dtype=np.int32),
        "cand_actions": np.array([[0, 1] + [0] * 30], dtype=np.int32),
        "phys_true": np.zeros((1, 3, 4), dtype=np.uint32),
        "opp_riichi": np.array([False], dtype=np.bool_),
    }
    bank_min["desc_bk"][0, 0, DESC_COL_KIND] = KIND_DISCARD
    bank_min["desc_bk"][0, 0, DESC_COL_PRIMARY_FACE] = 4
    bank_min["desc_bk"][0, 1, DESC_COL_KIND] = KIND_DISCARD
    bank_min["desc_bk"][0, 1, DESC_COL_PRIMARY_FACE] = 5
    actor_no_b2d = {
        "action_logits": np.array([[0.1, 0.0] + [-10.0] * 30], dtype=np.float32),
        "b1_probs": np.full((1, 4, 37), 0.25, dtype=np.float32),
        "b2_wait_probs": np.full((1, 3, 34), 0.1, dtype=np.float32),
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
    base_cfg = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=4,
        margin_thr=2.0,
        shortlist_m=2,
        min_prior=0.0,
    )
    with pytest.raises(ValueError, match="b2_danger_probs"):
        _eval_config_on_bank(
            "seb_missing_b2d",
            {"seb_lam": 1.0, "seb_ess_floor": 0.25},
            base_cfg,
            bank_min,
            [b"S0"],
            actor_no_b2d,
            mod_min,
            _DummyMext(),
            None,
            np.array([1.0, 0.0, 0.0, -1.0], dtype=np.float32),
        )
