from __future__ import annotations

from ._common import (
    Path,
    V8SearchConfig,
    _assert_raises,
    _normalize_negative_csv_argv,
    assign_world_portfolio_models,
    build_arg_parser,
    build_shortlist,
    math,
    np,
    parse_dep_phys_gamma,
    parse_rollout_portfolio,
    plan_seq_halving_stages,
    resolve_b2_logit_bias,
    resolve_vgrp_ckpt_path,
    select_v8_search_action,
    select_v8_seq_halving,
    tempfile,
)


def test_god_equation_arithmetic_kl_anchor_crn_and_strategy_fusion() -> None:
    """Verify exact God Equation arithmetic, tau=0 vs tau>0 KL anchoring, CRN SE, and Frank-Basin."""
    log_pi = np.log(np.array([0.80, 0.15, 0.05], dtype=np.float64))
    q_worlds = np.array(
        [
            [0.10, 0.12, 0.08, 0.10],
            [0.18, 0.20, 0.16, 0.18],
            [0.00, 0.02, -0.02, 0.00],
        ],
        dtype=np.float64,
    )
    weights = np.array([1.0, 2.0, 1.0, 4.0], dtype=np.float64)
    p_w = weights / np.sum(weights)
    expected_q_bar = q_worlds @ p_w

    dec_no_kl = select_v8_search_action(log_pi, q_worlds, weights, tau=0.0)
    assert dec_no_kl.best_m == 1
    np.testing.assert_allclose(dec_no_kl.q_bar, expected_q_bar, atol=1.0e-12)
    np.testing.assert_allclose(dec_no_kl.scores, expected_q_bar, atol=1.0e-12)
    assert math.isclose(dec_no_kl.crn_se, 0.0, abs_tol=1.0e-12)

    # Strong KL anchor tau=0.10 overrides modest +0.08 Q gain (0.10 * ln(0.15/0.80) = -0.1674).
    dec_kl = select_v8_search_action(log_pi, q_worlds, weights, tau=0.10)
    np.testing.assert_allclose(dec_kl.scores, expected_q_bar + 0.10 * log_pi, atol=1.0e-12)
    assert dec_kl.best_m == 0
    assert dec_kl.crn_se == 0.0

    # CRN variance reduction vs independent world draws.
    rng = np.random.default_rng(2026)
    k_w = 256
    world_luck = rng.normal(0.0, 1.0, size=k_w)
    noise_small = rng.normal(0.0, 0.05, size=k_w)
    q_crn = np.stack([world_luck, world_luck + 0.10 + noise_small], axis=0)
    q_indep = np.stack([world_luck, rng.normal(0.0, 1.0, size=k_w) + 0.10 + noise_small], axis=0)
    w_unif = np.ones((k_w,), dtype=np.float64)
    dec_crn = select_v8_search_action(np.log([0.5, 0.5]), q_crn, w_unif, tau=0.0)
    dec_indep = select_v8_search_action(np.log([0.5, 0.5]), q_indep, w_unif, tau=0.0)
    assert dec_crn.best_m == 1
    assert dec_crn.crn_se < 0.1 * dec_indep.crn_se

    # Frank-Basin 2-world Strategy Fusion counterexample:
    # World 0 favors Push-A (+1.0), World 1 favors Push-B (+1.0), Safe Fold gets +0.4 in both.
    # Naive per-world argmax picks Push-A / Push-B (E_w[max Q] = +1.0, never Fold).
    # Pooled God Equation E_w[Q] picks Safe Fold (+0.4 > 0.0) with jensen_gap = +0.6.
    q_fb = np.array([[1.0, -1.0], [-1.0, 1.0], [0.4, 0.4]], dtype=np.float64)
    w_fb = np.array([0.5, 0.5], dtype=np.float64)
    lp_fb = np.log(np.full((3,), 1.0 / 3.0, dtype=np.float64))
    dec_fb = select_v8_search_action(lp_fb, q_fb, w_fb, tau=0.0)
    assert 2 not in set(np.argmax(q_fb, axis=0).tolist())
    assert dec_fb.best_m == 2
    assert math.isclose(dec_fb.q_bar[2], 0.4, abs_tol=1.0e-12)
    assert math.isclose(dec_fb.jensen_gap, 0.6, abs_tol=1.0e-12)
    assert math.isclose(dec_fb.ess_ratio, 1.0, abs_tol=1.0e-12)


def test_seq_halving_exact_crn_pairing_and_survival() -> None:
    """Verify 2-stage (M=4) and 3-stage (M=6) CRN Sequential Halving pairing and survival."""
    assert plan_seq_halving_stages(4, 64, seq_halving=False) == ((0, 64, 1),)
    assert plan_seq_halving_stages(3, 64, seq_halving=True) == ((0, 64, 1),)
    assert plan_seq_halving_stages(4, 16, seq_halving=True) == ((0, 16, 1),)
    assert plan_seq_halving_stages(4, 64, seq_halving=True) == ((0, 32, 2), (32, 64, 1))
    assert plan_seq_halving_stages(6, 256, seq_halving=True) == (
        (0, 64, 3),
        (64, 128, 2),
        (128, 256, 1),
    )

    rng = np.random.default_rng(91000)
    k_tot = 64
    base_luck = rng.normal(0.0, 0.5, size=k_tot)
    true_deltas = np.array([0.00, -0.30, 0.12, -0.20, 0.25, -0.45], dtype=np.float64)
    q_full = base_luck[None, :] + true_deltas[:, None] + rng.normal(0.0, 0.01, size=(6, k_tot))
    log_pi = np.log(np.array([0.30, 0.20, 0.18, 0.12, 0.12, 0.08], dtype=np.float64))
    w_worlds = np.ones((k_tot,), dtype=np.float64)

    calls: list[tuple[tuple[int, ...], int, int]] = []

    def _spy_eval(cand_indices: np.ndarray, w_start: int, w_end: int) -> np.ndarray:
        calls.append((tuple(int(c) for c in cand_indices.tolist()), w_start, w_end))
        return q_full[cand_indices, w_start:w_end]

    dec = select_v8_seq_halving(log_pi, _spy_eval, w_worlds, tau=0.025, seq_halving=True)
    assert calls == [
        ((0, 1, 2, 3, 4, 5), 0, 16),
        ((0, 2, 4), 16, 32),
        ((2, 4), 32, 64),
    ]
    assert sum(len(cs) * (we - ws) for cs, ws, we in calls) == 208 < 6 * k_tot
    full_dec = select_v8_search_action(log_pi, q_full, w_worlds, tau=0.025)
    assert dec.best_m == 4 == full_dec.best_m
    assert math.isclose(dec.scores[4], full_dec.scores[4], abs_tol=1.0e-12)
    assert math.isclose(dec.scores[2], full_dec.scores[2], abs_tol=1.0e-12)
    assert math.isinf(dec.scores[1]) and dec.scores[1] < 0.0


def test_vgrp_fail_fast_missing_and_corrupt() -> None:
    """Verify fail-fast FileNotFoundError on missing V_GRP and ValueError on corrupt header."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        _assert_raises(
            FileNotFoundError, "V_GRP checkpoint", resolve_vgrp_ckpt_path, str(tmp / "no.bin")
        )
        _assert_raises(
            FileNotFoundError,
            "V_GRP checkpoint",
            resolve_vgrp_ckpt_path,
            "",
            search_paths=(tmp / "a.bin", tmp / "b.bin"),
        )
        corrupt = tmp / "corrupt.bin"
        corrupt.write_bytes(b"BADMAGIC" + b"\x00" * 64)
        _assert_raises(ValueError, "Unloadable V_GRP", resolve_vgrp_ckpt_path, str(corrupt))

        valid_dummy = tmp / "valid_vgrp.bin"
        valid_dummy.write_bytes(b"H3GRP2\x00\x00" + b"\x00" * (91772 - 8))
        assert resolve_vgrp_ckpt_path(str(valid_dummy)) == valid_dummy


def test_cli_cleanliness_zero_legacy_flags_and_portfolio_crn_invariance() -> None:
    """Verify zero-bloat CLI flags, zero legacy flags, and 3-ckpt portfolio CRN invariance."""
    parser = build_arg_parser()
    non_help_actions = [a for a in parser._actions if a.dest != "help"]
    all_opt_strings = {opt for a in non_help_actions for opt in a.option_strings}

    # Strict zero-bloat CLI: only the 61 explicit Hydra v8 flags, zero legacy bloat flags.
    assert len(non_help_actions) == 61
    assert "--packed-tok-pub" in all_opt_strings
    assert "--use-residual-cv" in all_opt_strings
    assert "--hard-gate-threat-only" in all_opt_strings
    assert "--hard-gate-b2-danger-thr" in all_opt_strings
    assert "--hard-gate-exclude-calm-hero-rc" in all_opt_strings
    assert "--bernoulli-ep-tau" in all_opt_strings
    assert "--bernoulli-ep-eta" in all_opt_strings
    assert "--bernoulli-ep-include-tenpai" in all_opt_strings
    assert "--mp-pikl-tau" in all_opt_strings
    assert "--mp-pikl-leak-weight" in all_opt_strings
    assert "--mp-pikl-deterministic" in all_opt_strings
    assert "--margin-gate-tau-m" in all_opt_strings
    assert "--ggse-eps" in all_opt_strings
    assert "--hard-root-accum-min" in all_opt_strings
    assert "--hard-root-accum-max-ticks" in all_opt_strings
    assert "--dep-phys-gamma" in all_opt_strings
    legacy_forbidden = (
        "--privq-ckpt",
        "--vpub-ckpt",
        "--bnet-ckpt",
        "--eq-ckpt",
        "--beta-mag",
        "--allow-self-eq",
        "--welch-z0",
        "--use-split-half-guard",
        "--guard-blueprint-veto-pi",
        "--di-guard-z-min",
        "--guard-kan-z-min",
        "--mfmc",
        "--obscuro-topk",
        "--enable-live-wall-le3-solver",
        "--enable-sashikomi-shortlist",
    )
    for bad_flag in legacy_forbidden:
        assert bad_flag not in all_opt_strings, f"Legacy flag leaked into v8 CLI: {bad_flag}"

    args = parser.parse_args(["--cand-ckpt", "a.st", "--opp-ckpt", "b.st"])
    cfg = V8SearchConfig(**vars(args))
    cfg.validate()
    assert cfg.k_worlds == 64
    assert cfg.cohort_batch == 1024
    assert cfg.num_threads == 18
    assert cfg.shortlist_m == 4
    assert math.isclose(cfg.tau, 0.025)
    assert cfg.max_rollout_ply == 256
    assert cfg.seq_halving is False
    assert cfg.agari_certified is True
    assert cfg.sqmc_stage0 is False
    assert cfg.cube_compress is False
    assert cfg.constructive_tenpai is False
    assert cfg.proposal_mode == ""
    assert cfg.resampler == ""
    assert cfg.lpl_calib_json == ""
    assert cfg.joint_dfa_mode == "scarcity_imh"
    assert cfg.adaptive_k is False
    assert math.isclose(cfg.adaptive_alpha, 0.05)
    assert cfg.adaptive_k_min == 32
    assert math.isclose(cfg.safebayes_eta, 0.0)
    assert math.isclose(cfg.safebayes_eps, 1.0e-4)
    assert math.isclose(cfg.safebayes_ess_floor, 0.25)
    assert math.isclose(cfg.threat_margin_thr, -1.0)
    assert cfg.hard_gate_threat_only is False
    assert math.isclose(cfg.hard_gate_b2_danger_thr, 0.0)
    assert cfg.hard_gate_exclude_calm_hero_rc is False
    assert cfg.inject_safe_shortlist is False
    assert cfg.stratify_defensive is False
    assert cfg.collapse_red5_dominated is False
    assert math.isclose(cfg.prior_kl_floor, 0.0)
    assert cfg.oorasu_4th_kl_guard is False
    assert math.isclose(cfg.mp_pikl_tau, 0.0)
    assert math.isclose(cfg.mp_pikl_leak_weight, 0.0)
    assert math.isclose(cfg.margin_gate_tau_m, -1.0)
    assert math.isclose(cfg.ggse_eps, 0.0)
    assert cfg.dep_phys_gamma == ()
    assert cfg.packed_tok_pub is False
    assert cfg.portfolio_paths() == ("a.st",)

    for ok_wv in (6, 8):
        args_pk = parser.parse_args(
            [
                "--cand-ckpt",
                "a.st",
                "--opp-ckpt",
                "b.st",
                "--wire-version",
                str(ok_wv),
                "--packed-tok-pub",
            ]
        )
        cfg_pk = V8SearchConfig(**vars(args_pk))
        cfg_pk.validate()
        assert cfg_pk.packed_tok_pub is True
    _assert_raises(
        ValueError,
        "--packed-tok-pub",
        V8SearchConfig(
            cand_ckpt="a.st", opp_ckpt="b.st", wire_version=7, packed_tok_pub=True
        ).validate,
    )

    args_o4 = parser.parse_args(
        [
            "--cand-ckpt",
            "a.st",
            "--opp-ckpt",
            "b.st",
            "--oorasu-4th-kl-guard",
            "--cube-compress",
        ]
    )
    cfg_o4 = V8SearchConfig(**vars(args_o4))
    cfg_o4.validate()
    assert cfg_o4.oorasu_4th_kl_guard is True
    assert cfg_o4.cube_compress is True

    V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", cube_compress=True, k_worlds=32).validate()
    _assert_raises(
        ValueError,
        "--cube-compress",
        V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", cube_compress=True, k_worlds=16).validate,
    )
    _assert_raises(
        ValueError,
        "--cube-compress",
        V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", cube_compress=True, k_worlds=33).validate,
    )

    args_g6 = parser.parse_args(
        [
            "--cand-ckpt",
            "a.st",
            "--opp-ckpt",
            "b.st",
            "--dep-gamma",
            "0.1,-0.2,0.3,0.0,0.4,-0.15",
        ]
    )
    cfg_g6 = V8SearchConfig(**vars(args_g6))
    cfg_g6.validate()
    assert cfg_g6.dep_phys_gamma == (0.1, -0.2, 0.3, 0.0, 0.4, -0.15)
    # Space-separated negative CSV (and --dep-phys-gamma alias) must parse identically to = form.
    neg_csv = "-0.25,0.1,0,0,0.5,0.2"
    args_neg_sp = parser.parse_args(
        ["--cand-ckpt", "a.st", "--opp-ckpt", "b.st", "--dep-gamma", neg_csv]
    )
    args_neg_eq = parser.parse_args(
        ["--cand-ckpt", "a.st", "--opp-ckpt", "b.st", f"--dep-gamma={neg_csv}"]
    )
    args_neg_alias = parser.parse_args(
        ["--cand-ckpt", "a.st", "--opp-ckpt", "b.st", "--dep-phys-gamma", neg_csv]
    )
    cfg_neg_sp = V8SearchConfig(**vars(args_neg_sp))
    cfg_neg_eq = V8SearchConfig(**vars(args_neg_eq))
    cfg_neg_alias = V8SearchConfig(**vars(args_neg_alias))
    cfg_neg_sp.validate()
    assert cfg_neg_sp.dep_phys_gamma == (-0.25, 0.1, 0.0, 0.0, 0.5, 0.2)
    assert cfg_neg_sp.dep_phys_gamma == cfg_neg_eq.dep_phys_gamma == cfg_neg_alias.dep_phys_gamma
    assert _normalize_negative_csv_argv(["--dep-gamma", neg_csv]) == [f"--dep-gamma={neg_csv}"]
    assert _normalize_negative_csv_argv(["--dep-phys-gamma", "-.5"]) == ["--dep-gamma=-.5"]
    assert _normalize_negative_csv_argv(["--dep-gamma", "--other"]) == ["--dep-gamma", "--other"]
    assert _normalize_negative_csv_argv(["--", "--dep-gamma", neg_csv]) == [
        "--",
        "--dep-gamma",
        neg_csv,
    ]
    assert parse_dep_phys_gamma("") == ()
    _assert_raises(ValueError, "--dep-gamma", parse_dep_phys_gamma, "0.1,bad")
    _assert_raises(
        ValueError,
        "--dep-gamma",
        V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", dep_phys_gamma=(0.1, 0.2, 0.3)).validate,
    )
    _assert_raises(
        ValueError,
        "--dep-gamma",
        V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            dep_phys_gamma=(0.1, float("nan"), 0.0, 0.0, 0.0, 0.0),
        ).validate,
    )

    args_w18 = parser.parse_args(
        [
            "--cand-ckpt",
            "a.st",
            "--opp-ckpt",
            "b.st",
            "--stratify-defensive",
            "--collapse-red5-dominated",
        ]
    )
    cfg_w18 = V8SearchConfig(**vars(args_w18))
    cfg_w18.validate()
    assert cfg_w18.stratify_defensive is True
    assert cfg_w18.collapse_red5_dominated is True

    _assert_raises(
        ValueError,
        "--threat-margin-thr",
        V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", threat_margin_thr=float("nan")).validate,
    )
    _assert_raises(
        ValueError,
        "--prior-kl-floor",
        V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", prior_kl_floor=0.1).validate,
    )
    _assert_raises(
        ValueError,
        "--prior-kl-floor",
        V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", prior_kl_floor=-float("inf")).validate,
    )

    _assert_raises(
        ValueError,
        "--safebayes-eta",
        V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", safebayes_eta=-0.1).validate,
    )
    _assert_raises(
        ValueError,
        "--safebayes-eps",
        V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", safebayes_eps=0.0).validate,
    )
    _assert_raises(
        ValueError,
        "--safebayes-ess-floor",
        V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", safebayes_ess_floor=0.0).validate,
    )
    _assert_raises(
        ValueError,
        "--safebayes-ess-floor",
        V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", safebayes_ess_floor=1.05).validate,
    )

    args_no_cert = parser.parse_args(
        ["--cand-ckpt", "a.st", "--opp-ckpt", "b.st", "--no-agari-certified", "--adaptive-k"]
    )
    cfg_nc = V8SearchConfig(**vars(args_no_cert))
    cfg_nc.validate()
    assert cfg_nc.agari_certified is False
    assert cfg_nc.adaptive_k is True
    _assert_raises(
        ValueError,
        "mutually exclusive",
        V8SearchConfig(
            cand_ckpt="a.st", opp_ckpt="b.st", seq_halving=True, adaptive_k=True
        ).validate,
    )

    portfolio = parse_rollout_portfolio("rl_final.st", "bc.st,rl_mid.st,rl_final.st")
    assert portfolio == ("bc.st", "rl_mid.st", "rl_final.st")
    _assert_raises(ValueError, "1 to 3", parse_rollout_portfolio, "a.st", "a.st,b.st,c.st,d.st")

    w_models_a = assign_world_portfolio_models(k_worlds=64, num_models=len(portfolio))
    w_models_b = assign_world_portfolio_models(k_worlds=64, num_models=len(portfolio))
    np.testing.assert_array_equal(w_models_a, w_models_b)
    assert w_models_a.tolist()[:6] == [0, 1, 2, 0, 1, 2]
    counts = [int(np.sum(w_models_a == p)) for p in range(3)]
    assert max(counts) - min(counts) <= 1

    assert math.isclose(resolve_b2_logit_bias({"b2_pos_weight": "6.0"}), -math.log(6.0))
    assert math.isclose(resolve_b2_logit_bias(None, {"b2_logit_bias": "-1.25"}), -1.25)
    assert math.isclose(resolve_b2_logit_bias(), -math.log(4.0))

    cands, lps = build_shortlist(
        np.array([2.0, 1.8, 0.2, -5.0, -6.0], dtype=np.float32),
        legal_count=5,
        shortlist_m=4,
        min_prior=0.01,
    )
    assert cands.tolist() == [0, 1, 2]
    assert bool(np.all(np.diff(lps) <= 0.0))
