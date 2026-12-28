"""Unit tests for Hydra3 v8 Clean Minimal God-Equation Search Engine.

Zero external test-runner dependency: runs directly via
`python3 -u hydra3_v8/tests/test_search_v8_tpu.py` and stays 100% pytest-compatible.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import types
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

# Allow direct execution via `python3 hydra3_v8/tests/test_search_v8_tpu.py`.
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from hydra3_v8._runtime import (  # noqa: E402
    DESC_COL_FROM_DRAW,
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    DESC_COL_PRIMARY_RED,
    INFONCE_G_BUCKETS,
    KIND_ANKAN,
    KIND_CHI,
    KIND_DAIMINKAN,
    KIND_DISCARD,
    KIND_KAKAN,
    KIND_PON,
    KIND_RIICHI_DISCARD,
    KIND_RON,
    KIND_TSUMO,
    KIND_TSUMOGIRI,
    ROLLOUT_BUCKETS,
    TOK_HERO_SEAT_ROW,
    TOK_MATCH_COL_CERT_BOTTOM,
    TOK_MATCH_COL_CERT_TOP,
    TOK_MATCH_COL_IS_HAITEI,
    TOK_MATCH_COL_IS_OORASU,
    TOK_MATCH_COL_IS_OVERTIME,
    TOK_MATCH_COL_IS_SOUTH4_PLUS,
    TOK_MATCH_COL_OORASU_SUB30K,
    TOK_MATCH_COL_STILL_4TH_ENDS,
    TOK_MATCH_ROW,
    TOK_OPP_SEAT_SLICE,
    TOK_SEAT_COL_MELD_COUNT,
    TOK_SEAT_COL_MELD_COUNT_V71,
    TOK_SEAT_COL_OPEN_MELD_COUNT,
    TOK_SEAT_COL_RANK_4TH,
    TOK_SEAT_COL_RIICHI,
    TOK_SEAT_COL_RIICHI_V71,
    TOK_TILE_COL_IS_MIN_D_SH,
    TOK_TILE_COL_SEEN4,
    _simplified_const_hoisting_enabled,
    _van_der_corput_phi2_np,
    apply_dep_phys_residual_np,
    apply_prior_kl_floor_np,
    apply_root_agari_and_twin_gate_np,
    asympcs_prune_survivors,
    b1_sinkhorn_probs_from_logits,
    build_bound_rollout_bucket_jits,
    build_ext_eval_config,
    build_fused_portfolio_rollout_jits,
    build_rollout_bucket_jits,
    build_v8_summary_dict,
    compute_world_threat_keys_np,
    create_belief_search_pool,
    detect_oorasu_4th_must_push_np,
    detect_s4w_roots_np,
    detect_threat_turns_np,
    ensure_tpu_import_path,
    extract_dep_phys_6d_np,
    extract_genbutsu_np,
    extract_shortlist_has_non_discard_np,
    extract_shortlist_tile_faces_np,
    extract_zero_risk_np,
    infonce_systematic_resample_np,
    inject_safe_shortlist_cand_np,
    load_ckpt_cfg,
    make_sb_actor_wrapper,
    pack_coalesced_flat_pub_u32,
    parse_dep_phys_gamma,
    pick_bucket,
    plan_adaptive_k_stages,
    plan_crn_waves,
    plan_model_grouped_crn_waves,
    recompress_rank_cube_stage2_survivors_np,
    resolve_b2_danger_logit_bias,
    resolve_flat_pub_layout,
    resolve_sb_buckets,
    safebayes_temper_weights_np,
    same_tile_discard_twin_mask_np,
    sample_hard_worlds,
    score_safebayes_riichi_batched,
    score_worlds_infonce_batched,
    select_hard_turn_shortlists_np,
    warmup_v8_tpu_buckets,
)
from hydra3_v8.search_v8_tpu import (  # noqa: E402
    _TAIL_COALESCE_MAX_ACT,
    _TAIL_COALESCE_MAX_PUB,
    _TAIL_COALESCE_MAX_SUM,
    V8SearchConfig,
    V8SearchEngine,
    V8SearchTelemetry,
    _make_root_copy_id,
    _normalize_negative_csv_argv,
    _resolve_progress_log_every,
    assign_world_portfolio_models,
    build_arg_parser,
    build_shortlist,
    derive_anti_gridlock_root_seed,
    parse_rollout_portfolio,
    plan_seq_halving_stages,
    resolve_b2_logit_bias,
    resolve_vgrp_ckpt_path,
    select_v8_final_action_with_anti_gridlock,
    select_v8_search_action,
    select_v8_seq_halving,
)


def _assert_raises(
    exc_type: type[BaseException], match: str, fn: Any, *args: Any, **kw: Any
) -> None:
    try:
        fn(*args, **kw)
    except exc_type as exc:
        if match not in str(exc):
            raise AssertionError(f"Expected {match!r} in {exc!r}") from exc
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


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


def test_engine_portfolio_crn_and_open_leaf_vgrp_fallback() -> None:
    """Exercise V8SearchEngine 3-model portfolio CRN dispatch and open-leaf V_GRP fallback."""
    model_calls: dict[int, int] = {0: 0, 1: 0, 2: 0}

    class _MockExtPool:
        def get_hero_state_bytes_and_actions(
            self, cohort: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            del cohort
            n = int(slots.size)
            aids = np.tile(np.arange(32, dtype=np.int32)[None, :], (n, 1))
            return [b"S" * 16 for _ in range(n)], aids

    class _MockMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, sp: Any, sb_list: list[bytes], *args: Any, K: int, **kw: Any
        ) -> dict[str, Any]:
            del sp, args, kw
            g = len(sb_list)
            return {
                "worlds_4x37": np.zeros((g, K, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    class _MockSearchPool:
        def __init__(self) -> None:
            self.slots: list[dict[str, Any]] = [{}, {}]
            self.vgrp_calls = 0
            self.zero_copy_packs = 0
            self.seen_src_kw: list[tuple[int, ...]] = []

        def load_stage2_wave_ragged(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            del sb_w, pair_root_local
            k_st = int(w_arr.shape[1])
            n_lanes = int(pair_cand_act_id.size) * k_st
            act_ids = np.repeat(pair_cand_act_id, k_st)
            src_kw = np.asarray(kw["src_kw"], dtype=np.int32)
            assert kw.get("auto_step_forced") is True
            self.seen_src_kw.append(tuple(int(x) for x in src_kw[0].tolist()))
            lane_kw = np.tile(src_kw[0], int(pair_cand_act_id.size))
            self.slots[sid] = {
                "active": np.ones((n_lanes,), dtype=np.uint8),
                "latched": np.zeros((n_lanes,), dtype=np.uint8),
                "leaf_util": np.zeros((n_lanes,), dtype=np.float32),
                "act_ids": act_ids,
                "lane_kw": lane_kw,
                "ply": 0,
            }
            return n_lanes

        def pack_slot_flat_pub_u32(self, sid: int, bucket: int) -> np.ndarray:
            del sid
            self.zero_copy_packs += 1
            return np.zeros((bucket * 2,), dtype=np.uint32)

        def pack_slot_flat_pub_indexed_u32(
            self, sid: int, lane_ids: np.ndarray, bucket: int
        ) -> np.ndarray:
            del sid, lane_ids
            return np.zeros((bucket * 2,), dtype=np.uint32)

        def step_wave(self, sid: int, acts: np.ndarray, **kw: Any) -> int:
            del acts, kw
            st = self.slots[sid]
            st["ply"] += 1
            # Latch all lanes except global world 5 & candidate 1 on ply 1 so eval_open_leaves_vgrp runs.
            if st["ply"] == 1:
                keep_open = (st["act_ids"] == 1) & (st["lane_kw"] == 5)
                latch_m = ~keep_open
                st["active"][latch_m] = 0
                st["latched"][latch_m] = 1
                # Candidate action 1 beats blueprint action 0 by +0.40 on every shared world!
                st["leaf_util"][latch_m] = np.where(st["act_ids"][latch_m] == 1, 0.50, 0.10)
            return int(np.sum(st["active"] > 0))

        def eval_open_leaves_vgrp(self, sid: int, payoff: Any = None) -> int:
            del payoff
            st = self.slots[sid]
            open_m = st["active"] > 0
            st["leaf_util"][open_m] = np.where(st["act_ids"][open_m] == 1, 0.50, 0.10)
            self.vgrp_calls += int(np.sum(open_m))
            return int(np.sum(open_m))

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    def _make_mock_jit(model_id: int) -> dict[int, Any]:
        def _fn(inf_p: Any, flat_u32: np.ndarray) -> np.ndarray:
            del inf_p
            model_calls[model_id] += 1
            return np.zeros((int(flat_u32.size) // 2,), dtype=np.int32)

        return {16: _fn, 32: _fn}

    cfg = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        rollout_ckpts="bc.st,mid.st,final.st",
        k_worlds=6,
        shortlist_m=2,
        tau=0.025,
        margin_thr=2.0,
        max_rollout_ply=2,
    )
    sp_mock = _MockSearchPool()
    engine = V8SearchEngine(
        cfg=cfg,
        mext=_MockMext(),
        eval_pool=_MockExtPool(),
        sp=sp_mock,
        root_actor_fn=lambda *a: {
            "action_logits": np.array([[1.2, 1.0] + [-9.0] * 30], dtype=np.float32),
            "b1_probs": np.full((1, 4, 37), 0.25, dtype=np.float32),
            "b2_wait_probs": np.full((1, 3, 34), 0.1, dtype=np.float32),
        },
        portfolio_infer_params=("p0", "p1", "p2"),
        portfolio_rollout_jits=(_make_mock_jit(0), _make_mock_jit(1), _make_mock_jit(2)),
        pub_splits={16: (16, 32), 32: (32, 64)},
        rollout_buckets=(16, 32),
        wave_cap=32,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=-math.log(4.0),
        is_cpu=True,
    )
    prep = {
        "n_hero": 1,
        "hero_tok_pad128_u16": np.zeros((1, 39, 128), dtype=np.uint16),
        "hero_events_u32": np.zeros((1, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((1,), dtype=np.int32),
        "hero_desc_bk": np.zeros((1, 32, 16), dtype=np.int8),
        "hero_legal_counts": np.array([2], dtype=np.int32),
    }
    chosen = engine.select_cohort_actions(0, prep)
    assert chosen.tolist() == [1]  # Overrode blueprint action 0 with higher-EV action 1!
    assert model_calls == {0: 1, 1: 1, 2: 2}  # Pure P=1 waves; model 2 runs 1 extra open-lane ply!
    assert sorted(sp_mock.seen_src_kw) == [(0, 3), (1, 4), (2, 5)]
    assert sp_mock.zero_copy_packs == 4  # Includes ply 1 (n_act=1 < n_lanes=4, same bucket 16)!
    assert sp_mock.vgrp_calls == 1
    td = engine.telemetry.to_dict()
    assert td["search_overrides"] == 1
    assert td["open_leaf_vgrp_evals"] == 1
    assert math.isclose(td["latch_frac"], 11.0 / 12.0, abs_tol=1.0e-12)


def test_midpoint_buckets_and_model_grouped_balanced_waves() -> None:
    """Verify 24-aligned tail + 128-aligned hot buckets (up to 6144), model-grouped P=1 waves."""
    assert ROLLOUT_BUCKETS == (
        24,
        48,
        96,
        128,
        256,
        384,
        512,
        768,
        1024,
        1536,
        2048,
        2560,
        3072,
        3584,
        4096,
        4608,
        5120,
        5632,
        6144,
    )
    assert all((b % 24) == 0 for b in ROLLOUT_BUCKETS if b < 128)
    assert all((b % 128) == 0 for b in ROLLOUT_BUCKETS if b >= 128)
    expected_picks = (
        (1, 24),
        (24, 24),
        (25, 48),
        (48, 48),
        (49, 96),
        (96, 96),
        (97, 128),
        (128, 128),
        (129, 256),
        (257, 384),
        (385, 512),
        (513, 768),
        (769, 1024),
        (1025, 1536),
        (1537, 2048),
        (2049, 2560),
        (2560, 2560),
        (2561, 3072),
        (3073, 3584),
        (3585, 4096),
        (4096, 4096),
        (4097, 4608),
        (4609, 5120),
        (5121, 5632),
        (5633, 6144),
        (6144, 6144),
        (7000, 6144),
    )
    for n_items, exp_b in expected_picks:
        assert pick_bucket(n_items, ROLLOUT_BUCKETS) == exp_b

    # Model-grouped CRN waves on SeqHalving Stage 2 [32, 64) with P=3 portfolio.
    root_cpos = [np.arange(3, dtype=np.int32) for _ in range(70)]
    root_cact = [np.arange(3, dtype=np.int32) + 10 for _ in range(70)]
    waves = plan_model_grouped_crn_waves(
        root_cpos, root_cact, 32, 64, num_models=3, wave_cap=1100, buckets=ROLLOUT_BUCKETS
    )
    # First 3 waves interleave models 0, 1, 2 for 3-slot lockstep execution.
    assert [w.model_idx for w in waves[:3]] == [0, 1, 2]
    covered: set[tuple[int, int, int]] = set()
    for w in waves:
        assert w.world_cols.size > 0
        assert all(32 <= int(k) < 64 and (int(k) % 3) == w.model_idx for k in w.world_cols.tolist())
        assert int(w.pair_cand_pos.size) * int(w.world_cols.size) <= 1100
        for rg, cp in zip(w.pair_root_global.tolist(), w.pair_cand_pos.tolist()):
            for k in w.world_cols.tolist():
                key = (rg, cp, int(k))
                assert key not in covered
                covered.add(key)
    assert len(covered) == 70 * 3 * 32

    # Balanced N-way wave split: 2.1 waves (210 pairs, max_p=100) -> 3 balanced waves, no leftover.
    bal_waves = plan_crn_waves(
        root_cpos, root_cact, k_st=10, wave_cap=1000, buckets=ROLLOUT_BUCKETS
    )
    sizes = [int(w.pair_cand_pos.size) for w in bal_waves]
    assert len(sizes) == 3
    assert sum(sizes) == 210
    assert max(sizes) - min(sizes) <= 3  # (69, 69, 72), never greedy (99, 99, 12)!

    # Balanced 4-cand roots (53 * 4 = 212 pairs, max_p=100) -> 3 balanced waves, no leftover.
    cpos4 = [np.arange(4, dtype=np.int32) for _ in range(53)]
    cact4 = [np.arange(4, dtype=np.int32) for _ in range(53)]
    bal4 = plan_crn_waves(cpos4, cact4, k_st=10, wave_cap=1000, buckets=ROLLOUT_BUCKETS)
    sizes4 = [int(w.pair_cand_pos.size) for w in bal4]
    assert len(sizes4) == 3 and sum(sizes4) == 212 and max(sizes4) - min(sizes4) <= 4

    # Single-model (num_models=1) non-S4W single-wave >=2048 lanes splits evenly into 2 waves.
    cpos_sm = [np.arange(4, dtype=np.int32) for _ in range(25)]
    cact_sm = [np.arange(4, dtype=np.int32) for _ in range(25)]
    sm_waves = plan_crn_waves(
        cpos_sm, cact_sm, k_st=22, wave_cap=4096, buckets=ROLLOUT_BUCKETS, num_models=1
    )
    sm_sizes = [int(w.pair_cand_pos.size) for w in sm_waves]
    assert sm_sizes == [48, 52]

    # Single-model non-S4W wave <2048 lanes stays 1 wave (no forced 2-wave split on small waves).
    sm_small = plan_crn_waves(
        cpos_sm, cact_sm, k_st=10, wave_cap=4096, buckets=ROLLOUT_BUCKETS, num_models=1
    )
    assert len(sm_small) == 1 and int(sm_small[0].pair_cand_pos.size) == 100

    # Single-model S4W wave NEVER forces 2-wave split even when >=2048 lanes (halves tail launches).
    sm_s4w = plan_crn_waves(
        cpos_sm,
        cact_sm,
        k_st=22,
        wave_cap=4096,
        buckets=ROLLOUT_BUCKETS,
        num_models=1,
        is_s4w=True,
    )
    assert len(sm_s4w) == 1 and int(sm_s4w[0].pair_cand_pos.size) == 100 and sm_s4w[0].is_s4w

    # Multi-model (num_models=3) already fills 3 slots in lockstep; do NOT split a <=wave_cap wave!
    mm_waves = plan_crn_waves(
        cpos_sm, cact_sm, k_st=22, wave_cap=4096, buckets=ROLLOUT_BUCKETS, num_models=3
    )
    assert len(mm_waves) == 1 and int(mm_waves[0].pair_cand_pos.size) == 100

    # Empty model partitions (fewer worlds than models) are skipped cleanly.
    tiny = plan_model_grouped_crn_waves(
        cpos_sm[:2], cact_sm[:2], 0, 2, num_models=3, wave_cap=512, buckets=ROLLOUT_BUCKETS
    )
    assert [w.model_idx for w in tiny] == [0, 1]


def test_three_slot_fused_step_pack_parity_and_compaction() -> None:
    """Verify 3-slot fused step+pack (zero-copy & compacted) matches 2-slot legacy bit-for-bit."""
    buckets = (128, 256, 384, 512)
    pub_splits = {b: (b, 2 * b) for b in buckets}

    class _MockExtPool:
        def get_hero_state_bytes_and_actions(
            self, cohort: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            del cohort
            n = int(slots.size)
            aids = np.tile(np.arange(32, dtype=np.int32)[None, :], (n, 1))
            return [f"ROOT{i:04d}".encode() for i in range(n)], aids

    class _MockMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, sp: Any, sb_list: list[bytes], *args: Any, K: int, **kw: Any
        ) -> dict[str, Any]:
            del sp, args, kw
            g = len(sb_list)
            worlds = np.zeros((g, K, 4, 37), dtype=np.uint8)
            for r in range(g):
                for k in range(K):
                    worlds[r, k, 0, 0] = (r * 31 + k) % 251
            return {
                "worlds_4x37": worlds,
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    class _ParityPoolBase:
        def __init__(self, n_slots: int) -> None:
            self.slots: list[dict[str, Any]] = [{} for _ in range(n_slots)]
            self.used_slots: set[int] = set()
            self.active_slot_set: set[int] = set()
            self.max_concurrent_slots = 0
            self.step_wave_calls = 0
            self.indexed_pack_calls = 0
            self.fused_zerocopy_hits = 0
            self.fused_compact_hits = 0
            self.auto_forced_seen = 0

        def _do_load(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            src_kw: np.ndarray,
            copy_idx: np.ndarray,
            active_bucket: int,
        ) -> int:
            del sb_w
            self.used_slots.add(sid)
            self.active_slot_set.add(sid)
            self.max_concurrent_slots = max(self.max_concurrent_slots, len(self.active_slot_set))
            k_w = int(w_arr.shape[1])
            n_pairs = int(pair_cand_act_id.size)
            n_lanes = n_pairs * k_w
            lane_world_sig = np.empty((n_lanes,), dtype=np.int32)
            lane_kw = np.empty((n_lanes,), dtype=np.int32)
            lane_root = np.empty((n_lanes,), dtype=np.int32)
            lane_cand = np.empty((n_lanes,), dtype=np.int32)
            for p_i in range(n_pairs):
                rl = int(pair_root_local[p_i])
                ca = int(pair_cand_act_id[p_i])
                sl = slice(p_i * k_w, (p_i + 1) * k_w)
                lane_world_sig[sl] = w_arr[rl, :, 0, 0].astype(np.int32)
                lane_kw[sl] = src_kw[rl]
                lane_root[sl] = copy_idx[rl]
                lane_cand[sl] = ca
            # Staggered latch plies across lanes: 1, 2, 3, or 4 plies so buckets shrink 512->384->128.
            latch_at = np.where(
                (lane_kw + lane_cand) % 5 == 0,
                1,
                np.where((lane_kw + lane_root) % 3 == 0, 2, np.where(lane_kw % 2 == 0, 3, 4)),
            ).astype(np.int32)
            self.slots[sid] = {
                "active": np.ones((n_lanes,), dtype=np.uint8),
                "latched": np.zeros((n_lanes,), dtype=np.uint8),
                "leaf_util": np.zeros((n_lanes,), dtype=np.float32),
                "acc_score": np.zeros((n_lanes,), dtype=np.float64),
                "world_sig": lane_world_sig,
                "lane_kw": lane_kw,
                "lane_root": lane_root,
                "lane_cand": lane_cand,
                "latch_at": latch_at,
                "init_bucket": int(active_bucket),
                "ply": 0,
            }
            return n_lanes

        def _encode_lanes(
            self, st: dict[str, Any], lane_ids: np.ndarray, bucket: int
        ) -> np.ndarray:
            buf = np.zeros((2 * bucket,), dtype=np.uint32)
            n = int(lane_ids.size)
            # Pack deterministic per-lane token into tail_u32 so rollout JIT depends on exact lane!
            tok = (
                st["lane_kw"][lane_ids] * 17
                + st["lane_root"][lane_ids] * 7
                + st["lane_cand"][lane_ids] * 3
                + st["ply"]
            ).astype(np.uint32)
            buf[bucket : bucket + n] = tok
            return buf

        def _do_step(self, sid: int, acts: np.ndarray) -> int:
            st = self.slots[sid]
            act_m = st["active"] > 0
            st["ply"] += 1
            ply = int(st["ply"])
            # Update accumulated score from returned action + world/cand signal (checks scatter!).
            cand_bonus = np.where(
                st["lane_cand"] == 2, 0.35, np.where(st["lane_cand"] == 1, 0.15, 0.0)
            )
            step_val = (
                cand_bonus
                + 0.001 * st["world_sig"].astype(np.float64)
                + 0.01 * acts.astype(np.float64)
            )
            st["acc_score"] = np.where(act_m, st["acc_score"] + step_val, st["acc_score"])
            now_latch = act_m & (st["latch_at"] <= ply)
            st["active"][now_latch] = 0
            st["latched"][now_latch] = 1
            st["leaf_util"][now_latch] = st["acc_score"][now_latch].astype(np.float32)
            n_act = int(np.sum(st["active"] > 0))
            if n_act == 0:
                self.active_slot_set.discard(sid)
            return n_act

        def pack_slot_flat_pub_u32(self, sid: int, bucket: int) -> np.ndarray:
            st = self.slots[sid]
            return self._encode_lanes(st, np.arange(st["active"].size, dtype=np.int32), bucket)

        def pack_slot_flat_pub_indexed_u32(
            self, sid: int, lane_ids: np.ndarray, bucket: int
        ) -> np.ndarray:
            self.indexed_pack_calls += 1
            return self._encode_lanes(self.slots[sid], lane_ids, bucket)

        def eval_open_leaves_vgrp(self, sid: int, payoff: Any = None) -> int:
            del payoff
            st = self.slots[sid]
            open_m = st["active"] > 0
            st["leaf_util"][open_m] = st["acc_score"][open_m].astype(np.float32)
            self.active_slot_set.discard(sid)
            return int(np.sum(open_m))

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    class _Fused3SlotPool(_ParityPoolBase):
        def __init__(self) -> None:
            super().__init__(3)
            self.num_slots = 3

        def load_stage2_wave_ragged(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            *,
            world_valid: Any = None,
            pair_max_ply: Any = None,
            src_kw: np.ndarray,
            copy_idx: np.ndarray,
            wave_seed: int = 1,
            payoff: Any = None,
            active_bucket: int = 0,
            auto_step_forced: bool = False,
        ) -> int:
            del world_valid, pair_max_ply, wave_seed, payoff
            if auto_step_forced:
                self.auto_forced_seen += 1
            return self._do_load(
                sid, sb_w, w_arr, pair_root_local, pair_cand_act_id, src_kw, copy_idx, active_bucket
            )

        def step_wave(self, sid: int, acts: np.ndarray, **kw: Any) -> int:
            del kw
            self.step_wave_calls += 1
            return self._do_step(sid, acts)

        def step_wave_and_pack_pub(
            self,
            sid: int,
            acts: np.ndarray,
            *,
            actions_are_cand_idx: bool = True,
            buckets: tuple[int, ...] = (),
            payoff: Any = None,
            auto_step_forced: bool = False,
        ) -> tuple[int, int, np.ndarray | None, np.ndarray | None]:
            del actions_are_cand_idx, payoff
            assert auto_step_forced is True
            n_act = self._do_step(sid, acts)
            if n_act == 0:
                return (0, 0, None, None)
            st = self.slots[sid]
            b_s = pick_bucket(n_act, tuple(buckets))
            if b_s == st["init_bucket"]:
                self.fused_zerocopy_hits += 1
                return (n_act, b_s, None, self.pack_slot_flat_pub_u32(sid, b_s))
            self.fused_compact_hits += 1
            act_ids = np.flatnonzero(st["active"] > 0).astype(np.int32)
            return (n_act, b_s, act_ids, self._encode_lanes(st, act_ids, b_s))

    class _Legacy2SlotPool(_ParityPoolBase):
        """Strict legacy 2-slot pool: NO num_slots, NO step_wave_and_pack_pub, NO auto_step_forced."""

        def __init__(self) -> None:
            super().__init__(2)

        def load_stage2_wave_ragged(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            *,
            world_valid: Any = None,
            pair_max_ply: Any = None,
            src_kw: np.ndarray,
            copy_idx: np.ndarray,
            wave_seed: int = 1,
            payoff: Any = None,
            active_bucket: int = 0,
        ) -> int:
            del world_valid, pair_max_ply, wave_seed, payoff
            return self._do_load(
                sid, sb_w, w_arr, pair_root_local, pair_cand_act_id, src_kw, copy_idx, active_bucket
            )

        def step_wave(self, sid: int, acts: np.ndarray, **kw: Any) -> int:
            del kw
            self.step_wave_calls += 1
            return self._do_step(sid, acts)

    def _make_model_jit(model_id: int) -> dict[int, Any]:
        def _fn(inf_p: Any, flat_u32: np.ndarray) -> np.ndarray:
            del inf_p
            b_h = int(flat_u32.size) // 2
            tail_u32 = flat_u32[b_h:]
            return ((tail_u32.astype(np.int32) + model_id * 5) % 13).astype(np.int32)

        return dict.fromkeys(buckets, _fn)

    # Test with SeqHalving ON (M=4, K=32, P=3 -> Stage 1 [0,16) + Stage 2 [16,32)) and 12 roots
    # so initial waves fill ~480 lanes (bucket 512), then shrink 512->384->128 across plies!
    n_roots = 12
    logits = np.full((n_roots, 32), -9.0, dtype=np.float32)
    logits[:, :4] = np.array([1.2, 1.0, 0.9, 0.7], dtype=np.float32)
    prep = {
        "n_hero": n_roots,
        "hero_tok_pad128_u16": np.zeros((n_roots, 39, 128), dtype=np.uint16),
        "hero_events_u32": np.zeros((n_roots, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((n_roots,), dtype=np.int32),
        "hero_desc_bk": np.zeros((n_roots, 32, 16), dtype=np.int8),
        "hero_legal_counts": np.full((n_roots,), 4, dtype=np.int32),
    }

    def _run_with_pool(pool: _ParityPoolBase) -> tuple[np.ndarray, dict[str, Any], V8SearchEngine]:
        cfg = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            rollout_ckpts="m0.st,m1.st,m2.st",
            k_worlds=32,
            shortlist_m=4,
            tau=0.025,
            margin_thr=2.0,
            max_rollout_ply=8,
            seq_halving=True,
        )
        eng = V8SearchEngine(
            cfg=cfg,
            mext=_MockMext(),
            eval_pool=_MockExtPool(),
            sp=pool,
            root_actor_fn=lambda *a: {
                "action_logits": logits,
                "b1_probs": np.full((n_roots, 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((n_roots, 3, 34), 0.1, dtype=np.float32),
            },
            portfolio_infer_params=("p0", "p1", "p2"),
            portfolio_rollout_jits=(_make_model_jit(0), _make_model_jit(1), _make_model_jit(2)),
            pub_splits=pub_splits,
            rollout_buckets=buckets,
            wave_cap=512,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=-math.log(4.0),
            is_cpu=True,
        )
        out = eng.select_cohort_actions(0, prep)
        return out, eng.telemetry.to_dict(), eng

    pool_fused = _Fused3SlotPool()
    pool_legacy = _Legacy2SlotPool()
    act_fused, td_fused, eng_fused = _run_with_pool(pool_fused)
    act_legacy, td_legacy, eng_legacy = _run_with_pool(pool_legacy)

    assert eng_fused.num_slots == 3
    assert eng_legacy.num_slots == 2
    assert pool_fused.used_slots == {0, 1, 2}
    assert pool_fused.max_concurrent_slots == 3
    assert pool_fused.auto_forced_seen > 0
    assert pool_fused.step_wave_calls == 0
    assert pool_fused.indexed_pack_calls == 0
    assert pool_fused.fused_zerocopy_hits > 0
    assert pool_fused.fused_compact_hits > 0
    assert pool_legacy.step_wave_calls > 0
    assert pool_legacy.indexed_pack_calls > 0

    # Exact bit-for-bit parity between 3-slot fused and 2-slot non-fused legacy engines!
    np.testing.assert_array_equal(act_fused, act_legacy)
    assert act_fused.tolist() == [2] * n_roots  # Cand 2 had +0.35 bonus on all roots!
    for key in ("search_overrides", "latched_lanes", "total_lanes", "open_leaf_vgrp_evals"):
        assert td_fused[key] == td_legacy[key], (
            f"Mismatch on {key}: {td_fused[key]} vs {td_legacy[key]}"
        )
    for key in ("crn_se", "jensen_gap", "ess_ratio", "latch_frac"):
        assert math.isclose(td_fused[key], td_legacy[key], abs_tol=1.0e-12), (
            f"Mismatch on {key}: {td_fused[key]} vs {td_legacy[key]}"
        )


def test_fix2a_precollect_threaded_no_double_collect_and_parity() -> None:
    """Verify Fix #2A GIL-free pre-collect (B<=1024) with active ThreadPoolExecutor & parity."""
    buckets = (128, 256, 384, 512, 768, 1024, 1536, 2048)
    pub_splits = {b: (b, 2 * b) for b in buckets}

    class _MockExtPool:
        def get_hero_state_bytes_and_actions(
            self, cohort: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            del cohort
            n = int(slots.size)
            aids = np.tile(np.arange(32, dtype=np.int32)[None, :], (n, 1))
            return [f"PRE{i:04d}".encode() for i in range(n)], aids

    class _MockMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, sp: Any, sb_list: list[bytes], *args: Any, K: int, **kw: Any
        ) -> dict[str, Any]:
            del sp, args, kw
            g = len(sb_list)
            worlds = np.zeros((g, K, 4, 37), dtype=np.uint8)
            for r in range(g):
                for k in range(K):
                    worlds[r, k, 0, 0] = (r * 19 + k * 7) % 251
            return {
                "worlds_4x37": worlds,
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    class _Fused3SlotPool:
        def __init__(self) -> None:
            self.num_slots = 3
            self.slots: list[dict[str, Any]] = [{}, {}, {}]
            self.events: list[tuple[str, int, int]] = []

        def load_stage2_wave_ragged(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            *,
            world_valid: Any = None,
            pair_max_ply: Any = None,
            src_kw: np.ndarray,
            copy_idx: np.ndarray,
            wave_seed: int = 1,
            payoff: Any = None,
            active_bucket: int = 0,
            auto_step_forced: bool = False,
        ) -> int:
            del sb_w, world_valid, pair_max_ply, wave_seed, payoff, auto_step_forced
            k_w = int(w_arr.shape[1])
            n_pairs = int(pair_cand_act_id.size)
            n_lanes = n_pairs * k_w
            lane_world_sig = np.empty((n_lanes,), dtype=np.int32)
            lane_kw = np.empty((n_lanes,), dtype=np.int32)
            lane_root = np.empty((n_lanes,), dtype=np.int32)
            lane_cand = np.empty((n_lanes,), dtype=np.int32)
            for p_i in range(n_pairs):
                rl = int(pair_root_local[p_i])
                sl = slice(p_i * k_w, (p_i + 1) * k_w)
                lane_world_sig[sl] = w_arr[rl, :, 0, 0].astype(np.int32)
                lane_kw[sl] = src_kw[rl]
                lane_root[sl] = (copy_idx[rl] >> 18) & 0xFFF
                lane_cand[sl] = int(pair_cand_act_id[p_i])
            # Waves start >1024 lanes (bucket 1536), then decay smoothly through <=1024 buckets!
            mod = (lane_kw + lane_root + lane_cand) % 6
            latch_at = np.where(
                mod == 0, 1, np.where(mod <= 2, 2, np.where(mod <= 4, 3, 4))
            ).astype(np.int32)
            self.slots[sid] = {
                "active": np.ones((n_lanes,), dtype=np.uint8),
                "latched": np.zeros((n_lanes,), dtype=np.uint8),
                "leaf_util": np.zeros((n_lanes,), dtype=np.float32),
                "acc_score": np.zeros((n_lanes,), dtype=np.float64),
                "world_sig": lane_world_sig,
                "lane_kw": lane_kw,
                "lane_root": lane_root,
                "lane_cand": lane_cand,
                "latch_at": latch_at,
                "init_bucket": int(active_bucket),
                "ply": 0,
            }
            return n_lanes

        def _encode_lanes(
            self, st: dict[str, Any], lane_ids: np.ndarray, bucket: int
        ) -> np.ndarray:
            buf = np.zeros((2 * bucket,), dtype=np.uint32)
            n = int(lane_ids.size)
            tok = (
                st["lane_kw"][lane_ids] * 13
                + st["lane_root"][lane_ids] * 5
                + st["lane_cand"][lane_ids] * 3
                + st["ply"]
            ).astype(np.uint32)
            buf[bucket : bucket + n] = tok
            return buf

        def pack_slot_flat_pub_u32(self, sid: int, bucket: int) -> np.ndarray:
            st = self.slots[sid]
            return self._encode_lanes(st, np.arange(st["active"].size, dtype=np.int32), bucket)

        def pack_slot_flat_pub_indexed_u32(
            self, sid: int, lane_ids: np.ndarray, bucket: int
        ) -> np.ndarray:
            return self._encode_lanes(self.slots[sid], lane_ids, bucket)

        def step_wave_and_pack_pub(
            self,
            sid: int,
            acts: np.ndarray,
            *,
            actions_are_cand_idx: bool = True,
            buckets: tuple[int, ...] = (),
            payoff: Any = None,
            auto_step_forced: bool = False,
        ) -> tuple[int, int, np.ndarray | None, np.ndarray | None]:
            del actions_are_cand_idx, payoff, auto_step_forced
            st = self.slots[sid]
            act_m = st["active"] > 0
            st["ply"] += 1
            ply = int(st["ply"])
            cand_bonus = np.where(
                st["lane_cand"] == 1, 0.30, np.where(st["lane_cand"] == 2, 0.12, 0.0)
            )
            step_val = (
                cand_bonus
                + 0.001 * st["world_sig"].astype(np.float64)
                + 0.01 * acts.astype(np.float64)
            )
            st["acc_score"] = np.where(act_m, st["acc_score"] + step_val, st["acc_score"])
            now_latch = act_m & (st["latch_at"] <= ply)
            st["active"][now_latch] = 0
            st["latched"][now_latch] = 1
            st["leaf_util"][now_latch] = st["acc_score"][now_latch].astype(np.float32)
            n_act = int(np.sum(st["active"] > 0))
            if n_act == 0:
                self.events.append(("step_done", sid, 0))
                return (0, 0, None, None)
            b_s = pick_bucket(n_act, tuple(buckets))
            self.events.append(("step_pack", sid, b_s))
            if b_s == st["init_bucket"]:
                return (n_act, b_s, None, self.pack_slot_flat_pub_u32(sid, b_s))
            act_ids = np.flatnonzero(st["active"] > 0).astype(np.int32)
            return (n_act, b_s, act_ids, self._encode_lanes(st, act_ids, b_s))

        def eval_open_leaves_vgrp(self, sid: int, payoff: Any = None) -> int:
            del payoff
            st = self.slots[sid]
            open_m = st["active"] > 0
            st["leaf_util"][open_m] = st["acc_score"][open_m].astype(np.float32)
            return int(np.sum(open_m))

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    class _TrackedV8Engine(V8SearchEngine):
        def __post_init__(self) -> None:
            super().__post_init__()
            self.submitted_futs: set[Future[Any]] = set()
            self.collected_futs: set[Future[Any]] = set()
            self.precollect_hits: int = 0
            self.direct_above_1024: int = 0
            self.direct_le_1024: int = 0

        def _submit_flat(self, flat_np: np.ndarray, bucket: int, m_idx: int) -> Any:
            ev = self.sp.events
            if len(ev) >= 2 and ev[-2][0] == "step_pack" and ev[-1][0] == "collect":
                self.precollect_hits += 1
            elif ev and ev[-1][0] == "step_pack":
                if int(bucket) > 1024:
                    self.direct_above_1024 += 1
                else:
                    self.direct_le_1024 += 1
            ev.append(("submit", m_idx, int(bucket)))
            fut = super()._submit_flat(flat_np, bucket, m_idx)
            if isinstance(fut, Future):
                assert fut not in self.submitted_futs
                self.submitted_futs.add(fut)
            return fut

        def _collect_ply_actions(
            self,
            job: tuple[np.ndarray | None, Any] | None,
            n_lanes: int,
            acts_buf: np.ndarray,
        ) -> np.ndarray:
            assert job is not None, "Double-collect detected: job was already consumed!"
            job_f = job[1]
            if isinstance(job_f, Future):
                assert job_f not in self.collected_futs, "Double-collect on the same Future!"
                self.collected_futs.add(job_f)
            self.sp.events.append(("collect", n_lanes, 0))
            return super()._collect_ply_actions(job, n_lanes, acts_buf)

    def _make_jit(model_id: int) -> dict[int, Any]:
        def _fn(inf_p: Any, flat_u32: np.ndarray) -> np.ndarray:
            del inf_p
            b_h = int(flat_u32.size) // 2
            tail_u32 = flat_u32[b_h:]
            return ((tail_u32.astype(np.int32) + model_id * 3) % 11).astype(np.int32)

        return dict.fromkeys(buckets, _fn)

    # 30 roots x 4 cands x ~11 worlds/model = ~1320 lanes/wave -> starts at B=1536 (>1024),
    # then shrinks into B<=1024 across plies so both >1024 and <=1024 paths fire!
    n_roots = 30
    logits = np.full((n_roots, 32), -9.0, dtype=np.float32)
    logits[:, :4] = np.array([1.2, 1.0, 0.9, 0.7], dtype=np.float32)
    prep = {
        "n_hero": n_roots,
        "hero_tok_pad128_u16": np.zeros((n_roots, 39, 128), dtype=np.uint16),
        "hero_events_u32": np.zeros((n_roots, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((n_roots,), dtype=np.int32),
        "hero_desc_bk": np.zeros((n_roots, 32, 16), dtype=np.int8),
        "hero_legal_counts": np.full((n_roots,), 4, dtype=np.int32),
    }

    def _run(use_exec: bool) -> tuple[np.ndarray, dict[str, Any], _TrackedV8Engine]:
        cfg = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            rollout_ckpts="m0.st,m1.st,m2.st",
            k_worlds=64,
            shortlist_m=4,
            tau=0.025,
            margin_thr=2.0,
            max_rollout_ply=8,
            seq_halving=True,
        )
        eng = _TrackedV8Engine(
            cfg=cfg,
            mext=_MockMext(),
            eval_pool=_MockExtPool(),
            sp=_Fused3SlotPool(),
            root_actor_fn=lambda *a: {
                "action_logits": logits,
                "b1_probs": np.full((n_roots, 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((n_roots, 3, 34), 0.1, dtype=np.float32),
            },
            portfolio_infer_params=("p0", "p1", "p2"),
            portfolio_rollout_jits=(_make_jit(0), _make_jit(1), _make_jit(2)),
            pub_splits=pub_splits,
            rollout_buckets=buckets,
            wave_cap=2048,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=-math.log(4.0),
            is_cpu=True,
        )
        if use_exec:
            eng._h2d_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="test-h2d")
        try:
            out = eng.select_cohort_actions(0, prep)
            return out, eng.telemetry.to_dict(), eng
        finally:
            eng.close()

    act_pre, td_pre, eng_pre = _run(use_exec=True)
    act_ref, td_ref, eng_ref = _run(use_exec=False)

    # Wave-141B True Enqueue-Before-Wait Ring: NEVER block collecting in_flight[0] before
    # submitting the just-stepped slot (on BOTH >1024 and <=1024 buckets).
    assert eng_pre.precollect_hits == 0
    assert eng_pre.direct_above_1024 > 0
    assert eng_pre.direct_le_1024 > 0
    assert eng_ref.precollect_hits == 0
    assert eng_pre.submitted_futs
    assert eng_pre.collected_futs == eng_pre.submitted_futs

    np.testing.assert_array_equal(act_pre, act_ref)
    assert act_pre.tolist() == [1] * n_roots
    for key in ("search_overrides", "latched_lanes", "total_lanes", "open_leaf_vgrp_evals"):
        assert td_pre[key] == td_ref[key]
    for key in ("crn_se", "jensen_gap", "ess_ratio", "latch_frac"):
        assert math.isclose(td_pre[key], td_ref[key], abs_tol=1.0e-12)


def _f32_to_bf16_u16(val: float) -> np.uint16:
    bits = np.asarray([val], dtype=np.float32).view(np.uint32)[0]
    return np.uint16(bits >> np.uint32(16))


def test_agari_certified_root_gate_and_summary_json() -> None:
    """Verify AgariOrder.CERTIFIED cert_bottom masking, cert_top short-circuit, and JSON flag."""
    bf1 = _f32_to_bf16_u16(1.0)
    # 4 roots:
    # 0: Oorasu cert_bottom Tsumo (col 114=1) with non-bottom Discard alt -> suppress Tsumo!
    # 1: Oorasu cert_top Ron (col 115=1) -> immediately pick Ron & skip search!
    # 2: Oorasu col 116=1 non-Riichi non-Haitei Ron -> suppress Ron!
    # 3: Oorasu col 116=1 Riichi Ron (hero_riichi=1) -> DO NOT suppress (ura-dora can flip 4th)!
    b_sz = 4
    tok = np.zeros((b_sz, 39, 128), dtype=np.uint16)
    desc = np.full((b_sz, 32, 16), -1, dtype=np.int8)
    lc = np.array([2, 2, 2, 2], dtype=np.int32)
    logits = np.full((b_sz, 32), -9.0, dtype=np.float32)

    # Row 0: slot 0 = TSUMO (logit 5.0), slot 1 = DISCARD(face=1) (logit 0.5)
    tok[0, TOK_MATCH_ROW, TOK_MATCH_COL_CERT_BOTTOM] = bf1
    desc[0, 0, DESC_COL_KIND] = KIND_TSUMO
    desc[0, 1, DESC_COL_KIND] = KIND_DISCARD
    desc[0, 1, DESC_COL_PRIMARY_FACE] = 1
    desc[0, 1, DESC_COL_PRIMARY_RED] = 0
    logits[0, :2] = [5.0, 0.5]

    # Row 1: slot 0 = PASS (logit 1.2), slot 1 = RON (logit 1.0, close margin < 2.0!)
    tok[1, TOK_MATCH_ROW, TOK_MATCH_COL_CERT_TOP] = bf1
    desc[1, 0, DESC_COL_KIND] = 0
    desc[1, 1, DESC_COL_KIND] = KIND_RON
    logits[1, :2] = [1.2, 1.0]

    # Row 2: slot 0 = RON (logit 4.0), slot 1 = PASS (logit 0.1) with col 116=1, non-Riichi
    tok[2, TOK_MATCH_ROW, TOK_MATCH_COL_STILL_4TH_ENDS] = bf1
    desc[2, 0, DESC_COL_KIND] = KIND_RON
    desc[2, 1, DESC_COL_KIND] = 0
    logits[2, :2] = [4.0, 0.1]

    # Row 3: same as row 2, but Hero IS in Riichi -> Ron must stay legal (ura can save 4th)
    tok[3, TOK_MATCH_ROW, TOK_MATCH_COL_STILL_4TH_ENDS] = bf1
    tok[3, TOK_HERO_SEAT_ROW, TOK_SEAT_COL_RIICHI] = bf1
    desc[3, 0, DESC_COL_KIND] = KIND_RON
    desc[3, 1, DESC_COL_KIND] = 0
    logits[3, :2] = [4.0, 0.1]

    eff_lg, chosen, has_ct, eff_cnt = apply_root_agari_and_twin_gate_np(
        logits, desc, lc, tok, agari_certified=True
    )
    assert chosen.tolist() == [1, 1, 1, 0]
    assert has_ct.tolist() == [False, True, False, False]
    assert eff_cnt.tolist() == [1, 2, 1, 2]
    assert eff_lg[0, 0] <= -1.0e20 and eff_lg[2, 0] <= -1.0e20 and eff_lg[3, 0] == 4.0

    # Haitei Ron (col 17=1) must NEVER be suppressed by col 116 alone!
    tok_h = tok[2:3].copy()
    tok_h[0, TOK_MATCH_ROW, TOK_MATCH_COL_IS_HAITEI] = bf1
    _, ch_h, _, _ = apply_root_agari_and_twin_gate_np(
        logits[2:3], desc[2:3], lc[2:3], tok_h, agari_certified=True
    )
    assert ch_h.tolist() == [0]

    # Disabled mode leaves raw logits untouched (no cert_bottom mask, no cert_top short-circuit).
    _, ch_off, ct_off, _ = apply_root_agari_and_twin_gate_np(
        logits, desc, lc, tok, agari_certified=False
    )
    assert ch_off.tolist() == [0, 0, 0, 0]
    assert ct_off.tolist() == [False, False, False, False]

    # Verify V8SearchEngine skips ALL search rollouts on cert_top and cert_bottom-collapsed turns!
    class _FailIfSearchedPool:
        def get_hero_state_bytes_and_actions(self, *args: Any, **kw: Any) -> Any:
            raise AssertionError("Search should have been skipped on cert_top / 1-alt cert_bottom")

    cfg = V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", agari_certified=True, margin_thr=2.0)
    eng = V8SearchEngine(
        cfg=cfg,
        mext=None,
        eval_pool=_FailIfSearchedPool(),
        sp=types.SimpleNamespace(num_slots=2),
        root_actor_fn=lambda *a: {"action_logits": logits[:3]},
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({},),
        pub_splits={},
        rollout_buckets=(128,),
        wave_cap=128,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=-math.log(4.0),
        is_cpu=True,
    )
    prep = {
        "n_hero": 3,
        "hero_tok_pad128_u16": tok[:3],
        "hero_events_u32": np.zeros((3, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((3,), dtype=np.int32),
        "hero_desc_bk": desc[:3],
        "hero_legal_counts": lc[:3],
    }
    out = eng.select_cohort_actions(0, prep)
    assert out.tolist() == [1, 1, 1]
    assert eng.telemetry.hard_turns == 0
    assert eng.telemetry.rollout_waves == 0

    # Summary JSON must report agari_certified matching cfg (overriding raw_eval's False).
    summ = build_v8_summary_dict(
        {"agari_certified": False, "arena_pl_raw": 0.1},
        eng.telemetry.to_dict(),
        cfg,
        vgrp_path=Path("vgrp.bin"),
        portfolio_paths=("a.st",),
        infonce_use_physics=False,
        b2_bias=-math.log(4.0),
    )
    assert summ["agari_certified"] is True


def test_same_tile_discard_twin_collapse_and_false_hard_turn_suppression() -> None:
    """Verify identical-tile (DISCARD, TSUMOGIRI) collapse prevents false hard-turns & slot waste."""
    # Row 0: top-1 DISCARD(face=4, red=0) = 3.0, top-2 TSUMOGIRI(face=4, red=0) = 2.8,
    #        distinct DISCARD(face=10, red=0) = 0.2. Raw margin=0.2 < 2.0, distinct margin=2.8 >= 2.0!
    # Row 1: distinct top-1 = 2.0, twin pair at #2/#3 (DISCARD(5)=1.5, TSUMOGIRI(5)=1.4),
    #        distinct #4 = 1.2, #5 = 1.0 -> M=4 shortlist MUST pick [0, 1, 3, 4], NOT [0, 1, 2, 3]!
    # Row 2: DISCARD(face=4, red=1) aka-5m vs TSUMOGIRI(face=4, red=0) black-5m -> NOT twins!
    # Row 3: RIICHI_DISCARD(face=4, red=0) vs TSUMOGIRI(face=4, red=0) -> NOT twins!
    b_sz = 4
    desc = np.full((b_sz, 32, 16), -1, dtype=np.int8)
    lc = np.array([3, 5, 2, 2], dtype=np.int32)
    logits = np.full((b_sz, 32), -9.0, dtype=np.float32)

    # Row 0
    desc[0, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 4, 0]
    desc[0, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
        KIND_TSUMOGIRI,
        4,
        0,
    ]
    desc[0, 2, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 10, 0]
    logits[0, :3] = [3.0, 2.8, 0.2]

    # Row 1
    desc[1, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 1, 0]
    desc[1, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 5, 0]
    desc[1, 2, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
        KIND_TSUMOGIRI,
        5,
        0,
    ]
    desc[1, 3, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 6, 0]
    desc[1, 4, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 7, 0]
    logits[1, :5] = [2.0, 1.5, 1.4, 1.2, 1.0]

    # Row 2 (red-5 vs black-5)
    desc[2, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 4, 1]
    desc[2, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
        KIND_TSUMOGIRI,
        4,
        0,
    ]
    logits[2, :2] = [2.0, 1.8]

    # Row 3 (riichi discard vs tsumogiri)
    desc[3, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
        KIND_RIICHI_DISCARD,
        4,
        0,
    ]
    desc[3, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
        KIND_TSUMOGIRI,
        4,
        0,
    ]
    logits[3, :2] = [2.0, 1.8]

    dup = same_tile_discard_twin_mask_np(desc, lc, logits)
    assert dup[0, :3].tolist() == [False, True, False]
    assert dup[1, :5].tolist() == [False, False, True, False, False]
    assert dup[2, :2].tolist() == [False, False]
    assert dup[3, :2].tolist() == [False, False]

    tok = np.zeros((b_sz, 39, 128), dtype=np.uint16)
    eff_lg, chosen, _, eff_cnt = apply_root_agari_and_twin_gate_np(logits, desc, lc, tok)
    # Row 1 merges twin (1.5, 1.4) via logaddexp -> 2.1444 > 2.0, so tile 5 (slot 1) beats slot 0!
    assert chosen.tolist() == [0, 1, 0, 0]
    assert eff_cnt.tolist() == [2, 4, 2, 2]
    assert math.isclose(float(eff_lg[0, 0]), float(np.logaddexp(3.0, 2.8)), abs_tol=1.0e-6)
    assert math.isclose(float(eff_lg[1, 1]), float(np.logaddexp(1.5, 1.4)), abs_tol=1.0e-6)
    # Row 0 distinct margin is logaddexp(3.0, 2.8) - 0.2 = 3.398 >= 2.0 -> NOT a hard turn!
    top2 = np.partition(eff_lg, 30, axis=-1)[:, 30:32]
    assert float(top2[0, 1] - top2[0, 0]) > 3.39
    # Row 1 shortlist must use all 4 distinct slots [1, 0, 3, 4], skipping twin slot 2 even at min_prior=0!
    cs1, _ = build_shortlist(eff_lg[1], int(lc[1]), shortlist_m=4, min_prior=0.0)
    assert cs1.tolist() == [1, 0, 3, 4]

    # Verify engine treats Row 0 as non-hard turn (zero search waves)!
    class _FailIfSearchedPool:
        def get_hero_state_bytes_and_actions(self, *args: Any, **kw: Any) -> Any:
            raise AssertionError("Twin pair should NOT trigger false hard turn")

    cfg = V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", margin_thr=2.0)
    eng = V8SearchEngine(
        cfg=cfg,
        mext=None,
        eval_pool=_FailIfSearchedPool(),
        sp=types.SimpleNamespace(num_slots=2),
        root_actor_fn=lambda *a: {"action_logits": logits[:1]},
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({},),
        pub_splits={},
        rollout_buckets=(128,),
        wave_cap=128,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=-math.log(4.0),
        is_cpu=True,
    )
    out = eng.select_cohort_actions(
        0,
        {
            "n_hero": 1,
            "hero_tok_pad128_u16": tok[:1],
            "hero_events_u32": np.zeros((1, 72), dtype=np.uint32),
            "hero_event_lens": np.zeros((1,), dtype=np.int32),
            "hero_desc_bk": desc[:1],
            "hero_legal_counts": lc[:1],
        },
    )
    assert out.tolist() == [0]
    assert eng.telemetry.hard_turns == 0


def test_infonce_warmup_uses_bfloat16_not_float32() -> None:
    """Verify P1-1 fix: warmup_v8_tpu_buckets passes bfloat16 (never float32) to infonce_jit."""
    import ml_dtypes

    bf16_type = ml_dtypes.bfloat16
    seen_calls: list[tuple[tuple[int, ...], np.dtype[Any], bool]] = []

    fake_jnp = types.ModuleType("jax.numpy")
    fake_jnp.bfloat16 = bf16_type  # type: ignore[attr-defined]
    fake_jax = types.ModuleType("jax")
    fake_jax.numpy = fake_jnp  # type: ignore[attr-defined]
    fake_jax.device_put = lambda x, sh: x  # type: ignore[attr-defined]
    fake_jax.block_until_ready = lambda x: x  # type: ignore[attr-defined]
    fake_cfg = types.ModuleType("hydra3_tpu.config")
    fake_cfg.CAND_FEAT_COLS_V73 = 16  # type: ignore[attr-defined]
    fake_cfg.TOK_EXT_COLS_V73 = 32  # type: ignore[attr-defined]
    fake_pkg = types.ModuleType("hydra3_tpu")
    fake_pkg.config = fake_cfg  # type: ignore[attr-defined]

    def _spy_ic_no_phys(params: Any, ed: np.ndarray, wd: np.ndarray) -> np.ndarray:
        del params
        assert wd.dtype == np.uint8
        seen_calls.append((ed.shape, ed.dtype, False))
        return np.zeros((ed.shape[0], wd.shape[1]), dtype=np.float32)

    def _spy_ic_phys(params: Any, ed: np.ndarray, wd: np.ndarray, pd: np.ndarray) -> np.ndarray:
        del params
        assert wd.dtype == np.uint8 and pd.dtype == np.uint32
        seen_calls.append((ed.shape, ed.dtype, True))
        return np.zeros((ed.shape[0], wd.shape[1]), dtype=np.float32)

    mods = {
        "jax": fake_jax,
        "jax.numpy": fake_jnp,
        "hydra3_tpu": fake_pkg,
        "hydra3_tpu.config": fake_cfg,
    }
    with patch.dict(sys.modules, mods):
        warmup_v8_tpu_buckets(
            root_jit=lambda *a: a,
            hero_fwd_p={},
            hero_buckets=(),
            wire_v=6,
            jits_by_cfg={},
            portfolio_cfgs=(),
            portfolio_infs=(),
            rollout_buckets=(),
            pub_splits={},
            infonce_jit=_spy_ic_no_phys,
            infonce_params={"w": 1},
            infonce_use_physics=False,
            hero_width=512,
            k_prop=192,
            sh=None,
        )
        warmup_v8_tpu_buckets(
            root_jit=lambda *a: a,
            hero_fwd_p={},
            hero_buckets=(),
            wire_v=6,
            jits_by_cfg={},
            portfolio_cfgs=(),
            portfolio_infs=(),
            rollout_buckets=(),
            pub_splits={},
            infonce_jit=_spy_ic_phys,
            infonce_params={"w": 1},
            infonce_use_physics=True,
            hero_width=512,
            k_prop=192,
            sh=None,
        )

    assert len(seen_calls) == 2 * len(INFONCE_G_BUCKETS)
    for idx, g_b in enumerate(INFONCE_G_BUCKETS):
        sh0, dt0, p0 = seen_calls[idx]
        sh1, dt1, p1 = seen_calls[len(INFONCE_G_BUCKETS) + idx]
        assert sh0 == (g_b, 39, 512) and sh1 == (g_b, 39, 512)
        assert dt0 == np.dtype(bf16_type) and dt0 != np.dtype(np.float32)
        assert dt1 == np.dtype(bf16_type) and dt1 != np.dtype(np.float32)
        assert p0 is False and p1 is True


def test_p2_1_crn_se_eliminated_prior_and_fallback_denominator() -> None:
    """Verify P2-1: SeqHalving eliminated-prior crn_se > 0 & fallback-adjusted telemetry."""
    rng = np.random.default_rng(777)
    k_tot = 64
    base = rng.normal(0.0, 0.5, size=k_tot)
    # Candidate 0 (prior) is worst and eliminated in Stage 1 [0, 32); Candidate 1 wins (s[0] != 0)!
    noise1 = rng.normal(0.0, 0.04, size=k_tot)
    q_full = np.stack(
        [
            base + 0.00,
            base + 0.45 + noise1,
            base + 0.20 + rng.normal(0.0, 0.03, size=k_tot),
            base - 0.15 + rng.normal(0.0, 0.03, size=k_tot),
        ],
        axis=0,
    )
    log_pi = np.log(np.array([0.40, 0.25, 0.20, 0.15], dtype=np.float64))
    ww = np.ones((k_tot,), dtype=np.float64)

    dec = select_v8_seq_halving(
        log_pi, lambda c, ws, we: q_full[c, ws:we], ww, tau=0.025, seq_halving=True
    )
    assert dec.best_m == 1
    # Prior 0 was eliminated after Stage 1 [0, 32); winner is surv[0]==1, crn_se MUST be > 0!
    diff_s1 = q_full[1, :32] - q_full[0, :32]
    exp_se = float(np.std(diff_s1, ddof=1) / math.sqrt(32.0))
    assert dec.crn_se > 0.0
    assert math.isclose(dec.crn_se, exp_se, rel_tol=1.0e-12, abs_tol=1.0e-12)

    # Telemetry denominator must be max(hard_turns - world_fallback_roots, 1).
    tel = V8SearchTelemetry(
        decision_turns=20,
        hard_turns=10,
        world_fallback_roots=2,
        ess_ratio_sum=6.4,
        jensen_gap_sum=1.6,
        crn_se_sum=0.8,
        adaptive_k_worlds_used_sum=400,
    )
    td = tel.to_dict()
    assert math.isclose(td["ess_ratio"], 6.4 / 8.0, abs_tol=1.0e-12)
    assert math.isclose(td["jensen_gap"], 1.6 / 8.0, abs_tol=1.0e-12)
    assert math.isclose(td["crn_se"], 0.8 / 8.0, abs_tol=1.0e-12)
    assert math.isclose(td["mean_k_used"], 400.0 / 8.0, abs_tol=1.0e-12)

    # All-fallback edge case stays clean (no ZeroDivisionError, default ess_ratio=1.0).
    tel_all_fb = V8SearchTelemetry(decision_turns=5, hard_turns=3, world_fallback_roots=3)
    td_fb = tel_all_fb.to_dict()
    assert td_fb["ess_ratio"] == 1.0 and td_fb["jensen_gap"] == 0.0 and td_fb["crn_se"] == 0.0


def test_danger_sorted_sqmc_unbiasedness_variance_reduction_and_threat_keys() -> None:
    """Verify SQMC danger-sorted resampling preserves exact E[count/K]=p and slashes variance."""
    rng = np.random.default_rng(12345)
    k_prop, k_out = 96, 32
    worlds = np.zeros((1, k_prop, 4, 37), dtype=np.uint8)
    for k in range(k_prop):
        worlds[0, k, 0, 0] = k  # unique world ID tag
    wv = np.ones((1, k_prop), dtype=np.uint8)
    scores = rng.normal(0.0, 0.8, size=(1, k_prop))
    temp = 1.0
    # True softmax distribution p_i
    sc_s = scores[0] - np.max(scores[0])
    p_true = np.exp(sc_s / temp)
    p_true /= np.sum(p_true)

    # Assign 25% of worlds randomly scattered across indices as "high-danger deal-in" worlds.
    is_danger = np.zeros((k_prop,), dtype=np.float64)
    danger_idx = rng.choice(k_prop, size=24, replace=False)
    is_danger[danger_idx] = 1.0
    sort_keys = (is_danger * 10.0 + rng.uniform(0.0, 1.0, size=k_prop))[None, :]
    p_danger = float(np.dot(p_true, is_danger))

    # Backward compatibility check: sort_keys=None deterministic & valid.
    w_base, wv_base, ess_base = infonce_systematic_resample_np(
        worlds, wv, scores, k_out, temp, seed=42
    )
    assert w_base.shape == (1, k_out, 4, 37) and int(np.sum(wv_base)) == k_out
    assert 0.0 < float(ess_base[0]) <= 1.0

    # Empirical expectation & danger-fraction variance over 4000 distinct seeds.
    n_trials = 4000
    emp_counts = np.zeros((k_prop,), dtype=np.float64)
    danger_frac_sqmc = np.empty((n_trials,), dtype=np.float64)
    for s_i in range(n_trials):
        w_res, _, _ = infonce_systematic_resample_np(
            worlds, wv, scores, k_out, temp, seed=1000 + s_i * 7919, sort_keys=sort_keys
        )
        ids = w_res[0, :, 0, 0].astype(np.int32)
        emp_counts += np.bincount(ids, minlength=k_prop)
        danger_frac_sqmc[s_i] = float(np.mean(is_danger[ids]))

    emp_p = emp_counts / float(n_trials * k_out)
    assert float(np.max(np.abs(emp_p - p_true))) < 4.0e-3
    assert math.isclose(float(np.mean(danger_frac_sqmc)), p_danger, abs_tol=2.0e-3)

    # Analytical i.i.d. binomial variance of danger fraction is p_d*(1-p_d)/K.
    var_iid = p_danger * (1.0 - p_danger) / float(k_out)
    var_sqmc = float(np.var(danger_frac_sqmc))
    # Gerber & Chopin SQMC cuts deal-in indicator variance by > 20x (bound <= 0.25 / K^2)!
    assert var_sqmc <= (0.25 / float(k_out * k_out)) + 1.0e-5
    assert var_sqmc < 0.05 * var_iid

    # Threat key sanity: high-dora + hero-wait-overlap + Riichi opponent scores strictly higher!
    tok = np.zeros((1, 39, 128), dtype=np.uint16)
    tok[0, 4, 0] = _f32_to_bf16_u16(2.0)  # Hero holds face 4 (5m)
    tok[0, 4, 7] = _f32_to_bf16_u16(0.5)  # 2x dora on face 4
    tok[0, TOK_OPP_SEAT_SLICE.start, TOK_SEAT_COL_RIICHI] = _f32_to_bf16_u16(1.0)  # Opp 0 Riichi
    w_cmp = np.zeros((1, 2, 4, 37), dtype=np.uint8)
    w_cmp[0, 0, 0, 27] = 1  # World 0: safe non-dora honor
    w_cmp[0, 1, 0, 4] = 2  # World 1: Riichi opp holds 2x dora 5m + red 5m
    w_cmp[0, 1, 0, 34] = 1
    tk = compute_world_threat_keys_np(w_cmp, tok)
    assert float(tk[0, 1]) > float(tk[0, 0])

    # With physics bitmask: opponent legal_ron on Hero's candidate face 4 dominates threat key!
    phys = np.zeros((1, 2, 3, 4), dtype=np.uint32)
    phys[0, 1, 0, 1] = np.uint32(1 << 4)  # opp 0 legal_ron on face 4
    phys[0, 1, 0, 2] = np.uint32(1 << 4)  # is_tenpai=1, shanten=0
    cand_m = np.zeros((1, 34), dtype=np.float32)
    cand_m[0, 4] = 1.0
    tk_p = compute_world_threat_keys_np(w_cmp, tok, phys=phys, cand_tile_mask=cand_m)
    assert float(tk_p[0, 1]) > float(tk_p[0, 0]) + 20.0

    # Stage-0 opt-in --sqmc-stage0 requests K=k_prop and danger-sorted resamples down to k_worlds!
    seen_k: list[int] = []

    class _MockMextSqmc:
        def sample_conserved_worlds_b1_b2_batch(
            self, sp: Any, sb_list: list[bytes], *args: Any, K: int, **kw: Any
        ) -> dict[str, Any]:
            del sp, args, kw
            seen_k.append(int(K))
            g = len(sb_list)
            return {
                "worlds_4x37": np.zeros((g, K, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.linspace(-1.0, 1.0, K, dtype=np.float32)[None, :].repeat(
                    g, axis=0
                ),
                "raw_riichi_invalid": 0,
            }

    tel_s0 = V8SearchTelemetry()
    cfg_s0 = V8SearchConfig(
        cand_ckpt="a.st", opp_ckpt="b.st", k_worlds=32, k_prop=96, sqmc_stage0=True
    )
    cfg_s0.validate()
    w_s0, wv_s0, wt_s0 = sample_hard_worlds(
        cfg=cfg_s0,
        mext=_MockMextSqmc(),
        sp=None,
        telemetry=tel_s0,
        b2_logit_bias=-math.log(4.0),
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=[b"R0"],
        tok_h=tok,
        b1_h=None,
        b2_h=None,
        enc_h=None,
        seed_u64=42,
        cand_tile_mask=cand_m,
    )
    assert seen_k == [96]
    assert w_s0.shape == (1, 32, 4, 37) and int(np.sum(wv_s0)) == 32
    np.testing.assert_array_equal(wt_s0, np.ones((1, 32), dtype=np.float64))
    assert tel_s0.infonce_roots == 1 and 0.0 < tel_s0.infonce_ess_sum <= 1.0


def test_asympcs_paired_crn_adaptive_k_early_stop_and_safety() -> None:
    """Verify AsympCS Adaptive-K stops easy roots at K=32, runs ties to K_max, and is safe."""
    assert plan_adaptive_k_stages(32, 256) == ((0, 32), (32, 64), (64, 128), (128, 256))
    assert plan_adaptive_k_stages(32, 64) == ((0, 32), (32, 64))
    assert plan_adaptive_k_stages(32, 16) == ((0, 16),)

    # Anytime-valid safety across 200 synthetic paired-CRN normal payoff trials:
    # True leader (index 1) leads by +0.08 with noisy paired diffs sigma=0.25 -> never eliminated!
    rng = np.random.default_rng(202612)
    n_mc = 200
    true_leader_eliminated = 0
    stages_256 = plan_adaptive_k_stages(32, 256)
    lp_4 = np.log(np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64))
    w_256 = np.ones((256,), dtype=np.float64)
    for _ in range(n_mc):
        base = rng.normal(0.0, 1.0, size=256)
        means = np.array([0.00, 0.08, -0.05, -0.15], dtype=np.float64)
        q_mc = base[None, :] + means[:, None] + rng.normal(0.0, 0.25, size=(4, 256))
        surv = np.arange(4, dtype=np.int32)
        for _, w_e in stages_256:
            if surv.size <= 1:
                break
            kl = asympcs_prune_survivors(lp_4[surv], q_mc[surv, :w_e], w_256[:w_e], 0.0, 0.05)
            surv = surv[kl]
        if 1 not in surv.tolist():
            true_leader_eliminated += 1
    assert true_leader_eliminated <= 5  # Strictly within anytime-valid alpha=0.05 envelope

    # End-to-end V8SearchEngine test with adaptive_k=True, k_worlds=128, adaptive_k_min=32:
    # Root 0: clearly separated winner (cand 1 beats 0 by +0.40, low noise) -> stops at K=32!
    # Root 1: tied candidates (equal payoffs) -> continues all the way to K=128!
    rolled_worlds_by_root: dict[int, set[int]] = {0: set(), 1: set()}

    class _MockExtPool:
        def get_hero_state_bytes_and_actions(
            self, cohort: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            del cohort
            n = int(slots.size)
            aids = np.tile(np.arange(32, dtype=np.int32)[None, :], (n, 1))
            return [f"AK{i}".encode() for i in range(n)], aids

    class _MockMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, sp: Any, sb_list: list[bytes], *args: Any, K: int, **kw: Any
        ) -> dict[str, Any]:
            del sp, args, kw
            g = len(sb_list)
            return {
                "worlds_4x37": np.zeros((g, K, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    class _AdaptiveMockPool:
        def __init__(self) -> None:
            self.num_slots = 2
            self.slots: list[dict[str, Any]] = [{}, {}]

        def load_stage2_wave_ragged(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            del sb_w
            k_w = int(w_arr.shape[1])
            src_kw = np.asarray(kw["src_kw"], dtype=np.int32)
            copy_idx = np.asarray(kw["copy_idx"], dtype=np.int32)
            n_pairs = int(pair_cand_act_id.size)
            n_lanes = n_pairs * k_w
            leaf_u = np.zeros((n_lanes,), dtype=np.float32)
            for p_i in range(n_pairs):
                rl = int(pair_root_local[p_i])
                rg = (int(copy_idx[rl, 0]) >> 18) & 0xFFF
                ca = int(pair_cand_act_id[p_i])
                wks = src_kw[rl]
                rolled_worlds_by_root[rg].update(int(x) for x in wks.tolist())
                sl = slice(p_i * k_w, (p_i + 1) * k_w)
                luck = np.sin(wks.astype(np.float64) * 0.7) * 0.5
                if rg == 0:
                    # Clearly separated: cand 1 beats all others by +0.40 with tiny noise!
                    delta = 0.40 if ca == 1 else (0.0 if ca == 0 else -0.25)
                    leaf_u[sl] = (luck + delta + 0.01 * np.cos(wks + ca)).astype(np.float32)
                else:
                    # Tied root: cand 0 & 1 have identical mean with alternating noise -> K=128!
                    noise = np.where((wks % 2) == 0, 0.12, -0.12) * (1.0 if ca == 1 else -1.0)
                    leaf_u[sl] = (luck + (noise if ca <= 1 else -0.001)).astype(np.float32)
            self.slots[sid] = {
                "active": np.zeros((n_lanes,), dtype=np.uint8),
                "latched": np.ones((n_lanes,), dtype=np.uint8),
                "leaf_util": leaf_u,
            }
            return 0  # Immediately latched on load!

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    logits = np.full((2, 32), -9.0, dtype=np.float32)
    logits[0, :3] = [1.0, 0.9, 0.8]
    logits[1, :2] = [1.0, 1.0]
    cfg = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=128,
        shortlist_m=4,
        tau=0.025,
        margin_thr=2.0,
        adaptive_k=True,
        adaptive_alpha=0.05,
        adaptive_k_min=32,
    )
    eng = V8SearchEngine(
        cfg=cfg,
        mext=_MockMext(),
        eval_pool=_MockExtPool(),
        sp=_AdaptiveMockPool(),
        root_actor_fn=lambda *a: {"action_logits": logits},
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({},),
        pub_splits={},
        rollout_buckets=(128, 256, 512),
        wave_cap=512,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=-math.log(4.0),
        is_cpu=True,
    )
    out = eng.select_cohort_actions(
        0,
        {
            "n_hero": 2,
            "hero_tok_pad128_u16": np.zeros((2, 39, 128), dtype=np.uint16),
            "hero_events_u32": np.zeros((2, 72), dtype=np.uint32),
            "hero_event_lens": np.zeros((2,), dtype=np.int32),
            "hero_desc_bk": np.zeros((2, 32, 16), dtype=np.int8),
            "hero_legal_counts": np.array([3, 2], dtype=np.int32),
        },
    )
    assert out[0] == 1  # Root 0 overrode to cand 1
    assert len(rolled_worlds_by_root[0]) == 32  # Stopped early at K=32!
    assert len(rolled_worlds_by_root[1]) == 128  # Tied root continued all the way to K=128!
    td = eng.telemetry.to_dict()
    assert math.isclose(td["mean_k_used"], 80.0, abs_tol=1.0e-12)
    assert td["crn_se"] > 0.0  # Root 0 overrode with paired SE > 0!


def test_safebayes_riichi_tempering_ess_bisection_multi_riichi_and_pipeline() -> None:
    """Verify SafeBayes ESS bisection, 2-Riichi product, bucket reuse, furiten fix, and no-op."""
    eps = 1.0e-4
    la = math.log(eps + 0.85)
    lb = math.log(eps + 0.002)

    # 1) Mixed 64-world batches:
    #    Row 0: 4 Hand A + 60 Hand B -> bisection clamps eta_eff < 1.0 to keep ESS/64 >= 0.25.
    #    Row 1: 32 Hand A + 32 Hand B -> full eta=1.0 already has ESS/64 >= 0.50 >= 0.25.
    #    Row 2: non-Riichi root -> untouched base_log_w, eta_eff == 0.0.
    #    Row 3: already-collapsed base distribution (ess(0) < 0.25) -> eta_eff == 0.0.
    base_lw = np.zeros((4, 64), dtype=np.float64)
    base_lw[3, 0] = 8.0  # Single dominant world => base ESS/64 << 0.25
    lls = np.zeros((4, 64), dtype=np.float64)
    lls[0, :4] = la
    lls[0, 4:] = lb
    lls[1, :32] = la
    lls[1, 32:] = lb
    lls[2, :] = lb  # Must be ignored since has_riichi_mask[2] == 0
    lls[3, :4] = la
    lls[3, 4:] = lb
    wv = np.ones((4, 64), dtype=np.uint8)
    hrm = np.array([1, 1, 0, 1], dtype=np.uint8)

    lw_out, w_out, eta_eff, ess_r = safebayes_temper_weights_np(
        base_lw, lls, wv, hrm, eta=1.0, ess_floor=0.25
    )
    assert 0.0 < float(eta_eff[0]) < 1.0
    assert 0.25 <= float(ess_r[0]) < 0.26
    assert float(np.mean(w_out[0, :4])) > 2.0 * float(np.mean(w_out[0, 4:]))
    assert math.isclose(float(np.sum(w_out[0])), 1.0, abs_tol=1.0e-12)

    assert math.isclose(float(eta_eff[1]), 1.0, abs_tol=1.0e-12)
    assert float(ess_r[1]) >= 0.25
    assert float(np.mean(w_out[1, :32])) > 2.0 * float(np.mean(w_out[1, 32:]))

    assert float(eta_eff[2]) == 0.0
    np.testing.assert_allclose(lw_out[2], base_lw[2], atol=1.0e-12)
    assert float(eta_eff[3]) == 0.0
    np.testing.assert_allclose(lw_out[3], base_lw[3], atol=1.0e-12)

    # 2) Two simultaneous Riichi opponents multiply exact likelihoods via np.add.at + invalid cidx.
    #    1 root, K=32 worlds:
    #    worlds 0..3: match BOTH Riichi seats (L1=0.80, L2=0.70)
    #    worlds 4..15: match ONLY seat 1 (L1=0.80, L2=0.01)
    #    worlds 16..30: match NEITHER (L1=0.01, L2=0.01)
    #    world 31: seat 1 valid (L1=0.50), seat 2 invalid (target_c_idx=-1 -> log(eps))
    k_m = 32
    p_s1 = np.array([0.80] * 16 + [0.01] * 15 + [0.50], dtype=np.float64)
    p_s2 = np.array([0.70] * 4 + [0.01] * 27 + [0.0], dtype=np.float64)
    n_it = 2 * k_m
    it_g = np.zeros((n_it,), dtype=np.int32)
    it_k = np.concatenate([np.arange(k_m, dtype=np.int32), np.arange(k_m, dtype=np.int32)])
    it_c = np.zeros((n_it,), dtype=np.int32)
    it_c[-1] = -1  # Invalid candidate slot on world 31, seat 2
    it_lc = np.full((n_it,), 2, dtype=np.int32)
    # Encode exact item probability in tok[:, 0, 0] as integer 0..10000 for mock root_actor_fn.
    it_tok = np.zeros((n_it, 39, 128), dtype=np.uint16)
    p_all = np.concatenate([p_s1, p_s2])
    it_tok[:, 0, 0] = np.round(p_all * 10000.0).astype(np.uint16)

    class _MockMextMulti:
        def encode_safebayes_riichi_batch(
            self,
            sp: Any,
            sb_list: list[bytes],
            snaps_bytes: np.ndarray,
            worlds_4x37: np.ndarray,
            world_valid: np.ndarray,
            seed: int,
        ) -> dict[str, Any]:
            del sp, sb_list, snaps_bytes, worlds_4x37, world_valid, seed
            return {
                "n_items": n_it,
                "tok_pad128_u16": it_tok,
                "events_u32": np.zeros((n_it, 72), dtype=np.uint32),
                "event_lens": np.zeros((n_it,), dtype=np.int32),
                "desc_bk": np.zeros((n_it, 32, 16), dtype=np.int8),
                "legal_counts": it_lc,
                "item_g": it_g,
                "item_k": it_k,
                "target_c_idx": it_c,
                "has_riichi_mask": np.array([1], dtype=np.uint8),
                "post_tR_furiten_pen": np.zeros((1, k_m), dtype=np.float32),
            }

    seen_multi_buckets: list[int] = []

    def _prob_actor(
        tok: np.ndarray,
        ev: np.ndarray,
        el: np.ndarray,
        db: np.ndarray,
        lc: np.ndarray,
        te: np.ndarray | None,
        cf: np.ndarray | None,
    ) -> dict[str, Any]:
        del ev, el, db, te, cf
        b = int(tok.shape[0])
        seen_multi_buckets.append(b)
        assert bool(np.all(lc >= 1))
        probs = np.clip(tok[:, 0, 0].astype(np.float64) / 10000.0, 1.0e-6, 1.0 - 1.0e-6)
        lg = np.full((b, 32), -9.0, dtype=np.float32)
        lg[:, 0] = np.log(probs / (1.0 - probs)).astype(np.float32)
        lg[:, 1] = 0.0
        # Include sentinel b1/b2 objects that would crash if accidentally fetched.
        return {"action_logits": lg, "b1_probs": object(), "b2_wait_probs": object()}

    log_l_m, hrm_m, _, n_inv_m = score_safebayes_riichi_batched(
        mext=_MockMextMulti(),
        sp=None,
        sb_list=[b"R0"],
        snaps_bytes=np.zeros((1, 4, 16), dtype=np.uint8),
        worlds_4x37=np.zeros((1, k_m, 4, 37), dtype=np.uint8),
        world_valid=np.ones((1, k_m), dtype=np.uint8),
        seed=7,
        root_actor_fn=_prob_actor,
        hero_buckets=(16, 32),
        sharding=None,
        eps=eps,
    )
    assert n_inv_m == 1
    assert seen_multi_buckets == [32, 32]  # 63 valid items -> 32 + 31 (padded to 32)
    exp_l = np.array(
        [math.log(eps + p_s1[k]) + math.log(eps + p_s2[k]) for k in range(k_m - 1)]
        + [math.log(eps + 0.50) + math.log(eps)],
        dtype=np.float64,
    )
    np.testing.assert_allclose(log_l_m[0], exp_l, atol=1.0e-5)
    _, w_m, eta_m, ess_m = safebayes_temper_weights_np(
        np.zeros((1, k_m), dtype=np.float64),
        log_l_m,
        np.ones((1, k_m), dtype=np.uint8),
        hrm_m,
        eta=1.0,
        ess_floor=0.25,
    )
    assert float(ess_m[0]) >= 0.25 and 0.0 < float(eta_m[0]) < 1.0
    assert float(np.mean(w_m[0, :4])) > float(np.mean(w_m[0, 4:16])) > float(np.mean(w_m[0, 16:31]))

    # 3) End-to-end V8SearchEngine:
    #    - Root 0 (Riichi active): 8 Hand-A worlds (k=0..7) favor cand 1 (+1.0 vs 0.0),
    #      24 Hand-B worlds (k=8..31) favor cand 0 (+0.2 vs 0.0).
    #      SWAR log_lik_delta falsely penalizes Hand A (-8.0, pre-t_R double-count), while
    #      post_tR_furiten_pen is 0.0 for Hand A and -1.0 for world 31 only!
    #      With safebayes_eta=1.0: post_tR_furiten_pen replaces pre-t_R + SafeBayes boosts Hand A
    #      -> overrides blueprint action 0 to action 1!
    #    - Root 1 (no Riichi): stays on SWAR log_lik_delta, unaffected by SafeBayes.
    #    - With safebayes_eta=0.0: 100% no-op (never calls get_hero_riichi_snaps or encode!).
    k_e2e = 32
    hero_b = (16, 32)
    snap_calls: list[int] = []
    encode_calls: list[int] = []
    actor_batch_sizes: list[int] = []
    tail_lc_ok: list[bool] = []

    class _E2EExtPool:
        def __init__(self, mask: np.ndarray) -> None:
            self._mask = mask

        def get_hero_state_bytes_and_actions(
            self, cohort: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            del cohort
            n = int(slots.size)
            aids = np.tile(np.arange(32, dtype=np.int32)[None, :], (n, 1))
            return [f"SB{i}".encode() for i in range(n)], aids

        def get_hero_riichi_snaps(self, cohort: int, slots: np.ndarray) -> dict[str, np.ndarray]:
            del cohort
            snap_calls.append(int(slots.size))
            return {
                "snaps_bytes": np.zeros((int(slots.size), 4, 24), dtype=np.uint8),
                "snap_mask": self._mask.copy(),
            }

    class _E2EMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, sp: Any, sb_list: list[bytes], *args: Any, K: int, **kw: Any
        ) -> dict[str, Any]:
            del sp, args, kw
            g = len(sb_list)
            # Pre-t_R furiten falsely crushes Hand A (k<8) on root 0 so baseline picks cand 0.
            ll = np.zeros((g, K), dtype=np.float32)
            ll[0, :8] = -8.0
            worlds = np.zeros((g, K, 4, 37), dtype=np.uint8)
            for k in range(K):
                worlds[:, k, 0, 0] = k
            return {
                "worlds_4x37": worlds,
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": ll,
                "raw_riichi_invalid": 0,
            }

        def encode_safebayes_riichi_batch(
            self,
            sp: Any,
            sb_list: list[bytes],
            snaps_bytes: np.ndarray,
            worlds_4x37: np.ndarray,
            world_valid: np.ndarray,
            seed: int,
        ) -> dict[str, Any]:
            del sp, sb_list, snaps_bytes, world_valid, seed
            g, k_in = int(worlds_4x37.shape[0]), int(worlds_4x37.shape[1])
            encode_calls.append(k_in)
            # Emit items ONLY for root 0 (k_in items; world k_in-1 has target_c_idx=-1 to test
            # chunking with non-bucket-aligned valid count k_in - 1 -> zero-padded tail!).
            tok_e = np.zeros((k_in, 39, 128), dtype=np.uint16)
            tok_e[:8, 0, 0] = 8500  # Hand A: P = 0.85
            tok_e[8:, 0, 0] = 20  # Hand B: P = 0.002
            tok_e[:, 0, 1] = 1  # Tag as SafeBayes call for mock actor
            cidx = np.zeros((k_in,), dtype=np.int32)
            cidx[-1] = -1  # 1 invalid item => k_in - 1 valid items (pads tail!)
            post_pen = np.zeros((g, k_in), dtype=np.float32)
            post_pen[0, -1] = -1.0  # Exact post-t_R penalty only on last world
            hrm_e = np.zeros((g,), dtype=np.uint8)
            hrm_e[0] = 1
            return {
                "n_items": k_in,
                "tok_pad128_u16": tok_e,
                "events_u32": np.zeros((k_in, 72), dtype=np.uint32),
                "event_lens": np.zeros((k_in,), dtype=np.int32),
                "desc_bk": np.zeros((k_in, 32, 16), dtype=np.int8),
                "legal_counts": np.full((k_in,), 2, dtype=np.int32),
                "item_g": np.zeros((k_in,), dtype=np.int32),
                "item_k": np.arange(k_in, dtype=np.int32),
                "target_c_idx": cidx,
                "has_riichi_mask": hrm_e,
                "post_tR_furiten_pen": post_pen,
            }

    class _E2ESearchPool:
        def __init__(self) -> None:
            self.num_slots = 2
            self.slots: list[dict[str, Any]] = [{}, {}]

        def load_stage2_wave_ragged(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            del sb_w, kw
            k_w = int(w_arr.shape[1])
            n_pairs = int(pair_cand_act_id.size)
            n_lanes = n_pairs * k_w
            leaf_u = np.zeros((n_lanes,), dtype=np.float32)
            for p_i in range(n_pairs):
                rl = int(pair_root_local[p_i])
                ca = int(pair_cand_act_id[p_i])
                sl = slice(p_i * k_w, (p_i + 1) * k_w)
                w_ids = w_arr[rl, :, 0, 0]
                is_hand_a = w_ids < 8
                # Cand 1 wins big on Hand A (+1.0 vs 0.0), loses slightly on Hand B (0.0 vs 0.15).
                leaf_u[sl] = np.where(
                    ca == 1, np.where(is_hand_a, 1.0, 0.0), np.where(is_hand_a, 0.0, 0.15)
                ).astype(np.float32)
            self.slots[sid] = {
                "active": np.zeros((n_lanes,), dtype=np.uint8),
                "latched": np.ones((n_lanes,), dtype=np.uint8),
                "leaf_util": leaf_u,
            }
            return 0

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    root_logits = np.full((2, 32), -9.0, dtype=np.float32)
    root_logits[:, :2] = [1.05, 1.00]  # Blueprint prefers action 0

    def _e2e_actor(
        tok: np.ndarray,
        ev: np.ndarray,
        el: np.ndarray,
        db: np.ndarray,
        lc: np.ndarray,
        te: np.ndarray | None,
        cf: np.ndarray | None,
    ) -> dict[str, Any]:
        del ev, el, db, te, cf
        b = int(tok.shape[0])
        if b > 0 and int(tok[0, 0, 1]) == 1:
            actor_batch_sizes.append(b)
            # Last slot is zero-padded tail since 31 valid items -> bucket 32: lc[-1] MUST be 1!
            tail_lc_ok.append(int(lc[-1]) == 1 and int(tok[-1, 0, 1]) == 0)
            probs = np.clip(tok[:, 0, 0].astype(np.float64) / 10000.0, 1.0e-6, 1.0 - 1.0e-6)
            lg = np.full((b, 32), -9.0, dtype=np.float32)
            lg[:, 0] = np.log(probs / (1.0 - probs)).astype(np.float32)
            lg[:, 1] = 0.0
            return {"action_logits": lg}
        return {"action_logits": root_logits[:b]}

    prep_e2e = {
        "n_hero": 2,
        "hero_tok_pad128_u16": np.zeros((2, 39, 128), dtype=np.uint16),
        "hero_events_u32": np.zeros((2, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((2,), dtype=np.int32),
        "hero_desc_bk": np.zeros((2, 32, 16), dtype=np.int8),
        "hero_legal_counts": np.array([2, 2], dtype=np.int32),
    }

    # 3a) SafeBayes OFF (safebayes_eta=0.0): 100% no-op, root 0 stays on action 0!
    cfg_off = V8SearchConfig(
        cand_ckpt="a.st", opp_ckpt="b.st", k_worlds=k_e2e, shortlist_m=2, safebayes_eta=0.0
    )
    eng_off = V8SearchEngine(
        cfg=cfg_off,
        mext=_E2EMext(),
        eval_pool=_E2EExtPool(np.array([1, 0], dtype=np.uint8)),
        sp=_E2ESearchPool(),
        root_actor_fn=_e2e_actor,
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({},),
        pub_splits={},
        rollout_buckets=(128,),
        wave_cap=128,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=-math.log(4.0),
        is_cpu=True,
        hero_buckets=hero_b,
    )
    out_off = eng_off.select_cohort_actions(0, prep_e2e)
    assert out_off.tolist() == [0, 1]
    assert snap_calls == [] and encode_calls == [] and actor_batch_sizes == []
    td_off = eng_off.telemetry.to_dict()
    assert td_off["safebayes_riichi_roots"] == 0
    assert td_off["safebayes_ess_ratio"] == 1.0
    assert td_off["safebayes_eta_eff"] == 0.0
    assert td_off["safebayes_invalid_cidx"] == 0

    # 3b) SafeBayes ON with all-zero snap_mask: skips encode immediately (0.00 ms fast path)!
    cfg_on = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=k_e2e,
        shortlist_m=2,
        safebayes_eta=1.0,
        safebayes_eps=eps,
        safebayes_ess_floor=0.25,
    )
    eng_nomask = V8SearchEngine(
        cfg=cfg_on,
        mext=_E2EMext(),
        eval_pool=_E2EExtPool(np.array([0, 0], dtype=np.uint8)),
        sp=_E2ESearchPool(),
        root_actor_fn=_e2e_actor,
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({},),
        pub_splits={},
        rollout_buckets=(128,),
        wave_cap=128,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=-math.log(4.0),
        is_cpu=True,
        hero_buckets=hero_b,
    )
    _ = eng_nomask.select_cohort_actions(0, prep_e2e)
    assert snap_calls == [2] and encode_calls == []

    # 3c) SafeBayes ON with active Riichi on root 0: bucket reuse, post-t_R fix, overrides to 1!
    snap_calls.clear()
    eng_on = V8SearchEngine(
        cfg=cfg_on,
        mext=_E2EMext(),
        eval_pool=_E2EExtPool(np.array([1, 0], dtype=np.uint8)),
        sp=_E2ESearchPool(),
        root_actor_fn=_e2e_actor,
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({},),
        pub_splits={},
        rollout_buckets=(128,),
        wave_cap=128,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=-math.log(4.0),
        is_cpu=True,
        hero_buckets=hero_b,
    )
    out_on = eng_on.select_cohort_actions(0, prep_e2e)
    assert out_on.tolist() == [1, 1]  # SafeBayes + post-t_R furiten fix flipped root 0 from 0 -> 1!
    assert snap_calls == [2] and encode_calls == [k_e2e]
    assert set(actor_batch_sizes) <= set(hero_b) and actor_batch_sizes == [32]
    assert tail_lc_ok == [True]
    td_on = eng_on.telemetry.to_dict()
    assert td_on["safebayes_riichi_roots"] == 1
    assert td_on["safebayes_invalid_cidx"] == 1
    assert td_on["safebayes_ess_ratio"] >= 0.25
    assert 0.0 < td_on["safebayes_eta_eff"] <= 1.0

    summ = build_v8_summary_dict(
        {"arena_pl_raw": 0.1},
        td_on,
        cfg_on,
        vgrp_path=Path("vgrp.bin"),
        portfolio_paths=("a.st",),
        infonce_use_physics=False,
        b2_bias=-math.log(4.0),
    )
    assert math.isclose(summ["search_safebayes_eta"], 1.0)
    assert math.isclose(summ["search_safebayes_eps"], eps)
    assert math.isclose(summ["search_safebayes_ess_floor"], 0.25)

    # 3d) SafeBayes stacked with Stage-0 SQMC & Stage-1 InfoNCE scores K_prop worlds & keeps ESS,
    #     and with sharding!=None fetches ONLY action_logits via jax.device_get (never b1/b2)!
    cfg_sqmc = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=16,
        k_prop=48,
        sqmc_stage0=True,
        safebayes_eta=1.0,
        safebayes_eps=eps,
        safebayes_ess_floor=0.25,
    )
    tel_sqmc = V8SearchTelemetry()
    encode_calls.clear()
    actor_batch_sizes.clear()
    w_sq, wv_sq, wt_sq = sample_hard_worlds(
        cfg=cfg_sqmc,
        mext=_E2EMext(),
        sp=None,
        telemetry=tel_sqmc,
        b2_logit_bias=-math.log(4.0),
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=[b"R0", b"R1"],
        tok_h=np.zeros((2, 39, 128), dtype=np.uint16),
        b1_h=None,
        b2_h=None,
        enc_h=None,
        seed_u64=123,
        snaps_bytes=np.zeros((2, 4, 24), dtype=np.uint8),
        snap_mask=np.array([1, 0], dtype=np.uint8),
        root_actor_fn=_e2e_actor,
        hero_buckets=hero_b,
    )
    assert encode_calls == [48] and actor_batch_sizes == [32, 16]
    assert w_sq.shape == (2, 16, 4, 37) and int(np.sum(wv_sq)) == 32
    np.testing.assert_array_equal(wt_sq, np.ones((2, 16), dtype=np.float64))
    assert tel_sqmc.to_dict()["safebayes_riichi_roots"] == 1
    assert tel_sqmc.to_dict()["safebayes_ess_ratio"] >= (0.25 * 16.0) / 48.0
    assert math.isclose(tel_sqmc.to_dict()["safebayes_eta_eff"], 1.0, abs_tol=1.0e-12)

    # InfoNCE + SafeBayes + sharding!=None (mocked jax.device_get verifies ONLY logits fetched,
    # plus wire-v7 optional tok_ext_u16 / cand_feat_u16 tail-padded to hero_buckets).
    fetched_tags: list[str] = []
    seen_v7_shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    class _TaggedLogits:
        def __init__(self, arr: np.ndarray, tag: str) -> None:
            self.arr = arr
            self.tag = tag

    class _E2EMextV7(_E2EMext):
        def encode_safebayes_riichi_batch(
            self,
            sp: Any,
            sb_list: list[bytes],
            snaps_bytes: np.ndarray,
            worlds_4x37: np.ndarray,
            world_valid: np.ndarray,
            seed: int,
        ) -> dict[str, Any]:
            out = super().encode_safebayes_riichi_batch(
                sp, sb_list, snaps_bytes, worlds_4x37, world_valid, seed
            )
            n = int(out["n_items"])
            out["tok_ext_u16"] = np.ones((n, 39, 32), dtype=np.uint16)
            out["cand_feat_u16"] = np.ones((n, 32, 16), dtype=np.uint16)
            return out

    def _v7_sharded_actor(
        tok: np.ndarray,
        ev: np.ndarray,
        el: np.ndarray,
        db: np.ndarray,
        lc: np.ndarray,
        te: np.ndarray | None,
        cf: np.ndarray | None,
    ) -> dict[str, Any]:
        assert te is not None and cf is not None
        seen_v7_shapes.append((te.shape, cf.shape))
        res = _e2e_actor(tok, ev, el, db, lc, None, None)
        return {
            "action_logits": _TaggedLogits(res["action_logits"], "logits"),
            "b1_probs": _TaggedLogits(np.zeros((1,), dtype=np.float32), "FORBIDDEN_B1"),
            "b2_wait_probs": _TaggedLogits(np.zeros((1,), dtype=np.float32), "FORBIDDEN_B2"),
        }

    fake_jnp = types.ModuleType("jax.numpy")
    fake_jnp.concatenate = np.concatenate  # type: ignore[attr-defined]
    fake_jnp.repeat = np.repeat  # type: ignore[attr-defined]
    fake_jax = types.ModuleType("jax")
    fake_jax.numpy = fake_jnp  # type: ignore[attr-defined]
    fake_jax.device_put = lambda x, sh: x  # type: ignore[attr-defined]

    def _mock_device_get(x: Any) -> Any:
        if isinstance(x, _TaggedLogits):
            fetched_tags.append(x.tag)
            return x.arr
        return x

    fake_jax.device_get = _mock_device_get  # type: ignore[attr-defined]

    cfg_ic = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=16,
        k_prop=48,
        infonce_ckpt="ic.st",
        infonce_temp=2.0,
        safebayes_eta=1.0,
        safebayes_eps=eps,
        safebayes_ess_floor=0.25,
    )
    tel_ic = V8SearchTelemetry()
    encode_calls.clear()
    actor_batch_sizes.clear()
    with patch.dict(sys.modules, {"jax": fake_jax, "jax.numpy": fake_jnp}):
        w_ic, wv_ic, wt_ic = sample_hard_worlds(
            cfg=cfg_ic,
            mext=_E2EMextV7(),
            sp=None,
            telemetry=tel_ic,
            b2_logit_bias=-math.log(4.0),
            infonce_score_fn=lambda p, e, w: np.zeros(
                (int(w.shape[0]), int(w.shape[1])), np.float32
            ),
            infonce_params={"w": 1},
            infonce_use_physics=False,
            sharding="fake_tpu_sharding",
            sb_list=[b"R0", b"R1"],
            tok_h=np.zeros((2, 39, 128), dtype=np.uint16),
            b1_h=None,
            b2_h=None,
            enc_h=np.zeros((2, 39, 16), dtype=np.float32),
            seed_u64=123,
            snaps_bytes=np.zeros((2, 4, 24), dtype=np.uint8),
            snap_mask=np.array([1, 0], dtype=np.uint8),
            root_actor_fn=_v7_sharded_actor,
            hero_buckets=hero_b,
        )
    assert encode_calls == [48]
    assert set(actor_batch_sizes) <= set(hero_b) and actor_batch_sizes == [32, 16]
    assert seen_v7_shapes == [((32, 39, 32), (32, 32, 16)), ((16, 39, 32), (16, 32, 16))]
    assert fetched_tags == ["logits", "logits"]
    assert w_ic.shape == (2, 16, 4, 37) and int(np.sum(wv_ic)) == 32
    np.testing.assert_array_equal(wt_ic, np.ones((2, 16), dtype=np.float64))
    td_ic = tel_ic.to_dict()
    assert td_ic["safebayes_riichi_roots"] == 1
    assert td_ic["safebayes_ess_ratio"] >= (0.25 * 16.0) / 48.0
    assert math.isclose(td_ic["safebayes_eta_eff"], 1.0, abs_tol=1.0e-12)


def test_p0_1_sqmc_dyadic_van_der_corput_prefix_unbiasedness() -> None:
    """Verify P0-1: Van der Corput radical inverse eliminates SQMC prefix-quantile bias."""
    np.testing.assert_allclose(
        _van_der_corput_phi2_np(8),
        [0.0, 0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875],
        atol=1.0e-12,
    )
    np.testing.assert_allclose(_van_der_corput_phi2_np(1), [0.0], atol=1.0e-12)
    np.testing.assert_allclose(
        _van_der_corput_phi2_np(6),
        [0.0, 0.5, 0.25, 0.75, 0.125, 0.625],
        atol=1.0e-12,
    )

    rng = np.random.default_rng(202604)
    k_prop, k_out = 192, 64
    worlds = np.zeros((1, k_prop, 4, 37), dtype=np.uint8)
    for k in range(k_prop):
        worlds[0, k, 0, 0] = k
    wv = np.ones((1, k_prop), dtype=np.uint8)
    scores = rng.normal(0.0, 0.7, size=(1, k_prop))
    threat = rng.uniform(0.0, 10.0, size=(k_prop,))
    sort_keys = threat[None, :]

    w_res, wv_res, _ = infonce_systematic_resample_np(
        worlds, wv, scores, k_out, temp=1.0, seed=91000, sort_keys=sort_keys
    )
    assert int(np.sum(wv_res)) == k_out
    picked = w_res[0, :, 0, 0].astype(np.int32)
    th = threat[picked]

    # Every dyadic prefix/half/quarter spans the entire [0, 1) threat distribution!
    mean_h0 = float(np.mean(th[0:32]))
    mean_h1 = float(np.mean(th[32:64]))
    mean_q0 = float(np.mean(th[0:16]))
    mean_q3 = float(np.mean(th[48:64]))
    assert abs(mean_h0 - mean_h1) < 0.35
    assert abs(mean_q0 - mean_q3) < 0.75

    # Across 200 seeds, dyadic prefix mean bias is O(1/K) instead of O(spread).
    diffs_half = []
    diffs_quarter = []
    for s_i in range(200):
        wr, _, _ = infonce_systematic_resample_np(
            worlds, wv, scores, k_out, temp=1.0, seed=5000 + s_i * 101, sort_keys=sort_keys
        )
        t_s = threat[wr[0, :, 0, 0].astype(np.int32)]
        diffs_half.append(abs(float(np.mean(t_s[0:32])) - float(np.mean(t_s[32:64]))))
        diffs_quarter.append(abs(float(np.mean(t_s[0:16])) - float(np.mean(t_s[48:64]))))
    assert float(np.mean(diffs_half)) < 0.25
    assert float(np.mean(diffs_quarter)) < 0.60


def test_p1_2_safebayes_target_k_worlds_no_shutoff_under_infonce() -> None:
    """Verify P1-2: target_k_worlds=64 prevents SafeBayes shutoff when InfoNCE ESS=35/192."""
    k_prop, k_target = 192, 64
    # Construct base_log_w with exact Kish ESS = 35 / 192 (0.1823 < 0.25):
    # 35 uniform top worlds at 0.0, 157 suppressed worlds at -20.0.
    base_lw = np.full((2, k_prop), -20.0, dtype=np.float64)
    base_lw[:, :35] = 0.0
    wv = np.ones((2, k_prop), dtype=np.uint8)
    hrm = np.array([1, 1], dtype=np.uint8)

    # Row 0: moderate SafeBayes signal favors 20 of the 35 InfoNCE worlds -> ESS >= 16 -> full eta!
    # Row 1: sharp SafeBayes signal favors only 4 of the 35 worlds -> bisection clamps to ESS >= 16!
    lls = np.full((2, k_prop), math.log(1.0e-4 + 0.005), dtype=np.float64)
    lls[0, :20] = math.log(1.0e-4 + 0.85)
    lls[1, :4] = math.log(1.0e-4 + 0.85)

    # Legacy target_k_worlds=0 preserves existing base-collapse guard (ESS/192=0.182 < 0.25 -> 0.0).
    _, _, eta_legacy, _ = safebayes_temper_weights_np(
        base_lw, lls, wv, hrm, eta=1.0, ess_floor=0.25, target_k_worlds=0
    )
    assert float(eta_legacy[0]) == 0.0 and float(eta_legacy[1]) == 0.0

    # With target_k_worlds=64: floor is ESS >= 16 (16/192 = 0.0833) -> SafeBayes runs!
    _, w_out, eta_eff, ess_r = safebayes_temper_weights_np(
        base_lw, lls, wv, hrm, eta=1.0, ess_floor=0.25, target_k_worlds=k_target
    )
    assert math.isclose(float(eta_eff[0]), 1.0, abs_tol=1.0e-12)
    assert float(ess_r[0]) * k_prop >= 16.0
    assert float(np.mean(w_out[0, :20])) > 10.0 * float(np.mean(w_out[0, 20:35]))

    assert 0.0 < float(eta_eff[1]) < 1.0
    assert 16.0 <= float(ess_r[1]) * k_prop < 16.5
    assert float(np.mean(w_out[1, :4])) > 2.0 * float(np.mean(w_out[1, 4:35]))


def test_p1_3_asympcs_bounded_range_variance_floor() -> None:
    """Verify P1-3: AsympCS variance floor blocks zero-var tie pruning while stopping clear wins."""
    k_32 = 32
    w_32 = np.ones((k_32,), dtype=np.float64)
    tau = 0.025
    # Zero empirical variance across all 32 worlds (identical Q), tiny prior gap tau*delta_lp=0.005.
    q_tie = np.tile(np.linspace(-0.3, 0.3, k_32, dtype=np.float64)[None, :], (2, 1))
    lp_tie = np.array([0.0, -0.005 / tau], dtype=np.float64)
    surv_tie = asympcs_prune_survivors(lp_tie, q_tie, w_32, tau=tau, alpha=0.05)
    assert surv_tie.tolist() == [0, 1]

    # Clearly separated arms (delta = 0.20 >> rad_floor ~ 0.015) still early-stop cleanly at K=32!
    q_sep = np.stack([q_tie[0], q_tie[0] - 0.20], axis=0)
    surv_sep = asympcs_prune_survivors(
        np.zeros((2,), dtype=np.float64), q_sep, w_32, tau=0.0, alpha=0.05
    )
    assert surv_sep.tolist() == [0]

    # At K=64 the variance floor shrinks as 1/K^1.5 so a moderate 0.02 gap prunes cleanly.
    k_64 = 64
    q_64 = np.zeros((2, k_64), dtype=np.float64)
    q_64[1] = -0.02
    surv_64 = asympcs_prune_survivors(
        np.zeros((2,), dtype=np.float64),
        q_64,
        np.ones((k_64,), dtype=np.float64),
        tau=0.0,
        alpha=0.05,
    )
    assert surv_64.tolist() == [0]


def test_p1_4_twin_collapse_logaddexp_mass_preservation() -> None:
    """Verify P1-4: identical-tile twin collapse merges logits via exact logaddexp."""
    b_sz = 3
    desc = np.full((b_sz, 32, 16), -1, dtype=np.int8)
    lc = np.array([3, 3, 3], dtype=np.int32)
    logits = np.full((b_sz, 32), -9.0, dtype=np.float32)

    # Row 0: DISCARD(4)=1.0, TSUMOGIRI(4)=0.8 -> DISCARD wins; merged=logaddexp(1.0, 0.8)=1.598 > 1.3!
    desc[0, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 4, 0]
    desc[0, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
        KIND_TSUMOGIRI,
        4,
        0,
    ]
    desc[0, 2, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 9, 0]
    logits[0, :3] = [1.0, 0.8, 1.3]

    # Row 1: TSUMOGIRI(7) beats DISCARD(7) (0.7 vs 1.2) -> slot 1 survives with logaddexp(1.2, 0.7).
    desc[1, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 7, 0]
    desc[1, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
        KIND_TSUMOGIRI,
        7,
        0,
    ]
    desc[1, 2, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 2, 0]
    logits[1, :3] = [0.7, 1.2, 0.5]

    # Row 2: Exact tie (2.0 vs 2.0) -> lower slot 0 survives with 2.0 + ln(2).
    desc[2, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 3, 0]
    desc[2, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
        KIND_TSUMOGIRI,
        3,
        0,
    ]
    desc[2, 2, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 8, 0]
    logits[2, :3] = [2.0, 2.0, 2.5]

    tok = np.zeros((b_sz, 39, 128), dtype=np.uint16)
    eff_lg, chosen, _, eff_cnt = apply_root_agari_and_twin_gate_np(logits, desc, lc, tok)

    assert eff_cnt.tolist() == [2, 2, 2]
    assert chosen.tolist() == [0, 1, 0]
    assert math.isclose(float(eff_lg[0, 0]), float(np.logaddexp(1.0, 0.8)), abs_tol=1.0e-6)
    assert eff_lg[0, 1] <= -1.0e20
    assert math.isclose(float(eff_lg[1, 1]), float(np.logaddexp(1.2, 0.7)), abs_tol=1.0e-6)
    assert eff_lg[1, 0] <= -1.0e20
    assert math.isclose(float(eff_lg[2, 0]), 2.0 + math.log(2.0), abs_tol=1.0e-6)
    assert eff_lg[2, 1] <= -1.0e20

    # Verify exact softmax probability conservation: pi_after(win) == pi_before(twin0) + pi_before(twin1).
    for r, win_s in ((0, 0), (1, 1), (2, 0)):
        raw_p = np.exp(logits[r, :3].astype(np.float64))
        raw_p /= np.sum(raw_p)
        eff_p = np.exp(np.maximum(eff_lg[r, :3].astype(np.float64), -80.0))
        eff_p = np.where(eff_lg[r, :3] > -1.0e20, eff_p, 0.0)
        eff_p /= np.sum(eff_p)
        assert math.isclose(float(eff_p[win_s]), float(raw_p[0] + raw_p[1]), abs_tol=1.0e-6)
        assert math.isclose(float(eff_p[2]), float(raw_p[2]), abs_tol=1.0e-6)


def test_wave6a_four_slot_default_and_small_bucket_inline_h2d() -> None:
    """Verify 6-slot default (with safe clamp to 4), 2-worker H2D, and inline B<=512 dispatch."""
    seen_pool_kwargs: list[dict[str, Any]] = []

    class _MockPoolFactory:
        def BeliefSearchPool(self, tables_dir: str, **kw: Any) -> Any:
            seen_pool_kwargs.append({"tables_dir": tables_dir, **kw})
            return types.SimpleNamespace(num_slots=kw["num_slots"])

    sp6 = create_belief_search_pool(
        _MockPoolFactory(), "mahcu/assets", batch_size=6144, num_threads=16, wire_version=6
    )
    assert sp6.num_slots == 6
    assert seen_pool_kwargs[0]["num_slots"] == 6

    import threading

    big_started = threading.Event()
    release_big = threading.Event()
    small_thread_ids: list[int] = []
    big_thread_ids: list[int] = []
    main_tid = threading.get_ident()

    def _big_jit(inf_p: Any, flat_u32: np.ndarray) -> np.ndarray:
        del inf_p
        big_thread_ids.append(threading.get_ident())
        big_started.set()
        assert release_big.wait(timeout=5.0)
        return np.zeros((int(flat_u32.size) // 2,), dtype=np.int32)

    def _small_jit(inf_p: Any, flat_u32: np.ndarray) -> np.ndarray:
        del inf_p
        small_thread_ids.append(threading.get_ident())
        return np.ones((int(flat_u32.size) // 2,), dtype=np.int32)

    fake_jnp = types.ModuleType("jax.numpy")
    fake_jnp.bfloat16 = np.uint16  # type: ignore[attr-defined]
    fake_jax = types.ModuleType("jax")
    fake_jax.numpy = fake_jnp  # type: ignore[attr-defined]
    fake_jax.device_put = lambda x, sh: x  # type: ignore[attr-defined]

    cfg = V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st")
    with patch.dict(sys.modules, {"jax": fake_jax, "jax.numpy": fake_jnp}):
        eng = V8SearchEngine(
            cfg=cfg,
            mext=None,
            eval_pool=None,
            sp=types.SimpleNamespace(num_slots=4),
            root_actor_fn=lambda *a: {},
            portfolio_infer_params=("p0",),
            portfolio_rollout_jits=({256: _small_jit, 512: _small_jit, 6144: _big_jit},),
            pub_splits={256: (256, 512), 512: (512, 1024), 6144: (6144, 12288)},
            rollout_buckets=(256, 512, 6144),
            wave_cap=6144,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding="fake_tpu_sharding",
            b2_logit_bias=-math.log(4.0),
            is_cpu=False,
        )
        try:
            assert eng.num_slots == 4
            assert eng._h2d_exec is not None
            assert eng._h2d_exec._max_workers == 2

            # Saturate BOTH H2D workers with blocked B=6144 jobs; B=256 and B=512 MUST complete
            # immediately inline on the calling thread without waiting behind B=6144!
            fut_big1 = eng._submit_flat(np.zeros((12288,), dtype=np.uint32), 6144, 0)
            fut_big2 = eng._submit_flat(np.zeros((12288,), dtype=np.uint32), 6144, 0)
            assert isinstance(fut_big1, Future) and isinstance(fut_big2, Future)
            assert big_started.wait(timeout=5.0)

            res_256 = eng._submit_flat(np.zeros((512,), dtype=np.uint32), 256, 0)
            res_512 = eng._submit_flat(np.zeros((1024,), dtype=np.uint32), 512, 0)
            assert not isinstance(res_256, Future) and not isinstance(res_512, Future)
            assert int(np.sum(res_256)) == 256 and int(np.sum(res_512)) == 512
            assert small_thread_ids == [main_tid, main_tid]

            release_big.set()
            assert int(fut_big1.result(timeout=5.0).size) == 6144
            assert int(fut_big2.result(timeout=5.0).size) == 6144
            assert all(tid != main_tid for tid in big_thread_ids)
        finally:
            release_big.set()
            eng.close()


def test_wave5a_randomly_shifted_van_der_corput_prefix_stratification() -> None:
    """Verify Randomly Shifted Van der Corput covers BOTH even & odd strata on K, K/2, K/4."""
    np.testing.assert_allclose(
        _van_der_corput_phi2_np(8), [0.0, 0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875], atol=1e-15
    )
    np.testing.assert_allclose(_van_der_corput_phi2_np(1), [0.0], atol=1e-15)
    np.testing.assert_allclose(
        _van_der_corput_phi2_np(6), [0.0, 0.5, 0.25, 0.75, 0.125, 0.625], atol=1e-15
    )

    # 64 uniform worlds labeled 0..63 (each represents interval [j/64, (j+1)/64) in [0, 1)).
    # Under legacy u0 ~ [0, 1/64) + bit-reversal, odd worlds (1, 3, 5, ..., 63) had ZERO
    # probability in the K/2=32 prefix and 3/4 of worlds had ZERO probability in K/4=16!
    k_out = 64
    worlds = np.zeros((1, k_out, 4, 37), dtype=np.uint8)
    for j in range(k_out):
        worlds[0, j, 0, 0] = j
    wv = np.ones((1, k_out), dtype=np.uint8)
    scores = np.zeros((1, k_out), dtype=np.float64)
    sort_keys = np.arange(k_out, dtype=np.float64)[None, :]

    n_trials = 2000
    counts_full = np.zeros((k_out,), dtype=np.float64)
    counts_half = np.zeros((k_out,), dtype=np.float64)
    counts_qtr = np.zeros((k_out,), dtype=np.float64)

    for s_i in range(n_trials):
        w_res, _, _ = infonce_systematic_resample_np(
            worlds, wv, scores, k_out, temp=1.0, seed=70000 + s_i * 4099, sort_keys=sort_keys
        )
        ids = w_res[0, :, 0, 0].astype(np.int32)
        # Exact 1-point-per-stratum check on EVERY single trial for K=64, K/2=32, K/4=16!
        assert np.unique(ids).size == 64
        assert np.unique(ids[:32] // 2).size == 32
        assert np.unique(ids[:16] // 4).size == 16

        counts_full += np.bincount(ids, minlength=k_out)
        counts_half += np.bincount(ids[:32], minlength=k_out)
        counts_qtr += np.bincount(ids[:16], minlength=k_out)

    # Marginal probability across BOTH even and odd subintervals must equal 1/64 for K, K/2, K/4!
    p_full = counts_full / float(n_trials * 64)
    p_half = counts_half / float(n_trials * 32)
    p_qtr = counts_qtr / float(n_trials * 16)
    np.testing.assert_allclose(p_full, 1.0 / 64.0, atol=1.0e-12)
    assert float(np.min(p_half[1::2])) > 0.011 and float(np.max(np.abs(p_half - 1.0 / 64.0))) < 4e-3
    assert float(np.min(p_qtr[1::2])) > 0.010 and float(np.max(np.abs(p_qtr - 1.0 / 64.0))) < 5e-3

    # Non-power-of-2 K (K=6 and K=48): exact unbiasedness E[count_i] = K * p_i!
    rng = np.random.default_rng(202609)
    for k_np2 in (6, 48):
        k_p = 64
        sc_np2 = rng.normal(0.0, 0.7, size=(1, k_p))
        ex = np.exp(sc_np2[0] - np.max(sc_np2[0]))
        p_true = ex / np.sum(ex)
        cnt_np2 = np.zeros((k_p,), dtype=np.float64)
        for s_i in range(n_trials):
            wr, _, _ = infonce_systematic_resample_np(
                worlds, wv, sc_np2, k_np2, temp=1.0, seed=90000 + s_i * 65537, sort_keys=sort_keys
            )
            cnt_np2 += np.bincount(wr[0, :, 0, 0].astype(np.int32), minlength=k_p)
        emp = cnt_np2 / float(n_trials * k_np2)
        assert float(np.max(np.abs(emp - p_true))) < 6.0e-3


def test_wave6b_threat_aware_gate() -> None:
    """Verify --threat-margin-thr widens threat turns (Riichi/2-meld/S4-West/Call) & skips calm."""
    bf1 = _f32_to_bf16_u16(1.0)
    bf05 = _f32_to_bf16_u16(0.5)
    bf025 = _f32_to_bf16_u16(0.25)

    # 8 roots all with logit margin = 3.0 (between margin_thr=2.0 and threat_margin_thr=4.5):
    # 0: Calm East-1 discard, 0 opp Riichi, 1 opp meld (0.25 < 0.5) -> MUST NOT trigger!
    # 1: Opp 1 in Riichi (Seat[36] col 94 = 1.0) -> MUST trigger!
    # 2: Opp 2 has 2 melds (Seat[37] col 93 = 0.5) -> MUST trigger!
    # 3: Opp 0 has 2 open melds (Seat[35] col 33 = 0.5) -> MUST trigger!
    # 4: South-4 Oorasu (Match[38] col 9 = 1.0) -> MUST trigger!
    # 5: West overtime (Match[38] col 10 = 1.0) -> MUST trigger!
    # 6: Hero has legal Riichi (desc_bk kind = KIND_RIICHI_DISCARD) -> MUST trigger!
    # 7: Hero has legal Call (desc_bk kind = KIND_PON) -> MUST trigger!
    b_sz = 8
    tok = np.zeros((b_sz, 39, 128), dtype=np.uint16)
    desc = np.full((b_sz, 32, 16), -1, dtype=np.int8)
    lc = np.full((b_sz,), 2, dtype=np.int32)
    logits = np.full((b_sz, 32), -9.0, dtype=np.float32)
    logits[:, 0] = 4.0
    logits[:, 1] = 1.0  # margin = 3.0; p_1 = exp(-3)/(1+exp(-3)) = 0.0474 >= min_prior=0.01

    for r in range(b_sz):
        desc[r, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
            KIND_DISCARD,
            1,
            0,
        ]
        desc[r, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
            KIND_DISCARD,
            2,
            0,
        ]

    tok[0, TOK_OPP_SEAT_SLICE.start, TOK_SEAT_COL_MELD_COUNT] = bf025  # only 1 meld (calm)
    tok[1, TOK_OPP_SEAT_SLICE.start + 1, TOK_SEAT_COL_RIICHI] = bf1
    tok[2, TOK_OPP_SEAT_SLICE.start + 2, TOK_SEAT_COL_MELD_COUNT] = bf05
    tok[3, TOK_OPP_SEAT_SLICE.start, TOK_SEAT_COL_OPEN_MELD_COUNT] = bf05
    tok[4, TOK_MATCH_ROW, TOK_MATCH_COL_IS_OORASU] = bf1
    tok[5, TOK_MATCH_ROW, TOK_MATCH_COL_IS_OVERTIME] = bf1
    desc[6, 1, DESC_COL_KIND] = KIND_RIICHI_DISCARD
    desc[7, 0, DESC_COL_KIND] = 0
    desc[7, 1, DESC_COL_KIND] = KIND_PON

    is_t, o_rii, o_m2, _, _ = detect_threat_turns_np(tok, desc, lc)
    assert is_t.tolist() == [False, True, True, True, True, True, True, True]
    assert o_rii[1].tolist() == [False, True, False]
    assert o_m2[0].tolist() == [False, False, False]
    assert o_m2[2].tolist() == [False, False, True]
    assert o_m2[3].tolist() == [True, False, False]

    # Also verify KIND_CHI, KIND_DAIMINKAN, KIND_ANKAN, KIND_KAKAN & col 107 South-4+ trigger.
    for extra_k in (KIND_CHI, KIND_DAIMINKAN, KIND_ANKAN, KIND_KAKAN):
        d_k = desc[:1].copy()
        d_k[0, 1, DESC_COL_KIND] = extra_k
        assert detect_threat_turns_np(np.zeros((1, 39, 128), dtype=np.uint16), d_k, lc[:1])[0][0]
    t_s4 = np.zeros((1, 39, 128), dtype=np.uint16)
    t_s4[0, TOK_MATCH_ROW, TOK_MATCH_COL_IS_SOUTH4_PLUS] = bf1
    assert detect_threat_turns_np(t_s4, desc[:1], lc[:1])[0][0]

    eff_lg, _, has_ct, eff_cnt = apply_root_agari_and_twin_gate_np(logits, desc, lc, tok)

    # Default threat_margin_thr=-1.0: margin 3.0 >= margin_thr=2.0 -> ZERO roots searched!
    slots_off, _, _, _ = select_hard_turn_shortlists_np(
        eff_lg, desc, lc, tok, has_ct, eff_cnt, margin_thr=2.0, shortlist_m=4, min_prior=0.01
    )
    assert slots_off == []

    # Active threat_margin_thr=4.5: roots 1..7 trigger search, calm root 0 stays untouched!
    slots_on, _, _, _ = select_hard_turn_shortlists_np(
        eff_lg,
        desc,
        lc,
        tok,
        has_ct,
        eff_cnt,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        threat_margin_thr=4.5,
    )
    assert slots_on == [1, 2, 3, 4, 5, 6, 7]

    # Calm turn with narrow margin < 2.0 STILL triggers normally.
    logits_narrow = logits[:1].copy()
    logits_narrow[0, 1] = 2.5  # margin = 1.5 < 2.0
    eff_n, _, ct_n, cnt_n = apply_root_agari_and_twin_gate_np(
        logits_narrow, desc[:1], lc[:1], tok[:1]
    )
    slots_n, _, _, _ = select_hard_turn_shortlists_np(
        eff_n,
        desc[:1],
        lc[:1],
        tok[:1],
        ct_n,
        cnt_n,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        threat_margin_thr=4.5,
    )
    assert slots_n == [0]


def test_wave6b_inject_safe_shortlist() -> None:
    """Verify guaranteed genbutsu injection (bypassing min_prior & mass_target) and no-op cases."""
    bf1 = _f32_to_bf16_u16(1.0)
    bf05 = _f32_to_bf16_u16(0.5)

    # Case 1: Opp 0 in Riichi. Top-4 moves (slots 0..3, faces 1..4) are non-genbutsu pushes.
    # Slot 4 (face 27) and Slot 5 (face 28) are BOTH genbutsu to Opp 0 (tile col 28 = 1.0),
    # with p_4 ~ 0.001 < min_prior=0.01 and p_5 ~ 0.0002 < p_4.
    # -> Must inject slot 4 (highest-prior legal genbutsu), replacing slot 3 (shortlist_m - 1),
    #    keeping slot 0 intact!
    tok = np.zeros((1, 39, 128), dtype=np.uint16)
    tok[0, TOK_OPP_SEAT_SLICE.start, TOK_SEAT_COL_RIICHI] = bf1
    tok[0, 27, 28] = bf1  # face 27 genbutsu vs opp 0 (col 28)
    tok[0, 28, 96] = bf1  # face 28 passed-this-cycle genbutsu vs opp 0 (col 96)

    desc = np.full((1, 32, 16), -1, dtype=np.int8)
    faces = (1, 2, 3, 4, 27, 28)
    for s, f in enumerate(faces):
        desc[0, s, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
            KIND_DISCARD,
            f,
            0,
        ]
    lc = np.array([6], dtype=np.int32)
    # p = [0.40, 0.25, 0.20, 0.1488, 0.001, 0.0002]
    probs = np.array([0.40, 0.25, 0.20, 0.1488, 0.001, 0.0002], dtype=np.float64)
    logits = np.full((1, 32), -9.0, dtype=np.float32)
    logits[0, :6] = np.log(probs).astype(np.float32)

    eff_lg, _, has_ct, eff_cnt = apply_root_agari_and_twin_gate_np(logits, desc, lc, tok)

    # Disabled -> top-4 pushes only [0, 1, 2, 3].
    hs_off, hc_off, _, inj_off = select_hard_turn_shortlists_np(
        eff_lg, desc, lc, tok, has_ct, eff_cnt, margin_thr=2.0, shortlist_m=4, min_prior=0.01
    )
    assert hs_off == [0] and hc_off[0].tolist() == [0, 1, 2, 3] and inj_off == 0

    # Enabled -> injects slot 4 replacing slot 3 -> [0, 1, 2, 4]!
    hs_on, hc_on, hl_on, inj_on = select_hard_turn_shortlists_np(
        eff_lg,
        desc,
        lc,
        tok,
        has_ct,
        eff_cnt,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        inject_safe_shortlist=True,
    )
    assert hs_on == [0] and hc_on[0].tolist() == [0, 1, 2, 4] and inj_on == 1
    assert math.isclose(float(hl_on[0][3]), math.log(0.001), abs_tol=1.0e-4)

    # Case 2: No-op when a genbutsu discard (slot 2, face 3) is ALREADY in the shortlist!
    tok_cov = tok.copy()
    tok_cov[0, 3, 28] = bf1
    _, hc_cov, _, inj_cov = select_hard_turn_shortlists_np(
        eff_lg,
        desc,
        lc,
        tok_cov,
        has_ct,
        eff_cnt,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        inject_safe_shortlist=True,
    )
    assert hc_cov[0].tolist() == [0, 1, 2, 3] and inj_cov == 0

    # Case 3: No-op when NO opp threat exists (even on South-4 without opp Riichi/2-meld).
    tok_calm = np.zeros((1, 39, 128), dtype=np.uint16)
    tok_calm[0, 27, 28] = bf1
    tok_calm[0, TOK_MATCH_ROW, TOK_MATCH_COL_IS_OORASU] = bf1
    _, hc_calm, _, inj_calm = select_hard_turn_shortlists_np(
        eff_lg,
        desc,
        lc,
        tok_calm,
        has_ct,
        eff_cnt,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        inject_safe_shortlist=True,
    )
    assert hc_calm[0].tolist() == [0, 1, 2, 3] and inj_calm == 0

    # Case 4: Bypass mass_target=0.98 early-exit on opp threat + append when len < shortlist_m!
    # Top-2 cover 0.982 > 0.98, slot 2 has p=0.017 >= min_prior=0.01 (would be dropped by 0.98),
    # slot 3 is genbutsu with p=0.001 < min_prior -> must keep [0, 1, 2, 3]!
    p4 = np.array([0.80, 0.182, 0.017, 0.001], dtype=np.float64)
    lg4 = np.full((1, 32), -9.0, dtype=np.float32)
    lg4[0, :4] = np.log(p4).astype(np.float32)
    desc4 = np.full((1, 32, 16), -1, dtype=np.int8)
    for s, f in enumerate((1, 2, 3, 27)):
        desc4[0, s, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
            KIND_DISCARD,
            f,
            0,
        ]
    lc4 = np.array([4], dtype=np.int32)
    eff4, _, ct4, cnt4 = apply_root_agari_and_twin_gate_np(lg4, desc4, lc4, tok)
    _, hc4_off, _, _ = select_hard_turn_shortlists_np(
        eff4, desc4, lc4, tok, ct4, cnt4, margin_thr=2.0, shortlist_m=4, min_prior=0.01
    )
    assert hc4_off[0].tolist() == [0, 1]  # mass_target=0.98 stopped at 2!
    _, hc4_on, _, inj4 = select_hard_turn_shortlists_np(
        eff4,
        desc4,
        lc4,
        tok,
        ct4,
        cnt4,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        inject_safe_shortlist=True,
    )
    assert hc4_on[0].tolist() == [0, 1, 2, 3] and inj4 == 1

    # Case 5: Sharp prior where only slot 0 has p >= min_prior (len=1) + threat_margin_thr=99.0:
    # injecting genbutsu slot 1 appends -> len=2, unlocking search without touching slot 0!
    p2 = np.array([0.995, 0.005], dtype=np.float64)
    lg2 = np.full((1, 32), -9.0, dtype=np.float32)
    lg2[0, :2] = np.log(p2).astype(np.float32)
    desc2 = np.full((1, 32, 16), -1, dtype=np.int8)
    desc2[0, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 1, 0]
    desc2[0, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
        KIND_DISCARD,
        27,
        0,
    ]
    lc2 = np.array([2], dtype=np.int32)
    eff2, _, ct2, cnt2 = apply_root_agari_and_twin_gate_np(lg2, desc2, lc2, tok)
    hs2, hc2, _, inj2 = select_hard_turn_shortlists_np(
        eff2,
        desc2,
        lc2,
        tok,
        ct2,
        cnt2,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        threat_margin_thr=99.0,
        inject_safe_shortlist=True,
    )
    assert hs2 == [0] and hc2[0].tolist() == [0, 1] and inj2 == 1

    # Case 6: Multi-threat priority (Opp 0 has 2 melds, Opp 1 in Riichi).
    # Face 27 safe vs Opp 0 only (higher prior); face 28 safe vs Opp 1 only (lower prior);
    # face 29 safe vs BOTH (lowest prior) -> universal genbutsu (face 29) wins first;
    # without face 29, Riichi opp 1 (face 28) takes priority over 2-meld opp 0 (face 27)!
    genb_multi = np.zeros((3, 34), dtype=np.uint8)
    genb_multi[0, 27] = 1
    genb_multi[1, 28] = 1
    genb_multi[0, 29] = 1
    genb_multi[1, 29] = 1
    desc_m = np.full((32, 16), -1, dtype=np.int8)
    for s, f in enumerate((1, 2, 27, 28, 29)):
        desc_m[s, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
            KIND_DISCARD,
            f,
            0,
        ]
    lg_m = np.full((32,), -9.0, dtype=np.float32)
    lg_m[:5] = np.array([2.0, 1.5, -4.0, -5.0, -6.0], dtype=np.float32)
    sl_init = np.array([0, 1], dtype=np.int32)
    lp_init = np.array([-0.5, -1.0], dtype=np.float64)
    sl_u, _, inj_u = inject_safe_shortlist_cand_np(
        sl_init,
        lp_init,
        lg_m,
        desc_m,
        5,
        4,
        genb_multi,
        opp_riichi_3=np.array([False, True, False]),
        opp_meld2_3=np.array([True, False, False]),
    )
    assert inj_u and sl_u.tolist() == [0, 1, 4]  # universal genbutsu face 29!

    # Remove face 29 -> Riichi opp 1 (slot 3, face 28) beats 2-meld opp 0 (slot 2, face 27)!
    sl_r, _, inj_r = inject_safe_shortlist_cand_np(
        sl_init,
        lp_init,
        lg_m,
        desc_m,
        4,
        4,
        genb_multi,
        opp_riichi_3=np.array([False, True, False]),
        opp_meld2_3=np.array([True, False, False]),
        opp_dealer_3=np.array([True, False, False]),
        opp_meld_cnt_3=np.array([bf05, 0.0, 0.0], dtype=np.float32),
    )
    assert inj_r and sl_r.tolist() == [0, 1, 3]

    # Case 7: KIND_RIICHI_DISCARD of genbutsu tile does NOT block injecting dama KIND_DISCARD!
    desc_rd = np.full((32, 16), -1, dtype=np.int8)
    desc_rd[0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_RIICHI_DISCARD, 28]
    desc_rd[1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 28]
    lg_rd = np.full((32,), -9.0, dtype=np.float32)
    lg_rd[:2] = [3.0, -4.0]
    sl_rd, _, inj_rd = inject_safe_shortlist_cand_np(
        np.array([0], dtype=np.int32),
        np.array([0.0], dtype=np.float64),
        lg_rd,
        desc_rd,
        2,
        4,
        genb_multi,
        opp_riichi_3=np.array([False, True, False]),
        opp_meld2_3=np.array([False, False, False]),
    )
    assert inj_rd and sl_rd.tolist() == [0, 1]


def test_wave6b_ataraxos_prior_kl_floor() -> None:
    """Verify prior_kl_floor=-3.0 bounds rare safe-fold KL without disturbing top-2 moves."""
    tau = 0.025
    # Direct helper check: p = [0.85, 0.149, 0.001].
    # Top-2 relative log-prior is ln(0.149/0.85) = -1.7413 > -3.0 (untouched!).
    # Safe fold p=0.001 has ln(0.001/0.85) = -6.7452 -> floored at -3.0!
    probs = np.array([0.85, 0.149, 0.001], dtype=np.float64)
    log_pi = np.log(probs)
    lp_fl = apply_prior_kl_floor_np(log_pi, -3.0)
    assert math.isclose(float(lp_fl[0]), 0.0, abs_tol=1.0e-12)
    assert math.isclose(float(lp_fl[1]), float(log_pi[1] - log_pi[0]), abs_tol=1.0e-12)
    assert math.isclose(float(lp_fl[2]), -3.0, abs_tol=1.0e-12)
    np.testing.assert_array_equal(apply_prior_kl_floor_np(log_pi, 0.0), log_pi)

    # 2-cand test matching exact KL penalty numbers: p = [0.999, 0.001], Q_CRN advantage = +0.10.
    # Unfloored penalty = 0.025 * ln(999) = 0.17267 > 0.10 -> blueprint push wins!
    # Floored (-3.0) penalty = 0.025 * 3.0 = 0.075 < 0.10 -> safe fold wins!
    lp2 = np.log(np.array([0.999, 0.001], dtype=np.float64))
    q2 = np.array([[0.0, 0.0, 0.0, 0.0], [0.10, 0.10, 0.10, 0.10]], dtype=np.float64)
    w2 = np.ones((4,), dtype=np.float64)
    dec_off = select_v8_search_action(lp2, q2, w2, tau=tau, prior_kl_floor=0.0)
    dec_on = select_v8_search_action(lp2, q2, w2, tau=tau, prior_kl_floor=-3.0)
    assert dec_off.best_m == 0
    assert dec_on.best_m == 1
    assert math.isclose(float(dec_on.scores[1] - dec_on.scores[0]), 0.10 - 0.075, abs_tol=1.0e-12)

    # Top-2 moves within 3.0 nats keep IDENTICAL relative score gap with prior_kl_floor=-3.0!
    q3 = np.array(
        [
            [0.00, 0.00, 0.00, 0.00],
            [0.04, 0.04, 0.04, 0.04],  # delta_Q=0.04 < tau*1.7413=0.0435 -> slot 0 still beats 1
            [0.10, 0.10, 0.10, 0.10],  # delta_Q=0.10 > tau*3.0=0.075 -> wins ONLY when floored!
        ],
        dtype=np.float64,
    )
    d3_off = select_v8_search_action(log_pi, q3, w2, tau=tau, prior_kl_floor=0.0)
    d3_on = select_v8_search_action(log_pi, q3, w2, tau=tau, prior_kl_floor=-3.0)
    assert d3_off.best_m == 0
    assert d3_on.best_m == 2
    assert math.isclose(
        float(d3_on.scores[1] - d3_on.scores[0]),
        float(d3_off.scores[1] - d3_off.scores[0]),
        abs_tol=1.0e-12,
    )

    # SeqHalving coherence when prior slot 0 is eliminated in Stage 1: floor stays anchored to
    # root log_pi[0] across Stage 2 (not re-anchored to surv[0]!).
    lp4 = np.log(np.array([0.80, 0.19, 0.009, 0.001], dtype=np.float64))
    # Cand 0 crushed (-0.50); Cand 1 = 0.00 (rel -1.4375); Cand 3 = +0.05 (rel floored -3.0).
    # Root-anchored gap between cand 3 and cand 1 = 0.05 + 0.025 * (-3.0 - (-1.4375)) = +0.0109 > 0!
    # Re-anchoring to surv[0]=1 would wrongly penalize cand 3 by -0.075 -> -0.025 < 0!
    k_sh = 32
    q4 = np.zeros((4, k_sh), dtype=np.float64)
    q4[0, :] = -0.50
    q4[1, :] = 0.00
    q4[2, :] = -0.40
    q4[3, :] = 0.05
    dec_sh = select_v8_seq_halving(
        lp4,
        lambda c, ws, we: q4[c, ws:we],
        np.ones((k_sh,), dtype=np.float64),
        tau=tau,
        seq_halving=True,
        prior_kl_floor=-3.0,
    )
    assert dec_sh.best_m == 3

    # End-to-end V8SearchEngine combining ALL 3 Wave-6B flags (threat_margin_thr=4.5,
    # inject_safe_shortlist=True, prior_kl_floor=-3.0) on an opp-Riichi turn!
    bf1 = _f32_to_bf16_u16(1.0)
    tok = np.zeros((1, 39, 128), dtype=np.uint16)
    tok[0, TOK_OPP_SEAT_SLICE.start, TOK_SEAT_COL_RIICHI] = bf1
    tok[0, 27, 28] = bf1  # face 27 genbutsu vs opp 0
    desc = np.full((1, 32, 16), -1, dtype=np.int8)
    for s, f in enumerate((1, 2, 3, 4, 27)):
        desc[0, s, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
            KIND_DISCARD,
            f,
            0,
        ]
    lc = np.array([5], dtype=np.int32)
    # Margin = log(0.95) - log(0.03) = 3.455 (between 2.0 and 4.5); safe slot 4 has p = 0.001!
    p5 = np.array([0.95, 0.03, 0.015, 0.004, 0.001], dtype=np.float64)
    lg5 = np.full((1, 32), -9.0, dtype=np.float32)
    lg5[0, :5] = np.log(p5).astype(np.float32)

    class _W6BExtPool:
        def get_hero_state_bytes_and_actions(
            self, cohort: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            del cohort
            n = int(slots.size)
            return [b"W6B0" for _ in range(n)], np.tile(
                np.arange(32, dtype=np.int32)[None, :], (n, 1)
            )

    class _W6BMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, sp: Any, sb_list: list[bytes], *args: Any, K: int, **kw: Any
        ) -> dict[str, Any]:
            del sp, args, kw
            g = len(sb_list)
            return {
                "worlds_4x37": np.zeros((g, K, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    class _W6BSearchPool:
        def __init__(self) -> None:
            self.num_slots = 4
            self.slots: list[dict[str, Any]] = [{}, {}, {}, {}]

        def load_stage2_wave_ragged(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            del sb_w, pair_root_local, kw
            k_w = int(w_arr.shape[1])
            n_lanes = int(pair_cand_act_id.size) * k_w
            act_ids = np.repeat(pair_cand_act_id, k_w)
            # Safe fold (action 4) beats push (action 0) by +0.10 Q_CRN across all worlds!
            leaf_u = np.where(act_ids == 4, 0.10, 0.0).astype(np.float32)
            self.slots[sid] = {
                "active": np.zeros((n_lanes,), dtype=np.uint8),
                "latched": np.ones((n_lanes,), dtype=np.uint8),
                "leaf_util": leaf_u,
            }
            return 0

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    prep = {
        "n_hero": 1,
        "hero_tok_pad128_u16": tok,
        "hero_events_u32": np.zeros((1, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((1,), dtype=np.int32),
        "hero_desc_bk": desc,
        "hero_legal_counts": lc,
    }

    def _run_e2e(*, kl_floor: float) -> tuple[np.ndarray, dict[str, Any], V8SearchConfig]:
        cfg = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=16,
            shortlist_m=4,
            tau=tau,
            margin_thr=2.0,
            threat_margin_thr=4.5,
            inject_safe_shortlist=True,
            prior_kl_floor=kl_floor,
        )
        cfg.validate()
        eng = V8SearchEngine(
            cfg=cfg,
            mext=_W6BMext(),
            eval_pool=_W6BExtPool(),
            sp=_W6BSearchPool(),
            root_actor_fn=lambda *a: {"action_logits": lg5},
            portfolio_infer_params=("p0",),
            portfolio_rollout_jits=({},),
            pub_splits={},
            rollout_buckets=(128,),
            wave_cap=128,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=-math.log(4.0),
            is_cpu=True,
        )
        return eng.select_cohort_actions(0, prep), eng.telemetry.to_dict(), cfg

    out_veto, td_veto, _ = _run_e2e(kl_floor=0.0)
    out_win, td_win, cfg_win = _run_e2e(kl_floor=-3.0)
    assert out_veto.tolist() == [0] and td_veto["safe_shortlist_injections"] == 1
    assert out_win.tolist() == [4] and td_win["safe_shortlist_injections"] == 1
    assert td_win["search_overrides"] == 1

    summ = build_v8_summary_dict(
        {"arena_pl_raw": 0.1},
        td_win,
        cfg_win,
        vgrp_path=Path("vgrp.bin"),
        portfolio_paths=("a.st",),
        infonce_use_physics=False,
        b2_bias=-math.log(4.0),
    )
    assert math.isclose(summ["search_threat_margin_thr"], 4.5)
    assert summ["search_inject_safe_shortlist"] is True
    assert math.isclose(summ["search_prior_kl_floor"], -3.0)
    assert summ["search_constructive_tenpai"] is False

    # Verify constructive_tenpai kwarg forwarding: omitted when False, forwarded when True.
    seen_sw_kw: list[dict[str, Any]] = []

    class _MockMextCT:
        def sample_conserved_worlds_b1_b2_batch(
            self, sp: Any, sb_list: list[bytes], *args: Any, **kw: Any
        ) -> dict[str, Any]:
            del sp, args
            seen_sw_kw.append(dict(kw))
            g, k_i = len(sb_list), int(kw["K"])
            return {
                "worlds_4x37": np.zeros((g, k_i, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g, k_i), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, k_i), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    for flag in (False, True):
        cfg_ct = V8SearchConfig(
            cand_ckpt="a.st", opp_ckpt="b.st", k_worlds=8, constructive_tenpai=flag
        )
        cfg_ct.validate()
        sample_hard_worlds(
            cfg=cfg_ct,
            mext=_MockMextCT(),
            sp=None,
            telemetry=V8SearchTelemetry(),
            b2_logit_bias=-math.log(4.0),
            infonce_score_fn=None,
            infonce_params=None,
            infonce_use_physics=False,
            sharding=None,
            sb_list=[b"CT0"],
            tok_h=np.zeros((1, 39, 128), dtype=np.uint16),
            b1_h=None,
            b2_h=None,
            enc_h=None,
            seed_u64=7,
        )
    assert "constructive_tenpai" not in seen_sw_kw[0]
    assert seen_sw_kw[1].get("constructive_tenpai") is True
    summ_ct = build_v8_summary_dict(
        {"arena_pl_raw": 0.1},
        td_win,
        V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", constructive_tenpai=True),
        vgrp_path=Path("vgrp.bin"),
        portfolio_paths=("a.st",),
        infonce_use_physics=False,
        b2_bias=-math.log(4.0),
    )
    assert summ_ct["search_constructive_tenpai"] is True


def test_wave9_direct_desc_u32_parity_qb4_and_zero_i8_stablehlo() -> None:
    """Verify bit-exact `desc_u32` parity (`edit_scorer` + `per_tile`), P2-5 qb4 routing, and zero-`i8` TPU StableHLO."""
    import importlib.util
    import os
    import re

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

    tpu_pkg = str(Path(_REPO_ROOT) / "hydra3_tpu")
    if tpu_pkg not in sys.path:
        sys.path.insert(0, tpu_pkg)
    if importlib.util.find_spec("safetensors") is None and "safetensors" not in sys.modules:
        st_mod = types.ModuleType("safetensors")
        st_mod.safe_open = None  # type: ignore[attr-defined]
        st_np = types.ModuleType("safetensors.numpy")
        st_np.load_file = None  # type: ignore[attr-defined]
        st_np.save_file = None  # type: ignore[attr-defined]
        st_mod.numpy = st_np  # type: ignore[attr-defined]
        sys.modules["safetensors"] = st_mod
        sys.modules["safetensors.numpy"] = st_np

    import jax
    import jax.numpy as jnp
    from hydra3_tpu.config import CAND_FEAT_COLS_V73, TOK_EXT_COLS_V73, V72ModelConfig
    from hydra3_tpu.eval_tpu import pack_eval_infer_params
    from hydra3_tpu.kernels.dispatch import make_kernel_ops
    from hydra3_tpu.kernels.edit_scorer_vmem import (
        _pack_desc_all_k_auto,
        _pack_desc_all_k_sb_auto,
        edit_scorer_all_k_vmem,
    )
    from hydra3_tpu.model import desc_bk_to_readout_idx, forward_model
    from hydra3_tpu.safetensors_io import init_model_params
    from jax import export

    rng = np.random.default_rng(9001)
    B = 4
    desc_i8 = np.full((B, 32, 16), -1, dtype=np.int8)
    # Rich Mahjong action rows: black/red discards, Ankan (primary_face==-1), Kakan (kind==8, red),
    # red-5 tsumogiri/riichi-tsumogiri, Chi-M with red-5, Pon red, Tsumo, Pass, and -1 illegal slots.
    desc_i8[:, 0, :] = np.array([7, 1, 4, 7, 0, 0, 0, 7, -1, -1, -1, 0, 0, 0, 0, 0], dtype=np.int8)
    desc_i8[:, 1, :] = np.array(
        [35, 1, 4, 13, 1, 0, 0, 13, -1, -1, -1, 1, 0, 0, 0, 0], dtype=np.int8
    )
    desc_i8[:, 2, :] = np.array(
        [59, 7, 4, -1, 0, 0, 0, 22, 22, 22, 22, 1, 0, 0, 0, 0], dtype=np.int8
    )
    desc_i8[:, 3, :] = np.array([41, 8, 4, 4, 1, 0, 0, 4, -1, -1, -1, 1, 0, 0, 0, 0], dtype=np.int8)
    desc_i8[:, 4, :] = np.array([71, 2, 4, 4, 1, 1, 0, 4, -1, -1, -1, 1, 0, 0, 0, 0], dtype=np.int8)
    desc_i8[:, 5, :] = np.array(
        [124, 3, 4, 22, 1, 1, 1, 22, -1, -1, -1, 1, 0, 0, 0, 0], dtype=np.int8
    )
    desc_i8[:, 6, :] = np.array(
        [80, 4, 3, 12, 0, 0, 0, 11, 13, -1, -1, 0, 1, 0, 0, 1], dtype=np.int8
    )
    desc_i8[:, 7, :] = np.array([76, 5, 1, 4, 0, 0, 0, 4, 4, -1, -1, 1, 0, 0, 0, 1], dtype=np.int8)
    desc_i8[:, 8, :] = np.array(
        [73, 10, 4, 31, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0], dtype=np.int8
    )
    desc_i8[:, 9, :] = np.array(
        [84, 0, 4, -1, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0], dtype=np.int8
    )
    # Random full-range signed int8 values in slot 10 to prove exact sign-extension for all [-128, 127].
    desc_i8[:, 10, :] = rng.integers(-128, 128, size=(B, 16), dtype=np.int8)
    desc_u32 = np.ascontiguousarray(desc_i8).view(np.uint32).reshape(B, 32, 4)

    for k_tile in (16, 20):
        idx_i8 = np.asarray(desc_bk_to_readout_idx(jnp.asarray(desc_i8), k_tile))
        idx_u32 = np.asarray(desc_bk_to_readout_idx(jnp.asarray(desc_u32), k_tile))
        np.testing.assert_array_equal(idx_i8, idx_u32)

    valid_bk = jnp.asarray(np.arange(32)[None, :] < np.array([10, 8, 6, 10])[:, None])
    np.testing.assert_array_equal(
        np.asarray(_pack_desc_all_k_auto(jnp.asarray(desc_i8), valid_bk, 1, n_sb=4)),
        np.asarray(_pack_desc_all_k_auto(jnp.asarray(desc_u32), valid_bk, 1, n_sb=4)),
    )
    np.testing.assert_array_equal(
        np.asarray(_pack_desc_all_k_sb_auto(jnp.asarray(desc_i8), valid_bk, 1, n_sub=1)),
        np.asarray(_pack_desc_all_k_sb_auto(jnp.asarray(desc_u32), valid_bk, 1, n_sub=1)),
    )

    tok = jnp.asarray(rng.standard_normal((B, 39, 128)).astype(np.float32), dtype=jnp.bfloat16)
    tok_ext = jnp.asarray(
        rng.standard_normal((B, 39, TOK_EXT_COLS_V73)).astype(np.float32), dtype=jnp.bfloat16
    )
    cf = jnp.asarray(
        rng.standard_normal((B, 32, CAND_FEAT_COLS_V73)).astype(np.float32), dtype=jnp.bfloat16
    )
    ev = jnp.zeros((B, 96), dtype=jnp.uint32)
    el = jnp.zeros((B,), dtype=jnp.int32)
    lc = jnp.array([10, 8, 6, 10], dtype=jnp.int32)

    for mode, cand_dir, k_tile in (
        ("edit_scorer", False, 20),
        ("edit_scorer", True, 20),
        ("per_tile", False, 20),
        ("per_tile", False, 16),
    ):
        cfg = V72ModelConfig(
            width=128,
            depth=2,
            heads=2,
            ff_dim=256,
            wire_version=7,
            enable_event_gru=False,
            enable_cand_direct=cand_dir,
            readout_mode=mode,
            readout_tile_slots=k_tile,
        )
        params = init_model_params(cfg, seed=13)
        o_i8 = forward_model(
            params,
            cfg,
            tok,
            tokens_ext_bf16=tok_ext,
            events_u32=ev,
            event_lens=el,
            desc_bk=jnp.asarray(desc_i8),
            cand_feat_bf16=cf,
            legal_counts=lc,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
        )
        o_u32 = forward_model(
            params,
            cfg,
            tok,
            tokens_ext_bf16=tok_ext,
            events_u32=ev,
            event_lens=el,
            desc_bk=None,
            desc_u32=jnp.asarray(desc_u32),
            cand_feat_bf16=cf,
            legal_counts=lc,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
        )
        assert o_i8.action_logits is not None and o_u32.action_logits is not None
        max_diff = float(
            np.max(np.abs(np.asarray(o_i8.action_logits) - np.asarray(o_u32.action_logits)))
        )
        assert max_diff == 0.0, f"mode={mode} cand_dir={cand_dir} k={k_tile} diff={max_diff}"

    def _strip_backend_cfg(mlir_text: str) -> str:
        return re.sub(
            r'backend_config = "(?:\\.|[^"\\])*"', 'backend_config = "<omitted>"', mlir_text
        )

    i8_re = re.compile(r"x[su]?i8\b|tensor<[^>]*\b[su]?i8>")

    # P2-5: 24-ch qb4 (`use_q_opp_rank4=True`) accepts both `desc_u32=` and `uint32 desc_bk=` with zero i8/bitcast.
    cfg_qb4 = V72ModelConfig(
        width=128,
        depth=2,
        heads=2,
        ff_dim=256,
        wire_version=7,
        is_priv_qcritic=True,
        enable_dist_q_rank4=True,
        enable_qboost_4seat=True,
    )
    params_qb4 = init_model_params(cfg_qb4, seed=5)
    p_av = jax.tree_util.tree_map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), params_qb4)
    enc_av = jax.ShapeDtypeStruct((6, 39, 128), jnp.bfloat16)
    enc_sb_av = jax.ShapeDtypeStruct((2, 128, 128), jnp.bfloat16)
    du_av = jax.ShapeDtypeStruct((6, 32, 4), jnp.uint32)
    lc_av = jax.ShapeDtypeStruct((6,), jnp.int32)
    cf_av = jax.ShapeDtypeStruct((6, 32, 16), jnp.bfloat16)
    for fn_qb4, args_qb4 in (
        (
            lambda p, e, d, l_c, c_f: edit_scorer_all_k_vmem(
                p,
                cfg_qb4,
                e,
                desc_u32=d,
                cand_feat_bf16=c_f,
                legal_counts=l_c,
                return_dense_bk=True,
                return_q_opp_rank4=True,
            ),
            (p_av, enc_av, du_av, lc_av, cf_av),
        ),
        (
            lambda p, e, d, l_c, c_f: edit_scorer_all_k_vmem(
                p,
                cfg_qb4,
                e,
                desc_bk=d,
                cand_feat_bf16=c_f,
                legal_counts=l_c,
                return_dense_bk=True,
                return_q_opp_rank4=True,
            ),
            (p_av, enc_av, du_av, lc_av, cf_av),
        ),
        (
            lambda p, esb, d, l_c, c_f: edit_scorer_all_k_vmem(
                p,
                cfg_qb4,
                None,
                desc_u32=d,
                cand_feat_bf16=c_f,
                legal_counts=l_c,
                return_dense_bk=True,
                return_q_opp_rank4=True,
                enc_sb=esb,
                orig_B=6,
            ),
            (p_av, enc_sb_av, du_av, lc_av, cf_av),
        ),
        (
            lambda p, esb, d, l_c, c_f: edit_scorer_all_k_vmem(
                p,
                cfg_qb4,
                None,
                desc_bk=d,
                cand_feat_bf16=c_f,
                legal_counts=l_c,
                return_dense_bk=True,
                return_q_opp_rank4=True,
                enc_sb=esb,
                orig_B=6,
            ),
            (p_av, enc_sb_av, du_av, lc_av, cf_av),
        ),
    ):
        mlir_qb4 = _strip_backend_cfg(
            export.export(jax.jit(fn_qb4), platforms=("tpu",))(*args_qb4).mlir_module()
        )
        assert not i8_re.search(mlir_qb4), "Unexpected i8 tensor type in P2-5 qb4 TPU StableHLO"
        assert "stablehlo.bitcast_convert" not in mlir_qb4

    # Offline TPU StableHLO verification of `build_rollout_bucket_jits` `_step`: ZERO i8 / bitcast on desc_u32!
    class _MockSlicesMext:
        def flat_part_slices(
            self, b: int, n_ev_pad: int, wire_version: int = 7
        ) -> dict[str, tuple[int, int]]:
            del n_ev_pad
            off = 0
            out: dict[str, tuple[int, int]] = {}

            def _add(k: str, n_u32: int) -> None:
                nonlocal off
                out[k] = (off, n_u32)
                off += n_u32

            _add("maj_tok_u16", (b * 39 * 128) // 2)
            if wire_version >= 7:
                _add("maj_tok_ext_u16", (b * 39 * TOK_EXT_COLS_V73) // 2)
                _add("maj_cand_feat_u16", (b * 32 * CAND_FEAT_COLS_V73) // 2)
            _add("maj_ev_u32", b * (96 if wire_version >= 7 else 72))
            _add("maj_desc_bk_i8", b * 128)
            _add("meta_i32", 2 * b)
            out["total_words"] = (0, off)
            return out

    for cfg_tpu in (
        V72ModelConfig(
            width=256,
            depth=6,
            heads=4,
            ff_dim=768,
            wire_version=7,
            enable_cand_direct=True,
            readout_mode="edit_scorer",
        ),
        V72ModelConfig(
            width=256,
            depth=6,
            heads=4,
            ff_dim=768,
            wire_version=7,
            readout_mode="per_tile",
            readout_tile_slots=20,
        ),
    ):
        p_tpu = init_model_params(cfg_tpu, seed=0)
        _, ops_tpu = make_kernel_ops(
            "tier2", interpret=False, directed_graph_bias=cfg_tpu.directed_graph_bias
        )
        sw_tpu = ops_tpu["rollout_mega_6l"].pack_weights(p_tpu, cfg_tpu)
        inf_tpu = pack_eval_infer_params(p_tpu, cfg_tpu, sw_tpu)
        jits_tpu, splits_tpu = build_rollout_bucket_jits(
            _MockSlicesMext(), cfg_tpu, ops_tpu, (128,), 7
        )
        _, tot_w = splits_tpu[128]
        flat_av = jax.ShapeDtypeStruct((tot_w,), jnp.uint32)
        inf_av = jax.tree_util.tree_map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), inf_tpu)
        mlir_step = _strip_backend_cfg(
            export.export(jits_tpu[128], platforms=("tpu",))(inf_av, flat_av).mlir_module()
        )
        assert not i8_re.search(mlir_step), (
            f"i8 leaked into TPU StableHLO for {cfg_tpu.readout_mode}"
        )
        bc_lines = [ln for ln in mlir_step.splitlines() if "stablehlo.bitcast_convert" in ln]
        for ln in bc_lines:
            assert "128x32x4" not in ln and "16384" not in ln and "i8" not in ln, (
                f"Unexpected desc_u32/i8 bitcast_convert in TPU StableHLO: {ln}"
            )


def test_wave14_b1_sinkhorn_gauge_invariance_and_edge_cases() -> None:
    """Verify exact Sinkhorn row+col shift invariance, marginal conservation, and dummy rows."""
    import os

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    tpu_pkg = str(Path(_REPO_ROOT) / "hydra3_tpu")
    if tpu_pkg not in sys.path:
        sys.path.insert(0, tpu_pkg)
    import jax.numpy as jnp

    rng = np.random.default_rng(14001)
    tok = np.zeros((3, 39, 128), dtype=np.float32)
    # Row 0: realistic mid-kyoku unseen counts, red5 states (own_red, pub_red, unseen), melds [0,1,2].
    unseen_r0 = np.full((34,), 2.0, dtype=np.float32)
    unseen_r0[0] = 0.0  # fully seen tile -> uniform 0.25
    unseen_r0[4] = 3.0  # 5m: own_red=1 -> blk=3, red=0
    unseen_r0[13] = 2.0  # 5p: pub_red=1 -> blk=2, red=0
    unseen_r0[22] = 3.0  # 5s: neither seen -> blk=2, red=1
    tok[0, :34, 5] = unseen_r0 * 0.25
    tok[0, 4, 1] = 1.0  # own_red 5m
    tok[0, 13, 6] = 1.0  # pub_red 5p
    tok[0, 35, 32] = 0.0  # opp 0: 0 melds -> 13 tiles
    tok[0, 36, 32] = 0.25  # opp 1: 1 meld -> 10 tiles
    tok[0, 37, 32] = 0.50  # opp 2: 2 melds -> 7 tiles
    # Row 1: synthetic test where sum(opp_sz) = 39 > tot_u = 16 -> scales opp_sz cleanly.
    tok[1, :4, 5] = 1.0  # 4 tiles * 4 = 16 unseen
    tok[1, 35:38, 32] = 0.0
    # Row 2: padded all-zero dummy row -> exact uniform 0.25, zero NaNs.

    logits = rng.normal(0.0, 1.5, size=(3, 4, 37)).astype(np.float32)
    a_z = rng.normal(0.0, 6.0, size=(3, 4, 1)).astype(np.float32)
    b_t = rng.normal(0.0, 6.0, size=(3, 1, 37)).astype(np.float32)
    tok_bf = jnp.asarray(tok, dtype=jnp.bfloat16)

    p_base = np.asarray(b1_sinkhorn_probs_from_logits(jnp.asarray(logits), tok_bf), np.float32)
    p_shift = np.asarray(
        b1_sinkhorn_probs_from_logits(jnp.asarray(logits + a_z + b_t), tok_bf), np.float32
    )
    assert bool(np.all(np.isfinite(p_base))) and bool(np.all(np.isfinite(p_shift)))
    assert float(np.max(np.abs(p_shift - p_base))) < 1.0e-5
    np.testing.assert_allclose(np.sum(p_base, axis=1), 1.0, atol=1.0e-5)
    assert float(np.min(p_base)) >= 0.0 and float(np.max(p_base)) <= 1.0 + 1.0e-6
    # Fully seen tile (face 0), seen red5s (34, 35), and padded row 2 return exact uniform 0.25.
    np.testing.assert_allclose(p_base[0, :, 0], 0.25, atol=1.0e-6)
    np.testing.assert_allclose(p_base[0, :, 34], 0.25, atol=1.0e-6)
    np.testing.assert_allclose(p_base[0, :, 35], 0.25, atol=1.0e-6)
    np.testing.assert_allclose(p_base[2], 0.25, atol=1.0e-6)
    # Verify exact row-sum conservation on Row 0 (opp_sz=[13, 10, 7], wall=tot_u - 30).
    col0 = np.concatenate([unseen_r0, np.array([0.0, 0.0, 1.0], dtype=np.float32)])
    col0[22] = 2.0
    exp_rows0 = np.array([13.0, 10.0, 7.0, float(np.sum(col0)) - 30.0], dtype=np.float32)
    np.testing.assert_allclose(p_base[0] @ col0, exp_rows0, atol=1.0e-4)


def test_wave14_safebayes_furiten_interp_tsumogiri_twin_fused_riichi_bonferroni_and_seams() -> None:
    """Verify 13A P1-1/2/3, 13D P2-5 Bonferroni m_init, and 13E P1-3/P2-7 seam fixes."""
    # 1) 13A P1-1: pre-t_R furiten preservation at e=0, e=0.35, e=1.0.
    post_pen = np.array([[0.0, 0.0, -1.0, 0.0]], dtype=np.float64)
    pre_pen = np.array([[-2.5, 0.0, -2.5, 0.0]], dtype=np.float64)
    ll_sb = np.array([[-0.5, -0.5, -0.5, -0.5]], dtype=np.float64)
    wv = np.ones((1, 4), dtype=np.uint8)
    hrm = np.array([1], dtype=np.uint8)
    lw0, _, e0, _ = safebayes_temper_weights_np(
        post_pen, ll_sb, wv, hrm, eta=0.0, ess_floor=0.25, pre_tR_pen=pre_pen
    )
    assert float(e0[0]) == 0.0
    np.testing.assert_allclose(lw0, post_pen + pre_pen, atol=1.0e-12)
    lw35, _, e35, _ = safebayes_temper_weights_np(
        post_pen, ll_sb, wv, hrm, eta=0.35, ess_floor=0.10, pre_tR_pen=pre_pen
    )
    assert math.isclose(float(e35[0]), 0.35, abs_tol=1.0e-12)
    np.testing.assert_allclose(lw35, post_pen + 0.65 * pre_pen + 0.35 * ll_sb, atol=1.0e-12)
    lw1, _, e1, _ = safebayes_temper_weights_np(
        post_pen, ll_sb, wv, hrm, eta=1.0, ess_floor=0.10, pre_tR_pen=pre_pen
    )
    assert math.isclose(float(e1[0]), 1.0, abs_tol=1.0e-12)
    np.testing.assert_allclose(lw1, post_pen + ll_sb, atol=1.0e-12)

    # Also verify ESS clamp to e_star=0 still preserves full pre_tR_pen!
    post_spike = np.array([[10.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    lw_clamp, _, e_clamp, _ = safebayes_temper_weights_np(
        post_spike, ll_sb, wv, hrm, eta=1.0, ess_floor=0.80, pre_tR_pen=pre_pen
    )
    assert float(e_clamp[0]) == 0.0
    np.testing.assert_allclose(lw_clamp, post_spike + pre_pen, atol=1.0e-12)

    # Verify sample_hard_worlds wires pre_tR_pen = ll - post_pen at eta=0.35!
    class _InterpMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb_list: list[bytes], *_a: Any, K: int, **_kw: Any
        ) -> dict[str, Any]:
            g = len(sb_list)
            ll_m = np.zeros((g, K), dtype=np.float32)
            ll_m[0, 0] = -2.5  # Pre-t_R furiten on world 0 only
            return {
                "worlds_4x37": np.zeros((g, K, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": ll_m,
                "raw_riichi_invalid": 0,
            }

        def encode_safebayes_riichi_batch(self, *_a: Any) -> dict[str, Any]:
            return {
                "n_items": 4,
                "tok_pad128_u16": np.zeros((4, 39, 128), dtype=np.uint16),
                "events_u32": np.zeros((4, 72), dtype=np.uint32),
                "event_lens": np.zeros((4,), dtype=np.int32),
                "desc_bk": np.zeros((4, 32, 16), dtype=np.int8),
                "legal_counts": np.full((4,), 2, dtype=np.int32),
                "item_g": np.zeros((4,), dtype=np.int32),
                "item_k": np.arange(4, dtype=np.int32),
                "target_c_idx": np.zeros((4,), dtype=np.int32),
                "has_riichi_mask": np.array([1], dtype=np.uint8),
                "post_tR_furiten_pen": np.zeros((1, 4), dtype=np.float32),
            }

    def _eq_actor(tok: np.ndarray, *_a: Any) -> dict[str, Any]:
        lg = np.full((int(tok.shape[0]), 32), -9.0, dtype=np.float32)
        lg[:, :2] = [0.0, 0.0]
        return {"action_logits": lg}

    cfg_i = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=4,
        safebayes_eta=0.35,
        safebayes_eps=1.0e-4,
        safebayes_ess_floor=0.10,
    )
    _, _, wt_i = sample_hard_worlds(
        cfg=cfg_i,
        mext=_InterpMext(),
        sp=None,
        telemetry=V8SearchTelemetry(),
        b2_logit_bias=-math.log(4.0),
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=[b"I0"],
        tok_h=np.zeros((1, 39, 128), dtype=np.uint16),
        b1_h=None,
        b2_h=None,
        enc_h=None,
        seed_u64=5,
        snaps_bytes=np.zeros((1, 4, 16), dtype=np.uint8),
        snap_mask=np.array([1], dtype=np.uint8),
        root_actor_fn=_eq_actor,
        hero_buckets=(4,),
    )
    # World 0 retains 0.65 * (-2.5) = -1.625 relative to worlds 1..3!
    assert math.isclose(float(wt_i[0, 0] / wt_i[0, 1]), math.exp(-1.625), rel_tol=1.0e-6)

    # 2) 13A P1-2: SafeBayes tsumogiri twin merge eliminates -ln(2) split bias.
    desc_sb = np.full((5, 32, 16), -1, dtype=np.int8)
    # Item 0: TSUMOGIRI(face=4, red=0) at slot 1 + DISCARD(face=4, red=0) twin at slot 0 -> merge!
    desc_sb[
        0, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_FROM_DRAW]
    ] = [KIND_DISCARD, 4, 0, 0]
    desc_sb[
        0, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_FROM_DRAW]
    ] = [KIND_TSUMOGIRI, 4, 0, 1]
    desc_sb[
        0, 2, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_FROM_DRAW]
    ] = [KIND_DISCARD, 9, 0, 0]
    # Item 1: TSUMOGIRI(face=4, red=1) vs DISCARD(face=4, red=0) -> red-5 != black-5, NO merge!
    desc_sb[
        1, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_FROM_DRAW]
    ] = [KIND_DISCARD, 4, 0, 0]
    desc_sb[
        1, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_FROM_DRAW]
    ] = [KIND_TSUMOGIRI, 4, 1, 1]
    # Item 2: Fused-Riichi TSUMOGIRI(face=13, red=0, fd=1) + tedashi twin(fd=0) -> merge!
    desc_sb[
        2, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_FROM_DRAW]
    ] = [KIND_RIICHI_DISCARD, 13, 0, 0]
    desc_sb[
        2, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_FROM_DRAW]
    ] = [KIND_RIICHI_DISCARD, 13, 0, 1]
    # Item 3: Fused-Riichi TSUMOGIRI(fd=1) vs normal KIND_DISCARD -> different kind, NO merge!
    desc_sb[
        3, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_FROM_DRAW]
    ] = [KIND_DISCARD, 13, 0, 0]
    desc_sb[
        3, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_FROM_DRAW]
    ] = [KIND_RIICHI_DISCARD, 13, 0, 1]
    # Item 4: Fused-Riichi tedashi(fd=0) target -> NOT tsumogiri, NO merge!
    desc_sb[
        4, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_FROM_DRAW]
    ] = [KIND_RIICHI_DISCARD, 13, 0, 0]
    desc_sb[
        4, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_FROM_DRAW]
    ] = [KIND_RIICHI_DISCARD, 13, 0, 1]

    class _TwinSbMext:
        def encode_safebayes_riichi_batch(self, *_a: Any) -> dict[str, Any]:
            return {
                "n_items": 5,
                "tok_pad128_u16": np.zeros((5, 39, 128), dtype=np.uint16),
                "events_u32": np.zeros((5, 72), dtype=np.uint32),
                "event_lens": np.zeros((5,), dtype=np.int32),
                "desc_bk": desc_sb,
                "legal_counts": np.array([3, 2, 2, 2, 2], dtype=np.int32),
                "item_g": np.zeros((5,), dtype=np.int32),
                "item_k": np.arange(5, dtype=np.int32),
                "target_c_idx": np.array([1, 1, 1, 1, 0], dtype=np.int32),
                "has_riichi_mask": np.array([1], dtype=np.uint8),
                "post_tR_furiten_pen": np.zeros((1, 5), dtype=np.float32),
            }

    def _const_actor(tok: np.ndarray, *_a: Any) -> dict[str, Any]:
        b = int(tok.shape[0])
        lg = np.full((b, 32), -9.0, dtype=np.float32)
        lg[:, :3] = [1.0, 1.0, 1.0]  # Equal logits -> twin merge gives exact +ln(2)!
        return {"action_logits": lg}

    ll_tw, _, _, n_inv_tw = score_safebayes_riichi_batched(
        mext=_TwinSbMext(),
        sp=None,
        sb_list=[b"S0"],
        snaps_bytes=np.zeros((1, 4, 16), dtype=np.uint8),
        worlds_4x37=np.zeros((1, 5, 4, 37), dtype=np.uint8),
        world_valid=np.ones((1, 5), dtype=np.uint8),
        seed=9,
        root_actor_fn=_const_actor,
        hero_buckets=(8,),
        sharding=None,
        eps=1.0e-4,
    )
    assert n_inv_tw == 0
    assert math.isclose(float(ll_tw[0, 0]), math.log(1.0e-4 + 2.0 / 3.0), abs_tol=1.0e-6)
    assert math.isclose(float(ll_tw[0, 1]), math.log(1.0e-4 + 0.5), abs_tol=1.0e-6)
    assert math.isclose(float(ll_tw[0, 2]), math.log(1.0e-4 + 1.0), abs_tol=1.0e-6)
    assert math.isclose(float(ll_tw[0, 3]), math.log(1.0e-4 + 0.5), abs_tol=1.0e-6)
    assert math.isclose(float(ll_tw[0, 4]), math.log(1.0e-4 + 0.5), abs_tol=1.0e-6)

    # 3) 13A P1-3: Fused-Riichi twin collapse (preserves red-5 vs black-5).
    d_fr = np.full((2, 32, 16), -1, dtype=np.int8)
    d_fr[0, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_FROM_DRAW]] = [
        KIND_RIICHI_DISCARD,
        4,
        0,
        0,
    ]
    d_fr[0, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_FROM_DRAW]] = [
        KIND_RIICHI_DISCARD,
        4,
        0,
        1,
    ]
    d_fr[0, 2, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_FROM_DRAW]] = [
        KIND_RIICHI_DISCARD,
        10,
        0,
        0,
    ]
    d_fr[1, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_FROM_DRAW]] = [
        KIND_RIICHI_DISCARD,
        4,
        1,
        0,
    ]
    d_fr[1, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED, DESC_COL_FROM_DRAW]] = [
        KIND_RIICHI_DISCARD,
        4,
        0,
        1,
    ]
    lg_fr = np.full((2, 32), -9.0, dtype=np.float32)
    lg_fr[0, :3] = [1.0, 1.2, 1.5]  # logaddexp(1.0, 1.2) = 1.798 > 1.5!
    lg_fr[1, :2] = [1.0, 1.2]
    lc_fr = np.array([3, 2], dtype=np.int32)
    dup_fr = same_tile_discard_twin_mask_np(d_fr, lc_fr, lg_fr)
    assert dup_fr[0, :3].tolist() == [True, False, False]
    assert dup_fr[1, :2].tolist() == [False, False]
    eff_fr, ch_fr, _, cnt_fr = apply_root_agari_and_twin_gate_np(
        lg_fr, d_fr, lc_fr, np.zeros((2, 39, 128), dtype=np.uint16)
    )
    assert ch_fr.tolist() == [1, 1] and cnt_fr.tolist() == [2, 2]
    assert math.isclose(float(eff_fr[0, 1]), float(np.logaddexp(1.0, 1.2)), abs_tol=1.0e-6)

    # 4) 13D P2-5: Bonferroni m_init keeps stricter radius than shrunken s_cnt.
    q_bf = np.zeros((2, 32), dtype=np.float64)
    q_bf[1] = -0.0168  # Between s_cnt=2 (rad~0.0154) and m_init=6 (rad~0.0181)!
    w_bf = np.ones((32,), dtype=np.float64)
    lp_bf = np.zeros((2,), dtype=np.float64)
    s_default = asympcs_prune_survivors(lp_bf, q_bf, w_bf, tau=0.0, alpha=0.05)
    s_minit = asympcs_prune_survivors(lp_bf, q_bf, w_bf, tau=0.0, alpha=0.05, m_init=6)
    assert s_default.tolist() == [0]
    assert s_minit.tolist() == [0, 1]

    # 5) 13E P1-3: Hero BCE bias is NOT zeroed by an NWM InfoNCE checkpoint.
    bce_hero = {"b2_pos_weight": "4.0"}
    nwm_ic = {"b2_logit_bias": "0.0", "b2_is_nwm": "true"}
    assert math.isclose(resolve_b2_logit_bias(bce_hero, nwm_ic), -math.log(4.0), abs_tol=1.0e-12)
    assert math.isclose(
        resolve_b2_danger_logit_bias(bce_hero, nwm_ic), -math.log(4.0), abs_tol=1.0e-12
    )
    assert math.isclose(resolve_b2_logit_bias({}, nwm_ic), -math.log(4.0), abs_tol=1.0e-12)

    # 6) 13E P2-7: load_ckpt_cfg passes wire_version=None when wire_v=6 so v7.3 auto-detects.
    seen_wv: list[int | None] = []

    class _FakeSlice:
        def get_shape(self) -> tuple[int, ...]:
            return (1,)

    class _FakeSafeOpen:
        def __enter__(self) -> Any:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

        def keys(self) -> list[str]:
            return ["a"]

        def get_slice(self, _k: str) -> Any:
            return _FakeSlice()

        def metadata(self) -> dict[str, str]:
            return {}

    fake_cfg_mod = types.ModuleType("hydra3_tpu.config")

    def _fake_infer(*_a: Any, wire_version: int | None = None, **_kw: Any) -> str:
        seen_wv.append(wire_version)
        return "ok"

    fake_cfg_mod.infer_model_cfg_from_ckpt = _fake_infer  # type: ignore[attr-defined]
    fake_st = types.ModuleType("safetensors")
    fake_st.safe_open = lambda *_a, **_kw: _FakeSafeOpen()  # type: ignore[attr-defined]
    with patch.dict(sys.modules, {"hydra3_tpu.config": fake_cfg_mod, "safetensors": fake_st}):
        assert load_ckpt_cfg("dummy.st", 6) == "ok"
        assert load_ckpt_cfg("dummy.st", 7) == "ok"
    assert seen_wv == [None, 7]


def test_wave16_lean_conformance_sinkhorn_mis_safebayes_threat_and_bonferroni() -> None:
    """Verify Wave-16 P1/P2 Lean conformance fixes across Sinkhorn, MIS, SafeBayes, AsympCS, SQMC."""
    import jax.numpy as jnp

    ensure_tpu_import_path()
    scripts_dir = str(Path(__file__).resolve().parents[2] / "hydra3_tpu" / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import eval_search_tpu as es_mod  # type: ignore[import-not-found]
    from hydra3_tpu.trainer import _compute_b1_mis_ll_batch_np

    # 1) P1: b1_sinkhorn_probs_from_logits handles uint16 BF16 bitcast identically to bfloat16,
    # and eval_search_tpu aliases the single gauge-invariant source of truth (no softmax fallback).
    assert es_mod._b1_sinkhorn_probs is b1_sinkhorn_probs_from_logits
    rng = np.random.default_rng(1601)
    tok_f32 = np.zeros((2, 39, 128), dtype=np.float32)
    tok_f32[0, :34, 5] = 0.5  # 2 unseen per face
    tok_f32[0, 0, 5] = 0.0  # fully seen face 0 -> exact uniform 0.25 (NOT softmax!)
    tok_f32[0, 35:38, 32] = 0.0
    tok_bf16 = jnp.asarray(tok_f32, dtype=jnp.bfloat16)
    tok_u16 = jnp.asarray(
        (tok_f32.view(np.uint32) >> np.uint32(16)).astype(np.uint16), dtype=jnp.uint16
    )
    b1_lg = jnp.asarray(rng.normal(0.0, 2.0, size=(2, 4, 37)).astype(np.float32))
    p_bf = np.asarray(b1_sinkhorn_probs_from_logits(b1_lg, tok_bf16), dtype=np.float32)
    p_u16 = np.asarray(b1_sinkhorn_probs_from_logits(b1_lg, tok_u16), dtype=np.float32)
    np.testing.assert_allclose(p_u16, p_bf, atol=1.0e-6)
    np.testing.assert_allclose(p_u16[0, :, 0], 0.25, atol=1.0e-6)
    np.testing.assert_allclose(p_u16[1], 0.25, atol=1.0e-6)

    # 2) P1: Python MIS fallbacks omit `/ rc` and match 1e-6 floor (invariant to zone_sz scaling).
    w_mis = np.zeros((1, 4, 4, 37), dtype=np.uint8)
    w_mis[0, 0, 0, 0] = 2
    w_mis[0, 1, 1, 1] = 2
    w_mis[0, 2, 2, 2] = 2
    w_mis[0, 3, 3, 3] = 2
    wv_mis = np.ones((1, 4), dtype=np.uint8)
    b1_mis = np.full((1, 4, 37), 0.25, dtype=np.float32)
    b1_mis[0, 0, 0] = 1.0e-5
    b1_mis[0, 1, 1] = 5.0e-7  # clamped to 1e-6 (NOT 1e-5!)
    b1_mis[0, 3, 3] = 0.8
    z1 = np.array([[13, 13, 13, 45]], dtype=np.int32)
    z2 = np.array([[1, 1, 1, 1]], dtype=np.int32)
    ll_tr_1 = _compute_b1_mis_ll_batch_np(w_mis, wv_mis, b1_mis, z1, def_cnt=1, def_temp=1.35)
    ll_tr_2 = _compute_b1_mis_ll_batch_np(w_mis, wv_mis, b1_mis, z2, def_cnt=1, def_temp=1.35)
    np.testing.assert_allclose(ll_tr_1, ll_tr_2, atol=1.0e-7)
    ll_es_1 = es_mod._compute_b1_residual_bayes_ll(
        w_mis[0],
        wv_mis[0],
        b1_mis[0],
        z1[0],
        def_count=1,
        def_temp=1.35,
        riichi_mask=0,
        genbutsu_3x34=None,
    )
    ll_es_2 = es_mod._compute_b1_residual_bayes_ll(
        w_mis[0],
        wv_mis[0],
        b1_mis[0],
        z2[0],
        def_count=1,
        def_temp=1.35,
        riichi_mask=0,
        genbutsu_3x34=None,
    )
    np.testing.assert_allclose(ll_es_1, ll_es_2, atol=1.0e-7)
    np.testing.assert_allclose(ll_es_1, ll_tr_1[0], atol=1.0e-6)
    # World 0 (b1=1e-5) vs world 1 (b1=5e-7 -> floor 1e-6) MUST differ (proving 1e-6 floor, not 1e-5).
    assert abs(float(ll_tr_1[0, 0]) - float(ll_tr_1[0, 1])) > 1.0e-3

    # 3) P1: SafeBayes pre_tR_pen clamped <= 0 when ll > post_pen (river overflow / positive MIS).
    class _OverflowMext:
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

        def encode_safebayes_riichi_batch(self, *_a: Any) -> dict[str, Any]:
            post = np.zeros((1, 4), dtype=np.float32)
            post[0, 0] = -2.5  # River-overflow post-t_R furiten missed by ll=0.0!
            return {
                "n_items": 4,
                "tok_pad128_u16": np.zeros((4, 39, 128), dtype=np.uint16),
                "events_u32": np.zeros((4, 72), dtype=np.uint32),
                "event_lens": np.zeros((4,), dtype=np.int32),
                "desc_bk": np.zeros((4, 32, 16), dtype=np.int8),
                "legal_counts": np.full((4,), 2, dtype=np.int32),
                "item_g": np.zeros((4,), dtype=np.int32),
                "item_k": np.arange(4, dtype=np.int32),
                "target_c_idx": np.zeros((4,), dtype=np.int32),
                "has_riichi_mask": np.array([1], dtype=np.uint8),
                "post_tR_furiten_pen": post,
            }

    def _eq_act(tok: np.ndarray, *_a: Any) -> dict[str, Any]:
        lg = np.full((int(tok.shape[0]), 32), -9.0, dtype=np.float32)
        lg[:, :2] = [0.0, 0.0]
        return {"action_logits": lg}

    cfg_ovf = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=4,
        safebayes_eta=0.35,
        safebayes_eps=1.0e-4,
        safebayes_ess_floor=0.10,
    )
    _, _, wt_ovf = sample_hard_worlds(
        cfg=cfg_ovf,
        mext=_OverflowMext(),
        sp=None,
        telemetry=V8SearchTelemetry(),
        b2_logit_bias=0.0,
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=[b"O0"],
        tok_h=np.zeros((1, 39, 128), dtype=np.uint16),
        b1_h=None,
        b2_h=None,
        enc_h=None,
        seed_u64=16,
        snaps_bytes=np.zeros((1, 4, 16), dtype=np.uint8),
        snap_mask=np.array([1], dtype=np.uint8),
        root_actor_fn=_eq_act,
        hero_buckets=(4,),
    )
    # Without clamping pre_tR_pen <= 0, world 0 would get -2.5 + 0.65*(+2.5) = -0.875;
    # with clamping, world 0 preserves the full -2.5 post-t_R furiten penalty!
    assert math.isclose(float(wt_ovf[0, 0] / wt_ovf[0, 1]), math.exp(-2.5), rel_tol=1.0e-6)

    # 4) P1: V8SearchEngine passes m_init=int(h_cands[g].size) into asympcs_prune_survivors.
    seen_minit: list[int | None] = []

    def _spy_asympcs(
        lp_s: np.ndarray,
        q_s: np.ndarray,
        wc_s: np.ndarray,
        tau_s: float,
        alpha_s: float,
        *,
        m_init: int | None = None,
    ) -> np.ndarray:
        del lp_s, q_s, wc_s, tau_s, alpha_s
        seen_minit.append(m_init)
        return np.array([0, 1], dtype=np.int32)  # Shrink 5 -> 2 after stage 0, keep 2 in stage 1.

    cfg_ak = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=8,
        adaptive_k=True,
        adaptive_k_min=2,
        shortlist_m=5,
        margin_thr=5.0,
        min_prior=0.0,
    )

    class _DummyEp:
        def get_hero_state_bytes_and_actions(
            self, _cohort_idx: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            n = int(slots.size)
            return [b"A0"] * n, np.arange(32, dtype=np.int32)[None, :].repeat(n, axis=0)

    def _root_fn_5(tok: np.ndarray, *_a: Any) -> dict[str, Any]:
        lg = np.full((int(tok.shape[0]), 32), -20.0, dtype=np.float32)
        lg[:, :5] = 0.0
        return {"action_logits": lg}

    eng_ak = V8SearchEngine(
        cfg=cfg_ak,
        mext=None,
        eval_pool=_DummyEp(),
        sp=None,
        root_actor_fn=_root_fn_5,
        portfolio_infer_params=(),
        portfolio_rollout_jits=(),
        pub_splits={},
        rollout_buckets=(4,),
        wave_cap=16,
        u4_payoff=np.array([1.0, 0.0, 0.0, -1.0], dtype=np.float32),
        sharding=None,
        b2_logit_bias=0.0,
        is_cpu=True,
        hero_buckets=(4,),
    )
    eng_ak._sample_hard_worlds = lambda *_a, **_kw: (  # type: ignore[method-assign]
        np.zeros((1, 8, 4, 37), dtype=np.uint8),
        np.ones((1, 8), dtype=np.uint8),
        np.ones((1, 8), dtype=np.float64),
    )

    def _fill_q(
        _sb: Any,
        _w: Any,
        _wv: Any,
        s_cpos: list[np.ndarray],
        _s_cact: Any,
        w_s: int,
        w_e: int,
        _ws: int,
        q_acc: list[np.ndarray],
    ) -> None:
        for gi, cp in enumerate(s_cpos):
            for c in cp.tolist():
                q_acc[gi][int(c), w_s:w_e] = 0.0

    eng_ak._run_stage_rollouts = _fill_q  # type: ignore[method-assign]
    desc_ak = np.zeros((1, 32, 16), dtype=np.int8)
    for c_i in range(5):
        desc_ak[0, c_i, DESC_COL_KIND] = KIND_DISCARD
        desc_ak[0, c_i, DESC_COL_PRIMARY_FACE] = c_i
    prep_ak = {
        "n_hero": 1,
        "hero_tok_pad128_u16": np.zeros((1, 39, 128), dtype=np.uint16),
        "hero_events_u32": np.zeros((1, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((1,), dtype=np.int32),
        "hero_desc_bk": desc_ak,
        "hero_legal_counts": np.array([5], dtype=np.int32),
    }
    with patch("hydra3_v8.search_v8_tpu.asympcs_prune_survivors", side_effect=_spy_asympcs):
        eng_ak.select_cohort_actions(0, prep_ak)
    # Stages for (k_min=2, k_max=8) are (0,2), (2,4), (4,8) -> 2 pruning calls, BOTH with m_init=5!
    assert seen_minit == [5, 5]

    # 5) P2: compute_world_threat_keys_np wait x dora_red supermodular interaction (+1.5 * c_hits * dora_red).
    tok_t = np.zeros((1, 39, 128), dtype=np.uint16)
    tok_t[0, TOK_OPP_SEAT_SLICE.start, TOK_SEAT_COL_RIICHI] = _f32_to_bf16_u16(1.0)  # seat_w = 3.0
    w_t = np.zeros((1, 4, 4, 37), dtype=np.uint8)
    phys_t = np.zeros((1, 4, 3, 4), dtype=np.uint32)
    # 4 worlds: (c_hits=0,dora=0), (c_hits=0,dora=4), (c_hits=1,dora=0), (c_hits=1,dora=4)
    phys_t[0, 1, 0, 2] = np.uint32(4 << 24)
    phys_t[0, 2, 0, 1] = np.uint32(1 << 4)
    phys_t[0, 3, 0, 1] = np.uint32(1 << 4)
    phys_t[0, 3, 0, 2] = np.uint32(4 << 24)
    cm_t = np.zeros((1, 34), dtype=np.float32)
    cm_t[0, 4] = 1.0
    tk_t = compute_world_threat_keys_np(w_t, tok_t, phys=phys_t, cand_tile_mask=cm_t)[0]
    cross_diff = (float(tk_t[3]) - float(tk_t[2])) - (float(tk_t[1]) - float(tk_t[0]))
    assert math.isclose(cross_diff, 3.0 * 1.5 * 4.0, abs_tol=1.0e-4)


def test_wave18_extract_zero_risk_and_kokushi_guard() -> None:
    """Verify 4th-honor + dead-kabe 1m/2m zero-risk mask and exact Kokushi orphan guard."""
    bf1 = _f32_to_bf16_u16(1.0)
    bf025 = _f32_to_bf16_u16(0.25)

    tok = np.zeros((5, 39, 128), dtype=np.uint16)
    # Row 0: all 3 opps closed; 1 seen-4 orphan (East=27) + dead-kabe 2m (1 & 2 seen-4) + live 4m.
    tok[0, 27, TOK_TILE_COL_SEEN4] = bf1
    tok[0, 1, TOK_TILE_COL_SEEN4] = bf1
    tok[0, 2, TOK_TILE_COL_SEEN4] = bf1
    tok[0, 3, TOK_TILE_COL_SEEN4] = bf1
    # Row 1: dead-kabe 1m (0 & 1 seen-4, only 1 orphan); Opp 0 open (col 32), Opp 1 meld (col 93), Opp 2 closed.
    tok[1, 0, TOK_TILE_COL_SEEN4] = bf1
    tok[1, 1, TOK_TILE_COL_SEEN4] = bf1
    tok[1, TOK_OPP_SEAT_SLICE.start + 0, TOK_SEAT_COL_MELD_COUNT_V71] = bf025
    tok[1, TOK_OPP_SEAT_SLICE.start + 1, TOK_SEAT_COL_MELD_COUNT] = bf025
    # Row 2: 4th honor East only; Opp 0 open (col 32), Opp 1 Ankan/meld (col 93), Opp 2 closed (genb on South=28).
    tok[2, 27, TOK_TILE_COL_SEEN4] = bf1
    tok[2, TOK_OPP_SEAT_SLICE.start + 0, TOK_SEAT_COL_MELD_COUNT_V71] = bf025
    tok[2, TOK_OPP_SEAT_SLICE.start + 1, TOK_SEAT_COL_MELD_COUNT] = bf025
    tok[2, 28, 40] = bf1  # genbutsu vs opp 2
    # Row 3: all 3 opps closed, 2 seen-4 orphans (1m=0 dead-kabe via 3m=2, plus East=27) -> Kokushi dead!
    tok[3, 0, TOK_TILE_COL_SEEN4] = bf1
    tok[3, 2, TOK_TILE_COL_SEEN4] = bf1
    tok[3, 27, TOK_TILE_COL_SEEN4] = bf1
    # Row 4: zero-initialized seen4 with genb only -> matches extract_genbutsu_np identically.
    tok[4, 29, 28] = bf1

    zr = extract_zero_risk_np(tok)
    assert zr.shape == (5, 3, 34) and zr.dtype == np.uint8
    # Row 0: closed opps block 4th East (Kokushi alive), allow non-orphan dead-kabe 2m, reject 4m & 1m.
    assert zr[0, :, 27].tolist() == [0, 0, 0]
    assert zr[0, :, 1].tolist() == [1, 1, 1]
    assert zr[0, :, 3].tolist() == [0, 0, 0]
    assert zr[0, :, 0].tolist() == [0, 0, 0]
    # Row 1: dead-kabe 1m unblocked for Opp 0 (v71 col 32) & Opp 1 (v72 col 93), blocked for closed Opp 2.
    assert zr[1, :, 0].tolist() == [1, 1, 0]
    # Row 2: 4th East unblocked for Opp 0 & Opp 1, blocked for closed Opp 2; genbutsu preserved on South.
    assert zr[2, :, 27].tolist() == [1, 1, 0]
    assert zr[2, :, 28].tolist() == [0, 0, 1]
    # Row 3: 2nd seen-4 orphan kills Kokushi for all closed opps -> both dead-kabe 1m & 4th East safe!
    assert zr[3, :, 0].tolist() == [1, 1, 1]
    assert zr[3, :, 27].tolist() == [1, 1, 1]
    # Row 4: matches raw genbutsu identically.
    np.testing.assert_array_equal(zr[4], extract_genbutsu_np(tok[4:5])[0])


def test_wave18_b2_danger_fallback_and_zero_risk_injection() -> None:
    """Verify Tier-1 non-genb 0%-risk injection and Tier-3 argmin b2_danger fallback."""
    bf1 = _f32_to_bf16_u16(1.0)
    # 1) Tier-3 argmin b2_danger when 0 zero-risk dama discards exist; skips KIND_RIICHI_DISCARD!
    desc = np.full((32, 16), -1, dtype=np.int8)
    desc[0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 4]
    desc[1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 5]
    desc[2, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_RIICHI_DISCARD, 27]
    desc[3, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 28]
    lg = np.full((32,), -9.0, dtype=np.float32)
    lg[:4] = [2.0, 1.8, -2.0, -4.0]
    zr0 = np.zeros((3, 34), dtype=np.uint8)
    b2d = np.full((3, 34), 0.30, dtype=np.float32)
    b2d[0, 4], b2d[1, 4] = 0.15, 0.10  # p_any = 0.235
    b2d[0, 5], b2d[1, 5] = 0.20, 0.05  # p_any = 0.240
    b2d[0, 27], b2d[1, 27] = 0.005, 0.005  # lowest, but KIND_RIICHI_DISCARD -> MUST skip!
    b2d[0, 28], b2d[1, 28] = 0.03, 0.02  # p_any = 0.0494 -> MUST inject!
    opp_r = np.array([True, False, False])
    opp_m = np.array([False, True, False])

    sl_out, lp_out, did = inject_safe_shortlist_cand_np(
        np.array([0, 1], dtype=np.int32),
        np.array([-0.6, -0.8], dtype=np.float64),
        lg,
        desc,
        4,
        4,
        zr0,
        opp_r,
        opp_m,
        zero_risk_3x34=zr0,
        b2_danger_3x34=b2d,
    )
    assert did is True and sl_out.tolist() == [0, 1, 3]
    assert lp_out.size == 3

    # No-op when shortlist already contains the lowest-danger dama discard (or diff <= 1e-4).
    sl_noop, _, did_noop = inject_safe_shortlist_cand_np(
        np.array([0, 3], dtype=np.int32),
        np.array([-0.6, -6.0], dtype=np.float64),
        lg,
        desc,
        4,
        4,
        zr0,
        opp_r,
        opp_m,
        zero_risk_3x34=zr0,
        b2_danger_3x34=b2d,
    )
    assert did_noop is False and sl_noop.tolist() == [0, 3]

    # 2) Non-genbutsu dead-kabe 2m is injected via select_hard_turn_shortlists_np when genb == 0.
    tok = np.zeros((1, 39, 128), dtype=np.uint16)
    tok[0, TOK_OPP_SEAT_SLICE.start, TOK_SEAT_COL_RIICHI] = bf1
    tok[0, 1, TOK_TILE_COL_SEEN4] = bf1  # dead-kabe 2m (faces 1 & 2 seen-4)
    tok[0, 2, TOK_TILE_COL_SEEN4] = bf1
    desc1 = np.full((1, 32, 16), -1, dtype=np.int8)
    for s, f in enumerate((4, 5, 6, 7, 1)):
        desc1[0, s, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, f]
    lg1 = np.full((1, 32), -9.0, dtype=np.float32)
    lg1[0, :5] = np.log([0.40, 0.25, 0.20, 0.149, 0.001]).astype(np.float32)
    lc1 = np.array([5], dtype=np.int32)
    eff1, _, ct1, cnt1 = apply_root_agari_and_twin_gate_np(lg1, desc1, lc1, tok)
    _, hc1, _, inj1 = select_hard_turn_shortlists_np(
        eff1,
        desc1,
        lc1,
        tok,
        ct1,
        cnt1,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        inject_safe_shortlist=True,
    )
    assert inj1 == 1 and hc1[0].tolist() == [0, 1, 2, 4]

    # 3) End-to-end V8SearchEngine wires b2_danger_probs into Tier-3 fallback (only when enabled).
    seen_cands: list[list[int]] = []

    class _SpyEp:
        def get_hero_state_bytes_and_actions(
            self, _c: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            n = int(slots.size)
            return [b"T3"] * n, np.tile(np.arange(32, dtype=np.int32)[None, :], (n, 1))

    class _SpySp:
        def __init__(self) -> None:
            self.num_slots = 2
            self.slots: list[dict[str, Any]] = [{}, {}]

        def load_stage2_wave_ragged(
            self, sid: int, _sb: Any, w_arr: np.ndarray, _rl: Any, ca: np.ndarray, **_kw: Any
        ) -> int:
            seen_cands.append(ca.tolist())
            n_l = int(ca.size) * int(w_arr.shape[1])
            self.slots[sid] = {
                "active": np.zeros((n_l,), dtype=np.uint8),
                "latched": np.ones((n_l,), dtype=np.uint8),
                "leaf_util": np.zeros((n_l,), dtype=np.float32),
            }
            return 0

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    class _SpyMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb: list[bytes], *_a: Any, K: int, **_kw: Any
        ) -> dict[str, Any]:
            g = len(sb)
            return {
                "worlds_4x37": np.zeros((g, K, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    tok_e2e = np.zeros((1, 39, 128), dtype=np.uint16)
    tok_e2e[0, TOK_OPP_SEAT_SLICE.start, TOK_SEAT_COL_RIICHI] = bf1
    tok_e2e[0, TOK_OPP_SEAT_SLICE.start + 1, TOK_SEAT_COL_MELD_COUNT] = _f32_to_bf16_u16(0.5)
    eng = V8SearchEngine(
        cfg=V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=4,
            shortlist_m=4,
            margin_thr=2.0,
            min_prior=0.05,
            inject_safe_shortlist=True,
        ),
        mext=_SpyMext(),
        eval_pool=_SpyEp(),
        sp=_SpySp(),
        root_actor_fn=lambda *_a: {
            "action_logits": lg[None, :],
            "b2_danger_probs": b2d[None, :, :],
        },
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({},),
        pub_splits={},
        rollout_buckets=(128,),
        wave_cap=128,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=0.0,
        is_cpu=True,
    )
    eng.select_cohort_actions(
        0,
        {
            "n_hero": 1,
            "hero_tok_pad128_u16": tok_e2e,
            "hero_events_u32": np.zeros((1, 72), dtype=np.uint32),
            "hero_event_lens": np.zeros((1,), dtype=np.int32),
            "hero_desc_bk": desc[None, :, :],
            "hero_legal_counts": np.array([4], dtype=np.int32),
        },
    )
    assert seen_cands == [[0, 1, 3]]
    assert eng.telemetry.safe_shortlist_injections == 1


def test_wave18_stratify_defensive_two_pass_dedup_and_backfill() -> None:
    """Verify 2-pass pure-fold dedup keeps pushes in Pass 1 and backfills pure-betaori in Pass 2."""
    bf1 = _f32_to_bf16_u16(1.0)
    tok = np.zeros((1, 39, 128), dtype=np.uint16)
    tok[0, TOK_OPP_SEAT_SLICE.start, TOK_SEAT_COL_RIICHI] = bf1
    # Faces 27, 28, 29, 30 are genbutsu pure-folds (col 22 = 0); faces 4, 5 are pushes (col 22 = 1).
    for f in (27, 28, 29, 30):
        tok[0, f, 28] = bf1
    for f in (4, 5):
        tok[0, f, TOK_TILE_COL_IS_MIN_D_SH] = bf1

    desc = np.full((1, 32, 16), -1, dtype=np.int8)
    for s, f in enumerate((27, 28, 29, 30, 4, 5)):
        desc[0, s, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, f]
    probs = np.array([0.35, 0.25, 0.20, 0.10, 0.06, 0.04], dtype=np.float64)
    lg = np.full((1, 32), -9.0, dtype=np.float32)
    lg[0, :6] = np.log(probs).astype(np.float32)
    lc = np.array([6], dtype=np.int32)
    eff, _, ct, cnt = apply_root_agari_and_twin_gate_np(lg, desc, lc, tok)

    # Disabled: 4 pure folds crowd out pushes [0, 1, 2, 3].
    _, hc_off, _, _ = select_hard_turn_shortlists_np(
        eff, desc, lc, tok, ct, cnt, margin_thr=2.0, shortlist_m=4, min_prior=0.01
    )
    assert hc_off[0].tolist() == [0, 1, 2, 3]

    # Enabled: Pass 1 keeps Fold0 + Push4 + Push5; Pass 2 backfills Fold1 -> [0, 4, 5, 1], no logaddexp!
    _, hc_on, hl_on, _ = select_hard_turn_shortlists_np(
        eff,
        desc,
        lc,
        tok,
        ct,
        cnt,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        stratify_defensive=True,
    )
    assert hc_on[0].tolist() == [0, 4, 5, 1]
    np.testing.assert_allclose(hl_on[0], np.log(probs[[0, 4, 5, 1]]), atol=1.0e-5)

    # Pure-betaori turn (all >= min_prior are pure folds): Pass 2 backfills all 4 without logaddexp!
    p_beta = np.array([0.40, 0.30, 0.20, 0.095, 0.003, 0.002], dtype=np.float64)
    lg_b = np.full((1, 32), -9.0, dtype=np.float32)
    lg_b[0, :6] = np.log(p_beta).astype(np.float32)
    eff_b, _, ct_b, cnt_b = apply_root_agari_and_twin_gate_np(lg_b, desc, lc, tok)
    _, hc_b, hl_b, _ = select_hard_turn_shortlists_np(
        eff_b,
        desc,
        lc,
        tok,
        ct_b,
        cnt_b,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        stratify_defensive=True,
    )
    assert hc_b[0].tolist() == [0, 1, 2, 3]
    np.testing.assert_allclose(hl_b[0], np.log(p_beta[:4]), atol=1.0e-5)

    # Zero-mocked tok (col 22 all 0 -> has_sh_info=False) guards tests cleanly (no-op).
    tok_nosh = tok.copy()
    tok_nosh[0, :, TOK_TILE_COL_IS_MIN_D_SH] = 0
    _, hc_nosh, _, _ = select_hard_turn_shortlists_np(
        eff,
        desc,
        lc,
        tok_nosh,
        ct,
        cnt,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        stratify_defensive=True,
    )
    assert hc_nosh[0].tolist() == [0, 1, 2, 3]


def test_wave18_collapse_red5_dominated_and_oorasu_guard() -> None:
    """Verify opt-in red-5 -> black-5 logaddexp dominance, Oorasu col 97 guard, and False default."""
    bf1 = _f32_to_bf16_u16(1.0)
    b_sz = 3
    desc = np.full((b_sz, 32, 16), -1, dtype=np.int8)
    lg = np.full((b_sz, 32), -9.0, dtype=np.float32)
    lc = np.array([5, 5, 2], dtype=np.int32)
    tok = np.zeros((b_sz, 39, 128), dtype=np.uint16)

    for row in (0, 1):
        desc[row, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
            KIND_DISCARD,
            4,
            1,
        ]
        desc[row, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
            KIND_TSUMOGIRI,
            4,
            0,
        ]
        desc[row, 2, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
            KIND_DISCARD,
            10,
            0,
        ]
        desc[row, 3, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
            KIND_RIICHI_DISCARD,
            13,
            1,
        ]
        desc[row, 4, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
            KIND_RIICHI_DISCARD,
            13,
            0,
        ]
        lg[row, :5] = [2.0, 1.8, 1.9, 0.5, 0.4]
    # Row 1: Oorasu sub-30k West-entry guard active (tok[1, 38, 97] == 1.0) -> MUST skip!
    tok[1, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU_SUB30K] = bf1
    # Row 2: cross-group isolation (dama red-5m vs Riichi black-5m) -> MUST NOT collapse!
    desc[2, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 4, 1]
    desc[2, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
        KIND_RIICHI_DISCARD,
        4,
        0,
    ]
    lg[2, :2] = [2.0, 1.8]

    # Default False leaves all rows untouched & same_tile_discard_twin_mask_np stays untouched.
    assert not bool(np.any(same_tile_discard_twin_mask_np(desc, lc, lg)))
    eff_off, ch_off, _, cnt_off = apply_root_agari_and_twin_gate_np(lg, desc, lc, tok)
    assert ch_off.tolist() == [0, 0, 0] and cnt_off.tolist() == [5, 5, 2]
    assert math.isclose(float(eff_off[0, 0]), 2.0, abs_tol=1.0e-6)

    # Opt-in True collapses Group 1 & Group 2 independently on Row 0, skips Row 1 & Row 2!
    eff_on, ch_on, _, cnt_on = apply_root_agari_and_twin_gate_np(
        lg, desc, lc, tok, collapse_red5_dominated=True
    )
    assert ch_on.tolist() == [1, 0, 0]
    assert cnt_on.tolist() == [3, 5, 2]
    assert float(eff_on[0, 0]) <= -1.0e20 and float(eff_on[0, 3]) <= -1.0e20
    assert math.isclose(float(eff_on[0, 1]), float(np.logaddexp(2.0, 1.8)), abs_tol=1.0e-5)
    assert math.isclose(float(eff_on[0, 4]), float(np.logaddexp(0.5, 0.4)), abs_tol=1.0e-5)
    assert math.isclose(float(eff_on[1, 0]), 2.0, abs_tol=1.0e-6)
    assert math.isclose(float(eff_on[2, 0]), 2.0, abs_tol=1.0e-6)

    # Verify summary dict emits the new Wave-18 config flags.
    cfg_w18 = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        stratify_defensive=True,
        collapse_red5_dominated=True,
    )
    summ = build_v8_summary_dict(
        {"arena_pl_raw": 0.0},
        V8SearchTelemetry().to_dict(),
        cfg_w18,
        vgrp_path=Path("vgrp.bin"),
        portfolio_paths=("a.st",),
        infonce_use_physics=False,
        b2_bias=0.0,
    )
    assert summ["search_stratify_defensive"] is True
    assert summ["search_collapse_red5_dominated"] is True


def test_wave20_safebayes_ess_floor_and_policy_only_sb_jit() -> None:
    """Verify Wave-20 P0-1 SafeBayes ESS-floor fixes and P1-2 policy-only sb_actor_fn dispatch."""
    k_prop, k_target = 192, 64
    wv = np.ones((3, k_prop), dtype=np.uint8)
    hrm = np.ones((3,), dtype=np.uint8)

    # 1) P0-1a: Never disable SafeBayes when it preserves or INCREASES ESS (even if ess_lo < floor).
    base_inc = np.full((3, k_prop), -20.0, dtype=np.float64)
    base_inc[:, 0] = 6.0  # Single dominant world => ess_lo ~ 1.02/192 << eff_floor
    base_inc[:, 1:6] = 0.0
    lls_inc = np.full((3, k_prop), -20.0, dtype=np.float64)
    # Penalizes the spike world, broadening across worlds 0..5 -> ess_hi ~ 6/192 (< 16/192).
    lls_inc[:, 0] = -17.0
    lls_inc[:, 1:6] = 0.0
    _, _, _, ess_inc_0 = safebayes_temper_weights_np(
        base_inc[:1], lls_inc[:1], wv[:1], hrm[:1], eta=0.0, ess_floor=0.25, target_k_worlds=0
    )
    for tk in (0, k_target):
        _, w_inc, eta_inc, ess_inc = safebayes_temper_weights_np(
            base_inc[:1], lls_inc[:1], wv[:1], hrm[:1], eta=0.35, ess_floor=0.25, target_k_worlds=tk
        )
        assert math.isclose(float(eta_inc[0]), 0.35, abs_tol=1.0e-12)
        assert float(ess_inc[0]) > float(ess_inc_0[0])
        assert float(ess_inc[0]) > 5.0 / float(k_prop)
        assert float(w_inc[0, 1]) > float(w_inc[0, 10])

    # 2) P0-1b: Sharp InfoNCE root (target_k_worlds=64, ess_lo = 12/192 < 16/192) uses relative
    #    floor max(2/192, 0.5 * ess_lo) = 6/192 instead of clamping e_star to 0.0!
    base_sharp = np.full((3, k_prop), -20.0, dtype=np.float64)
    base_sharp[0, :12] = 0.0  # ess_lo = 12/192 < 16/192
    base_sharp[1, :12] = 0.0  # ess_lo = 12/192 < 16/192
    base_sharp[2, 0] = 8.0  # Already collapsed: ess_lo ~ 1.0/192 <= 2/192 hard floor
    lls_sharp = np.full((3, k_prop), math.log(1.0e-4 + 0.005), dtype=np.float64)
    lls_sharp[0, :8] = math.log(1.0e-4 + 0.85)  # ess_hi ~ 8/192 >= 6/192 -> accepts full eta!
    lls_sharp[1, :3] = math.log(1.0e-4 + 0.85)  # ess_hi ~ 3/192 < 6/192 -> bisects to ~6/192!
    lls_sharp[2, :2] = math.log(1.0e-4 + 0.85)  # ess_hi < ess_lo <= 2/192 -> stays clamped at 0.0!
    _, w_sh, eta_sh, ess_sh = safebayes_temper_weights_np(
        base_sharp, lls_sharp, wv, hrm, eta=1.0, ess_floor=0.25, target_k_worlds=k_target
    )
    assert math.isclose(float(eta_sh[0]), 1.0, abs_tol=1.0e-12)
    assert float(ess_sh[0]) * k_prop >= 6.0
    assert float(np.mean(w_sh[0, :8])) > 10.0 * float(np.mean(w_sh[0, 8:12]))

    assert 0.0 < float(eta_sh[1]) < 1.0
    assert 6.0 <= float(ess_sh[1]) * k_prop < 6.5
    assert float(np.mean(w_sh[1, :3])) > 2.0 * float(np.mean(w_sh[1, 3:12]))

    assert float(eta_sh[2]) == 0.0

    # 3) P1-2: sample_hard_worlds dispatches SafeBayes to sb_actor_fn (not root_actor_fn) when set.
    class _SbDispMext:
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

        def encode_safebayes_riichi_batch(self, *_a: Any) -> dict[str, Any]:
            return {
                "n_items": 4,
                "tok_pad128_u16": np.zeros((4, 39, 128), dtype=np.uint16),
                "events_u32": np.zeros((4, 72), dtype=np.uint32),
                "event_lens": np.zeros((4,), dtype=np.int32),
                "desc_bk": np.zeros((4, 32, 16), dtype=np.int8),
                "legal_counts": np.full((4,), 2, dtype=np.int32),
                "item_g": np.zeros((4,), dtype=np.int32),
                "item_k": np.arange(4, dtype=np.int32),
                "target_c_idx": np.zeros((4,), dtype=np.int32),
                "has_riichi_mask": np.array([1], dtype=np.uint8),
                "post_tR_furiten_pen": np.zeros((1, 4), dtype=np.float32),
            }

    calls: list[str] = []

    def _root_fn(tok: np.ndarray, *_a: Any) -> dict[str, Any]:
        calls.append("root")
        return {"action_logits": np.zeros((int(tok.shape[0]), 32), dtype=np.float32)}

    def _sb_fn(tok: np.ndarray, *_a: Any) -> dict[str, Any]:
        calls.append("sb")
        return {"action_logits": np.zeros((int(tok.shape[0]), 32), dtype=np.float32)}

    cfg_sb = V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", k_worlds=4, safebayes_eta=0.35)
    sample_hard_worlds(
        cfg=cfg_sb,
        mext=_SbDispMext(),
        sp=None,
        telemetry=V8SearchTelemetry(),
        b2_logit_bias=0.0,
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=[b"S0"],
        tok_h=np.zeros((1, 39, 128), dtype=np.uint16),
        b1_h=None,
        b2_h=None,
        enc_h=None,
        seed_u64=1,
        snaps_bytes=np.zeros((1, 4, 16), dtype=np.uint8),
        snap_mask=np.array([1], dtype=np.uint8),
        root_actor_fn=_root_fn,
        sb_actor_fn=_sb_fn,
        hero_buckets=(4,),
    )
    assert calls == ["sb"]

    # Default sb_actor_fn=None falls back cleanly to root_actor_fn.
    calls.clear()
    sample_hard_worlds(
        cfg=cfg_sb,
        mext=_SbDispMext(),
        sp=None,
        telemetry=V8SearchTelemetry(),
        b2_logit_bias=0.0,
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=[b"S0"],
        tok_h=np.zeros((1, 39, 128), dtype=np.uint16),
        b1_h=None,
        b2_h=None,
        enc_h=None,
        seed_u64=1,
        snaps_bytes=np.zeros((1, 4, 16), dtype=np.uint8),
        snap_mask=np.array([1], dtype=np.uint8),
        root_actor_fn=_root_fn,
        hero_buckets=(4,),
    )
    assert calls == ["root"]

    # make_sb_actor_wrapper uses models.sb_actor_jit (not root_jit).
    jit_hits: list[str] = []
    fake_mod = types.SimpleNamespace(
        hero_meta={},
        b2_is_nwm=False,
        hero_fwd_p="hp",
        sharding=None,
        root_jit=lambda *_a: jit_hits.append("root") or {"action_logits": np.zeros((2, 32))},
        sb_actor_jit=lambda *_a: jit_hits.append("sb") or {"action_logits": np.zeros((2, 32))},
    )
    fake_jax = types.SimpleNamespace(device_put=lambda x, _sh: x)
    with patch.dict(sys.modules, {"jax": fake_jax}):
        sb_wrap = make_sb_actor_wrapper(fake_mod)  # type: ignore[arg-type]
        out_sb = sb_wrap(
            np.zeros((2, 39, 128), dtype=np.uint16),
            np.zeros((2, 72), dtype=np.uint32),
            np.zeros((2,), dtype=np.int32),
            np.zeros((2, 32, 16), dtype=np.int8),
            np.ones((2,), dtype=np.int32),
            None,
            None,
        )
    assert jit_hits == ["sb"] and "action_logits" in out_sb


def test_wave22_safebayes_nonfinite_lls_masked_to_neginf_and_excluded_from_resample() -> None:
    """Verify non-finite lls/pre_tR_pen worlds on active SafeBayes roots map to -inf and 0 weight."""
    base = np.array(
        [
            [0.0, 0.5, 5.0, 5.0],
            [0.2, 5.0, 5.0, 5.0],
            [0.0, 1.0, 2.0, 3.0],
            [0.5, -0.5, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    lls = np.array(
        [
            [-0.2, -0.4, np.nan, np.inf],
            [-0.1, np.nan, np.inf, -np.inf],
            [np.nan, np.nan, np.inf, -np.inf],
            [np.nan, np.inf, -np.inf, 0.0],
        ],
        dtype=np.float64,
    )
    wv = np.ones((4, 4), dtype=np.uint8)
    hrm = np.array([1, 1, 1, 0], dtype=np.uint8)

    lw_out, w_out, eta_eff, ess_r = safebayes_temper_weights_np(
        base, lls, wv, hrm, eta=0.5, ess_floor=0.25
    )

    # Active root 0 (n_v=2): corrupted worlds 2 & 3 get -inf log_w and 0.0 posterior weight.
    assert bool(np.all(np.isfinite(lw_out[0, :2])))
    assert bool(np.all(np.isneginf(lw_out[0, 2:])))
    assert math.isclose(float(np.sum(w_out[0, :2])), 1.0, abs_tol=1.0e-12)
    assert float(w_out[0, 2]) == 0.0 and float(w_out[0, 3]) == 0.0

    # Active root 1 (n_v=1): single valid world 0 keeps finite log_w and weight 1.0; others -inf/0.
    assert math.isfinite(float(lw_out[1, 0]))
    assert bool(np.all(np.isneginf(lw_out[1, 1:])))
    assert float(w_out[1, 0]) == 1.0 and float(np.sum(w_out[1, 1:])) == 0.0

    # Active root 2 (n_v=0): all -inf log_w, zero weights, zero ess_ratio, zero NaNs.
    assert bool(np.all(np.isneginf(lw_out[2])))
    assert bool(np.all(w_out[2] == 0.0))
    assert float(eta_eff[2]) == 0.0 and float(ess_r[2]) == 0.0
    assert not bool(np.any(np.isnan(lw_out))) and not bool(np.any(np.isnan(w_out)))

    # Non-active root 3 (hrm=0): base_log_w untouched even when lls has NaN/Inf.
    np.testing.assert_allclose(lw_out[3], base[3], atol=1.0e-12)
    assert math.isclose(float(np.sum(w_out[3])), 1.0, abs_tol=1.0e-12)

    # Downstream infonce_systematic_resample_np never re-includes corrupted worlds.
    world_ids = np.broadcast_to(np.arange(4, dtype=np.uint8)[None, :, None], (4, 4, 1)).copy()
    w_res, wv_res, ess_res = infonce_systematic_resample_np(
        world_ids, wv, lw_out, k_out=16, temp=1.0, seed=42
    )
    assert set(w_res[0, :, 0].tolist()).issubset({0, 1}) and bool(np.all(wv_res[0] == 1))
    assert set(w_res[1, :, 0].tolist()) == {0} and bool(np.all(wv_res[1] == 1))
    assert bool(np.all(wv_res[2] == 0)) and float(ess_res[2]) == 0.0
    assert not bool(np.any(np.isnan(ess_res)))

    # Non-finite pre_tR_pen on an active root is also masked to -inf and 0.0 weight.
    pre_pen = np.array([[0.0, -0.5, np.nan, 0.0]], dtype=np.float64)
    lw_p, w_p, _, _ = safebayes_temper_weights_np(
        np.array([[0.0, 0.0, 5.0, 0.0]], dtype=np.float64),
        np.array([[-0.2, -0.3, -0.1, -0.4]], dtype=np.float64),
        np.ones((1, 4), dtype=np.uint8),
        np.array([1], dtype=np.uint8),
        eta=0.5,
        ess_floor=0.25,
        pre_tR_pen=pre_pen,
    )
    assert bool(np.isneginf(lw_p[0, 2])) and float(w_p[0, 2]) == 0.0
    assert math.isclose(float(np.sum(w_p[0])), 1.0, abs_tol=1.0e-12)


def test_wave24_rank1_defaults_and_small_games_cohort_cap() -> None:
    """Verify Rank 1 defaults: cohort_batch=1024 for >=2048g, auto-cap for small games, threads=18."""
    import importlib.util

    runner_p = Path(_REPO_ROOT) / "v8" / "infra" / "run_v8_tpu_phase1_phase2.py"
    spec = importlib.util.spec_from_file_location("_v8_runner_w24", runner_p)
    assert spec is not None and spec.loader is not None
    runner_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner_mod)
    assert runner_mod._default_cohort_batch(8192) == 1024
    assert runner_mod._default_cohort_batch(2048) == 1024
    assert runner_mod._default_cohort_batch(1024) == 512
    assert runner_mod._default_cohort_batch(512) == 512

    parser = build_arg_parser()
    cfg_2k = V8SearchConfig(
        **vars(parser.parse_args(["--cand-ckpt", "a.st", "--opp-ckpt", "b.st"]))
    )
    assert cfg_2k.games == 2048 and cfg_2k.cohort_batch == 1024 and cfg_2k.num_threads == 18

    cfg_64 = V8SearchConfig(
        **vars(parser.parse_args(["--cand-ckpt", "a.st", "--opp-ckpt", "b.st", "--games", "64"]))
    )
    assert cfg_64.cohort_batch == 32 and cfg_64.num_threads == 18

    cfg_512 = V8SearchConfig(
        **vars(parser.parse_args(["--cand-ckpt", "a.st", "--opp-ckpt", "b.st", "--games", "512"]))
    )
    assert cfg_512.cohort_batch == 256

    cfg_override = V8SearchConfig(
        **vars(
            parser.parse_args(
                [
                    "--cand-ckpt",
                    "a.st",
                    "--opp-ckpt",
                    "b.st",
                    "--games",
                    "64",
                    "--cohort-batch",
                    "64",
                    "--num-threads",
                    "12",
                ]
            )
        )
    )
    assert cfg_override.cohort_batch == 64 and cfg_override.num_threads == 12


def test_wave24_rank2_s4w_segregation_and_cross_stage_overlap_parity() -> None:
    """Verify S4W wave segregation + cross-stage overlap is bit-exact and overlaps E1-S3 S1 || S4W S0."""
    bf1 = _f32_to_bf16_u16(1.0)
    buckets = (24, 48, 96, 128, 256, 384, 512)
    pub_splits = {b: (b, 2 * b) for b in buckets}

    # 1) Direct plan_model_grouped_crn_waves segregation invariants.
    n_roots = 12
    is_s4w = np.array([i in (2, 7, 10) for i in range(n_roots)], dtype=bool)
    cpos = [np.arange(4, dtype=np.int32) for _ in range(n_roots)]
    cact = [np.arange(4, dtype=np.int32) + 10 for _ in range(n_roots)]
    w_seg = plan_model_grouped_crn_waves(
        cpos, cact, 0, 32, num_models=3, wave_cap=512, buckets=buckets, is_s4w_hard=is_s4w
    )
    assert w_seg and any(not w.is_s4w for w in w_seg) and any(w.is_s4w for w in w_seg)
    seen_s4 = False
    for w in w_seg:
        if w.is_s4w:
            seen_s4 = True
            assert all(bool(is_s4w[int(r)]) for r in w.root_ids.tolist())
        else:
            assert not seen_s4, "e1_s3 waves must precede s4_west waves"
            assert all(not bool(is_s4w[int(r)]) for r in w.root_ids.tolist())

    # 2) End-to-end 4-slot engine parity + overlap proof across mixed, 0% S4W, 100% S4W,
    #    2-stage M=4, 3-stage M=5, ply-0 latch, seq_halving=False, and adaptive_k=True.
    class _MockExtPool:
        def get_hero_state_bytes_and_actions(
            self, cohort: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            del cohort
            n = int(slots.size)
            aids = np.tile(np.arange(32, dtype=np.int32)[None, :], (n, 1))
            return [f"S4W{i:04d}".encode() for i in range(n)], aids

    class _MockMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, sp: Any, sb_list: list[bytes], *args: Any, K: int, **kw: Any
        ) -> dict[str, Any]:
            del sp, args, kw
            g = len(sb_list)
            worlds = np.zeros((g, K, 4, 37), dtype=np.uint8)
            for r in range(g):
                for k in range(K):
                    worlds[r, k, 0, 0] = (r * 29 + k * 11 + 3) % 251
            return {
                "worlds_4x37": worlds,
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    class _S4WPool:
        def __init__(self, s4w_flags: np.ndarray, *, ply0_e1: bool = False) -> None:
            self.num_slots = 4
            self.slots: list[dict[str, Any]] = [{} for _ in range(4)]
            self.s4w_flags = np.asarray(s4w_flags, dtype=bool)
            self.ply0_e1 = bool(ply0_e1)
            self.events: list[tuple[str, bool, int]] = []  # (ev, is_s4w_wave, min_world_col)

        def load_stage2_wave_ragged(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            *,
            world_valid: Any = None,
            pair_max_ply: Any = None,
            src_kw: np.ndarray,
            copy_idx: np.ndarray,
            wave_seed: int = 1,
            payoff: Any = None,
            active_bucket: int = 0,
            auto_step_forced: bool = False,
        ) -> int:
            del sb_w, world_valid, pair_max_ply, wave_seed, payoff, auto_step_forced
            k_w = int(w_arr.shape[1])
            n_pairs = int(pair_cand_act_id.size)
            n_lanes = n_pairs * k_w
            lane_sig = np.empty((n_lanes,), dtype=np.int32)
            lane_kw = np.empty((n_lanes,), dtype=np.int32)
            lane_root = np.empty((n_lanes,), dtype=np.int32)
            lane_cand = np.empty((n_lanes,), dtype=np.int32)
            for p_i in range(n_pairs):
                rl = int(pair_root_local[p_i])
                sl = slice(p_i * k_w, (p_i + 1) * k_w)
                lane_sig[sl] = w_arr[rl, :, 0, 0].astype(np.int32)
                lane_kw[sl] = src_kw[rl]
                lane_root[sl] = (copy_idx[rl] >> 18) & 0xFFF
                lane_cand[sl] = int(pair_cand_act_id[p_i])
            lane_is_s4w = self.s4w_flags[lane_root]
            # E1-S3 roots finish in 2 plies (or 0 in ply0 test); S4W roots drain 10 plies.
            latch_at = np.where(lane_is_s4w, 10, 0 if self.ply0_e1 else 2).astype(np.int32)
            win_cand = (lane_root % 3) + 1  # varies per root across cands 1, 2, 3
            base_u = (
                np.where(lane_cand == win_cand, 0.45, 0.05 * lane_cand.astype(np.float64))
                + 0.002 * lane_sig.astype(np.float64)
                + 0.0007 * lane_kw.astype(np.float64)
            )
            active = (latch_at > 0).astype(np.uint8)
            latched = (latch_at == 0).astype(np.uint8)
            leaf_util = np.where(latched > 0, base_u, 0.0).astype(np.float32)
            wave_is_s4w = bool(np.all(lane_is_s4w))
            min_kw = int(np.min(lane_kw))
            self.events.append(("load", wave_is_s4w, min_kw))
            self.slots[sid] = {
                "active": active,
                "latched": latched,
                "leaf_util": leaf_util,
                "base_u": base_u,
                "acc": np.zeros((n_lanes,), dtype=np.float64),
                "lane_kw": lane_kw,
                "lane_root": lane_root,
                "lane_cand": lane_cand,
                "latch_at": latch_at,
                "init_bucket": int(active_bucket),
                "wave_is_s4w": wave_is_s4w,
                "min_kw": min_kw,
                "ply": 0,
            }
            n_act = int(np.sum(active > 0))
            if n_act == 0:
                self.events.append(("done", wave_is_s4w, min_kw))
            return n_act

        def _enc(self, st: dict[str, Any], ids: np.ndarray, bucket: int) -> np.ndarray:
            buf = np.zeros((2 * bucket,), dtype=np.uint32)
            tok = (
                st["lane_kw"][ids] * 17
                + st["lane_root"][ids] * 7
                + st["lane_cand"][ids] * 3
                + st["ply"]
            ).astype(np.uint32)
            buf[bucket : bucket + int(ids.size)] = tok
            return buf

        def pack_slot_flat_pub_u32(self, sid: int, bucket: int) -> np.ndarray:
            st = self.slots[sid]
            return self._enc(st, np.arange(st["active"].size, dtype=np.int32), bucket)

        def pack_slot_flat_pub_indexed_u32(
            self, sid: int, lane_ids: np.ndarray, bucket: int
        ) -> np.ndarray:
            return self._enc(self.slots[sid], lane_ids, bucket)

        def step_wave_and_pack_pub(
            self,
            sid: int,
            acts: np.ndarray,
            *,
            actions_are_cand_idx: bool = True,
            buckets: tuple[int, ...] = (),
            payoff: Any = None,
            auto_step_forced: bool = False,
        ) -> tuple[int, int, np.ndarray | None, np.ndarray | None]:
            del actions_are_cand_idx, payoff, auto_step_forced
            st = self.slots[sid]
            act_m = st["active"] > 0
            st["ply"] += 1
            ply = int(st["ply"])
            st["acc"] = np.where(act_m, st["acc"] + 0.005 * acts.astype(np.float64), st["acc"])
            now_l = act_m & (st["latch_at"] <= ply)
            st["active"][now_l] = 0
            st["latched"][now_l] = 1
            st["leaf_util"][now_l] = (st["base_u"][now_l] + st["acc"][now_l]).astype(np.float32)
            n_act = int(np.sum(st["active"] > 0))
            if n_act == 0:
                self.events.append(("done", bool(st["wave_is_s4w"]), int(st["min_kw"])))
                return (0, 0, None, None)
            b_s = pick_bucket(n_act, tuple(buckets))
            if b_s == st["init_bucket"]:
                return (n_act, b_s, None, self.pack_slot_flat_pub_u32(sid, b_s))
            act_ids = np.flatnonzero(st["active"] > 0).astype(np.int32)
            return (n_act, b_s, act_ids, self._enc(st, act_ids, b_s))

        def eval_open_leaves_vgrp(self, sid: int, payoff: Any = None) -> int:
            del payoff
            st = self.slots[sid]
            op = st["active"] > 0
            st["leaf_util"][op] = (st["base_u"][op] + st["acc"][op]).astype(np.float32)
            return int(np.sum(op))

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    def _make_jit(m_id: int) -> dict[int, Any]:
        def _fn(inf_p: Any, flat_u32: np.ndarray) -> np.ndarray:
            del inf_p
            b_h = int(flat_u32.size) // 2
            tail_u32 = flat_u32[b_h:]
            return ((tail_u32.astype(np.int32) + m_id * 5) % 9).astype(np.int32)

        return dict.fromkeys(buckets, _fn)

    def _run_case(
        s4w_flags: np.ndarray,
        *,
        shortlist_m: int = 4,
        seq_halving: bool = True,
        adaptive_k: bool = False,
        disable_seg: bool = False,
        ply0_e1: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any], _S4WPool]:
        n_r = int(s4w_flags.size)
        tok = np.zeros((n_r, 39, 128), dtype=np.uint16)
        if not disable_seg:
            for i in np.flatnonzero(s4w_flags).tolist():
                tok[i, TOK_MATCH_ROW, TOK_MATCH_COL_IS_SOUTH4_PLUS] = bf1
        assert detect_s4w_roots_np(tok).tolist() == (
            [False] * n_r if disable_seg else s4w_flags.tolist()
        )
        logits = np.full((n_r, 32), -9.0, dtype=np.float32)
        logits[:, :shortlist_m] = np.linspace(1.2, 0.8, shortlist_m, dtype=np.float32)
        prep = {
            "n_hero": n_r,
            "hero_tok_pad128_u16": tok,
            "hero_events_u32": np.zeros((n_r, 72), dtype=np.uint32),
            "hero_event_lens": np.zeros((n_r,), dtype=np.int32),
            "hero_desc_bk": np.zeros((n_r, 32, 16), dtype=np.int8),
            "hero_legal_counts": np.full((n_r,), shortlist_m, dtype=np.int32),
        }
        pool = _S4WPool(s4w_flags, ply0_e1=ply0_e1)
        cfg = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            rollout_ckpts="m0.st,m1.st,m2.st",
            k_worlds=32,
            shortlist_m=shortlist_m,
            tau=0.025,
            margin_thr=2.0,
            max_rollout_ply=16,
            seq_halving=seq_halving,
            adaptive_k=adaptive_k,
            adaptive_k_min=16,
        )
        eng = V8SearchEngine(
            cfg=cfg,
            mext=_MockMext(),
            eval_pool=_MockExtPool(),
            sp=pool,
            root_actor_fn=lambda *a: {
                "action_logits": logits,
                "b1_probs": np.full((n_r, 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((n_r, 3, 34), 0.1, dtype=np.float32),
            },
            portfolio_infer_params=("p0", "p1", "p2"),
            portfolio_rollout_jits=(_make_jit(0), _make_jit(1), _make_jit(2)),
            pub_splits=pub_splits,
            rollout_buckets=buckets,
            wave_cap=512,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=-math.log(4.0),
            is_cpu=True,
        )
        chosen = eng.select_cohort_actions(0, prep)
        return chosen, eng.telemetry.to_dict(), pool

    # Mixed E1-S3 + S4W with 2-stage SeqHalving (M=4): proves overlap AND bit-exact parity!
    act_ov, td_ov, pool_ov = _run_case(is_s4w, shortlist_m=4, seq_halving=True, disable_seg=False)
    act_ref, td_ref, _ = _run_case(is_s4w, shortlist_m=4, seq_halving=True, disable_seg=True)
    np.testing.assert_array_equal(act_ov, act_ref)
    for k in ("search_overrides", "latched_lanes", "total_lanes", "open_leaf_vgrp_evals"):
        assert td_ov[k] == td_ref[k], f"Mismatch {k}: {td_ov[k]} vs {td_ref[k]}"
    for k in ("crn_se", "jensen_gap", "ess_ratio", "latch_frac"):
        assert math.isclose(td_ov[k], td_ref[k], abs_tol=1.0e-12)
    # Cross-stage overlap proof: first E1-S3 Stage-1 wave (min_kw >= 16) loads BEFORE last S4W Stage-0 wave completes!
    e1_s1_loads = [
        i for i, (ev, s4, kw) in enumerate(pool_ov.events) if ev == "load" and not s4 and kw >= 16
    ]
    s4_s0_dones = [
        i for i, (ev, s4, kw) in enumerate(pool_ov.events) if ev == "done" and s4 and kw < 16
    ]
    assert e1_s1_loads and s4_s0_dones
    assert min(e1_s1_loads) < max(s4_s0_dones), (
        f"Expected E1-S3 S1 || S4W S0 overlap: {pool_ov.events}"
    )

    # 3-stage SeqHalving (M=5), ply-0 immediate latch, 0% S4W, 100% S4W, flat, and adaptive_k!
    for flags_c, m_c, sh_c, ak_c, p0_c in (
        (is_s4w, 5, True, False, False),
        (is_s4w, 4, True, False, True),
        (np.zeros((n_roots,), dtype=bool), 4, True, False, False),
        (np.ones((n_roots,), dtype=bool), 4, True, False, False),
        (is_s4w, 4, False, False, False),
        (is_s4w, 4, False, True, False),
    ):
        a1, t1, _ = _run_case(
            flags_c,
            shortlist_m=m_c,
            seq_halving=sh_c,
            adaptive_k=ak_c,
            disable_seg=False,
            ply0_e1=p0_c,
        )
        a2, t2, _ = _run_case(
            flags_c,
            shortlist_m=m_c,
            seq_halving=sh_c,
            adaptive_k=ak_c,
            disable_seg=True,
            ply0_e1=p0_c,
        )
        np.testing.assert_array_equal(a1, a2)
        assert t1["latched_lanes"] == t2["latched_lanes"] and t1["total_lanes"] == t2["total_lanes"]
        assert math.isclose(t1["crn_se"], t2["crn_se"], abs_tol=1.0e-12)


def test_wave24_rank3_tail_buckets_alignment_and_async_h2d_policy() -> None:
    """Verify (24, 48, 96) kernel-alignment invariants and live-slot async H2D gating."""
    import threading

    for b in (24, 48, 96):
        assert b in ROLLOUT_BUCKETS
        assert pick_bucket(b, ROLLOUT_BUCKETS) == b
        n_sb_raw = (b + 2) // 3
        assert b == n_sb_raw * 3, f"bucket {b} must pack 3-game SBs with zero waste"
        assert (n_sb_raw % 8) == 0, f"bucket {b} n_sb={n_sb_raw} must unlock Dual-512 (n_sb%8==0)"
        assert (b % 12) == 0, f"bucket {b} must divide stem_pack_3g bg=12 with zero tail tiles"
        assert ((b * 32) % 128) == 0, f"bucket {b} EditScorer n_cand={b * 32} must align to 128"
        assert ((b * 39 * 16) % 2) == 0 and ((b * 32 * 16) % 2) == 0

    # Verify _submit_flat runs tail bucket B=48 inline when _live_slots<=1 and async when >=2.
    main_tid = threading.get_ident()
    seen_tids: list[int] = []

    def _tail_jit(inf_p: Any, flat_u32: np.ndarray) -> np.ndarray:
        del inf_p
        seen_tids.append(threading.get_ident())
        return np.zeros((int(flat_u32.size) // 2,), dtype=np.int32)

    fake_jnp = types.ModuleType("jax.numpy")
    fake_jnp.bfloat16 = np.uint16  # type: ignore[attr-defined]
    fake_jax = types.ModuleType("jax")
    fake_jax.numpy = fake_jnp  # type: ignore[attr-defined]
    fake_jax.device_put = lambda x, sh: x  # type: ignore[attr-defined]

    cfg = V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st")
    with patch.dict(sys.modules, {"jax": fake_jax, "jax.numpy": fake_jnp}):
        eng = V8SearchEngine(
            cfg=cfg,
            mext=None,
            eval_pool=None,
            sp=types.SimpleNamespace(num_slots=4),
            root_actor_fn=lambda *a: {},
            portfolio_infer_params=("p0",),
            portfolio_rollout_jits=({48: _tail_jit},),
            pub_splits={48: (48, 96)},
            rollout_buckets=(48,),
            wave_cap=48,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding="fake_tpu_sharding",
            b2_logit_bias=-math.log(4.0),
            is_cpu=False,
        )
        try:
            eng._live_slots = 1
            r1 = eng._submit_flat(np.zeros((96,), dtype=np.uint32), 48, 0)
            assert not isinstance(r1, Future)
            assert seen_tids[-1] == main_tid

            eng._live_slots = 2
            r2 = eng._submit_flat(np.zeros((96,), dtype=np.uint32), 48, 0)
            assert isinstance(r2, Future)
            assert int(r2.result(timeout=5.0).size) == 48
            assert seen_tids[-1] != main_tid
        finally:
            eng.close()


def test_wave24_rank4_infonce_buckets_vectorized_threat_resample_and_concurrent_physics() -> None:
    """Verify INFONCE_G_BUCKETS, vectorized threat keys & resample parity, and SB || physics overlap."""
    import threading

    from hydra3_v8._runtime import _POP8, _TILE_ADJ_34, _bf16_u16_to_f32

    assert INFONCE_G_BUCKETS == (16, 32, 64, 128, 192, 256)

    # 1) Vectorized compute_world_threat_keys_np vs unvectorized reference formula.
    rng = np.random.default_rng(202604)
    g_sz, k_prop = 37, 48
    w = rng.integers(0, 3, size=(g_sz, k_prop, 4, 37), dtype=np.uint8)
    tok = np.zeros((g_sz, 39, 128), dtype=np.uint16)
    tok[:, :34, 0] = rng.choice([0, 0x3F80], size=(g_sz, 34)).astype(np.uint16)
    tok[:, :34, 7] = rng.choice([0, 0x3E80, 0x3F00], size=(g_sz, 34)).astype(np.uint16)
    tok[:, 35:38, TOK_SEAT_COL_RIICHI] = rng.choice([0, 0x3F80], size=(g_sz, 3)).astype(np.uint16)
    phys = rng.integers(0, 1 << 31, size=(g_sz, k_prop, 3, 4), dtype=np.uint32)
    cand_m = rng.choice([0.0, 1.0], size=(g_sz, 34)).astype(np.float32)

    def _ref_threat(
        w_in: np.ndarray, tok_in: np.ndarray, p_in: np.ndarray | None, cm_in: np.ndarray | None
    ) -> np.ndarray:
        hh = _bf16_u16_to_f32(tok_in[:, 0:34, 0])
        dm = _bf16_u16_to_f32(tok_in[:, 0:34, 7]) * np.float32(4.0)
        rii = (_bf16_u16_to_f32(tok_in[:, TOK_OPP_SEAT_SLICE, TOK_SEAT_COL_RIICHI]) > 0.5).astype(
            np.float32
        )
        sw = np.float32(1.0) + np.float32(2.0) * rii
        opp = w_in[:, :, :3, :]
        c34 = opp[:, :, :, :34].astype(np.float32)
        r5 = opp[:, :, :, 34:37].astype(np.float32)
        c34[:, :, :, 4] += r5[:, :, :, 0]
        c34[:, :, :, 13] += r5[:, :, :, 1]
        c34[:, :, :, 22] += r5[:, :, :, 2]
        od = np.einsum("gkos,gs->gko", c34, dm) + np.sum(r5, axis=-1)
        oc = np.sum(c34, axis=-1)
        hm = (hh > 0.5).astype(np.float32) + (0.0 if cm_in is None else np.float32(2.0) * cm_in)
        ov = np.einsum("gkos,gs->gko", c34, hm @ _TILE_ADJ_34)
        base = np.einsum("gko,go->gk", 1.5 * od + 0.25 * ov + 0.05 * oc, sw)
        if p_in is None:
            return base.astype(np.float32)
        w1, w2 = p_in[:, :, :, 1], p_in[:, :, :, 2]
        b32 = (np.uint32(1) << np.arange(32, dtype=np.uint32))[None, :]
        b2 = np.array([1, 2], dtype=np.uint32)[None, :]
        hb = (hh > 0.5).astype(np.uint32)
        hlo = np.bitwise_or.reduce(hb[:, :32] * b32, axis=-1)
        hhi = np.bitwise_or.reduce(hb[:, 32:34] * b2, axis=-1)
        rhi = (w2 >> np.uint32(2)) & np.uint32(3)

        def _pc(u: np.ndarray) -> np.ndarray:
            return (
                _POP8[u & np.uint32(0xFF)].astype(np.float32)
                + _POP8[(u >> np.uint32(8)) & np.uint32(0xFF)]
                + _POP8[(u >> np.uint32(16)) & np.uint32(0xFF)]
                + _POP8[(u >> np.uint32(24)) & np.uint32(0xFF)]
            )

        hhits = _pc(w1 & hlo[:, None, None]) + _POP8[rhi & hhi[:, None, None]]
        chits = np.zeros_like(hhits)
        if cm_in is not None:
            cb = (cm_in > 0.5).astype(np.uint32)
            clo = np.bitwise_or.reduce(cb[:, :32] * b32, axis=-1)
            chi = np.bitwise_or.reduce(cb[:, 32:34] * b2, axis=-1)
            chits = _pc(w1 & clo[:, None, None]) + _POP8[rhi & chi[:, None, None]]
        tenp = ((w2 >> np.uint32(4)) & np.uint32(1)).astype(np.float32)
        sh = ((w2 >> np.uint32(8)) & np.uint32(0xFF)).astype(np.float32)
        dr = ((w2 >> np.uint32(24)) & np.uint32(0xFF)).astype(np.float32)
        ps = 8.0 * chits + 3.0 * hhits + 2.0 * tenp - 0.5 * sh + 0.35 * dr + 1.5 * chits * dr
        return (np.einsum("gko,go->gk", ps, sw) + 0.05 * base).astype(np.float32)

    for p_arg, cm_arg in ((None, None), (None, cand_m), (phys, None), (phys, cand_m)):
        got = compute_world_threat_keys_np(w, tok, phys=p_arg, cand_tile_mask=cm_arg)
        ref = _ref_threat(w, tok, p_arg, cm_arg)
        np.testing.assert_allclose(got, ref, rtol=1.0e-5, atol=1.0e-3)

    # 2) Vectorized infonce_systematic_resample_np bit-exact match vs per-root loop reference,
    #    including arbitrary trailing shape (3, 4), uint32 dtype, NaNs, ties, empty rows, k_out > k_prop.
    def _ref_resample(
        w_in: np.ndarray,
        wv_in: np.ndarray,
        sc_in: np.ndarray,
        k_out: int,
        temp: float,
        seed: int,
        sort_keys: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        g_n, kp = int(w_in.shape[0]), int(w_in.shape[1])
        ko = max(1, int(k_out))
        wo = np.zeros((g_n, ko, *w_in.shape[2:]), dtype=w_in.dtype)
        wvo = np.zeros((g_n, ko), dtype=np.uint8)
        sc = np.asarray(sc_in, dtype=np.float64)
        valid = (wv_in > 0) & np.isfinite(sc)
        nv = np.sum(valid, axis=-1)
        scaled = np.where(valid, sc / max(float(temp), 1.0e-6), -1.0e30)
        mx = np.max(scaled, axis=-1, keepdims=True)
        ex = np.where(valid, np.exp(np.maximum(scaled - mx, -80.0)), 0.0)
        se = np.sum(ex, axis=-1, keepdims=True)
        pv = np.where(valid & (se > 1.0e-30), ex / np.maximum(se, 1.0e-30), 0.0)
        ess = np.where(
            nv > 0, (1.0 / np.maximum(np.sum(pv * pv, axis=-1), 1.0e-30)) / np.maximum(nv, 1), 0.0
        ).astype(np.float32)
        with np.errstate(over="ignore"):
            gi = np.arange(1, g_n + 1, dtype=np.uint64)
            z = np.uint64(int(seed) & ((1 << 64) - 1)) + gi * np.uint64(0x9E3779B97F4A7C15)
            z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            z = z ^ (z >> np.uint64(31))
            uf = (z >> np.uint64(11)).astype(np.float64) / float(1 << 53)
        phi2 = _van_der_corput_phi2_np(ko)
        ki = (
            None
            if sort_keys is None
            else np.nan_to_num(
                np.asarray(sort_keys, dtype=np.float64), nan=0.0, posinf=1.0e9, neginf=-1.0e9
            )
        )
        for g in range(g_n):
            vi = np.flatnonzero(valid[g])
            if vi.size == 0:
                wo[g, : min(ko, kp)] = w_in[g, : min(ko, kp)]
                continue
            if ki is not None:
                vi = vi[np.argsort(ki[g, vi], kind="stable")]
            pg = pv[g, vi]
            if float(np.sum(pg)) <= 1.0e-30:
                pg = np.full((vi.size,), 1.0 / float(vi.size), dtype=np.float64)
            cdf = np.cumsum(pg)
            cdf[-1] = 1.0
            ug = np.mod(uf[g] + phi2, 1.0)
            sel = np.clip(np.searchsorted(cdf, ug, side="right"), 0, vi.size - 1)
            wo[g] = w_in[g, vi[sel]]
            wvo[g] = 1
        return wo, wvo, ess

    wv = np.ones((g_sz, k_prop), dtype=np.uint8)
    wv[2, ::3] = 0
    wv[5, :] = 0  # all invalid row
    sc = rng.normal(0.0, 1.2, size=(g_sz, k_prop)).astype(np.float32)
    sc[4, 7] = np.nan
    sc[6, :] = -1.0e30  # forces uniform fallback check
    sk = rng.choice([0.0, 1.0, 2.0, np.nan, np.inf, -np.inf], size=(g_sz, k_prop))

    for payload, k_out_t, sk_arg in (
        (w, 16, None),
        (w, 16, sk),
        (phys, 20, sk),  # uint32 + trailing (3, 4)
        (phys[:, :6, 0, 0], 12, sk[:, :6]),  # 2D uint32 + k_out > k_prop
    ):
        kp_t = int(payload.shape[1])
        got_w, got_wv, got_e = infonce_systematic_resample_np(
            payload, wv[:, :kp_t], sc[:, :kp_t], k_out_t, 0.85, 91000, sort_keys=sk_arg
        )
        ref_w, ref_wv, ref_e = _ref_resample(
            payload, wv[:, :kp_t], sc[:, :kp_t], k_out_t, 0.85, 91000, sort_keys=sk_arg
        )
        assert got_w.dtype == payload.dtype and got_w.shape == ref_w.shape
        np.testing.assert_array_equal(got_w, ref_w)
        np.testing.assert_array_equal(got_wv, ref_wv)
        np.testing.assert_allclose(got_e, ref_e, atol=1.0e-7)

    # 3) Concurrent CPU physics || TPU SafeBayes overlap: zero WorkPool reentrancy + true overlap!
    sb_encode_done = threading.Event()
    phys_started = threading.Event()
    sb_infer_started = threading.Event()
    reentrancy_ok = [True]

    class _OverlapMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, sp: Any, sb_list: list[bytes], *a: Any, K: int, **kw: Any
        ) -> dict[str, Any]:
            del sp, a, kw
            g = len(sb_list)
            return {
                "worlds_4x37": np.ones((g, K, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

        def encode_safebayes_riichi_batch(
            self, sp: Any, sb_list: list[bytes], *a: Any
        ) -> dict[str, Any]:
            del sp, a
            g = len(sb_list)
            sb_encode_done.set()
            return {
                "n_items": 2,
                "has_riichi_mask": np.ones((g,), dtype=np.uint8),
                "post_tR_furiten_pen": np.zeros((g, 8), dtype=np.float32),
                "item_g": np.array([0, 0], dtype=np.int32),
                "item_k": np.array([0, 1], dtype=np.int32),
                "target_c_idx": np.array([0, 1], dtype=np.int32),
                "legal_counts": np.array([4, 4], dtype=np.int32),
                "tok_pad128_u16": np.zeros((2, 39, 128), dtype=np.uint16),
                "events_u32": np.zeros((2, 72), dtype=np.uint32),
                "event_lens": np.zeros((2,), dtype=np.int32),
                "desc_bk": np.zeros((2, 32, 16), dtype=np.int8),
            }

        def compute_world_physics_batch(
            self,
            sp: Any,
            sb_list: list[bytes],
            w_arr: np.ndarray,
            wv_arr: np.ndarray,
            use_red: bool,
        ) -> np.ndarray:
            del sp, sb_list, wv_arr, use_red
            if not sb_encode_done.is_set():
                reentrancy_ok[0] = False
            phys_started.set()
            sb_infer_started.wait(timeout=2.0)
            return np.full((w_arr.shape[0], w_arr.shape[1], 3, 4), 7, dtype=np.uint32)

    def _sb_actor(tok_c: np.ndarray, *a: Any) -> dict[str, Any]:
        del a
        sb_infer_started.set()
        assert phys_started.wait(timeout=2.0), (
            "CPU physics did not overlap with SafeBayes TPU forward!"
        )
        return {"action_logits": np.zeros((tok_c.shape[0], 32), dtype=np.float32)}

    ic_seen_phys: list[np.ndarray] = []

    def _ic_score(params: Any, enc: Any, w_p: np.ndarray, p_p: np.ndarray) -> np.ndarray:
        del params, enc
        ic_seen_phys.append(np.asarray(p_p, dtype=np.uint32))
        return np.zeros((w_p.shape[0], w_p.shape[1]), dtype=np.float32)

    fake_jnp = types.ModuleType("jax.numpy")
    fake_jnp.concatenate = lambda arrs, axis=0: np.concatenate(arrs, axis=axis)  # type: ignore[attr-defined]
    fake_jnp.repeat = lambda a, n, axis=0: np.repeat(a, n, axis=axis)  # type: ignore[attr-defined]
    fake_jax = types.ModuleType("jax")
    fake_jax.numpy = fake_jnp  # type: ignore[attr-defined]
    fake_jax.device_put = lambda x, sh: x  # type: ignore[attr-defined]
    fake_jax.device_get = lambda x: x  # type: ignore[attr-defined]

    cfg_ov = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=4,
        k_prop=8,
        safebayes_eta=0.5,
        infonce_ckpt="ic.st",
    )
    tel_ov = V8SearchTelemetry()
    with (
        patch.dict(sys.modules, {"jax": fake_jax, "jax.numpy": fake_jnp}),
        ThreadPoolExecutor(max_workers=1) as p_ex,
    ):
        w_out_ov, wv_out_ov, _ = sample_hard_worlds(
            cfg=cfg_ov,
            mext=_OverlapMext(),
            sp=None,
            telemetry=tel_ov,
            b2_logit_bias=0.0,
            infonce_score_fn=_ic_score,
            infonce_params={"p": 1},
            infonce_use_physics=True,
            sharding=None,
            sb_list=[b"R" * 16],
            tok_h=np.zeros((1, 39, 128), dtype=np.uint16),
            b1_h=None,
            b2_h=None,
            enc_h=np.zeros((1, 39, 128), dtype=np.float32),
            seed_u64=1234,
            snaps_bytes=np.zeros((1, 4, 8), dtype=np.uint8),
            snap_mask=np.ones((1,), dtype=np.uint8),
            root_actor_fn=_sb_actor,
            hero_buckets=(2,),
            phys_exec=p_ex,
        )
    assert reentrancy_ok[0] is True
    assert phys_started.is_set() and sb_infer_started.is_set()
    assert w_out_ov.shape == (1, 4, 4, 37) and bool(np.all(wv_out_ov == 1))
    assert ic_seen_phys and bool(np.all(ic_seen_phys[0][:1] == 7))


def test_wave24_rank5_ext_eval_pool_thread_cap() -> None:
    """Verify build_ext_eval_config caps ExtEvalPool num_threads at min(24, max(1, cfg.num_threads))."""
    ensure_tpu_import_path()
    for req_t, exp_t in (
        (32, 24),
        (24, 24),
        (18, 18),
        (16, 16),
        (8, 8),
        (6, 6),
        (4, 4),
        (2, 2),
        (1, 1),
    ):
        cfg = V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", num_threads=req_t)
        ext_cfg = build_ext_eval_config(cfg, "5m_clean", None, is_cpu=True)
        assert ext_cfg.num_threads == exp_t, f"req={req_t} -> got {ext_cfg.num_threads} != {exp_t}"


def _pack_phys_word_v8(
    can_win_faces: list[int],
    legal_ron_faces: list[int],
    *,
    tenpai: bool | None = None,
    opp_riichi: bool = False,
    dora_red: int = 1,
) -> np.ndarray:
    cw = 0
    for f in can_win_faces:
        cw |= 1 << int(f)
    lr = 0
    for f in legal_ron_faces:
        lr |= 1 << int(f)
    is_ten = (cw != 0) if tenpai is None else bool(tenpai)
    w0 = cw & 0xFFFFFFFF
    w1 = lr & 0xFFFFFFFF
    w2 = (
        ((cw >> 32) & 1)
        | (((cw >> 33) & 1) << 1)
        | (((lr >> 32) & 1) << 2)
        | (((lr >> 33) & 1) << 3)
        | ((1 << 4) if is_ten else 0)
        | ((1 << 7) if opp_riichi else 0)
        | ((min(max(int(dora_red), 0), 16) & 0xFF) << 24)
    )
    return np.array([w0, w1, w2, 0], dtype=np.uint32)


def test_wave27a_extract_dep_phys_6d_exact_bits_bounds_and_edges() -> None:
    """Verify extract_dep_phys_6d_np exact bit decoding (incl. faces 32/33), [0, 1] bounds & edges."""
    bf_quarter = np.uint16(0x3E80)  # bf16 0.25 (> 0.125 -> open meld)
    bf_one = np.uint16(0x3F80)  # bf16 1.0

    # G=2 roots, K=3 worlds.
    tok = np.zeros((2, 39, 128), dtype=np.uint16)
    # Root 0: opp 0 = Riichi (via phys bit 7), opp 1 = open meld (col 33 = 0.25), opp 2 = closed dama.
    tok[0, TOK_OPP_SEAT_SLICE.start + 1, TOK_SEAT_COL_OPEN_MELD_COUNT] = bf_quarter
    # Root 1: opp 0 = open (col 93 = 0.25), opp 1 = open (col 32 = 0.25), opp 2 = Riichi (tok col 26 = 1.0).
    tok[1, TOK_OPP_SEAT_SLICE.start + 0, TOK_SEAT_COL_MELD_COUNT] = bf_quarter
    tok[1, TOK_OPP_SEAT_SLICE.start + 1, TOK_SEAT_COL_MELD_COUNT_V71] = bf_quarter
    tok[1, TOK_OPP_SEAT_SLICE.start + 2, TOK_SEAT_COL_RIICHI_V71] = bf_one

    phys = np.zeros((2, 3, 3, 4), dtype=np.uint32)
    # Root 0, k=0:
    #   opp 0 (Riichi): 1-wait {33}, legal_ron {33}, dora_red=4 (Mangan+)
    #   opp 1 (Open): 3-wait {1, 2, 32}, legal_ron {32}, dora_red=3 (Mangan+)
    #   opp 2 (Closed non-Riichi dama): 2-wait {4, 5}, legal_ron {4}, dora_red=1
    phys[0, 0, 0] = _pack_phys_word_v8([33], [33], opp_riichi=True, dora_red=4)
    phys[0, 0, 1] = _pack_phys_word_v8([1, 2, 32], [32], opp_riichi=False, dora_red=3)
    phys[0, 0, 2] = _pack_phys_word_v8([4, 5], [4], opp_riichi=False, dora_red=1)
    # Root 0, k=1: zero tenpai, zero legal_ron -> all 6 features must be 0.0!
    # Root 0, k=2: opp 0 Riichi 4-wait {0, 1, 2, 3}, legal_ron {}, opp 2 dama 1-wait {10}, lr {10}, dora=2.
    phys[0, 2, 0] = _pack_phys_word_v8([0, 1, 2, 3], [], opp_riichi=True, dora_red=5)
    phys[0, 2, 2] = _pack_phys_word_v8([10], [10], opp_riichi=False, dora_red=2)

    # Root 1, k=0: 0 closed non-Riichi seats (2 open + 1 tok-Riichi -> f3 must be 0.0!).
    phys[1, 0, 0] = _pack_phys_word_v8([7], [7], opp_riichi=False, dora_red=3)
    phys[1, 0, 1] = _pack_phys_word_v8([8, 9], [], opp_riichi=False, dora_red=0)
    phys[1, 0, 2] = _pack_phys_word_v8([32], [32], opp_riichi=False, dora_red=3)

    cand_mask = np.zeros((2, 34), dtype=np.float32)
    cand_mask[0, 32] = 1.0  # Face 32 sits in w2 bit 2!
    cand_mask[1, 7] = 1.0

    f_with = extract_dep_phys_6d_np(phys, tok, cand_tile_mask=cand_mask)
    assert f_with.shape == (2, 3, 6) and f_with.dtype == np.float32
    assert float(np.min(f_with)) >= 0.0 and float(np.max(f_with)) <= 1.0

    # Root 0, k=0: 3 tenpai (1w, 3w, 2w) -> f0=1/3, f1=1/3; 1 open (lr=1) -> f2=1.0;
    #   1 dama (lr=1) -> f3=1.0; 2/3 seats have lr & dora>=3 -> f4=2/3; face 32 in lr -> f5=1.0.
    np.testing.assert_allclose(
        f_with[0, 0], [1.0 / 3.0, 1.0 / 3.0, 1.0, 1.0, 2.0 / 3.0, 1.0], atol=1.0e-6
    )
    # Root 0, k=1: zero tenpai edge case.
    np.testing.assert_allclose(f_with[0, 1], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], atol=1.0e-6)
    # Root 0, k=2: 2 tenpai (4w, 1w) -> f0=0.5, f1=0.5; 1 open (lr=0) -> f2=0.0;
    #   1 dama (lr=1) -> f3=1.0; 0/3 Mangan+ lr (opp0 has lr={}) -> f4=0.0; cand 32 not lr -> f5=0.0.
    np.testing.assert_allclose(f_with[0, 2], [0.5, 0.5, 0.0, 1.0, 0.0, 0.0], atol=1.0e-6)
    # Root 1, k=0: 3 tenpai (1w, 2w, 1w) -> f0=2/3, f1=0.0; 2 open (1 lr, 1 no lr) -> f2=0.5;
    #   0 closed non-Riichi seats (opp2 Riichi via tok col 26) -> f3=0.0; 2/3 Mangan+ lr -> f4=2/3;
    #   cand 7 is lr -> f5=1.0.
    np.testing.assert_allclose(
        f_with[1, 0], [2.0 / 3.0, 0.0, 0.5, 0.0, 2.0 / 3.0, 1.0], atol=1.0e-6
    )

    # cand_tile_mask=None sets f5=0.0 while keeping f0..f4 identical.
    f_none = extract_dep_phys_6d_np(phys, tok, cand_tile_mask=None)
    np.testing.assert_array_equal(f_none[:, :, :5], f_with[:, :, :5])
    assert float(np.max(np.abs(f_none[:, :, 5]))) == 0.0

    # Empty G=0 and K=0 edge cases.
    assert extract_dep_phys_6d_np(
        np.zeros((0, 4, 3, 4), dtype=np.uint32), np.zeros((0, 39, 128), dtype=np.uint16)
    ).shape == (0, 4, 6)
    assert extract_dep_phys_6d_np(
        np.zeros((2, 0, 3, 4), dtype=np.uint32), np.zeros((2, 39, 128), dtype=np.uint16)
    ).shape == (2, 0, 6)


def test_wave27a_apply_dep_phys_residual_noop_clamp_ess_guard_and_runtime_wiring() -> None:
    """Verify exact 0-byte no-op, [-1.5, 1.5] clamp, per-root ESS guard, and runtime wiring."""

    def _ess_r(lw_v: np.ndarray) -> float:
        z = lw_v - float(np.max(lw_v))
        ex = np.exp(np.maximum(z, -700.0))
        w = ex / float(np.sum(ex))
        return (1.0 / float(np.sum(w * w))) / float(lw_v.size)

    g_sz, k_sz = 4, 64
    rng = np.random.default_rng(2727)
    base_lw = rng.normal(0.0, 0.25, size=(g_sz, k_sz))
    # Root 1: already sharp (ess_0 < eff_floor=0.05) so floor_g must cap at ess_0!
    base_lw[1] = -8.0
    base_lw[1, 0] = 0.0
    base_lw[1, 1] = -0.5
    # Root 2: moderate base_lw with some invalid worlds.
    wv = np.ones((g_sz, k_sz), dtype=np.uint8)
    wv[2, 50:] = 0
    # Root 3: n_v = 2 small valid subset.
    wv[3, 2:] = 0
    base_lw[3, :2] = [0.0, 0.2]

    tok = np.zeros((g_sz, 39, 128), dtype=np.uint16)
    phys = np.zeros((g_sz, k_sz, 3, 4), dtype=np.uint32)
    # Give first 4 worlds strong f0=1, f4=1, f5=1; remaining worlds 0 -> huge contrast!
    for g in range(g_sz):
        for k in range(4):
            phys[g, k, 0] = _pack_phys_word_v8([4], [4], opp_riichi=True, dora_red=4)
        for k in range(4, k_sz):
            phys[g, k, 0] = _pack_phys_word_v8([1, 2, 3], [], opp_riichi=True, dora_red=0)
    cand_m = np.zeros((g_sz, 34), dtype=np.float32)
    cand_m[:, 4] = 1.0

    # 1) Exact 0-byte no-op when gamma is None, empty, or all zeros.
    assert apply_dep_phys_residual_np(base_lw, wv, None, tok, None) is base_lw
    assert apply_dep_phys_residual_np(base_lw, wv, None, tok, ()) is base_lw
    assert apply_dep_phys_residual_np(base_lw, wv, None, tok, (0.0,) * 6) is base_lw

    # 2) Exact [-1.5, 1.5] residual clamping when ESS guard is disabled (eff_floor=0.0, flat base
    #    where all valid worlds get identical shift -> ESS stays 1.0, c=1.0).
    phys_same = np.broadcast_to(phys[:1, :1], (1, 8, 3, 4)).copy()
    lw_flat = np.zeros((1, 8), dtype=np.float64)
    wv_flat = np.ones((1, 8), dtype=np.uint8)
    out_pos = apply_dep_phys_residual_np(
        lw_flat, wv_flat, phys_same, tok[:1], (10.0, 0.0, 0.0, 0.0, 10.0, 10.0), cand_m[:1]
    )
    np.testing.assert_allclose(out_pos, 1.5, atol=1.0e-12)
    out_neg = apply_dep_phys_residual_np(
        lw_flat, wv_flat, phys_same, tok[:1], (-10.0, 0.0, 0.0, 0.0, -10.0, -10.0), cand_m[:1]
    )
    np.testing.assert_allclose(out_neg, -1.5, atol=1.0e-12)

    # 3) Strict per-root ESS preservation under adversarial huge gamma!
    huge_gamma = (500.0, -500.0, 500.0, 500.0, 500.0, 500.0)
    out_adv = apply_dep_phys_residual_np(
        base_lw, wv, phys, tok, huge_gamma, cand_tile_mask=cand_m, eff_floor=0.05, clamp=1.5
    )
    for g in range(g_sz):
        vi = np.flatnonzero(wv[g] > 0)
        n_v = int(vi.size)
        ess_0 = _ess_r(base_lw[g, vi])
        ess_1 = _ess_r(out_adv[g, vi])
        floor_g = min(ess_0, max(2.0 / float(n_v), max(0.05, 0.85 * ess_0)))
        assert ess_1 >= floor_g - 1.0e-12, f"root {g}: ess={ess_1} < floor={floor_g} (ess0={ess_0})"
        # Max pointwise perturbation never exceeds clamp=1.5.
        assert float(np.max(np.abs(out_adv[g, vi] - base_lw[g, vi]))) <= 1.5 + 1.0e-12
    # Invalid worlds untouched.
    np.testing.assert_array_equal(out_adv[2, 50:], base_lw[2, 50:])
    # Sharp root 1 (ess_0 < 0.05) never worsened below ess_0!
    assert _ess_r(base_lw[1]) < 0.05
    assert _ess_r(out_adv[1]) >= _ess_r(base_lw[1]) - 1.0e-12

    # 4) Runtime wiring inside sample_hard_worlds: 0 physics calls when dep_phys_gamma=() and
    #    exact residual shift applied right before infonce_systematic_resample_np when enabled!
    phys_calls = [0]

    class _DepMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, sp: Any, sb_list: list[bytes], *a: Any, K: int, **kw: Any
        ) -> dict[str, Any]:
            del sp, a, kw
            g = len(sb_list)
            w = np.zeros((g, K, 4, 37), dtype=np.uint8)
            for k in range(K):
                w[:, k, 0, 0] = k
            return {
                "worlds_4x37": w,
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

        def compute_world_physics_batch(
            self, sp: Any, sb_list: list[bytes], w_arr: np.ndarray, *a: Any
        ) -> np.ndarray:
            del sp, sb_list, a
            phys_calls[0] += 1
            p_out = np.zeros((w_arr.shape[0], w_arr.shape[1], 3, 4), dtype=np.uint32)
            p_out[:, :4, 0] = _pack_phys_word_v8([4], [4], opp_riichi=True, dora_red=4)
            return p_out

    fake_jnp = types.ModuleType("jax.numpy")
    fake_jnp.concatenate = lambda arrs, axis=0: np.concatenate(arrs, axis=axis)  # type: ignore[attr-defined]
    fake_jnp.repeat = lambda a, n, axis=0: np.repeat(a, n, axis=axis)  # type: ignore[attr-defined]
    fake_jax = types.ModuleType("jax")
    fake_jax.numpy = fake_jnp  # type: ignore[attr-defined]
    fake_jax.device_put = lambda x, sh: x  # type: ignore[attr-defined]
    fake_jax.device_get = lambda x: x  # type: ignore[attr-defined]

    with patch.dict(sys.modules, {"jax": fake_jax, "jax.numpy": fake_jnp}):
        # With dep_phys_gamma=() and non-physics InfoNCE -> 0 calls to compute_world_physics_batch.
        cfg_off = V8SearchConfig(
            cand_ckpt="a.st", opp_ckpt="b.st", k_worlds=8, k_prop=16, infonce_ckpt="ic.st"
        )
        w_off, _, _ = sample_hard_worlds(
            cfg=cfg_off,
            mext=_DepMext(),
            sp=None,
            telemetry=V8SearchTelemetry(),
            b2_logit_bias=0.0,
            infonce_score_fn=lambda p, e, w: np.zeros((w.shape[0], w.shape[1]), dtype=np.float32),
            infonce_params={"p": 1},
            infonce_use_physics=False,
            sharding=None,
            sb_list=[b"R" * 16],
            tok_h=np.zeros((1, 39, 128), dtype=np.uint16),
            b1_h=None,
            b2_h=None,
            enc_h=np.zeros((1, 39, 64), dtype=np.float32),
            seed_u64=2701,
            cand_tile_mask=cand_m[:1],
        )
        assert phys_calls[0] == 0

        # With positive dep_phys_gamma on f0/f4/f5 -> physics computed & worlds 0..3 enriched!
        cfg_on = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=8,
            k_prop=16,
            infonce_ckpt="ic.st",
            dep_phys_gamma=(1.0, 0.0, 0.0, 0.0, 1.0, 1.0),
        )
        w_on, _, _ = sample_hard_worlds(
            cfg=cfg_on,
            mext=_DepMext(),
            sp=None,
            telemetry=V8SearchTelemetry(),
            b2_logit_bias=0.0,
            infonce_score_fn=lambda p, e, w: np.zeros((w.shape[0], w.shape[1]), dtype=np.float32),
            infonce_params={"p": 1},
            infonce_use_physics=False,
            sharding=None,
            sb_list=[b"R" * 16],
            tok_h=np.zeros((1, 39, 128), dtype=np.uint16),
            b1_h=None,
            b2_h=None,
            enc_h=np.zeros((1, 39, 64), dtype=np.float32),
            seed_u64=2701,
            cand_tile_mask=cand_m[:1],
        )
        assert phys_calls[0] == 1
        assert int(np.sum(w_on[0, :, 0, 0] < 4)) > int(np.sum(w_off[0, :, 0, 0] < 4))

    # Verify build_v8_summary_dict serializes search_dep_phys_gamma cleanly.
    s_dict = build_v8_summary_dict(
        {},
        V8SearchTelemetry().to_dict(),
        cfg_on,
        vgrp_path=Path("vgrp.bin"),
        portfolio_paths=("a.st",),
        infonce_use_physics=False,
        b2_bias=0.0,
    )
    assert s_dict["search_dep_phys_gamma"] == [1.0, 0.0, 0.0, 0.0, 1.0, 1.0]


def test_wave31a_merged_cohort_search_bit_exact_parity() -> None:
    """Verify bit-exact dual-cohort tail merging in V8SearchEngine + eval_ext_tpu + (32, 64) buckets."""
    ensure_tpu_import_path()
    from hydra3_tpu.ext import eval_ext_tpu as ext_mod

    # 1) Verify (32, 64) buckets in default_nn_buckets when cohort_batch >= 128.
    assert ext_mod.default_nn_buckets(1024, "mortal0308") == (
        32,
        64,
        128,
        256,
        384,
        512,
        640,
        1024,
    )
    assert ext_mod.default_nn_buckets(1024, "v72") == (32, 64, 128, 256, 384, 512, 576, 1024)
    assert ext_mod.default_nn_buckets(512, "v71") == (32, 64, 128, 256, 384, 512)
    assert ext_mod.default_nn_buckets(256, "mortal0308") == (32, 64, 128, 256)
    assert ext_mod.default_nn_buckets(128, "mortal0308") == (32, 64, 128)
    assert ext_mod.default_nn_buckets(64, "mortal0308") == (64,)
    assert ext_mod.default_nn_buckets(16, "mortal0308") == (16,)

    # 2) Bit-exact parity between 2 separate select_cohort_actions calls and 1
    #    select_merged_cohort_actions([(0, p0), (1, p1)]) call across flat, seq_halving, adaptive_k.
    bf1 = np.uint16(0x3F80)

    def _make_prep(n_h: int, b_h: int, seed_tag: int, s4w_rows: tuple[int, ...]) -> dict[str, Any]:
        tok = np.zeros((b_h, 39, 128), dtype=np.uint16)
        for i in range(n_h):
            tok[i, 0, 0] = np.uint16(seed_tag * 100 + i + 1)
            if i in s4w_rows:
                tok[i, TOK_MATCH_ROW, TOK_MATCH_COL_IS_OORASU] = bf1
        desc = np.full((b_h, 32, 16), -1, dtype=np.int8)
        for i in range(n_h):
            for c in range(5):
                desc[i, c, DESC_COL_KIND] = KIND_DISCARD
                desc[i, c, DESC_COL_PRIMARY_FACE] = (i * 5 + c + seed_tag) % 34
                desc[i, c, DESC_COL_PRIMARY_RED] = 0
        lc = np.ones((b_h,), dtype=np.int32)
        lc[:n_h] = 5
        return {
            "n_hero": n_h,
            "b_hero": b_h,
            "hero_tok_pad128_u16": tok,
            "hero_events_u32": np.zeros((b_h, 72), dtype=np.uint32),
            "hero_event_lens": np.zeros((b_h,), dtype=np.int32),
            "hero_desc_bk": desc,
            "hero_legal_counts": lc,
        }

    def _run_pair(*, seq_halving: bool, adaptive_k: bool) -> tuple[dict[str, Any], dict[str, Any]]:
        p0_t1 = _make_prep(n_h=5, b_h=16, seed_tag=1, s4w_rows=(1, 4))
        p1_t1 = _make_prep(n_h=4, b_h=16, seed_tag=2, s4w_rows=(0, 3))
        p0_t2 = _make_prep(n_h=3, b_h=16, seed_tag=3, s4w_rows=(2,))
        p1_t2 = _make_prep(n_h=6, b_h=16, seed_tag=4, s4w_rows=(1, 5))

        def _exec(merged: bool) -> dict[str, Any]:
            rec_worlds: dict[tuple[bytes, int], np.ndarray] = {}
            rec_crn: dict[tuple[int, int, int], tuple[int, float]] = {}
            root_calls = [0]
            wave_loads = [0]

            class _ParityExtPool:
                def get_hero_state_bytes_and_actions(
                    self, cohort: int, slots: np.ndarray
                ) -> tuple[list[bytes], np.ndarray]:
                    sb = [f"C{int(cohort)}_S{int(s):02d}".encode() for s in slots.tolist()]
                    aids = np.tile(np.arange(32, dtype=np.int32)[None, :], (len(sb), 1))
                    return sb, aids

            class _ParityMext:
                def sample_conserved_worlds_b1_b2_batch(
                    self,
                    sp: Any,
                    sb_list: list[bytes],
                    b1: Any,
                    b2: Any,
                    *,
                    K: int,
                    seed: int,
                    **kw: Any,
                ) -> dict[str, Any]:
                    del sp, b1, b2, kw
                    g = len(sb_list)
                    rng = np.random.default_rng(int(seed) & ((1 << 64) - 1))
                    w = rng.integers(0, 4, size=(g, K, 4, 37), dtype=np.uint8)
                    ll = rng.normal(0.0, 0.35, size=(g, K)).astype(np.float32)
                    for i, s_b in enumerate(sb_list):
                        rec_worlds[(s_b, int(seed))] = w[i].copy()
                    return {
                        "worlds_4x37": w,
                        "world_valid": np.ones((g, K), dtype=np.uint8),
                        "log_lik_delta": ll,
                        "raw_riichi_invalid": 0,
                    }

            class _ParitySearchPool:
                def __init__(self) -> None:
                    self.num_slots = 4
                    self.slots: list[dict[str, Any]] = [{} for _ in range(4)]

                def load_stage2_wave_ragged(
                    self,
                    sid: int,
                    sb_w: list[bytes],
                    w_arr: np.ndarray,
                    pair_root_local: np.ndarray,
                    pair_cand_act_id: np.ndarray,
                    **kw: Any,
                ) -> int:
                    wave_loads[0] += 1
                    k_w = int(w_arr.shape[1])
                    n_p = int(pair_cand_act_id.size)
                    n_l = n_p * k_w
                    src_kw = np.asarray(kw["src_kw"], dtype=np.int32)
                    copy_idx = np.asarray(kw["copy_idx"], dtype=np.int32)
                    w_seed = int(kw["wave_seed"])
                    lane_q = np.empty((n_l,), dtype=np.float32)
                    for p_i in range(n_p):
                        rl = int(pair_root_local[p_i])
                        ca = int(pair_cand_act_id[p_i])
                        sb_sum = sum(sb_w[rl])
                        for k_i in range(k_w):
                            cix = int(copy_idx[rl, k_i])
                            skw = int(src_kw[rl, k_i])
                            w_sig = int(np.sum(w_arr[rl, k_i, 0, :8], dtype=np.int64))
                            # Pure function of (cix, skw, w_seed, ca, w_sig, sb_sum) mirroring C++!
                            h = (
                                w_seed ^ (cix * 0x9E3779B9) ^ (skw * 0x85EBCA6B) ^ (ca * 2654435761)
                            ) & 0xFFFFFFFF
                            q_val = math.sin(
                                float(h % 10007) * 0.013 + float(w_sig) * 0.07
                            ) * 0.30 + (0.04 * float((ca + sb_sum) % 5))
                            rec_crn[(cix, ca, skw)] = (w_seed, q_val)
                            lane_q[p_i * k_w + k_i] = np.float32(q_val)
                    self.slots[sid] = {
                        "active": np.zeros((n_l,), dtype=np.uint8),
                        "latched": np.ones((n_l,), dtype=np.uint8),
                        "leaf_util": lane_q,
                    }
                    return 0

                def get_slot_views(self, sid: int) -> dict[str, Any]:
                    return self.slots[sid]

            def _root_fn(
                tok: np.ndarray,
                ev: np.ndarray,
                el: np.ndarray,
                db: np.ndarray,
                lc: np.ndarray,
                te: Any,
                cf: Any,
            ) -> dict[str, Any]:
                del ev, el, db, lc, te, cf
                root_calls[0] += 1
                b = int(tok.shape[0])
                lg = np.full((b, 32), -9.0, dtype=np.float32)
                for i in range(b):
                    tag = int(tok[i, 0, 0])
                    if tag > 0:
                        # Close top-4 logits so every real slot triggers search!
                        lg[i, :5] = [1.0 + 0.03 * (tag % 3), 0.95, 0.85, 0.72, 0.45]
                return {
                    "action_logits": lg,
                    "b1_probs": np.full((b, 4, 37), 0.25, dtype=np.float32),
                    "b2_wait_probs": np.full((b, 3, 34), 0.1, dtype=np.float32),
                }

            buckets = (32, 64, 128, 256, 512, 1024)
            jits = tuple(
                {b: (lambda *_a, _b=b: np.zeros((_b,), dtype=np.int32)) for b in buckets}
                for _ in range(3)
            )
            cfg = V8SearchConfig(
                cand_ckpt="a.st",
                opp_ckpt="b.st",
                rollout_ckpts="m0.st,m1.st,m2.st",
                seed=91000,
                k_worlds=32,
                shortlist_m=4,
                tau=0.025,
                margin_thr=2.0,
                seq_halving=seq_halving,
                adaptive_k=adaptive_k,
                adaptive_k_min=16,
            )
            eng = V8SearchEngine(
                cfg=cfg,
                mext=_ParityMext(),
                eval_pool=_ParityExtPool(),
                sp=_ParitySearchPool(),
                root_actor_fn=_root_fn,
                portfolio_infer_params=("p0", "p1", "p2"),
                portfolio_rollout_jits=jits,
                pub_splits={b: (b, 2 * b) for b in buckets},
                rollout_buckets=buckets,
                wave_cap=1024,
                u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
                sharding=None,
                b2_logit_bias=-math.log(4.0),
                is_cpu=True,
                hero_buckets=(16, 32, 64),
            )
            if merged:
                out_t1 = eng.select_merged_cohort_actions([(0, p0_t1), (1, p1_t1)])
                out_t2 = eng.select_merged_cohort_actions([(0, p0_t2), (1, p1_t2)])
            else:
                out_t1 = [eng.select_cohort_actions(0, p0_t1), eng.select_cohort_actions(1, p1_t1)]
                out_t2 = [eng.select_cohort_actions(0, p0_t2), eng.select_cohort_actions(1, p1_t2)]
            return {
                "actions": [a.tolist() for a in (*out_t1, *out_t2)],
                "worlds": rec_worlds,
                "crn": rec_crn,
                "root_calls": root_calls[0],
                "wave_loads": wave_loads[0],
                "tel": eng.telemetry.to_dict(),
            }

        return _exec(False), _exec(True)

    for sh_f, ak_f in ((False, False), (True, False), (False, True)):
        sep, mrg = _run_pair(seq_halving=sh_f, adaptive_k=ak_f)
        assert sep["actions"] == mrg["actions"], (
            f"Action mismatch for sh={sh_f}, ak={ak_f}: {sep['actions']} != {mrg['actions']}"
        )
        assert set(sep["worlds"].keys()) == set(mrg["worlds"].keys())
        for k_w, w_arr in sep["worlds"].items():
            np.testing.assert_array_equal(w_arr, mrg["worlds"][k_w])
        assert sep["crn"] == mrg["crn"], f"CRN seed/Q mismatch for sh={sh_f}, ak={ak_f}"
        # Verify strictly half root actor calls and strictly half rollout wave loads!
        assert sep["root_calls"] == 4 and mrg["root_calls"] == 2
        assert mrg["wave_loads"] == sep["wave_loads"] // 2
        for k_t in ("decision_turns", "hard_turns", "search_overrides", "ess_ratio", "jensen_gap"):
            assert math.isclose(
                float(sep["tel"][k_t]), float(mrg["tel"][k_t]), rel_tol=1.0e-12, abs_tol=1.0e-12
            )

    # Verify collision-free 31-bit CRN copy_idx encoding across cohorts, lanes, and ticks.
    seen_cix: set[int] = set()
    for c_i in (0, 1):
        for lane_i in (0, 1, 511, 1023):
            for seq_i in (1, 2, 1000):
                cid = _make_root_copy_id(c_i, lane_i, seq_i)
                assert 0 <= cid < (1 << 31)
                assert cid not in seen_cix
                seen_cix.add(cid)

    # 3) End-to-end eval_ext_tpu Dual-Cohort Lockstep Tail Merge parity (mortal0308 + Pass-2,
    #    v71 with axis-1 cand_words_u32, and v72 — both search selector and 0-ply).
    from hydra3_tpu.config import V72ModelConfig

    tiny_cfg = V72ModelConfig.from_preset("5m", is_priv_qcritic=False, wire_version=6)

    def _run_ext_tail(
        opp_t: str, use_selector: bool, enable_merge: bool
    ) -> tuple[list[tuple[int, Any, Any, Any]], int, int]:
        opp_calls = [0]
        p2_calls = [0]
        hero_calls = [0]
        step_log: list[tuple[int, Any, Any, Any]] = []

        class _TailMockPool:
            def __init__(self) -> None:
                self.batch_per_cohort = 32
                self.num_cohorts = 2
                self.packed_mortal = True
                self.ticks = [0, 0]
                self.last_n_p2 = [0, 0]

            def reset_ext_eval(self, **_kw: Any) -> None:
                self.ticks = [0, 0]
                self.last_n_p2 = [0, 0]

            def _prep(self, cohort: int) -> dict[str, Any]:
                t = self.ticks[cohort]
                # Cohort 0 runs 5 ticks, cohort 1 runs 4 ticks so cohort 1 finishes first and
                # cohort 0 must cleanly exit merged loop back to single-cohort drain!
                max_t = 5 if cohort == 0 else 4
                if t >= max_t:
                    return {"cohort_done": True, "n_hero": 0, "n_opp": 0, "n_alive": 0}
                # Tick 0: high n_alive (33 per cohort -> 66 > 2*32=64 search cap);
                # Ticks 1..max_t-1: n_alive drops to 6 per cohort (12 <= 64 -> enters tail merge!).
                n_alive = 33 if (t == 0 or not enable_merge) else 6
                n_h = 3 if t < 3 else (2 if cohort == 0 else 1)
                n_o = 3 if (cohort == 0 or t != 2) else 0
                b_s = 32
                tok = np.zeros((b_s, 39, 128), dtype=np.uint16)
                for i in range(n_h):
                    tok[i, 0, 0] = np.uint16((cohort + 1) * 100 + t * 10 + i + 1)
                d: dict[str, Any] = {
                    "cohort_done": False,
                    "n_alive": n_alive,
                    "n_hero": n_h,
                    "n_opp": n_o,
                    "b_hero": b_s,
                    "b_opp": b_s,
                    "hero_tok_pad128_u16": tok,
                    "hero_events_u32": np.zeros((b_s, 72), dtype=np.uint32),
                    "hero_event_lens": np.zeros((b_s,), dtype=np.int32),
                    "hero_desc_bk": np.full((b_s, 32, 16), -1, dtype=np.int8),
                    "hero_legal_counts": np.full((b_s,), 4, dtype=np.int32),
                }
                if n_o > 0:
                    if opp_t == "mortal0308":
                        ob = np.zeros((b_s, 34, 15), dtype=np.uint32)
                        oc = np.zeros((b_s, 34, 14), dtype=np.float32)
                        m46 = np.ones((b_s, 46), dtype=np.uint8)
                        for i in range(n_o):
                            ob[i, 0, 0] = np.uint32((cohort + 1) * 31 + t * 7 + i)
                        d["opp_obs_bin"] = ob
                        d["opp_obs_cont"] = oc
                        d["opp_mask46"] = m46
                    elif opp_t == "v71":
                        otok = np.zeros((b_s, 39, 64), dtype=np.uint16)
                        ocnd = np.zeros((b_s, 40, 16), dtype=np.int8)
                        ocw = np.zeros((4, b_s, 40), dtype=np.uint32)
                        for i in range(n_o):
                            otok[i, 0, 0] = np.uint16((cohort + 1) * 29 + t * 5 + i)
                            ocw[:, i, 0] = np.uint32((cohort + 1) * 100 + t * 10 + i)
                        d["opp_tokens"] = otok
                        d["opp_cands"] = ocnd
                        d["v71_cand_words_u32"] = ocw
                        d["opp_n_legal"] = np.full((b_s,), 4, dtype=np.int32)
                    else:
                        otok = np.zeros((b_s, 39, 128), dtype=np.uint16)
                        for i in range(n_o):
                            otok[i, 0, 0] = np.uint16((cohort + 1) * 23 + t * 3 + i)
                        d["opp_tok_pad128_u16"] = otok
                        d["opp_events_u32"] = np.zeros((b_s, 72), dtype=np.uint32)
                        d["opp_event_lens"] = np.zeros((b_s,), dtype=np.int32)
                        d["opp_desc_bk"] = np.full((b_s, 32, 16), -1, dtype=np.int8)
                        d["opp_legal_counts"] = np.full((b_s,), 4, dtype=np.int32)
                return d

            def prepare_cohort_initial(self, cohort: int, _hb: Any, _ob: Any) -> dict[str, Any]:
                return self._prep(cohort)

            def check_mortal_pass2(
                self, cohort: int, opp_act: np.ndarray, _p2b: Any
            ) -> dict[str, Any]:
                t = self.ticks[cohort]
                if t in (1, 2, 3) and opp_act.size > 0:
                    n_p2 = min(2, int(opp_act.size))
                    self.last_n_p2[cohort] = n_p2
                    ob = np.zeros((8, 34, 15), dtype=np.uint32)
                    oc = np.zeros((8, 34, 14), dtype=np.float32)
                    m46 = np.ones((8, 46), dtype=np.uint8)
                    for i in range(n_p2):
                        ob[i, 0, 0] = np.uint32(int(opp_act[i]) + 10 * (cohort + 1))
                    return {
                        "n_pass2": n_p2,
                        "b_pass2": 8,
                        "obs_bin": ob,
                        "obs_cont": oc,
                        "mask46": m46,
                    }
                self.last_n_p2[cohort] = 0
                return {"n_pass2": 0, "b_pass2": 0}

            def _step(
                self,
                cohort: int,
                h: np.ndarray | None,
                o: np.ndarray | None,
                p2: np.ndarray | None,
            ) -> dict[str, Any]:
                p_cur = self._prep(cohort)
                nh, no = int(p_cur["n_hero"]), int(p_cur["n_opp"])
                np2 = int(self.last_n_p2[cohort])
                self.last_n_p2[cohort] = 0
                h_rec = None if nh == 0 else np.asarray(h, dtype=np.int32)[:nh].tolist()
                o_rec = None if no == 0 else np.asarray(o, dtype=np.int32)[:no].tolist()
                p2_rec = (
                    None
                    if (p2 is None or np2 == 0)
                    else np.asarray(p2, dtype=np.int32).reshape(-1)[:np2].tolist()
                )
                step_log.append((cohort, h_rec, o_rec, p2_rec))
                self.ticks[cohort] += 1
                return self._prep(cohort)

            def step_and_prepare_mortal(
                self, c: int, h: Any, o: Any, p2: Any, _hb: Any, _ob: Any
            ) -> dict[str, Any]:
                return self._step(c, h, o, p2)

            def step_and_prepare_v71(
                self, c: int, h: Any, o: Any, _hb: Any, _ob: Any
            ) -> dict[str, Any]:
                return self._step(c, h, o, None)

            def step_and_prepare_v72(
                self, c: int, h: Any, o: Any, _hb: Any, _ob: Any
            ) -> dict[str, Any]:
                return self._step(c, h, o, None)

            def get_finished_quad_aivat_and_combat(self) -> dict[str, Any]:
                return {
                    "quads_1v3_p": np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
                    "quads_1v3_score": np.array([35000.0], dtype=np.float64),
                    "quads_1v3_cv": np.zeros((1, 20), dtype=np.float64),
                    "quads_3v1_p": np.empty((0, 4), dtype=np.float64),
                    "quads_3v1_score": np.empty((0,), dtype=np.float64),
                    "quads_3v1_cv": np.zeros((0, 20), dtype=np.float64),
                    "combat_1v3": np.zeros((15,), dtype=np.int64),
                    "combat_3v1": np.zeros((15,), dtype=np.int64),
                    "games_finished": 4,
                    "games_timed_out": 0,
                }

        class _TailOppAdapter:
            def __init__(self) -> None:
                self.opp_type = opp_t
                self.use_pallas = False
                self.use_packed_mortal = True
                self.opp_wire_version = 6
                self.opp_v72_cfg = None

            def warmup_buckets(self, _b: Any, _p2b: Any) -> None:
                return None

            def stage_to_device(self, prep: dict[str, Any], _is_cpu: bool) -> np.ndarray:
                if opp_t == "mortal0308":
                    return (np.asarray(prep["opp_obs_bin"])[:, 0, 0] % 46).astype(np.int32)
                if opp_t == "v71":
                    cw = np.asarray(prep["v71_cand_words_u32"])
                    assert cw.shape[0] == 4 and cw.shape[1] == int(prep["opp_tokens"].shape[0])
                    return ((np.asarray(prep["opp_tokens"])[:, 0, 0] + cw[0, :, 0]) % 32).astype(
                        np.int32
                    )
                return (np.asarray(prep["opp_tok_pad128_u16"])[:, 0, 0] % 32).astype(np.int32)

            def launch_staged(self, staged: np.ndarray) -> np.ndarray:
                opp_calls[0] += 1
                return staged

            def put_and_launch(self, prep: dict[str, Any], is_cpu: bool) -> np.ndarray:
                return self.launch_staged(self.stage_to_device(prep, is_cpu))

            def launch_mortal_p2(self, p2: dict[str, Any], _is_cpu: bool) -> np.ndarray:
                p2_calls[0] += 1
                return (np.asarray(p2["obs_bin"])[:, 0, 0] % 46).astype(np.int32)

        class _TailSelector:
            def __call__(self, _c: int, prep: dict[str, Any]) -> np.ndarray:
                hero_calls[0] += 1
                nh = int(prep["n_hero"])
                return (np.asarray(prep["hero_tok_pad128_u16"])[:nh, 0, 0] % 4).astype(np.int32)

            def select_merged_cohort_actions(
                self, cohort_preps: list[tuple[int, dict[str, Any]]]
            ) -> list[np.ndarray]:
                hero_calls[0] += 1
                return [
                    (np.asarray(p["hero_tok_pad128_u16"])[: int(p["n_hero"]), 0, 0] % 4).astype(
                        np.int32
                    )
                    for _, p in cohort_preps
                ]

        def _fake_hero_jit(_cfg: Any, _ops: Any, **_kw: Any) -> Any:
            def _run(_inf: Any, tok_flat: np.ndarray, *_rest: Any) -> np.ndarray:
                hero_calls[0] += 1
                tok3 = np.asarray(tok_flat).reshape(-1, 39, 128)
                return (tok3[:, 0, 0] % 4).astype(np.int32)

            return _run

        cfg_e = ext_mod.ExtEvalConfig(
            cand_ckpt="c.st",
            cand_arch="5m",
            opp_type=opp_t,
            opp_ckpt="",
            games=4,
            cohort_batch=32,
            nn_buckets=(8, 16, 32),
            p2_buckets=(8, 16),
            bidirectional=False,
            use_aivat=False,
            warmup_on_cpu=False,
        )
        mock_dev = types.SimpleNamespace(platform="cpu", device_kind="cpu")
        with (
            patch.object(ext_mod, "_resolve_v72_cfg_from_ckpt", return_value=tiny_cfg),
            patch.object(ext_mod, "_load_v72_infer_params", return_value=(tiny_cfg, {"tag": 0})),
            patch.object(ext_mod, "_make_v72_greedy_jit", side_effect=_fake_hero_jit),
            patch.object(ext_mod, "make_kernel_ops", return_value=({}, {})),
            patch.object(ext_mod.jax, "jit", side_effect=lambda fn, **_kw: fn),
            patch.object(ext_mod.jax, "device_put", side_effect=lambda x, *_a, **_kw: x),
            patch.object(ext_mod.jax, "device_get", side_effect=lambda x: x),
            patch.object(ext_mod.jax, "block_until_ready", side_effect=lambda x: x),
            patch.object(ext_mod.jax.sharding, "SingleDeviceSharding", side_effect=lambda d: d),
        ):
            ext_mod.evaluate_ext_tpu(
                cfg_e,
                pool=_TailMockPool(),
                opp_adapter_override=_TailOppAdapter(),
                device=mock_dev,
                hero_action_selector=_TailSelector() if use_selector else None,
            )
        # Group per cohort (order across cohorts differs in ping-pong vs lockstep, per-cohort must match 100%).
        per_c = {
            0: [row[1:] for row in step_log if row[0] == 0],
            1: [row[1:] for row in step_log if row[0] == 1],
        }
        return (
            [(0, per_c[0], p2_calls[0], 0), (1, per_c[1], 0, 0)],
            opp_calls[0],
            hero_calls[0],
        )

    for opp_t, use_selector in (
        ("mortal0308", True),
        ("mortal0308", False),
        ("v71", False),
        ("v72", True),
    ):
        unm_log, unm_opp, unm_hero = _run_ext_tail(opp_t, use_selector, False)
        mrg_log, mrg_opp, mrg_hero = _run_ext_tail(opp_t, use_selector, True)
        assert unm_log[0][1] == mrg_log[0][1], f"Cohort 0 actions diverged for {opp_t}"
        assert unm_log[1][1] == mrg_log[1][1], f"Cohort 1 actions diverged for {opp_t}"
        assert mrg_opp < unm_opp, f"Expected merged opp calls < unmerged ({mrg_opp} vs {unm_opp})"
        assert mrg_hero < unm_hero, (
            f"Expected merged hero calls < unmerged ({mrg_hero} vs {unm_hero})"
        )
        if opp_t == "mortal0308":
            # Merged lockstep ticks fire Pass-2 on BOTH cohorts in ONE merged TPU Pass-2 launch!
            assert mrg_log[0][2] < unm_log[0][2], (
                f"Expected merged Pass-2 calls < unmerged ({mrg_log[0][2]} vs {unm_log[0][2]})"
            )


def test_wave31a_oorasu_4th_must_push_kl_guard() -> None:
    """Verify detect_oorasu_4th_must_push_np and opt-in --oorasu-4th-kl-guard end-to-end."""
    bf1 = np.uint16(0x3F80)

    # 1) Exhaustive 8-state truth table for (is_s4w, hero_4th, is_sub30k) + overtime/south4_plus.
    tok8 = np.zeros((10, 39, 128), dtype=np.uint16)
    expected = []
    idx = 0
    for is_s4w in (False, True):
        for is_4th in (False, True):
            for is_sub30k in (False, True):
                if is_s4w:
                    tok8[idx, TOK_MATCH_ROW, TOK_MATCH_COL_IS_OORASU] = bf1
                if is_4th:
                    tok8[idx, TOK_HERO_SEAT_ROW, TOK_SEAT_COL_RANK_4TH] = bf1
                if is_sub30k:
                    tok8[idx, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU_SUB30K] = bf1
                expected.append(is_s4w and is_4th and (not is_sub30k))
                idx += 1
    # Row 8: overtime + hero_4th + ~sub30k -> True; Row 9: south4_plus + hero_4th + ~sub30k -> True.
    tok8[8, TOK_MATCH_ROW, TOK_MATCH_COL_IS_OVERTIME] = bf1
    tok8[8, TOK_HERO_SEAT_ROW, TOK_SEAT_COL_RANK_4TH] = bf1
    expected.append(True)
    tok8[9, TOK_MATCH_ROW, TOK_MATCH_COL_IS_SOUTH4_PLUS] = bf1
    tok8[9, TOK_HERO_SEAT_ROW, TOK_SEAT_COL_RANK_4TH] = bf1
    expected.append(True)

    got_mask = detect_oorasu_4th_must_push_np(tok8)
    assert got_mask.dtype == bool and got_mask.tolist() == expected
    assert detect_oorasu_4th_must_push_np(np.zeros((0, 39, 128), dtype=np.uint16)).shape == (0,)
    assert detect_oorasu_4th_must_push_np(np.zeros((2, 39, 64), dtype=np.uint16)).tolist() == [
        False,
        False,
    ]

    # 2) apply_prior_kl_floor_np with skip_floor=True vs False.
    raw_lp = np.array([-0.10, -8.10], dtype=np.float64)
    np.testing.assert_allclose(
        apply_prior_kl_floor_np(raw_lp, -3.0, skip_floor=False), [0.0, -3.0], atol=1.0e-12
    )
    np.testing.assert_allclose(
        apply_prior_kl_floor_np(raw_lp, -3.0, skip_floor=True), [0.0, -8.0], atol=1.0e-12
    )

    # 3) End-to-end V8SearchEngine check on 4 roots:
    #    - Root 0: Oorasu 4th must-push (is_oorasu=1, hero_4th=1, sub30k=0)
    #    - Root 1: E1-S3 (is_oorasu=0, hero_4th=1, sub30k=0)
    #    - Root 2: Oorasu 1st-3rd (is_oorasu=1, hero_4th=0, sub30k=0)
    #    - Root 3: Oorasu 4th sub30k West-entry (is_oorasu=1, hero_4th=1, sub30k=1)
    #    All 4 have an opponent Riichi + injected safe fold (cand 2) at delta_log_pi = -8.0 nats!
    #    With tau=0.025:
    #      - Unclamped anti-fold barrier: 0.025 * (-8.0) = -0.200 (-24 PL120)
    #      - Clamped prior_kl_floor=-3.0: 0.025 * (-3.0) = -0.075 (-9 PL120)
    #    Set Q(fold) - Q(push) = +0.120 (+14.4 PL120):
    #      - Clamped -> +0.120 - 0.075 = +0.045 > 0 -> overrides to fold (slot 2)!
    #      - Unclamped -> +0.120 - 0.200 = -0.080 < 0 -> preserves push (slot 0)!
    tok4 = np.zeros((4, 39, 128), dtype=np.uint16)
    # Opponent 0 in Riichi on all 4 roots + face 27 genbutsu against opp 0.
    tok4[:, TOK_OPP_SEAT_SLICE.start + 0, TOK_SEAT_COL_RIICHI] = bf1
    tok4[:, 27, 28] = bf1  # genbutsu col 28 for opp 0
    # Root 0: Oorasu 4th must-push
    tok4[0, TOK_MATCH_ROW, TOK_MATCH_COL_IS_OORASU] = bf1
    tok4[0, TOK_HERO_SEAT_ROW, TOK_SEAT_COL_RANK_4TH] = bf1
    # Root 1: E1-S3 4th
    tok4[1, TOK_HERO_SEAT_ROW, TOK_SEAT_COL_RANK_4TH] = bf1
    # Root 2: Oorasu 1st-3rd (rank_4th = 0)
    tok4[2, TOK_MATCH_ROW, TOK_MATCH_COL_IS_OORASU] = bf1
    # Root 3: Oorasu 4th sub30k West-entry
    tok4[3, TOK_MATCH_ROW, TOK_MATCH_COL_IS_OORASU] = bf1
    tok4[3, TOK_HERO_SEAT_ROW, TOK_SEAT_COL_RANK_4TH] = bf1
    tok4[3, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU_SUB30K] = bf1

    desc4 = np.full((4, 32, 16), -1, dtype=np.int8)
    for r in range(4):
        desc4[r, 0, DESC_COL_KIND] = KIND_DISCARD
        desc4[r, 0, DESC_COL_PRIMARY_FACE] = 4  # push tile (non-genbutsu)
        desc4[r, 1, DESC_COL_KIND] = KIND_DISCARD
        desc4[r, 1, DESC_COL_PRIMARY_FACE] = 5  # second push tile (non-genbutsu)
        desc4[r, 2, DESC_COL_KIND] = KIND_DISCARD
        desc4[r, 2, DESC_COL_PRIMARY_FACE] = 27  # safe genbutsu fold tile
    lc4 = np.full((4,), 3, dtype=np.int32)
    lg4 = np.full((4, 32), -30.0, dtype=np.float32)
    lg4[:, 0] = 0.0
    lg4[:, 1] = -0.5  # margin = 0.5 < margin_thr=2.0 -> hard turn
    lg4[:, 2] = -8.0  # rare fold injected via inject_safe_shortlist=True

    prep4 = {
        "n_hero": 4,
        "hero_tok_pad128_u16": tok4,
        "hero_events_u32": np.zeros((4, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((4,), dtype=np.int32),
        "hero_desc_bk": desc4,
        "hero_legal_counts": lc4,
    }

    class _GuardExtPool:
        def get_hero_state_bytes_and_actions(
            self, cohort: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            del cohort
            n = int(slots.size)
            aids = np.tile(np.arange(32, dtype=np.int32)[None, :], (n, 1))
            return [b"G" * 16 for _ in range(n)], aids

    class _GuardMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, sp: Any, sb_list: list[bytes], *a: Any, K: int, **kw: Any
        ) -> dict[str, Any]:
            del sp, a, kw
            g = len(sb_list)
            return {
                "worlds_4x37": np.zeros((g, K, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    class _GuardSearchPool:
        def __init__(self) -> None:
            self.num_slots = 2
            self.slots: list[dict[str, Any]] = [{}, {}]

        def load_stage2_wave_ragged(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            del sb_w, pair_root_local, kw
            k_w = int(w_arr.shape[1])
            act_l = np.repeat(pair_cand_act_id, k_w)
            # Safe fold (act 2) has Q = +0.12 over push (act 0, Q = 0.00); act 1 has Q = -0.10.
            lu = np.where(act_l == 2, 0.12, np.where(act_l == 1, -0.10, 0.0)).astype(np.float32)
            self.slots[sid] = {
                "active": np.zeros((act_l.size,), dtype=np.uint8),
                "latched": np.ones((act_l.size,), dtype=np.uint8),
                "leaf_util": lu,
            }
            return 0

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    def _run_guard(guard_on: bool, *, merged: bool = False) -> tuple[list[int], dict[str, Any]]:
        cfg = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=8,
            shortlist_m=3,
            tau=0.025,
            margin_thr=2.0,
            inject_safe_shortlist=True,
            prior_kl_floor=-3.0,
            oorasu_4th_kl_guard=guard_on,
        )
        eng = V8SearchEngine(
            cfg=cfg,
            mext=_GuardMext(),
            eval_pool=_GuardExtPool(),
            sp=_GuardSearchPool(),
            root_actor_fn=lambda tok, *a: {
                "action_logits": np.tile(lg4[:1], (int(tok.shape[0]), 1)),
                "b1_probs": np.full((int(tok.shape[0]), 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((int(tok.shape[0]), 3, 34), 0.1, dtype=np.float32),
            },
            portfolio_infer_params=("p0",),
            portfolio_rollout_jits=({32: lambda *_a: np.zeros((32,), dtype=np.int32)},),
            pub_splits={32: (32, 64)},
            rollout_buckets=(32,),
            wave_cap=64,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=-math.log(4.0),
            is_cpu=True,
            hero_buckets=(8, 16),
        )
        if merged:
            res = eng.select_merged_cohort_actions([(0, prep4), (1, prep4)])
            assert res[0].tolist() == res[1].tolist()
            out = res[0].tolist()
        else:
            out = eng.select_cohort_actions(0, prep4).tolist()
        summ = build_v8_summary_dict(
            {},
            eng.telemetry.to_dict(),
            cfg,
            vgrp_path=Path("vgrp.bin"),
            portfolio_paths=("a.st",),
            infonce_use_physics=False,
            b2_bias=0.0,
        )
        return out, summ

    off_acts, off_summ = _run_guard(False)
    on_acts, on_summ = _run_guard(True)
    on_mrg_acts, _ = _run_guard(True, merged=True)
    # Without guard: all 4 clamp fold barrier to -3.0 (-0.075) < +0.12 -> fold (slot 2)!
    assert off_acts == [2, 2, 2, 2], f"Expected all folds without guard, got {off_acts}"
    # With guard: ONLY Root 0 (Oorasu 4th must-push) preserves raw -8.0 (-0.20) -> pushes (slot 0)!
    # Roots 1 (E1-S3), 2 (Oorasu 1st-3rd), and 3 (Oorasu 4th sub30k) still clamp to -3.0 -> fold (2)!
    assert on_acts == [0, 2, 2, 2], f"Expected [0, 2, 2, 2] with guard, got {on_acts}"
    assert on_mrg_acts == [0, 2, 2, 2]
    assert off_summ["search_oorasu_4th_kl_guard"] is False
    assert on_summ["search_oorasu_4th_kl_guard"] is True


def test_wave32b_cube_compress_sample_hard_worlds_moments_and_noop() -> None:
    """Verify cube_compress=True moment preservation (<1e-11), weighting, padding, and noop."""
    from hydra3_v8.balanced_compress import build_mahjong_compression_features_np

    # 1) extract_shortlist_tile_faces_np deduplication, non-discard filtering, and -1 padding.
    desc_f = np.full((2, 32, 16), -1, dtype=np.int8)
    desc_f[0, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 4]
    desc_f[0, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_RIICHI_DISCARD, 4]  # dup face
    desc_f[0, 2, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_CHI, 5]  # non-discard
    desc_f[0, 3, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_TSUMOGIRI, 17]
    desc_f[1, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 31]
    sl_ex = extract_shortlist_tile_faces_np(
        desc_f,
        [np.array([0, 1, 2, 3], dtype=np.int32), np.array([0], dtype=np.int32)],
    )
    assert sl_ex.dtype == np.int32 and sl_ex.shape == (2, 2)
    assert sl_ex.tolist() == [[4, 17], [31, -1]]

    # 2) Build synthetic 192-world pool across G=5 roots:
    #    - Roots 0..2: full 192 valid worlds with varied physics & shortlist Ron bits
    #    - Root 3: sparse support (only 12 valid worlds < 32 -> zero-weight padding slots)
    #    - Root 4: 0 valid worlds (all invalid fallback edge case)
    rng = np.random.default_rng(32026)
    g_cnt, k_prop, k_w = 5, 192, 64
    worlds_192 = rng.integers(0, 4, size=(g_cnt, k_prop, 4, 37), dtype=np.uint8)
    wv_192 = np.ones((g_cnt, k_prop), dtype=np.uint8)
    wv_192[3, 12:] = 0
    wv_192[4, :] = 0
    ll_192 = rng.normal(0.0, 0.8, size=(g_cnt, k_prop)).astype(np.float32)
    ic_scores = rng.normal(0.0, 1.1, size=(g_cnt, k_prop)).astype(np.float32)

    sl_faces = np.array(
        [[4, 13, 22, 31], [0, 8, 9, 17], [2, 11, 20, -1], [4, 13, -1, -1], [4, 13, -1, -1]],
        dtype=np.int32,
    )
    tok_h = np.zeros((g_cnt, 39, 128), dtype=np.uint16)
    bf1 = np.uint16(0x3F80)
    tok_h[0, TOK_OPP_SEAT_SLICE.start + 0, 4] = bf1  # opp 0 dealer
    tok_h[:, 5, 16] = bf1  # hero own wait on face 5

    # Build rich synthetic uint32 physics [G, K_prop, 3, 4] matching bit layout.
    phys_192 = np.zeros((g_cnt, k_prop, 3, 4), dtype=np.uint32)
    for g in range(g_cnt):
        for k in range(k_prop):
            if wv_192[g, k] == 0:
                continue
            for o in range(3):
                is_ten = int(rng.random() < 0.45)
                lr_mask = 0
                if is_ten:
                    for f in sl_faces[g].tolist():
                        if 0 <= f < 34 and rng.random() < 0.35:
                            lr_mask |= 1 << f
                    if rng.random() < 0.25:
                        lr_mask |= 1 << 32
                w1 = lr_mask & 0xFFFFFFFF
                lr_hi = (lr_mask >> 32) & 3
                dora = int(rng.integers(0, 6))
                wlive = int(rng.integers(1, 13)) if is_ten else 0
                w2 = (lr_hi << 2) | (is_ten << 4) | (wlive << 16) | (dora << 24)
                phys_192[g, k, o, 0] = w1
                phys_192[g, k, o, 1] = w1
                phys_192[g, k, o, 2] = w2

    class _CubeMext:
        def __init__(self) -> None:
            self.seen_k: list[int] = []
            self.phys_calls = 0

        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb_list: list[bytes], *_a: Any, K: int, **_kw: Any
        ) -> dict[str, Any]:
            self.seen_k.append(int(K))
            assert len(sb_list) == g_cnt
            return {
                "worlds_4x37": worlds_192[:, :K].copy(),
                "world_valid": wv_192[:, :K].copy(),
                "log_lik_delta": ll_192[:, :K].copy(),
                "raw_riichi_invalid": 0,
            }

        def compute_world_physics_batch(
            self, _sp: Any, sb_list: list[bytes], worlds: np.ndarray, *_a: Any
        ) -> np.ndarray:
            self.phys_calls += 1
            assert len(sb_list) == g_cnt
            return phys_192[:, : int(worlds.shape[1])].copy()

    sb_list = [f"CUBE{i}".encode() for i in range(g_cnt)]
    phi_ref = build_mahjong_compression_features_np(
        worlds_192, phys_192, tok_h, sl_faces, max_features=31
    )
    assert phi_ref.shape[2] <= 31 and phi_ref.shape[2] >= 10

    # 2a) InfoNCE + Cube (192 -> 32 + 32): exact moments < 1e-11 on BOTH halves!
    mext_ic2 = _CubeMext()
    tel_ic2 = V8SearchTelemetry()
    cfg_ic = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=k_w,
        k_prop=k_prop,
        infonce_ckpt="ic.st",
        infonce_temp=1.25,
        cube_compress=True,
    )
    cfg_ic.validate()

    def _ic_scorer(_p: Any, _e: Any, w_pad: np.ndarray, *_r: Any) -> np.ndarray:
        b = int(w_pad.shape[0])
        out = np.zeros((b, k_prop), dtype=np.float32)
        out[:g_cnt] = ic_scores
        return out

    w_ic, wv_ic, wt_ic = sample_hard_worlds(
        cfg=cfg_ic,
        mext=mext_ic2,
        sp=None,
        telemetry=tel_ic2,
        b2_logit_bias=0.0,
        infonce_score_fn=_ic_scorer,
        infonce_params="ic_p",
        infonce_use_physics=True,
        sharding=None,
        sb_list=sb_list,
        tok_h=tok_h,
        b1_h=None,
        b2_h=None,
        enc_h=np.zeros((g_cnt, 39, 8), dtype=np.float32),
        seed_u64=123456789,
        shortlist_tile_faces=sl_faces,
    )
    assert mext_ic2.seen_k == [k_prop]
    assert mext_ic2.phys_calls == 1  # Computed once and reused for both InfoNCE & Cube!
    assert w_ic.shape == (g_cnt, k_w, 4, 37) and w_ic.dtype == np.uint8
    assert wv_ic.shape == (g_cnt, k_w) and wv_ic.dtype == np.uint8
    assert wt_ic.shape == (g_cnt, k_w) and wt_ic.dtype == np.float64
    assert bool(np.all(wt_ic >= 0.0)) and bool(np.all(np.isfinite(wt_ic)))
    assert tel_ic2.infonce_roots == g_cnt and 0.0 < tel_ic2.to_dict()["infonce_ess_frac"] <= 1.0

    # Verify exact weights & moments on roots 0..3 and clean zero fallback on root 4.
    assert int(np.sum(wv_ic[4])) == 0 and float(np.sum(wt_ic[4])) == 0.0
    for g in range(4):
        assert math.isclose(float(np.sum(wt_ic[g])), 1.0, abs_tol=1.0e-12)
        assert math.isclose(float(np.sum(wt_ic[g, :32])), 0.5, abs_tol=1.0e-12)
        assert math.isclose(float(np.sum(wt_ic[g, 32:64])), 0.5, abs_tol=1.0e-12)
        np.testing.assert_array_equal(wv_ic[g] > 0, wt_ic[g] > 0.0)
        # Reconstruct exact softmax target on valid worlds.
        vg = wv_192[g] > 0
        sc = ic_scores[g].astype(np.float64) / 1.25
        sc_m = np.where(vg, sc, -1.0e30)
        ex = np.where(vg, np.exp(sc_m - np.max(sc_m)), 0.0)
        p_tgt = ex / np.sum(ex)
        mu_tgt = p_tgt @ phi_ref[g]
        # Map each selected world in Stage 0 and Stage 1 back to its source index in 0..191.
        for sl_half in (slice(0, 32), slice(32, 64)):
            w_half = 2.0 * wt_ic[g, sl_half]
            assert math.isclose(float(np.sum(w_half)), 1.0, abs_tol=1.0e-12)
            # Match each output world to its exact row in worlds_192[g].
            matches = np.all(
                w_ic[g, sl_half][:, None, :, :] == worlds_192[g][None, :, :, :], axis=(2, 3)
            )
            idx_half = np.argmax(matches, axis=1)
            assert bool(np.all(matches[np.arange(32), idx_half]))
            mu_half = w_half @ phi_ref[g, idx_half]
            max_err = float(np.max(np.abs(mu_half - mu_tgt)))
            assert max_err < 1.0e-11, f"Root {g} half {sl_half} moment err {max_err}"
    # Root 3 had only 12 valid worlds -> exactly 12 valid/positive slots per half (20 skipped!).
    assert int(np.sum(wv_ic[3, :32])) == 12 and int(np.sum(wv_ic[3, 32:64])) == 12
    # Independent draws: Stage 0 and Stage 1 are not identical on full-support roots 0..2.
    assert not bool(np.array_equal(w_ic[:3, :32], w_ic[:3, 32:64]))

    # 2b) Non-InfoNCE + Cube still samples k_prop=192 and compresses 192 -> 32 + 32!
    mext_noic = _CubeMext()
    tel_noic = V8SearchTelemetry()
    cfg_noic = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=k_w,
        k_prop=k_prop,
        cube_compress=True,
    )
    w_ni, wv_ni, wt_ni = sample_hard_worlds(
        cfg=cfg_noic,
        mext=mext_noic,
        sp=None,
        telemetry=tel_noic,
        b2_logit_bias=0.0,
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=sb_list,
        tok_h=tok_h,
        b1_h=None,
        b2_h=None,
        enc_h=None,
        seed_u64=987654321,
        shortlist_tile_faces=sl_faces,
    )
    assert mext_noic.seen_k == [k_prop]
    assert mext_noic.phys_calls == 1
    assert w_ni.shape == (g_cnt, k_w, 4, 37)
    assert int(np.sum(wv_ni[4])) == 0 and float(np.sum(wt_ni[4])) == 0.0
    for g in range(4):
        assert math.isclose(float(np.sum(wt_ni[g, :32])), 0.5, abs_tol=1.0e-12)
        assert math.isclose(float(np.sum(wt_ni[g, 32:64])), 0.5, abs_tol=1.0e-12)
        np.testing.assert_array_equal(wv_ni[g] > 0, wt_ni[g] > 0.0)
        vg = wv_192[g] > 0
        sc_m = np.where(vg, np.clip(ll_192[g].astype(np.float64), -12.0, 12.0), -1.0e30)
        ex = np.where(vg, np.exp(sc_m - np.max(sc_m)), 0.0)
        mu_tgt = (ex / np.sum(ex)) @ phi_ref[g]
        for sl_half in (slice(0, 32), slice(32, 64)):
            matches = np.all(
                w_ni[g, sl_half][:, None, :, :] == worlds_192[g][None, :, :, :], axis=(2, 3)
            )
            idx_half = np.argmax(matches, axis=1)
            mu_half = (2.0 * wt_ni[g, sl_half]) @ phi_ref[g, idx_half]
            assert float(np.max(np.abs(mu_half - mu_tgt))) < 1.0e-11

    # 2c) cube_compress=False is 0-byte unchanged and makes 0 physics calls when not needed!
    mext_off1, mext_off2 = _CubeMext(), _CubeMext()
    cfg_off = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=k_w,
        k_prop=k_prop,
        cube_compress=False,
    )
    w_o1, wv_o1, wt_o1 = sample_hard_worlds(
        cfg=cfg_off,
        mext=mext_off1,
        sp=None,
        telemetry=V8SearchTelemetry(),
        b2_logit_bias=0.0,
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=sb_list,
        tok_h=tok_h,
        b1_h=None,
        b2_h=None,
        enc_h=None,
        seed_u64=55555,
    )
    w_o2, wv_o2, wt_o2 = sample_hard_worlds(
        cfg=cfg_off,
        mext=mext_off2,
        sp=None,
        telemetry=V8SearchTelemetry(),
        b2_logit_bias=0.0,
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=sb_list,
        tok_h=tok_h,
        b1_h=None,
        b2_h=None,
        enc_h=None,
        seed_u64=55555,
        shortlist_tile_faces=sl_faces,
    )
    assert mext_off1.seen_k == [k_w] and mext_off1.phys_calls == 0
    assert mext_off2.seen_k == [k_w] and mext_off2.phys_calls == 0
    np.testing.assert_array_equal(w_o1, w_o2)
    np.testing.assert_array_equal(wv_o1, wv_o2)
    np.testing.assert_array_equal(wt_o1, wt_o2)


def test_wave32b_engine_cube_compress_seq_halving_end_to_end() -> None:
    """Verify V8SearchEngine end-to-end with cube_compress=True + seq_halving=True (0..31 -> 32..63)."""
    rng = np.random.default_rng(32027)
    g_cnt, k_prop, k_w = 3, 192, 64
    worlds_192 = rng.integers(0, 4, size=(g_cnt, k_prop, 4, 37), dtype=np.uint8)
    # Tag world index mod 251 in slot (0, 0) so mock rollouts have distinct world-dependent Q!
    for k in range(k_prop):
        worlds_192[:, k, 0, 0] = k
    wv_192 = np.ones((g_cnt, k_prop), dtype=np.uint8)
    # Root 2 has only 18 valid worlds (< 32) to exercise zero-weight padding slot skipping!
    wv_192[2, 18:] = 0
    ll_192 = rng.normal(0.0, 0.7, size=(g_cnt, k_prop)).astype(np.float32)

    phys_192 = np.zeros((g_cnt, k_prop, 3, 4), dtype=np.uint32)
    for g in range(g_cnt):
        for k in range(k_prop):
            if wv_192[g, k] == 0:
                continue
            is_ten = int(k % 3 == 0)
            lr = (1 << (4 + (k % 4))) if is_ten else 0
            phys_192[g, k, 0, 0] = lr
            phys_192[g, k, 0, 1] = lr
            phys_192[g, k, 0, 2] = (is_ten << 4) | (((k % 5) + 1) << 16) | ((k % 5) << 24)

    class _ExtPool:
        def get_hero_state_bytes_and_actions(
            self, _cohort: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            n = int(slots.size)
            aids = np.tile(np.arange(32, dtype=np.int32)[None, :], (n, 1))
            return [f"E{int(s)}".encode() for s in slots.tolist()], aids

    class _Mext:
        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb_list: list[bytes], *_a: Any, K: int, **_kw: Any
        ) -> dict[str, Any]:
            assert len(sb_list) == g_cnt and int(K) == k_prop
            return {
                "worlds_4x37": worlds_192.copy(),
                "world_valid": wv_192.copy(),
                "log_lik_delta": ll_192.copy(),
                "raw_riichi_invalid": 0,
            }

        def compute_world_physics_batch(
            self, _sp: Any, sb_list: list[bytes], worlds: np.ndarray, *_a: Any
        ) -> np.ndarray:
            assert len(sb_list) == g_cnt and int(worlds.shape[1]) == k_prop
            return phys_192.copy()

    seen_stage_cols: list[tuple[int, int]] = []
    skipped_invalid_lanes = [0]

    class _SearchPool:
        def __init__(self) -> None:
            self.num_slots = 4
            self.slots: list[dict[str, Any]] = [{} for _ in range(4)]

        def load_stage2_wave_ragged(
            self,
            sid: int,
            _sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            wv_w = np.asarray(kw["world_valid"], dtype=np.uint8)
            src_kw = np.asarray(kw["src_kw"], dtype=np.int32)
            seen_stage_cols.append((int(src_kw.min()), int(src_kw.max())))
            k_st = int(w_arr.shape[1])
            n_pairs = int(pair_cand_act_id.size)
            n_lanes = n_pairs * k_st
            lu = np.zeros((n_lanes,), dtype=np.float32)
            latched = np.zeros((n_lanes,), dtype=np.uint8)
            # Action 2 dominates (+0.35), Action 1 is second (+0.15), Action 0 (0.0), Action 3 (-0.25).
            cand_bonus = np.array([0.0, 0.15, 0.35, -0.25], dtype=np.float32)
            for p_i in range(n_pairs):
                rl = int(pair_root_local[p_i])
                ca = int(pair_cand_act_id[p_i])
                for j in range(k_st):
                    lane = p_i * k_st + j
                    if int(wv_w[rl, j]) == 0:
                        skipped_invalid_lanes[0] += 1
                        lu[lane] = 0.0
                        latched[lane] = 0
                    else:
                        w_tag = float(w_arr[rl, j, 0, 0]) / 192.0
                        lu[lane] = cand_bonus[ca] + 0.05 * w_tag
                        latched[lane] = 1
            self.slots[sid] = {
                "active": np.zeros((n_lanes,), dtype=np.uint8),
                "latched": latched,
                "leaf_util": lu,
            }
            return 0

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    tok3 = np.zeros((g_cnt, 39, 128), dtype=np.uint16)
    # Mark root 1 as S4/West so cross-stage overlap (E1-S3 + S4/West) runs too!
    tok3[1, TOK_MATCH_ROW, TOK_MATCH_COL_IS_OORASU] = np.uint16(0x3F80)
    desc3 = np.full((g_cnt, 32, 16), -1, dtype=np.int8)
    for r in range(g_cnt):
        for c_i in range(4):
            desc3[r, c_i, DESC_COL_KIND] = KIND_DISCARD
            desc3[r, c_i, DESC_COL_PRIMARY_FACE] = 4 + c_i
    lg3 = np.full((g_cnt, 32), -20.0, dtype=np.float32)
    lg3[:, 0] = 0.5
    lg3[:, 1] = 0.3
    lg3[:, 2] = 0.2
    lg3[:, 3] = 0.1
    prep3 = {
        "n_hero": g_cnt,
        "hero_tok_pad128_u16": tok3,
        "hero_events_u32": np.zeros((g_cnt, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((g_cnt,), dtype=np.int32),
        "hero_desc_bk": desc3,
        "hero_legal_counts": np.full((g_cnt,), 4, dtype=np.int32),
    }

    cfg = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=k_w,
        k_prop=k_prop,
        shortlist_m=4,
        tau=0.025,
        margin_thr=2.0,
        seq_halving=True,
        cube_compress=True,
    )
    cfg.validate()
    eng = V8SearchEngine(
        cfg=cfg,
        mext=_Mext(),
        eval_pool=_ExtPool(),
        sp=_SearchPool(),
        root_actor_fn=lambda *_a: {
            "action_logits": lg3,
            "b1_probs": np.full((g_cnt, 4, 37), 0.25, dtype=np.float32),
            "b2_wait_probs": np.full((g_cnt, 3, 34), 0.1, dtype=np.float32),
        },
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({512: lambda *_a: np.zeros((512,), dtype=np.int32)},),
        pub_splits={512: (512, 1024)},
        rollout_buckets=(512,),
        wave_cap=512,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=0.0,
        is_cpu=True,
    )
    chosen = eng.select_cohort_actions(0, prep3)
    assert chosen.tolist() == [2, 2, 2]
    # Verify both Stage 0 (0..31) and Stage 1 (32..63) executed cleanly!
    assert any(lo == 0 and hi == 31 for lo, hi in seen_stage_cols)
    assert any(lo == 32 and hi == 63 for lo, hi in seen_stage_cols)
    # Root 2 skipped 14 zero-weight padding slots per candidate in Stage 0 (4*14) & Stage 1 (2*14)!
    assert skipped_invalid_lanes[0] == (4 * 14 + 2 * 14)
    td = eng.telemetry.to_dict()
    assert td["search_overrides"] == 3
    assert td["world_fallback_roots"] == 0
    assert math.isfinite(td["ess_ratio"]) and td["ess_ratio"] > 0.0
    assert math.isfinite(td["crn_se"])
    summ = build_v8_summary_dict(
        {},
        td,
        cfg,
        vgrp_path=Path("vgrp.bin"),
        portfolio_paths=("a.st",),
        infonce_use_physics=False,
        b2_bias=0.0,
    )
    assert summ["search_cube_compress"] is True


def test_wave46a_infonce_static_indexed_gather_bit_exact_and_zero_eager_recompiles() -> None:
    """Verify Wave-46A Fix #1: static-bucket indexed InfoNCE is bit-exact with zero eager ops."""
    import jax
    import jax.numpy as jnp

    rng = np.random.default_rng(46001)
    b_hero, width, k_prop = 1024, 16, 12
    enc_np = rng.normal(0.0, 0.8, size=(b_hero, 39, width)).astype(np.float32)
    enc_full_dev = jax.device_put(jnp.asarray(enc_np, dtype=jnp.bfloat16))
    params = {
        "w_ctx": jnp.asarray(rng.normal(0.0, 0.25, size=(width,)), dtype=jnp.float32),
        "w_tile": jnp.asarray(rng.normal(0.0, 0.15, size=(4, 37)), dtype=jnp.float32),
        "w_phys": jnp.asarray(rng.normal(0.0, 0.05, size=(3, 4)), dtype=jnp.float32),
    }

    def _score_core(p: Any, e_b: Any, w_b: Any, ph_b: Any | None = None) -> Any:
        ctx = jnp.mean(e_b.astype(jnp.float32), axis=1) @ p["w_ctx"]  # [B]
        w_term = jnp.einsum("gkij,ij->gk", w_b.astype(jnp.float32), p["w_tile"])
        sc = ctx[:, None] + w_term
        if ph_b is not None:
            p_term = jnp.einsum(
                "gkij,ij->gk", (ph_b & jnp.uint32(15)).astype(jnp.float32), p["w_phys"]
            )
            sc = sc + p_term
        return sc.astype(jnp.float32)

    trace_shapes_nophys: list[tuple[int, int]] = []
    trace_shapes_phys: list[tuple[int, int]] = []

    @jax.jit
    def _ref_jit_nophys(p: Any, e_b: Any, w_b: Any) -> Any:
        return _score_core(p, e_b, w_b)

    @jax.jit
    def _ref_jit_phys(p: Any, e_b: Any, w_b: Any, ph_b: Any) -> Any:
        return _score_core(p, e_b, w_b, ph_b)

    @jax.jit
    def _idx_jit_nophys(p: Any, e_full: Any, h_idx: Any, w_b: Any) -> Any:
        trace_shapes_nophys.append((int(e_full.shape[0]), int(h_idx.shape[0])))
        return _score_core(p, e_full[h_idx], w_b)

    @jax.jit
    def _idx_jit_phys(p: Any, e_full: Any, h_idx: Any, w_b: Any, ph_b: Any) -> Any:
        trace_shapes_phys.append((int(e_full.shape[0]), int(h_idx.shape[0])))
        return _score_core(p, e_full[h_idx], w_b, ph_b)

    def _forbid_eager(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("Forbidden eager jnp.repeat / jnp.concatenate called on TPU!")

    # 1) Varied (n_hero, n_hard) across all 5 distinct buckets AND repeat shapes in same buckets!
    cases = (
        (64, 5),
        (120, 11),
        (200, 19),
        (300, 25),
        (450, 77),
        (600, 100),
        (750, 180),
        (820, 150),
        (950, 270),
        (1000, 265),
    )
    with (
        patch.object(jnp, "repeat", side_effect=_forbid_eager),
        patch.object(jnp, "concatenate", side_effect=_forbid_eager),
    ):
        for n_hero, n_hard in cases:
            h_slots = np.sort(rng.choice(n_hero, size=n_hard, replace=False)).astype(np.int32)
            worlds = rng.integers(0, 4, size=(n_hard, k_prop, 4, 37), dtype=np.uint8)
            phys = rng.integers(0, 32, size=(n_hard, k_prop, 3, 4), dtype=np.uint32)

            # Reference: exact sliced enc_full[h_slots] computed via _ref_jit on CPU-padded slices.
            ref_np = np.asarray(enc_full_dev, dtype=jnp.bfloat16)[h_slots]
            ref_no = score_worlds_infonce_batched(
                _ref_jit_nophys,
                params,
                ref_np,
                worlds,
                None,
                use_physics=False,
                sharding=None,
            )
            ref_ph = score_worlds_infonce_batched(
                _ref_jit_phys,
                params,
                ref_np,
                worlds,
                phys,
                use_physics=True,
                sharding=None,
            )

            # Indexed static-bucket JIT path (enc_full untouched on device + h_slots index!).
            got_no = score_worlds_infonce_batched(
                _ref_jit_nophys,
                params,
                enc_full_dev,
                worlds,
                None,
                use_physics=False,
                sharding=None,
                enc_indices=h_slots,
                infonce_indexed_fn=_idx_jit_nophys,
            )
            got_ph = score_worlds_infonce_batched(
                _ref_jit_phys,
                params,
                enc_full_dev,
                worlds,
                phys,
                use_physics=True,
                sharding=None,
                enc_indices=h_slots,
                infonce_indexed_fn=_idx_jit_phys,
            )
            np.testing.assert_array_equal(got_no, ref_no)
            np.testing.assert_array_equal(got_ph, ref_ph)

            # Fallback path (infonce_indexed_fn=None with device jax.Array + enc_indices):
            # still bit-exact and NEVER calls jnp.repeat or jnp.concatenate!
            fb_ph = score_worlds_infonce_batched(
                _ref_jit_phys,
                params,
                enc_full_dev,
                worlds,
                phys,
                use_physics=True,
                sharding=None,
                enc_indices=h_slots,
                infonce_indexed_fn=None,
            )
            np.testing.assert_array_equal(fb_ph, ref_ph)

    # Zero recompiles across repeat shapes in the same bucket: only 5 distinct buckets traced!
    expected_buckets = {(b_hero, 16), (b_hero, 32), (b_hero, 128), (b_hero, 192), (b_hero, 256)}
    assert set(trace_shapes_nophys) == expected_buckets
    assert len(trace_shapes_nophys) == len(expected_buckets)
    assert set(trace_shapes_phys) == expected_buckets
    assert len(trace_shapes_phys) == len(expected_buckets)

    # 2) End-to-end V8SearchEngine (single AND merged cohort): guard fwd["encoded"] against ANY
    #    eager slicing/gathering outside the indexed InfoNCE JIT!
    class _NoEagerSliceEnc:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = arr
            self.shape = arr.shape
            self.dtype = arr.dtype

        def __getitem__(self, _key: Any) -> Any:
            raise AssertionError("Eager slice/gather on fwd['encoded'] is forbidden!")

    seen_idx_calls: list[tuple[int, np.ndarray]] = []

    def _guard_indexed_ic(p: Any, e_full: Any, h_idx: Any, w_b: Any) -> np.ndarray:
        del p
        assert isinstance(e_full, _NoEagerSliceEnc)
        idx_np = np.asarray(h_idx, dtype=np.int32)
        seen_idx_calls.append((int(e_full.shape[0]), idx_np.copy()))
        gathered = e_full.arr[idx_np]  # [b_ic, 39, W]
        w_f = np.asarray(w_b, dtype=np.float32)
        return (np.mean(gathered, axis=(1, 2))[:, None] + 0.05 * w_f[:, :, 0, 0]).astype(np.float32)

    def _ref_direct_ic(p: Any, e_b: Any, w_b: Any) -> np.ndarray:
        del p
        e_np = np.asarray(e_b, dtype=np.float32)
        w_f = np.asarray(w_b, dtype=np.float32)
        return (np.mean(e_np, axis=(1, 2))[:, None] + 0.05 * w_f[:, :, 0, 0]).astype(np.float32)

    class _IcExtPool:
        def get_hero_state_bytes_and_actions(
            self, cohort: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            sb = [f"IC{cohort}_{int(s):02d}".encode() for s in slots.tolist()]
            aids = np.tile(np.arange(32, dtype=np.int32)[None, :], (len(sb), 1))
            return sb, aids

    class _IcMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb_list: list[bytes], *_a: Any, K: int, seed: int, **_kw: Any
        ) -> dict[str, Any]:
            r_loc = np.random.default_rng(int(seed) & ((1 << 64) - 1))
            g = len(sb_list)
            return {
                "worlds_4x37": r_loc.integers(0, 4, size=(g, K, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    class _IcPool:
        def __init__(self) -> None:
            self.num_slots = 6
            self.slots: list[dict[str, Any]] = [{} for _ in range(6)]

        def load_stage2_wave_ragged(
            self,
            sid: int,
            _sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            del kw
            k_st = int(w_arr.shape[1])
            n_p = int(pair_cand_act_id.size)
            lu = np.empty((n_p * k_st,), dtype=np.float32)
            for p_i in range(n_p):
                rl = int(pair_root_local[p_i])
                ca = int(pair_cand_act_id[p_i])
                lu[p_i * k_st : (p_i + 1) * k_st] = 0.2 * ca + 0.1 * w_arr[rl, :, 0, 0]
            self.slots[sid] = {
                "active": np.zeros((n_p * k_st,), dtype=np.uint8),
                "latched": np.ones((n_p * k_st,), dtype=np.uint8),
                "leaf_util": lu,
            }
            return 0

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    def _mk_prep(n_h: int, b_h: int, tag: int) -> dict[str, Any]:
        tok = np.zeros((b_h, 39, 128), dtype=np.uint16)
        for i in range(n_h):
            tok[i, 0, 0] = np.uint16(tag * 50 + i + 1)
        desc = np.full((b_h, 32, 16), -1, dtype=np.int8)
        for i in range(n_h):
            for c in range(4):
                desc[i, c, DESC_COL_KIND] = KIND_DISCARD
                desc[i, c, DESC_COL_PRIMARY_FACE] = (i * 4 + c) % 34
        lc = np.ones((b_h,), dtype=np.int32)
        lc[:n_h] = 4
        return {
            "n_hero": n_h,
            "hero_tok_pad128_u16": tok,
            "hero_events_u32": np.zeros((b_h, 72), dtype=np.uint32),
            "hero_event_lens": np.zeros((b_h,), dtype=np.int32),
            "hero_desc_bk": desc,
            "hero_legal_counts": lc,
        }

    def _run_ic_engine(use_guard: bool, merged: bool) -> list[list[int]]:
        def _r_fn(tok: np.ndarray, *_a: Any) -> dict[str, Any]:
            b = int(tok.shape[0])
            lg = np.full((b, 32), -9.0, dtype=np.float32)
            enc_raw = np.zeros((b, 39, 8), dtype=np.float32)
            for i in range(b):
                t_v = int(tok[i, 0, 0])
                if t_v > 0:
                    # Only even-tagged rows are hard turns so h_slots is non-contiguous!
                    lg[i, :4] = [1.0, 0.9, 0.8, 0.7] if (t_v % 2 == 0) else [5.0, 0.1, 0.0, -1.0]
                    enc_raw[i] = float(t_v) * 0.01
            return {
                "action_logits": lg,
                "b1_probs": np.full((b, 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((b, 3, 34), 0.1, dtype=np.float32),
                "encoded": _NoEagerSliceEnc(enc_raw) if use_guard else enc_raw,
            }

        cfg_ic = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=8,
            k_prop=16,
            shortlist_m=4,
            infonce_ckpt="ic.st",
        )
        eng = V8SearchEngine(
            cfg=cfg_ic,
            mext=_IcMext(),
            eval_pool=_IcExtPool(),
            sp=_IcPool(),
            root_actor_fn=_r_fn,
            portfolio_infer_params=("p0",),
            portfolio_rollout_jits=({256: lambda *_a: np.zeros((256,), dtype=np.int32)},),
            pub_splits={256: (256, 512)},
            rollout_buckets=(256,),
            wave_cap=256,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=0.0,
            infonce_score_fn=_ref_direct_ic,
            infonce_params={"w": 1},
            infonce_use_physics=False,
            is_cpu=True,
            hero_buckets=(16, 32),
            infonce_indexed_fn=_guard_indexed_ic if use_guard else None,
        )
        p0, p1 = _mk_prep(7, 16, 1), _mk_prep(5, 16, 2)
        if merged:
            return [a.tolist() for a in eng.select_merged_cohort_actions([(0, p0), (1, p1)])]
        return [
            eng.select_cohort_actions(0, p0).tolist(),
            eng.select_cohort_actions(1, p1).tolist(),
        ]

    fake_jax = types.SimpleNamespace(device_put=lambda x, _sh: x, device_get=lambda x: x)
    with patch.dict(sys.modules, {"jax": fake_jax}):
        a_sep_ref = _run_ic_engine(use_guard=False, merged=False)
        a_sep_idx = _run_ic_engine(use_guard=True, merged=False)
        a_mrg_ref = _run_ic_engine(use_guard=False, merged=True)
        a_mrg_idx = _run_ic_engine(use_guard=True, merged=True)
    assert a_sep_idx == a_sep_ref == a_mrg_ref == a_mrg_idx
    # In merged call, cohort 1 (offset 7) indexed rows >= 7 inside static B_hero=16 enc_full!
    assert seen_idx_calls[-1][0] == 16 and int(np.min(seen_idx_calls[-1][1])) >= 7

    # 3) Verify warmup_v8_tpu_buckets warms ONLY feasible (B_hero, g_b) pairs in bfloat16/int32!
    import ml_dtypes

    bf16_type = ml_dtypes.bfloat16
    seen_wu: list[tuple[int, int, np.dtype[Any], np.dtype[Any]]] = []
    fake_jnp_wu = types.ModuleType("jax.numpy")
    fake_jnp_wu.bfloat16 = bf16_type  # type: ignore[attr-defined]
    fake_jax_wu = types.ModuleType("jax")
    fake_jax_wu.numpy = fake_jnp_wu  # type: ignore[attr-defined]
    fake_jax_wu.device_put = lambda x, _sh: x  # type: ignore[attr-defined]
    fake_jax_wu.block_until_ready = lambda x: x  # type: ignore[attr-defined]
    fake_cfg_wu = types.ModuleType("hydra3_tpu.config")
    fake_cfg_wu.CAND_FEAT_COLS_V73 = 16  # type: ignore[attr-defined]
    fake_cfg_wu.TOK_EXT_COLS_V73 = 32  # type: ignore[attr-defined]
    fake_pkg_wu = types.ModuleType("hydra3_tpu")
    fake_pkg_wu.config = fake_cfg_wu  # type: ignore[attr-defined]

    def _spy_idx_wu(
        _p: Any, ed: np.ndarray, h_idx: np.ndarray, wd: np.ndarray, pd: np.ndarray
    ) -> Any:
        assert wd.dtype == np.uint8 and pd.dtype == np.uint32
        seen_wu.append((int(ed.shape[0]), int(h_idx.shape[0]), ed.dtype, h_idx.dtype))
        return np.zeros((int(h_idx.shape[0]), int(wd.shape[1])), dtype=np.float32)

    with patch.dict(
        sys.modules,
        {
            "jax": fake_jax_wu,
            "jax.numpy": fake_jnp_wu,
            "hydra3_tpu": fake_pkg_wu,
            "hydra3_tpu.config": fake_cfg_wu,
        },
    ):
        warmup_v8_tpu_buckets(
            root_jit=lambda *a: a,
            hero_fwd_p={},
            hero_buckets=(32, 128, 1024),
            wire_v=6,
            jits_by_cfg={},
            portfolio_cfgs=(),
            portfolio_infs=(),
            rollout_buckets=(),
            pub_splits={},
            infonce_jit=lambda *_a: (_ for _ in ()).throw(AssertionError("unused")),
            infonce_params={"w": 1},
            infonce_use_physics=True,
            hero_width=64,
            k_prop=16,
            sh=None,
            infonce_indexed_jit=_spy_idx_wu,
        )
    exp_wu_pairs = (
        {(32, 16), (32, 32)}
        | {(128, 16), (128, 32), (128, 64), (128, 128)}
        | {(1024, b) for b in INFONCE_G_BUCKETS}
    )
    assert {(b_e, g_e) for b_e, g_e, _, _ in seen_wu} == exp_wu_pairs
    assert all(
        dt_e == np.dtype(bf16_type) and dt_i == np.dtype(np.int32) for _, _, dt_e, dt_i in seen_wu
    )


def test_wave46a_s4w_first_6slot_wave_schedule_bit_exact_parity() -> None:
    """Verify Wave-46A Fix #2 (S4W-first + 6-slot parity) & Fix #3 (SB 2048 bucket + log_every)."""
    bf1 = np.uint16(0x3F80)
    buckets = (24, 48, 96, 128, 256, 512)
    pub_splits = {b: (b, 2 * b) for b in buckets}
    n_roots = 12
    is_s4w = np.array([i in (2, 7, 10) for i in range(n_roots)], dtype=bool)

    class _MockExtPool:
        def get_hero_state_bytes_and_actions(
            self, _cohort: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            n = int(slots.size)
            return [f"W46_{i:04d}".encode() for i in range(n)], np.tile(
                np.arange(32, dtype=np.int32)[None, :], (n, 1)
            )

    class _MockMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb_list: list[bytes], *_a: Any, K: int, **_kw: Any
        ) -> dict[str, Any]:
            g = len(sb_list)
            worlds = np.zeros((g, K, 4, 37), dtype=np.uint8)
            for r in range(g):
                for k in range(K):
                    worlds[r, k, 0, 0] = (r * 31 + k * 13 + 7) % 251
            return {
                "worlds_4x37": worlds,
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    class _SlotOrderPool:
        def __init__(self, n_slots: int) -> None:
            self.num_slots = n_slots
            self.slots: list[dict[str, Any]] = [{} for _ in range(n_slots)]
            self.load_log: list[tuple[int, bool, int]] = []  # (sid, is_s4w, min_kw)
            self.step_ticks: int = 0

        def load_stage2_wave_ragged(
            self,
            sid: int,
            _sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            src_kw = np.asarray(kw["src_kw"], dtype=np.int32)
            copy_idx = np.asarray(kw["copy_idx"], dtype=np.int32)
            k_w = int(w_arr.shape[1])
            n_p = int(pair_cand_act_id.size)
            n_l = n_p * k_w
            lane_sig = np.empty((n_l,), dtype=np.int32)
            lane_kw = np.empty((n_l,), dtype=np.int32)
            lane_root = np.empty((n_l,), dtype=np.int32)
            lane_cand = np.empty((n_l,), dtype=np.int32)
            for p_i in range(n_p):
                rl = int(pair_root_local[p_i])
                sl = slice(p_i * k_w, (p_i + 1) * k_w)
                lane_sig[sl] = w_arr[rl, :, 0, 0].astype(np.int32)
                lane_kw[sl] = src_kw[rl]
                lane_root[sl] = (copy_idx[rl] >> 18) & 0xFFF
                lane_cand[sl] = int(pair_cand_act_id[p_i])
            lane_s4w = is_s4w[lane_root]
            latch_at = np.where(lane_s4w, 12, 3).astype(np.int32)
            win_cand = (lane_root % 3) + 1
            base_u = (
                np.where(lane_cand == win_cand, 0.42, 0.04 * lane_cand.astype(np.float64))
                + 0.002 * lane_sig.astype(np.float64)
                + 0.0005 * lane_kw.astype(np.float64)
            )
            wave_s4w = bool(np.all(lane_s4w))
            self.load_log.append((sid, wave_s4w, int(np.min(lane_kw))))
            self.slots[sid] = {
                "active": np.ones((n_l,), dtype=np.uint8),
                "latched": np.zeros((n_l,), dtype=np.uint8),
                "leaf_util": np.zeros((n_l,), dtype=np.float32),
                "base_u": base_u,
                "acc": np.zeros((n_l,), dtype=np.float64),
                "lane_kw": lane_kw,
                "lane_root": lane_root,
                "lane_cand": lane_cand,
                "latch_at": latch_at,
                "init_bucket": int(kw["active_bucket"]),
                "ply": 0,
            }
            return n_l

        def _enc(self, st: dict[str, Any], ids: np.ndarray, bucket: int) -> np.ndarray:
            buf = np.zeros((2 * bucket,), dtype=np.uint32)
            buf[bucket : bucket + int(ids.size)] = (
                st["lane_kw"][ids] * 17
                + st["lane_root"][ids] * 7
                + st["lane_cand"][ids] * 3
                + st["ply"]
            ).astype(np.uint32)
            return buf

        def pack_slot_flat_pub_u32(self, sid: int, bucket: int) -> np.ndarray:
            st = self.slots[sid]
            return self._enc(st, np.arange(st["active"].size, dtype=np.int32), bucket)

        def pack_slot_flat_pub_indexed_u32(
            self, sid: int, lane_ids: np.ndarray, bucket: int
        ) -> np.ndarray:
            return self._enc(self.slots[sid], lane_ids, bucket)

        def step_wave_and_pack_pub(
            self,
            sid: int,
            acts: np.ndarray,
            *,
            actions_are_cand_idx: bool = True,
            buckets: tuple[int, ...] = (),
            payoff: Any = None,
            auto_step_forced: bool = False,
        ) -> tuple[int, int, np.ndarray | None, np.ndarray | None]:
            del actions_are_cand_idx, payoff, auto_step_forced
            self.step_ticks += 1
            st = self.slots[sid]
            act_m = st["active"] > 0
            st["ply"] += 1
            ply = int(st["ply"])
            st["acc"] = np.where(act_m, st["acc"] + 0.005 * acts.astype(np.float64), st["acc"])
            now_l = act_m & (st["latch_at"] <= ply)
            st["active"][now_l] = 0
            st["latched"][now_l] = 1
            st["leaf_util"][now_l] = (st["base_u"][now_l] + st["acc"][now_l]).astype(np.float32)
            n_act = int(np.sum(st["active"] > 0))
            if n_act == 0:
                return (0, 0, None, None)
            b_s = pick_bucket(n_act, tuple(buckets))
            if b_s == st["init_bucket"]:
                return (n_act, b_s, None, self.pack_slot_flat_pub_u32(sid, b_s))
            act_ids = np.flatnonzero(st["active"] > 0).astype(np.int32)
            return (n_act, b_s, act_ids, self._enc(st, act_ids, b_s))

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    def _make_jit(m_id: int) -> dict[int, Any]:
        def _fn(_p: Any, flat_u32: np.ndarray) -> np.ndarray:
            b_h = int(flat_u32.size) // 2
            tail_u32 = flat_u32[b_h:]
            return ((tail_u32.astype(np.int32) + m_id * 5) % 9).astype(np.int32)

        return dict.fromkeys(buckets, _fn)

    def _run_sched(
        *, n_slots: int, shortlist_m: int, disable_seg: bool = False
    ) -> tuple[np.ndarray, dict[str, Any], _SlotOrderPool]:
        tok = np.zeros((n_roots, 39, 128), dtype=np.uint16)
        if not disable_seg:
            for i in np.flatnonzero(is_s4w).tolist():
                tok[i, TOK_MATCH_ROW, TOK_MATCH_COL_IS_SOUTH4_PLUS] = bf1
        lg = np.full((n_roots, 32), -9.0, dtype=np.float32)
        lg[:, :shortlist_m] = np.linspace(1.2, 0.8, shortlist_m, dtype=np.float32)
        prep = {
            "n_hero": n_roots,
            "hero_tok_pad128_u16": tok,
            "hero_events_u32": np.zeros((n_roots, 72), dtype=np.uint32),
            "hero_event_lens": np.zeros((n_roots,), dtype=np.int32),
            "hero_desc_bk": np.zeros((n_roots, 32, 16), dtype=np.int8),
            "hero_legal_counts": np.full((n_roots,), shortlist_m, dtype=np.int32),
        }
        pool = _SlotOrderPool(n_slots)
        cfg = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            rollout_ckpts="m0.st,m1.st,m2.st",
            k_worlds=32,
            shortlist_m=shortlist_m,
            tau=0.025,
            margin_thr=2.0,
            max_rollout_ply=16,
            seq_halving=True,
        )
        eng = V8SearchEngine(
            cfg=cfg,
            mext=_MockMext(),
            eval_pool=_MockExtPool(),
            sp=pool,
            root_actor_fn=lambda *_a: {
                "action_logits": lg,
                "b1_probs": np.full((n_roots, 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((n_roots, 3, 34), 0.1, dtype=np.float32),
            },
            portfolio_infer_params=("p0", "p1", "p2"),
            portfolio_rollout_jits=(_make_jit(0), _make_jit(1), _make_jit(2)),
            pub_splits=pub_splits,
            rollout_buckets=buckets,
            wave_cap=512,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=-math.log(4.0),
            is_cpu=True,
        )
        assert eng.num_slots == min(6, n_slots)
        return eng.select_cohort_actions(0, prep), eng.telemetry.to_dict(), pool

    for m_c in (4, 5):
        a6, td6, pool6 = _run_sched(n_slots=6, shortlist_m=m_c, disable_seg=False)
        a4, td4, _ = _run_sched(n_slots=4, shortlist_m=m_c, disable_seg=False)
        aref, tdref, _ = _run_sched(n_slots=4, shortlist_m=m_c, disable_seg=True)
        np.testing.assert_array_equal(a6, a4)
        np.testing.assert_array_equal(a6, aref)
        for k in ("search_overrides", "latched_lanes", "total_lanes"):
            assert td6[k] == td4[k] == tdref[k]
        for k in ("crn_se", "jensen_gap", "ess_ratio"):
            assert math.isclose(td6[k], td4[k], abs_tol=1.0e-12)
            assert math.isclose(td6[k], tdref[k], abs_tol=1.0e-12)
        # First 3 Stage-0 loads in 6-slot pool MUST be the 3 S4W waves, followed by 3 E1-S3 waves!
        first6 = pool6.load_log[:6]
        assert [s4 for _, s4, _ in first6] == [True, True, True, False, False, False]
        assert [sid for sid, _, _ in first6] == [0, 1, 2, 3, 4, 5]
        assert [kw for _, _, kw in first6] == [0, 1, 2, 0, 1, 2]

    # Fix #3a: resolve_sb_buckets adds 2048 for production hero_buckets (>=512), preserves small
    # unit-test buckets, cuts 7850 items from 8 -> 4 launches bit-identically, and warms sb_actor!
    assert resolve_sb_buckets((32, 64, 128, 256, 384, 512, 640, 1024)) == (
        32,
        64,
        128,
        256,
        384,
        512,
        640,
        1024,
        2048,
    )
    assert resolve_sb_buckets((128, 256, 512)) == (128, 256, 512, 1024, 2048)
    assert resolve_sb_buckets((16, 32)) == (16, 32)

    n_sb = 7850
    rng_sb = np.random.default_rng(46003)
    sb_g = rng_sb.integers(0, 40, size=(n_sb,), dtype=np.int32)
    sb_k = rng_sb.integers(0, 64, size=(n_sb,), dtype=np.int32)
    sb_tok = rng_sb.integers(100, 9000, size=(n_sb, 39, 128), dtype=np.uint16)

    class _Sb7850Mext:
        def encode_safebayes_riichi_batch(self, *_a: Any) -> dict[str, Any]:
            return {
                "n_items": n_sb,
                "tok_pad128_u16": sb_tok,
                "events_u32": np.zeros((n_sb, 72), dtype=np.uint32),
                "event_lens": np.zeros((n_sb,), dtype=np.int32),
                "desc_bk": np.zeros((n_sb, 32, 16), dtype=np.int8),
                "legal_counts": np.full((n_sb,), 2, dtype=np.int32),
                "item_g": sb_g,
                "item_k": sb_k,
                "target_c_idx": np.zeros((n_sb,), dtype=np.int32),
                "has_riichi_mask": np.ones((40,), dtype=np.uint8),
                "post_tR_furiten_pen": np.zeros((40, 64), dtype=np.float32),
            }

    seen_sb_b: list[int] = []

    def _sb_7850_actor(tok: np.ndarray, *_a: Any) -> dict[str, Any]:
        b = int(tok.shape[0])
        seen_sb_b.append(b)
        lg = np.full((b, 32), -9.0, dtype=np.float32)
        lg[:, 0] = (tok[:, 0, 0].astype(np.float32) - 4500.0) / 3000.0
        lg[:, 1] = 0.0
        return {"action_logits": lg}

    ll_2048, _, _, _ = score_safebayes_riichi_batched(
        mext=_Sb7850Mext(),
        sp=None,
        sb_list=[b"S"] * 40,
        snaps_bytes=np.zeros((40, 4, 8), dtype=np.uint8),
        worlds_4x37=np.zeros((40, 64, 4, 37), dtype=np.uint8),
        world_valid=np.ones((40, 64), dtype=np.uint8),
        seed=1,
        root_actor_fn=_sb_7850_actor,
        hero_buckets=(32, 64, 128, 256, 512, 1024),
        sharding=None,
        eps=1.0e-4,
    )
    assert seen_sb_b == [2048, 2048, 2048, 2048]
    # Bit-exact parity vs 1024-bucket execution!
    seen_sb_b.clear()
    ll_small, _, _, _ = score_safebayes_riichi_batched(
        mext=_Sb7850Mext(),
        sp=None,
        sb_list=[b"S"] * 40,
        snaps_bytes=np.zeros((40, 4, 8), dtype=np.uint8),
        worlds_4x37=np.zeros((40, 64, 4, 37), dtype=np.uint8),
        world_valid=np.ones((40, 64), dtype=np.uint8),
        seed=1,
        root_actor_fn=_sb_7850_actor,
        hero_buckets=(256,),
        sharding=None,
        eps=1.0e-4,
    )
    np.testing.assert_allclose(ll_2048, ll_small, rtol=0.0, atol=1.0e-12)

    # Warmup warms sb_actor_jit at 2048 while keeping root_jit at hero_buckets only!
    import ml_dtypes

    wu_root_b: list[int] = []
    wu_sb_b: list[int] = []
    fake_jnp_w = types.ModuleType("jax.numpy")
    fake_jnp_w.bfloat16 = ml_dtypes.bfloat16  # type: ignore[attr-defined]
    fake_jax_w = types.ModuleType("jax")
    fake_jax_w.numpy = fake_jnp_w  # type: ignore[attr-defined]
    fake_jax_w.device_put = lambda x, _sh: x  # type: ignore[attr-defined]
    fake_jax_w.block_until_ready = lambda x: x  # type: ignore[attr-defined]
    fake_cfg_w = types.ModuleType("hydra3_tpu.config")
    fake_cfg_w.CAND_FEAT_COLS_V73 = 16  # type: ignore[attr-defined]
    fake_cfg_w.TOK_EXT_COLS_V73 = 32  # type: ignore[attr-defined]
    fake_pkg_w = types.ModuleType("hydra3_tpu")
    fake_pkg_w.config = fake_cfg_w  # type: ignore[attr-defined]
    with patch.dict(
        sys.modules,
        {
            "jax": fake_jax_w,
            "jax.numpy": fake_jnp_w,
            "hydra3_tpu": fake_pkg_w,
            "hydra3_tpu.config": fake_cfg_w,
        },
    ):
        warmup_v8_tpu_buckets(
            root_jit=lambda _p, tok, *_r: wu_root_b.append(int(tok.shape[0])),
            hero_fwd_p={},
            hero_buckets=(256, 1024),
            wire_v=6,
            jits_by_cfg={},
            portfolio_cfgs=(),
            portfolio_infs=(),
            rollout_buckets=(),
            pub_splits={},
            infonce_jit=None,
            infonce_params=None,
            infonce_use_physics=False,
            hero_width=64,
            k_prop=16,
            sh=None,
            sb_actor_jit=lambda _p, tok, *_r: wu_sb_b.append(int(tok.shape[0])),
        )
    assert wu_root_b == [256, 1024]
    assert wu_sb_b == [256, 1024, 2048]

    # Fix #3b: adaptive log_every at cohort_batch >= 1024.
    assert _resolve_progress_log_every(1024) == 25
    assert _resolve_progress_log_every(2048) == 25
    assert _resolve_progress_log_every(512) == 50
    assert _resolve_progress_log_every(1024, 10) == 10


def test_wave61b_stage7_joint_dfa_lpl_wiring() -> None:
    """Verify S7 L_PL calibration loader, mode resolvers, ADR guard, dispatch, and CLI wiring."""
    from hydra3_v8.balanced_compress import build_mahjong_compression_features_np
    from hydra3_v8.blind_fork_eval import build_arg_parser as build_bfe_parser
    from hydra3_v8.joint_dfa_proposal import (
        LplCalibrationParams,
        load_lpl_calibration,
        load_lpl_calibration_cached,
        resolve_proposal_mode,
        resolve_resampler,
    )

    # 1) load_lpl_calibration: default, flat JSON, 2-group arms JSON, and real mortal2k JSON.
    dflt = load_lpl_calibration(None)
    assert dflt == load_lpl_calibration("")
    assert math.isclose(dflt.alpha_bag, 0.9785, abs_tol=1.0e-12)
    assert math.isclose(dflt.alpha_tenpai, 0.4271, abs_tol=1.0e-12)
    assert dflt.beta_bag_34 is None and dflt.beta_tenpai_34 is None
    assert dflt.source == "default_mortal2k_lpl"

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        raw_bb = np.linspace(-0.2, 0.4, 34, dtype=np.float64)
        raw_bt = np.linspace(0.5, -0.1, 34, dtype=np.float64)
        flat_p = tmp / "flat_lpl.json"
        flat_p.write_text(
            json.dumps(
                {
                    "alpha_bag": 0.91,
                    "alpha_tenpai": 0.39,
                    "beta_bag_34": raw_bb.tolist(),
                    "beta_tenpai_34": raw_bt.tolist(),
                }
            ),
            encoding="utf-8",
        )
        p_flat = load_lpl_calibration(flat_p)
        assert math.isclose(p_flat.alpha_bag, 0.91, abs_tol=1.0e-12)
        assert math.isclose(p_flat.alpha_tenpai, 0.39, abs_tol=1.0e-12)
        assert p_flat.beta_bag_34 is not None and p_flat.beta_tenpai_34 is not None
        assert p_flat.beta_bag_34.shape == (34,) and p_flat.beta_bag_34.dtype == np.float64
        assert abs(float(np.mean(p_flat.beta_bag_34))) < 1.0e-12
        assert abs(float(np.mean(p_flat.beta_tenpai_34))) < 1.0e-12
        np.testing.assert_allclose(p_flat.beta_bag_34, raw_bb - np.mean(raw_bb), atol=1.0e-12)
        np.testing.assert_allclose(p_flat.beta_tenpai_34, raw_bt - np.mean(raw_bt), atol=1.0e-12)

        grp_p = tmp / "arms_group.json"
        grp_p.write_text(
            json.dumps(
                {
                    "best_calibrated": "lpl_linear",
                    "arms": {
                        "lpl_linear": {
                            "fitted_params": {
                                "alpha_bag": 0.96,
                                "alpha_tenpai": 0.44,
                                "beta_bag_group": {"simples": -0.02, "orphans": 0.05},
                                "beta_tenpai_group": {"simples": -0.06, "orphans": 0.10},
                            }
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        p_grp = load_lpl_calibration(grp_p)
        assert math.isclose(p_grp.alpha_bag, 0.96, abs_tol=1.0e-12)
        assert math.isclose(p_grp.alpha_tenpai, 0.44, abs_tol=1.0e-12)
        assert p_grp.beta_bag_34 is not None and p_grp.beta_tenpai_34 is not None
        assert abs(float(np.mean(p_grp.beta_tenpai_34))) < 1.0e-12
        # Orphan face 0 (1m) and honor 27 (East) > simple face 1 (2m) by exact 0.16!
        assert math.isclose(
            float(p_grp.beta_tenpai_34[0] - p_grp.beta_tenpai_34[1]), 0.16, abs_tol=1.0e-12
        )
        assert math.isclose(
            float(p_grp.beta_tenpai_34[27] - p_grp.beta_tenpai_34[1]), 0.16, abs_tol=1.0e-12
        )

        # Real probe_joint_dfa_lpl_mortal2k.json schema check when present in workspace.
        real_j = Path(_REPO_ROOT) / "v8/evals/p2_wave54_sol_p2b/probe_joint_dfa_lpl_mortal2k.json"
        if real_j.is_file():
            p_real = load_lpl_calibration(real_j)
            assert math.isclose(p_real.alpha_bag, 0.9785400911415638, abs_tol=1.0e-12)
            assert math.isclose(p_real.alpha_tenpai, 0.4271061582422067, abs_tol=1.0e-12)
            assert p_real.beta_bag_34 is not None and p_real.beta_tenpai_34 is not None
            assert p_real.beta_bag_34.shape == (34,) and p_real.beta_tenpai_34.shape == (34,)
            assert abs(float(np.mean(p_real.beta_bag_34))) < 1.0e-12
            assert abs(float(np.mean(p_real.beta_tenpai_34))) < 1.0e-12
            assert p_real.source.endswith(":lpl_linear")

        # 2) Mode resolvers: 100% backward compatibility + explicit overrides + invalid guards.
        assert resolve_proposal_mode("", False) == "legacy"
        assert resolve_proposal_mode("", True) == "constructive"
        assert resolve_proposal_mode("legacy", True) == "legacy"
        assert resolve_proposal_mode("constructive", False) == "constructive"
        assert resolve_proposal_mode("joint_dfa_lpl", False) == "joint_dfa_lpl"
        _assert_raises(ValueError, "--proposal-mode", resolve_proposal_mode, "bogus", False)

        assert resolve_resampler("", False) == "vdc"
        assert resolve_resampler("", True) == "box_split_cube"
        assert resolve_resampler("vdc", True) == "vdc"
        assert resolve_resampler("box_split_cube", False) == "box_split_cube"
        _assert_raises(ValueError, "--resampler", resolve_resampler, "bogus", False)

        # 3) CLI parsing, ADR-V8-KILL-SAFEBAYES guard, and blind_fork_eval CLI wiring.
        parser = build_arg_parser()
        args_s7 = parser.parse_args(
            [
                "--cand-ckpt",
                "a.st",
                "--opp-ckpt",
                "b.st",
                "--proposal-mode",
                "joint_dfa_lpl",
                "--resampler",
                "box_split_cube",
                "--lpl-calib-json",
                str(flat_p),
                "--joint-dfa-mode",
                "scarcity_seq",
                "--k-worlds",
                "64",
            ]
        )
        cfg_s7 = V8SearchConfig(**vars(args_s7))
        cfg_s7.validate()
        assert cfg_s7.proposal_mode == "joint_dfa_lpl"
        assert cfg_s7.resampler == "box_split_cube"
        assert cfg_s7.lpl_calib_json == str(flat_p)
        assert cfg_s7.joint_dfa_mode == "scarcity_seq"

        _assert_raises(
            ValueError,
            "ADR-V8-KILL-SAFEBAYES",
            V8SearchConfig(
                cand_ckpt="a.st",
                opp_ckpt="b.st",
                proposal_mode="joint_dfa_lpl",
                safebayes_eta=0.25,
            ).validate,
        )
        _assert_raises(
            ValueError,
            "--cube-compress",
            V8SearchConfig(
                cand_ckpt="a.st",
                opp_ckpt="b.st",
                resampler="box_split_cube",
                k_worlds=16,
            ).validate,
        )

        bfe_p = build_bfe_parser()
        a_cmp = bfe_p.parse_args(
            [
                "compare",
                "--bank",
                "b.npz",
                "--cand-ckpt",
                "a.st",
                "--proposal-mode",
                "joint_dfa_lpl",
                "--resampler",
                "box_split_cube",
                "--lpl-calib-json",
                str(flat_p),
                "--joint-dfa-mode",
                "scarcity_imh",
            ]
        )
        assert a_cmp.proposal_mode == "joint_dfa_lpl" and a_cmp.resampler == "box_split_cube"
        a_cal = bfe_p.parse_args(
            [
                "calibrate-sb",
                "--bank",
                "b.npz",
                "--cand-ckpt",
                "a.st",
                "--infonce-ckpt",
                "ic.st",
                "--proposal-mode",
                "joint_dfa_lpl",
                "--safebayes-eta",
                "0.0",
            ]
        )
        assert a_cal.proposal_mode == "joint_dfa_lpl" and a_cal.safebayes_eta == 0.0

        # 4) sample_hard_worlds dispatch with fake mext: arg forwarding, telemetry, and seq weights.
        rng = np.random.default_rng(61026)
        g_cnt, k_prop, k_w = 2, 48, 32
        w_pool = rng.integers(0, 4, size=(g_cnt, k_prop, 4, 37), dtype=np.uint8)
        for k_i in range(k_prop):
            w_pool[:, k_i, 0, 0] = k_i
        wv_pool = np.ones((g_cnt, k_prop), dtype=np.uint8)
        lw_seq = rng.normal(0.0, 0.7, size=(g_cnt, k_prop)).astype(np.float64)
        ic_sc = rng.normal(0.0, 0.9, size=(g_cnt, k_prop)).astype(np.float32)
        phys_pool = np.zeros((g_cnt, k_prop, 3, 4), dtype=np.uint32)
        for g in range(g_cnt):
            for k_i in range(k_prop):
                ten = int(k_i % 2 == 0)
                lr = (1 << (4 + (k_i % 3))) if ten else 0
                phys_pool[g, k_i, 0, 0] = lr
                phys_pool[g, k_i, 0, 1] = lr
                phys_pool[g, k_i, 0, 2] = (ten << 4) | (((k_i % 4) + 1) << 16) | ((k_i % 4) << 24)

        seen_calls: list[dict[str, Any]] = []

        class _FakeJointDfaMext:
            def sample_joint_dfa_worlds_batch(
                self,
                sp_in: Any,
                sb_in: list[bytes],
                b1_in: np.ndarray | None,
                b2_in: np.ndarray | None,
                **kw: Any,
            ) -> dict[str, Any]:
                seen_calls.append({"sp": sp_in, "sb": sb_in, "b1": b1_in, "b2": b2_in, **kw})
                kk = int(kw["K"])
                is_seq = kw["mode"] == "scarcity_seq"
                return {
                    "worlds_4x37": w_pool[:, :kk].copy(),
                    "world_valid": wv_pool[:, :kk].copy(),
                    "log_weight_f64": (
                        lw_seq[:, :kk].copy() if is_seq else np.zeros((g_cnt, kk), dtype=np.float64)
                    ),
                    "accept_rate_f64": np.array([0.85, 0.95], dtype=np.float64),
                    "fallback_count": 1,
                    "active_modes_total": 3,
                    "raw_riichi_invalid": 2,
                }

            def compute_world_physics_batch(
                self, _sp: Any, _sb: list[bytes], worlds: np.ndarray, *_a: Any
            ) -> np.ndarray:
                return phys_pool[:, : int(worlds.shape[1])].copy()

        tok_h = np.zeros((g_cnt, 39, 128), dtype=np.uint16)
        b1_h = np.full((g_cnt, 4, 37), 0.25, dtype=np.float32)
        b2_h = np.full((g_cnt, 3, 34), 0.1, dtype=np.float32)
        sl_faces = np.array([[4, 5, 6, -1], [4, 5, -1, -1]], dtype=np.int32)
        sb_list = [b"ROOT0", b"ROOT1"]
        load_lpl_calibration_cached.cache_clear()

        # 4a) Direct runtime guard inside sample_hard_worlds rejects safebayes_eta > 0.
        _assert_raises(
            ValueError,
            "ADR-V8-KILL-SAFEBAYES",
            sample_hard_worlds,
            cfg=V8SearchConfig(
                cand_ckpt="a.st",
                opp_ckpt="b.st",
                k_worlds=k_w,
                proposal_mode="joint_dfa_lpl",
                safebayes_eta=0.1,
            ),
            mext=_FakeJointDfaMext(),
            sp="SP",
            telemetry=V8SearchTelemetry(),
            b2_logit_bias=-1.0,
            infonce_score_fn=None,
            infonce_params=None,
            infonce_use_physics=False,
            sharding=None,
            sb_list=sb_list,
            tok_h=tok_h,
            b1_h=b1_h,
            b2_h=b2_h,
            enc_h=None,
            seed_u64=77,
        )

        # 4b) scarcity_imh direct call: verify exact forwarded args, uniform weights, and telemetry.
        tel_imh = V8SearchTelemetry()
        cfg_imh = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=k_w,
            proposal_mode="joint_dfa_lpl",
            lpl_calib_json=str(flat_p),
            joint_dfa_mode="scarcity_imh",
        )
        w_imh, wv_imh, wt_imh = sample_hard_worlds(
            cfg=cfg_imh,
            mext=_FakeJointDfaMext(),
            sp="SP0",
            telemetry=tel_imh,
            b2_logit_bias=-1.25,
            infonce_score_fn=None,
            infonce_params=None,
            infonce_use_physics=False,
            sharding=None,
            sb_list=sb_list,
            tok_h=tok_h,
            b1_h=b1_h,
            b2_h=b2_h,
            enc_h=None,
            seed_u64=101,
            b2_is_nwm=False,
        )
        assert w_imh.shape == (g_cnt, k_w, 4, 37) and wv_imh.shape == (g_cnt, k_w)
        np.testing.assert_allclose(wt_imh, np.ones((g_cnt, k_w), dtype=np.float64), atol=1.0e-12)
        c0 = seen_calls[-1]
        assert c0["sp"] == "SP0" and c0["K"] == k_w and c0["seed"] == 101
        assert math.isclose(c0["b2_logit_bias"], -1.25, abs_tol=1.0e-12)
        assert c0["b2_is_nwm"] is False and c0["mode"] == "scarcity_imh"
        assert c0["burn_in"] == 8 and c0["n_chains"] == 16 and c0["delta"] == 0.25
        assert c0["non_riichi_genbutsu"] is True
        assert math.isclose(c0["alpha_bag"], 0.91, abs_tol=1.0e-12)
        assert math.isclose(c0["alpha_tenpai"], 0.39, abs_tol=1.0e-12)
        np.testing.assert_allclose(c0["beta_bag_34"], p_flat.beta_bag_34, atol=1.0e-12)
        np.testing.assert_allclose(c0["beta_tenpai_34"], p_flat.beta_tenpai_34, atol=1.0e-12)
        td_imh = tel_imh.to_dict()
        assert td_imh["joint_dfa_roots"] == g_cnt
        assert math.isclose(td_imh["joint_dfa_accept_rate"], 0.90, abs_tol=1.0e-12)
        assert td_imh["joint_dfa_fallbacks"] == 1
        assert td_imh["joint_dfa_active_modes_total"] == 3
        assert tel_imh.riichi_invalid_worlds == 2
        summ_imh = build_v8_summary_dict(
            {},
            td_imh,
            cfg_imh,
            vgrp_path=Path("vgrp.bin"),
            portfolio_paths=("a.st",),
            infonce_use_physics=False,
            b2_bias=-1.25,
        )
        assert summ_imh["joint_dfa_roots"] == g_cnt
        assert summ_imh["search_proposal_mode"] == "joint_dfa_lpl"
        assert summ_imh["search_resampler"] == "vdc"
        # Non-joint-DFA summary omits joint_dfa_* telemetry cleanly.
        summ_leg = build_v8_summary_dict(
            {},
            V8SearchTelemetry().to_dict(),
            V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st"),
            vgrp_path=Path("vgrp.bin"),
            portfolio_paths=("a.st",),
            infonce_use_physics=False,
            b2_bias=0.0,
        )
        assert "joint_dfa_roots" not in summ_leg

        # 4c) scarcity_seq direct weights + scarcity_seq + InfoNCE + box_split_cube moments!
        cfg_seq_dir = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=k_w,
            proposal_mode="joint_dfa_lpl",
            joint_dfa_mode="scarcity_seq",
        )
        _, _, wt_seq_dir = sample_hard_worlds(
            cfg=cfg_seq_dir,
            mext=_FakeJointDfaMext(),
            sp="SP1",
            telemetry=V8SearchTelemetry(),
            b2_logit_bias=-1.25,
            infonce_score_fn=None,
            infonce_params=None,
            infonce_use_physics=False,
            sharding=None,
            sb_list=sb_list,
            tok_h=tok_h,
            b1_h=b1_h,
            b2_h=b2_h,
            enc_h=None,
            seed_u64=202,
            b2_is_nwm=True,
        )
        assert seen_calls[-1]["b2_is_nwm"] is True and seen_calls[-1]["b2_logit_bias"] == 0.0
        exp_seq_w = np.exp(lw_seq[:, :k_w] - np.max(lw_seq[:, :k_w], axis=1, keepdims=True))
        np.testing.assert_allclose(wt_seq_dir, exp_seq_w, atol=1.0e-12)

        cfg_seq_cube = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=k_w,
            k_prop=k_prop,
            infonce_ckpt="ic.st",
            infonce_temp=1.25,
            proposal_mode="joint_dfa_lpl",
            resampler="box_split_cube",
            joint_dfa_mode="scarcity_seq",
        )

        def _ic_fn(_p: Any, _e: Any, w_pad: np.ndarray, *_r: Any) -> np.ndarray:
            out = np.zeros((int(w_pad.shape[0]), k_prop), dtype=np.float32)
            out[:g_cnt] = ic_sc
            return out

        w_sc, _, wt_sc = sample_hard_worlds(
            cfg=cfg_seq_cube,
            mext=_FakeJointDfaMext(),
            sp="SP2",
            telemetry=V8SearchTelemetry(),
            b2_logit_bias=0.0,
            infonce_score_fn=_ic_fn,
            infonce_params="p",
            infonce_use_physics=True,
            sharding=None,
            sb_list=sb_list,
            tok_h=tok_h,
            b1_h=b1_h,
            b2_h=b2_h,
            enc_h=np.zeros((g_cnt, 39, 8), dtype=np.float32),
            seed_u64=303,
            shortlist_tile_faces=sl_faces,
        )
        assert seen_calls[-1]["K"] == k_prop and seen_calls[-1]["mode"] == "scarcity_seq"
        phi_ref = build_mahjong_compression_features_np(
            w_pool, phys_pool, tok_h, sl_faces, max_features=15
        )
        for g in range(g_cnt):
            comb_lw = lw_seq[g] + ic_sc[g].astype(np.float64) / 1.25
            ex = np.exp(comb_lw - np.max(comb_lw))
            mu_tgt = (ex / np.sum(ex)) @ phi_ref[g]
            for sl_half in (slice(0, k_w // 2), slice(k_w // 2, k_w)):
                idx_h = w_sc[g, sl_half, 0, 0].astype(np.intp)
                mu_h = (2.0 * wt_sc[g, sl_half]) @ phi_ref[g, idx_h]
                assert float(np.max(np.abs(mu_h - mu_tgt))) < 1.0e-11
        assert isinstance(LplCalibrationParams(), LplCalibrationParams)

        # 5) blind_fork_eval._sample_worlds_semi_oracle_chunk under joint_dfa_lpl + box_split_cube.
        from hydra3_v8.blind_fork_eval import _sample_worlds_semi_oracle_chunk

        so_mod = types.SimpleNamespace(
            hero_meta={},
            infonce_jit=None,
            infonce_params=None,
            infonce_use_physics=False,
            sharding=None,
        )
        w_so, wv_so, wt_so, so_st = _sample_worlds_semi_oracle_chunk(
            cfg=V8SearchConfig(
                cand_ckpt="a.st",
                opp_ckpt="b.st",
                k_worlds=k_w,
                k_prop=k_prop,
                proposal_mode="joint_dfa_lpl",
                resampler="box_split_cube",
                joint_dfa_mode="scarcity_imh",
                lpl_calib_json=str(flat_p),
            ),
            mext=_FakeJointDfaMext(),
            sp="SP_SO",
            mod=so_mod,
            b2_bias=-1.0,
            sb_c=sb_list,
            tok_c=tok_h,
            b1_c=b1_h,
            b2_c=b2_h,
            enc_c=None,
            seed_c=404,
            ctm=np.zeros((g_cnt, 34), dtype=np.float32),
            sl_mask=np.zeros((g_cnt, 34), dtype=np.float32),
            sb_sn=None,
            sb_mk=None,
            w_true_c=w_pool[:, 0].copy(),
            phys_true_c=phys_pool[:, 0].copy(),
            wtv_c=np.ones((g_cnt,), dtype=np.uint8),
            mode="tenpai_non_rii",
            shortlist_tile_faces=sl_faces,
        )
        assert w_so.shape == (g_cnt, k_w, 4, 37) and wv_so.shape == (g_cnt, k_w)
        assert wt_so.shape == (g_cnt, k_w) and so_st["n_roots"] == float(g_cnt)
        assert seen_calls[-1]["sp"] == "SP_SO" and seen_calls[-1]["mode"] == "scarcity_imh"


def test_wave66b_report6_defensive_mis_and_rank_cube_wiring() -> None:
    """Verify Report #6 defensive_mis (128/32/32 + log_w_mis_f64) and rank_cube (Stage 0 + Stage 2)."""
    from hydra3_v8._runtime import recompress_rank_cube_stage2_survivors_np
    from hydra3_v8.balanced_compress import (
        build_action_diff_compression_features_np,
        compute_compression_ess_stats,
    )
    from hydra3_v8.blind_fork_eval import _sample_worlds_semi_oracle_chunk
    from hydra3_v8.blind_fork_eval import build_arg_parser as build_bfe_parser
    from hydra3_v8.joint_dfa_proposal import (
        load_lpl_calibration_cached,
        resolve_proposal_mode,
        resolve_resampler,
        split_defensive_mis_budget,
    )

    # 1) Budget splitter, mode resolvers, CLI choices, and ADR-V8-KILL-SAFEBAYES guards.
    assert split_defensive_mis_budget(192) == (128, 32, 32)
    for kp in (1, 2, 3, 6, 32, 48, 64, 96, 191, 192):
        ko, kr, kh = split_defensive_mis_budget(kp)
        assert ko + kr + kh == kp
        assert ko >= 1 and kr >= 0 and kh >= 0
        assert 3 * ko >= 2 * kp  # strict >= 2/3 defensive MIS bound
    _assert_raises(ValueError, "k_prop", split_defensive_mis_budget, 0)
    _assert_raises(ValueError, "k_prop", split_defensive_mis_budget, -8)

    assert resolve_proposal_mode("defensive_mis", False) == "defensive_mis"
    assert resolve_proposal_mode("defensive_mis", True) == "defensive_mis"
    assert resolve_resampler("rank_cube", False) == "rank_cube"
    assert resolve_resampler("rank_cube", True) == "rank_cube"

    parser = build_arg_parser()
    args_r6 = parser.parse_args(
        [
            "--cand-ckpt",
            "a.st",
            "--opp-ckpt",
            "b.st",
            "--proposal-mode",
            "defensive_mis",
            "--resampler",
            "rank_cube",
            "--k-worlds",
            "64",
            "--k-prop",
            "192",
            "--seq-halving",
        ]
    )
    cfg_r6 = V8SearchConfig(**vars(args_r6))
    cfg_r6.validate()
    assert cfg_r6.proposal_mode == "defensive_mis" and cfg_r6.resampler == "rank_cube"

    _assert_raises(
        ValueError,
        "ADR-V8-KILL-SAFEBAYES",
        V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            proposal_mode="defensive_mis",
            safebayes_eta=0.25,
        ).validate,
    )
    _assert_raises(
        ValueError,
        "--cube-compress",
        V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            resampler="rank_cube",
            k_worlds=16,
        ).validate,
    )
    _assert_raises(
        ValueError,
        "--cube-compress",
        V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            resampler="rank_cube",
            k_worlds=33,
        ).validate,
    )

    bfe_p = build_bfe_parser()
    for sub_cmd, extra in (
        ("compare", ["--bank", "b.npz", "--cand-ckpt", "a.st"]),
        ("calibrate-sb", ["--bank", "b.npz", "--cand-ckpt", "a.st", "--infonce-ckpt", "ic.st"]),
        ("diagnose-gap", ["--bank", "b.npz", "--cand-ckpt", "a.st"]),
    ):
        ns = bfe_p.parse_args(
            [sub_cmd, *extra, "--proposal-mode", "defensive_mis", "--resampler", "rank_cube"]
        )
        assert ns.proposal_mode == "defensive_mis" and ns.resampler == "rank_cube"

    # 2) Build rich 192-world defensive MIS synthetic pool (G=3, M=4 distinct shortlist faces).
    rng = np.random.default_rng(66026)
    g_cnt, k_prop, k_w = 3, 192, 64
    w_pool = rng.integers(0, 4, size=(g_cnt, k_prop, 4, 37), dtype=np.uint8)
    for k_i in range(k_prop):
        w_pool[:, k_i, 0, 0] = k_i  # unique index tag per world in [0, 191]
    wv_pool = np.ones((g_cnt, k_prop), dtype=np.uint8)
    # Include 2 zero-retry dead-end slots on root 0 with log_w_mis=-inf (Report #6 section 11.3).
    wv_pool[0, 190:] = 0

    lw_mis = rng.normal(0.0, 1.8, size=(g_cnt, k_prop)).astype(np.float64)
    lw_mis[0, 0] = 6.0  # strong heavy-world peak to exercise box-split rank cap!
    lw_mis[0, 190:] = -np.inf
    lw_base = lw_mis - 0.15
    ic_sc = rng.normal(0.0, 0.9, size=(g_cnt, k_prop)).astype(np.float32)

    branch_id = np.zeros((g_cnt, k_prop), dtype=np.uint8)
    branch_id[:, 128:160] = 1
    branch_id[:, 160:192] = 2
    in_e = np.zeros((g_cnt, k_prop), dtype=np.uint8)
    in_e[:, 128:192] = 1
    in_e[0, 190:] = 0
    in_v = np.zeros((g_cnt, k_prop), dtype=np.uint8)
    in_v[:, 160:192] = 1
    in_v[0, 190:] = 0

    sl_faces = np.array([[4, 13, 22, 31], [1, 7, 15, 28], [2, 10, 18, 29]], dtype=np.int32)
    tok_h = np.zeros((g_cnt, 39, 128), dtype=np.uint16)

    def _f32_to_bf16_u16(val: float) -> np.uint16:
        return np.uint16(int(np.asarray(val, dtype=np.float32).view(np.uint32)) >> 16)

    for g in range(g_cnt):
        for s_i, sc_v in enumerate((25000.0, 32000.0, 21000.0, 22000.0)):
            tok_h[g, 34 + s_i, 12] = _f32_to_bf16_u16(sc_v / 100000.0)
        tok_h[g, 35 + (g % 3), 4] = _f32_to_bf16_u16(1.0)
        tok_h[g, 38, 7] = _f32_to_bf16_u16(0.75)
        tok_h[g, 38, 12] = _f32_to_bf16_u16(2.0 / 8.0)
        tok_h[g, 38, 13] = _f32_to_bf16_u16(1.0 / 4.0)
    # Mark root 1 as Oorasu so S4/West cross-stage overlap path also runs in engine test!
    tok_h[1, TOK_MATCH_ROW, TOK_MATCH_COL_IS_OORASU] = _f32_to_bf16_u16(1.0)

    phys_pool = np.zeros((g_cnt, k_prop, 3, 4), dtype=np.uint32)
    for g in range(g_cnt):
        for k_i in range(k_prop):
            if wv_pool[g, k_i] == 0:
                continue
            for o in range(3):
                if rng.random() < 0.25:
                    f_pick = int(sl_faces[g, int(rng.integers(0, 4))])
                    if f_pick < 32:
                        phys_pool[g, k_i, o, 0] |= np.uint32(1 << f_pick)
                        phys_pool[g, k_i, o, 1] |= np.uint32(1 << f_pick)
                    else:
                        phys_pool[g, k_i, o, 2] |= np.uint32(1 << (2 + (f_pick - 32)))
                    phys_pool[g, k_i, o, 2] |= np.uint32(1 << 4)
                    bp_pick = int(rng.choice([240, 480, 960, 2000, 3000]))
                    phys_pool[g, k_i, o, 3] = np.uint32((bp_pick // 10) << 14)

    seen_mis: list[dict[str, Any]] = []

    class _FakeMisMext:
        def sample_defensive_mis_worlds_batch(
            self,
            sp_in: Any,
            sb_in: list[bytes],
            b1_in: np.ndarray | None,
            b2_in: np.ndarray | None,
            sl_in: np.ndarray | None,
            **kw: Any,
        ) -> dict[str, Any]:
            seen_mis.append({"sp": sp_in, "sb": sb_in, "b1": b1_in, "b2": b2_in, "sl": sl_in, **kw})
            kk = int(kw["k_ordinary"]) + int(kw["k_marked_ron"]) + int(kw["k_marked_hv"])
            gn = len(sb_in)
            return {
                "worlds_4x37": w_pool[:gn, :kk].copy(),
                "world_valid": wv_pool[:gn, :kk].copy(),
                "log_w_mis_f64": lw_mis[:gn, :kk].copy(),
                "log_w_base_f64": lw_base[:gn, :kk].copy(),
                "branch_id_u8": branch_id[:gn, :kk].copy(),
                "in_e_u8": in_e[:gn, :kk].copy(),
                "in_v_u8": in_v[:gn, :kk].copy(),
                "p_e_f64": np.full((gn,), 0.12, dtype=np.float64),
                "p_v_f64": np.full((gn,), 0.03, dtype=np.float64),
                "target_seat_i32": np.zeros((gn,), dtype=np.int32),
                "dead_end_count": 2,
                "fallback_count": 0,
                "raw_riichi_invalid": 3,
            }

        def compute_world_physics_batch(
            self, _sp: Any, sb_in: list[bytes], worlds: np.ndarray, *_a: Any
        ) -> np.ndarray:
            gn = len(sb_in)
            kk = int(worlds.shape[1])
            if kk == k_prop:
                return phys_pool[:gn, :kk].copy()
            # Map compressed world tags back to source physics for any downstream call.
            out = np.zeros((gn, kk, 3, 4), dtype=np.uint32)
            for gi in range(gn):
                idx_t = worlds[gi, :, 0, 0].astype(np.intp)
                out[gi] = phys_pool[gi, idx_t]
            return out

    sb_list = [f"MIS{i}".encode() for i in range(g_cnt)]
    b1_h = np.full((g_cnt, 4, 37), 0.25, dtype=np.float32)
    b2_h = np.full((g_cnt, 3, 34), 0.1, dtype=np.float32)
    load_lpl_calibration_cached.cache_clear()

    # 2a) Runtime guard inside sample_hard_worlds rejects defensive_mis + safebayes_eta > 0.
    _assert_raises(
        ValueError,
        "ADR-V8-KILL-SAFEBAYES",
        sample_hard_worlds,
        cfg=V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=k_w,
            proposal_mode="defensive_mis",
            safebayes_eta=0.1,
        ),
        mext=_FakeMisMext(),
        sp="SP",
        telemetry=V8SearchTelemetry(),
        b2_logit_bias=-1.0,
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=sb_list,
        tok_h=tok_h,
        b1_h=b1_h,
        b2_h=b2_h,
        enc_h=None,
        seed_u64=661,
        shortlist_tile_faces=sl_faces,
    )

    # 2b) sample_hard_worlds with defensive_mis + InfoNCE + rank_cube + stage2_ctx!
    tel_ic = V8SearchTelemetry()
    s2_ctx: dict[str, Any] = {}
    cfg_ic = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=k_w,
        k_prop=k_prop,
        infonce_ckpt="ic.st",
        infonce_temp=1.25,
        proposal_mode="defensive_mis",
        resampler="rank_cube",
    )

    def _ic_fn(_p: Any, _e: Any, w_pad: np.ndarray, *_r: Any) -> np.ndarray:
        out = np.zeros((int(w_pad.shape[0]), k_prop), dtype=np.float32)
        out[:g_cnt] = ic_sc
        return out

    w_rc, wv_rc, wt_rc = sample_hard_worlds(
        cfg=cfg_ic,
        mext=_FakeMisMext(),
        sp="SP_MIS",
        telemetry=tel_ic,
        b2_logit_bias=-1.25,
        infonce_score_fn=_ic_fn,
        infonce_params="ic_p",
        infonce_use_physics=True,
        sharding=None,
        sb_list=sb_list,
        tok_h=tok_h,
        b1_h=b1_h,
        b2_h=b2_h,
        enc_h=np.zeros((g_cnt, 39, 8), dtype=np.float32),
        seed_u64=6601,
        b2_is_nwm=False,
        shortlist_tile_faces=sl_faces,
        rank_cube_stage2_ctx=s2_ctx,
    )
    assert w_rc.shape == (g_cnt, k_w, 4, 37) and wv_rc.shape == (g_cnt, k_w)
    assert wt_rc.shape == (g_cnt, k_w)
    c_mis = seen_mis[-1]
    assert c_mis["k_ordinary"] == 128 and c_mis["k_marked_ron"] == 32 and c_mis["k_marked_hv"] == 32
    assert c_mis["sl"].dtype == np.int32 and c_mis["sl"].shape == (g_cnt, 4)
    assert c_mis["use_a2_mixture"] is True and c_mis["non_riichi_genbutsu"] is True
    assert math.isclose(c_mis["scarcity_delta"], 0.25, abs_tol=1.0e-12)
    assert math.isclose(c_mis["b2_logit_bias"], -1.25, abs_tol=1.0e-12)

    # Exact pathwise preservation of all 3 paired action differences C_{1b}, C_{2b}, C_{3b} (<1e-11)
    # and Stage-0 sharp rank<=4 bound: max_w <= 1/29, ESS_slot >= 29.0!
    _, ctrl_all = build_action_diff_compression_features_np(phys_pool, tok_h, sl_faces)
    for g in range(g_cnt):
        vg = wv_pool[g] > 0
        comb_lw = np.where(vg, lw_mis[g] + ic_sc[g].astype(np.float64) / 1.25, -np.inf)
        mx = float(np.max(comb_lw[vg]))
        ex = np.where(vg, np.exp(np.maximum(comb_lw - mx, -700.0)), 0.0)
        p_g = ex / float(np.sum(ex))

        w_s0 = 2.0 * wt_rc[g, :32]
        idx_s0 = w_rc[g, :32, 0, 0].astype(np.intp)
        assert bool(np.all(wv_pool[g, idx_s0] > 0))  # zero dead-ends selected!
        assert float(np.max(w_s0)) <= 1.0 / 29.0 + 1.0e-12
        ess_s0, ess_h0 = compute_compression_ess_stats(idx_s0, w_s0)
        assert float(ess_s0) >= 29.0 - 1.0e-9
        assert 0.0 < float(ess_h0) <= float(ess_s0) + 1.0e-9
        for c_col in (1, 2, 3):
            diff_exact = float(p_g @ (ctrl_all[g, :, c_col] - ctrl_all[g, :, 0]))
            diff_comp = float(w_s0 @ (ctrl_all[g, idx_s0, c_col] - ctrl_all[g, idx_s0, 0]))
            assert abs(diff_comp - diff_exact) < 1.0e-11

    # Stage-2 survivor re-compression on finalists (1, 2): max_w <= 1/31, ESS_slot >= 31.0!
    surv_cols = np.array([[1, 2], [0, 3], [2, 3]], dtype=np.int32)
    ess_s1, ess_h1 = recompress_rank_cube_stage2_survivors_np(
        s2_ctx, w_rc, wv_rc, wt_rc, survivor_cols=surv_cols
    )
    for g in range(g_cnt):
        assert float(ess_s1[g]) >= 31.0 - 1.0e-9
        assert 0.0 < float(ess_h1[g]) <= float(ess_s1[g]) + 1.0e-9
        w_s1 = 2.0 * wt_rc[g, 32:64]
        idx_s1 = w_rc[g, 32:64, 0, 0].astype(np.intp)
        assert float(np.max(w_s1)) <= 1.0 / 31.0 + 1.0e-12
        assert math.isclose(float(np.sum(wt_rc[g])), 1.0, abs_tol=1.0e-12)
        vg = wv_pool[g] > 0
        comb_lw = np.where(vg, lw_mis[g] + ic_sc[g].astype(np.float64) / 1.25, -np.inf)
        ex = np.where(vg, np.exp(np.maximum(comb_lw - float(np.max(comb_lw[vg])), -700.0)), 0.0)
        p_g = ex / float(np.sum(ex))
        c0, c1 = int(surv_cols[g, 0]), int(surv_cols[g, 1])
        d_ex = float(p_g @ (ctrl_all[g, :, c0] - ctrl_all[g, :, c1]))
        d_cp = float(w_s1 @ (ctrl_all[g, idx_s1, c0] - ctrl_all[g, idx_s1, c1]))
        assert abs(d_cp - d_ex) < 1.0e-11

    # Verify telemetry fields & clean omission on default telemetry!
    td_ic = tel_ic.to_dict()
    assert td_ic["mis_roots"] == g_cnt
    assert td_ic["mis_dead_ends"] == 2
    assert td_ic["mis_in_e_count"] == int(np.sum((wv_pool > 0) & (in_e > 0)))
    assert td_ic["mis_in_v_count"] == int(np.sum((wv_pool > 0) & (in_v > 0)))
    assert td_ic["riichi_invalid_worlds"] == 3
    assert td_ic["cube_ess_roots"] == g_cnt
    assert td_ic["cube_ess_slot"] >= 29.0 - 1.0e-9
    assert 0.0 < td_ic["cube_ess_hidden"] <= td_ic["cube_ess_slot"] + 1.0e-9

    td_empty = V8SearchTelemetry().to_dict()
    assert "mis_roots" not in td_empty and "cube_ess_roots" not in td_empty
    assert "cube_ess_slot" not in td_empty and "cube_ess_hidden" not in td_empty
    summ_r6 = build_v8_summary_dict(
        {},
        td_ic,
        cfg_ic,
        vgrp_path=Path("vgrp.bin"),
        portfolio_paths=("a.st",),
        infonce_use_physics=True,
        b2_bias=-1.25,
    )
    assert summ_r6["search_proposal_mode"] == "defensive_mis"
    assert summ_r6["search_resampler"] == "rank_cube"
    assert summ_r6["search_cube_compress"] is True
    assert summ_r6["mis_roots"] == g_cnt and summ_r6["cube_ess_roots"] == g_cnt

    # 2c) Direct Stage-0 defensive_mis (no InfoNCE, no Cube) forwards exact exp(log_w_mis - max)!
    _, wv_dir, wt_dir = sample_hard_worlds(
        cfg=V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=k_prop,
            proposal_mode="defensive_mis",
        ),
        mext=_FakeMisMext(),
        sp="SP_DIR",
        telemetry=V8SearchTelemetry(),
        b2_logit_bias=-1.25,
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=sb_list,
        tok_h=tok_h,
        b1_h=b1_h,
        b2_h=b2_h,
        enc_h=None,
        seed_u64=6602,
        b2_is_nwm=True,
        shortlist_tile_faces=sl_faces,
    )
    assert seen_mis[-1]["b2_is_nwm"] is True and seen_mis[-1]["b2_logit_bias"] == 0.0
    assert wt_dir[0, 190] == 0.0 and wt_dir[0, 191] == 0.0 and int(wv_dir[0, 190]) == 0
    for g in range(g_cnt):
        vg = wv_pool[g] > 0
        exp_w = np.where(vg, np.exp(lw_mis[g] - float(np.max(lw_mis[g, vg]))), 0.0)
        np.testing.assert_allclose(wt_dir[g], exp_w, atol=1.0e-12)

    # 3) End-to-end V8SearchEngine with defensive_mis + rank_cube + seq_halving (E1-S3 + S4W)!
    class _ExtPool:
        def get_hero_state_bytes_and_actions(
            self, _cohort: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            n = int(slots.size)
            aids = np.tile(np.arange(32, dtype=np.int32)[None, :], (n, 1))
            return [f"MIS{int(s)}".encode() for s in slots.tolist()], aids

    stage1_seen_worlds: dict[int, np.ndarray] = {}

    class _SearchPool:
        def __init__(self) -> None:
            self.num_slots = 4
            self.slots: list[dict[str, Any]] = [{} for _ in range(4)]

        def load_stage2_wave_ragged(
            self,
            sid: int,
            _sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            src_kw = np.asarray(kw["src_kw"], dtype=np.int32)
            copy_i = np.asarray(kw["copy_idx"], dtype=np.int32)
            k_st = int(w_arr.shape[1])
            n_pairs = int(pair_cand_act_id.size)
            n_lanes = n_pairs * k_st
            if int(src_kw.min()) >= 32:
                for rl in range(int(w_arr.shape[0])):
                    # Extract root lane id from copy_idx bits 18..29.
                    rg_id = (int(copy_i[rl, 0]) >> 18) & 0xFFF
                    stage1_seen_worlds[rg_id] = w_arr[rl, :, 0, 0].astype(np.intp).copy()
            cand_bonus = np.array([0.0, 0.15, 0.35, -0.25], dtype=np.float32)
            lu = np.zeros((n_lanes,), dtype=np.float32)
            for p_i in range(n_pairs):
                rl = int(pair_root_local[p_i])
                ca = int(pair_cand_act_id[p_i])
                sl_l = slice(p_i * k_st, (p_i + 1) * k_st)
                lu[sl_l] = cand_bonus[ca] + 0.01 * (w_arr[rl, :, 0, 0].astype(np.float32) / 192.0)
            self.slots[sid] = {
                "active": np.zeros((n_lanes,), dtype=np.uint8),
                "latched": np.ones((n_lanes,), dtype=np.uint8),
                "leaf_util": lu,
            }
            return 0

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    desc3 = np.full((g_cnt, 32, 16), -1, dtype=np.int8)
    for r in range(g_cnt):
        for c_i in range(4):
            desc3[r, c_i, DESC_COL_KIND] = KIND_DISCARD
            desc3[r, c_i, DESC_COL_PRIMARY_FACE] = int(sl_faces[r, c_i])
    lg3 = np.full((g_cnt, 32), -20.0, dtype=np.float32)
    lg3[:, 0] = 0.5
    lg3[:, 1] = 0.3
    lg3[:, 2] = 0.2
    lg3[:, 3] = 0.1
    prep3 = {
        "n_hero": g_cnt,
        "hero_tok_pad128_u16": tok_h,
        "hero_events_u32": np.zeros((g_cnt, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((g_cnt,), dtype=np.int32),
        "hero_desc_bk": desc3,
        "hero_legal_counts": np.full((g_cnt,), 4, dtype=np.int32),
    }
    captured_stage2_ess: list[np.ndarray] = []
    orig_recomp = recompress_rank_cube_stage2_survivors_np

    def _spy_recomp(*a: Any, **kw: Any) -> tuple[np.ndarray, np.ndarray]:
        e_s, e_h = orig_recomp(*a, **kw)
        captured_stage2_ess.append(e_s.copy())
        return e_s, e_h

    eng_cfg = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=k_w,
        k_prop=k_prop,
        shortlist_m=4,
        tau=0.025,
        margin_thr=2.0,
        seq_halving=True,
        proposal_mode="defensive_mis",
        resampler="rank_cube",
    )
    eng = V8SearchEngine(
        cfg=eng_cfg,
        mext=_FakeMisMext(),
        eval_pool=_ExtPool(),
        sp=_SearchPool(),
        root_actor_fn=lambda *_a: {
            "action_logits": lg3,
            "b1_probs": b1_h,
            "b2_wait_probs": b2_h,
        },
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({512: lambda *_a: np.zeros((512,), dtype=np.int32)},),
        pub_splits={512: (512, 1024)},
        rollout_buckets=(512,),
        wave_cap=512,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=0.0,
        is_cpu=True,
    )
    with patch("hydra3_v8.search_v8_tpu.recompress_rank_cube_stage2_survivors_np", _spy_recomp):
        chosen_eng = eng.select_cohort_actions(0, prep3)
    assert chosen_eng.tolist() == [2, 2, 2]
    assert len(captured_stage2_ess) == 2  # E1-S3 group (roots 0, 2) + S4/West group (root 1)!
    all_s2_ess = np.concatenate(captured_stage2_ess)
    assert all_s2_ess.size == g_cnt and bool(np.all(all_s2_ess >= 31.0 - 1.0e-9))
    assert set(stage1_seen_worlds.keys()) == {0, 1, 2}
    td_eng = eng.telemetry.to_dict()
    assert td_eng["mis_roots"] == g_cnt and td_eng["cube_ess_roots"] == g_cnt
    assert td_eng["cube_ess_slot"] >= 29.0 - 1.0e-9

    # 4) blind_fork_eval._sample_worlds_semi_oracle_chunk under defensive_mis + rank_cube + guard!
    so_mod = types.SimpleNamespace(
        hero_meta={},
        infonce_jit=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
    )
    _assert_raises(
        ValueError,
        "ADR-V8-KILL-SAFEBAYES",
        _sample_worlds_semi_oracle_chunk,
        cfg=V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=k_w,
            k_prop=k_prop,
            proposal_mode="defensive_mis",
            resampler="rank_cube",
            safebayes_eta=0.2,
        ),
        mext=_FakeMisMext(),
        sp="SP_SO",
        mod=so_mod,
        b2_bias=-1.0,
        sb_c=sb_list,
        tok_c=tok_h,
        b1_c=b1_h,
        b2_c=b2_h,
        enc_c=None,
        seed_c=6604,
        ctm=np.zeros((g_cnt, 34), dtype=np.float32),
        sl_mask=np.zeros((g_cnt, 34), dtype=np.float32),
        sb_sn=None,
        sb_mk=None,
        w_true_c=w_pool[:, 0].copy(),
        phys_true_c=phys_pool[:, 0].copy(),
        wtv_c=np.ones((g_cnt,), dtype=np.uint8),
        mode="tenpai_non_rii",
        shortlist_tile_faces=sl_faces,
    )
    w_so, wv_so, wt_so, so_st = _sample_worlds_semi_oracle_chunk(
        cfg=V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=k_w,
            k_prop=k_prop,
            proposal_mode="defensive_mis",
            resampler="rank_cube",
        ),
        mext=_FakeMisMext(),
        sp="SP_SO",
        mod=so_mod,
        b2_bias=-1.0,
        sb_c=sb_list,
        tok_c=tok_h,
        b1_c=b1_h,
        b2_c=b2_h,
        enc_c=None,
        seed_c=6605,
        ctm=np.zeros((g_cnt, 34), dtype=np.float32),
        sl_mask=np.zeros((g_cnt, 34), dtype=np.float32),
        sb_sn=None,
        sb_mk=None,
        w_true_c=w_pool[:, 0].copy(),
        phys_true_c=phys_pool[:, 0].copy(),
        wtv_c=np.ones((g_cnt,), dtype=np.uint8),
        mode="tenpai_non_rii",
        shortlist_tile_faces=sl_faces,
    )
    assert w_so.shape == (g_cnt, k_w, 4, 37) and wv_so.shape == (g_cnt, k_w)
    assert wt_so.shape == (g_cnt, k_w) and so_st["n_roots"] == float(g_cnt)
    for g in range(g_cnt):
        assert float(np.max(2.0 * wt_so[g, :32])) <= 1.0 / 29.0 + 1.0e-12


def test_wave69a_wire_v8_retro_s7_seams() -> None:
    """Verify wire_version=8 (v6_ext16: tok_ext [39,16], no cand_feat, max_ev=72) across v8."""
    import os

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    import jax
    import jax.numpy as jnp

    ensure_tpu_import_path()
    from hydra3_tpu.config import TOK_EXT_COLS_V73, V72ModelConfig

    from hydra3_v8 import _runtime as rt_mod
    from hydra3_v8 import blind_fork_eval as bfe_mod
    from hydra3_v8 import probe_joint_dfa_lpl as lpl_mod
    from hydra3_v8 import train_belief_probe_v8 as bp_mod

    # 1) CLI parsers & validate_v8_config accept --wire-version 8 across all 4 entrypoints.
    ns_s8 = build_arg_parser().parse_args(
        ["--cand-ckpt", "a.st", "--opp-ckpt", "b.st", "--wire-version", "8"]
    )
    assert int(ns_s8.wire_version) == 8
    V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", wire_version=8).validate()
    _assert_raises(
        ValueError,
        "6, 7, or 8",
        V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", wire_version=9).validate,
    )
    bfe_ap = bfe_mod.build_arg_parser()
    for sub_argv in (
        ["collect", "--cand-ckpt", "a.st", "--opp-ckpt", "b.st", "--out", "o.npz"],
        ["compare", "--cand-ckpt", "a.st", "--bank", "b.npz"],
        ["calibrate-sb", "--cand-ckpt", "a.st", "--bank", "b.npz", "--infonce-ckpt", "i.st"],
        ["diagnose-gap", "--cand-ckpt", "a.st", "--bank", "b.npz"],
    ):
        assert int(bfe_ap.parse_args([*sub_argv, "--wire-version", "8"]).wire_version) == 8
    assert (
        int(
            bp_mod.build_arg_parser()
            .parse_args(["--actor-ckpt", "a.st", "--out-dir", "o", "--wire-version", "8"])
            .wire_version
        )
        == 8
    )
    assert int(lpl_mod.build_arg_parser().parse_args(["--wire-version", "8"]).wire_version) == 8

    # 2) load_ckpt_cfg preserves backward compatibility (6->None, 7->7) and adds 8->8 & None->None.
    seen_wv: list[int | None] = []

    class _FakeSlice:
        def get_shape(self) -> tuple[int, ...]:
            return (1,)

    class _FakeSafeOpen:
        def __enter__(self) -> Any:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

        def keys(self) -> list[str]:
            return ["a"]

        def get_slice(self, _k: str) -> Any:
            return _FakeSlice()

        def metadata(self) -> dict[str, str]:
            return {}

    fake_cfg_mod = types.ModuleType("hydra3_tpu.config")

    def _fake_infer(*_a: Any, wire_version: int | None = None, **_kw: Any) -> str:
        seen_wv.append(wire_version)
        return "ok"

    fake_cfg_mod.infer_model_cfg_from_ckpt = _fake_infer  # type: ignore[attr-defined]
    fake_st = types.ModuleType("safetensors")
    fake_st.safe_open = lambda *_a, **_kw: _FakeSafeOpen()  # type: ignore[attr-defined]
    with patch.dict(sys.modules, {"hydra3_tpu.config": fake_cfg_mod, "safetensors": fake_st}):
        assert load_ckpt_cfg("dummy.st", 6) == "ok"
        assert load_ckpt_cfg("dummy.st", 7) == "ok"
        assert load_ckpt_cfg("dummy.st", 8) == "ok"
        assert load_ckpt_cfg("dummy.st", None) == "ok"
    assert seen_wv == [None, 7, 8, None]

    # 3) _RootActorWrapper forwards all 3 arities without silently dropping tok_ext on wire_v=8!
    dev = jax.devices()[0]
    sh = jax.sharding.SingleDeviceSharding(dev)
    seen_arities: list[tuple[int, tuple[int, ...] | None]] = []

    def _spy_root_jit(_hp: Any, *arrs: Any) -> dict[str, Any]:
        te_sh = tuple(arrs[5].shape) if len(arrs) >= 6 else None
        seen_arities.append((len(arrs), te_sh))
        return {"action_logits": jnp.zeros((int(arrs[0].shape[0]), 32), dtype=jnp.float32)}

    fake_mod = types.SimpleNamespace(
        root_jit=_spy_root_jit,
        hero_fwd_p={},
        hero_meta={},
        sharding=sh,
        b2_is_nwm=False,
    )
    wrap = rt_mod._RootActorWrapper(fake_mod)  # type: ignore[arg-type]
    tok2 = np.zeros((2, 39, 128), dtype=np.uint16)
    ev2 = np.zeros((2, 72), dtype=np.uint32)
    el2 = np.zeros((2,), dtype=np.int32)
    db2 = np.full((2, 32, 16), -1, dtype=np.int8)
    lc2 = np.ones((2,), dtype=np.int32)
    te2 = np.full((2, 39, 16), 0x3F80, dtype=np.uint16)
    cf2 = np.full((2, 32, 16), 0x3F80, dtype=np.uint16)
    wrap(tok2, ev2, el2, db2, lc2, None, None)
    wrap(tok2, ev2, el2, db2, lc2, te2, None)
    wrap(tok2, ev2, el2, db2, lc2, te2, cf2)
    assert seen_arities == [(5, None), (6, (2, 39, 16)), (7, (2, 39, 16))]

    # 4) select_merged_cohort_actions preserves hero_tok_ext_u16 when hero_cand_feat_u16 is absent!
    merged_calls: list[tuple[np.ndarray | None, np.ndarray | None]] = []

    def _spy_merged_root(
        tok: np.ndarray,
        _ev: np.ndarray,
        _el: np.ndarray,
        _db: np.ndarray,
        _lc: np.ndarray,
        te: np.ndarray | None,
        cf: np.ndarray | None,
    ) -> dict[str, Any]:
        merged_calls.append((None if te is None else te.copy(), cf))
        lg = np.full((int(tok.shape[0]), 32), -20.0, dtype=np.float32)
        lg[:, 0] = 5.0
        return {"action_logits": lg}

    eng_m = V8SearchEngine(
        cfg=V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", wire_version=8, k_worlds=4),
        mext=None,
        eval_pool=None,
        sp=None,
        root_actor_fn=_spy_merged_root,
        portfolio_infer_params=(),
        portfolio_rollout_jits=(),
        pub_splits={},
        rollout_buckets=(4,),
        wave_cap=16,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=0.0,
        is_cpu=True,
        hero_buckets=(4,),
    )

    def _mk_v8_prep(marker: int) -> dict[str, Any]:
        return {
            "n_hero": 1,
            "hero_tok_pad128_u16": np.zeros((1, 39, 128), dtype=np.uint16),
            "hero_events_u32": np.zeros((1, 72), dtype=np.uint32),
            "hero_event_lens": np.zeros((1,), dtype=np.int32),
            "hero_desc_bk": np.full((1, 32, 16), -1, dtype=np.int8),
            "hero_legal_counts": np.ones((1,), dtype=np.int32),
            "hero_tok_ext_u16": np.full((1, 39, 16), marker, dtype=np.uint16),
        }

    eng_m.select_merged_cohort_actions([(0, _mk_v8_prep(111)), (1, _mk_v8_prep(222))])
    assert len(merged_calls) == 1
    got_te, got_cf = merged_calls[0]
    assert got_te is not None and got_cf is None
    assert got_te.shape == (4, 39, 16)
    assert int(got_te[0, 0, 0]) == 111 and int(got_te[1, 0, 0]) == 222

    # 5) build_rollout_bucket_jits + warmup_v8_tpu_buckets on wire_version=8 + mixed v8/v6 portfolio.
    class _MockV8SlicesMext:
        def flat_part_slices(
            self, b: int, _n_ev_pad: int, wire_version: int = 8
        ) -> dict[str, tuple[int, int]]:
            off = 0
            out: dict[str, tuple[int, int]] = {}

            def _add(k: str, n_u32: int) -> None:
                nonlocal off
                out[k] = (off, off + n_u32)
                off += n_u32

            _add("maj_tok_u16", (b * 39 * 128) // 2)
            if wire_version in (7, 8):
                _add("maj_tok_ext_u16", (b * 39 * TOK_EXT_COLS_V73) // 2)
            if wire_version == 7:
                _add("maj_cand_feat_u16", (b * 32 * 16) // 2)
            _add("maj_ev_u32", b * (96 if wire_version == 7 else 72))
            _add("maj_desc_bk_i8", b * 128)
            _add("meta_i32", 2 * b)
            out["total_words"] = (0, off)
            return out

    cfg_v8 = V72ModelConfig(width=256, depth=6, heads=4, ff_dim=768, wire_version=8)
    cfg_v6 = V72ModelConfig(width=256, depth=6, heads=4, ff_dim=768, wire_version=6)
    _assert_raises(
        ValueError,
        "--wire-version 8",
        build_rollout_bucket_jits,
        _MockV8SlicesMext(),
        cfg_v8,
        {},
        (4,),
        6,
    )

    fwd_seen: list[tuple[int, bool, bool, tuple[int, ...]]] = []

    def _spy_forward_model(
        _p: Any,
        m_cfg: Any,
        tok_bf: Any,
        *,
        tokens_ext_bf16: Any = None,
        events_u32: Any = None,
        cand_feat_bf16: Any = None,
        **_kw: Any,
    ) -> Any:
        fwd_seen.append(
            (
                int(m_cfg.wire_version),
                tokens_ext_bf16 is not None,
                cand_feat_bf16 is not None,
                tuple(int(d) for d in events_u32.shape),
            )
        )
        return types.SimpleNamespace(
            action_logits=jnp.zeros((int(tok_bf.shape[0]), 32), dtype=jnp.float32),
            b1_logits=None,
            b2_wait_logits=None,
            b2_danger_logits=None,
            encoded=jnp.zeros((int(tok_bf.shape[0]), 39, int(m_cfg.width)), dtype=jnp.bfloat16),
        )

    with (
        patch("hydra3_tpu.model.forward_model", side_effect=_spy_forward_model),
        patch("hydra3_tpu.eval_tpu.eval_infer_params_to_dict", side_effect=lambda p: p),
    ):
        jits_v8, splits_v8 = build_rollout_bucket_jits(_MockV8SlicesMext(), cfg_v8, {}, (4,), 8)
        jits_v6, splits_v6 = build_rollout_bucket_jits(_MockV8SlicesMext(), cfg_v6, {}, (4,), 8)
        assert splits_v8 == splits_v6
        st_w, tot_w = splits_v8[4]
        assert tot_w - st_w == 4 * 72 + 4 * 128 + 2 * 4
        wu_root_calls: list[tuple[int, tuple[int, ...], tuple[int, ...] | None]] = []

        def _wu_root(_hp: Any, *arrs: Any) -> jax.Array:
            wu_root_calls.append(
                (
                    len(arrs),
                    tuple(int(d) for d in arrs[1].shape),
                    tuple(int(d) for d in arrs[5].shape) if len(arrs) >= 6 else None,
                )
            )
            return jnp.zeros((1,), dtype=jnp.float32)

        warmup_v8_tpu_buckets(
            root_jit=_wu_root,
            hero_fwd_p={},
            hero_buckets=(2,),
            wire_v=8,
            jits_by_cfg={cfg_v8: jits_v8, cfg_v6: jits_v6},
            portfolio_cfgs=(cfg_v8, cfg_v6),
            portfolio_infs=({}, {}),
            rollout_buckets=(4,),
            pub_splits=splits_v8,
            infonce_jit=None,
            infonce_params=None,
            infonce_use_physics=False,
            hero_width=256,
            k_prop=8,
            sh=sh,
        )
        assert wu_root_calls == [(6, (2, 72), (2, 39, 16))]
        assert fwd_seen == [(8, True, False, (4, 72)), (6, False, False, (4, 72))]

        # 6) blind_fork_eval._run_root_actor_batched & _validate_bank_wire_compat on wire_v=8.
        fwd_seen.clear()
        bfe_mod_v8 = types.SimpleNamespace(
            hero_cfg=cfg_v8,
            hero_ops={},
            hero_fwd_p={},
            hero_meta={},
            infonce_meta=None,
            sharding=sh,
        )
        bank_v8 = {
            "tok_pub": tok2,
            "events_u32": ev2,
            "event_lens": el2,
            "desc_bk": db2,
            "legal_counts": lc2,
            "tok_ext": te2,
            "meta_json": np.asarray(json.dumps({"wire_version": 8})),
        }
        out_bfe = bfe_mod._run_root_actor_batched(bfe_mod_v8, bank_v8, None, False)
        assert out_bfe["action_logits"].shape == (2, 32)
        assert fwd_seen == [(8, True, False, (bfe_mod._HERO_BUCKETS[0], 72))]
        bank_no_ext = {k: v for k, v in bank_v8.items() if k != "tok_ext"}
        _assert_raises(
            ValueError,
            "tok_ext",
            bfe_mod._run_root_actor_batched,
            bfe_mod_v8,
            bank_no_ext,
            None,
            False,
        )
        bfe_mod._validate_bank_wire_compat(bank_v8, bfe_mod_v8, label="hero")
        bfe_mod._validate_bank_wire_compat(
            bank_v8, types.SimpleNamespace(hero_cfg=cfg_v6), label="hero_v6"
        )
        _assert_raises(
            ValueError,
            "tok_ext",
            bfe_mod._validate_bank_wire_compat,
            {**bank_no_ext, "meta_json": np.asarray(json.dumps({"wire_version": 8}))},
            bfe_mod_v8,
        )
        _assert_raises(
            ValueError,
            "wire_version=6",
            bfe_mod._validate_bank_wire_compat,
            {**bank_no_ext, "meta_json": np.asarray(json.dumps({"wire_version": 6}))},
            bfe_mod_v8,
        )
        _assert_raises(
            ValueError,
            "wire_version=7",
            bfe_mod._validate_bank_wire_compat,
            {
                **bank_v8,
                "events_u32": np.zeros((2, 96), dtype=np.uint32),
                "meta_json": np.asarray(json.dumps({"wire_version": 7})),
            },
            bfe_mod_v8,
        )

        # 7) train_belief_probe_v8._fwd & _MultiPolicyStream._step_once on wire_version=8 (v8+v6).
        fwd_seen.clear()
        bp_inp = {
            "tok": jnp.asarray(tok2),
            "ev": jnp.asarray(ev2),
            "el": jnp.asarray(el2),
            "db": jnp.asarray(db2),
            "lc": jnp.asarray(lc2),
            "te": jnp.asarray(te2),
            "cf": jnp.asarray(cf2),
        }
        bp_mod._fwd({}, cfg_v8, bp_inp, {}, act=True)
        bp_mod._fwd({}, cfg_v6, bp_inp, {}, act=True)
        assert fwd_seen == [(8, True, False, (2, 72)), (6, False, False, (2, 72))]

        class _FakeV8Pool:
            def __init__(self, *_a: Any, **kw: Any) -> None:
                assert int(kw["wire_version"]) == 8
                self.bs = int(kw["batch_per_cohort"])

            def reset_cohort(self, *_a: Any, **_kw: Any) -> None:
                return None

            def views(self, _cid: int) -> dict[str, np.ndarray]:
                b = self.bs
                return {
                    "tok_pub_pad128_u16": np.zeros((b, 39, 128), dtype=np.uint16),
                    "tok_ext_u16": np.full((b, 39, 16), 7, dtype=np.uint16),
                    "events_u32": np.zeros((b, 72), dtype=np.uint32),
                    "event_lens": np.zeros((b,), dtype=np.int32),
                    "desc_bk": np.full((b, 32, 16), -1, dtype=np.int8),
                    "legal_counts": np.ones((b,), dtype=np.int32),
                    "b1_cd1_u8": np.zeros((b, 4, 37), dtype=np.uint8),
                    "b2_wait_u64": np.zeros((b, 3), dtype=np.uint64),
                    "b2_danger_u64": np.zeros((b, 3), dtype=np.uint64),
                    "actor_seat": np.arange(b, dtype=np.int32) & 3,
                    "is_terminated": np.zeros((b,), dtype=np.uint8),
                    "cand_action_id_bk": np.zeros((b, 32), dtype=np.int32),
                }

            def step_and_encode(self, *_a: Any, **_kw: Any) -> None:
                return None

        stream = bp_mod._MultiPolicyStream(
            types.SimpleNamespace(MahCuTpuPool=_FakeV8Pool),
            types.SimpleNamespace(batch_size=8, wire_version=8, num_threads=1, tables_dir="t"),
            704101,
            {"sh": sh, "p_infs": [{}, {}], "p_cfgs": [cfg_v8, cfg_v6], "ops_d": {False: {}}},
            0.0,
            burn_in_steps=1,
        )
        batch_v8 = stream.next_batch()
        assert batch_v8["tok_ext"].shape == (8, 39, 16)
        assert batch_v8["events_u32"].shape == (8, 72)


def test_wave114b_subset_rng_mixing_and_unpadded_mixed_sentinel() -> None:
    """Verify Stage-2 subset eff_seed decoupling and unpadded mixed discard+non-discard 0-C_0."""
    from hydra3_v8._runtime import (
        cube_compress_two_stage_packed_np,
        recompress_rank_cube_stage2_survivors_np,
    )
    from hydra3_v8.balanced_compress import (
        build_action_diff_compression_features_np,
        compute_compression_ess_stats,
        randomized_moment_compress_batch,
    )

    # 1) Subset RNG mixing in recompress_rank_cube_stage2_survivors_np.
    rng = np.random.default_rng(11402)
    g_cnt, k_prop, k_w = 4, 96, 64
    k0, k1 = 32, 32
    w_raw = np.zeros((g_cnt, k_prop, 4, 37), dtype=np.uint8)
    for k in range(k_prop):
        w_raw[:, k, 0, 0] = k
    wv_raw = np.ones((g_cnt, k_prop), dtype=np.uint8)
    lw = rng.normal(0.0, 0.6, size=(g_cnt, k_prop))
    p_ex = np.exp(lw - np.max(lw, axis=1, keepdims=True))
    p_norm = p_ex / np.sum(p_ex, axis=1, keepdims=True)
    ctrl_all = rng.normal(0.0, 0.5, size=(g_cnt, k_prop, 2))
    seed_s2 = 0x123456789ABCDEF0
    s2_ctx: dict[str, Any] = {
        "w_raw": w_raw,
        "wv_raw": wv_raw,
        "p_norm": p_norm,
        "has_mass": np.ones((g_cnt,), dtype=bool),
        "valid_mask": np.ones((g_cnt, k_prop), dtype=bool),
        "ctrl_all": ctrl_all,
        "sl_faces": np.tile(np.array([[4, 22]], dtype=np.int32), (g_cnt, 1)),
        "k0": k0,
        "k1": k1,
        "seed": seed_s2,
    }
    worlds = np.zeros((g_cnt, k_w, 4, 37), dtype=np.uint8)
    wv = np.ones((g_cnt, k_w), dtype=np.uint8)
    weights = np.full((g_cnt, k_w), 1.0 / k_w, dtype=np.float64)
    seen_root_seeds: list[np.ndarray] = []

    def _spy_rmcb(*args: Any, **kw: Any) -> tuple[np.ndarray, np.ndarray]:
        rs = kw.get("root_seeds_u64")
        assert rs is not None, "Wave-143C requires per-root root_seeds_u64 for 0-ULP invariance"
        seen_root_seeds.append(np.asarray(rs, dtype=np.uint64).copy())
        return randomized_moment_compress_batch(*args, **kw)

    with patch("hydra3_v8.balanced_compress.randomized_moment_compress_batch", _spy_rmcb):
        # Full batch derives deterministic per-root seeds from `(seed_s2, li)`.
        recompress_rank_cube_stage2_survivors_np(
            s2_ctx,
            worlds,
            wv,
            weights,
            survivor_cols=np.tile(np.array([[0, 1]], dtype=np.int32), (g_cnt, 1)),
        )
        # Disjoint equal-length E1-S3 [0, 1] and S4W [2, 3] slices get distinct per-root seeds
        # that exactly match the corresponding slices of the full batch (0-ULP chunk invariance!).
        recompress_rank_cube_stage2_survivors_np(
            s2_ctx,
            worlds,
            wv,
            weights,
            global_roots=[0, 1],
            local_roots=[0, 1],
            survivor_cols=np.array([[0, 1], [0, 1]], dtype=np.int32),
        )
        recompress_rank_cube_stage2_survivors_np(
            s2_ctx,
            worlds,
            wv,
            weights,
            global_roots=[2, 3],
            local_roots=[2, 3],
            survivor_cols=np.array([[0, 1], [0, 1]], dtype=np.int32),
        )
    assert len(seen_root_seeds) == 3
    assert len(set(seen_root_seeds[0].tolist())) == g_cnt
    assert set(seen_root_seeds[1].tolist()).isdisjoint(set(seen_root_seeds[2].tolist()))
    np.testing.assert_array_equal(seen_root_seeds[1], seen_root_seeds[0][:2])
    np.testing.assert_array_equal(seen_root_seeds[2], seen_root_seeds[0][2:])

    # 2) Unpadded mixed discard+non-discard sentinel in build_action_diff_compression_features_np.
    desc_m = np.full((3, 8, 16), -1, dtype=np.int32)
    # Root 0: mixed [DISCARD(4), DISCARD(22), PON(4)] -> unpadded sl_faces [4, 22], mixed=True.
    desc_m[0, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 4]
    desc_m[0, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_RIICHI_DISCARD, 22]
    desc_m[0, 2, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_PON, 4]
    # Root 1: all discards [DISCARD(1), DISCARD(9)] -> unpadded sl_faces [1, 9], mixed=False.
    desc_m[1, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 1]
    desc_m[1, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_TSUMOGIRI, 9]
    # Root 2: all non-discard [PON(4), PASS] -> mixed=False.
    desc_m[2, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_PON, 4]
    desc_m[2, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [0, -1]
    h_cands_m = [
        np.array([0, 1, 2], dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
    ]
    hnd = extract_shortlist_has_non_discard_np(desc_m, h_cands_m)
    assert hnd.tolist() == [True, False, False]

    sl2 = extract_shortlist_tile_faces_np(desc_m[:2], h_cands_m[:2], max_m=4)
    assert sl2.tolist() == [[4, 22], [1, 9]]  # no -1 pad column!

    phys_m = np.zeros((2, k_prop, 3, 4), dtype=np.uint32)
    tok_m = np.zeros((2, 39, 128), dtype=np.float32)
    tok_m[:, 34:38, 12] = np.array([25000.0, 28000.0, 24000.0, 23000.0], dtype=np.float32) / 1e5
    tok_m[:, 38, 7] = 0.70
    for g_i in range(2):
        for k_i in range(k_prop):
            for o_i in range(3):
                if rng.random() < 0.25:
                    f_p = int(sl2[g_i, int(rng.integers(0, 2))])
                    phys_m[g_i, k_i, o_i, 1] |= np.uint32(1 << f_p)
                    phys_m[g_i, k_i, o_i, 3] = np.uint32((200 & 0x3FF) << 14)

    # All-discard backwards parity: has_non_discard=None and [False, False] match bit-for-bit.
    phi_base, ctrl_base = build_action_diff_compression_features_np(phys_m, tok_m, sl2)
    phi_all_disc, ctrl_all_disc = build_action_diff_compression_features_np(
        phys_m, tok_m, sl2, has_non_discard=[False, False]
    )
    assert np.array_equal(phi_base, phi_all_disc)
    assert np.array_equal(ctrl_base, ctrl_all_disc)
    assert phi_base.shape == (2, k_prop, 1)

    # Unpadded M=1 mixed root preserves 0 - C_0 instead of returning 0 feature cols!
    phi_m1_off, _ = build_action_diff_compression_features_np(
        phys_m[:1], tok_m[:1], sl2[:1, :1], has_non_discard=[False]
    )
    phi_m1_mix, ctrl_m1_mix = build_action_diff_compression_features_np(
        phys_m[:1], tok_m[:1], sl2[:1, :1], has_non_discard=[True]
    )
    assert phi_m1_off.shape == (1, k_prop, 0)
    assert phi_m1_mix.shape == (1, k_prop, 1)
    assert np.allclose(phi_m1_mix[0, :, 0], -ctrl_m1_mix[0, :, 0], atol=1.0e-15)

    # Already-padded mixed root does NOT add a redundant column.
    sl_pad = np.array([[4, 22, -1], [1, 9, 10]], dtype=np.int32)
    phi_pad_off, _ = build_action_diff_compression_features_np(
        phys_m, tok_m, sl_pad, has_non_discard=[False, False]
    )
    phi_pad_mix, _ = build_action_diff_compression_features_np(
        phys_m, tok_m, sl_pad, has_non_discard=[True, False]
    )
    assert np.array_equal(phi_pad_off, phi_pad_mix)

    # End-to-end cube_compress_two_stage_packed_np preserves 0 - C_0 AND C_1 - C_0 on root 0
    # while keeping exact rank<=2 (ESS_slot >= 31.0) on all-discard root 1!
    w_m = np.zeros((2, k_prop, 4, 37), dtype=np.uint8)
    for k_i in range(k_prop):
        w_m[:, k_i, 0, 0] = k_i
    w_o, _, wt_o, _ = cube_compress_two_stage_packed_np(
        w_m,
        np.ones((2, k_prop), dtype=np.uint8),
        lw[:2],
        phys_m,
        tok_m,
        k_w=64,
        seed_u64=1149,
        shortlist_tile_faces=sl2,
        shortlist_has_non_discard=hnd[:2],
        rank_cap_mode=True,
        use_action_diff_features=True,
    )
    w_s0_r0 = 2.0 * wt_o[0, :32]
    idx_s0_r0 = w_o[0, :32, 0, 0].astype(np.intp)
    assert (
        abs(
            float(w_s0_r0 @ (-ctrl_base[0, idx_s0_r0, 0]))
            - float(p_norm[0] @ (-ctrl_base[0, :, 0]))
        )
        < 1.0e-11
    )
    assert (
        abs(
            float(w_s0_r0 @ (ctrl_base[0, idx_s0_r0, 1] - ctrl_base[0, idx_s0_r0, 0]))
            - float(p_norm[0] @ (ctrl_base[0, :, 1] - ctrl_base[0, :, 0]))
        )
        < 1.0e-11
    )
    w_s0_r1 = 2.0 * wt_o[1, :32]
    idx_s0_r1 = w_o[1, :32, 0, 0].astype(np.intp)
    ess_r1, _ = compute_compression_ess_stats(idx_s0_r1, w_s0_r1)
    assert float(ess_r1) >= 31.0 - 1.0e-9


def _mock_soa_flat_part_slices(
    b: int, _b_min: int = 0, wire_version: int = 6
) -> dict[str, tuple[int, int]]:
    wv = int(wire_version)
    off = 0
    out: dict[str, tuple[int, int]] = {}

    def _take(name: str, raw_w: int) -> None:
        nonlocal off
        aligned = ((raw_w + 127) // 128) * 128
        out[name] = (off, off + aligned)
        off += aligned

    _take("maj_tok_u16", b * 39 * 64)
    if wv in (7, 8):
        _take("maj_tok_ext_u16", b * 39 * 8)
    if wv == 7:
        _take("maj_cand_feat_u16", b * 32 * 8)
    max_ev = 96 if wv == 7 else 72
    _take("maj_ev_u32", b * max_ev)
    _take("maj_desc_bk_i8", b * 128)
    _take("meta_i32", 2 * b)
    out["total_words"] = (0, off)
    return out


def test_wave120a_win1a_s4w_no_split_and_no_e1_s4w_merge() -> None:
    """Verify Win #1a: no forced 2-wave split on is_s4w or <2048 lanes, and no E1+S4W wave merge."""
    bf1 = np.uint16(0x3F80)
    buckets = (24, 48, 96, 128, 256, 512, 1024)
    pub_splits = {b: (b, 2 * b) for b in buckets}

    # 1) plan_crn_waves: is_s4w=True stays 1 wave even when tot_p*k_i >= 2048 (<= wave_cap).
    cpos = [np.arange(4, dtype=np.int32) for _ in range(30)]
    cact = [np.arange(4, dtype=np.int32) for _ in range(30)]
    w_s4w = plan_crn_waves(
        cpos, cact, k_st=32, wave_cap=6144, buckets=ROLLOUT_BUCKETS, num_models=1, is_s4w=True
    )
    assert len(w_s4w) == 1 and w_s4w[0].is_s4w and int(w_s4w[0].pair_cand_pos.size) == 120
    w_e1_big = plan_crn_waves(
        cpos, cact, k_st=32, wave_cap=6144, buckets=ROLLOUT_BUCKETS, num_models=1, is_s4w=False
    )
    assert len(w_e1_big) == 2 and all(not w.is_s4w for w in w_e1_big)
    w_e1_small = plan_crn_waves(
        cpos[:15],
        cact[:15],
        k_st=32,
        wave_cap=6144,
        buckets=ROLLOUT_BUCKETS,
        num_models=1,
        is_s4w=False,
    )
    assert len(w_e1_small) == 1 and int(w_e1_small[0].pair_cand_pos.size) == 60

    # 1b) Pure-S4W plan_model_grouped_crn_waves preserves is_s4w=True and stays 1 wave even with
    #     merge_within_wave_cap=True and >=2048 lanes (Wave-121G P1-1 regression check!).
    w_s4w_only = plan_model_grouped_crn_waves(
        cpos,
        cact,
        0,
        32,
        num_models=1,
        wave_cap=6144,
        buckets=ROLLOUT_BUCKETS,
        is_s4w_hard=np.ones((30,), dtype=bool),
        merge_within_wave_cap=True,
    )
    assert (
        len(w_s4w_only) == 1
        and w_s4w_only[0].is_s4w
        and int(w_s4w_only[0].pair_cand_pos.size) == 120
    )

    # 2) Even with merge_s4w_within_wave_cap=True and tot_lanes <= wave_cap, mixed E1+S4W NEVER
    #    merges E1 into S4W waves (both SeqHalving overlap AND flat mode stay segregated!).
    n_roots = 6
    is_s4w = np.array([False, True, False, True, False, False], dtype=bool)
    tok = np.zeros((n_roots, 39, 128), dtype=np.uint16)
    tok[is_s4w, TOK_MATCH_ROW, TOK_MATCH_COL_IS_SOUTH4_PLUS] = bf1
    lg = np.full((n_roots, 32), -9.0, dtype=np.float32)
    lg[:, :4] = np.array([1.2, 1.0, 0.9, 0.8], dtype=np.float32)
    prep = {
        "n_hero": n_roots,
        "hero_tok_pad128_u16": tok,
        "hero_events_u32": np.zeros((n_roots, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((n_roots,), dtype=np.int32),
        "hero_desc_bk": np.zeros((n_roots, 32, 16), dtype=np.int8),
        "hero_legal_counts": np.full((n_roots,), 4, dtype=np.int32),
    }

    class _ExtPool:
        def get_hero_state_bytes_and_actions(
            self, _c: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            n = int(slots.size)
            return [f"M{i}".encode() for i in range(n)], np.tile(
                np.arange(32, dtype=np.int32)[None, :], (n, 1)
            )

    class _Mext:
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

    class _SegCheckPool:
        def __init__(self) -> None:
            self.num_slots = 4
            self.slots: list[dict[str, Any]] = [{} for _ in range(4)]
            self.loaded_events: list[tuple[str, bool, int]] = []

        def load_stage2_wave_ragged(
            self,
            sid: int,
            _sb: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            copy_idx = np.asarray(kw["copy_idx"], dtype=np.int32)
            src_kw = np.asarray(kw["src_kw"], dtype=np.int32)
            k_w = int(w_arr.shape[1])
            n_p = int(pair_cand_act_id.size)
            n_l = n_p * k_w
            roots_in_wave = [
                int((copy_idx[int(pair_root_local[p_i]), 0] >> 18) & 0xFFF) for p_i in range(n_p)
            ]
            s4_flags = {bool(is_s4w[r]) for r in roots_in_wave}
            assert len(s4_flags) == 1, f"Mixed E1+S4W leaked into one wave: {roots_in_wave}"
            w_s4w = next(iter(s4_flags))
            self.loaded_events.append(("load", w_s4w, int(np.min(src_kw))))
            latch_at = np.full((n_l,), 6 if w_s4w else 2, dtype=np.int32)
            self.slots[sid] = {
                "active": np.ones((n_l,), dtype=np.uint8),
                "latched": np.zeros((n_l,), dtype=np.uint8),
                "leaf_util": np.zeros((n_l,), dtype=np.float32),
                "latch_at": latch_at,
                "w_s4w": w_s4w,
                "min_kw": int(np.min(src_kw)),
                "init_b": int(kw["active_bucket"]),
                "ply": 0,
            }
            return n_l

        def pack_slot_flat_pub_u32(self, _sid: int, b: int) -> np.ndarray:
            return np.zeros((2 * b,), dtype=np.uint32)

        def step_wave_and_pack_pub(
            self, sid: int, _acts: np.ndarray, **kw: Any
        ) -> tuple[int, int, np.ndarray | None, np.ndarray | None]:
            st = self.slots[sid]
            st["ply"] += 1
            if st["ply"] >= int(st["latch_at"][0]):
                st["active"][:] = 0
                st["latched"][:] = 1
                self.loaded_events.append(("done", bool(st["w_s4w"]), int(st["min_kw"])))
                return (0, 0, None, None)
            b_s = pick_bucket(int(st["active"].size), tuple(kw["buckets"]))
            return (int(st["active"].size), b_s, None, np.zeros((2 * b_s,), dtype=np.uint32))

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    for seq_h in (True, False):
        pool = _SegCheckPool()
        cfg = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=32,
            shortlist_m=4,
            seq_halving=seq_h,
            max_rollout_ply=16,
        )
        eng = V8SearchEngine(
            cfg=cfg,
            mext=_Mext(),
            eval_pool=_ExtPool(),
            sp=pool,
            root_actor_fn=lambda *_a: {
                "action_logits": lg,
                "b1_probs": np.full((n_roots, 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((n_roots, 3, 34), 0.1, dtype=np.float32),
            },
            portfolio_infer_params=("p0",),
            portfolio_rollout_jits=(
                {b: (lambda _p, f, _b=b: np.zeros((_b,), dtype=np.int32)) for b in buckets},
            ),
            pub_splits=pub_splits,
            rollout_buckets=buckets,
            wave_cap=1024,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=0.0,
            is_cpu=True,
            merge_s4w_within_wave_cap=True,
        )
        eng.select_cohort_actions(0, prep)
        assert (
            V8SearchEngine(
                cfg=cfg,
                mext=_Mext(),
                eval_pool=_ExtPool(),
                sp=pool,
                root_actor_fn=lambda *_a: {"action_logits": lg},
                portfolio_infer_params=("p0",),
                portfolio_rollout_jits=({},),
                pub_splits=pub_splits,
                rollout_buckets=buckets,
                wave_cap=1024,
                u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
                sharding=None,
                b2_logit_bias=0.0,
                is_cpu=False,
            ).merge_s4w_within_wave_cap
            is False
        )
        if seq_h:
            e1_s1 = [
                i
                for i, (ev, s4, kw) in enumerate(pool.loaded_events)
                if ev == "load" and not s4 and kw >= 16
            ]
            s4_s0_done = [
                i
                for i, (ev, s4, kw) in enumerate(pool.loaded_events)
                if ev == "done" and s4 and kw < 16
            ]
            assert e1_s1 and s4_s0_done and min(e1_s1) < max(s4_s0_done)

    # 3) Pure-S4W V8SearchEngine cohort with >=2048 lanes (20 roots * 4 cands * 32 worlds = 2560)
    #    stays 1 Stage-0 wave (never split into 2) in both flat AND SeqHalving modes!
    n_s4 = 20
    tok_s4 = np.zeros((n_s4, 39, 128), dtype=np.uint16)
    tok_s4[:, TOK_MATCH_ROW, TOK_MATCH_COL_IS_SOUTH4_PLUS] = bf1
    lg_s4 = np.full((n_s4, 32), -9.0, dtype=np.float32)
    lg_s4[:, :4] = np.array([1.2, 1.0, 0.9, 0.8], dtype=np.float32)
    prep_s4 = {
        "n_hero": n_s4,
        "hero_tok_pad128_u16": tok_s4,
        "hero_events_u32": np.zeros((n_s4, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((n_s4,), dtype=np.int32),
        "hero_desc_bk": np.zeros((n_s4, 32, 16), dtype=np.int8),
        "hero_legal_counts": np.full((n_s4,), 4, dtype=np.int32),
    }
    big_buckets = (24, 48, 96, 128, 256, 512, 1024, 2048, 2560, 3072, 6144)
    big_splits = {b: (b, 2 * b) for b in big_buckets}

    class _PureS4WPool:
        def __init__(self) -> None:
            self.num_slots = 4
            self.slots: list[dict[str, Any]] = [{} for _ in range(4)]
            self.wave_loads: list[tuple[int, int]] = []  # (min_kw, n_lanes)

        def load_stage2_wave_ragged(
            self,
            sid: int,
            _sb: list[bytes],
            w_arr: np.ndarray,
            _pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            src_kw = np.asarray(kw["src_kw"], dtype=np.int32)
            n_l = int(pair_cand_act_id.size) * int(w_arr.shape[1])
            self.wave_loads.append((int(np.min(src_kw)), n_l))
            self.slots[sid] = {
                "active": np.zeros((n_l,), dtype=np.uint8),
                "latched": np.ones((n_l,), dtype=np.uint8),
                "leaf_util": np.zeros((n_l,), dtype=np.float32),
            }
            return 0

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    for seq_h, k_w in ((False, 32), (True, 64)):
        p_s4 = _PureS4WPool()
        eng_s4 = V8SearchEngine(
            cfg=V8SearchConfig(
                cand_ckpt="a.st",
                opp_ckpt="b.st",
                k_worlds=k_w,
                shortlist_m=4,
                seq_halving=seq_h,
                max_rollout_ply=16,
            ),
            mext=_Mext(),
            eval_pool=_ExtPool(),
            sp=p_s4,
            root_actor_fn=lambda *_a: {
                "action_logits": lg_s4,
                "b1_probs": np.full((n_s4, 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((n_s4, 3, 34), 0.1, dtype=np.float32),
            },
            portfolio_infer_params=("p0",),
            portfolio_rollout_jits=(
                {b: (lambda _p, f, _b=b: np.zeros((_b,), dtype=np.int32)) for b in big_buckets},
            ),
            pub_splits=big_splits,
            rollout_buckets=big_buckets,
            wave_cap=6144,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=0.0,
            is_cpu=True,
            merge_s4w_within_wave_cap=True,
        )
        eng_s4.select_cohort_actions(0, prep_s4)
        s0_loads = [n_l for kw_m, n_l in p_s4.wave_loads if kw_m == 0]
        assert s0_loads == [2560], f"seq_h={seq_h}: expected 1 S4W wave of 2560, got {s0_loads}"


def test_wave120a_win1b_multislot_tail_coalescing_bit_exact_parity() -> None:
    """Verify Win #1b SoA multi-slot tail coalescing cuts launches with 0-ULP bit-exact parity."""
    rng = np.random.default_rng(120120)

    # 1) Direct SoA pack_coalesced_flat_pub_u32 exact byte parity across wire_version 6, 7, 8.
    class _SlicesMext:
        @staticmethod
        def flat_part_slices(
            b: int, b_min: int = 0, wire_version: int = 6
        ) -> dict[str, tuple[int, int]]:
            return _mock_soa_flat_part_slices(b, b_min, wire_version)

    for wv in (6, 7, 8):
        l_a = resolve_flat_pub_layout(_SlicesMext(), 24, wv)
        l_b = resolve_flat_pub_layout(_SlicesMext(), 48, wv)
        l_d = resolve_flat_pub_layout(_SlicesMext(), 96, wv)
        assert l_a is not None and l_b is not None and l_d is not None
        fa = rng.integers(1, 1 << 30, size=(l_a.tot_w,), dtype=np.uint32)
        fb = rng.integers(1, 1 << 30, size=(l_b.tot_w,), dtype=np.uint32)
        na, nb = 17, 35
        packed = pack_coalesced_flat_pub_u32([(fa, l_a, na), (fb, l_b, nb)], l_d)
        assert packed.shape == (l_d.tot_w,) and packed.dtype == np.uint32
        np.testing.assert_array_equal(
            packed[l_d.s_tok : l_d.s_tok + na * 2496], fa[l_a.s_tok : l_a.s_tok + na * 2496]
        )
        np.testing.assert_array_equal(
            packed[l_d.s_tok + na * 2496 : l_d.s_tok + (na + nb) * 2496],
            fb[l_b.s_tok : l_b.s_tok + nb * 2496],
        )
        if l_d.s_ext >= 0:
            np.testing.assert_array_equal(
                packed[l_d.s_ext : l_d.s_ext + na * 312], fa[l_a.s_ext : l_a.s_ext + na * 312]
            )
            np.testing.assert_array_equal(
                packed[l_d.s_ext + na * 312 : l_d.s_ext + (na + nb) * 312],
                fb[l_b.s_ext : l_b.s_ext + nb * 312],
            )
        if l_d.s_cf >= 0:
            np.testing.assert_array_equal(
                packed[l_d.s_cf : l_d.s_cf + na * 256], fa[l_a.s_cf : l_a.s_cf + na * 256]
            )
            np.testing.assert_array_equal(
                packed[l_d.s_cf + na * 256 : l_d.s_cf + (na + nb) * 256],
                fb[l_b.s_cf : l_b.s_cf + nb * 256],
            )
        w_ev = l_d.w_ev
        np.testing.assert_array_equal(
            packed[l_d.s_ev : l_d.s_ev + na * w_ev], fa[l_a.s_ev : l_a.s_ev + na * w_ev]
        )
        np.testing.assert_array_equal(
            packed[l_d.s_ev + na * w_ev : l_d.s_ev + (na + nb) * w_ev],
            fb[l_b.s_ev : l_b.s_ev + nb * w_ev],
        )
        np.testing.assert_array_equal(
            packed[l_d.s_db : l_d.s_db + na * 128], fa[l_a.s_db : l_a.s_db + na * 128]
        )
        np.testing.assert_array_equal(
            packed[l_d.s_db + na * 128 : l_d.s_db + (na + nb) * 128],
            fb[l_b.s_db : l_b.s_db + nb * 128],
        )
        np.testing.assert_array_equal(
            packed[l_d.s_meta : l_d.s_meta + na], fa[l_a.s_meta : l_a.s_meta + na]
        )
        np.testing.assert_array_equal(
            packed[l_d.s_meta + na : l_d.s_meta + na + nb], fb[l_b.s_meta : l_b.s_meta + nb]
        )
        np.testing.assert_array_equal(
            packed[l_d.s_meta + 96 : l_d.s_meta + 96 + na],
            fa[l_a.s_meta + 24 : l_a.s_meta + 24 + na],
        )
        np.testing.assert_array_equal(
            packed[l_d.s_meta + 96 + na : l_d.s_meta + 96 + na + nb],
            fb[l_b.s_meta + 48 : l_b.s_meta + 48 + nb],
        )
        # Unused padding lanes must have zero features and legal_count == 1.
        assert bool(np.all(packed[l_d.s_meta + 96 + na + nb : l_d.s_meta + 192] == 1))
        assert bool(np.all(packed[l_d.s_tok + (na + nb) * 2496 : l_d.s_tok + 96 * 2496] == 0))
        # Defensive bounds & layout-compatibility checks (Wave-121G P2-3).
        _assert_raises(
            ValueError, "exceed source bucket", pack_coalesced_flat_pub_u32, [(fa, l_a, 25)], l_d
        )
        _assert_raises(
            ValueError,
            "exceed destination bucket",
            pack_coalesced_flat_pub_u32,
            [(fb, l_b, 48), (fb, l_b, 48), (fa, l_a, 1)],
            l_d,
        )
        other_wv = 7 if wv != 7 else 6
        l_bad = resolve_flat_pub_layout(_SlicesMext(), 24, other_wv)
        assert l_bad is not None
        _assert_raises(
            ValueError,
            "Incompatible FlatPubLayout",
            pack_coalesced_flat_pub_u32,
            [(fa, l_bad, 4)],
            l_d,
        )

    # 2) End-to-end V8SearchEngine parity: coalesced vs uncoalesced across fused compact-mode
    #    (C++-faithful act_ids=None with stale holes inside n_compacted) AND non-fused pools!
    buckets = (24, 48, 96, 128, 256, 512)
    wv_e2e = 8
    layouts = {b: resolve_flat_pub_layout(_SlicesMext(), b, wv_e2e) for b in buckets}
    pub_splits = {b: (layouts[b].s_ev, layouts[b].tot_w) for b in buckets if layouts[b] is not None}

    class _ExtPool:
        def get_hero_state_bytes_and_actions(
            self, _c: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            n = int(slots.size)
            return [f"TC{i:03d}".encode() for i in range(n)], np.tile(
                np.arange(32, dtype=np.int32)[None, :], (n, 1)
            )

    class _Mext(_SlicesMext):
        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb_list: list[bytes], *_a: Any, K: int, **_kw: Any
        ) -> dict[str, Any]:
            g = len(sb_list)
            worlds = np.zeros((g, K, 4, 37), dtype=np.uint8)
            for r in range(g):
                for k in range(K):
                    worlds[r, k, 0, 0] = (r * 37 + k * 11 + 3) % 251
            return {
                "worlds_4x37": worlds,
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    class _SoaCompactPool:
        """Faithful C++ compact-mode BeliefSearchPool simulator using exact SoA flat_u32."""

        def __init__(self, *, fused: bool) -> None:
            self.num_slots = 6
            self.slots: list[dict[str, Any]] = [{} for _ in range(6)]
            self._fused = fused

        def _pack_rows(self, st: dict[str, Any], orig_ids: np.ndarray, b: int) -> np.ndarray:
            lay = layouts[b]
            assert lay is not None
            buf = np.zeros((lay.tot_w,), dtype=np.uint32)
            n = int(orig_ids.size)
            for i in range(n):
                o = int(orig_ids[i])
                sig = (
                    int(st["lane_kw"][o]) * 29
                    + int(st["lane_root"][o]) * 13
                    + int(st["lane_cand"][o]) * 5
                    + int(st["ply"]) * 7
                    + 1
                )
                buf[lay.s_tok + i * 2496] = np.uint32(sig & 0xFFFF)
                if lay.s_ext >= 0:
                    buf[lay.s_ext + i * 312] = np.uint32((sig * 3) & 0xFFFF)
                buf[lay.s_ev + i * lay.w_ev] = np.uint32(sig)
                buf[lay.s_db + i * 128] = np.uint32((sig ^ 0xA5A5) & 0xFFFFFFFF)
                buf[lay.s_meta + i] = np.uint32((sig % 17) + 1)
                buf[lay.s_meta + b + i] = np.uint32((sig % 5) + 2)
            if n < b:
                buf[lay.s_meta + b + n : lay.s_meta + 2 * b] = np.uint32(1)
            return buf

        def load_stage2_wave_ragged(
            self,
            sid: int,
            _sb: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            src_kw = np.asarray(kw["src_kw"], dtype=np.int32)
            copy_idx = np.asarray(kw["copy_idx"], dtype=np.int32)
            k_w = int(w_arr.shape[1])
            n_p = int(pair_cand_act_id.size)
            n_l = n_p * k_w
            lane_sig = np.empty((n_l,), dtype=np.int32)
            lane_kw = np.empty((n_l,), dtype=np.int32)
            lane_root = np.empty((n_l,), dtype=np.int32)
            lane_cand = np.empty((n_l,), dtype=np.int32)
            for p_i in range(n_p):
                rl = int(pair_root_local[p_i])
                sl = slice(p_i * k_w, (p_i + 1) * k_w)
                lane_sig[sl] = w_arr[rl, :, 0, 0].astype(np.int32)
                lane_kw[sl] = src_kw[rl]
                lane_root[sl] = (copy_idx[rl] >> 18) & 0xFFF
                lane_cand[sl] = int(pair_cand_act_id[p_i])
            # Decay smoothly from >64 -> <=64 -> <=24 -> 0 (plus a few open leaves at max_ply=10!).
            m = (lane_kw * 3 + lane_root + lane_cand) % 12
            latch_at = np.where(
                m < 5,
                1,
                np.where(m < 8, 2, np.where(m < 10, 5, np.where(m == 10, 8, 12))),
            ).astype(np.int32)
            init_b = int(kw["active_bucket"])
            self.slots[sid] = {
                "active": np.ones((n_l,), dtype=np.uint8),
                "latched": np.zeros((n_l,), dtype=np.uint8),
                "leaf_util": np.zeros((n_l,), dtype=np.float32),
                "acc": np.zeros((n_l,), dtype=np.float64),
                "lane_sig": lane_sig,
                "lane_kw": lane_kw,
                "lane_root": lane_root,
                "lane_cand": lane_cand,
                "latch_at": latch_at,
                "cur_bucket": init_b,
                "orig_map": np.arange(n_l, dtype=np.int32),
                "n_comp": n_l,
                "ply": 0,
            }
            return n_l

        def pack_slot_flat_pub_u32(self, sid: int, bucket: int) -> np.ndarray:
            st = self.slots[sid]
            return self._pack_rows(st, st["orig_map"][: int(st["n_comp"])], bucket)

        def pack_slot_flat_pub_indexed_u32(
            self, sid: int, lane_ids: np.ndarray, bucket: int
        ) -> np.ndarray:
            return self._pack_rows(self.slots[sid], lane_ids, bucket)

        def _step_core(self, sid: int, acts: np.ndarray) -> int:
            st = self.slots[sid]
            n_comp = int(st["n_comp"])
            assert int(acts.shape[0]) >= n_comp
            st["ply"] += 1
            ply = int(st["ply"])
            for pub_i in range(n_comp):
                o = int(st["orig_map"][pub_i])
                if st["active"][o] == 0:
                    continue
                c_bonus = (
                    0.40 if st["lane_cand"][o] == 2 else (0.18 if st["lane_cand"][o] == 1 else 0.0)
                )
                st["acc"][o] += (
                    c_bonus + 0.001 * float(st["lane_sig"][o]) + 0.01 * float(acts[pub_i])
                )
                if int(st["latch_at"][o]) <= ply:
                    st["active"][o] = 0
                    st["latched"][o] = 1
                    st["leaf_util"][o] = np.float32(st["acc"][o])
            return int(np.sum(st["active"] > 0))

        def step_wave(self, sid: int, acts: np.ndarray, **_kw: Any) -> int:
            return self._step_core(sid, acts)

        def eval_open_leaves_vgrp(self, sid: int, payoff: Any = None) -> int:
            del payoff
            st = self.slots[sid]
            op = st["active"] > 0
            st["leaf_util"][op] = st["acc"][op].astype(np.float32)
            return int(np.sum(op))

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    class _SoaFusedPool(_SoaCompactPool):
        def step_wave_and_pack_pub(
            self,
            sid: int,
            acts: np.ndarray,
            *,
            actions_are_cand_idx: bool = True,
            buckets: tuple[int, ...] = (),
            payoff: Any = None,
            auto_step_forced: bool = False,
        ) -> tuple[int, int, np.ndarray | None, np.ndarray | None]:
            del actions_are_cand_idx, payoff, auto_step_forced
            n_act = self._step_core(sid, acts)
            if n_act <= 0:
                return (0, 0, None, None)
            st = self.slots[sid]
            b_s = pick_bucket(n_act, tuple(buckets))
            if b_s != int(st["cur_bucket"]):
                # Mirror exact C++ compaction: shrink orig_map/n_comp ONLY on bucket transition!
                surv_orig = np.array(
                    [
                        int(st["orig_map"][i])
                        for i in range(int(st["n_comp"]))
                        if st["active"][int(st["orig_map"][i])] > 0
                    ],
                    dtype=np.int32,
                )
                st["orig_map"] = surv_orig
                st["n_comp"] = int(surv_orig.size)
                st["cur_bucket"] = b_s
            flat = self._pack_rows(st, st["orig_map"][: int(st["n_comp"])], b_s)
            return (n_act, b_s, None, flat)

    def _make_soa_jit(m_id: int, call_cnt: list[int]) -> dict[int, Any]:
        jmap: dict[int, Any] = {}
        for b in buckets:
            lay = layouts[b]
            assert lay is not None

            def _fn(_p: Any, flat_u32: np.ndarray, _lay: Any = lay, _b: int = b) -> np.ndarray:
                call_cnt[0] += 1
                tok0 = flat_u32[_lay.s_tok : _lay.s_tok + _b * 2496 : 2496].astype(np.int64)
                ext0 = (
                    flat_u32[_lay.s_ext : _lay.s_ext + _b * 312 : 312].astype(np.int64)
                    if _lay.s_ext >= 0
                    else np.zeros((_b,), dtype=np.int64)
                )
                ev0 = flat_u32[_lay.s_ev : _lay.s_ev + _b * _lay.w_ev : _lay.w_ev].astype(np.int64)
                db0 = flat_u32[_lay.s_db : _lay.s_db + _b * 128 : 128].astype(np.int64)
                el = flat_u32[_lay.s_meta : _lay.s_meta + _b].astype(np.int64)
                lc = flat_u32[_lay.s_meta + _b : _lay.s_meta + 2 * _b].astype(np.int64)
                h = (
                    tok0 * 3 + ext0 * 5 + ev0 * 7 + (db0 & 0xFF) + el * 11 + m_id * 13
                ) % np.maximum(lc, 1)
                return h.astype(np.int32)

            jmap[b] = _fn
        return jmap

    n_roots = 12
    lg = np.full((n_roots, 32), -9.0, dtype=np.float32)
    lg[:, :4] = np.array([1.2, 1.0, 0.9, 0.7], dtype=np.float32)
    prep = {
        "n_hero": n_roots,
        "hero_tok_pad128_u16": np.zeros((n_roots, 39, 128), dtype=np.uint16),
        "hero_events_u32": np.zeros((n_roots, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((n_roots,), dtype=np.int32),
        "hero_desc_bk": np.zeros((n_roots, 32, 16), dtype=np.int8),
        "hero_legal_counts": np.full((n_roots,), 4, dtype=np.int32),
    }

    def _run_case(
        enable_coal: bool, *, fused_mode: bool, r_ckpts: str, n_mod: int
    ) -> tuple[np.ndarray, list[np.ndarray], dict[str, Any], int, int, int]:
        calls = [0]
        captured_q: list[np.ndarray] = []
        cfg = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            rollout_ckpts=r_ckpts,
            wire_version=wv_e2e,
            k_worlds=32,
            shortlist_m=4,
            tau=0.025,
            margin_thr=2.0,
            max_rollout_ply=10,
            seq_halving=True,
        )
        pool: Any = _SoaFusedPool(fused=True) if fused_mode else _SoaCompactPool(fused=False)
        eng = V8SearchEngine(
            cfg=cfg,
            mext=_Mext(),
            eval_pool=_ExtPool(),
            sp=pool,
            root_actor_fn=lambda *_a: {
                "action_logits": lg,
                "b1_probs": np.full((n_roots, 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((n_roots, 3, 34), 0.1, dtype=np.float32),
            },
            portfolio_infer_params=tuple(f"p{i}" for i in range(n_mod)),
            portfolio_rollout_jits=tuple(_make_soa_jit(i, calls) for i in range(n_mod)),
            pub_splits=pub_splits,
            rollout_buckets=buckets,
            wave_cap=160,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=0.0,
            is_cpu=True,
        )
        eng._enable_tail_coalesce = enable_coal
        orig_sched = eng._run_wave_scheduler

        def _spy_sched(*a: Any, **kw: Any) -> None:
            orig_sched(*a, **kw)
            q_arg = a[6] if len(a) > 6 else kw["q_acc"]
            captured_q.clear()
            captured_q.extend(arr.copy() for arr in q_arg)

        eng._run_wave_scheduler = _spy_sched  # type: ignore[method-assign]
        act = eng.select_cohort_actions(0, prep)
        return (
            act,
            captured_q,
            eng.telemetry.to_dict(),
            calls[0],
            eng._tail_coalesced_launches,
            eng._tail_coalesced_slots_saved,
        )

    for fused_mode, r_ckpts, n_mod in (
        (True, "", 1),
        (True, "m0.st,m1.st", 2),
        (False, "", 1),
    ):
        act_on, q_on, td_on, calls_on, c_launches, c_saved = _run_case(
            True, fused_mode=fused_mode, r_ckpts=r_ckpts, n_mod=n_mod
        )
        act_off, q_off, td_off, calls_off, _, _ = _run_case(
            False, fused_mode=fused_mode, r_ckpts=r_ckpts, n_mod=n_mod
        )
        assert c_launches > 0 and c_saved > 0
        assert calls_on == calls_off - c_saved and calls_on < calls_off
        np.testing.assert_array_equal(act_on, act_off)
        assert td_on["search_overrides"] > 0
        assert len(q_on) == len(q_off) == n_roots
        for qa, qb in zip(q_on, q_off):
            np.testing.assert_array_equal(qa, qb)
        for k_int in ("search_overrides", "latched_lanes", "total_lanes", "open_leaf_vgrp_evals"):
            assert td_on[k_int] == td_off[k_int], f"{k_int}: {td_on[k_int]} != {td_off[k_int]}"
        for k_f in ("crn_se", "jensen_gap", "ess_ratio", "latch_frac"):
            assert td_on[k_f] == td_off[k_f], f"{k_f}: {td_on[k_f]} != {td_off[k_f]}"


def test_wave120a_hard_gate_threat_only_and_b2_thr() -> None:
    """Verify Win #2 --hard-gate-threat-only & --hard-gate-b2-danger-thr across all 5 regimes."""
    bf1 = np.uint16(0x3F80)
    bf05 = np.uint16(0x3F00)
    # 7 roots with narrow margin 0.8 < margin_thr=2.0:
    # 0: calm (low b2_danger=0.05) -> skipped when threat_only=True
    # 1: calm + high b2_danger=0.35 -> skipped when thr=0.0, RESCUED when thr=0.25!
    # 2: calm + boundary b2_danger=0.12 (float32 exact boundary test) -> rescued at thr=0.12!
    # 3: opp_rii -> ALWAYS searched
    # 4: opp_m2 -> ALWAYS searched
    # 5: is_s4w -> ALWAYS searched
    # 6: hero_rc (legal Riichi) -> ALWAYS searched
    n_r = 7
    tok = np.zeros((n_r, 39, 128), dtype=np.uint16)
    tok[3, TOK_OPP_SEAT_SLICE.start + 1, TOK_SEAT_COL_RIICHI] = bf1
    tok[4, TOK_OPP_SEAT_SLICE.start + 2, TOK_SEAT_COL_MELD_COUNT] = bf05
    tok[5, TOK_MATCH_ROW, TOK_MATCH_COL_IS_SOUTH4_PLUS] = bf1
    desc = np.full((n_r, 32, 16), -1, dtype=np.int8)
    for r in range(n_r):
        for s in range(4):
            desc[r, s, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
                KIND_DISCARD,
                s + 1,
                0,
            ]
    desc[6, 1, DESC_COL_KIND] = KIND_RIICHI_DISCARD
    lc = np.full((n_r,), 4, dtype=np.int32)
    logits = np.full((n_r, 32), -9.0, dtype=np.float32)
    logits[:, :4] = np.array([2.0, 1.2, 0.5, 0.1], dtype=np.float32)
    b2d = np.full((n_r, 3, 34), 0.05, dtype=np.float32)
    b2d[1, 0, 10] = np.float32(0.35)
    b2d[2, 2, 20] = np.float32(0.12)
    b2d[0, 1, 5] = np.float32(np.nan)  # NaN must never spuriously rescue calm root 0!

    eff_lg, _, has_ct, eff_cnt = apply_root_agari_and_twin_gate_np(logits, desc, lc, tok)

    # 1) Default hard_gate_threat_only=False: 100% bit-exact parity with HEAD (all 7 roots).
    s_def, c_def, l_def, inj_def = select_hard_turn_shortlists_np(
        eff_lg, desc, lc, tok, has_ct, eff_cnt, margin_thr=2.0, shortlist_m=4, min_prior=0.01
    )
    s_off, c_off, l_off, inj_off = select_hard_turn_shortlists_np(
        eff_lg,
        desc,
        lc,
        tok,
        has_ct,
        eff_cnt,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        b2_danger_3x34=b2d,
        hard_gate_threat_only=False,
        hard_gate_b2_danger_thr=0.25,
    )
    assert s_def == s_off == [0, 1, 2, 3, 4, 5, 6]
    assert inj_def == inj_off
    for a, b in zip(c_def, c_off):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(l_def, l_off):
        np.testing.assert_array_equal(a, b)

    # 2) hard_gate_threat_only=True, b2_thr=0.0: skips 100% of calm roots (0, 1, 2); keeps 3..6!
    s_th, _, _, _ = select_hard_turn_shortlists_np(
        eff_lg,
        desc,
        lc,
        tok,
        has_ct,
        eff_cnt,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        b2_danger_3x34=b2d,
        hard_gate_threat_only=True,
        hard_gate_b2_danger_thr=0.0,
    )
    assert s_th == [3, 4, 5, 6]

    # 3) hard_gate_threat_only=True, b2_thr=0.25: rescues dama root 1 (0.35), skips 0 and 2!
    s_b25, _, _, _ = select_hard_turn_shortlists_np(
        eff_lg,
        desc,
        lc,
        tok,
        has_ct,
        eff_cnt,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        b2_danger_3x34=b2d,
        hard_gate_threat_only=True,
        hard_gate_b2_danger_thr=0.25,
    )
    assert s_b25 == [1, 3, 4, 5, 6]

    # 4) Exact float32 boundary thr=0.12 rescues root 2 as well; b2_danger=None safely keeps [3..6].
    s_b12, _, _, _ = select_hard_turn_shortlists_np(
        eff_lg,
        desc,
        lc,
        tok,
        has_ct,
        eff_cnt,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        b2_danger_3x34=b2d,
        hard_gate_threat_only=True,
        hard_gate_b2_danger_thr=0.12,
    )
    assert s_b12 == [1, 2, 3, 4, 5, 6]
    s_none, _, _, _ = select_hard_turn_shortlists_np(
        eff_lg,
        desc,
        lc,
        tok,
        has_ct,
        eff_cnt,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        b2_danger_3x34=None,
        hard_gate_threat_only=True,
        hard_gate_b2_danger_thr=0.12,
    )
    assert s_none == [3, 4, 5, 6]

    # 4b) hard_gate_exclude_calm_hero_rc=True excludes pure calm hero_rc (root 6), keeps opp_rii,
    #     opp_m2, is_s4w (even when S4W ALSO has hero_rc!), and still honors b2_danger rescue!
    desc_s4_rc = desc.copy()
    desc_s4_rc[5, 1, DESC_COL_KIND] = KIND_PON  # S4W root 5 also has legal call
    s_no_rc, _, _, _ = select_hard_turn_shortlists_np(
        eff_lg,
        desc_s4_rc,
        lc,
        tok,
        has_ct,
        eff_cnt,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        b2_danger_3x34=b2d,
        hard_gate_threat_only=True,
        hard_gate_b2_danger_thr=0.0,
        hard_gate_exclude_calm_hero_rc=True,
    )
    assert s_no_rc == [3, 4, 5]
    s_no_rc_b2, _, _, _ = select_hard_turn_shortlists_np(
        eff_lg,
        desc_s4_rc,
        lc,
        tok,
        has_ct,
        eff_cnt,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        b2_danger_3x34=b2d,
        hard_gate_threat_only=True,
        hard_gate_b2_danger_thr=0.25,
        hard_gate_exclude_calm_hero_rc=True,
    )
    assert s_no_rc_b2 == [1, 3, 4, 5]
    # When hard_gate_threat_only=False, hard_gate_exclude_calm_hero_rc=True is a 100% no-op!
    s_no_rc_off, _, _, _ = select_hard_turn_shortlists_np(
        eff_lg,
        desc_s4_rc,
        lc,
        tok,
        has_ct,
        eff_cnt,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        b2_danger_3x34=b2d,
        hard_gate_threat_only=False,
        hard_gate_exclude_calm_hero_rc=True,
    )
    assert s_no_rc_off == [0, 1, 2, 3, 4, 5, 6]

    # 4c) Consistent eff_thr under hard_gate_threat_only=True + threat_margin_thr=4.5 (Wave-121G P2-2):
    #     A calm b2_danger-rescued root (margin 3.0 in [2.0, 4.5)) gets uniform threat_eff=4.5!
    lg_wide = logits.copy()
    lg_wide[:, 0] = 4.2  # margin = 4.2 - 1.2 = 3.0 (> margin_thr=2.0, < threat_margin_thr=4.5)
    eff_w, _, ct_w, cnt_w = apply_root_agari_and_twin_gate_np(lg_wide, desc, lc, tok)
    s_wide_b2, _, _, _ = select_hard_turn_shortlists_np(
        eff_w,
        desc,
        lc,
        tok,
        ct_w,
        cnt_w,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        threat_margin_thr=4.5,
        b2_danger_3x34=b2d,
        hard_gate_threat_only=True,
        hard_gate_b2_danger_thr=0.25,
        hard_gate_exclude_calm_hero_rc=True,
    )
    assert s_wide_b2 == [1, 3, 4, 5]

    # 5) CLI, validation, and summary dict keys.
    ap = build_arg_parser()
    ns = ap.parse_args(
        [
            "--cand-ckpt",
            "a.st",
            "--opp-ckpt",
            "b.st",
            "--hard-gate-threat-only",
            "--hard-gate-b2-danger-thr",
            "0.22",
            "--hard-gate-exclude-calm-hero-rc",
        ]
    )
    cfg_ok = V8SearchConfig(**vars(ns))
    cfg_ok.validate()
    assert cfg_ok.hard_gate_threat_only is True and math.isclose(
        cfg_ok.hard_gate_b2_danger_thr, 0.22
    )
    assert cfg_ok.hard_gate_exclude_calm_hero_rc is True
    summary = build_v8_summary_dict(
        {"games": 1},
        V8SearchTelemetry().to_dict(),
        cfg_ok,
        vgrp_path=Path("v.bin"),
        portfolio_paths=("a.st",),
        infonce_use_physics=False,
        b2_bias=0.0,
    )
    assert summary["search_hard_gate_threat_only"] is True
    assert math.isclose(summary["search_hard_gate_b2_danger_thr"], 0.22)
    assert summary["search_hard_gate_exclude_calm_hero_rc"] is True
    for bad_v in (-0.01, float("nan"), float("inf")):
        _assert_raises(
            ValueError,
            "hard-gate-b2-danger-thr",
            V8SearchConfig(
                cand_ckpt="a.st", opp_ckpt="b.st", hard_gate_b2_danger_thr=bad_v
            ).validate,
        )

    # 6) End-to-end V8SearchEngine enables want_b2d for BOTH select_cohort_actions and merged!
    class _SpyExt:
        def __init__(self) -> None:
            self.hard_seen: list[list[int]] = []

        def get_hero_state_bytes_and_actions(
            self, _c: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            self.hard_seen.append([int(x) for x in slots.tolist()])
            n = int(slots.size)
            return [b"S" * 8 for _ in range(n)], np.tile(
                np.arange(32, dtype=np.int32)[None, :], (n, 1)
            )

    class _ZeroPool:
        num_slots = 2

        def load_stage2_wave_ragged(self, _sid: int, *_a: Any, **_kw: Any) -> int:
            return 0

        def get_slot_views(self, _sid: int) -> dict[str, Any]:
            z = np.zeros((1024,), dtype=np.float32)
            return {
                "active": z.astype(np.uint8),
                "latched": np.ones((1024,), dtype=np.uint8),
                "leaf_util": z,
            }

    class _ZeroMext:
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

    prep_g = {
        "n_hero": n_r,
        "hero_tok_pad128_u16": tok,
        "hero_events_u32": np.zeros((n_r, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((n_r,), dtype=np.int32),
        "hero_desc_bk": desc,
        "hero_legal_counts": lc,
    }
    spy_ext = _SpyExt()
    eng_hg = V8SearchEngine(
        cfg=V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=4,
            shortlist_m=4,
            margin_thr=2.0,
            hard_gate_threat_only=True,
            hard_gate_b2_danger_thr=0.25,
        ),
        mext=_ZeroMext(),
        eval_pool=spy_ext,
        sp=_ZeroPool(),
        root_actor_fn=lambda t, *_a: {
            "action_logits": np.tile(logits, (int(t.shape[0]) // n_r, 1)),
            "b1_probs": np.full((int(t.shape[0]), 4, 37), 0.25, dtype=np.float32),
            "b2_wait_probs": np.full((int(t.shape[0]), 3, 34), 0.1, dtype=np.float32),
            "b2_danger_probs": np.tile(b2d, (int(t.shape[0]) // n_r, 1, 1)),
        },
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({128: lambda *_a: np.zeros((128,), dtype=np.int32)},),
        pub_splits={128: (128, 256)},
        rollout_buckets=(128,),
        wave_cap=128,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=0.0,
        is_cpu=True,
    )
    eng_hg.select_cohort_actions(0, prep_g)
    eng_hg.select_merged_cohort_actions([(0, prep_g), (1, prep_g)])
    assert spy_ext.hard_seen == [[1, 3, 4, 5, 6], [1, 3, 4, 5, 6], [1, 3, 4, 5, 6]]

    spy_ext_nrc = _SpyExt()
    eng_hg_nrc = V8SearchEngine(
        cfg=V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=4,
            shortlist_m=4,
            margin_thr=2.0,
            hard_gate_threat_only=True,
            hard_gate_b2_danger_thr=0.25,
            hard_gate_exclude_calm_hero_rc=True,
        ),
        mext=_ZeroMext(),
        eval_pool=spy_ext_nrc,
        sp=_ZeroPool(),
        root_actor_fn=lambda t, *_a: {
            "action_logits": np.tile(logits, (int(t.shape[0]) // n_r, 1)),
            "b1_probs": np.full((int(t.shape[0]), 4, 37), 0.25, dtype=np.float32),
            "b2_wait_probs": np.full((int(t.shape[0]), 3, 34), 0.1, dtype=np.float32),
            "b2_danger_probs": np.tile(b2d, (int(t.shape[0]) // n_r, 1, 1)),
        },
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({128: lambda *_a: np.zeros((128,), dtype=np.int32)},),
        pub_splits={128: (128, 256)},
        rollout_buckets=(128,),
        wave_cap=128,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=0.0,
        is_cpu=True,
    )
    eng_hg_nrc.select_cohort_actions(0, prep_g)
    assert spy_ext_nrc.hard_seen == [[1, 3, 4, 5]]

    # 7) want_b2d skips b2_danger_probs D2H when hard_gate_threat_only=False (even if b2_thr > 0)!
    fetched_keys_log: list[tuple[str, ...]] = []

    class _SpyFwdDict(dict[str, Any]):
        def __getitem__(self, k: str) -> Any:
            fetched_keys_log.append((k,))
            return super().__getitem__(k)

    eng_no_b2d = V8SearchEngine(
        cfg=V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=4,
            shortlist_m=4,
            margin_thr=2.0,
            hard_gate_threat_only=False,
            hard_gate_b2_danger_thr=0.25,
        ),
        mext=_ZeroMext(),
        eval_pool=_SpyExt(),
        sp=_ZeroPool(),
        root_actor_fn=lambda t, *_a: _SpyFwdDict(
            {
                "action_logits": np.tile(logits, (int(t.shape[0]) // n_r, 1)),
                "b1_probs": np.full((int(t.shape[0]), 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((int(t.shape[0]), 3, 34), 0.1, dtype=np.float32),
                "b2_danger_probs": np.tile(b2d, (int(t.shape[0]) // n_r, 1, 1)),
            }
        ),
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({128: lambda *_a: np.zeros((128,), dtype=np.int32)},),
        pub_splits={128: (128, 256)},
        rollout_buckets=(128,),
        wave_cap=128,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=0.0,
        is_cpu=True,
    )
    eng_no_b2d.select_cohort_actions(0, prep_g)
    eng_no_b2d.select_merged_cohort_actions([(0, prep_g), (1, prep_g)])
    assert ("b2_danger_probs",) not in fetched_keys_log

    # 8) blind_fork_eval._eval_config_on_bank forwards Win #2 flags + b2d_all cleanly (Wave-121G P2-1).
    from hydra3_v8 import blind_fork_eval as bfe_mod

    bfe_bank = {
        "tok_pub": tok,
        "desc_bk": desc,
        "legal_counts": lc,
        "cand_actions": np.tile(np.arange(32, dtype=np.int32)[None, :], (n_r, 1)),
        "opp_riichi": np.zeros((n_r, 3), dtype=np.uint8),
    }
    bfe_actor = {"action_logits": logits, "b2_danger_probs": b2d}
    bfe_mod_stub = types.SimpleNamespace(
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
    bfe_base = V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", k_worlds=4, shortlist_m=4)
    bfe_u4 = np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32)
    bfe_seen: list[tuple[list[int], bool, bool, float, bool]] = []
    orig_sel = bfe_mod.rt.select_hard_turn_shortlists_np

    def _spy_bfe_sel(
        *a: Any, **kw: Any
    ) -> tuple[list[int], list[np.ndarray], list[np.ndarray], int]:
        res = orig_sel(*a, **kw)
        bfe_seen.append(
            (
                list(res[0]),
                kw.get("b2_danger_3x34") is not None,
                bool(kw.get("hard_gate_threat_only", False)),
                float(kw.get("hard_gate_b2_danger_thr", 0.0)),
                bool(kw.get("hard_gate_exclude_calm_hero_rc", False)),
            )
        )
        return [], res[1], res[2], res[3]

    with patch.object(bfe_mod.rt, "select_hard_turn_shortlists_np", side_effect=_spy_bfe_sel):
        bfe_mod._eval_config_on_bank(
            "hg_on",
            {
                "hard_gate_threat_only": True,
                "hard_gate_b2_danger_thr": 0.25,
                "hard_gate_exclude_calm_hero_rc": True,
            },
            bfe_base,
            bfe_bank,
            [b"S"] * n_r,
            bfe_actor,
            bfe_mod_stub,
            None,
            None,
            bfe_u4,
        )
        bfe_mod._eval_config_on_bank(
            "hg_off",
            {"hard_gate_threat_only": False, "hard_gate_b2_danger_thr": 0.25},
            bfe_base,
            bfe_bank,
            [b"S"] * n_r,
            bfe_actor,
            bfe_mod_stub,
            None,
            None,
            bfe_u4,
        )
    assert bfe_seen == [
        ([1, 3, 4, 5], True, True, 0.25, True),
        ([0, 1, 2, 3, 4, 5, 6], False, False, 0.25, False),
    ]


def test_wave120a_win3c_single_buffer_u32_rollout_jit_0ulp_parity() -> None:
    """Verify Win #3c single-buffer flat_u32 rollout JIT matches legacy 2-tuple input at 0.0 ULP."""
    import os

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    ensure_tpu_import_path()
    import jax
    import jax.numpy as jnp
    from hydra3_tpu.config import CAND_FEAT_COLS_V73, TOK_EXT_COLS_V73, V72ModelConfig
    from hydra3_tpu.eval_tpu import eval_infer_params_to_dict, pack_eval_infer_params
    from hydra3_tpu.model import forward_model
    from hydra3_tpu.safetensors_io import init_model_params

    class _SlicesMext:
        @staticmethod
        def flat_part_slices(
            b: int, b_min: int = 0, wire_version: int = 6
        ) -> dict[str, tuple[int, int]]:
            return _mock_soa_flat_part_slices(b, b_min, wire_version)

    rng = np.random.default_rng(1203120)
    b_sz = 4
    bf16_dt = np.dtype(jnp.bfloat16)

    for wv in (6, 7, 8):
        cfg_m = V72ModelConfig(
            width=256,
            depth=2,
            heads=4,
            ff_dim=512,
            wire_version=wv,
            enable_cand_direct=(wv == 7),
        )
        params = init_model_params(cfg_m, seed=120 + wv)
        inf_p = pack_eval_infer_params(params, cfg_m, None)
        jits, splits = build_rollout_bucket_jits(_SlicesMext(), cfg_m, {}, (b_sz,), wv)
        s_tail, tot_w = splits[b_sz]
        sl = _mock_soa_flat_part_slices(b_sz, 0, wv)

        flat_np = np.zeros((tot_w,), dtype=np.uint32)
        # Populate realistic finite bf16 bit patterns for tok/ext/cf and deterministic ev/desc/meta.
        s_mt = sl["maj_tok_u16"][0]
        tok_f = rng.normal(0.0, 0.5, size=(b_sz, 39, 128)).astype(bf16_dt)
        flat_np[s_mt : s_mt + (b_sz * 39 * 128) // 2] = tok_f.reshape(-1).view(np.uint32)
        if wv in (7, 8):
            s_ext = sl["maj_tok_ext_u16"][0]
            ext_f = rng.normal(0.0, 0.5, size=(b_sz, 39, TOK_EXT_COLS_V73)).astype(bf16_dt)
            flat_np[s_ext : s_ext + (b_sz * 39 * TOK_EXT_COLS_V73) // 2] = ext_f.reshape(-1).view(
                np.uint32
            )
        if wv == 7:
            s_cf = sl["maj_cand_feat_u16"][0]
            cf_f = rng.normal(0.0, 0.5, size=(b_sz, 32, CAND_FEAT_COLS_V73)).astype(bf16_dt)
            flat_np[s_cf : s_cf + (b_sz * 32 * CAND_FEAT_COLS_V73) // 2] = cf_f.reshape(-1).view(
                np.uint32
            )
        max_ev = 96 if wv == 7 else 72
        s_ev = sl["maj_ev_u32"][0]
        flat_np[s_ev : s_ev + b_sz * max_ev] = rng.integers(
            0, 64, size=(b_sz * max_ev,), dtype=np.uint32
        )
        s_db = sl["maj_desc_bk_i8"][0]
        db_i8 = rng.integers(0, 34, size=(b_sz, 32, 16), dtype=np.int8)
        flat_np[s_db : s_db + b_sz * 128] = db_i8.reshape(-1).view(np.uint32)
        s_meta = sl["meta_i32"][0]
        flat_np[s_meta : s_meta + b_sz] = np.array([1, 3, 5, 2], dtype=np.uint32)
        flat_np[s_meta + b_sz : s_meta + 2 * b_sz] = np.array([6, 10, 4, 8], dtype=np.uint32)

        # New single-buffer flat_u32 rollout JIT output.
        act_new = np.asarray(jits[b_sz](inf_p, jnp.asarray(flat_np)), dtype=np.int32)

        # Legacy 2-tuple (bf16_1d, tail_u32) reference path.
        bf16_1d = jnp.asarray(flat_np[:s_tail].view(bf16_dt))
        tail_u32 = jnp.asarray(flat_np[s_tail:tot_w])
        tok_ref = bf16_1d[s_mt * 2 : s_mt * 2 + b_sz * 39 * 128].reshape(b_sz, 39, 128)
        ext_ref = (
            bf16_1d[
                sl["maj_tok_ext_u16"][0] * 2 : sl["maj_tok_ext_u16"][0] * 2
                + b_sz * 39 * TOK_EXT_COLS_V73
            ].reshape(b_sz, 39, TOK_EXT_COLS_V73)
            if wv in (7, 8)
            else None
        )
        cf_ref = (
            bf16_1d[
                sl["maj_cand_feat_u16"][0] * 2 : sl["maj_cand_feat_u16"][0] * 2
                + b_sz * 32 * CAND_FEAT_COLS_V73
            ].reshape(b_sz, 32, CAND_FEAT_COLS_V73)
            if wv == 7
            else None
        )
        ev_ref = tail_u32[s_ev - s_tail : s_ev - s_tail + b_sz * max_ev].reshape(b_sz, max_ev)
        db_ref = tail_u32[s_db - s_tail : s_db - s_tail + b_sz * 128].reshape(b_sz, 32, 4)
        meta_ref = jax.lax.bitcast_convert_type(
            tail_u32[s_meta - s_tail : s_meta - s_tail + 2 * b_sz], jnp.int32
        )
        lc_ref = jnp.maximum(meta_ref[b_sz : 2 * b_sz], jnp.int32(1))
        out_ref = forward_model(
            eval_infer_params_to_dict(inf_p),
            cfg_m,
            tok_ref,
            tokens_ext_bf16=ext_ref,
            events_u32=ev_ref,
            event_lens=meta_ref[:b_sz],
            desc_bk=None,
            desc_u32=db_ref,
            cand_feat_bf16=cf_ref,
            legal_counts=lc_ref,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops={},
        )
        assert out_ref.action_logits is not None
        valid_ref = jnp.arange(32, dtype=jnp.int32)[None, :] < lc_ref[:, None]
        lg_ref = jnp.where(valid_ref, out_ref.action_logits.astype(jnp.float32), jnp.float32(-1e30))
        act_ref = np.asarray(jnp.argmax(lg_ref, axis=-1), dtype=np.int32)
        np.testing.assert_array_equal(act_new, act_ref)

        # Also verify exact 0.0 ULP equality on every unpacked bf16/u32 tensor passed into forward_model!
        seen_new: dict[str, Any] = {}

        def _make_capture(dst: dict[str, Any]) -> Any:
            def _capture_fwd(
                _p: Any,
                _cfg: Any,
                tok: Any,
                *,
                tokens_ext_bf16: Any = None,
                events_u32: Any = None,
                event_lens: Any = None,
                desc_u32: Any = None,
                cand_feat_bf16: Any = None,
                legal_counts: Any = None,
                **_kw: Any,
            ) -> Any:
                dst["tok_sig"] = (tuple(int(d) for d in tok.shape), tok.dtype)
                dst["ext_sig"] = (
                    None
                    if tokens_ext_bf16 is None
                    else (tuple(int(d) for d in tokens_ext_bf16.shape), tokens_ext_bf16.dtype)
                )
                dst["ev_sig"] = (tuple(int(d) for d in events_u32.shape), events_u32.dtype)
                dst["el_sig"] = (tuple(int(d) for d in event_lens.shape), event_lens.dtype)
                dst["db_sig"] = (tuple(int(d) for d in desc_u32.shape), desc_u32.dtype)
                dst["cf_sig"] = (
                    None
                    if cand_feat_bf16 is None
                    else (tuple(int(d) for d in cand_feat_bf16.shape), cand_feat_bf16.dtype)
                )
                dst["lc_sig"] = (tuple(int(d) for d in legal_counts.shape), legal_counts.dtype)
                return types.SimpleNamespace(
                    action_logits=jnp.zeros((b_sz, 32), dtype=jnp.float32),
                )

            return _capture_fwd

        with patch("hydra3_tpu.model.forward_model", side_effect=_make_capture(seen_new)):
            jits_cap, _ = build_rollout_bucket_jits(_SlicesMext(), cfg_m, {}, (b_sz,), wv)
            _ = jits_cap[b_sz](inf_p, jnp.asarray(flat_np))
        assert seen_new["tok_sig"] == ((b_sz, 39, 128), jnp.bfloat16)
        assert seen_new["ext_sig"] == (
            ((b_sz, 39, TOK_EXT_COLS_V73), jnp.bfloat16) if wv in (7, 8) else None
        )
        assert seen_new["cf_sig"] == (
            ((b_sz, 32, CAND_FEAT_COLS_V73), jnp.bfloat16) if wv == 7 else None
        )
        assert seen_new["ev_sig"] == ((b_sz, max_ev), jnp.uint32)
        assert seen_new["db_sig"] == ((b_sz, 32, 4), jnp.uint32)
        assert seen_new["el_sig"] == ((b_sz,), jnp.int32)
        assert seen_new["lc_sig"] == ((b_sz,), jnp.int32)
        # Capture non-traced values via direct eval helper (bitcast exact equality).
        tok_u32_bc = jax.lax.bitcast_convert_type(
            jnp.asarray(flat_np)[s_mt : s_mt + (b_sz * 39 * 128) // 2].reshape(b_sz, 39, 64),
            jnp.bfloat16,
        ).reshape(b_sz, 39, 128)
        np.testing.assert_array_equal(
            np.asarray(tok_u32_bc).view(np.uint16), np.asarray(tok_ref).view(np.uint16)
        )
        if ext_ref is not None:
            ext_u32_bc = jax.lax.bitcast_convert_type(
                jnp.asarray(flat_np)[
                    sl["maj_tok_ext_u16"][0] : sl["maj_tok_ext_u16"][0]
                    + (b_sz * 39 * TOK_EXT_COLS_V73) // 2
                ].reshape(b_sz, 39, TOK_EXT_COLS_V73 // 2),
                jnp.bfloat16,
            ).reshape(b_sz, 39, TOK_EXT_COLS_V73)
            np.testing.assert_array_equal(
                np.asarray(ext_u32_bc).view(np.uint16), np.asarray(ext_ref).view(np.uint16)
            )
        if cf_ref is not None:
            cf_u32_bc = jax.lax.bitcast_convert_type(
                jnp.asarray(flat_np)[
                    sl["maj_cand_feat_u16"][0] : sl["maj_cand_feat_u16"][0]
                    + (b_sz * 32 * CAND_FEAT_COLS_V73) // 2
                ].reshape(b_sz, 32, CAND_FEAT_COLS_V73 // 2),
                jnp.bfloat16,
            ).reshape(b_sz, 32, CAND_FEAT_COLS_V73)
            np.testing.assert_array_equal(
                np.asarray(cf_u32_bc).view(np.uint16), np.asarray(cf_ref).view(np.uint16)
            )


def test_wave136d_3v1_anti_gridlock_mp_pikl_margin_gate_ggse() -> None:
    """Verify Wave-136D 3v1 anti-gridlock wiring: default-off parity, MP-piKL, Margin Gate, GGSE."""
    # 1) Bit-exact default-off parity with select_v8_search_action (with and without CV).
    log_pi = np.log(np.array([0.55, 0.30, 0.15], dtype=np.float64))
    q_w = np.array(
        [
            [0.10, 0.12, 0.08, 0.10],
            [0.18, 0.22, 0.14, 0.18],
            [0.05, 0.06, 0.04, 0.05],
        ],
        dtype=np.float64,
    )
    w_w = np.array([1.0, 2.0, 1.0, 4.0], dtype=np.float64)
    cv_m = np.array([0.09, 0.17, 0.05], dtype=np.float64)
    cv_w = q_w - 0.01

    ref_plain = select_v8_search_action(log_pi, q_w, w_w, tau=0.025)
    got_plain = select_v8_final_action_with_anti_gridlock(log_pi, q_w, w_w, tau=0.025)
    assert got_plain.mode == "god_eq" and got_plain.policy is None
    assert got_plain.chosen_m == ref_plain.best_m == 1
    assert got_plain.decision.best_m == ref_plain.best_m
    np.testing.assert_array_equal(got_plain.decision.q_bar, ref_plain.q_bar)
    np.testing.assert_array_equal(got_plain.decision.scores, ref_plain.scores)
    assert got_plain.decision.crn_se == ref_plain.crn_se
    assert got_plain.decision.jensen_gap == ref_plain.jensen_gap
    assert got_plain.decision.ess_ratio == ref_plain.ess_ratio

    ref_cv = select_v8_search_action(
        log_pi, q_w, w_w, tau=0.025, ctrl_bank_mean=cv_m, ctrl_worlds=cv_w
    )
    got_cv = select_v8_final_action_with_anti_gridlock(
        log_pi, q_w, w_w, tau=0.025, ctrl_bank_mean=cv_m, ctrl_worlds=cv_w
    )
    assert got_cv.chosen_m == ref_cv.best_m
    np.testing.assert_array_equal(got_cv.decision.q_bar, ref_cv.q_bar)
    np.testing.assert_array_equal(got_cv.decision.scores, ref_cv.scores)

    td_empty = V8SearchTelemetry().to_dict()
    for hidden_k in (
        "mp_pikl_roots",
        "mp_pikl_kl_mean",
        "mp_pikl_leak_mean",
        "mp_pikl_stoch_flips",
        "margin_gate_roots",
        "margin_gate_blocks",
        "margin_gate_block_rate",
        "ggse_roots",
        "ggse_stoch_flips",
    ):
        assert hidden_k not in td_empty

    # 2) MP-Leakage piKL rejects kingmaking (+2.0 hero, +3.0 opp1) in favor of clean (+1.8, 0.0).
    lp_km = np.log(np.array([0.34, 0.33, 0.33], dtype=np.float64))
    q_km = np.array(
        [[0.0, 0.0, 0.0, 0.0], [2.0, 2.0, 2.0, 2.0], [1.8, 1.8, 1.8, 1.8]], dtype=np.float64
    )
    # 3 opponents x 3 actions x 4 worlds (constant-sum per action).
    qo_km = np.zeros((3, 3, 4), dtype=np.float64)
    qo_km[:, 1, :] = np.array([[3.0], [-2.5], [-2.5]], dtype=np.float64)
    qo_km[:, 2, :] = np.array([[0.0], [-0.9], [-0.9]], dtype=np.float64)
    w_unif4 = np.ones((4,), dtype=np.float64)

    res_noleak = select_v8_final_action_with_anti_gridlock(
        lp_km,
        q_km,
        w_unif4,
        tau=0.025,
        incumbent_idx=0,
        mp_pikl_tau=0.05,
        mp_pikl_leak_weight=0.0,
        root_seed=None,
    )
    assert res_noleak.mode == "mp_pikl" and res_noleak.chosen_m == 1
    assert res_noleak.policy is not None and float(res_noleak.policy[1]) > 0.95

    res_leak = select_v8_final_action_with_anti_gridlock(
        lp_km,
        q_km,
        w_unif4,
        tau=0.025,
        q_opps_worlds=qo_km,
        incumbent_idx=0,
        mp_pikl_tau=0.05,
        mp_pikl_leak_weight=0.25,
        root_seed=derive_anti_gridlock_root_seed(91000, 7, hero_seat=0, root_step=12),
    )
    assert res_leak.mode == "mp_pikl" and res_leak.chosen_m == 2
    assert res_leak.policy is not None and float(res_leak.policy[2]) > 0.999
    assert math.isclose(res_leak.chosen_leakage, 0.0, abs_tol=1.0e-12)
    assert res_leak.kl_div > 0.0
    # Defect #4 regression: deterministic kingmaker rejection (mode == 2 == chosen) is NOT a flip!
    assert res_leak.decision.best_m == 1 and res_leak.stoch_flipped is False

    # Defect #1 regression (CRITICAL): continuous Boltzmann piKL suppresses negative Qs & penalized
    # kingmakers even when max_adv <= 0 (never collapsing back to un-tilted pi_prior!).
    lp_di = np.log(np.array([0.55, 0.45], dtype=np.float64))
    q_di = np.array([[0.0, 0.0, 0.0, 0.0], [-0.8, -0.8, -0.8, -0.8]], dtype=np.float64)
    res_di = select_v8_final_action_with_anti_gridlock(
        lp_di,
        q_di,
        w_unif4,
        tau=0.025,
        incumbent_idx=0,
        mp_pikl_tau=0.05,
        mp_pikl_leak_weight=0.0,
        root_seed=derive_anti_gridlock_root_seed(91000, 1, hero_seat=0, root_step=1),
    )
    exp_di_p1 = (0.45 * math.exp(-16.0)) / (0.55 + 0.45 * math.exp(-16.0))
    assert res_di.policy is not None
    assert math.isclose(float(res_di.policy[1]), exp_di_p1, rel_tol=1.0e-12, abs_tol=1.0e-15)
    assert float(res_di.policy[1]) < 1.0e-6 and res_di.kl_div > 0.5
    assert all(
        select_v8_final_action_with_anti_gridlock(
            lp_di,
            q_di,
            w_unif4,
            tau=0.025,
            incumbent_idx=0,
            mp_pikl_tau=0.05,
            mp_pikl_leak_weight=0.0,
            root_seed=derive_anti_gridlock_root_seed(91000, 1, hero_seat=k & 3, root_step=k),
        ).chosen_m
        == 0
        for k in range(256)
    )

    # Penalized kingmaker (q_hero=[0.0, +0.10], opp0 leak=+3.0, eta=0.25 -> q_tilde=[0.0, -0.65]).
    lp_pk = np.log(np.array([0.51, 0.49], dtype=np.float64))
    q_pk = np.array([[0.0, 0.0, 0.0, 0.0], [0.10, 0.10, 0.10, 0.10]], dtype=np.float64)
    qo_pk = np.zeros((3, 2, 4), dtype=np.float64)
    qo_pk[:, 1, :] = np.array([[3.0], [-1.55], [-1.55]], dtype=np.float64)
    res_pk = select_v8_final_action_with_anti_gridlock(
        lp_pk,
        q_pk,
        w_unif4,
        tau=0.025,
        q_opps_worlds=qo_pk,
        incumbent_idx=0,
        mp_pikl_tau=0.05,
        mp_pikl_leak_weight=0.25,
        root_seed=None,
    )
    exp_pk_p1 = (0.49 * math.exp(-13.0)) / (0.51 + 0.49 * math.exp(-13.0))
    assert res_pk.policy is not None and res_pk.chosen_m == 0
    assert math.isclose(float(res_pk.policy[1]), exp_pk_p1, rel_tol=1.0e-12, abs_tol=1.0e-15)
    assert float(res_pk.policy[1]) < 1.0e-5 and res_pk.kl_div > 0.6

    # Zero discontinuity across q1 = -1e-12, 0.0, +1e-12; exact tie recovers pi_prior.
    pi_neg = select_v8_final_action_with_anti_gridlock(
        lp_di,
        np.array([[0.0] * 4, [-1.0e-12] * 4], dtype=np.float64),
        w_unif4,
        tau=0.025,
        incumbent_idx=0,
        mp_pikl_tau=0.05,
    ).policy
    res_zero = select_v8_final_action_with_anti_gridlock(
        lp_di,
        np.array([[0.0] * 4, [0.0] * 4], dtype=np.float64),
        w_unif4,
        tau=0.025,
        incumbent_idx=0,
        mp_pikl_tau=0.05,
    )
    pi_pos = select_v8_final_action_with_anti_gridlock(
        lp_di,
        np.array([[0.0] * 4, [+1.0e-12] * 4], dtype=np.float64),
        w_unif4,
        tau=0.025,
        incumbent_idx=0,
        mp_pikl_tau=0.05,
    ).policy
    assert pi_neg is not None and res_zero.policy is not None and pi_pos is not None
    np.testing.assert_allclose(res_zero.policy, np.array([0.55, 0.45]), atol=1.0e-15)
    assert math.isclose(res_zero.kl_div, 0.0, abs_tol=1.0e-15)
    assert float(np.max(np.abs(pi_pos - res_zero.policy))) < 1.0e-10
    assert float(np.max(np.abs(pi_neg - res_zero.policy))) < 1.0e-10

    # Deterministic per-seat symmetry breaking across 3 Hydra copies (seats 0, 1, 2) on exact ties.
    lp_tie = np.log(np.array([0.5, 0.5], dtype=np.float64))
    q_tie = np.ones((2, 4), dtype=np.float64)
    seat_traces: list[tuple[int, ...]] = []
    for seat in (0, 1, 2):
        draws_a = tuple(
            select_v8_final_action_with_anti_gridlock(
                lp_tie,
                q_tie,
                w_unif4,
                tau=0.025,
                incumbent_idx=0,
                mp_pikl_tau=0.05,
                mp_pikl_leak_weight=0.0,
                root_seed=derive_anti_gridlock_root_seed(91000, 42, hero_seat=seat, root_step=step),
            ).chosen_m
            for step in range(32)
        )
        draws_b = tuple(
            select_v8_final_action_with_anti_gridlock(
                lp_tie,
                q_tie,
                w_unif4,
                tau=0.025,
                incumbent_idx=0,
                mp_pikl_tau=0.05,
                mp_pikl_leak_weight=0.0,
                root_seed=derive_anti_gridlock_root_seed(91000, 42, hero_seat=seat, root_step=step),
            ).chosen_m
            for step in range(32)
        )
        assert draws_a == draws_b  # 100% deterministic per seat!
        assert 0 in draws_a and 1 in draws_a
        seat_traces.append(draws_a)
    assert len(set(seat_traces)) == 3  # All 3 copies diverge independently!
    assert any(
        len({seat_traces[0][t], seat_traces[1][t], seat_traces[2][t]}) > 1 for t in range(32)
    )

    # 3) Margin Gate + GGSE blocks leaky challengers (M_hat > tau_m) and falls back to incumbent.
    lp_mg = np.log(np.array([0.60, 0.40], dtype=np.float64))
    q_mg = np.array([[0.0, 0.0, 0.0, 0.0], [1.5, 1.5, 1.5, 1.5]], dtype=np.float64)
    qo_mg = np.zeros((3, 2, 4), dtype=np.float64)
    qo_mg[:, 1, :] = np.array([[0.80], [-1.15], [-1.15]], dtype=np.float64)

    res_mg_blk = select_v8_final_action_with_anti_gridlock(
        lp_mg,
        q_mg,
        w_unif4,
        tau=0.025,
        q_opps_worlds=qo_mg,
        incumbent_idx=0,
        margin_gate_tau_m=0.10,
        ggse_eps=0.0,
        root_seed=derive_anti_gridlock_root_seed(91000, 1, 0, 5),
    )
    assert res_mg_blk.mode == "margin_gate"
    assert res_mg_blk.chosen_m == 0
    assert res_mg_blk.margin_gate_blocked is True
    assert math.isclose(res_mg_blk.chosen_leakage, 0.0, abs_tol=1.0e-12)
    # Defect #4 regression: deterministic Margin Gate block (ggse_eps=0) is NOT a stochastic flip!
    assert res_mg_blk.decision.best_m == 1 and res_mg_blk.stoch_flipped is False

    # Defect #2 regression (MAJOR): Margin Gate preserves God-Equation KL anchor (tau * log pi_0).
    lp_kl_anc = np.log(np.array([0.95, 0.05], dtype=np.float64))
    q_kl_anc = np.array([[0.0] * 4, [0.005] * 4], dtype=np.float64)
    qo_kl_anc = np.zeros((3, 2, 4), dtype=np.float64)
    res_mg_kl = select_v8_final_action_with_anti_gridlock(
        lp_kl_anc,
        q_kl_anc,
        w_unif4,
        tau=0.025,
        q_opps_worlds=qo_kl_anc,
        incumbent_idx=0,
        margin_gate_tau_m=100.0,
        ggse_eps=0.0,
    )
    assert res_mg_kl.decision.best_m == 0
    assert res_mg_kl.chosen_m == 0
    assert res_mg_kl.margin_gate_blocked is False
    assert res_mg_kl.stoch_flipped is False

    # With a clean 3rd challenger alongside leaky action 1, Margin Gate picks clean action 2.
    res_mg_clean = select_v8_final_action_with_anti_gridlock(
        lp_km,
        q_km,
        w_unif4,
        tau=0.025,
        q_opps_worlds=qo_km,
        incumbent_idx=0,
        margin_gate_tau_m=0.10,
        ggse_eps=0.0,
    )
    assert res_mg_clean.chosen_m == 2 and res_mg_clean.margin_gate_blocked is True
    assert res_mg_clean.stoch_flipped is False

    # Margin Gate + GGSE stochastic mix samples from pi_ggse = (1 - eps) * e_{a_cert} + eps * pi0.
    mg_ggse_draws = [
        select_v8_final_action_with_anti_gridlock(
            lp_mg,
            q_mg,
            w_unif4,
            tau=0.025,
            q_opps_worlds=qo_mg,
            incumbent_idx=0,
            margin_gate_tau_m=0.10,
            ggse_eps=0.40,
            root_seed=derive_anti_gridlock_root_seed(91000, 9, hero_seat=k & 3, root_step=k),
        )
        for k in range(200)
    ]
    exp_pi_ggse = 0.40 * np.array([0.60, 0.40], dtype=np.float64)
    exp_pi_ggse[0] += 0.60
    assert mg_ggse_draws[0].policy is not None
    np.testing.assert_allclose(mg_ggse_draws[0].policy, exp_pi_ggse, atol=1.0e-15)
    assert 0 < sum(1 for r in mg_ggse_draws if r.chosen_m == 1) < 200
    assert all(r.stoch_flipped == (r.chosen_m != 0) for r in mg_ggse_draws)

    # 4) Pure GGSE fallback (ggse_eps > 0 alone) mixes (1 - eps) * e_{a_det} + eps * pi_prior.
    pure_ggse = select_v8_final_action_with_anti_gridlock(
        lp_mg,
        q_mg,
        w_unif4,
        tau=0.025,
        ggse_eps=0.25,
        root_seed=derive_anti_gridlock_root_seed(91000, 3, 1, 4),
    )
    assert pure_ggse.mode == "ggse" and pure_ggse.decision.best_m == 1
    exp_mix = 0.25 * np.array([0.60, 0.40], dtype=np.float64)
    exp_mix[1] += 0.75
    assert pure_ggse.policy is not None
    np.testing.assert_allclose(pure_ggse.policy, exp_mix, atol=1.0e-15)

    # 4b) MP-Leakage piKL + GGSE blend mixes (1 - eps) * pi_pikl + eps * pi_prior.
    res_mp_ggse = select_v8_final_action_with_anti_gridlock(
        lp_km,
        q_km,
        w_unif4,
        tau=0.025,
        q_opps_worlds=qo_km,
        incumbent_idx=0,
        mp_pikl_tau=0.05,
        mp_pikl_leak_weight=0.25,
        ggse_eps=0.20,
        root_seed=derive_anti_gridlock_root_seed(91000, 7, hero_seat=1, root_step=12),
    )
    assert res_mp_ggse.mode == "mp_pikl" and res_mp_ggse.policy is not None
    assert res_leak.policy is not None
    exp_mp_blend = 0.80 * res_leak.policy + 0.20 * np.array([0.34, 0.33, 0.33], dtype=np.float64)
    np.testing.assert_allclose(res_mp_ggse.policy, exp_mp_blend, atol=1.0e-15)

    # 5) Missing q_opps_worlds fails closed in pure helper; missing leaf_util4 fails closed in engine.
    _assert_raises(
        ValueError,
        "leaf_util4",
        select_v8_final_action_with_anti_gridlock,
        lp_km,
        q_km,
        w_unif4,
        0.025,
        mp_pikl_tau=0.05,
        mp_pikl_leak_weight=0.25,
    )
    _assert_raises(
        ValueError,
        "leaf_util4",
        select_v8_final_action_with_anti_gridlock,
        lp_mg,
        q_mg,
        w_unif4,
        0.025,
        margin_gate_tau_m=0.10,
    )

    class _MockExt4:
        def get_hero_state_bytes_and_actions(
            self, cohort: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            del cohort
            n = int(slots.size)
            aids = np.tile(np.arange(32, dtype=np.int32)[None, :], (n, 1))
            return [f"R{i:03d}".encode() for i in range(n)], aids

    class _MockMext4:
        def sample_conserved_worlds_b1_b2_batch(
            self, sp: Any, sb_list: list[bytes], *args: Any, K: int, **kw: Any
        ) -> dict[str, Any]:
            del sp, args, kw
            g = len(sb_list)
            return {
                "worlds_4x37": np.zeros((g, K, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    class _MockPool4:
        def __init__(
            self,
            *,
            expose_u4: bool,
            eager_slot0: bool = False,
            all_challengers_leaky: bool = False,
            equal_tie: bool = False,
            emit_root_seat: bool = False,
            pad_u4_rows: int = 0,
        ) -> None:
            self.expose_u4 = expose_u4
            self.all_challengers_leaky = all_challengers_leaky
            self.equal_tie = equal_tie
            self.emit_root_seat = emit_root_seat
            self.pad_u4_rows = int(pad_u4_rows)
            base0: dict[str, Any] = {}
            if eager_slot0:
                base0 = {"leaf_util": np.zeros((16,), dtype=np.float32)}
                if expose_u4:
                    base0["leaf_util4"] = np.zeros((16, 4), dtype=np.float32)
            self.slots: list[dict[str, Any]] = [base0, {}]
            self.stage_cands_seen: list[list[int]] = []

        def load_stage2_wave_ragged(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            del kw
            k_st = int(w_arr.shape[1])
            n_lanes = int(pair_cand_act_id.size) * k_st
            self.stage_cands_seen.append([int(x) for x in pair_cand_act_id.tolist()])
            act_ids = np.repeat(pair_cand_act_id, k_st)
            u4 = np.zeros((n_lanes, 4), dtype=np.float32)
            if not self.equal_tie:
                # Candidate 0 (incumbent): hero=0.0, opps=[0,0,0]
                # Candidate 1 (kingmaking): hero=+2.0, opps=[+3.0, -2.5, -2.5]
                # Candidate 2 (clean winner unless all_challengers_leaky): hero=+1.8
                # Candidate 3 (moderate leaky): hero=+1.9, opps=[+2.0, -1.95, -1.95]
                u4[act_ids == 1] = np.array([2.0, 3.0, -2.5, -2.5], dtype=np.float32)
                if self.all_challengers_leaky:
                    u4[act_ids == 2] = np.array([1.8, 1.5, -1.65, -1.65], dtype=np.float32)
                else:
                    u4[act_ids == 2] = np.array([1.8, 0.0, -0.9, -0.9], dtype=np.float32)
                u4[act_ids == 3] = np.array([1.9, 2.0, -1.95, -1.95], dtype=np.float32)
            slot_d: dict[str, Any] = {
                "active": np.zeros((n_lanes,), dtype=np.uint8),
                "latched": np.ones((n_lanes,), dtype=np.uint8),
                "leaf_util": u4[:, 0].copy(),
            }
            if self.emit_root_seat:
                r_seats = np.array(
                    [int(sb_w[int(rl)].decode().split("R")[1]) & 3 for rl in pair_root_local],
                    dtype=np.int32,
                )
                slot_d["root_seat"] = np.repeat(r_seats, k_st)
            if self.expose_u4:
                if self.pad_u4_rows > n_lanes:
                    u4_buf = np.full((self.pad_u4_rows, 4), np.nan, dtype=np.float32)
                    u4_buf[:n_lanes, 1:4] = u4[:, 1:4]
                    slot_d["leaf_util4"] = u4_buf
                else:
                    slot_d["leaf_util4"] = u4
            self.slots[sid] = slot_d
            return 0  # Immediately latched -> exercises _finish directly.

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    def _make_engine(
        cfg_in: V8SearchConfig, sp_in: Any, *, equal_logits: bool = False
    ) -> V8SearchEngine:
        row_lg = (
            np.array([[1.0, 1.0, 1.0, 1.0] + [-9.0] * 28], dtype=np.float32)
            if equal_logits
            else np.array([[1.10, 1.05, 1.02, 1.00] + [-9.0] * 28], dtype=np.float32)
        )
        return V8SearchEngine(
            cfg=cfg_in,
            mext=_MockMext4(),
            eval_pool=_MockExt4(),
            sp=sp_in,
            root_actor_fn=lambda t, *_a: {
                "action_logits": np.tile(row_lg, (int(t.shape[0]), 1)),
                "b1_probs": np.full((int(t.shape[0]), 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((int(t.shape[0]), 3, 34), 0.1, dtype=np.float32),
            },
            portfolio_infer_params=("p0",),
            portfolio_rollout_jits=({256: lambda *_a: np.zeros((256,), dtype=np.int32)},),
            pub_splits={256: (256, 512)},
            rollout_buckets=(256,),
            wave_cap=256,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=0.0,
            is_cpu=True,
        )

    def _make_prep(step_v: int, seat_v: int) -> dict[str, Any]:
        tok = np.zeros((1, 39, 128), dtype=np.uint16)
        # Set init_wind one-hot at row 34, col 8 + seat_v to bf16 1.0 (0x3F80).
        tok[0, TOK_HERO_SEAT_ROW, 8 + (seat_v & 3)] = np.uint16(0x3F80)
        desc = np.zeros((1, 32, 16), dtype=np.int8)
        for ci in range(4):
            desc[0, ci, DESC_COL_KIND] = KIND_DISCARD
            desc[0, ci, DESC_COL_PRIMARY_FACE] = ci
        return {
            "n_hero": 1,
            "hero_tok_pad128_u16": tok,
            "hero_events_u32": np.zeros((1, 72), dtype=np.uint32),
            "hero_event_lens": np.array([step_v], dtype=np.int32),
            "hero_desc_bk": desc,
            "hero_legal_counts": np.array([4], dtype=np.int32),
        }

    # 5a) Pre-populated pool missing leaf_util4 fails fast in V8SearchEngine.__post_init__.
    cfg_leak_need = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=32,
        shortlist_m=4,
        seq_halving=True,
        mp_pikl_tau=0.05,
        mp_pikl_leak_weight=0.50,
    )
    cfg_leak_need.validate()
    _assert_raises(
        RuntimeError,
        "leaf_util4",
        _make_engine,
        cfg_leak_need,
        _MockPool4(expose_u4=False, eager_slot0=True),
    )

    # 5b) Lazy pool missing leaf_util4 fails closed at runtime in _finish.
    eng_lazy_miss = _make_engine(cfg_leak_need, _MockPool4(expose_u4=False, eager_slot0=False))
    _assert_raises(
        RuntimeError, "leaf_util4", eng_lazy_miss.select_cohort_actions, 0, _make_prep(7, 1)
    )

    # 5c) Pure stochastic piKL (mp_pikl_leak_weight=0) runs cleanly WITHOUT leaf_util4!
    cfg_pure_pikl = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=32,
        shortlist_m=4,
        mp_pikl_tau=0.05,
        mp_pikl_leak_weight=0.0,
    )
    cfg_pure_pikl.validate()
    eng_pure = _make_engine(cfg_pure_pikl, _MockPool4(expose_u4=False, eager_slot0=True))
    act_pure = eng_pure.select_cohort_actions(0, _make_prep(7, 1))
    assert act_pure.tolist() == [1]  # Without leakage penalty, +2.0 hero wins.
    assert eng_pure.telemetry.to_dict()["mp_pikl_roots"] == 1

    # 5d) Defect #3 regression (MAJOR): seq_halving Stage-1 pruning uses q_opps_acc so clean
    #     winner `2` (+1.8, leak 0.0) survives ahead of leaky `1` (+2.0, leak 3.0) & `3` (+1.9,
    #     leak 2.0) under BOTH mp_pikl_leak_weight=0.25 AND margin_gate_tau_m=0.10!
    sp_sh_mp = _MockPool4(expose_u4=True, eager_slot0=True, pad_u4_rows=6144)
    cfg_sh_mp = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=32,
        shortlist_m=4,
        seq_halving=True,
        mp_pikl_tau=0.05,
        mp_pikl_leak_weight=0.25,
    )
    cfg_sh_mp.validate()
    eng_sh_mp = _make_engine(cfg_sh_mp, sp_sh_mp)
    act_sh_mp = eng_sh_mp.select_cohort_actions(0, _make_prep(9, 2))
    assert sp_sh_mp.stage_cands_seen == [[0, 1, 2, 3], [0, 2]]
    assert act_sh_mp.tolist() == [2]
    assert eng_sh_mp.telemetry.to_dict()["mp_pikl_stoch_flips"] == 0

    sp_sh_mg = _MockPool4(expose_u4=True, eager_slot0=True)
    cfg_mg_pin = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=32,
        shortlist_m=4,
        seq_halving=True,
        margin_gate_tau_m=0.10,
        ggse_eps=0.0,
    )
    cfg_mg_pin.validate()
    eng_sh_mg = _make_engine(cfg_mg_pin, sp_sh_mg)
    act_sh_mg = eng_sh_mg.select_cohort_actions(0, _make_prep(9, 2))
    assert sp_sh_mg.stage_cands_seen == [[0, 1, 2, 3], [0, 2]]
    assert act_sh_mg.tolist() == [2]
    td_sh_mg = eng_sh_mg.telemetry.to_dict()
    assert td_sh_mg["margin_gate_roots"] == 1 and td_sh_mg["margin_gate_blocks"] == 0
    assert td_sh_mg["margin_gate_stoch_flips"] == 0

    # When ALL challengers are leaky, Stage-1 pinning retains [0, 1] and Margin Gate blocks 1 -> 0
    # with margin_gate_blocks == 1 and margin_gate_stoch_flips == 0 (Defect #4).
    sp_pin_blk = _MockPool4(expose_u4=True, eager_slot0=True, all_challengers_leaky=True)
    eng_pin_blk = _make_engine(cfg_mg_pin, sp_pin_blk)
    act_pin_blk = eng_pin_blk.select_cohort_actions(0, _make_prep(9, 2))
    assert sp_pin_blk.stage_cands_seen == [[0, 1, 2, 3], [0, 1]]
    assert act_pin_blk.tolist() == [0]
    td_pin = eng_pin_blk.telemetry.to_dict()
    assert td_pin["margin_gate_roots"] == 1 and td_pin["margin_gate_blocks"] == 1
    assert td_pin["margin_gate_stoch_flips"] == 0
    assert math.isclose(td_pin["margin_gate_block_rate"], 1.0, abs_tol=1.0e-12)

    # Cross-stage S4W + E1 seq_halving (_on_wave_done path) also preserves clean winner `2`!
    tok_mix = np.zeros((2, 39, 128), dtype=np.uint16)
    tok_mix[0, TOK_HERO_SEAT_ROW, 8 + 0] = np.uint16(0x3F80)
    tok_mix[1, TOK_HERO_SEAT_ROW, 8 + 1] = np.uint16(0x3F80)
    tok_mix[1, TOK_MATCH_ROW, TOK_MATCH_COL_IS_SOUTH4_PLUS] = np.uint16(0x3F80)
    desc_mix = np.zeros((2, 32, 16), dtype=np.int8)
    for ci in range(4):
        desc_mix[:, ci, DESC_COL_KIND] = KIND_DISCARD
        desc_mix[:, ci, DESC_COL_PRIMARY_FACE] = ci
    prep_mix = {
        "n_hero": 2,
        "hero_tok_pad128_u16": tok_mix,
        "hero_events_u32": np.zeros((2, 72), dtype=np.uint32),
        "hero_event_lens": np.array([9, 10], dtype=np.int32),
        "hero_desc_bk": desc_mix,
        "hero_legal_counts": np.array([4, 4], dtype=np.int32),
    }
    sp_mix_sh = _MockPool4(expose_u4=True, eager_slot0=True, emit_root_seat=True)
    eng_mix_sh = _make_engine(cfg_sh_mp, sp_mix_sh)
    act_mix_sh = eng_mix_sh.select_cohort_actions(0, prep_mix)
    assert act_mix_sh.tolist() == [2, 2]
    assert sp_mix_sh.stage_cands_seen == [[0, 1, 2, 3], [0, 1, 2, 3], [0, 2], [0, 2]]

    # 5e) Cohort-merge bit-exact parity + distinct per-seat tie-breaking end-to-end (Defect #5)!
    cfg_flat_leak = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=8,
        shortlist_m=4,
        mp_pikl_tau=0.05,
        mp_pikl_leak_weight=0.50,
    )
    p_c0, p_c1 = _make_prep(11, 0), _make_prep(15, 2)
    eng_sep = _make_engine(cfg_flat_leak, _MockPool4(expose_u4=True, eager_slot0=True))
    a_sep0 = eng_sep.select_cohort_actions(0, p_c0)
    a_sep1 = eng_sep.select_cohort_actions(1, p_c1)
    eng_mrg = _make_engine(cfg_flat_leak, _MockPool4(expose_u4=True, eager_slot0=True))
    a_mrg0, a_mrg1 = eng_mrg.select_merged_cohort_actions([(0, p_c0), (1, p_c1)])
    assert a_sep0.tolist() == [2] and a_sep1.tolist() == [2]
    np.testing.assert_array_equal(a_mrg0, a_sep0)
    np.testing.assert_array_equal(a_mrg1, a_sep1)
    assert eng_mrg.telemetry.to_dict()["mp_pikl_roots"] == 2

    # End-to-end tie-breaking across seats 0, 1, 2 via token init_wind fallback + merge parity.
    cfg_tie_e2e = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=8,
        shortlist_m=4,
        mp_pikl_tau=0.05,
        mp_pikl_leak_weight=0.0,
    )
    e2e_seat_traces: list[tuple[int, ...]] = []
    for seat_i in (0, 1, 2):
        eng_t = _make_engine(
            cfg_tie_e2e, _MockPool4(expose_u4=False, equal_tie=True), equal_logits=True
        )
        e2e_seat_traces.append(
            tuple(
                int(eng_t.select_cohort_actions(0, _make_prep(step_i, seat_i))[0])
                for step_i in range(16)
            )
        )
    assert len(set(e2e_seat_traces)) == 3
    # Verify merged cohort matches single cohort bit-identically on stochastic tie draws too!
    eng_ts = _make_engine(
        cfg_tie_e2e, _MockPool4(expose_u4=False, equal_tie=True), equal_logits=True
    )
    t_s0 = eng_ts.select_cohort_actions(0, _make_prep(5, 0))
    t_s1 = eng_ts.select_cohort_actions(1, _make_prep(5, 2))
    eng_tm = _make_engine(
        cfg_tie_e2e, _MockPool4(expose_u4=False, equal_tie=True), equal_logits=True
    )
    t_m0, t_m1 = eng_tm.select_merged_cohort_actions([(0, _make_prep(5, 0)), (1, _make_prep(5, 2))])
    np.testing.assert_array_equal(t_m0, t_s0)
    np.testing.assert_array_equal(t_m1, t_s1)

    # 5f) adaptive_k with want_q_opps=True also pins incumbent 0 when pruning leaves >=2 challengers.
    sp_ak = _MockPool4(expose_u4=True, eager_slot0=True)
    cfg_ak_mg = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=8,
        shortlist_m=4,
        adaptive_k=True,
        adaptive_k_min=4,
        margin_gate_tau_m=0.10,
        ggse_eps=0.0,
    )
    cfg_ak_mg.validate()
    eng_ak_mg = _make_engine(cfg_ak_mg, sp_ak)
    with patch(
        "hydra3_v8.search_v8_tpu.asympcs_prune_survivors",
        return_value=np.array([1, 3], dtype=np.int32),
    ):
        act_ak_mg = eng_ak_mg.select_cohort_actions(0, _make_prep(13, 1))
    assert sp_ak.stage_cands_seen == [[0, 1, 2, 3], [0, 1, 3]]
    assert act_ak_mg.tolist() == [0]

    # 6) Mutual exclusion, invalid ranges, and CLI flag parsing round-trip.
    ap = build_arg_parser()
    ns_mp = ap.parse_args(
        [
            "--cand-ckpt",
            "a.st",
            "--opp-ckpt",
            "b.st",
            "--mp-pikl-tau",
            "0.05",
            "--mp-pikl-leak-weight",
            "0.25",
            "--ggse-eps",
            "0.02",
        ]
    )
    cfg_mp = V8SearchConfig(**vars(ns_mp))
    cfg_mp.validate()
    assert math.isclose(cfg_mp.mp_pikl_tau, 0.05)
    assert math.isclose(cfg_mp.mp_pikl_leak_weight, 0.25)
    assert math.isclose(cfg_mp.margin_gate_tau_m, -1.0)
    assert math.isclose(cfg_mp.ggse_eps, 0.02)

    ns_mg = ap.parse_args(
        [
            "--cand-ckpt",
            "a.st",
            "--opp-ckpt",
            "b.st",
            "--margin-gate-tau-m",
            "0.05",
            "--ggse-eps",
            "0.01",
        ]
    )
    cfg_mg_cli = V8SearchConfig(**vars(ns_mg))
    cfg_mg_cli.validate()
    assert math.isclose(cfg_mg_cli.margin_gate_tau_m, 0.05)
    assert math.isclose(cfg_mg_cli.ggse_eps, 0.01)

    ns_neg = ap.parse_args(
        ["--cand-ckpt", "a.st", "--opp-ckpt", "b.st", "--margin-gate-tau-m", "-1.0"]
    )
    cfg_neg = V8SearchConfig(**vars(ns_neg))
    cfg_neg.validate()
    assert math.isclose(cfg_neg.margin_gate_tau_m, -1.0)

    _assert_raises(
        ValueError,
        "mutually exclusive",
        V8SearchConfig(
            cand_ckpt="a.st", opp_ckpt="b.st", mp_pikl_tau=0.05, margin_gate_tau_m=0.0
        ).validate,
    )
    _assert_raises(
        ValueError,
        "--mp-pikl-tau > 0",
        V8SearchConfig(
            cand_ckpt="a.st", opp_ckpt="b.st", mp_pikl_tau=0.0, mp_pikl_leak_weight=0.25
        ).validate,
    )
    for bad_tau in (-0.01, float("nan"), float("inf")):
        _assert_raises(
            ValueError,
            "--mp-pikl-tau",
            V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", mp_pikl_tau=bad_tau).validate,
        )
    for bad_lw in (-0.01, float("nan"), float("inf")):
        _assert_raises(
            ValueError,
            "--mp-pikl-leak-weight",
            V8SearchConfig(
                cand_ckpt="a.st", opp_ckpt="b.st", mp_pikl_tau=0.05, mp_pikl_leak_weight=bad_lw
            ).validate,
        )
    for bad_mg in (float("nan"), float("inf"), -float("inf")):
        _assert_raises(
            ValueError,
            "--margin-gate-tau-m",
            V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", margin_gate_tau_m=bad_mg).validate,
        )
    for bad_eps in (-0.01, 1.01, float("nan"), float("inf")):
        _assert_raises(
            ValueError,
            "--ggse-eps",
            V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", ggse_eps=bad_eps).validate,
        )


def test_wave141b_fused_p3_single_jit_and_const_args_parity() -> None:
    """Verify Wave-141B closure-bound const_args, P=3 single-JIT super-wave, and fast step parity."""
    import os

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    ensure_tpu_import_path()
    import jax
    import jax.numpy as jnp
    from hydra3_tpu.config import CAND_FEAT_COLS_V73, TOK_EXT_COLS_V73, V72ModelConfig
    from hydra3_tpu.eval_tpu import pack_eval_infer_params
    from hydra3_tpu.safetensors_io import init_model_params

    # 1) Verify raised tail coalescing thresholds and env-var toggle for fuse_portfolio_waves.
    assert (_TAIL_COALESCE_MAX_ACT, _TAIL_COALESCE_MAX_PUB, _TAIL_COALESCE_MAX_SUM) == (
        256,
        256,
        1024,
    )
    with patch.dict(os.environ, {"HYDRA3_V8_FUSE_PORTFOLIO_WAVES": "0"}):
        assert V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st").fuse_portfolio_waves is False
        assert (
            V8SearchConfig(
                cand_ckpt="a.st", opp_ckpt="b.st", fuse_portfolio_waves=True
            ).fuse_portfolio_waves
            is True
        )
    with patch.dict(os.environ, {"HYDRA3_V8_FUSE_PORTFOLIO_WAVES": "1"}):
        assert V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st").fuse_portfolio_waves is True

    class _SlicesMext:
        @staticmethod
        def flat_part_slices(
            b: int, b_min: int = 0, wire_version: int = 6
        ) -> dict[str, tuple[int, int]]:
            return _mock_soa_flat_part_slices(b, b_min, wire_version)

    def _make_flat_buf(rng_l: np.random.Generator, b_sz: int, wv: int) -> np.ndarray:
        bf16_dt = np.dtype(jnp.bfloat16)
        sl = _mock_soa_flat_part_slices(b_sz, 0, wv)
        tot_w = sl["total_words"][1]
        buf = np.zeros((tot_w,), dtype=np.uint32)
        s_mt = sl["maj_tok_u16"][0]
        tok_f = rng_l.normal(0.0, 0.5, size=(b_sz, 39, 128)).astype(bf16_dt)
        buf[s_mt : s_mt + (b_sz * 39 * 128) // 2] = tok_f.reshape(-1).view(np.uint32)
        if wv in (7, 8):
            s_ext = sl["maj_tok_ext_u16"][0]
            ext_f = rng_l.normal(0.0, 0.5, size=(b_sz, 39, TOK_EXT_COLS_V73)).astype(bf16_dt)
            buf[s_ext : s_ext + (b_sz * 39 * TOK_EXT_COLS_V73) // 2] = ext_f.reshape(-1).view(
                np.uint32
            )
        if wv == 7:
            s_cf = sl["maj_cand_feat_u16"][0]
            cf_f = rng_l.normal(0.0, 0.5, size=(b_sz, 32, CAND_FEAT_COLS_V73)).astype(bf16_dt)
            buf[s_cf : s_cf + (b_sz * 32 * CAND_FEAT_COLS_V73) // 2] = cf_f.reshape(-1).view(
                np.uint32
            )
        max_ev = 96 if wv == 7 else 72
        s_ev = sl["maj_ev_u32"][0]
        buf[s_ev : s_ev + b_sz * max_ev] = rng_l.integers(
            0, 64, size=(b_sz * max_ev,), dtype=np.uint32
        )
        s_db = sl["maj_desc_bk_i8"][0]
        db_i8 = rng_l.integers(0, 34, size=(b_sz, 32, 16), dtype=np.int8)
        buf[s_db : s_db + b_sz * 128] = db_i8.reshape(-1).view(np.uint32)
        s_meta = sl["meta_i32"][0]
        buf[s_meta : s_meta + b_sz] = rng_l.integers(1, 8, size=(b_sz,), dtype=np.uint32)
        buf[s_meta + b_sz : s_meta + 2 * b_sz] = rng_l.integers(
            2, 12, size=(b_sz,), dtype=np.uint32
        )
        return buf

    # 2) Real JAX bit-exact parity: closure-bound const_args JIT + P=3 single-JIT super-wave
    #    (homogeneous AND heterogeneous v8/v6 portfolio) invoked directly with raw np.ndarray!
    rng = np.random.default_rng(1410141)
    b_sz = 4
    dev = jax.devices()[0]
    sh = jax.sharding.SingleDeviceSharding(dev)

    for wv in (6, 7, 8):
        cfg_m = V72ModelConfig(
            width=256,
            depth=2,
            heads=4,
            ff_dim=512,
            wire_version=wv,
            enable_cand_direct=(wv == 7),
        )
        params = jax.device_put(init_model_params(cfg_m, seed=141 + wv), sh)
        inf_p = pack_eval_infer_params(params, cfg_m, None)
        leg_jits, splits_leg = build_rollout_bucket_jits(_SlicesMext(), cfg_m, {}, (b_sz,), wv)
        bnd_jits, splits_bnd = build_bound_rollout_bucket_jits(
            _SlicesMext(), cfg_m, {}, inf_p, (b_sz,), wv
        )
        assert splits_bnd == splits_leg
        flat_np = _make_flat_buf(rng, b_sz, wv)
        act_leg = np.asarray(leg_jits[b_sz](inf_p, jnp.asarray(flat_np)), dtype=np.int32)
        # Direct raw np.ndarray into closure-bound const_args JIT (no jax.device_put wrapper!).
        if _simplified_const_hoisting_enabled():
            act_bnd = np.asarray(bnd_jits[b_sz](flat_np), dtype=np.int32)
            np.testing.assert_array_equal(act_bnd, act_leg)
            # Verify simplified-constants hoisting keeps weights in const_args (0 HLO literal bloat).
            bnd_lower = bnd_jits[b_sz].lower(flat_np)
            const_args_bnd = getattr(getattr(bnd_lower, "_lowering", None), "const_args", None)
            assert const_args_bnd is not None and len(const_args_bnd) > 0, (
                f"wv={wv}: expected hoisted const_args > 0"
            )
            assert len(bnd_lower.as_text()) < 500_000, "unexpected HLO literal bloat in bound JIT"
        else:
            assert bnd_jits == {}

    # Verify fallback when _simplified_const_hoisting_enabled() is False: ZERO HLO literal bloat!
    cfg_fb = V72ModelConfig(width=256, depth=2, heads=4, ff_dim=512, wire_version=8)
    p_fb = tuple(
        pack_eval_infer_params(
            jax.device_put(init_model_params(cfg_fb, seed=500 + idx), sh), cfg_fb, None
        )
        for idx in range(3)
    )
    flat_fb = tuple(_make_flat_buf(rng, b_sz, 8) for _ in range(3))
    with patch("hydra3_v8._runtime._simplified_const_hoisting_enabled", return_value=False):
        bnd_off, _ = build_bound_rollout_bucket_jits(_SlicesMext(), cfg_fb, {}, p_fb[0], (b_sz,), 8)
        assert bnd_off == {}, "bound JITs must be skipped when const hoisting is off"
        fused_off = build_fused_portfolio_rollout_jits(
            _SlicesMext(), (cfg_fb, cfg_fb, cfg_fb), ({}, {}, {}), p_fb, (b_sz,), 8
        )
        hlo_off = fused_off[b_sz].lower(*flat_fb).as_text()
        # Explicit-param fused JIT passes weights as runtime %arg params (no multi-MB hex literals!).
        assert len(hlo_off) < 1_000_000, f"HLO literal bloat when hoisting off: {len(hlo_off)} B"
        out_off = np.asarray(fused_off[b_sz](*flat_fb), dtype=np.int32)
        assert out_off.shape == (3, b_sz)
        sep_fb = build_rollout_bucket_jits(_SlicesMext(), cfg_fb, {}, (b_sz,), 8)[0][b_sz]
        for m_i in range(3):
            np.testing.assert_array_equal(
                out_off[m_i], np.asarray(sep_fb(p_fb[m_i], flat_fb[m_i]), dtype=np.int32)
            )

    # Homogeneous P=3 and heterogeneous (v8, v6, v8) P=3 single-JIT super-wave parity.
    cfg_v8 = V72ModelConfig(width=256, depth=2, heads=4, ff_dim=512, wire_version=8)
    cfg_v6 = V72ModelConfig(width=256, depth=2, heads=4, ff_dim=512, wire_version=6)
    for label, p_cfgs in (
        ("homo_v8", (cfg_v8, cfg_v8, cfg_v8)),
        ("hetero_v8_v6_v8", (cfg_v8, cfg_v6, cfg_v8)),
    ):
        p_infs = tuple(
            pack_eval_infer_params(
                jax.device_put(init_model_params(c, seed=241 + idx), sh), c, None
            )
            for idx, c in enumerate(p_cfgs)
        )
        p_ops = ({}, {}, {})
        sep_jits = [
            build_rollout_bucket_jits(_SlicesMext(), c, {}, (b_sz,), 8)[0][b_sz] for c in p_cfgs
        ]
        fused_jits = build_fused_portfolio_rollout_jits(
            _SlicesMext(), p_cfgs, p_ops, p_infs, (b_sz,), 8
        )
        flats_3 = tuple(_make_flat_buf(rng, b_sz, 8) for _ in range(3))
        out_fused = np.asarray(fused_jits[b_sz](*flats_3), dtype=np.int32)
        assert out_fused.shape == (3, b_sz), f"{label}: unexpected shape {out_fused.shape}"
        if _simplified_const_hoisting_enabled():
            fused_lower = fused_jits[b_sz].lower(*flats_3)
            const_args_f = getattr(getattr(fused_lower, "_lowering", None), "const_args", None)
            assert const_args_f is not None and len(const_args_f) > 0, (
                f"{label}: expected hoisted fused const_args > 0"
            )
            assert len(fused_lower.as_text()) < 1_000_000, (
                f"{label}: unexpected HLO literal bloat in fused JIT"
            )
        for m_i in range(3):
            out_sep = np.asarray(sep_jits[m_i](p_infs[m_i], flats_3[m_i]), dtype=np.int32)
            np.testing.assert_array_equal(
                out_fused[m_i], out_sep, err_msg=f"{label} model {m_i} diverged"
            )

    # Verify warmup_v8_tpu_buckets warms bound + fused JITs with raw np.ndarray on single-device
    # and skips redundant unbound jits_by_cfg compiles.
    wu_bound_types: list[tuple[int, type[Any]]] = []
    wu_fused_types: list[tuple[int, tuple[type[Any], ...]]] = []
    wu_unbound_hits = [0]

    def _mk_wu_bnd(m_i: int) -> dict[int, Any]:
        return {
            4: lambda arr: (
                wu_bound_types.append((m_i, type(arr))),
                jnp.zeros((4,), dtype=jnp.int32),
            )[1]
        }

    warmup_v8_tpu_buckets(
        root_jit=lambda *_a: jnp.zeros((1,), dtype=jnp.float32),
        hero_fwd_p={},
        hero_buckets=(2,),
        wire_v=8,
        jits_by_cfg={
            cfg_v8: {
                4: lambda *_a: (
                    wu_unbound_hits.__setitem__(0, wu_unbound_hits[0] + 1),
                    jnp.zeros((4,)),
                )[1]
            }
        },
        portfolio_cfgs=(cfg_v8, cfg_v8, cfg_v8),
        portfolio_infs=({}, {}, {}),
        rollout_buckets=(4,),
        pub_splits={4: (8, 16)},
        infonce_jit=None,
        infonce_params=None,
        infonce_use_physics=False,
        hero_width=256,
        k_prop=8,
        sh=sh,
        portfolio_bound_jits=(_mk_wu_bnd(0), _mk_wu_bnd(1), _mk_wu_bnd(2)),
        fused_portfolio_jits={
            4: lambda *arrs: (
                wu_fused_types.append((len(arrs), tuple(type(a) for a in arrs))),
                jnp.zeros((3, 4), dtype=jnp.int32),
            )[1]
        },
    )
    assert wu_unbound_hits[0] == 0
    assert wu_bound_types == [(0, np.ndarray), (1, np.ndarray), (2, np.ndarray)]
    assert wu_fused_types == [(3, (np.ndarray, np.ndarray, np.ndarray))]

    # 3) End-to-end V8SearchEngine parity: fused P=3 single-JIT + const_args bound JITs vs
    #    separate P=3 across compact_mode=True (bucket drops, staggered b0!=b1!=b2, early slice
    #    finish) + Wave-141C step_wave_and_pack_pub_fast zero-alloc path, for BOTH seq_halving!
    buckets = (24, 48, 96, 128, 256, 512)
    wv_e2e = 8
    layouts = {b: resolve_flat_pub_layout(_SlicesMext(), b, wv_e2e) for b in buckets}
    pub_splits = {b: (layouts[b].s_ev, layouts[b].tot_w) for b in buckets if layouts[b] is not None}

    class _ExtPool:
        def get_hero_state_bytes_and_actions(
            self, _c: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            n = int(slots.size)
            return [f"FP3_{i:03d}".encode() for i in range(n)], np.tile(
                np.arange(32, dtype=np.int32)[None, :], (n, 1)
            )

    class _Mext(_SlicesMext):
        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb_list: list[bytes], *_a: Any, K: int, **_kw: Any
        ) -> dict[str, Any]:
            g = len(sb_list)
            worlds = np.zeros((g, K, 4, 37), dtype=np.uint8)
            for r in range(g):
                for k in range(K):
                    worlds[r, k, 0, 0] = (r * 31 + k * 13 + 7) % 251
            return {
                "worlds_4x37": worlds,
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    class _CompactP3Pool:
        """C++-faithful 6-slot compact-mode pool with separate flat_pub vs bucket_pub_cache."""

        def __init__(self, *, expose_fast: bool) -> None:
            self.num_slots = 6
            self.slots: list[dict[str, Any]] = [{} for _ in range(6)]
            self._flat_pub: list[dict[int, np.ndarray]] = [{} for _ in range(6)]
            self._bucket_cache: list[dict[int, np.ndarray]] = [{} for _ in range(6)]
            self._cfg_buckets: tuple[int, ...] = ()
            self._expose_fast = expose_fast
            self.fast_calls = 0

        def _get_buf(self, sid: int, b: int, *, compact: bool) -> np.ndarray:
            lay = layouts[b]
            assert lay is not None
            store = self._bucket_cache[sid] if compact else self._flat_pub[sid]
            buf = store.get(b)
            if buf is None:
                buf = np.zeros((lay.tot_w,), dtype=np.uint32)
                store[b] = buf
            return buf

        def _write_rows(self, sid: int, st: dict[str, Any], b: int, *, compact: bool) -> np.ndarray:
            lay = layouts[b]
            assert lay is not None
            buf = self._get_buf(sid, b, compact=compact)
            buf.fill(0)
            orig_ids = st["orig_map"][: int(st["n_comp"])]
            n = int(orig_ids.size)
            for i in range(n):
                o = int(orig_ids[i])
                sig = (
                    int(st["lane_kw"][o]) * 29
                    + int(st["lane_root"][o]) * 13
                    + int(st["lane_cand"][o]) * 5
                    + int(st["ply"]) * 7
                    + 1
                )
                buf[lay.s_tok + i * 2496] = np.uint32(sig & 0xFFFF)
                if lay.s_ext >= 0:
                    buf[lay.s_ext + i * 312] = np.uint32((sig * 3) & 0xFFFF)
                buf[lay.s_ev + i * lay.w_ev] = np.uint32(sig)
                buf[lay.s_db + i * 128] = np.uint32((sig ^ 0xA5A5) & 0xFFFFFFFF)
                buf[lay.s_meta + i] = np.uint32((sig % 17) + 1)
                buf[lay.s_meta + b + i] = np.uint32((sig % 5) + 2)
            if n < b:
                buf[lay.s_meta + b + n : lay.s_meta + 2 * b] = np.uint32(1)
            st["cur_buf"] = buf
            return buf

        def load_stage2_wave_ragged(
            self,
            sid: int,
            _sb: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            src_kw = np.asarray(kw["src_kw"], dtype=np.int32)
            copy_idx = np.asarray(kw["copy_idx"], dtype=np.int32)
            k_w = int(w_arr.shape[1])
            n_p = int(pair_cand_act_id.size)
            n_l = n_p * k_w
            lane_sig = np.empty((n_l,), dtype=np.int32)
            lane_kw = np.empty((n_l,), dtype=np.int32)
            lane_root = np.empty((n_l,), dtype=np.int32)
            lane_cand = np.empty((n_l,), dtype=np.int32)
            for p_i in range(n_p):
                rl = int(pair_root_local[p_i])
                sl = slice(p_i * k_w, (p_i + 1) * k_w)
                lane_sig[sl] = w_arr[rl, :, 0, 0].astype(np.int32)
                lane_kw[sl] = src_kw[rl]
                lane_root[sl] = (copy_idx[rl] >> 18) & 0xFFF
                lane_cand[sl] = int(pair_cand_act_id[p_i])
            # Deliberately stagger latch depths across models (m=0 finishes earliest, m=2 latest)
            # to exercise bucket drops, b0 != b1 != b2 lifting, and early slice termination!
            m_tag = int(lane_kw[0] % 3) if n_l > 0 else 0
            r_mod = (lane_kw * 5 + lane_root * 3 + lane_cand) % 10
            latch_at = np.where(
                r_mod < 4,
                1 + m_tag,
                np.where(r_mod < 7, 3 + m_tag, np.where(r_mod < 9, 5 + m_tag, 12)),
            ).astype(np.int32)
            init_b = int(kw["active_bucket"])
            st: dict[str, Any] = {
                "active": np.ones((n_l,), dtype=np.uint8),
                "latched": np.zeros((n_l,), dtype=np.uint8),
                "leaf_util": np.zeros((n_l,), dtype=np.float32),
                "acc": np.zeros((n_l,), dtype=np.float64),
                "lane_sig": lane_sig,
                "lane_kw": lane_kw,
                "lane_root": lane_root,
                "lane_cand": lane_cand,
                "latch_at": latch_at,
                "cur_bucket": init_b,
                "compact_mode": False,
                "orig_map": np.arange(n_l, dtype=np.int32),
                "n_comp": n_l,
                "ply": 0,
                "cur_buf": None,
            }
            self.slots[sid] = st
            self._write_rows(sid, st, init_b, compact=False)
            return n_l

        def pack_slot_flat_pub_u32(self, sid: int, bucket: int) -> np.ndarray:
            st = self.slots[sid]
            assert int(bucket) == int(st["cur_bucket"])
            return st["cur_buf"]

        def _step_core(
            self, sid: int, acts: np.ndarray, b_list: tuple[int, ...]
        ) -> tuple[int, int]:
            st = self.slots[sid]
            n_comp = int(st["n_comp"])
            assert int(acts.shape[0]) >= n_comp
            st["ply"] += 1
            ply = int(st["ply"])
            for pub_i in range(n_comp):
                o = int(st["orig_map"][pub_i])
                if st["active"][o] == 0:
                    continue
                c_bonus = (
                    0.42 if st["lane_cand"][o] == 2 else (0.19 if st["lane_cand"][o] == 1 else 0.0)
                )
                st["acc"][o] += (
                    c_bonus + 0.001 * float(st["lane_sig"][o]) + 0.01 * float(acts[pub_i])
                )
                if int(st["latch_at"][o]) <= ply:
                    st["active"][o] = 0
                    st["latched"][o] = 1
                    st["leaf_util"][o] = np.float32(st["acc"][o])
            n_act = int(np.sum(st["active"] > 0))
            if n_act <= 0:
                return (0, 0)
            b_s = pick_bucket(n_act, b_list)
            if b_s != int(st["cur_bucket"]):
                surv_orig = np.array(
                    [
                        int(st["orig_map"][i])
                        for i in range(int(st["n_comp"]))
                        if st["active"][int(st["orig_map"][i])] > 0
                    ],
                    dtype=np.int32,
                )
                st["orig_map"] = surv_orig
                st["n_comp"] = int(surv_orig.size)
                st["cur_bucket"] = b_s
                st["compact_mode"] = True
            self._write_rows(sid, st, b_s, compact=bool(st["compact_mode"]))
            return (n_act, b_s)

        def step_wave_and_pack_pub(
            self,
            sid: int,
            acts: np.ndarray,
            *,
            actions_are_cand_idx: bool = True,
            buckets: tuple[int, ...] = (),
            payoff: Any = None,
            auto_step_forced: bool = False,
        ) -> tuple[int, int, np.ndarray | None, np.ndarray | None]:
            del actions_are_cand_idx, payoff, auto_step_forced
            n_act, b_s = self._step_core(sid, acts, tuple(buckets))
            if n_act <= 0:
                return (0, 0, None, None)
            return (n_act, b_s, None, self.slots[sid]["cur_buf"])

        def eval_open_leaves_vgrp(self, sid: int, payoff: Any = None) -> int:
            del payoff
            st = self.slots[sid]
            op = st["active"] > 0
            st["leaf_util"][op] = st["acc"][op].astype(np.float32)
            return int(np.sum(op))

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    class _CompactP3FastPool(_CompactP3Pool):
        def configure_step_defaults(self, buckets_in: tuple[int, ...], payoff: Any = None) -> None:
            del payoff
            self._cfg_buckets = tuple(int(b) for b in buckets_in)

        def step_wave_and_pack_pub_fast(
            self,
            sid: int,
            acts: np.ndarray,
            *,
            compact_mode: bool = True,
            actions_are_cand_idx: bool = True,
            auto_step_forced: bool = True,
        ) -> tuple[int, int]:
            del compact_mode, actions_are_cand_idx, auto_step_forced
            assert self._cfg_buckets
            assert acts.dtype == np.int32 and acts.ndim == 1 and acts.flags.c_contiguous
            self.fast_calls += 1
            return self._step_core(sid, acts, self._cfg_buckets)

    def _eval_soa_slice(m_id: int, flat_u32: np.ndarray, b_i: int) -> np.ndarray:
        lay = layouts[b_i]
        assert lay is not None
        tok0 = flat_u32[lay.s_tok : lay.s_tok + b_i * 2496 : 2496].astype(np.int64)
        ext0 = (
            flat_u32[lay.s_ext : lay.s_ext + b_i * 312 : 312].astype(np.int64)
            if lay.s_ext >= 0
            else np.zeros((b_i,), dtype=np.int64)
        )
        ev0 = flat_u32[lay.s_ev : lay.s_ev + b_i * lay.w_ev : lay.w_ev].astype(np.int64)
        db0 = flat_u32[lay.s_db : lay.s_db + b_i * 128 : 128].astype(np.int64)
        el = flat_u32[lay.s_meta : lay.s_meta + b_i].astype(np.int64)
        lc = flat_u32[lay.s_meta + b_i : lay.s_meta + 2 * b_i].astype(np.int64)
        h = (tok0 * 3 + ext0 * 5 + ev0 * 7 + (db0 & 0xFF) + el * 11 + m_id * 17) % np.maximum(lc, 1)
        return h.astype(np.int32)

    bf1 = np.uint16(0x3F80)
    n_roots = 10
    tok_e2e = np.zeros((n_roots, 39, 128), dtype=np.uint16)
    # Mix E1 and S4W roots so 6-slot pool runs TWO P=3 super-waves concurrently (slots 0..2 + 3..5)!
    tok_e2e[[1, 4, 7], TOK_MATCH_ROW, TOK_MATCH_COL_IS_SOUTH4_PLUS] = bf1
    lg_e2e = np.full((n_roots, 32), -9.0, dtype=np.float32)
    lg_e2e[:, :4] = np.array([1.2, 1.0, 0.9, 0.7], dtype=np.float32)
    prep_e2e = {
        "n_hero": n_roots,
        "hero_tok_pad128_u16": tok_e2e,
        "hero_events_u32": np.zeros((n_roots, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((n_roots,), dtype=np.int32),
        "hero_desc_bk": np.zeros((n_roots, 32, 16), dtype=np.int8),
        "hero_legal_counts": np.full((n_roots,), 4, dtype=np.int32),
    }

    def _run_p3(
        *, seq_h: bool, fuse_p: bool, use_fast_pool: bool
    ) -> tuple[np.ndarray, list[np.ndarray], dict[str, Any], int, int, int, int]:
        launch_cnt = [0]
        captured_q: list[np.ndarray] = []

        def _mk_leg(m_id: int) -> dict[int, Any]:
            return {
                b: (
                    lambda _p, fl, _m=m_id, _b=b: (
                        launch_cnt.__setitem__(0, launch_cnt[0] + 1),
                        _eval_soa_slice(_m, fl, _b),
                    )[1]
                )
                for b in buckets
            }

        def _mk_bnd(m_id: int) -> dict[int, Any]:
            return {
                b: (
                    lambda fl, _m=m_id, _b=b: (
                        launch_cnt.__setitem__(0, launch_cnt[0] + 1),
                        _eval_soa_slice(_m, fl, _b),
                    )[1]
                )
                for b in buckets
            }

        fused_map: dict[int, Any] = {
            b: (
                lambda u0, u1, u2, _b=b: (
                    launch_cnt.__setitem__(0, launch_cnt[0] + 1),
                    np.stack(
                        [
                            _eval_soa_slice(0, u0, _b),
                            _eval_soa_slice(1, u1, _b),
                            _eval_soa_slice(2, u2, _b),
                        ],
                        axis=0,
                    ),
                )[1]
            )
            for b in buckets
        }

        cfg = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            rollout_ckpts="m0.st,m1.st,m2.st",
            wire_version=wv_e2e,
            k_worlds=32,
            shortlist_m=4,
            tau=0.025,
            margin_thr=2.0,
            max_rollout_ply=9,
            seq_halving=seq_h,
            fuse_portfolio_waves=fuse_p,
        )
        pool: Any = (
            _CompactP3FastPool(expose_fast=True)
            if use_fast_pool
            else _CompactP3Pool(expose_fast=False)
        )
        eng = V8SearchEngine(
            cfg=cfg,
            mext=_Mext(),
            eval_pool=_ExtPool(),
            sp=pool,
            root_actor_fn=lambda *_a: {
                "action_logits": lg_e2e,
                "b1_probs": np.full((n_roots, 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((n_roots, 3, 34), 0.1, dtype=np.float32),
            },
            portfolio_infer_params=("p0", "p1", "p2"),
            portfolio_rollout_jits=(_mk_leg(0), _mk_leg(1), _mk_leg(2)),
            portfolio_bound_jits=(_mk_bnd(0), _mk_bnd(1), _mk_bnd(2)) if fuse_p else (),
            fused_portfolio_jits=fused_map if fuse_p else {},
            pub_splits=pub_splits,
            rollout_buckets=buckets,
            wave_cap=512,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=sh if fuse_p else None,
            b2_logit_bias=0.0,
            is_cpu=not fuse_p,
        )
        if fuse_p:
            # Direct bound/fused path must NOT spawn ThreadPoolExecutor even when is_cpu=False!
            assert eng._h2d_exec is None
        orig_sched = eng._run_wave_scheduler

        def _spy_sched(*a: Any, **kw: Any) -> None:
            orig_sched(*a, **kw)
            q_arg = a[6] if len(a) > 6 else kw["q_acc"]
            captured_q.clear()
            captured_q.extend(arr.copy() for arr in q_arg)

        eng._run_wave_scheduler = _spy_sched  # type: ignore[method-assign]
        try:
            act = eng.select_cohort_actions(0, prep_e2e)
            return (
                act,
                captured_q,
                eng.telemetry.to_dict(),
                launch_cnt[0],
                eng._fused_portfolio_launches,
                eng._fused_portfolio_slots_saved,
                int(getattr(pool, "fast_calls", 0)),
            )
        finally:
            eng.close()

    for seq_h in (True, False):
        act_sep, q_sep, td_sep, l_sep, f_sep, _, _ = _run_p3(
            seq_h=seq_h, fuse_p=False, use_fast_pool=False
        )
        assert f_sep == 0
        for use_fast in (False, True):
            act_f, q_f, td_f, l_f, f_cnt, f_saved, fast_c = _run_p3(
                seq_h=seq_h, fuse_p=True, use_fast_pool=use_fast
            )
            assert f_cnt > 0 and f_saved == 2 * f_cnt
            assert l_f < l_sep, f"seq_h={seq_h}, fast={use_fast}: {l_f} !< {l_sep}"
            if use_fast:
                assert fast_c > 0
            np.testing.assert_array_equal(act_f, act_sep)
            assert len(q_f) == len(q_sep) == n_roots
            for qa, qb in zip(q_f, q_sep):
                np.testing.assert_array_equal(qa, qb)
            for k_int in (
                "search_overrides",
                "latched_lanes",
                "total_lanes",
                "open_leaf_vgrp_evals",
                "rollout_waves",
            ):
                assert td_f[k_int] == td_sep[k_int], f"{k_int}: {td_f[k_int]} != {td_sep[k_int]}"
            for k_flt in ("mean_rollout_plies", "crn_se", "jensen_gap", "ess_ratio", "latch_frac"):
                assert td_f[k_flt] == td_sep[k_flt], f"{k_flt}: {td_f[k_flt]} != {td_sep[k_flt]}"

    # 4) Verify shared-pool configure_step_defaults safety: two live engines sharing one pool
    #    with different (buckets, payoff) must NOT clobber each other; after close(), re-claim works!
    shared_pool = _CompactP3FastPool(expose_fast=True)
    cfg_sh = V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", wire_version=wv_e2e)
    eng_a = V8SearchEngine(
        cfg=cfg_sh,
        mext=_Mext(),
        eval_pool=_ExtPool(),
        sp=shared_pool,
        root_actor_fn=lambda *_a: {},
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({},),
        pub_splits=pub_splits,
        rollout_buckets=(24, 48, 96),
        wave_cap=96,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=0.0,
        is_cpu=True,
    )
    eng_b_same = V8SearchEngine(
        cfg=cfg_sh,
        mext=_Mext(),
        eval_pool=_ExtPool(),
        sp=shared_pool,
        root_actor_fn=lambda *_a: {},
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({},),
        pub_splits=pub_splits,
        rollout_buckets=(24, 48, 96),
        wave_cap=96,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=0.0,
        is_cpu=True,
    )
    eng_c_diff = V8SearchEngine(
        cfg=cfg_sh,
        mext=_Mext(),
        eval_pool=_ExtPool(),
        sp=shared_pool,
        root_actor_fn=lambda *_a: {},
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({},),
        pub_splits=pub_splits,
        rollout_buckets=(24, 48, 128),
        wave_cap=128,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=0.0,
        is_cpu=True,
    )
    try:
        assert eng_a._has_fast_step_pack is True
        assert eng_b_same._has_fast_step_pack is True
        assert eng_c_diff._has_fast_step_pack is False
        assert shared_pool._cfg_buckets == (24, 48, 96)
    finally:
        eng_c_diff.close()
        eng_b_same.close()
        eng_a.close()
    # Once all previous owners close, a new engine can cleanly claim new defaults on the same pool!
    eng_d = V8SearchEngine(
        cfg=cfg_sh,
        mext=_Mext(),
        eval_pool=_ExtPool(),
        sp=shared_pool,
        root_actor_fn=lambda *_a: {},
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({},),
        pub_splits=pub_splits,
        rollout_buckets=(24, 48, 128),
        wave_cap=128,
        u4_payoff=np.array([1.0, 0.5, 0.0, -1.5], dtype=np.float32),
        sharding=None,
        b2_logit_bias=0.0,
        is_cpu=True,
    )
    try:
        assert eng_d._has_fast_step_pack is True
        assert shared_pool._cfg_buckets == (24, 48, 128)
    finally:
        eng_d.close()


def test_wave143c_mp_pikl_deterministic_mode_vs_sampled() -> None:
    """Verify --mp-pikl-deterministic picks exact argmax_a log p(a) with zero RNG dependence."""
    parser = build_arg_parser()
    cfg_def = V8SearchConfig(
        **vars(parser.parse_args(["--cand-ckpt", "a.st", "--opp-ckpt", "b.st"]))
    )
    assert cfg_def.mp_pikl_deterministic is False
    cfg_det = V8SearchConfig(
        **vars(
            parser.parse_args(
                [
                    "--cand-ckpt",
                    "a.st",
                    "--opp-ckpt",
                    "b.st",
                    "--mp-pikl-tau",
                    "0.08",
                    "--mp-pikl-leak-weight",
                    "0.25",
                    "--mp-pikl-deterministic",
                ]
            )
        )
    )
    cfg_det.validate()
    assert cfg_det.mp_pikl_deterministic is True

    n_roots = 16
    k_w = 8
    logits = np.full((n_roots, 32), -9.0, dtype=np.float32)
    # Close top-3 logits so stochastic MP-piKL has substantial probability on multiple candidates.
    logits[:, :3] = np.array([1.05, 1.00, 0.96], dtype=np.float32)
    prep = {
        "n_hero": n_roots,
        "hero_tok_pad128_u16": np.zeros((n_roots, 39, 128), dtype=np.uint16),
        "hero_events_u32": np.zeros((n_roots, 72), dtype=np.uint32),
        "hero_event_lens": np.arange(n_roots, dtype=np.int32),
        "hero_desc_bk": np.zeros((n_roots, 32, 16), dtype=np.int8),
        "hero_legal_counts": np.full((n_roots,), 3, dtype=np.int32),
    }

    class _DetExtPool:
        def get_hero_state_bytes_and_actions(
            self, _c: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            n = int(slots.size)
            return [f"D{i:02d}".encode() for i in range(n)], np.tile(
                np.arange(32, dtype=np.int32)[None, :], (n, 1)
            )

    class _DetMext:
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

    class _DetPool:
        def __init__(self) -> None:
            self.num_slots = 2
            self.slots: list[dict[str, Any]] = [
                {
                    "leaf_util": np.zeros((1,), dtype=np.float32),
                    "leaf_util4": np.zeros((1, 4), dtype=np.float32),
                },
                {},
            ]

        def load_stage2_wave_ragged(
            self,
            sid: int,
            _sb: list[bytes],
            w_arr: np.ndarray,
            _prl: np.ndarray,
            pca: np.ndarray,
            **_kw: Any,
        ) -> int:
            k_st = int(w_arr.shape[1])
            n_l = int(pca.size) * k_st
            cands = np.repeat(pca, k_st)
            # Candidate 1 has slightly better hero EV (+0.03) and zero opp leakage; candidate 2
            # has slightly higher hero EV (+0.04) but heavy opp leakage (+0.20) so leakage penalty
            # makes candidate 1 the exact deterministic argmax mode while pi_final stays soft!
            lu = np.where(cands == 1, 0.03, np.where(cands == 2, 0.04, 0.0)).astype(np.float32)
            lu4 = np.zeros((n_l, 4), dtype=np.float32)
            lu4[:, 0] = lu
            lu4[cands == 2, 1] = 0.20
            self.slots[sid] = {
                "active": np.zeros((n_l,), dtype=np.uint8),
                "latched": np.ones((n_l,), dtype=np.uint8),
                "leaf_util": lu,
                "leaf_util4": lu4,
                "root_seat": np.zeros((n_l,), dtype=np.int32),
            }
            return 0

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    def _run_seed(seed_v: int, *, det: bool) -> tuple[np.ndarray, dict[str, Any]]:
        cfg = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            seed=seed_v,
            k_worlds=k_w,
            shortlist_m=3,
            tau=0.025,
            margin_thr=2.0,
            mp_pikl_tau=0.08,
            mp_pikl_leak_weight=0.25,
            mp_pikl_deterministic=det,
        )
        eng = V8SearchEngine(
            cfg=cfg,
            mext=_DetMext(),
            eval_pool=_DetExtPool(),
            sp=_DetPool(),
            root_actor_fn=lambda *_a: {
                "action_logits": logits,
                "b1_probs": np.full((n_roots, 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((n_roots, 3, 34), 0.1, dtype=np.float32),
            },
            portfolio_infer_params=("p0",),
            portfolio_rollout_jits=({32: lambda *_a: np.zeros((32,), dtype=np.int32)},),
            pub_splits={32: (32, 64)},
            rollout_buckets=(32,),
            wave_cap=512,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=0.0,
            is_cpu=True,
        )
        return eng.select_cohort_actions(0, prep), eng.telemetry.to_dict()

    # Deterministic mode MUST pick exact argmax_a log p(a) (= candidate 1) identically across seeds!
    det_acts = []
    for sd in (101, 202, 303, 404, 505):
        a_d, td_d = _run_seed(sd, det=True)
        det_acts.append(a_d.tolist())
        assert a_d.tolist() == [1] * n_roots
        assert td_d["mp_pikl_stoch_flips"] == 0
    assert len({tuple(x) for x in det_acts}) == 1

    # Stochastic default mode preserves sampling variance across seeds!
    stoch_acts = []
    total_flips = 0
    for sd in (101, 202, 303, 404, 505):
        a_s, td_s = _run_seed(sd, det=False)
        stoch_acts.append(a_s.tolist())
        total_flips += int(td_s["mp_pikl_stoch_flips"])
    assert total_flips > 0
    assert len({tuple(x) for x in stoch_acts}) >= 2


def test_wave143c_per_root_s1_s2_overlap_0ulp_parity() -> None:
    """Verify per-root S1->S2 overlap (P=1 & P=3, pure-S4W + rank_cube) has 0-ULP parity."""
    # 1) Direct chunk-invariance proof for `recompress_rank_cube_stage2_survivors_np` with root_seeds_u64.
    rng = np.random.default_rng(14301)
    g_cnt, k_prop, k0, k1 = 12, 96, 32, 32
    w_raw = rng.integers(0, 4, size=(g_cnt, k_prop, 4, 37), dtype=np.uint8)
    for k_i in range(k_prop):
        w_raw[:, k_i, 0, 0] = k_i
    wv_raw = np.ones((g_cnt, k_prop), dtype=np.uint8)
    p_raw = rng.uniform(0.1, 2.0, size=(g_cnt, k_prop))
    p_norm = p_raw / np.sum(p_raw, axis=1, keepdims=True)
    ctrl_all = rng.normal(0.0, 0.4, size=(g_cnt, k_prop, 4))
    sl_faces = np.tile(np.array([[1, 5, 12, 23]], dtype=np.int32), (g_cnt, 1))
    surv_cols = np.array([[i % 4, (i + 1) % 4] for i in range(g_cnt)], dtype=np.int32)
    s2_ctx = {
        "w_raw": w_raw,
        "wv_raw": wv_raw,
        "p_norm": p_norm,
        "has_mass": np.ones((g_cnt,), dtype=bool),
        "valid_mask": np.ones((g_cnt, k_prop), dtype=bool),
        "ctrl_all": ctrl_all,
        "sl_faces": sl_faces,
        "k0": k0,
        "k1": k1,
        "seed": 0x14301430,
    }
    w_full = np.zeros((g_cnt, k0 + k1, 4, 37), dtype=np.uint8)
    wv_full = np.zeros((g_cnt, k0 + k1), dtype=np.uint8)
    wt_full = np.zeros((g_cnt, k0 + k1), dtype=np.float64)
    recompress_rank_cube_stage2_survivors_np(
        s2_ctx, w_full, wv_full, wt_full, survivor_cols=surv_cols
    )
    for chunk_sz in (1, 4):
        w_ch = np.zeros_like(w_full)
        wv_ch = np.zeros_like(wv_full)
        wt_ch = np.zeros_like(wt_full)
        for off in range(0, g_cnt, chunk_sz):
            sl_r = list(range(off, min(g_cnt, off + chunk_sz)))
            recompress_rank_cube_stage2_survivors_np(
                s2_ctx,
                w_ch,
                wv_ch,
                wt_ch,
                global_roots=sl_r,
                local_roots=sl_r,
                survivor_cols=surv_cols[sl_r],
            )
        np.testing.assert_array_equal(w_ch, w_full)
        np.testing.assert_array_equal(wv_ch, wv_full)
        np.testing.assert_array_equal(wt_ch, wt_full)

    # 2) End-to-end pure-S4W V8SearchEngine overlap test for BOTH P=1 and P=3 (9-slot fused)
    #    with `resampler="rank_cube"` + `seq_halving=True`: Stage-2 starts BEFORE Stage-1
    #    stragglers finish AND produces 0-ULP bit-exact parity vs `per_root_s1_s2_overlap=False`!
    buckets = (24, 48, 96, 128, 256, 512, 1024, 1536, 2048)
    wv_e2e = 8

    class _SlicesMext:
        @staticmethod
        def flat_part_slices(
            b: int, b_min: int = 0, wire_version: int = 8
        ) -> dict[str, tuple[int, int]]:
            return _mock_soa_flat_part_slices(b, b_min, wire_version)

    layouts = {b: resolve_flat_pub_layout(_SlicesMext(), b, wv_e2e) for b in buckets}
    pub_splits = {b: (layouts[b].s_ev, layouts[b].tot_w) for b in buckets if layouts[b] is not None}

    n_roots = 10
    k_prop_e = 96
    k_w_e = 64
    bf1 = np.uint16(0x3F80)
    tok_s4 = np.zeros((n_roots, 39, 128), dtype=np.uint16)
    tok_s4[:, TOK_MATCH_ROW, TOK_MATCH_COL_IS_SOUTH4_PLUS] = bf1
    desc_s4 = np.full((n_roots, 32, 16), -1, dtype=np.int8)
    for r in range(n_roots):
        for c in range(4):
            desc_s4[r, c, DESC_COL_KIND] = KIND_DISCARD
            desc_s4[r, c, DESC_COL_PRIMARY_FACE] = (r * 3 + c) % 34
            desc_s4[r, c, DESC_COL_PRIMARY_RED] = 0
    lg_s4 = np.full((n_roots, 32), -9.0, dtype=np.float32)
    lg_s4[:, :4] = np.array([1.2, 1.0, 0.92, 0.78], dtype=np.float32)
    prep_s4 = {
        "n_hero": n_roots,
        "hero_tok_pad128_u16": tok_s4,
        "hero_events_u32": np.zeros((n_roots, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((n_roots,), dtype=np.int32),
        "hero_desc_bk": desc_s4,
        "hero_legal_counts": np.full((n_roots,), 4, dtype=np.int32),
    }

    rng_p = np.random.default_rng(14302)
    phys_bank = np.zeros((n_roots, k_prop_e, 3, 4), dtype=np.uint32)
    for r in range(n_roots):
        for k_i in range(k_prop_e):
            if rng_p.random() < 0.35:
                f_hit = int(desc_s4[r, int(rng_p.integers(0, 4)), DESC_COL_PRIMARY_FACE])
                if f_hit < 32:
                    phys_bank[r, k_i, 0, 0] |= np.uint32(1 << f_hit)
                    phys_bank[r, k_i, 0, 1] |= np.uint32(1 << f_hit)
                phys_bank[r, k_i, 0, 2] |= np.uint32(1 << 4)
                phys_bank[r, k_i, 0, 3] = np.uint32(96 << 14)

    class _OverlapExtPool:
        def get_hero_state_bytes_and_actions(
            self, _c: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            n = int(slots.size)
            return [f"OV{i:02d}".encode() for i in range(n)], np.tile(
                np.arange(32, dtype=np.int32)[None, :], (n, 1)
            )

    class _OverlapMext(_SlicesMext):
        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb_list: list[bytes], *_a: Any, K: int, **_kw: Any
        ) -> dict[str, Any]:
            g = len(sb_list)
            w = np.zeros((g, K, 4, 37), dtype=np.uint8)
            for r in range(g):
                for k_i in range(K):
                    w[r, k_i, 0, 0] = k_i
                    w[r, k_i, 0, 1] = (r * 17 + k_i * 7) % 251
            ll = np.sin(np.arange(g * K, dtype=np.float32).reshape(g, K) * 0.37) * 0.4
            return {
                "worlds_4x37": w,
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": ll,
                "raw_riichi_invalid": 0,
            }

        def compute_world_physics_batch(
            self, _sp: Any, sb_in: list[bytes], worlds: np.ndarray, *_a: Any
        ) -> np.ndarray:
            gn = len(sb_in)
            kk = int(worlds.shape[1])
            out = np.zeros((gn, kk, 3, 4), dtype=np.uint32)
            for r in range(gn):
                idx_t = worlds[r, :, 0, 0].astype(np.intp)
                out[r] = phys_bank[r, idx_t]
            return out

    class _PerRootDonePool:
        def __init__(self, n_slots: int) -> None:
            self.num_slots = n_slots
            self.slots: list[dict[str, Any]] = [{} for _ in range(n_slots)]
            self._flat_pub: list[dict[int, np.ndarray]] = [{} for _ in range(n_slots)]
            self._bucket_cache: list[dict[int, np.ndarray]] = [{} for _ in range(n_slots)]
            self._cfg_buckets: tuple[int, ...] = ()
            self.timeline: list[tuple[str, int, int]] = []  # (event, min_kw, n_roots)

        def configure_step_defaults(self, b_in: tuple[int, ...], payoff: Any = None) -> None:
            del payoff
            self._cfg_buckets = tuple(int(b) for b in b_in)

        def _write_rows(self, sid: int, st: dict[str, Any], b: int, *, compact: bool) -> np.ndarray:
            lay = layouts[b]
            assert lay is not None
            store = self._bucket_cache[sid] if compact else self._flat_pub[sid]
            buf = store.get(b)
            if buf is None:
                buf = np.zeros((lay.tot_w,), dtype=np.uint32)
                store[b] = buf
            buf.fill(0)
            orig_ids = st["orig_map"][: int(st["n_comp"])]
            n = int(orig_ids.size)
            for i in range(n):
                o = int(orig_ids[i])
                sig = (
                    int(st["lane_kw"][o]) * 23
                    + int(st["lane_root"][o]) * 11
                    + int(st["lane_cand"][o]) * 5
                    + int(st["ply"]) * 3
                    + 1
                )
                buf[lay.s_tok + i * 2496] = np.uint32(sig & 0xFFFF)
                if lay.s_ext >= 0:
                    buf[lay.s_ext + i * 312] = np.uint32((sig * 3) & 0xFFFF)
                buf[lay.s_ev + i * lay.w_ev] = np.uint32(sig)
                buf[lay.s_db + i * 128] = np.uint32(sig)
                buf[lay.s_meta + i] = np.uint32((sig % 9) + 1)
                buf[lay.s_meta + b + i] = np.uint32((sig % 4) + 2)
            if n < b:
                buf[lay.s_meta + b + n : lay.s_meta + 2 * b] = np.uint32(1)
            st["cur_buf"] = buf
            return buf

        def load_stage2_wave_ragged(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            src_kw = np.asarray(kw["src_kw"], dtype=np.int32)
            copy_idx = np.asarray(kw["copy_idx"], dtype=np.int32)
            k_w = int(w_arr.shape[1])
            n_p = int(pair_cand_act_id.size)
            n_l = n_p * k_w
            g_w = len(sb_w)
            min_kw = int(np.min(src_kw)) if src_kw.size > 0 else 0
            self.timeline.append(("load", min_kw, g_w))
            lane_sig = np.empty((n_l,), dtype=np.int32)
            lane_kw = np.empty((n_l,), dtype=np.int32)
            lane_root = np.empty((n_l,), dtype=np.int32)
            lane_rl = np.empty((n_l,), dtype=np.int32)
            lane_cand = np.empty((n_l,), dtype=np.int32)
            for p_i in range(n_p):
                rl = int(pair_root_local[p_i])
                sl = slice(p_i * k_w, (p_i + 1) * k_w)
                lane_sig[sl] = w_arr[rl, :, 0, 1].astype(np.int32)
                lane_kw[sl] = src_kw[rl]
                lane_root[sl] = (copy_idx[rl] >> 18) & 0xFFF
                lane_rl[sl] = rl
                lane_cand[sl] = int(pair_cand_act_id[p_i])
            # Roots 0..7 latch early at ply 2; roots 8..9 are 8-ply S4W stragglers!
            latch_at = np.where(lane_root < 8, 2, 8).astype(np.int32)
            root_rem = np.zeros((g_w,), dtype=np.int32)
            for rl_v in lane_rl.tolist():
                root_rem[rl_v] += 1
            init_b = int(kw["active_bucket"])
            st: dict[str, Any] = {
                "active": np.ones((n_l,), dtype=np.uint8),
                "latched": np.zeros((n_l,), dtype=np.uint8),
                "leaf_util": np.zeros((n_l,), dtype=np.float32),
                "acc": np.zeros((n_l,), dtype=np.float64),
                "lane_sig": lane_sig,
                "lane_kw": lane_kw,
                "lane_root": lane_root,
                "lane_rl": lane_rl,
                "lane_cand": lane_cand,
                "latch_at": latch_at,
                "root_rem": root_rem,
                "done_queue": [],
                "min_kw": min_kw,
                "g_w": g_w,
                "cur_bucket": init_b,
                "compact_mode": False,
                "orig_map": np.arange(n_l, dtype=np.int32),
                "n_comp": n_l,
                "ply": 0,
                "cur_buf": None,
            }
            self.slots[sid] = st
            self._write_rows(sid, st, init_b, compact=False)
            return n_l

        def pack_slot_flat_pub_u32(self, sid: int, bucket: int) -> np.ndarray:
            st = self.slots[sid]
            assert int(bucket) == int(st["cur_bucket"])
            return st["cur_buf"]

        def pop_finished_roots(self, sid: int) -> np.ndarray:
            st = self.slots[sid]
            out = np.asarray(st["done_queue"], dtype=np.int32)
            st["done_queue"] = []
            return out

        def step_wave_and_pack_pub_fast(
            self,
            sid: int,
            acts: np.ndarray,
            *,
            compact_mode: bool = True,
            actions_are_cand_idx: bool = True,
            auto_step_forced: bool = True,
            return_done_roots: bool = False,
        ) -> tuple[int, int] | tuple[int, int, int]:
            del compact_mode, actions_are_cand_idx, auto_step_forced
            st = self.slots[sid]
            n_comp = int(st["n_comp"])
            st["ply"] += 1
            ply = int(st["ply"])
            newly_done = 0
            for pub_i in range(n_comp):
                o = int(st["orig_map"][pub_i])
                if st["active"][o] == 0:
                    continue
                c_b = (
                    0.45 if st["lane_cand"][o] == 2 else (0.18 if st["lane_cand"][o] == 1 else 0.0)
                )
                st["acc"][o] += c_b + 0.001 * float(st["lane_sig"][o]) + 0.01 * float(acts[pub_i])
                if int(st["latch_at"][o]) <= ply:
                    st["active"][o] = 0
                    st["latched"][o] = 1
                    st["leaf_util"][o] = np.float32(st["acc"][o])
                    rl = int(st["lane_rl"][o])
                    st["root_rem"][rl] -= 1
                    if st["root_rem"][rl] == 0:
                        st["done_queue"].append(rl)
                        newly_done += 1
            n_act = int(np.sum(st["active"] > 0))
            if n_act <= 0:
                self.timeline.append(("done", int(st["min_kw"]), int(st["g_w"])))
                return (0, 0, newly_done) if return_done_roots else (0, 0)
            b_s = pick_bucket(n_act, self._cfg_buckets)
            if b_s != int(st["cur_bucket"]):
                surv_orig = np.array(
                    [
                        int(st["orig_map"][i])
                        for i in range(n_comp)
                        if st["active"][int(st["orig_map"][i])] > 0
                    ],
                    dtype=np.int32,
                )
                st["orig_map"] = surv_orig
                st["n_comp"] = int(surv_orig.size)
                st["cur_bucket"] = b_s
                st["compact_mode"] = True
            self._write_rows(sid, st, b_s, compact=bool(st["compact_mode"]))
            return (n_act, b_s, newly_done) if return_done_roots else (n_act, b_s)

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    def _eval_soa(m_id: int, fl: np.ndarray, b_i: int) -> np.ndarray:
        lay = layouts[b_i]
        assert lay is not None
        tok0 = fl[lay.s_tok : lay.s_tok + b_i * 2496 : 2496].astype(np.int64)
        lc = fl[lay.s_meta + b_i : lay.s_meta + 2 * b_i].astype(np.int64)
        return ((tok0 * 3 + m_id * 11) % np.maximum(lc, 1)).astype(np.int32)

    def _run_ov(
        n_mod: int, r_ckpts: str, n_sl: int, enable_ov: bool
    ) -> tuple[np.ndarray, list[np.ndarray], dict[str, Any], _PerRootDonePool, int]:
        captured_q: list[np.ndarray] = []
        pool = _PerRootDonePool(n_sl)
        cfg = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            rollout_ckpts=r_ckpts,
            wire_version=wv_e2e,
            k_worlds=k_w_e,
            k_prop=k_prop_e,
            shortlist_m=4,
            tau=0.025,
            margin_thr=2.0,
            max_rollout_ply=12,
            seq_halving=True,
            resampler="rank_cube",
            per_root_s1_s2_overlap=enable_ov,
            s2_overlap_min_roots_s4w=4,
            fuse_portfolio_waves=(n_mod > 1),
        )
        leg_j = tuple(
            {b: (lambda _p, f, _m=m, _b=b: _eval_soa(_m, f, _b)) for b in buckets}
            for m in range(n_mod)
        )
        bnd_j = tuple(
            {b: (lambda f, _m=m, _b=b: _eval_soa(_m, f, _b)) for b in buckets} for m in range(n_mod)
        )
        fused_j = (
            {
                b: (
                    lambda u0, u1, u2, _b=b: np.stack(
                        [_eval_soa(0, u0, _b), _eval_soa(1, u1, _b), _eval_soa(2, u2, _b)],
                        axis=0,
                    )
                )
                for b in buckets
            }
            if n_mod == 3
            else {}
        )
        eng = V8SearchEngine(
            cfg=cfg,
            mext=_OverlapMext(),
            eval_pool=_OverlapExtPool(),
            sp=pool,
            root_actor_fn=lambda *_a: {
                "action_logits": lg_s4,
                "b1_probs": np.full((n_roots, 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((n_roots, 3, 34), 0.1, dtype=np.float32),
            },
            portfolio_infer_params=tuple(f"p{i}" for i in range(n_mod)),
            portfolio_rollout_jits=leg_j,
            portfolio_bound_jits=bnd_j,
            fused_portfolio_jits=fused_j,
            pub_splits=pub_splits,
            rollout_buckets=buckets,
            wave_cap=2048,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=0.0,
            is_cpu=True,
            num_slots=n_sl,
        )
        orig_sched = eng._run_wave_scheduler

        def _spy_sched(*a: Any, **kw: Any) -> None:
            orig_sched(*a, **kw)
            q_arg = a[6] if len(a) > 6 else kw["q_acc"]
            captured_q.clear()
            captured_q.extend(arr.copy() for arr in q_arg)

        eng._run_wave_scheduler = _spy_sched  # type: ignore[method-assign]
        try:
            act = eng.select_cohort_actions(0, prep_s4)
            return act, captured_q, eng.telemetry.to_dict(), pool, eng._per_root_early_harvests
        finally:
            eng.close()

    for n_mod, r_ckpts, n_sl in ((1, "", 6), (3, "m0.st,m1.st,m2.st", 9)):
        act_on, q_on, td_on, pool_on, early_on = _run_ov(n_mod, r_ckpts, n_sl, True)
        act_off, q_off, td_off, _, early_off = _run_ov(n_mod, r_ckpts, n_sl, False)
        assert early_on > 0 and early_off == 0
        s2_loads = [
            i for i, (ev, mk, _) in enumerate(pool_on.timeline) if ev == "load" and mk >= 32
        ]
        s1_dones = [i for i, (ev, mk, _) in enumerate(pool_on.timeline) if ev == "done" and mk < 32]
        assert s2_loads and s1_dones and min(s2_loads) < min(s1_dones), (
            f"P={n_mod}: expected S2 overlap before S1 straggler done: {pool_on.timeline}"
        )
        np.testing.assert_array_equal(act_on, act_off)
        assert len(q_on) == len(q_off) == n_roots
        for qa, qb in zip(q_on, q_off):
            np.testing.assert_array_equal(qa, qb)
        for k_int in ("search_overrides", "latched_lanes", "total_lanes", "open_leaf_vgrp_evals"):
            assert td_on[k_int] == td_off[k_int]
        for k_flt in ("crn_se", "jensen_gap", "ess_ratio", "latch_frac"):
            assert td_on[k_flt] == td_off[k_flt]

    # 3) Regression check for active pipeline occupancy (Wave-136A MAJOR #2):
    #    When 2 waves are active (S4W + E1 concurrently in flight) and only 4 S4W roots finish
    #    early with s2_overlap_min_roots_s4w=16, active occupancy is 2 (> 1) so Stage-2 MUST NOT
    #    prematurely flush those 4 roots while E1 is still in flight!
    n_mix = (
        12  # roots 0..5 = S4W (4 fast @ ply 2, 2 stragglers @ ply 8); roots 6..11 = E1 (@ ply 5)
    )
    tok_mix = np.zeros((n_mix, 39, 128), dtype=np.uint16)
    tok_mix[:6, TOK_MATCH_ROW, TOK_MATCH_COL_IS_SOUTH4_PLUS] = bf1
    desc_mix = np.full((n_mix, 32, 16), -1, dtype=np.int8)
    for r in range(n_mix):
        for c in range(4):
            desc_mix[r, c, DESC_COL_KIND] = KIND_DISCARD
            desc_mix[r, c, DESC_COL_PRIMARY_FACE] = (r * 3 + c) % 34
            desc_mix[r, c, DESC_COL_PRIMARY_RED] = 0
    lg_mix = np.full((n_mix, 32), -9.0, dtype=np.float32)
    lg_mix[:, :4] = np.array([1.2, 1.0, 0.92, 0.78], dtype=np.float32)
    prep_mix = {
        "n_hero": n_mix,
        "hero_tok_pad128_u16": tok_mix,
        "hero_events_u32": np.zeros((n_mix, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((n_mix,), dtype=np.int32),
        "hero_desc_bk": desc_mix,
        "hero_legal_counts": np.full((n_mix,), 4, dtype=np.int32),
    }

    class _OccCheckPool(_PerRootDonePool):
        def load_stage2_wave_ragged(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            n_l = super().load_stage2_wave_ragged(
                sid, sb_w, w_arr, pair_root_local, pair_cand_act_id, **kw
            )
            st = self.slots[sid]
            lr = st["lane_root"]
            # S4W roots 0..3 latch @ ply 2 (4 early roots); S4W 4..5 @ ply 9; E1 6..11 @ ply 5!
            st["latch_at"] = np.where(lr < 4, 2, np.where(lr < 6, 9, 5)).astype(np.int32)
            st["is_s4w_tag"] = bool(np.all(lr < 6))
            self.timeline[-1] = (
                "load_s4w" if st["is_s4w_tag"] else "load_e1",
                int(st["min_kw"]),
                int(st["g_w"]),
            )
            return n_l

        def step_wave_and_pack_pub_fast(
            self,
            sid: int,
            acts: np.ndarray,
            *,
            compact_mode: bool = True,
            actions_are_cand_idx: bool = True,
            auto_step_forced: bool = True,
            return_done_roots: bool = False,
        ) -> tuple[int, int] | tuple[int, int, int]:
            st = self.slots[sid]
            prev_len = len(self.timeline)
            res = super().step_wave_and_pack_pub_fast(
                sid,
                acts,
                compact_mode=compact_mode,
                actions_are_cand_idx=actions_are_cand_idx,
                auto_step_forced=auto_step_forced,
                return_done_roots=return_done_roots,
            )
            if len(self.timeline) > prev_len and self.timeline[-1][0] == "done":
                self.timeline[-1] = (
                    "done_s4w" if st["is_s4w_tag"] else "done_e1",
                    int(st["min_kw"]),
                    int(st["g_w"]),
                )
            return res

    pool_occ = _OccCheckPool(6)
    cfg_occ = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        wire_version=wv_e2e,
        k_worlds=k_w_e,
        k_prop=k_prop_e,
        shortlist_m=4,
        tau=0.025,
        margin_thr=2.0,
        max_rollout_ply=12,
        seq_halving=True,
        per_root_s1_s2_overlap=True,
        s2_overlap_min_roots_s4w=16,
        s2_overlap_min_roots_e1=32,
    )
    eng_occ = V8SearchEngine(
        cfg=cfg_occ,
        mext=_OverlapMext(),
        eval_pool=_OverlapExtPool(),
        sp=pool_occ,
        root_actor_fn=lambda *_a: {
            "action_logits": lg_mix,
            "b1_probs": np.full((n_mix, 4, 37), 0.25, dtype=np.float32),
            "b2_wait_probs": np.full((n_mix, 3, 34), 0.1, dtype=np.float32),
        },
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({b: (lambda _p, f, _b=b: _eval_soa(0, f, _b)) for b in buckets},),
        portfolio_bound_jits=({b: (lambda f, _b=b: _eval_soa(0, f, _b)) for b in buckets},),
        pub_splits=pub_splits,
        rollout_buckets=buckets,
        wave_cap=2048,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=0.0,
        is_cpu=True,
        num_slots=6,
    )
    try:
        eng_occ.select_cohort_actions(0, prep_mix)
    finally:
        eng_occ.close()
    assert eng_occ._per_root_early_harvests >= 4
    s4w_s2_loads = [
        i for i, (ev, mk, _) in enumerate(pool_occ.timeline) if ev == "load_s4w" and mk >= 32
    ]
    e1_s1_dones = [
        i for i, (ev, mk, _) in enumerate(pool_occ.timeline) if ev == "done_e1" and mk < 32
    ]
    assert s4w_s2_loads and e1_s1_dones
    # While E1 Stage 1 is still active (occupancy=2), 4 early S4W roots MUST NOT prematurely flush!
    assert min(s4w_s2_loads) > min(e1_s1_dones), (
        f"Premature 4-root S4W flush while E1 was still in flight: {pool_occ.timeline}"
    )


def test_wave143c_merged_mis_1call_and_hard_root_accum_parity() -> None:
    """Verify 1-call merged Cohort 0+1 MIS (0-ULP) and Hard-Root Accumulator pause/flush parity."""
    from hydra3_v8.joint_dfa_proposal import derive_joint_root_seed_u64

    # 1) Verify derive_joint_root_seed_u64 exact 64-bit SplitMix64 mixing & distinctness.
    s_a = derive_joint_root_seed_u64(91000, 0)
    s_b = derive_joint_root_seed_u64(91000, 1)
    assert s_a != s_b and 0 <= s_a < (1 << 64) and 0 <= s_b < (1 << 64)

    bf1 = np.uint16(0x3F80)

    def _make_prep(
        tag: int,
        n_h: int,
        hard_rows: tuple[int, ...],
        s4w_rows: tuple[int, ...],
        lanes: list[int],
        *,
        n_alive: int = 100,
        n_paused: int = 0,
    ) -> dict[str, Any]:
        b_h = 16
        tok = np.zeros((b_h, 39, 128), dtype=np.uint16)
        for i in range(n_h):
            tok[i, 0, 0] = np.uint16(tag * 100 + i + 1)
            tok[i, 0, 1] = np.uint16(1 if i in hard_rows else 0)
            if i in s4w_rows:
                tok[i, TOK_MATCH_ROW, TOK_MATCH_COL_IS_SOUTH4_PLUS] = bf1
        desc = np.full((b_h, 32, 16), -1, dtype=np.int8)
        for i in range(n_h):
            for c in range(4):
                desc[i, c, DESC_COL_KIND] = KIND_DISCARD
                desc[i, c, DESC_COL_PRIMARY_FACE] = (tag * 5 + i * 3 + c) % 34
                desc[i, c, DESC_COL_PRIMARY_RED] = 0
        lc = np.ones((b_h,), dtype=np.int32)
        lc[:n_h] = 4
        return {
            "n_hero": n_h,
            "b_hero": b_h,
            "n_alive": n_alive,
            "n_paused": n_paused,
            "hero_nn_lanes": np.asarray(lanes, dtype=np.int32),
            "hero_tok_pad128_u16": tok,
            "hero_events_u32": np.zeros((b_h, 72), dtype=np.uint32),
            "hero_event_lens": np.zeros((b_h,), dtype=np.int32),
            "hero_desc_bk": desc,
            "hero_legal_counts": lc,
        }

    class _MisAccumExtPool:
        def __init__(self, uid_map: dict[tuple[int, int], int] | None = None) -> None:
            self.uid_map = uid_map or {}

        def get_hero_state_bytes_and_actions(
            self, cohort: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            sb = [f"M{int(cohort)}_{int(s):02d}".encode() for s in slots.tolist()]
            # Non-trivial cand_idx -> mahcu_action_id map to verify exact unpause action mapping!
            aids = np.zeros((len(sb), 32), dtype=np.int32)
            for i, s in enumerate(slots.tolist()):
                aids[i] = 100 + int(cohort) * 50 + int(s) * 4 + np.arange(32, dtype=np.int32)
            return sb, aids

        def get_hero_root_uids(self, cohort: int, slots: np.ndarray) -> np.ndarray:
            return np.asarray(
                [
                    self.uid_map.get((int(cohort), int(s)), (int(cohort) + 1) * 1000 + int(s))
                    for s in slots.tolist()
                ],
                dtype=np.uint64,
            )

    class _MisMext:
        def __init__(self) -> None:
            self.mis_calls = 0

        def sample_defensive_mis_worlds_batch(
            self,
            _sp: Any,
            sb_list: list[bytes],
            _b1: Any,
            _b2: Any,
            _sl: Any,
            *,
            k_ordinary: int,
            k_marked_ron: int,
            k_marked_hv: int,
            seed: int,
            root_seeds_u64: np.ndarray | None = None,
            **_kw: Any,
        ) -> dict[str, Any]:
            self.mis_calls += 1
            g = len(sb_list)
            k_tot = int(k_ordinary) + int(k_marked_ron) + int(k_marked_hv)
            worlds = np.zeros((g, k_tot, 4, 37), dtype=np.uint8)
            lw = np.zeros((g, k_tot), dtype=np.float64)
            for i in range(g):
                r_sd = (
                    int(root_seeds_u64[i])
                    if root_seeds_u64 is not None
                    else derive_joint_root_seed_u64(int(seed), i)
                )
                rng_r = np.random.default_rng(r_sd)
                worlds[i] = rng_r.integers(0, 4, size=(k_tot, 4, 37), dtype=np.uint8)
                lw[i] = rng_r.normal(0.0, 0.3, size=(k_tot,))
            return {
                "worlds_4x37": worlds,
                "world_valid": np.ones((g, k_tot), dtype=np.uint8),
                "log_w_mis_f64": lw,
                "log_w_base_f64": lw,
                "branch_id_u8": np.zeros((g, k_tot), dtype=np.uint8),
                "in_e_u8": np.zeros((g, k_tot), dtype=np.uint8),
                "in_v_u8": np.zeros((g, k_tot), dtype=np.uint8),
                "p_e_f64": np.full((g,), 0.1, dtype=np.float64),
                "p_v_f64": np.full((g,), 0.02, dtype=np.float64),
                "target_seat_i32": np.zeros((g,), dtype=np.int32),
                "dead_end_count": 0,
                "fallback_count": 0,
                "raw_riichi_invalid": 0,
            }

        def compute_world_physics_batch(
            self, _sp: Any, sb_in: list[bytes], worlds: np.ndarray, *_a: Any
        ) -> np.ndarray:
            return np.zeros((len(sb_in), int(worlds.shape[1]), 3, 4), dtype=np.uint32)

    class _MisPool:
        def __init__(self) -> None:
            self.num_slots = 4
            self.slots: list[dict[str, Any]] = [{} for _ in range(4)]

        def load_stage2_wave_ragged(
            self,
            sid: int,
            _sb: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            k_w = int(w_arr.shape[1])
            n_p = int(pair_cand_act_id.size)
            n_l = n_p * k_w
            lu = np.empty((n_l,), dtype=np.float32)
            src_kw = np.asarray(kw["src_kw"], dtype=np.int32)
            for p_i in range(n_p):
                rl = int(pair_root_local[p_i])
                ca = int(pair_cand_act_id[p_i])
                for k_i in range(k_w):
                    w_sig = int(np.sum(w_arr[rl, k_i, 0, :6]))
                    # Deterministic Q function of (world bytes, cand mahcu action id, src_kw).
                    lu[p_i * k_w + k_i] = np.float32(
                        0.15 * math.sin(float((w_sig * 13 + ca * 7 + int(src_kw[rl, k_i])) % 97))
                        + (0.25 if (ca % 4) == 2 else 0.0)
                    )
            self.slots[sid] = {
                "active": np.zeros((n_l,), dtype=np.uint8),
                "latched": np.ones((n_l,), dtype=np.uint8),
                "leaf_util": lu,
            }
            return 0

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    def _root_fn(tok: np.ndarray, *_a: Any) -> dict[str, Any]:
        b = int(tok.shape[0])
        lg = np.full((b, 32), -9.0, dtype=np.float32)
        for i in range(b):
            if int(tok[i, 0, 1]) > 0:
                lg[i, :4] = [1.05, 1.00, 0.92, 0.80]
            else:
                # Easy root: huge margin -> stays on blueprint action 0!
                lg[i, :4] = [6.0, 0.0, -1.0, -2.0]
        return {
            "action_logits": lg,
            "b1_probs": np.full((b, 4, 37), 0.25, dtype=np.float32),
            "b2_wait_probs": np.full((b, 3, 34), 0.1, dtype=np.float32),
        }

    # Part A: 1-call merged Cohort 0+1 defensive_mis matches 2 separate calls 0-ULP!
    p0 = _make_prep(1, 4, (0, 2), (2,), [10, 11, 12, 13])
    p1 = _make_prep(2, 4, (1, 3), (3,), [20, 21, 22, 23])

    def _mk_eng(
        *,
        accum_min: int = 0,
        accum_max_t: int = 3,
        uid_map: dict[tuple[int, int], int] | None = None,
    ) -> tuple[V8SearchEngine, _MisMext, _MisAccumExtPool]:
        mx = _MisMext()
        ep = _MisAccumExtPool(uid_map)
        cfg = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            seed=91000,
            k_worlds=16,
            k_prop=16,
            shortlist_m=4,
            tau=0.025,
            margin_thr=2.0,
            proposal_mode="defensive_mis",
            hard_root_accum_min=accum_min,
            hard_root_accum_max_ticks=accum_max_t,
        )
        eng = V8SearchEngine(
            cfg=cfg,
            mext=mx,
            eval_pool=ep,
            sp=_MisPool(),
            root_actor_fn=_root_fn,
            portfolio_infer_params=("p0",),
            portfolio_rollout_jits=({64: lambda *_a: np.zeros((64,), dtype=np.int32)},),
            pub_splits={64: (64, 128)},
            rollout_buckets=(64,),
            wave_cap=512,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=0.0,
            is_cpu=True,
            hero_buckets=(16, 32),
            batch_merged_cohort_prep=True,
        )
        return eng, mx, ep

    eng_sep, mx_sep, _ = _mk_eng()
    out_sep = [eng_sep.select_cohort_actions(0, p0), eng_sep.select_cohort_actions(1, p1)]
    eng_mrg, mx_mrg, _ = _mk_eng()
    out_mrg = eng_mrg.select_merged_cohort_actions([(0, p0), (1, p1)])
    assert mx_sep.mis_calls == 2 and mx_mrg.mis_calls == 1
    assert eng_mrg._mis_1call_merges == 1
    for a_s, a_m in zip(out_sep, out_mrg):
        np.testing.assert_array_equal(a_m, a_s)
    assert eng_sep.hard_root_accum_enabled is False

    # Part B: Hard-Root Accumulator pause/flush + flush_pending_hard_actions + anti-deadlock!
    # Tick 1: 2 E1 hard roots (c0 slot 0 lane 10, c1 slot 1 lane 21) + 1 S4W (c0 slot 2 lane 12).
    # Tick 2: 2 E1 hard roots (c0 slot 1 lane 14, c1 slot 0 lane 24) + 1 S4W (c1 slot 2 lane 26).
    uid_map = {
        (0, 0): 70001,
        (1, 1): 70002,
        (0, 2): 70003,
        (0, 1): 70004,
        (1, 0): 70005,
        (1, 2): 70006,
    }
    t1_p0 = _make_prep(1, 4, (0, 2), (2,), [10, 11, 12, 13], n_alive=40, n_paused=0)
    t1_p1 = _make_prep(2, 4, (1,), (), [20, 21, 22, 23], n_alive=40, n_paused=0)
    t2_p0 = _make_prep(3, 4, (1,), (), [15, 14, 16, 17], n_alive=40, n_paused=2)
    t2_p1 = _make_prep(4, 4, (0, 2), (2,), [24, 25, 26, 27], n_alive=40, n_paused=1)

    eng_acc, mx_acc, ep_acc = _mk_eng(accum_min=4, accum_max_t=3, uid_map=uid_map)
    assert eng_acc.hard_root_accum_enabled is True
    # Tick 1: < 4 E1 and < 4 S4W -> all 3 hard roots pause (-1), easy roots resolve!
    acts_t1, unp_t1 = eng_acc.step_or_accumulate_merged([(0, t1_p0), (1, t1_p1)])
    assert unp_t1 == {}
    assert int(acts_t1[0][0]) == -1 and int(acts_t1[0][2]) == -1 and int(acts_t1[1][1]) == -1
    assert int(acts_t1[0][1]) == 0 and int(acts_t1[0][3]) == 0 and int(acts_t1[1][0]) == 0
    assert mx_acc.mis_calls == 0

    # Tick 2: E1 hits 4 -> E1 flushes (1 unified MIS call); S4W at 2 < 4 -> stays paused!
    acts_t2, unp_t2 = eng_acc.step_or_accumulate_merged([(0, t2_p0), (1, t2_p1)])
    assert mx_acc.mis_calls == 1
    assert int(acts_t2[0][1]) >= 0 and int(acts_t2[1][0]) >= 0  # current-tick E1 resolved inline!
    assert int(acts_t2[1][2]) == -1  # current-tick S4W stays paused!
    assert set(unp_t2.keys()) == {0, 1}
    assert unp_t2[0][0].tolist() == [10] and unp_t2[1][0].tolist() == [21]

    # Final flush empties remaining 2 S4W roots (c0 lane 12, c1 lane 26) and clears buffers!
    unp_fin = eng_acc.flush_pending_hard_actions()
    assert mx_acc.mis_calls == 2
    assert set(unp_fin.keys()) == {0, 1}
    assert unp_fin[0][0].tolist() == [12] and unp_fin[1][0].tolist() == [26]
    assert len(eng_acc._accum_buf_e1) == 0 and len(eng_acc._accum_buf_s4w) == 0
    assert eng_acc.flush_pending_hard_actions() == {}

    # Verify 0-ULP bit-exact parity vs immediate `force_flush=True` on every single root!
    eng_imm, _, _ = _mk_eng(accum_min=4, accum_max_t=3, uid_map=uid_map)
    imm_t1, imm_u1 = eng_imm.step_or_accumulate_merged([(0, t1_p0), (1, t1_p1)], force_flush=True)
    imm_t2, imm_u2 = eng_imm.step_or_accumulate_merged([(0, t2_p0), (1, t2_p1)], force_flush=True)
    assert imm_u1 == {} and imm_u2 == {}
    # Inline Tick-2 E1 actions match 0-ULP:
    assert int(acts_t2[0][1]) == int(imm_t2[0][1])
    assert int(acts_t2[1][0]) == int(imm_t2[1][0])
    # Unpaused mahcu action IDs match exact aids[imm_cand] 0-ULP!
    _, aids_c0 = ep_acc.get_hero_state_bytes_and_actions(0, np.array([0, 2], dtype=np.int32))
    _, aids_c1 = ep_acc.get_hero_state_bytes_and_actions(1, np.array([1, 2], dtype=np.int32))
    assert int(unp_t2[0][1][0]) == int(aids_c0[0, int(imm_t1[0][0])])
    assert int(unp_t2[1][1][0]) == int(aids_c1[0, int(imm_t1[1][1])])
    assert int(unp_fin[0][1][0]) == int(aids_c0[1, int(imm_t1[0][2])])
    assert int(unp_fin[1][1][0]) == int(aids_c1[1, int(imm_t2[1][2])])

    # Anti-deadlock check: when `n_unpaused_rem <= 0`, step_or_accumulate_merged flushes immediately!
    eng_dl, _, _ = _mk_eng(accum_min=48, accum_max_t=8, uid_map=uid_map)
    dl_prep = _make_prep(5, 2, (0, 1), (), [30, 31], n_alive=2, n_paused=0)
    dl_acts, dl_unp = eng_dl.step_or_accumulate_merged([(0, dl_prep)])
    assert dl_unp == {} and bool(np.all(dl_acts[0] >= 0))
    assert len(eng_dl._accum_buf_e1) == 0 and len(eng_dl._accum_buf_s4w) == 0

    # Part C (Wave-136A MAJOR #1 regression): `rank_cube` + `seq_halving` accumulator flush
    # MUST use invariant `base_seed_flush = cfg.seed` (NEVER `root_seeds_batch[0]`), so flushing
    # `[0, 1, 2, 3]` together vs `[0, 1]` + `[2, 3]` separately produces 0-ULP identical worlds
    # AND actions across both Stage 0 and Stage 2!
    rc_uids = {(0, 0): 88001, (0, 1): 88002, (1, 0): 88003, (1, 1): 88004}
    rc_p0 = _make_prep(6, 2, (0, 1), (), [40, 41], n_alive=40, n_paused=0)
    rc_p1 = _make_prep(7, 2, (0, 1), (), [50, 51], n_alive=40, n_paused=0)
    rc_recorded_worlds: dict[int, np.ndarray] = {}

    class _RcCapturePool(_MisPool):
        def load_stage2_wave_ragged(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            src_kw = np.asarray(kw["src_kw"], dtype=np.int32)
            copy_idx = np.asarray(kw["copy_idx"], dtype=np.int32)
            min_kw = int(np.min(src_kw)) if src_kw.size > 0 else 0
            for rl in range(len(sb_w)):
                key_rc = (int(copy_idx[rl, 0]) << 8) | min_kw
                rc_recorded_worlds[key_rc] = w_arr[rl].copy()
            return super().load_stage2_wave_ragged(
                sid, sb_w, w_arr, pair_root_local, pair_cand_act_id, **kw
            )

    def _mk_rc_eng(accum_min_v: int) -> V8SearchEngine:
        cfg_rc = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            seed=91000,
            k_worlds=32,
            k_prop=64,
            shortlist_m=4,
            tau=0.025,
            margin_thr=2.0,
            seq_halving=True,
            proposal_mode="defensive_mis",
            resampler="rank_cube",
            hard_root_accum_min=accum_min_v,
            hard_root_accum_max_ticks=8,
        )
        return V8SearchEngine(
            cfg=cfg_rc,
            mext=_MisMext(),
            eval_pool=_MisAccumExtPool(rc_uids),
            sp=_RcCapturePool(),
            root_actor_fn=_root_fn,
            portfolio_infer_params=("p0",),
            portfolio_rollout_jits=({256: lambda *_a: np.zeros((256,), dtype=np.int32)},),
            pub_splits={256: (256, 512)},
            rollout_buckets=(256,),
            wave_cap=512,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=0.0,
            is_cpu=True,
            hero_buckets=(16, 32),
            batch_merged_cohort_prep=True,
        )

    rc_recorded_worlds.clear()
    eng_rc_all = _mk_rc_eng(4)
    rc_all_acts, rc_all_unp = eng_rc_all.step_or_accumulate_merged(
        [(0, rc_p0), (1, rc_p1)], force_flush=True
    )
    assert rc_all_unp == {}
    worlds_all_4 = dict(rc_recorded_worlds)

    rc_recorded_worlds.clear()
    eng_rc_split = _mk_rc_eng(2)
    rc_s0_acts, rc_s0_unp = eng_rc_split.step_or_accumulate_merged([(0, rc_p0)], force_flush=True)
    rc_s1_acts, rc_s1_unp = eng_rc_split.step_or_accumulate_merged([(1, rc_p1)], force_flush=True)
    assert rc_s0_unp == {} and rc_s1_unp == {}
    worlds_split_2x2 = dict(rc_recorded_worlds)

    np.testing.assert_array_equal(rc_all_acts[0], rc_s0_acts[0])
    np.testing.assert_array_equal(rc_all_acts[1], rc_s1_acts[0])
    assert set(worlds_all_4.keys()) == set(worlds_split_2x2.keys())
    assert len(worlds_all_4) == 8  # 4 roots x 2 SeqHalving stages (Stage 0 + Stage 2)!
    for k_rc, w_all_rc in worlds_all_4.items():
        np.testing.assert_array_equal(w_all_rc, worlds_split_2x2[k_rc])


def test_wave145e_packed_tok_pub_rollout_and_p3_fused_0ulp_parity() -> None:
    """Verify Wave-145E packed_tok_pub wiring: P=1, bound const_args, P=3 fused, & 0-ULP parity."""
    import os

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    ensure_tpu_import_path()
    import jax
    import jax.numpy as jnp
    from hydra3_tpu.config import TOK_EXT_COLS_V73, V72ModelConfig
    from hydra3_tpu.eval_tpu import pack_eval_infer_params
    from hydra3_tpu.kernels.stem_pack_3g_packed_vmem import unpack_tok_pub_packed_jax
    from hydra3_tpu.model import forward_model
    from hydra3_tpu.safetensors_io import init_model_params

    # 1) create_belief_search_pool feature detection & 9 -> 6 slot fallback.
    seen_calls: list[dict[str, Any]] = []

    class _LegacyPoolMext:
        class BeliefSearchPool:
            def __init__(
                self,
                tables_dir: str,
                *,
                batch_size: int = 512,
                num_threads: int = 0,
                wire_version: int = 6,
                num_slots: int = 2,
            ) -> None:
                seen_calls.append(
                    {
                        "tables_dir": tables_dir,
                        "batch_size": batch_size,
                        "num_threads": num_threads,
                        "wire_version": wire_version,
                        "num_slots": num_slots,
                    }
                )

    create_belief_search_pool(
        _LegacyPoolMext(),
        "tbl",
        batch_size=256,
        num_threads=4,
        wire_version=6,
        num_slots=6,
        packed_tok_pub=False,
    )
    assert len(seen_calls) == 1 and "packed_tok_pub" not in seen_calls[0]

    packed_calls: list[tuple[int, bool]] = []

    class _PackedPoolMext:
        class BeliefSearchPool:
            def __init__(
                self,
                tables_dir: str,
                *,
                batch_size: int = 512,
                num_threads: int = 0,
                wire_version: int = 6,
                num_slots: int = 2,
                packed_tok_pub: bool = False,
            ) -> None:
                del tables_dir, batch_size, num_threads, wire_version
                packed_calls.append((num_slots, packed_tok_pub))
                if num_slots > 6:
                    raise ValueError("num_slots > 6")

    create_belief_search_pool(
        _PackedPoolMext(),
        "tbl",
        batch_size=256,
        num_threads=4,
        wire_version=8,
        num_slots=9,
        packed_tok_pub=True,
    )
    assert packed_calls == [(9, True), (6, True)]

    # Summary JSON carries search_packed_tok_pub cleanly.
    cfg_sum = V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", wire_version=8, packed_tok_pub=True)
    summ = build_v8_summary_dict(
        {"arena_pl_raw": 0.0},
        V8SearchTelemetry().to_dict(),
        cfg_sum,
        vgrp_path=Path("vgrp.bin"),
        portfolio_paths=("a.st",),
        infonce_use_physics=False,
        b2_bias=0.0,
    )
    assert summ["search_packed_tok_pub"] is True

    # 2) Packed slice schemas: Wave-145D BeliefSearchPool.flat_pub_slices (start, len)
    #    AND extended mext.flat_part_slices(..., packed_tok_pub=True) (start, end).
    def _align128(n: int) -> int:
        return ((n + 127) // 128) * 128

    def _mock_flat_pub_slices_packed(b: int, wv: int) -> dict[str, Any]:
        off = 0
        out: dict[str, Any] = {"packed_tok_pub": True}

        def _take(name: str, raw_w: int) -> None:
            nonlocal off
            out[name] = (off, raw_w)
            off += _align128(raw_w)

        _take("tok_tile_u32", 384 * b)
        _take("tok_meta_u16", 320 * b)
        if wv == 8:
            _take("tok_ext", b * 39 * (TOK_EXT_COLS_V73 // 2))
        _take("events_u32", 72 * b)
        _take("desc_bk", 128 * b)
        _take("event_lens", b)
        _take("legal_counts", b)
        out["total_words"] = off
        return out

    def _mock_flat_part_slices_packed_end(b: int, wv: int) -> dict[str, Any]:
        """Exact `mahcu_tpu_pool.hpp` `compute_flat_part_layout(..., packed_tok_pub=true)` order."""
        off = 0
        out: dict[str, Any] = {"packed_tok_pub": True, "maj_tok_u16": (0, 0)}

        def _take(name: str, raw_w: int) -> None:
            nonlocal off
            al = _align128(raw_w)
            out[name] = (off, off + al)
            off += al

        _take("maj_tok_meta_u16", 320 * b)
        if wv == 8:
            _take("maj_tok_ext_u16", b * 39 * (TOK_EXT_COLS_V73 // 2))
        _take("maj_tok_tile_u32", 384 * b)
        _take("maj_ev_u32", 72 * b)
        _take("maj_desc_bk_i8", 128 * b)
        _take("meta_i32", 2 * b)
        out["total_words"] = (0, off)
        return out

    class _PackedPoolSlices:
        def __init__(self, wv: int) -> None:
            self._wv = wv

        def flat_pub_slices(self, bucket: int) -> dict[str, Any]:
            return _mock_flat_pub_slices_packed(bucket, self._wv)

    class _DualMext:
        @staticmethod
        def flat_part_slices(
            b: int, b_min: int = 0, wire_version: int = 6, packed_tok_pub: bool = False
        ) -> dict[str, Any]:
            if packed_tok_pub:
                return _mock_flat_part_slices_packed_end(b, wire_version)
            sl_u_d: dict[str, Any] = dict(_mock_soa_flat_part_slices(b, b_min, wire_version))
            # Verify zero-span packed sentinel fields on unpacked dicts never trip is_packed!
            sl_u_d["packed_tok_pub"] = False
            sl_u_d["maj_tok_meta_u16"] = (0, 0)
            sl_u_d["maj_tok_tile_u32"] = (sl_u_d["maj_ev_u32"][0], sl_u_d["maj_ev_u32"][0])
            return sl_u_d

    # Verify ~3x (2.98x for v6, 2.46x for v8) smaller packed total_words across realistic buckets.
    for b_chk in (128, 512, 2048):
        unp_v6 = _mock_soa_flat_part_slices(b_chk, 0, 6)["total_words"][1]
        pk_v6 = _mock_flat_pub_slices_packed(b_chk, 6)["total_words"]
        assert unp_v6 / pk_v6 > 2.90, f"v6 B={b_chk}: ratio={unp_v6 / pk_v6:.3f}x < 2.90x"
        unp_v8 = _mock_soa_flat_part_slices(b_chk, 0, 8)["total_words"][1]
        pk_v8 = _mock_flat_pub_slices_packed(b_chk, 8)["total_words"]
        assert unp_v8 / pk_v8 > 2.40, f"v8 B={b_chk}: ratio={unp_v8 / pk_v8:.3f}x < 2.40x"

    # 3) Synthetic valid TokPubPacked + exact unpacked twin via unpack_tok_pub_packed_jax.
    def _make_synthetic_packed_and_unpacked_twins(
        rng_l: np.random.Generator, b_sz: int, wv: int, *, use_part_end: bool = False
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray | None,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        bf16_dt = np.dtype(jnp.bfloat16)
        tile_u32 = np.zeros((b_sz, 384), dtype=np.uint32)
        for bi in range(b_sz):
            # Populate w0..w7 bitfields for rows 0..33 with legal non-NaN bit ranges.
            inv_du_u32 = np.float32(1.0 / float(rng_l.integers(24, 71))).view(np.uint32)
            tile_u32[bi, 256 + 100] = inv_du_u32
            for r in range(34):
                w0 = (
                    1
                    | (int(rng_l.integers(0, 5)) << 1)
                    | (int(rng_l.integers(0, 32)) << 4)
                    | (int(rng_l.integers(0, 8)) << 12)
                    | (int(rng_l.integers(0, 2)) << 15)
                    | (int(rng_l.integers(0, 2)) << 16)
                    | (int(rng_l.integers(0, 8)) << 17)
                    | (int(rng_l.integers(0, 5)) << 20)
                    | (int(rng_l.integers(0, 5)) << 23)
                    | (int(rng_l.integers(0, 6)) << 26)
                    | (int(rng_l.integers(0, 5)) << 29)
                )
                w1 = int(rng_l.integers(0, 1 << 30))
                w2 = int(rng_l.integers(0, 1 << 24))
                w3 = (
                    int(rng_l.integers(0, 3))
                    | (int(rng_l.integers(0, 3)) << 2)
                    | (int(rng_l.integers(0, 3)) << 4)
                    | (int(rng_l.integers(0, 5)) << 6)
                    | (int(rng_l.integers(0, 5)) << 9)
                    | (int(rng_l.integers(0, 5)) << 12)
                    | (int(rng_l.integers(0, 5)) << 15)
                    | (int(rng_l.integers(0, 5)) << 18)
                    | (int(rng_l.integers(0, 5)) << 21)
                    | (int(rng_l.integers(0, 5)) << 24)
                    | (int(rng_l.integers(0, 4)) << 27)
                    | (int(rng_l.integers(0, 3)) << 29)
                )
                w4 = int(rng_l.integers(0, 1 << 27))
                w5 = (
                    int(rng_l.integers(0, 19))
                    | (int(rng_l.integers(0, 19)) << 5)
                    | (int(rng_l.integers(0, 19)) << 10)
                    | (int(rng_l.integers(0, 19)) << 15)
                    | (int(rng_l.integers(0, 19)) << 20)
                    | (int(rng_l.integers(0, 19)) << 25)
                    | (int(rng_l.integers(0, 4)) << 30)
                )
                w6 = (
                    int(rng_l.integers(0, 33))
                    | (int(rng_l.integers(0, 33)) << 6)
                    | (int(rng_l.integers(0, 33)) << 12)
                    | (int(rng_l.integers(0, 33)) << 18)
                    | (int(rng_l.integers(0, 33)) << 24)
                )
                w7 = (
                    int(rng_l.integers(0, 33))
                    | (int(rng_l.integers(0, 33)) << 6)
                    | (int(rng_l.integers(0, 128)) << 12)
                    | (int(rng_l.integers(0, 5)) << 21)
                    | (int(rng_l.integers(0, 65)) << 24)
                )
                words = (w0, w1, w2, w3, w4, w5, w6, w7)
                if r < 32:
                    for wi in range(4):
                        tile_u32[bi, wi * 32 + r] = np.uint32(words[wi])
                        tile_u32[bi, 128 + wi * 32 + r] = np.uint32(words[4 + wi])
                else:
                    for wi in range(8):
                        tile_u32[bi, 256 + wi * 2 + (r - 32)] = np.uint32(words[wi])
            # Valid finite BF16s in sparse Dama slots (first 4 rows) + dense col112.
            row_ids = [0, 7, 26, 33] + [0xFF] * 12
            for j in range(4):
                tile_u32[bi, 256 + 96 + j] = np.uint32(
                    row_ids[4 * j]
                    | (row_ids[4 * j + 1] << 8)
                    | (row_ids[4 * j + 2] << 16)
                    | (row_ids[4 * j + 3] << 24)
                )
            dama_bf = rng_l.uniform(-0.5, 1.0, size=(5, 4, 2)).astype(bf16_dt)
            dama_u32 = dama_bf.view(np.uint32).reshape(5, 4)
            for p_i in range(5):
                tile_u32[bi, 256 + 16 + p_i * 16 : 256 + 16 + p_i * 16 + 4] = dama_u32[p_i]
            c112_bf = rng_l.uniform(0.0, 1.0, size=(17, 2)).astype(bf16_dt)
            tile_u32[bi, 256 + 104 : 256 + 121] = c112_bf.view(np.uint32).reshape(17)

        meta_bf16 = rng_l.normal(0.0, 0.5, size=(b_sz, 5, 128)).astype(bf16_dt)
        unpacked_tok = np.asarray(
            unpack_tok_pub_packed_jax(jnp.asarray(tile_u32), jnp.asarray(meta_bf16)),
            dtype=bf16_dt,
        )
        tok_ext_bf16 = (
            rng_l.normal(0.0, 0.4, size=(b_sz, 39, TOK_EXT_COLS_V73)).astype(bf16_dt)
            if wv == 8
            else None
        )
        ev_u32 = rng_l.integers(0, 64, size=(b_sz, 72), dtype=np.uint32)
        db_i8 = rng_l.integers(0, 34, size=(b_sz, 32, 16), dtype=np.int8)
        el_i32 = rng_l.integers(1, 8, size=(b_sz,), dtype=np.int32)
        lc_i32 = rng_l.integers(2, 12, size=(b_sz,), dtype=np.int32)

        # Build unpacked flat_u32 matching _mock_soa_flat_part_slices(b_sz, 0, wv).
        sl_u = _mock_soa_flat_part_slices(b_sz, 0, wv)
        buf_u = np.zeros((sl_u["total_words"][1],), dtype=np.uint32)
        s_mt = sl_u["maj_tok_u16"][0]
        buf_u[s_mt : s_mt + (b_sz * 39 * 128) // 2] = unpacked_tok.reshape(-1).view(np.uint32)
        if tok_ext_bf16 is not None:
            s_ex = sl_u["maj_tok_ext_u16"][0]
            buf_u[s_ex : s_ex + (b_sz * 39 * TOK_EXT_COLS_V73) // 2] = tok_ext_bf16.reshape(
                -1
            ).view(np.uint32)
        s_ev = sl_u["maj_ev_u32"][0]
        buf_u[s_ev : s_ev + b_sz * 72] = ev_u32.reshape(-1)
        s_db = sl_u["maj_desc_bk_i8"][0]
        buf_u[s_db : s_db + b_sz * 128] = db_i8.reshape(-1).view(np.uint32)
        s_m = sl_u["meta_i32"][0]
        buf_u[s_m : s_m + b_sz] = el_i32.view(np.uint32)
        buf_u[s_m + b_sz : s_m + 2 * b_sz] = lc_i32.view(np.uint32)

        # Build packed flat_u32 matching either flat_pub_slices (start, len) or flat_part_slices (start, end).
        sl_p = (
            _mock_flat_part_slices_packed_end(b_sz, wv)
            if use_part_end
            else _mock_flat_pub_slices_packed(b_sz, wv)
        )
        tot_p = (
            sl_p["total_words"][1]
            if isinstance(sl_p["total_words"], tuple)
            else sl_p["total_words"]
        )
        buf_p = np.zeros((int(tot_p),), dtype=np.uint32)
        tt_k = "maj_tok_tile_u32" if use_part_end else "tok_tile_u32"
        tm_k = "maj_tok_meta_u16" if use_part_end else "tok_meta_u16"
        s_tt = sl_p[tt_k][0]
        buf_p[s_tt : s_tt + 384 * b_sz] = tile_u32.reshape(-1)
        s_tm = sl_p[tm_k][0]
        buf_p[s_tm : s_tm + 320 * b_sz] = meta_bf16.reshape(-1).view(np.uint32)
        if tok_ext_bf16 is not None:
            ek = "maj_tok_ext_u16" if use_part_end else "tok_ext"
            s_exp = sl_p[ek][0]
            buf_p[s_exp : s_exp + (b_sz * 39 * TOK_EXT_COLS_V73) // 2] = tok_ext_bf16.reshape(
                -1
            ).view(np.uint32)
        evk = "maj_ev_u32" if use_part_end else "events_u32"
        dbk = "maj_desc_bk_i8" if use_part_end else "desc_bk"
        buf_p[sl_p[evk][0] : sl_p[evk][0] + b_sz * 72] = ev_u32.reshape(-1)
        buf_p[sl_p[dbk][0] : sl_p[dbk][0] + b_sz * 128] = db_i8.reshape(-1).view(np.uint32)
        if use_part_end:
            sm_p = sl_p["meta_i32"][0]
            buf_p[sm_p : sm_p + b_sz] = el_i32.view(np.uint32)
            buf_p[sm_p + b_sz : sm_p + 2 * b_sz] = lc_i32.view(np.uint32)
        else:
            sel_p = sl_p["event_lens"][0]
            slc_p = sl_p["legal_counts"][0]
            buf_p[sel_p : sel_p + b_sz] = el_i32.view(np.uint32)
            buf_p[slc_p : slc_p + b_sz] = lc_i32.view(np.uint32)

        return buf_p, buf_u, tile_u32, meta_bf16, tok_ext_bf16, ev_u32, db_i8, el_i32, lc_i32

    # 4) P=1 single-model (unbound + bound const_args) exact action AND logit parity (wv=6, wv=8).
    rng = np.random.default_rng(1450145)
    b_sz = 6
    dev = jax.devices()[0]
    sh = jax.sharding.SingleDeviceSharding(dev)

    for wv, use_part_end in ((6, False), (8, False), (8, True)):
        cfg_m = V72ModelConfig(width=256, depth=2, heads=4, ff_dim=512, wire_version=wv)
        params = jax.device_put(init_model_params(cfg_m, seed=145 + wv), sh)
        inf_p = pack_eval_infer_params(params, cfg_m, None)
        sp_sl = None if use_part_end else _PackedPoolSlices(wv)

        jits_u, splits_u = build_rollout_bucket_jits(_DualMext(), cfg_m, {}, (b_sz,), wv)
        jits_p, splits_p = build_rollout_bucket_jits(
            _DualMext(), cfg_m, {}, (b_sz,), wv, packed_tok_pub=True, sp=sp_sl
        )
        bnd_p, splits_bp = build_bound_rollout_bucket_jits(
            _DualMext(), cfg_m, {}, inf_p, (b_sz,), wv, packed_tok_pub=True, sp=sp_sl
        )
        assert splits_bp == splits_p
        assert splits_p[b_sz][1] < splits_u[b_sz][1]

        buf_p, buf_u, tile_u32, meta_bf16, tok_ext_bf16, ev_u32, db_i8, el_i32, lc_i32 = (
            _make_synthetic_packed_and_unpacked_twins(rng, b_sz, wv, use_part_end=use_part_end)
        )
        assert buf_p.size == splits_p[b_sz][1] and buf_u.size == splits_u[b_sz][1]

        act_u = np.asarray(jits_u[b_sz](inf_p, jnp.asarray(buf_u)), dtype=np.int32)
        act_p = np.asarray(jits_p[b_sz](inf_p, jnp.asarray(buf_p)), dtype=np.int32)
        np.testing.assert_array_equal(act_p, act_u)
        if _simplified_const_hoisting_enabled():
            act_bp = np.asarray(bnd_p[b_sz](buf_p), dtype=np.int32)
            np.testing.assert_array_equal(act_bp, act_u)
            low_bp = bnd_p[b_sz].lower(buf_p)
            ca_bp = getattr(getattr(low_bp, "_lowering", None), "const_args", None)
            assert ca_bp is not None and len(ca_bp) > 0
            assert len(low_bp.as_text()) < 500_000

        # Also verify exact 0.0 (< 1e-4) action_logits parity via direct forward_model call.
        out_p = forward_model(
            params,
            cfg_m,
            None,
            tokens_packed=(jnp.asarray(tile_u32), jnp.asarray(meta_bf16)),
            tokens_ext_bf16=(jnp.asarray(tok_ext_bf16) if tok_ext_bf16 is not None else None),
            events_u32=jnp.asarray(ev_u32),
            event_lens=jnp.asarray(el_i32),
            desc_bk=None,
            desc_u32=jnp.asarray(db_i8.view(np.uint32).reshape(b_sz, 32, 4)),
            legal_counts=jnp.asarray(lc_i32),
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops={},
        )
        out_u = forward_model(
            params,
            cfg_m,
            unpack_tok_pub_packed_jax(jnp.asarray(tile_u32), jnp.asarray(meta_bf16)),
            tokens_ext_bf16=(jnp.asarray(tok_ext_bf16) if tok_ext_bf16 is not None else None),
            events_u32=jnp.asarray(ev_u32),
            event_lens=jnp.asarray(el_i32),
            desc_bk=None,
            desc_u32=jnp.asarray(db_i8.view(np.uint32).reshape(b_sz, 32, 4)),
            legal_counts=jnp.asarray(lc_i32),
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops={},
        )
        assert out_p.action_logits is not None and out_u.action_logits is not None
        max_diff = float(
            np.max(
                np.abs(
                    np.asarray(out_p.action_logits, dtype=np.float32)
                    - np.asarray(out_u.action_logits, dtype=np.float32)
                )
            )
        )
        assert max_diff == 0.0, f"wv={wv}: expected 0.0 logit diff, got {max_diff}"

    # 5) P=3 fused Single-JIT super-wave (const_args hoisting AND _ExplicitFusedPortfolioStep)
    #    for BOTH homogeneous v8 and heterogeneous (v8, v6, v8) portfolios!
    cfg_v8 = V72ModelConfig(width=256, depth=2, heads=4, ff_dim=512, wire_version=8)
    cfg_v6 = V72ModelConfig(width=256, depth=2, heads=4, ff_dim=512, wire_version=6)
    sp_sl_v8 = _PackedPoolSlices(8)
    for label, p_cfgs in (
        ("homo_v8", (cfg_v8, cfg_v8, cfg_v8)),
        ("hetero_v8_v6_v8", (cfg_v8, cfg_v6, cfg_v8)),
    ):
        p_infs = tuple(
            pack_eval_infer_params(
                jax.device_put(init_model_params(c, seed=1450 + idx), sh), c, None
            )
            for idx, c in enumerate(p_cfgs)
        )
        p_ops = ({}, {}, {})
        fused_u = build_fused_portfolio_rollout_jits(
            _DualMext(), p_cfgs, p_ops, p_infs, (b_sz,), 8, packed_tok_pub=False
        )
        fused_p = build_fused_portfolio_rollout_jits(
            _DualMext(), p_cfgs, p_ops, p_infs, (b_sz,), 8, packed_tok_pub=True, sp=sp_sl_v8
        )
        twins_3 = [_make_synthetic_packed_and_unpacked_twins(rng, b_sz, 8) for _ in range(3)]
        flats_p3 = tuple(t[0] for t in twins_3)
        flats_u3 = tuple(t[1] for t in twins_3)
        out_fp = np.asarray(fused_p[b_sz](*flats_p3), dtype=np.int32)
        out_fu = np.asarray(fused_u[b_sz](*flats_u3), dtype=np.int32)
        assert out_fp.shape == (3, b_sz)
        np.testing.assert_array_equal(out_fp, out_fu, err_msg=f"{label}: P=3 packed != unpacked")
        if _simplified_const_hoisting_enabled():
            low_fp = fused_p[b_sz].lower(*flats_p3)
            ca_fp = getattr(getattr(low_fp, "_lowering", None), "const_args", None)
            assert ca_fp is not None and len(ca_fp) > 0
            assert len(low_fp.as_text()) < 1_000_000

        # Also verify _ExplicitFusedPortfolioStep fallback (hoisting off) keeps 0-ULP parity.
        with patch("hydra3_v8._runtime._simplified_const_hoisting_enabled", return_value=False):
            fused_p_exp = build_fused_portfolio_rollout_jits(
                _DualMext(), p_cfgs, p_ops, p_infs, (b_sz,), 8, packed_tok_pub=True, sp=sp_sl_v8
            )
            out_fp_exp = np.asarray(fused_p_exp[b_sz](*flats_p3), dtype=np.int32)
            np.testing.assert_array_equal(out_fp_exp, out_fu)

    # 6) Packed FlatPubLayout + pack_coalesced_flat_pub_u32 (tail coalescing & P=3 bucket lifting).
    lay_a = resolve_flat_pub_layout(_DualMext(), 4, 8, packed_tok_pub=True, sp=sp_sl_v8)
    lay_b = resolve_flat_pub_layout(_DualMext(), 6, 8, packed_tok_pub=True, sp=sp_sl_v8)
    lay_d = resolve_flat_pub_layout(_DualMext(), 12, 8, packed_tok_pub=True, sp=sp_sl_v8)
    lay_unp = resolve_flat_pub_layout(_DualMext(), 12, 8, packed_tok_pub=False)
    assert lay_a is not None and lay_b is not None and lay_d is not None and lay_unp is not None
    assert lay_a.is_packed and lay_b.is_packed and lay_d.is_packed and (not lay_unp.is_packed)
    assert lay_d.tot_w < lay_unp.tot_w

    t_a = _make_synthetic_packed_and_unpacked_twins(rng, 4, 8)
    t_b = _make_synthetic_packed_and_unpacked_twins(rng, 6, 8)
    coal_p = pack_coalesced_flat_pub_u32([(t_a[0], lay_a, 3), (t_b[0], lay_b, 4)], lay_d)
    assert coal_p.shape == (lay_d.tot_w,) and coal_p.dtype == np.uint32
    np.testing.assert_array_equal(
        coal_p[lay_d.s_tok_tile : lay_d.s_tok_tile + 3 * 384],
        t_a[0][lay_a.s_tok_tile : lay_a.s_tok_tile + 3 * 384],
    )
    np.testing.assert_array_equal(
        coal_p[lay_d.s_tok_tile + 3 * 384 : lay_d.s_tok_tile + 7 * 384],
        t_b[0][lay_b.s_tok_tile : lay_b.s_tok_tile + 4 * 384],
    )
    np.testing.assert_array_equal(
        coal_p[lay_d.s_tok_meta : lay_d.s_tok_meta + 3 * 320],
        t_a[0][lay_a.s_tok_meta : lay_a.s_tok_meta + 3 * 320],
    )
    np.testing.assert_array_equal(
        coal_p[lay_d.s_tok_meta + 3 * 320 : lay_d.s_tok_meta + 7 * 320],
        t_b[0][lay_b.s_tok_meta : lay_b.s_tok_meta + 4 * 320],
    )
    assert bool(np.all(coal_p[lay_d.eff_s_lc + 7 : lay_d.eff_s_lc + 12] == 1))
    _assert_raises(
        ValueError,
        "Incompatible FlatPubLayout",
        pack_coalesced_flat_pub_u32,
        [(t_a[0], lay_a, 3)],
        lay_unp,
    )

    # 7) warmup_v8_tpu_buckets warms bound + fused JITs with exact packed total_words.
    wu_sizes_bnd: list[int] = []
    wu_sizes_fused: list[tuple[int, ...]] = []
    pk_tot_b6 = int(_mock_flat_pub_slices_packed(6, 8)["total_words"])
    warmup_v8_tpu_buckets(
        root_jit=lambda *_a: jnp.zeros((1,), dtype=jnp.float32),
        hero_fwd_p={},
        hero_buckets=(2,),
        wire_v=8,
        jits_by_cfg={},
        portfolio_cfgs=(cfg_v8, cfg_v8, cfg_v8),
        portfolio_infs=({}, {}, {}),
        rollout_buckets=(6,),
        pub_splits={6: (lay_b.s_ev, pk_tot_b6)},
        infonce_jit=None,
        infonce_params=None,
        infonce_use_physics=False,
        hero_width=256,
        k_prop=8,
        sh=sh,
        portfolio_bound_jits=tuple(
            {
                6: lambda arr: (
                    wu_sizes_bnd.append(int(arr.size)),
                    jnp.zeros((6,), dtype=jnp.int32),
                )[1]
            }
            for _ in range(3)
        ),
        fused_portfolio_jits={
            6: lambda *arrs: (
                wu_sizes_fused.append(tuple(int(a.size) for a in arrs)),
                jnp.zeros((3, 6), dtype=jnp.int32),
            )[1]
        },
        packed_tok_pub=True,
    )
    assert wu_sizes_bnd == [pk_tot_b6, pk_tot_b6, pk_tot_b6]
    assert wu_sizes_fused == [(pk_tot_b6, pk_tot_b6, pk_tot_b6)]
    _assert_raises(
        ValueError,
        "packed_tok_pub requires wire_v in (6, 8)",
        warmup_v8_tpu_buckets,
        root_jit=lambda *_a: jnp.zeros((1,)),
        hero_fwd_p={},
        hero_buckets=(),
        wire_v=7,
        jits_by_cfg={},
        portfolio_cfgs=(),
        portfolio_infs=(),
        rollout_buckets=(),
        pub_splits={},
        infonce_jit=None,
        infonce_params=None,
        infonce_use_physics=False,
        hero_width=256,
        k_prop=8,
        sh=sh,
        packed_tok_pub=True,
    )

    # 8) End-to-end V8SearchEngine parity: packed_tok_pub=True + P=3 fused super-wave (with
    #    bucket drop & packed _lift_flat_to_bucket) vs packed_tok_pub=False!
    e2e_buckets = (4, 8)
    e2e_cfg_m = (cfg_v8, cfg_v6, cfg_v8)
    e2e_infs = tuple(
        pack_eval_infer_params(jax.device_put(init_model_params(c, seed=1459 + idx), sh), c, None)
        for idx, c in enumerate(e2e_cfg_m)
    )
    e2e_twins_by_key: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}
    for m_k in range(3):
        for ply_k in range(2):
            for b_k in e2e_buckets:
                tp, tu, *_ = _make_synthetic_packed_and_unpacked_twins(rng, b_k, 8)
                e2e_twins_by_key[(m_k, ply_k, b_k)] = (tp, tu)

    class _E2EExtPool:
        def get_hero_state_bytes_and_actions(
            self, _c: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            n = int(slots.size)
            return [b"PK_E2E_STATE_000" for _ in range(n)], np.tile(
                np.arange(32, dtype=np.int32)[None, :], (n, 1)
            )

    class _E2EMext(_DualMext):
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

    class _E2ESearchPool:
        def __init__(self, *, packed: bool) -> None:
            self.num_slots = 6
            self.packed = packed
            self.slots: list[dict[str, Any]] = [{} for _ in range(6)]
            self._buckets: tuple[int, ...] = ()

        def flat_pub_slices(self, bucket: int) -> dict[str, Any]:
            if self.packed:
                return _mock_flat_pub_slices_packed(bucket, 8)
            return _mock_soa_flat_part_slices(bucket, 0, 8)

        def configure_step_defaults(self, buckets: Any, payoff: Any = None) -> None:
            del payoff
            self._buckets = tuple(int(b) for b in buckets)

        def load_stage2_wave_ragged(
            self,
            sid: int,
            _sb: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            del pair_root_local
            k_w = int(w_arr.shape[1])
            n_l = int(pair_cand_act_id.size) * k_w
            src_kw = np.asarray(kw["src_kw"], dtype=np.int32)
            m_tag = int(src_kw[0, 0] % 3) if src_kw.size > 0 else 0
            self.slots[sid] = {
                "active": np.ones((n_l,), dtype=np.uint8),
                "latched": np.zeros((n_l,), dtype=np.uint8),
                "leaf_util": np.zeros((n_l,), dtype=np.float32),
                "act_ids": np.repeat(pair_cand_act_id, k_w),
                "m_tag": m_tag,
                "ply": 0,
                "n_lanes": n_l,
                "sum_acts": np.zeros((n_l,), dtype=np.int32),
            }
            return n_l

        def pack_slot_flat_pub_u32(self, sid: int, bucket: int) -> np.ndarray:
            st = self.slots[sid]
            tp, tu = e2e_twins_by_key[(int(st["m_tag"]), int(st["ply"]), int(bucket))]
            return tp if self.packed else tu

        def step_wave_and_pack_pub_fast(
            self,
            sid: int,
            acts: np.ndarray,
            compact_mode: bool = True,
            actions_are_cand_idx: bool = True,
            auto_step_forced: bool = True,
            return_done_roots: bool = False,
        ) -> tuple[int, ...]:
            del compact_mode, actions_are_cand_idx, auto_step_forced
            st = self.slots[sid]
            n_l = int(st["n_lanes"])
            active_idx = np.flatnonzero(st["active"] > 0)
            st["sum_acts"][active_idx] += np.asarray(acts[: int(active_idx.size)], dtype=np.int32)
            st["ply"] += 1
            if st["ply"] == 1:
                # Stagger model 0 to drop from bucket 8 -> bucket 4 while models 1,2 stay at 8
                # so P=3 fused super-wave exercises packed `_lift_flat_to_bucket`!
                if int(st["m_tag"]) == 0 and n_l > 4:
                    st["active"][4:] = 0
                    st["latched"][4:] = 1
                    st["leaf_util"][4:] = 0.1 * st["act_ids"][4:].astype(np.float32) + 0.01 * st[
                        "sum_acts"
                    ][4:].astype(np.float32)
                n_act = int(np.sum(st["active"] > 0))
                b_next = pick_bucket(n_act, self._buckets)
                return (n_act, b_next, 0) if return_done_roots else (n_act, b_next)
            rem = st["active"] > 0
            st["active"][rem] = 0
            st["latched"][rem] = 1
            st["leaf_util"][rem] = 0.25 * st["act_ids"][rem].astype(np.float32) + 0.01 * st[
                "sum_acts"
            ][rem].astype(np.float32)
            return (0, 0, 1) if return_done_roots else (0, 0)

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    def _run_e2e_p3(packed_flag: bool) -> tuple[np.ndarray, int]:
        sp_e2e = _E2ESearchPool(packed=packed_flag)
        jits_e2e = tuple(
            build_rollout_bucket_jits(
                _E2EMext(), c, {}, e2e_buckets, 8, packed_tok_pub=packed_flag, sp=sp_e2e
            )
            for c in e2e_cfg_m
        )
        splits_e2e = jits_e2e[0][1]
        bnd_e2e = tuple(
            build_bound_rollout_bucket_jits(
                _E2EMext(), c, {}, inf, e2e_buckets, 8, packed_tok_pub=packed_flag, sp=sp_e2e
            )[0]
            for c, inf in zip(e2e_cfg_m, e2e_infs)
        )
        fused_e2e = build_fused_portfolio_rollout_jits(
            _E2EMext(),
            e2e_cfg_m,
            ({}, {}, {}),
            e2e_infs,
            e2e_buckets,
            8,
            packed_tok_pub=packed_flag,
            sp=sp_e2e,
        )
        cfg_e2e = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            rollout_ckpts="a.st,b.st,c.st",
            wire_version=8,
            k_worlds=12,
            shortlist_m=2,
            tau=0.025,
            margin_thr=2.0,
            max_rollout_ply=4,
            fuse_portfolio_waves=True,
            packed_tok_pub=packed_flag,
        )
        eng = V8SearchEngine(
            cfg=cfg_e2e,
            mext=_E2EMext(),
            eval_pool=_E2EExtPool(),
            sp=sp_e2e,
            root_actor_fn=lambda *_a: {
                "action_logits": np.array([[1.2, 1.0] + [-9.0] * 30], dtype=np.float32),
                "b1_probs": np.full((1, 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((1, 3, 34), 0.1, dtype=np.float32),
            },
            portfolio_infer_params=e2e_infs,
            portfolio_rollout_jits=tuple(j for j, _ in jits_e2e),
            pub_splits=splits_e2e,
            rollout_buckets=e2e_buckets,
            wave_cap=8,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=0.0,
            is_cpu=True,
            num_slots=6,
            portfolio_bound_jits=bnd_e2e,
            fused_portfolio_jits=fused_e2e,
            fuse_portfolio_waves=True,
            packed_tok_pub=packed_flag,
        )
        prep_e2e = {
            "n_hero": 1,
            "hero_tok_pad128_u16": np.zeros((1, 39, 128), dtype=np.uint16),
            "hero_events_u32": np.zeros((1, 72), dtype=np.uint32),
            "hero_event_lens": np.zeros((1,), dtype=np.int32),
            "hero_desc_bk": np.zeros((1, 32, 16), dtype=np.int8),
            "hero_legal_counts": np.array([2], dtype=np.int32),
        }
        try:
            return eng.select_cohort_actions(0, prep_e2e), eng._fused_portfolio_launches
        finally:
            eng.close()

    ch_packed, fl_packed = _run_e2e_p3(True)
    ch_unpacked, fl_unpacked = _run_e2e_p3(False)
    np.testing.assert_array_equal(ch_packed, ch_unpacked)
    assert fl_packed >= 2 and fl_packed == fl_unpacked

    # 9) Wave-136A fail-closed mismatch guards: sp.packed_tok_pub, sp.wire_version,
    #    unpacked sp.flat_pub_slices, missing tok_ext/cand_feat, and no-wv fallback on wv=8.
    class _MismatchSP:
        def __init__(
            self,
            *,
            packed_attr: bool | None = None,
            wv_attr: int | None = None,
            slices_fn: Any = None,
        ) -> None:
            if packed_attr is not None:
                self.packed_tok_pub = packed_attr
            if wv_attr is not None:
                self.wire_version = wv_attr
            if slices_fn is not None:
                self.flat_pub_slices = slices_fn

    _assert_raises(
        ValueError,
        "packed_tok_pub",
        build_rollout_bucket_jits,
        _DualMext(),
        cfg_v8,
        {},
        (6,),
        8,
        packed_tok_pub=True,
        sp=_MismatchSP(packed_attr=False),
    )
    _assert_raises(
        ValueError,
        "packed_tok_pub",
        build_rollout_bucket_jits,
        _DualMext(),
        cfg_v8,
        {},
        (6,),
        8,
        packed_tok_pub=False,
        sp=_MismatchSP(packed_attr=True),
    )
    _assert_raises(
        ValueError,
        "returned unpacked layout",
        build_rollout_bucket_jits,
        _DualMext(),
        cfg_v8,
        {},
        (6,),
        8,
        packed_tok_pub=True,
        sp=_MismatchSP(slices_fn=lambda b: _mock_soa_flat_part_slices(b, 0, 8)),
    )
    _assert_raises(
        ValueError,
        "wire_version",
        build_rollout_bucket_jits,
        _DualMext(),
        cfg_v8,
        {},
        (6,),
        8,
        packed_tok_pub=True,
        sp=_MismatchSP(packed_attr=True, wv_attr=6),
    )
    _assert_raises(
        ValueError,
        "wire_version",
        resolve_flat_pub_layout,
        _DualMext(),
        6,
        8,
        packed_tok_pub=True,
        sp=_MismatchSP(packed_attr=True, wv_attr=6),
    )
    _assert_raises(
        ValueError,
        "missing tok_ext",
        build_rollout_bucket_jits,
        _DualMext(),
        cfg_v8,
        {},
        (6,),
        8,
        packed_tok_pub=True,
        sp=_MismatchSP(slices_fn=lambda b: _mock_flat_pub_slices_packed(b, 6)),
    )
    assert (
        resolve_flat_pub_layout(
            _DualMext(),
            6,
            8,
            packed_tok_pub=True,
            sp=_MismatchSP(slices_fn=lambda b: _mock_flat_pub_slices_packed(b, 6)),
        )
        is None
    )

    class _V6OnlyPackedMext:
        @staticmethod
        def flat_part_slices(
            b: int, _b_min: int = 0, packed_tok_pub: bool = False
        ) -> dict[str, Any]:
            return (
                _mock_flat_part_slices_packed_end(b, 6)
                if packed_tok_pub
                else _mock_soa_flat_part_slices(b, 0, 6)
            )

    assert resolve_flat_pub_layout(_V6OnlyPackedMext(), 6, 8, packed_tok_pub=True) is None
    assert resolve_flat_pub_layout(_V6OnlyPackedMext(), 6, 6, packed_tok_pub=True) is not None

    for eng_pk, sp_pk in ((True, False), (False, True)):
        _assert_raises(
            ValueError,
            "packed_tok_pub",
            V8SearchEngine,
            cfg=V8SearchConfig(
                cand_ckpt="a.st", opp_ckpt="b.st", wire_version=8, packed_tok_pub=eng_pk
            ),
            mext=_DualMext(),
            eval_pool=_E2EExtPool(),
            sp=_MismatchSP(packed_attr=sp_pk),
            root_actor_fn=lambda *_a: {},
            portfolio_infer_params=("p0",),
            portfolio_rollout_jits=({},),
            pub_splits={},
            rollout_buckets=(),
            wave_cap=8,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=0.0,
            is_cpu=True,
        )


def test_wave148e_fused_group_step_cpp_coalesce_and_dead_work_parity() -> None:
    """Verify Wave-148E-Py: fused-group C++ step, C++ tail coalesce, ply-0 min_bucket, & dead-work kills."""
    buckets = (24, 48, 96, 128, 256)
    wv = 8

    class _SlicesMext:
        @staticmethod
        def flat_part_slices(
            b: int, b_min: int = 0, wire_version: int = 6
        ) -> dict[str, tuple[int, int]]:
            return _mock_soa_flat_part_slices(b, b_min, wire_version)

        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb_list: list[bytes], *_a: Any, K: int, **_kw: Any
        ) -> dict[str, Any]:
            g = len(sb_list)
            worlds = np.zeros((g, K, 4, 37), dtype=np.uint8)
            for r in range(g):
                for k in range(K):
                    worlds[r, k, 0, 0] = (r * 37 + k * 19 + 5) % 251
            return {
                "worlds_4x37": worlds,
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    layouts = {b: resolve_flat_pub_layout(_SlicesMext(), b, wv) for b in buckets}
    pub_splits = {b: (layouts[b].s_ev, layouts[b].tot_w) for b in buckets if layouts[b] is not None}

    class _ExtPool:
        def get_hero_state_bytes_and_actions(
            self, _c: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            n = int(slots.size)
            return [f"W148E_{i:03d}".encode() for i in range(n)], np.tile(
                np.arange(32, dtype=np.int32)[None, :], (n, 1)
            )

    class _BaseCompactPool:
        """Faithful 9-slot compact-mode BeliefSearchPool simulator (legacy path)."""

        def __init__(self) -> None:
            self.num_slots = 9
            self.slots: list[dict[str, Any]] = [{} for _ in range(9)]
            self._flat_pub: list[dict[int, np.ndarray]] = [{} for _ in range(9)]
            self._bucket_cache: list[dict[int, np.ndarray]] = [{} for _ in range(9)]
            self._cfg_buckets: tuple[int, ...] = ()

        def configure_step_defaults(self, bkts: Any, payoff: Any = None) -> None:
            del payoff
            self._cfg_buckets = tuple(int(b) for b in bkts)

        def _get_buf(self, sid: int, b: int, *, compact: bool) -> np.ndarray:
            lay = layouts[b]
            assert lay is not None
            store = self._bucket_cache[sid] if compact else self._flat_pub[sid]
            buf = store.get(b)
            if buf is None:
                buf = np.zeros((lay.tot_w,), dtype=np.uint32)
                store[b] = buf
            return buf

        def _write_rows(self, sid: int, st: dict[str, Any], b: int, *, compact: bool) -> np.ndarray:
            lay = layouts[b]
            assert lay is not None
            buf = self._get_buf(sid, b, compact=compact)
            buf.fill(0)
            n = int(st["n_comp"])
            orig_ids = st["orig_map"][:n]
            for i in range(n):
                o = int(orig_ids[i])
                sig = (
                    int(st["lane_kw"][o]) * 29
                    + int(st["lane_root"][o]) * 13
                    + int(st["lane_cand"][o]) * 5
                    + int(st["ply"]) * 7
                    + 1
                )
                buf[lay.s_tok + i * 2496] = np.uint32(sig & 0xFFFF)
                if lay.s_ext >= 0:
                    buf[lay.s_ext + i * 312] = np.uint32((sig * 3) & 0xFFFF)
                buf[lay.s_ev + i * lay.w_ev] = np.uint32(sig)
                buf[lay.s_db + i * 128] = np.uint32((sig ^ 0xA5A5) & 0xFFFFFFFF)
                buf[lay.s_meta + i] = np.uint32((sig % 17) + 1)
                buf[lay.s_meta + b + i] = np.uint32((sig % 5) + 2)
            if n < b:
                buf[lay.s_meta + b + n : lay.s_meta + 2 * b] = np.uint32(1)
            st["cur_buf"] = buf
            st["cur_b"] = b
            return buf

        def _load_impl(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            *,
            min_bucket: int = 0,
            **kw: Any,
        ) -> int:
            src_kw = np.asarray(kw["src_kw"], dtype=np.int32)
            copy_idx = np.asarray(kw["copy_idx"], dtype=np.int32)
            k_w = int(w_arr.shape[1])
            n_p = int(pair_cand_act_id.size)
            n_l = n_p * k_w
            lane_sig = np.empty((n_l,), dtype=np.int32)
            lane_kw = np.empty((n_l,), dtype=np.int32)
            lane_root = np.empty((n_l,), dtype=np.int32)
            lane_cand = np.empty((n_l,), dtype=np.int32)
            lane_rl = np.empty((n_l,), dtype=np.int32)
            for p_i in range(n_p):
                rl = int(pair_root_local[p_i])
                sl = slice(p_i * k_w, (p_i + 1) * k_w)
                lane_sig[sl] = w_arr[rl, :, 0, 0].astype(np.int32)
                lane_kw[sl] = src_kw[rl]
                lane_root[sl] = (copy_idx[rl] >> 18) & 0xFFF
                lane_cand[sl] = int(pair_cand_act_id[p_i])
                lane_rl[sl] = rl
            # Deliberately stagger latch depths across models so buckets diverge without locking!
            m_tag = int(lane_kw[0] % 3) if n_l > 0 else 0
            tgt_ply = np.where(
                m_tag == 0,
                1 + ((lane_kw + lane_root) % 3),
                np.where(m_tag == 1, 2 + ((lane_kw + lane_cand) % 3), 3 + (lane_root % 3)),
            ).astype(np.int32)
            eff_b = max(int(kw.get("active_bucket", pick_bucket(n_l, buckets))), int(min_bucket))
            st: dict[str, Any] = {
                "active": np.ones((n_l,), dtype=np.uint8),
                "latched": np.zeros((n_l,), dtype=np.uint8),
                "leaf_util": np.zeros((n_l,), dtype=np.float32),
                "n_lanes": n_l,
                "n_comp": n_l,
                "orig_map": np.arange(n_l, dtype=np.int32),
                "lane_sig": lane_sig,
                "lane_kw": lane_kw,
                "lane_root": lane_root,
                "lane_cand": lane_cand,
                "lane_rl": lane_rl,
                "n_roots": len(sb_w),
                "done_roots_emitted": set(),
                "newly_done": [],
                "tgt_ply": tgt_ply,
                "act_acc": np.zeros((n_l,), dtype=np.int64),
                "ply": 0,
                "cur_b": eff_b,
            }
            self.slots[sid] = st
            self._write_rows(sid, st, eff_b, compact=False)
            return n_l

        def load_stage2_wave_ragged(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            return self._load_impl(sid, sb_w, w_arr, pair_root_local, pair_cand_act_id, **kw)

        def pack_slot_flat_pub_u32(self, sid: int, bucket: int) -> np.ndarray:
            st = self.slots[sid]
            if int(bucket) == int(st["cur_b"]):
                return st["cur_buf"]
            return self._write_rows(sid, st, int(bucket), compact=True)

        def pop_finished_roots(self, sid: int) -> np.ndarray:
            st = self.slots[sid]
            out = np.asarray(st["newly_done"], dtype=np.int32)
            st["newly_done"] = []
            return out

        def _advance_slot_only(self, sid: int, acts: np.ndarray) -> tuple[int, int]:
            st = self.slots[sid]
            n_comp = int(st["n_comp"])
            st["ply"] += 1
            ply = int(st["ply"])
            for i in range(n_comp):
                o = int(st["orig_map"][i])
                if st["active"][o] == 0:
                    continue
                st["act_acc"][o] += int(acts[i]) * (ply + 1)
                if ply >= int(st["tgt_ply"][o]):
                    st["active"][o] = 0
                    st["latched"][o] = 1
                    st["leaf_util"][o] = np.float32(
                        0.05 * int(st["lane_cand"][o])
                        + 0.001 * float(st["act_acc"][o] % 97)
                        + 0.002 * float(st["lane_sig"][o] % 31)
                    )
            n_act = int(np.sum(st["active"] > 0))
            n_new_done = 0
            for rl in range(int(st["n_roots"])):
                if rl in st["done_roots_emitted"]:
                    continue
                if not bool(np.any(st["active"][st["lane_rl"] == rl] > 0)):
                    st["done_roots_emitted"].add(rl)
                    st["newly_done"].append(rl)
                    n_new_done += 1
            return n_act, n_new_done

        def _pack_slot_after_advance(self, sid: int, n_act: int, target_b: int) -> int:
            st = self.slots[sid]
            if n_act <= 0:
                return 0
            prev_b = int(st["cur_b"])
            if target_b != prev_b:
                act_orig = np.flatnonzero(st["active"] > 0).astype(np.int32)
                st["orig_map"] = act_orig
                st["n_comp"] = int(act_orig.size)
                self._write_rows(sid, st, target_b, compact=True)
            else:
                self._write_rows(
                    sid, st, prev_b, compact=(st["cur_buf"] is self._bucket_cache[sid].get(prev_b))
                )
            return target_b

        def step_wave_and_pack_pub_fast(
            self,
            sid: int,
            acts: np.ndarray,
            compact_mode: bool = True,
            actions_are_cand_idx: bool = True,
            auto_step_forced: bool = True,
            return_done_roots: bool = False,
        ) -> tuple[int, ...]:
            del compact_mode, actions_are_cand_idx, auto_step_forced
            n_act, n_done = self._advance_slot_only(sid, acts)
            b_next = pick_bucket(n_act, self._cfg_buckets) if n_act > 0 else 0
            b_out = self._pack_slot_after_advance(sid, n_act, b_next)
            return (n_act, b_out, n_done) if return_done_roots else (n_act, b_out)

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    class _Hit1Pool(_BaseCompactPool):
        """Extended mock implementing Wave-145D Hit #1 methods."""

        def __init__(self) -> None:
            super().__init__()
            self.min_bucket_seen: list[int] = []
            self.fused_group_calls = 0
            self.coalesce_calls = 0
            self._coal_cache: dict[int, np.ndarray] = {}

        def load_stage2_wave_ragged(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            *,
            min_bucket: int = 0,
            **kw: Any,
        ) -> int:
            self.min_bucket_seen.append(int(min_bucket))
            return self._load_impl(
                sid, sb_w, w_arr, pair_root_local, pair_cand_act_id, min_bucket=min_bucket, **kw
            )

        def step_fused_group_and_pack_pub_fast(
            self,
            slot_ids: Any,
            actions_2d: np.ndarray,
            actions_are_cand_idx: bool = True,
            auto_step_forced: bool = True,
            lock_unified_bucket: bool = True,
        ) -> dict[str, Any]:
            del actions_are_cand_idx, auto_step_forced
            self.fused_group_calls += 1
            sids = [int(s) for s in slot_ids]
            assert 1 <= len(sids) <= 3
            assert (
                actions_2d.ndim == 2
                and actions_2d.dtype == np.int32
                and actions_2d.flags.c_contiguous
            )
            n_acts: list[int] = []
            n_dones: list[int] = []
            raw_bs: list[int] = []
            for k, sid in enumerate(sids):
                na, nd = self._advance_slot_only(sid, actions_2d[k])
                n_acts.append(na)
                n_dones.append(nd)
                raw_bs.append(pick_bucket(na, self._cfg_buckets) if na > 0 else 0)
            fused_b = max(raw_bs) if any(na > 0 for na in n_acts) else 0
            fused_ok = bool(lock_unified_bucket and fused_b > 0 and all(na > 0 for na in n_acts))
            slot_bs: list[int] = []
            for sid, na, rb in zip(sids, n_acts, raw_bs):
                tgt_b = fused_b if (fused_ok and na > 0) else rb
                slot_bs.append(self._pack_slot_after_advance(sid, na, tgt_b))
            return {
                "n_active": n_acts,
                "slot_bucket": slot_bs,
                "n_newly_done_roots": n_dones,
                "fused_bucket": fused_b,
                "fused_ok": fused_ok,
            }

        def coalesce_slots_flat_pub_u32(self, slot_ids: Any, dst_bucket: int) -> np.ndarray:
            self.coalesce_calls += 1
            dst_lay = layouts[int(dst_bucket)]
            assert dst_lay is not None
            items = []
            for sid in slot_ids:
                st = self.slots[int(sid)]
                src_lay = layouts[int(st["cur_b"])]
                assert src_lay is not None
                items.append((st["cur_buf"], src_lay, int(st["n_comp"])))
            packed = pack_coalesced_flat_pub_u32(items, dst_lay)
            buf = self._coal_cache.get(int(dst_bucket))
            if buf is None or buf.size != packed.size:
                buf = np.empty_like(packed)
                self._coal_cache[int(dst_bucket)] = buf
            buf[:] = packed
            return buf

    def _eval_flat_det(flat_u32: np.ndarray, b_i: int, m_tag: int) -> np.ndarray:
        lay = layouts[b_i]
        assert lay is not None
        tok0 = flat_u32[lay.s_tok : lay.s_tok + b_i * 2496 : 2496].astype(np.int64)
        ev0 = flat_u32[lay.s_ev : lay.s_ev + b_i * lay.w_ev : lay.w_ev].astype(np.int64)
        lc = flat_u32[lay.s_meta + b_i : lay.s_meta + 2 * b_i].astype(np.int64)
        return ((tok0 + ev0 + m_tag * 7) % np.maximum(lc, 1)).astype(np.int32)

    def _mk_single_jits(m_tag: int) -> dict[int, Any]:
        return {b: (lambda _p, fl, _b=b, _m=m_tag: _eval_flat_det(fl, _b, _m)) for b in buckets}

    def _mk_bound_jits(m_tag: int) -> dict[int, Any]:
        return {b: (lambda fl, _b=b, _m=m_tag: _eval_flat_det(fl, _b, _m)) for b in buckets}

    fused_jits_mock = {
        b: (
            lambda f0, f1, f2, _b=b: np.stack(
                [_eval_flat_det(f0, _b, 0), _eval_flat_det(f1, _b, 1), _eval_flat_det(f2, _b, 2)],
                axis=0,
            )
        )
        for b in buckets
    }

    # 1) Fused P=3 group step + ply-0 min_bucket: 0 lifts & bit-exact parity vs legacy _step_slot!
    n_roots = 3
    prep_p3 = {
        "n_hero": n_roots,
        "hero_tok_pad128_u16": np.zeros((n_roots, 39, 128), dtype=np.uint16),
        "hero_events_u32": np.zeros((n_roots, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((n_roots,), dtype=np.int32),
        "hero_desc_bk": np.zeros((n_roots, 32, 16), dtype=np.int8),
        "hero_legal_counts": np.full((n_roots,), 4, dtype=np.int32),
    }

    def _run_p3_case(sp_obj: Any) -> tuple[np.ndarray, V8SearchEngine]:
        cfg_c = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            rollout_ckpts="m0.st,m1.st,m2.st",
            wire_version=wv,
            k_worlds=32,
            shortlist_m=4,
            tau=0.025,
            margin_thr=2.0,
            seq_halving=True,
            max_rollout_ply=8,
            fuse_portfolio_waves=True,
        )
        eng = V8SearchEngine(
            cfg=cfg_c,
            mext=_SlicesMext(),
            eval_pool=_ExtPool(),
            sp=sp_obj,
            root_actor_fn=lambda *_a: {
                "action_logits": np.tile(
                    np.array([[1.1, 1.0, 0.9, 0.8] + [-9.0] * 28], dtype=np.float32),
                    (n_roots, 1),
                ),
                "b1_probs": np.full((n_roots, 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((n_roots, 3, 34), 0.1, dtype=np.float32),
            },
            portfolio_infer_params=("p0", "p1", "p2"),
            portfolio_rollout_jits=(_mk_single_jits(0), _mk_single_jits(1), _mk_single_jits(2)),
            pub_splits=pub_splits,
            rollout_buckets=buckets,
            wave_cap=256,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=0.0,
            is_cpu=True,
            num_slots=9,
            portfolio_bound_jits=(_mk_bound_jits(0), _mk_bound_jits(1), _mk_bound_jits(2)),
            fused_portfolio_jits=fused_jits_mock,
            fuse_portfolio_waves=True,
        )
        try:
            chosen = eng.select_cohort_actions(0, prep_p3)
        finally:
            eng.close()
        return chosen, eng

    sp_hit1 = _Hit1Pool()
    sp_legacy = _BaseCompactPool()
    ch_hit1, eng_hit1 = _run_p3_case(sp_hit1)
    ch_leg, eng_leg = _run_p3_case(sp_legacy)
    np.testing.assert_array_equal(ch_hit1, ch_leg)
    assert eng_hit1._fused_group_step_calls > 0
    assert eng_hit1._fused_group_step_calls == sp_hit1.fused_group_calls
    assert eng_hit1._lift_flat_calls == 0
    assert any(mb > 0 for mb in sp_hit1.min_bucket_seen)
    assert eng_hit1.telemetry.to_dict() == eng_leg.telemetry.to_dict()

    # 2) Tail coalescing uses zero-malloc C++ `coalesce_slots_flat_pub_u32` (0 Python pack calls!).
    def _run_p1_coalesce(sp_obj: Any, *, forbid_py_pack: bool) -> tuple[np.ndarray, V8SearchEngine]:
        cfg_1 = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            wire_version=wv,
            k_worlds=16,
            shortlist_m=4,
            tau=0.025,
            margin_thr=2.0,
            seq_halving=False,
            max_rollout_ply=8,
            fuse_portfolio_waves=False,
        )
        eng = V8SearchEngine(
            cfg=cfg_1,
            mext=_SlicesMext(),
            eval_pool=_ExtPool(),
            sp=sp_obj,
            root_actor_fn=lambda *_a: {
                "action_logits": np.tile(
                    np.array([[1.1, 1.0, 0.9, 0.8] + [-9.0] * 28], dtype=np.float32),
                    (n_roots, 1),
                ),
                "b1_probs": np.full((n_roots, 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((n_roots, 3, 34), 0.1, dtype=np.float32),
            },
            portfolio_infer_params=("p0",),
            portfolio_rollout_jits=(_mk_single_jits(0),),
            pub_splits=pub_splits,
            rollout_buckets=buckets,
            wave_cap=96,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=0.0,
            is_cpu=True,
            num_slots=6,
            portfolio_bound_jits=(_mk_bound_jits(0),),
            fuse_portfolio_waves=False,
        )
        try:
            if forbid_py_pack:
                with patch(
                    "hydra3_v8.search_v8_tpu.pack_coalesced_flat_pub_u32",
                    side_effect=AssertionError("Python pack_coalesced_flat_pub_u32 must not run"),
                ):
                    chosen = eng.select_cohort_actions(0, prep_p3)
            else:
                chosen = eng.select_cohort_actions(0, prep_p3)
        finally:
            eng.close()
        return chosen, eng

    sp_c1 = _Hit1Pool()
    sp_c0 = _BaseCompactPool()
    ch_c1, eng_c1 = _run_p1_coalesce(sp_c1, forbid_py_pack=True)
    ch_c0, eng_c0 = _run_p1_coalesce(sp_c0, forbid_py_pack=False)
    np.testing.assert_array_equal(ch_c1, ch_c0)
    assert eng_c1._cpp_coalesce_calls > 0 and eng_c1._cpp_coalesce_calls == sp_c1.coalesce_calls
    assert eng_c1._tail_coalesced_launches == eng_c0._tail_coalesced_launches > 0

    # 3) Dead-work removal #1: `_gate_cohort_hard_roots` passes `zero_risk_3x34=None` so
    #    `extract_zero_risk_np` runs ONLY on the 2 hard rows instead of all 16 rows (0-bit identical).
    n_h16 = 16
    bf1 = np.uint16(0x3F80)
    tok16 = np.zeros((n_h16, 39, 128), dtype=np.uint16)
    tok16[:, 35, TOK_SEAT_COL_RIICHI] = bf1
    tok16[:, 0, 28] = bf1
    desc16 = np.zeros((n_h16, 32, 16), dtype=np.int8)
    for k_i in range(4):
        desc16[:, k_i, DESC_COL_KIND] = KIND_DISCARD
        desc16[:, k_i, DESC_COL_PRIMARY_FACE] = k_i
    lc16 = np.full((n_h16,), 4, dtype=np.int32)
    lg16 = np.full((n_h16, 32), -9.0, dtype=np.float32)
    lg16[:, 0] = 6.0
    lg16[:, 1] = 0.0
    # Only rows 3 and 11 are hard turns!
    lg16[[3, 11], 0] = 1.1
    lg16[[3, 11], 1] = 1.0
    lg16[[3, 11], 2] = 0.5
    lg16[[3, 11], 3] = 0.2

    zr_batch_sizes: list[int] = []
    orig_ezr = extract_zero_risk_np

    def _spy_ezr(arr: np.ndarray, *a: Any, **kw: Any) -> np.ndarray:
        zr_batch_sizes.append(int(arr.shape[0]))
        return orig_ezr(arr, *a, **kw)

    cfg_zr = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        inject_safe_shortlist=True,
        stratify_defensive=True,
        margin_thr=2.0,
    )
    eng_zr = V8SearchEngine(
        cfg=cfg_zr,
        mext=_SlicesMext(),
        eval_pool=_ExtPool(),
        sp=_BaseCompactPool(),
        root_actor_fn=lambda *_a: {},
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({},),
        pub_splits={},
        rollout_buckets=(),
        wave_cap=64,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=0.0,
        is_cpu=True,
    )
    try:
        with patch("hydra3_v8._runtime.extract_zero_risk_np", side_effect=_spy_ezr):
            ch_zr, gated_zr = eng_zr._gate_cohort_hard_roots(
                0, n_h16, tok16, desc16, lc16, lg16, None, None, None, None
            )
    finally:
        eng_zr.close()
    assert zr_batch_sizes == [2], (
        f"expected extract_zero_risk_np on 2 hard rows, got {zr_batch_sizes}"
    )
    assert gated_zr is not None and gated_zr["h_slots_l"] == [3, 11]
    eff_ref, _, has_ct_ref, cnt_ref = apply_root_agari_and_twin_gate_np(lg16, desc16, lc16, tok16)
    sl_ref, cands_ref, lps_ref, _ = select_hard_turn_shortlists_np(
        eff_ref,
        desc16,
        lc16,
        tok16,
        has_ct_ref,
        cnt_ref,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        inject_safe_shortlist=True,
        stratify_defensive=True,
        zero_risk_3x34=orig_ezr(tok16),
    )
    assert gated_zr["h_slots_l"] == sl_ref and ch_zr.shape == (n_h16,)
    for c_got, c_exp, lp_got, lp_exp in zip(
        gated_zr["h_cands"], cands_ref, gated_zr["h_lps"], lps_ref
    ):
        np.testing.assert_array_equal(c_got, c_exp)
        np.testing.assert_array_equal(lp_got, lp_exp)

    # 4) Dead-work removal #2: `select_v8_final_action_with_anti_gridlock` reuses `res_mp.pi_out`/
    #    `kl_div` when `override_active=True` and preserves <1e-12 exact Boltzmann tilt across all regimes.
    from hydra3_v8.safe_adapt_mp_pikl import select_mp_leakage_pikl_action_np as _orig_mp_pikl

    lp_ag = np.log(np.array([0.45, 0.35, 0.20], dtype=np.float64))
    w_u = np.ones((4,), dtype=np.float64)
    qo_ag = np.zeros((3, 3, 4), dtype=np.float64)
    qo_ag[0, 1, :] = 1.2
    for q_case, eps_v in (
        (np.array([[0.0] * 4, [0.40] * 4, [0.35] * 4], dtype=np.float64), 0.0),
        (np.array([[0.0] * 4, [0.40] * 4, [0.35] * 4], dtype=np.float64), 0.15),
        (np.array([[0.0] * 4, [0.0] * 4, [0.0] * 4], dtype=np.float64), 0.0),
        (np.array([[0.0] * 4, [-0.50] * 4, [-0.20] * 4], dtype=np.float64), 0.0),
    ):
        captured_mp: list[Any] = []

        def _spy_mp(*a: Any, _cap: list[Any] = captured_mp, **kw: Any) -> Any:
            r = _orig_mp_pikl(*a, **kw)
            _cap.append(r)
            return r

        with patch("hydra3_v8.search_v8_tpu.select_mp_leakage_pikl_action_np", side_effect=_spy_mp):
            out_ag = select_v8_final_action_with_anti_gridlock(
                lp_ag,
                q_case,
                w_u,
                tau=0.025,
                q_opps_worlds=qo_ag,
                incumbent_idx=0,
                mp_pikl_tau=0.08,
                mp_pikl_leak_weight=0.20,
                ggse_eps=eps_v,
                root_seed=148001,
            )
        assert len(captured_mp) == 1
        rmp = captured_mp[0]
        if rmp.override_active and eps_v == 0.0:
            assert out_ag.policy is rmp.pi_out
            assert math.isclose(out_ag.kl_div, float(rmp.kl_div), rel_tol=0.0, abs_tol=1.0e-15)
        # Verify exact <1e-12 match to reference continuous FP64 Boltzmann tilt.
        p0_ref = np.exp(lp_ag)
        p0_ref /= np.sum(p0_ref)
        qt = rmp.q_tilde
        logits_ref = np.log(p0_ref) + (qt - float(np.max(qt))) / 0.08
        pi_ref = np.exp(logits_ref - float(np.max(logits_ref)))
        pi_ref /= np.sum(pi_ref)
        if eps_v > 0.0:
            pi_ref = (1.0 - eps_v) * pi_ref + eps_v * p0_ref
            pi_ref /= np.sum(pi_ref)
        kl_ref = max(0.0, float(np.sum(pi_ref * (np.log(pi_ref) - np.log(p0_ref)))))
        assert out_ag.policy is not None
        np.testing.assert_allclose(out_ag.policy, pi_ref, atol=1.0e-12, rtol=1.0e-12)
        assert math.isclose(out_ag.kl_div, kl_ref, rel_tol=1.0e-11, abs_tol=1.0e-12)

    # 5) Live `_mahcu_tpu_ext` contract smoke check.
    ensure_tpu_import_path()
    try:
        import _mahcu_tpu_ext as mext_live  # type: ignore[import-not-found]
    except ImportError:
        return
    if hasattr(mext_live.BeliefSearchPool, "step_fused_group_and_pack_pub_fast"):
        assert hasattr(mext_live.BeliefSearchPool, "coalesce_slots_flat_pub_u32")


def test_wave148e_cpp_coalesce_async_aliasing_and_live_jax_parity() -> None:
    """Verify coal_busy prevents async C++ coalesce aliasing, finally awaits JAX, and live parity."""
    buckets = (32, 64, 128, 256)
    wv = 6

    class _SlicesMext:
        @staticmethod
        def flat_part_slices(
            b: int, b_min: int = 0, wire_version: int = 6
        ) -> dict[str, tuple[int, int]]:
            return _mock_soa_flat_part_slices(b, b_min, wire_version)

        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb_list: list[bytes], *_a: Any, K: int, **_kw: Any
        ) -> dict[str, Any]:
            g = len(sb_list)
            w = np.zeros((g, K, 4, 37), dtype=np.uint8)
            for i in range(g):
                for j in range(K):
                    w[i, j, 0, j % 34] = np.uint8(1)
            return {
                "worlds_4x37": w,
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    mext_s = _SlicesMext()
    layouts = {b: resolve_flat_pub_layout(mext_s, b, wv) for b in buckets}
    pub_splits = {b: (layouts[b].s_ev, layouts[b].tot_w) for b in buckets if layouts[b] is not None}

    class _ExtPool:
        def get_hero_state_bytes_and_actions(
            self, cohort: int, slots_arr: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            del cohort
            n = int(slots_arr.size)
            sb = [bytes([(int(s) + 3) & 0xFF] * 8) for s in slots_arr.tolist()]
            aids = np.tile(np.arange(32, dtype=np.int32), (n, 1))
            return sb, aids

        def get_hero_riichi_snaps(self, cohort: int, slots_arr: np.ndarray) -> None:
            del cohort, slots_arr

    class _AliasDetectPool:
        """6-slot compact pool whose `coalesce_slots_flat_pub_u32` fails if live buffer aliases."""

        def __init__(self, *, enable_cpp_coalesce: bool, live_ids: set[int]) -> None:
            self.num_slots = 6
            self.wire_version = wv
            self.packed_tok_pub = False
            self.slots: list[dict[str, Any]] = [{} for _ in range(6)]
            self._buckets: tuple[int, ...] = buckets
            self._coal_cache: dict[int, np.ndarray] = {}
            self._enable_cpp_coalesce = bool(enable_cpp_coalesce)
            self._live_ids = live_ids
            self.coalesce_calls = 0

        def configure_step_defaults(self, bkts: Any, payoff: Any = None) -> None:
            del payoff
            self._buckets = tuple(int(x) for x in bkts)

        def _write_pub_row(
            self, buf: np.ndarray, lay: Any, b_i: int, row: int, sig: int, ply: int, lc: int
        ) -> None:
            buf[lay.s_tok + row * 2496] = np.uint32((sig * 17 + ply * 13 + 3) & 0xFFFF)
            buf[lay.s_ev + row * lay.w_ev] = np.uint32((sig * 31 + ply * 7 + 5) & 0xFFFF)
            buf[lay.s_meta + row] = np.uint32(ply + 1)
            buf[lay.s_meta + b_i + row] = np.uint32(max(lc, 1))

        def _alloc_zero_buf(self, b_i: int) -> np.ndarray:
            lay = layouts[b_i]
            assert lay is not None
            buf = np.zeros((lay.tot_w,), dtype=np.uint32)
            buf[lay.s_meta + b_i : lay.s_meta + 2 * b_i] = np.uint32(1)
            return buf

        def load_stage2_wave_ragged(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            k_w = int(w_arr.shape[1])
            n_p = int(pair_cand_act_id.size)
            n_l = n_p * k_w
            ab = int(kw.get("active_bucket", 0))
            b_init = ab if ab in layouts else pick_bucket(n_l, self._buckets)
            lay = layouts[b_init]
            assert lay is not None
            sigs = np.empty((n_l,), dtype=np.int32)
            for p_i in range(n_p):
                rl = int(pair_root_local[p_i])
                ca = int(pair_cand_act_id[p_i])
                sb_tag = int(sb_w[rl][0])
                for k_i in range(k_w):
                    sigs[p_i * k_w + k_i] = (
                        (sb_tag * 37 + ca * 13 + k_i * 5 + int(w_arr[rl, k_i, 0, 0])) & 0x7FFF
                    ) + 1
            buf = self._alloc_zero_buf(b_init)
            for i in range(n_l):
                self._write_pub_row(buf, lay, b_init, i, int(sigs[i]), 0, 4)
            self.slots[sid] = {
                "n_l": n_l,
                "active": np.ones((n_l,), dtype=np.uint8),
                "latched": np.zeros((n_l,), dtype=np.uint8),
                "leaf_util": np.zeros((n_l,), dtype=np.float32),
                "sigs": sigs,
                "orig_idx": np.arange(n_l, dtype=np.int32),
                "n_comp": n_l,
                "ply": 0,
                "cur_b": b_init,
                "cur_buf": buf,
                "bkt_bufs": {},
            }
            return n_l

        def pack_slot_flat_pub_u32(self, sid: int, b: int) -> np.ndarray:
            st = self.slots[sid]
            assert int(st["cur_b"]) == int(b)
            return st["cur_buf"]

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            st = self.slots[sid]
            return {
                "active": st["active"],
                "latched": st["latched"],
                "leaf_util": st["leaf_util"],
            }

        def eval_open_leaves_vgrp(self, sid: int, payoff: Any = None) -> int:
            del payoff
            st = self.slots[sid]
            act_m = st["active"] > 0
            st["leaf_util"][act_m] = np.float32(0.05) * (st["sigs"][act_m] % 11)
            return int(np.sum(act_m))

        def step_wave_and_pack_pub_fast(
            self,
            sid: int,
            acts: np.ndarray,
            compact_mode: bool = True,
            actions_are_cand_idx: bool = True,
            auto_step_forced: bool = True,
            return_done_roots: bool = False,
        ) -> tuple[int, int, int] | tuple[int, int]:
            del compact_mode, actions_are_cand_idx, auto_step_forced
            st = self.slots[sid]
            n_comp = int(st["n_comp"])
            st["ply"] += 1
            ply = int(st["ply"])
            lay_cur = layouts[int(st["cur_b"])]
            assert lay_cur is not None
            na = 0
            for i in range(n_comp):
                orig = int(st["orig_idx"][i])
                if st["active"][orig] == 0:
                    continue
                act_i = int(acts[i])
                st["sigs"][orig] = ((int(st["sigs"][orig]) * 29 + act_i * 19 + ply) & 0x7FFF) + 1
                # Drop enough lanes on ply 1 so every slot shrinks into tail-coalescing range.
                if ply >= 5 or (ply == 1 and (orig % 3 == 0)):
                    st["active"][orig] = 0
                    st["latched"][orig] = 1
                    st["leaf_util"][orig] = np.float32(
                        ((int(st["sigs"][orig]) % 97) - 48) * 0.01 + 0.03 * act_i
                    )
                else:
                    na += 1
                    self._write_pub_row(
                        st["cur_buf"], lay_cur, int(st["cur_b"]), i, int(st["sigs"][orig]), ply, 4
                    )
            if na <= 0:
                st["n_comp"] = 0
                return (0, 0, 0) if return_done_roots else (0, 0)
            b_next = pick_bucket(na, self._buckets)
            if b_next != int(st["cur_b"]):
                buf_d = st["bkt_bufs"].get(b_next)
                if buf_d is None:
                    buf_d = self._alloc_zero_buf(b_next)
                    st["bkt_bufs"][b_next] = buf_d
                else:
                    buf_d.fill(0)
                    buf_d[layouts[b_next].s_meta + b_next : layouts[b_next].s_meta + 2 * b_next] = (
                        np.uint32(1)
                    )
                lay_d = layouts[b_next]
                assert lay_d is not None
                new_orig: list[int] = []
                w_i = 0
                for i in range(n_comp):
                    orig = int(st["orig_idx"][i])
                    if st["active"][orig] != 0:
                        new_orig.append(orig)
                        self._write_pub_row(
                            buf_d, lay_d, b_next, w_i, int(st["sigs"][orig]), ply, 4
                        )
                        w_i += 1
                st["orig_idx"][:w_i] = np.asarray(new_orig, dtype=np.int32)
                st["n_comp"] = w_i
                st["cur_b"] = b_next
                st["cur_buf"] = buf_d
            return (na, b_next, 0) if return_done_roots else (na, b_next)

        def __getattr__(self, name: str) -> Any:
            if name == "coalesce_slots_flat_pub_u32" and self._enable_cpp_coalesce:
                return self._coalesce_impl
            raise AttributeError(name)

        def _coalesce_impl(self, slot_ids: Any, dst_bucket: int) -> np.ndarray:
            self.coalesce_calls += 1
            b_d = int(dst_bucket)
            buf = self._coal_cache.get(b_d)
            if buf is not None:
                assert id(buf) not in self._live_ids, (
                    f"Async aliasing bug: coalesce_slots_flat_pub_u32 overwrote live "
                    f"in-flight buffer for dst_bucket={b_d}"
                )
            dst_lay = layouts[b_d]
            assert dst_lay is not None
            items = []
            for sid in slot_ids:
                st = self.slots[int(sid)]
                src_lay = layouts[int(st["cur_b"])]
                assert src_lay is not None
                items.append((st["cur_buf"], src_lay, int(st["n_comp"])))
            packed = pack_coalesced_flat_pub_u32(items, dst_lay)
            if buf is None or buf.size != packed.size:
                buf = np.empty_like(packed)
                self._coal_cache[b_d] = buf
            buf[:] = packed
            return buf

    def _eval_flat_det(flat_u32: np.ndarray, b_i: int, m_tag: int) -> np.ndarray:
        lay = layouts[b_i]
        assert lay is not None
        tok0 = flat_u32[lay.s_tok : lay.s_tok + b_i * 2496 : 2496].astype(np.int64)
        ev0 = flat_u32[lay.s_ev : lay.s_ev + b_i * lay.w_ev : lay.w_ev].astype(np.int64)
        lc = flat_u32[lay.s_meta + b_i : lay.s_meta + 2 * b_i].astype(np.int64)
        return ((tok0 + ev0 + m_tag * 7) % np.maximum(lc, 1)).astype(np.int32)

    class _DeferredFlatArray:
        """Holds a live zero-copy ref to `flat_u32` until dequeued (`np.asarray`), mirroring async PJRT."""

        def __init__(
            self,
            flat_ref: np.ndarray,
            b_i: int,
            m_tag: int,
            live_ids: set[int],
            *,
            ready_log: list[int] | None = None,
        ) -> None:
            self._ref = flat_ref
            self._b = b_i
            self._m = m_tag
            self._live_ids = live_ids
            self._buf_id = id(flat_ref)
            self._live_ids.add(self._buf_id)
            self._ready_log = ready_log
            self._done = False

        def block_until_ready(self) -> Any:
            if self._ready_log is not None:
                self._ready_log.append(self._buf_id)
            self._live_ids.discard(self._buf_id)
            self._done = True
            return self

        def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
            del copy
            out = _eval_flat_det(self._ref, self._b, self._m)
            self._live_ids.discard(self._buf_id)
            self._done = True
            return out.astype(dtype, copy=False) if dtype is not None else out

    # 1) Deterministic mock async-aliasing test: P=2 models (fuse_portfolio_waves=False) coalesce
    #    back-to-back into the SAME `b_coal=64` while the first zero-copy unit is still in flight.
    n_roots_m = 6
    prep_m = {
        "n_hero": n_roots_m,
        "hero_tok_pad128_u16": np.zeros((n_roots_m, 39, 128), dtype=np.uint16),
        "hero_events_u32": np.zeros((n_roots_m, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((n_roots_m,), dtype=np.int32),
        "hero_desc_bk": np.zeros((n_roots_m, 32, 16), dtype=np.int8),
        "hero_legal_counts": np.full((n_roots_m,), 4, dtype=np.int32),
    }

    def _run_alias_mock(enable_cpp_coalesce: bool) -> tuple[np.ndarray, V8SearchEngine]:
        live_ids: set[int] = set()
        sp_m = _AliasDetectPool(enable_cpp_coalesce=enable_cpp_coalesce, live_ids=live_ids)
        bound_jits = tuple(
            {
                b: (lambda fl, _b=b, _m=m_t, _li=live_ids: _DeferredFlatArray(fl, _b, _m, _li))
                for b in buckets
            }
            for m_t in range(2)
        )
        single_jits = tuple(
            {
                b: (lambda _p, fl, _b=b, _m=m_t, _li=live_ids: _DeferredFlatArray(fl, _b, _m, _li))
                for b in buckets
            }
            for m_t in range(2)
        )
        cfg_m = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            rollout_ckpts="m0.st,m1.st",
            wire_version=wv,
            k_worlds=16,
            shortlist_m=4,
            tau=0.025,
            margin_thr=2.0,
            seq_halving=False,
            max_rollout_ply=6,
            fuse_portfolio_waves=False,
        )
        eng = V8SearchEngine(
            cfg=cfg_m,
            mext=_SlicesMext(),
            eval_pool=_ExtPool(),
            sp=sp_m,
            root_actor_fn=lambda *_a: {
                "action_logits": np.tile(
                    np.array([[1.1, 1.0, 0.9, 0.8] + [-9.0] * 28], dtype=np.float32),
                    (n_roots_m, 1),
                ),
                "b1_probs": np.full((n_roots_m, 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((n_roots_m, 3, 34), 0.1, dtype=np.float32),
            },
            portfolio_infer_params=("p0", "p1"),
            portfolio_rollout_jits=single_jits,
            pub_splits=pub_splits,
            rollout_buckets=buckets,
            wave_cap=64,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=0.0,
            is_cpu=True,
            num_slots=6,
            portfolio_bound_jits=bound_jits,
            fuse_portfolio_waves=False,
        )
        try:
            ch = eng.select_cohort_actions(0, prep_m)
        finally:
            eng.close()
        assert not live_ids, f"deferred futures leaked without collection: {live_ids}"
        return ch, eng

    ch_cpp, eng_cpp = _run_alias_mock(True)
    ch_py, eng_py = _run_alias_mock(False)
    np.testing.assert_array_equal(ch_cpp, ch_py)
    assert eng_cpp.telemetry.to_dict() == eng_py.telemetry.to_dict()
    assert eng_cpp._cpp_coalesce_calls > 0
    assert eng_cpp._cpp_coalesce_busy_fallbacks > 0
    assert eng_cpp._tail_coalesced_launches == eng_py._tail_coalesced_launches > 0

    # 2) Exception teardown test: `_run_wave_scheduler` `finally:` calls `block_until_ready()` on
    #    remaining in-flight JAX arrays when a mid-loop error aborts stepping.
    ready_log: list[int] = []
    live_abort: set[int] = set()
    sp_abort = _AliasDetectPool(enable_cpp_coalesce=True, live_ids=live_abort)
    orig_step_fast = sp_abort.step_wave_and_pack_pub_fast
    step_cnt = [0]

    def _boom_step(*a: Any, **kw: Any) -> Any:
        step_cnt[0] += 1
        if step_cnt[0] == 2:
            raise RuntimeError("simulated mid-scheduler failure")
        return orig_step_fast(*a, **kw)

    sp_abort.step_wave_and_pack_pub_fast = _boom_step  # type: ignore[method-assign]
    bound_abort = tuple(
        {
            b: (
                lambda fl, _b=b, _m=m_t: _DeferredFlatArray(
                    fl, _b, _m, live_abort, ready_log=ready_log
                )
            )
            for b in buckets
        }
        for m_t in range(2)
    )
    single_abort = tuple(
        {
            b: (
                lambda _p, fl, _b=b, _m=m_t: _DeferredFlatArray(
                    fl, _b, _m, live_abort, ready_log=ready_log
                )
            )
            for b in buckets
        }
        for m_t in range(2)
    )
    cfg_ab = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        rollout_ckpts="m0.st,m1.st",
        wire_version=wv,
        k_worlds=16,
        shortlist_m=4,
        tau=0.025,
        margin_thr=2.0,
        seq_halving=False,
        max_rollout_ply=6,
        fuse_portfolio_waves=False,
    )
    eng_ab = V8SearchEngine(
        cfg=cfg_ab,
        mext=_SlicesMext(),
        eval_pool=_ExtPool(),
        sp=sp_abort,
        root_actor_fn=lambda *_a: {
            "action_logits": np.tile(
                np.array([[1.1, 1.0, 0.9, 0.8] + [-9.0] * 28], dtype=np.float32),
                (n_roots_m, 1),
            ),
            "b1_probs": np.full((n_roots_m, 4, 37), 0.25, dtype=np.float32),
            "b2_wait_probs": np.full((n_roots_m, 3, 34), 0.1, dtype=np.float32),
        },
        portfolio_infer_params=("p0", "p1"),
        portfolio_rollout_jits=single_abort,
        pub_splits=pub_splits,
        rollout_buckets=buckets,
        wave_cap=64,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=0.0,
        is_cpu=True,
        num_slots=6,
        portfolio_bound_jits=bound_abort,
        fuse_portfolio_waves=False,
    )
    try:
        try:
            eng_ab.select_cohort_actions(0, prep_m)
            raise AssertionError("expected RuntimeError from simulated mid-scheduler failure")
        except RuntimeError as exc:
            assert "simulated mid-scheduler failure" in str(exc)
    finally:
        eng_ab.close()
    assert len(ready_log) >= 1, "finally: must call block_until_ready() on remaining in-flight ops"
    assert not live_abort

    # 3) Live `@jax.jit` + real C++ `BeliefSearchPool` parity test with back-to-back same-bucket
    #    coalesced launches across BOTH unpacked (wv=6) and packed (wv=8, packed_tok_pub=True).
    ensure_tpu_import_path()
    try:
        import _mahcu_tpu_ext as mext_live  # type: ignore[import-not-found]
        import jax
        import jax.numpy as jnp
    except ImportError:
        return
    if (not hasattr(mext_live.BeliefSearchPool, "coalesce_slots_flat_pub_u32")) or (
        not Path("mahcu/assets").is_dir()
    ):
        return

    class _HideCppCoalesceProxy:
        """Transparent proxy hiding `coalesce_slots_flat_pub_u32` for exact Python reference."""

        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def __getattr__(self, name: str) -> Any:
            if name == "coalesce_slots_flat_pub_u32":
                raise AttributeError(name)
            return getattr(self._inner, name)

    class _UnwrapMextProxy:
        """Forwards `mext_live` calls while unwrapping `_HideCppCoalesceProxy` for C++ samplers."""

        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def sample_conserved_worlds_b1_b2_batch(self, sp: Any, *a: Any, **kw: Any) -> Any:
            return self._inner.sample_conserved_worlds_b1_b2_batch(
                getattr(sp, "_inner", sp), *a, **kw
            )

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    mext_unwrap = _UnwrapMextProxy(mext_live)

    live_buckets = (32, 64, 128, 256)

    def _run_live_pair(live_wv: int, live_packed: bool) -> None:
        ep_live = mext_live.ExtEvalPool(
            tables_dir="mahcu/assets",
            batch_per_cohort=32,
            num_cohorts=1,
            num_threads=4,
            opp_type="v72",
            hero_wire_version=live_wv,
            opp_wire_version=6,
        )
        ep_live.reset_ext_eval(
            seed=91042 + live_wv,
            total_games=32,
            bidirectional=True,
            indep_dir_seeds=False,
            use_aivat=False,
            opp_type="v72",
        )
        prep_live = ep_live.prepare_cohort_initial(0, (32,), (32,))
        while int(prep_live["n_hero"]) < 8:
            nh = int(prep_live["n_hero"])
            no = int(prep_live["n_opp"])
            prep_live = ep_live.step_and_prepare_cohort(
                0,
                np.zeros((nh,), dtype=np.int32),
                np.zeros((no,), dtype=np.int32),
                (32,),
                (32,),
            )
        nh_live = int(prep_live["n_hero"])
        lc_live = np.asarray(prep_live["hero_legal_counts"][:nh_live], dtype=np.int32)
        logits_live = np.full((nh_live, 32), -9.0, dtype=np.float32)
        for i_r in range(nh_live):
            m_ok = max(1, min(4, int(lc_live[i_r])))
            for j_c in range(m_ok):
                logits_live[i_r, j_c] = np.float32(1.1 - 0.04 * j_c)

        sp_ref = create_belief_search_pool(
            mext_live,
            "mahcu/assets",
            batch_size=256,
            num_threads=4,
            wire_version=live_wv,
            num_slots=6,
            packed_tok_pub=live_packed,
        )
        sp_fast = create_belief_search_pool(
            mext_live,
            "mahcu/assets",
            batch_size=256,
            num_threads=4,
            wire_version=live_wv,
            num_slots=6,
            packed_tok_pub=live_packed,
        )
        live_splits: dict[int, tuple[int, int]] = {}
        live_lays: dict[int, Any] = {}
        for b_i in live_buckets:
            lay_i = resolve_flat_pub_layout(
                mext_live, b_i, live_wv, packed_tok_pub=live_packed, sp=sp_fast
            )
            assert lay_i is not None
            live_lays[b_i] = lay_i
            live_splits[b_i] = (lay_i.s_ev, lay_i.tot_w)

        def _make_jax_bound_jits(m_tag: int) -> dict[int, Any]:
            out_d: dict[int, Any] = {}
            for b_i in live_buckets:
                lay_i = live_lays[b_i]
                s_ev = int(lay_i.s_ev)
                w_ev = int(lay_i.w_ev)
                s_lc = int(lay_i.s_meta + b_i)

                @jax.jit
                def _fn(
                    flat_u32: Any,
                    _b: int = b_i,
                    _sev: int = s_ev,
                    _wev: int = w_ev,
                    _slc: int = s_lc,
                    _m: int = m_tag,
                ) -> Any:
                    ev_mat = flat_u32[_sev : _sev + _b * _wev].reshape(_b, _wev)
                    lc_v = jnp.maximum(flat_u32[_slc : _slc + _b].astype(jnp.int32), 1)
                    # Lightweight loop keeps async CPU PJRT compute busy briefly so back-to-back
                    # same-bucket coalesced launches overlap in flight.
                    acc0 = jnp.sum(ev_mat.astype(jnp.uint32), axis=1) + jnp.uint32(_m * 13 + 7)
                    acc = jax.lax.fori_loop(
                        0,
                        16,
                        lambda k, v: v * jnp.uint32(1664525) + jnp.uint32(1013904223 + k),
                        acc0,
                    )
                    return (acc % lc_v.astype(jnp.uint32)).astype(jnp.int32)

                out_d[b_i] = _fn
            return out_d

        jax_bound = (_make_jax_bound_jits(0), _make_jax_bound_jits(1))
        jax_single = tuple(
            {b_i: (lambda _p, fl, _f=fn: _f(fl)) for b_i, fn in bj.items()} for bj in jax_bound
        )

        def _run_live(sp_obj: Any) -> tuple[np.ndarray, V8SearchEngine]:
            cfg_l = V8SearchConfig(
                cand_ckpt="a.st",
                opp_ckpt="b.st",
                rollout_ckpts="m0.st,m1.st",
                wire_version=live_wv,
                packed_tok_pub=live_packed,
                k_worlds=8,
                shortlist_m=4,
                tau=0.025,
                margin_thr=2.0,
                seq_halving=False,
                max_rollout_ply=200,
                fuse_portfolio_waves=False,
                seed=91042,
            )
            eng = V8SearchEngine(
                cfg=cfg_l,
                mext=mext_unwrap,
                eval_pool=ep_live,
                sp=sp_obj,
                root_actor_fn=lambda *_a: {
                    "action_logits": logits_live,
                    "b1_probs": np.full((nh_live, 4, 37), 0.25, dtype=np.float32),
                    "b2_wait_probs": np.full((nh_live, 3, 34), 0.1, dtype=np.float32),
                },
                portfolio_infer_params=("p0", "p1"),
                portfolio_rollout_jits=jax_single,
                pub_splits=live_splits,
                rollout_buckets=live_buckets,
                wave_cap=64,
                u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
                sharding=None,
                b2_logit_bias=0.0,
                is_cpu=True,
                num_slots=6,
                portfolio_bound_jits=jax_bound,
                fuse_portfolio_waves=False,
                packed_tok_pub=live_packed,
            )
            try:
                ch = eng.select_cohort_actions(0, prep_live)
            finally:
                eng.close()
            return ch, eng

        ch_l_fast, eng_l_fast = _run_live(sp_fast)
        ch_l_ref, eng_l_ref = _run_live(_HideCppCoalesceProxy(sp_ref))
        np.testing.assert_array_equal(ch_l_fast, ch_l_ref)
        assert eng_l_fast.telemetry.to_dict() == eng_l_ref.telemetry.to_dict()
        assert eng_l_fast._cpp_coalesce_calls > 0
        assert eng_l_fast._cpp_coalesce_busy_fallbacks > 0
        assert eng_l_fast._tail_coalesced_launches == eng_l_ref._tail_coalesced_launches > 0

    for live_wv, live_packed in ((6, False), (8, True)):
        _run_live_pair(live_wv, live_packed)


def test_wave148g_cpp_search_select_batch_wiring_and_parity() -> None:
    """Verify Wave-148G-Py C++ batch halving/final wiring, Mode-B routing, env toggle, & live parity."""
    from hydra3_v8.search_v8_tpu import _select_halving_survivors_np, paired_crn_se_vs_prior_np

    class _MockCppSelectMext:
        """Reference mock implementing the exact Wave-148G nanobind batch signatures."""

        def __init__(self, *, force_sentinel_root: int | None = None) -> None:
            self.halving_calls: list[dict[str, Any]] = []
            self.final_calls: list[dict[str, Any]] = []
            self._force_sentinel_root = force_sentinel_root

        def select_halving_survivors_batch_f64(
            self,
            log_pi: np.ndarray,
            q_acc: np.ndarray,
            weights: np.ndarray,
            surv_in: np.ndarray,
            surv_cnt: np.ndarray,
            k_used: np.ndarray,
            *,
            q_opps_acc: np.ndarray | None = None,
            cv_mean: np.ndarray | None = None,
            cv_worlds: np.ndarray | None = None,
            tau: float = 0.025,
            prior_kl_floor: float = 0.0,
            mp_pikl_leak_weight: float = 0.0,
            margin_gate_tau_m: float = -1.0,
            keep_k: int = 2,
            pin_incumbent: bool = False,
            num_threads: int = 0,
        ) -> tuple[np.ndarray, np.ndarray]:
            assert log_pi.dtype == np.float64 and log_pi.flags.c_contiguous
            assert q_acc.dtype == np.float64 and q_acc.flags.c_contiguous
            assert weights.dtype == np.float64 and weights.flags.c_contiguous
            assert surv_in.dtype == np.int32 and surv_cnt.dtype == np.int32
            assert k_used.dtype == np.int32 and num_threads >= 0
            assert prior_kl_floor == 0.0, "h_lps is already floored; must pass prior_kl_floor=0.0"
            g_cnt, m_max = log_pi.shape
            self.halving_calls.append(
                {
                    "G": g_cnt,
                    "M_max": m_max,
                    "tau": tau,
                    "mp_leak": mp_pikl_leak_weight,
                    "mg_tau": margin_gate_tau_m,
                    "keep_k": keep_k,
                    "pin_incumbent": pin_incumbent,
                    "has_q_opps": q_opps_acc is not None,
                    "has_cv": cv_mean is not None and cv_worlds is not None,
                }
            )
            surv_out = np.full((g_cnt, m_max), -1, dtype=np.int32)
            cnt_out = np.zeros((g_cnt,), dtype=np.int32)
            for i in range(g_cnt):
                ns = int(surv_cnt[i])
                ku = int(k_used[i])
                s = surv_in[i, :ns].copy()
                wc = weights[i, :ku]
                if float(np.sum(wc)) <= 0.0:
                    wc = np.ones((ku,), dtype=np.float64)
                if cv_mean is not None and cv_worlds is not None:
                    ds = select_v8_search_action(
                        log_pi[i, s],
                        q_acc[i, s, :ku],
                        wc,
                        tau,
                        ctrl_bank_mean=cv_mean[i, s],
                        ctrl_worlds=cv_worlds[i, s, :ku],
                    )
                else:
                    ds = select_v8_search_action(log_pi[i, s], q_acc[i, s, :ku], wc, tau)
                qow = None if q_opps_acc is None else q_opps_acc[i][:, s, :ku]
                nxt = _select_halving_survivors_np(
                    s,
                    ds.scores,
                    keep_k,
                    pin_incumbent=pin_incumbent,
                    q_opps_w=qow,
                    w_c=wc if qow is not None else None,
                    mp_pikl_leak_weight=mp_pikl_leak_weight,
                    margin_gate_tau_m=margin_gate_tau_m,
                )
                surv_out[i, : nxt.size] = nxt
                cnt_out[i] = int(nxt.size)
            return surv_out, cnt_out

        def select_final_actions_batch_f64(
            self,
            log_pi: np.ndarray,
            q_acc: np.ndarray,
            weights: np.ndarray,
            surv_in: np.ndarray,
            surv_cnt: np.ndarray,
            k_used: np.ndarray,
            *,
            q_opps_acc: np.ndarray | None = None,
            cv_mean: np.ndarray | None = None,
            cv_worlds: np.ndarray | None = None,
            root_seeds: np.ndarray | None = None,
            tau: float = 0.025,
            prior_kl_floor: float = 0.0,
            mp_pikl_tau: float = 0.0,
            mp_pikl_leak_weight: float = 0.0,
            margin_gate_tau_m: float = -1.0,
            ggse_eps: float = 0.0,
            mp_pikl_deterministic: bool = False,
            num_threads: int = 0,
        ) -> dict[str, np.ndarray]:
            assert log_pi.dtype == np.float64 and q_acc.dtype == np.float64
            assert prior_kl_floor == 0.0 and num_threads >= 0
            g_cnt = int(log_pi.shape[0])
            self.final_calls.append(
                {
                    "G": g_cnt,
                    "tau": tau,
                    "mp_tau": mp_pikl_tau,
                    "mp_leak": mp_pikl_leak_weight,
                    "mg_tau": margin_gate_tau_m,
                    "ggse_eps": ggse_eps,
                    "mp_det": mp_pikl_deterministic,
                    "has_q_opps": q_opps_acc is not None,
                    "has_cv": cv_mean is not None and cv_worlds is not None,
                    "has_seeds": root_seeds is not None,
                }
            )
            pos = np.full((g_cnt,), -1, dtype=np.int32)
            ess = np.zeros((g_cnt,), dtype=np.float64)
            jen = np.zeros((g_cnt,), dtype=np.float64)
            se = np.zeros((g_cnt,), dtype=np.float64)
            kl = np.zeros((g_cnt,), dtype=np.float64)
            lk = np.zeros((g_cnt,), dtype=np.float64)
            blk = np.zeros((g_cnt,), dtype=np.uint8)
            flp = np.zeros((g_cnt,), dtype=np.uint8)
            for i in range(g_cnt):
                if self._force_sentinel_root is not None and i == self._force_sentinel_root:
                    continue
                ns = int(surv_cnt[i])
                ku = int(k_used[i])
                s = surv_in[i, :ns]
                wg = weights[i, :ku]
                inc_m = np.flatnonzero(s == 0)
                inc_loc = int(inc_m[0]) if inc_m.size > 0 else None
                rs_i = (
                    None
                    if (root_seeds is None or (mp_pikl_deterministic and mp_pikl_tau > 0.0))
                    else int(root_seeds[i])
                )
                sel = select_v8_final_action_with_anti_gridlock(
                    log_pi[i, s],
                    q_acc[i, s, :ku],
                    wg,
                    tau,
                    q_opps_worlds=None if q_opps_acc is None else q_opps_acc[i][:, s, :ku],
                    incumbent_idx=inc_loc,
                    mp_pikl_tau=mp_pikl_tau,
                    mp_pikl_leak_weight=mp_pikl_leak_weight,
                    margin_gate_tau_m=margin_gate_tau_m,
                    ggse_eps=ggse_eps,
                    root_seed=rs_i,
                    ctrl_bank_mean=None if cv_mean is None else cv_mean[i, s],
                    ctrl_worlds=None if cv_worlds is None else cv_worlds[i, s, :ku],
                )
                bg = int(s[sel.chosen_m])
                pos[i] = bg
                ess[i] = sel.decision.ess_ratio
                jen[i] = sel.decision.jensen_gap
                se[i] = paired_crn_se_vs_prior_np(
                    q_acc[i, :, :ku],
                    bg,
                    wg,
                    ctrl_worlds_g=None if cv_worlds is None else cv_worlds[i, :, :ku],
                )
                kl[i] = sel.kl_div
                lk[i] = sel.chosen_leakage
                blk[i] = 1 if sel.margin_gate_blocked else 0
                flp[i] = 1 if sel.stoch_flipped else 0
            return {
                "chosen_cand_pos": pos,
                "ess_ratio": ess,
                "jensen_gap": jen,
                "crn_se": se,
                "kl_div": kl,
                "chosen_leakage": lk,
                "margin_blocked": blk,
                "stoch_flipped": flp,
            }

    class _ZeroPlyLeaf4Pool:
        """Immediate-latch pool providing deterministic leaf_util & leaf_util4 (exercises S1->S2)."""

        def __init__(self, *, inject_nan_opp: bool = False) -> None:
            self.num_slots = 4
            self.slots: list[dict[str, Any]] = [{} for _ in range(4)]
            self._inject_nan_opp = inject_nan_opp

        def load_stage2_wave_ragged(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            k_w = int(w_arr.shape[1])
            n_p = int(pair_cand_act_id.size)
            n_l = n_p * k_w
            src_kw = np.asarray(kw["src_kw"], dtype=np.int32)
            lu = np.empty((n_l,), dtype=np.float32)
            lu4 = np.zeros((n_l, 4), dtype=np.float32)
            for p_i in range(n_p):
                rl = int(pair_root_local[p_i])
                ca = int(pair_cand_act_id[p_i])
                tag = int(sb_w[rl][0])
                for k_i in range(k_w):
                    skw = int(src_kw[rl, k_i])
                    base = 0.08 * math.sin(0.37 * tag + 0.71 * ca + 0.19 * skw) + 0.05 * (ca % 4)
                    idx = p_i * k_w + k_i
                    lu[idx] = np.float32(base)
                    lu4[idx, 0] = np.float32(base)
                    lu4[idx, 1] = np.float32(0.12 * ca + 0.02 * (skw % 5))
                    lu4[idx, 2] = np.float32(-0.04 * ca + 0.01 * (tag % 3))
                    lu4[idx, 3] = np.float32(0.06 * ((ca + 1) % 3))
            if self._inject_nan_opp and n_l > 0:
                lu4[0, 1] = np.float32(np.nan)
            self.slots[sid] = {
                "active": np.zeros((n_l,), dtype=np.uint8),
                "latched": np.ones((n_l,), dtype=np.uint8),
                "leaf_util": lu,
                "leaf_util4": lu4,
                "root_seat": np.zeros((n_l,), dtype=np.int32),
            }
            return 0

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            if not self.slots[sid]:
                return {
                    "active": np.zeros((1,), dtype=np.uint8),
                    "latched": np.ones((1,), dtype=np.uint8),
                    "leaf_util": np.zeros((1,), dtype=np.float32),
                    "leaf_util4": np.zeros((1, 4), dtype=np.float32),
                }
            return self.slots[sid]

        def pop_finished_roots(self, sid: int) -> np.ndarray:
            del sid
            return np.zeros((0,), dtype=np.int32)

    # 1) Mode-B heterogeneous batch (3 jobs x 2 roots = 6 roots, K=32, M=4, seq_halving=True):
    #    Job 0 = god_eq + residual CV, Job 1 = mp_pikl det=True + leakage, Job 2 = margin_gate.
    rng = np.random.default_rng(14807)
    n_h = 6
    k_w = 32
    cfg0 = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=k_w,
        shortlist_m=4,
        tau=0.025,
        seq_halving=True,
        prior_kl_floor=-6.0,
    )
    cfg1 = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=k_w,
        shortlist_m=4,
        tau=0.025,
        seq_halving=True,
        mp_pikl_tau=0.08,
        mp_pikl_leak_weight=0.25,
        mp_pikl_deterministic=True,
        prior_kl_floor=-6.0,
    )
    cfg2 = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=k_w,
        shortlist_m=4,
        tau=0.025,
        seq_halving=True,
        margin_gate_tau_m=0.18,
        ggse_eps=0.0,
        prior_kl_floor=-6.0,
    )
    sb_list = [bytes([10 + g] * 8) for g in range(n_h)]
    aids = np.tile(np.arange(32, dtype=np.int32), (n_h, 1))
    h_cands = [np.array([0, 1, 2, 3], dtype=np.int32) for _ in range(n_h)]
    h_lps = [
        np.log(np.array([0.42, 0.28, 0.18, 0.12], dtype=np.float64) + 0.01 * g) for g in range(n_h)
    ]
    worlds = np.zeros((n_h, k_w, 4, 37), dtype=np.uint8)
    wv_arr = np.ones((n_h, k_w), dtype=np.uint8)
    weights = rng.uniform(0.5, 1.5, size=(n_h, k_w)).astype(np.float64)
    is_s4w = np.zeros((n_h,), dtype=np.bool_)
    copy_ids = np.arange(100, 100 + n_h, dtype=np.int32)
    cv_mean_list: list[np.ndarray | None] = [
        rng.normal(0.0, 0.05, size=(4,)).astype(np.float64),
        rng.normal(0.0, 0.05, size=(4,)).astype(np.float64),
        None,
        None,
        None,
        None,
    ]
    cv_sel_list: list[np.ndarray | None] = [
        rng.normal(0.0, 0.05, size=(4, k_w)).astype(np.float64),
        rng.normal(0.0, 0.05, size=(4, k_w)).astype(np.float64),
        None,
        None,
        None,
        None,
    ]
    r_jids = [0, 0, 1, 1, 2, 2]
    r_cfgs = [cfg0, cfg0, cfg1, cfg1, cfg2, cfg2]
    r_seeds = [91000] * n_h

    def _run_mode_b(
        mext_obj: Any, *, disable_env: bool, inject_nan_opp: bool = False
    ) -> tuple[list[int | None], dict[int, dict[str, Any]], V8SearchEngine]:
        tels = {0: V8SearchTelemetry(), 1: V8SearchTelemetry(), 2: V8SearchTelemetry()}
        eng = V8SearchEngine(
            cfg=cfg0,
            mext=mext_obj,
            eval_pool=object(),
            sp=_ZeroPlyLeaf4Pool(inject_nan_opp=inject_nan_opp),
            root_actor_fn=lambda *_a: {},
            portfolio_infer_params=("p0",),
            portfolio_rollout_jits=({32: lambda *_a: np.zeros((32,), dtype=np.int32)},),
            pub_splits={32: (32, 64)},
            rollout_buckets=(32, 64, 128),
            wave_cap=128,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=0.0,
            is_cpu=True,
            num_slots=4,
            telemetry_by_job=tels,
            vc_to_cfg={0: cfg0, 1: cfg1, 2: cfg2},
        )
        try:
            env_patch = {"HYDRA3_DISABLE_CPP_SEARCH_SELECT": "1" if disable_env else "0"}
            with patch.dict("os.environ", env_patch):
                sel = eng._run_hard_roots_rollouts_and_select(
                    sb_list,
                    aids,
                    h_cands,
                    h_lps,
                    worlds,
                    wv_arr,
                    weights,
                    is_s4w,
                    copy_ids,
                    cv_bank_mean=cv_mean_list,
                    cv_sel=cv_sel_list,
                    hero_seats=np.zeros((n_h,), dtype=np.int32),
                    root_steps=np.arange(n_h, dtype=np.int32),
                    root_job_ids=r_jids,
                    root_cfgs=r_cfgs,
                    root_seeds=r_seeds,
                )
        finally:
            eng.close()
        return sel, {k: v.to_dict() for k, v in tels.items()}, eng

    mock_cpp = _MockCppSelectMext()
    sel_cpp, tel_cpp, eng_cpp = _run_mode_b(mock_cpp, disable_env=False)
    sel_py, tel_py, eng_py = _run_mode_b(mock_cpp, disable_env=True)
    assert sel_cpp == sel_py
    assert eng_cpp._cpp_halving_batch_calls == 3 and eng_cpp._cpp_final_select_batch_calls == 3
    assert eng_py._cpp_halving_batch_calls == 0 and eng_py._cpp_final_select_batch_calls == 0
    assert [c["G"] for c in mock_cpp.halving_calls] == [2, 2, 2]
    assert [c["G"] for c in mock_cpp.final_calls] == [2, 2, 2]
    assert all(not c["has_seeds"] for c in mock_cpp.final_calls)
    for jid in (0, 1, 2):
        assert tel_cpp[jid] == tel_py[jid], f"job {jid} telemetry mismatch"
    assert tel_cpp[1]["mp_pikl_roots"] == 2 and tel_cpp[2]["margin_gate_roots"] == 2

    # Verify fail-closed `-1` sentinel from C++ maps to `None` + `world_fallback_roots += 1`.
    mock_sent = _MockCppSelectMext(force_sentinel_root=0)
    sel_sent, tel_sent, _ = _run_mode_b(mock_sent, disable_env=False)
    assert sel_sent[0] is None and sel_sent[2] is None and sel_sent[4] is None
    for jid in (0, 1, 2):
        assert tel_sent[jid]["world_fallback_roots"] == 1

    # Verify Stage-1 halving fails closed with RuntimeError when q_opps_acc contains NaN.
    try:
        _run_mode_b(_MockCppSelectMext(), disable_env=False, inject_nan_opp=True)
        raise AssertionError("expected RuntimeError on non-finite Stage-1 q_opps_acc")
    except RuntimeError as exc:
        assert "non-finite" in str(exc)

    # 2) Gated live `_mahcu_tpu_ext` parity check (<= 1e-11 across all regimes + NaN fail-closed).
    ensure_tpu_import_path()
    try:
        import _mahcu_tpu_ext as mext_live  # type: ignore[import-not-found]
    except ImportError:
        return
    if not (
        hasattr(mext_live, "select_halving_survivors_batch_f64")
        and hasattr(mext_live, "select_final_actions_batch_f64")
    ):
        return

    rng_l = np.random.default_rng(148071)
    g_l, m_l, k_l = 8, 4, 32
    lp_l = np.ascontiguousarray(rng_l.normal(-1.2, 0.5, size=(g_l, m_l)), dtype=np.float64)
    q_l = np.ascontiguousarray(rng_l.normal(0.0, 0.35, size=(g_l, m_l, k_l)), dtype=np.float64)
    qo_l = np.ascontiguousarray(rng_l.normal(0.0, 0.25, size=(g_l, 3, m_l, k_l)), dtype=np.float64)
    w_l = np.ascontiguousarray(rng_l.uniform(0.4, 1.8, size=(g_l, k_l)), dtype=np.float64)
    cvm_l = np.ascontiguousarray(rng_l.normal(0.0, 0.08, size=(g_l, m_l)), dtype=np.float64)
    cvw_l = np.ascontiguousarray(rng_l.normal(0.0, 0.08, size=(g_l, m_l, k_l)), dtype=np.float64)
    surv_full = np.ascontiguousarray(np.tile(np.arange(m_l, dtype=np.int32), (g_l, 1)))
    cnt_full = np.full((g_l,), m_l, dtype=np.int32)
    ku_h = np.full((g_l,), k_l // 2, dtype=np.int32)
    ku_f = np.full((g_l,), k_l, dtype=np.int32)

    # 2a) Stage-1 halving parity: god_eq+CV, mp_pikl+pin_incumbent, margin_gate+pin_incumbent.
    for h_kw in (
        {"q_opps_acc": None, "cv_mean": cvm_l, "cv_worlds": cvw_l, "pin_incumbent": False},
        {
            "q_opps_acc": qo_l,
            "cv_mean": None,
            "cv_worlds": None,
            "mp_pikl_leak_weight": 0.25,
            "pin_incumbent": True,
        },
        {
            "q_opps_acc": qo_l,
            "cv_mean": None,
            "cv_worlds": None,
            "margin_gate_tau_m": 0.12,
            "pin_incumbent": True,
        },
    ):
        s_cpp, c_cpp = mext_live.select_halving_survivors_batch_f64(
            lp_l, q_l, w_l, surv_full, cnt_full, ku_h, tau=0.025, keep_k=2, **h_kw
        )
        s_ref, c_ref = _MockCppSelectMext().select_halving_survivors_batch_f64(
            lp_l, q_l, w_l, surv_full, cnt_full, ku_h, tau=0.025, keep_k=2, **h_kw
        )
        np.testing.assert_array_equal(s_cpp, s_ref)
        np.testing.assert_array_equal(c_cpp, c_ref)

    # 2b) Final selection parity (<= 1e-11): god_eq+CV+partial-NaN, det & stoch anti-gridlock.
    q_pnan = q_l.copy()
    q_pnan[0, 0, k_l // 2 :] = np.nan
    surv_fin_l = surv_full.copy()
    surv_fin_l[0, :2] = [1, 3]
    cnt_fin_l = cnt_full.copy()
    cnt_fin_l[0] = 2
    seeds_l = np.ascontiguousarray(rng_l.integers(0, (1 << 63) - 1, size=(g_l,), dtype=np.uint64))
    for f_kw in (
        {"q_opps_acc": None, "cv_mean": cvm_l, "cv_worlds": cvw_l},
        {
            "q_opps_acc": qo_l,
            "cv_mean": None,
            "cv_worlds": None,
            "mp_pikl_tau": 0.08,
            "mp_pikl_leak_weight": 0.25,
            "mp_pikl_deterministic": True,
        },
        {
            "q_opps_acc": qo_l,
            "cv_mean": None,
            "cv_worlds": None,
            "root_seeds": seeds_l,
            "mp_pikl_tau": 0.08,
            "mp_pikl_leak_weight": 0.25,
            "mp_pikl_deterministic": False,
            "ggse_eps": 0.1,
        },
        {
            "q_opps_acc": qo_l,
            "cv_mean": None,
            "cv_worlds": None,
            "root_seeds": seeds_l,
            "margin_gate_tau_m": 0.12,
            "ggse_eps": 0.15,
        },
        {
            "q_opps_acc": None,
            "cv_mean": None,
            "cv_worlds": None,
            "root_seeds": seeds_l,
            "ggse_eps": 0.2,
        },
    ):
        r_cpp = mext_live.select_final_actions_batch_f64(
            lp_l, q_pnan, w_l, surv_fin_l, cnt_fin_l, ku_f, tau=0.025, **f_kw
        )
        r_ref = _MockCppSelectMext().select_final_actions_batch_f64(
            lp_l, q_pnan, w_l, surv_fin_l, cnt_fin_l, ku_f, tau=0.025, **f_kw
        )
        np.testing.assert_array_equal(r_cpp["chosen_cand_pos"], r_ref["chosen_cand_pos"])
        np.testing.assert_array_equal(r_cpp["margin_blocked"], r_ref["margin_blocked"])
        np.testing.assert_array_equal(r_cpp["stoch_flipped"], r_ref["stoch_flipped"])
        for k_m in ("ess_ratio", "jensen_gap", "crn_se", "kl_div", "chosen_leakage"):
            np.testing.assert_allclose(r_cpp[k_m], r_ref[k_m], rtol=1.0e-11, atol=1.0e-11)

    # 2c) NaN fail-closed check in live C++.
    q_nan = q_l.copy()
    q_nan[1, 2, 0] = np.nan
    r_nan = mext_live.select_final_actions_batch_f64(
        lp_l, q_nan, w_l, surv_full, cnt_full, ku_f, tau=0.025
    )
    assert int(r_nan["chosen_cand_pos"][1]) == -1 and int(r_nan["chosen_cand_pos"][0]) >= 0


def test_wave148h_cpp_root_gate_batch_wiring_and_parity() -> None:
    """Wave-148H-Py: C++23 gate_and_build_shortlists_batch wiring + live 0-bit parity."""
    import os

    mext_live: Any = None
    try:
        import _mahcu_tpu_ext as mext_live  # type: ignore[import-not-found]
    except ImportError:
        try:
            from hydra3_tpu import _mahcu_tpu_ext as mext_live  # type: ignore[import-not-found]
        except ImportError:
            mext_live = None
    if mext_live is None or not hasattr(mext_live, "gate_and_build_shortlists_batch"):
        return

    rng = np.random.default_rng(148081)
    n_hero = 64
    logits = np.ascontiguousarray(rng.normal(0.0, 1.3, size=(n_hero, 32)), dtype=np.float32)
    desc = np.zeros((n_hero, 32, 16), dtype=np.int8)
    lc = np.ascontiguousarray(rng.integers(1, 14, size=(n_hero,), dtype=np.int32))
    # Populate diverse legal actions using real DESC_COL_* layout (kind=1, face=3, red5=4, rii=6).
    for i in range(n_hero):
        k_i = int(lc[i])
        for j in range(k_i):
            kind = 1 if j < max(1, k_i - 2) else int(rng.choice([1, 2, 3, 5, 9, 10]))
            tile = int(rng.integers(0, 34))
            desc[i, j, 1] = np.int8(kind)
            desc[i, j, 3] = np.int8(tile)
            desc[i, j, 4] = np.int8(1 if (tile in (4, 13, 22) and (j & 1)) else 0)
            desc[i, j, 6] = np.int8(1 if kind == 3 else 0)
    # Build BF16 uint16 tokens with Oorasu/4th/S4W/Riichi/genbutsu/cert-top/init-wind flags.
    tok_f32 = np.zeros((n_hero, 39, 128), dtype=np.float32)
    for i in range(n_hero):
        tok_f32[i, 34, 8 + (i % 4)] = 1.0
        if (i % 3) == 0:
            tok_f32[i, 38, 9] = 1.0  # IS_OORASU
            tok_f32[i, 38, 22] = 1.0  # rank 4th
        if (i % 5) == 0:
            tok_f32[i, 38, 115] = 1.0  # CERT_TOP
        if (i % 4) == 0:
            tok_f32[i, 35, 0] = 1.0  # opp 0 riichi
            tok_f32[i, 35, 32:44] = 1.0  # genbutsu subset
        if (i % 7) == 0:
            tok_f32[i, 36, 1] = 2.0  # opp 1 2-meld
    tok_u16 = np.ascontiguousarray(
        (tok_f32.view(np.uint32) >> np.uint32(16)).astype(np.uint16), dtype=np.uint16
    )
    b2_danger = np.ascontiguousarray(rng.uniform(0.0, 0.35, size=(n_hero, 3, 34)), dtype=np.float32)
    b2_danger[0, 0, 5] = np.nan
    el_h = np.arange(n_hero, dtype=np.int32) + 10

    class _MinPool:
        def get_hero_state_bytes_and_actions(
            self, _c: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            n = int(slots.size)
            return [b"s" * 8 for _ in range(n)], np.zeros((n, 32), dtype=np.int32)

    def _make_eng(cfg_in: V8SearchConfig) -> V8SearchEngine:
        return V8SearchEngine(
            cfg=cfg_in,
            mext=mext_live,
            eval_pool=_MinPool(),
            sp=None,
            root_actor_fn=lambda *a, **k: {},
            portfolio_infer_params=(None,),
            portfolio_rollout_jits=(lambda *a, **k: {},),
            pub_splits=(1,),
            rollout_buckets=(32,),
            wave_cap=32,
            u4_payoff=np.asarray([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=0.0,
            is_cpu=True,
        )

    prev_env = os.environ.get("HYDRA3_DISABLE_CPP_ROOT_GATE")
    try:
        for sl_m, m_thr in ((4, 2.0), (2, 2.0), (4, -100.0)):
            cfg_t = V8SearchConfig(
                cand_ckpt="c.st",
                opp_ckpt="o.pth",
                shortlist_m=sl_m,
                margin_thr=m_thr,
                threat_margin_thr=3.0 if m_thr > 0.0 else -100.0,
                hard_gate_b2_danger_thr=0.20 if m_thr > 0.0 else 0.0,
                prior_kl_floor=-3.0,
                oorasu_4th_kl_guard=True,
                agari_certified=True,
                collapse_red5_dominated=True,
                inject_safe_shortlist=True,
                stratify_defensive=True,
                mp_pikl_tau=0.08,
                mp_pikl_leak_weight=0.25,
                num_threads=4,
            )
            os.environ["HYDRA3_DISABLE_CPP_ROOT_GATE"] = "0"
            eng_cpp = _make_eng(cfg_t)
            ch_cpp, g_cpp = eng_cpp._gate_cohort_hard_roots(
                0, n_hero, tok_u16, desc, lc, logits, None, None, b2_danger, None, event_lens_h=el_h
            )
            os.environ["HYDRA3_DISABLE_CPP_ROOT_GATE"] = "1"
            eng_py = _make_eng(cfg_t)
            ch_py, g_py = eng_py._gate_cohort_hard_roots(
                0, n_hero, tok_u16, desc, lc, logits, None, None, b2_danger, None, event_lens_h=el_h
            )
            np.testing.assert_array_equal(ch_cpp, ch_py)
            assert eng_cpp.telemetry.forced_turns == eng_py.telemetry.forced_turns
            assert eng_cpp.telemetry.decision_turns == eng_py.telemetry.decision_turns
            assert eng_cpp.telemetry.hard_turns == eng_py.telemetry.hard_turns
            assert (
                eng_cpp.telemetry.safe_shortlist_injections
                == eng_py.telemetry.safe_shortlist_injections
            )
            if g_py is None:
                assert g_cpp is None
                continue
            assert g_cpp is not None
            assert g_cpp["h_slots_l"] == g_py["h_slots_l"]
            np.testing.assert_array_equal(g_cpp["h_slots"], g_py["h_slots"])
            assert len(g_cpp["h_cands"]) == len(g_py["h_cands"])
            for c1, c2, l1, l2 in zip(
                g_cpp["h_cands"], g_py["h_cands"], g_cpp["h_lps"], g_py["h_lps"], strict=True
            ):
                np.testing.assert_array_equal(c1, c2)
                np.testing.assert_allclose(l1, l2, rtol=1.0e-12, atol=1.0e-12)
            np.testing.assert_array_equal(g_cpp["cand_mask"], g_py["cand_mask"])
            np.testing.assert_array_equal(g_cpp["sl_faces"], g_py["sl_faces"])
            assert g_cpp["sl_faces"].shape == g_py["sl_faces"].shape
            assert g_cpp["sl_faces"].shape[1] <= sl_m
            np.testing.assert_array_equal(g_cpp["sl_has_non_discard"], g_py["sl_has_non_discard"])
            np.testing.assert_array_equal(g_cpp["hero_seats"], g_py["hero_seats"])
            np.testing.assert_array_equal(
                g_cpp["is_s4w_hard"], detect_s4w_roots_np(g_py["tok_hard"])
            )

        # Graceful fallback on float32 tok_h (must NOT silently corrupt BF16 via C++).
        os.environ["HYDRA3_DISABLE_CPP_ROOT_GATE"] = "0"
        cfg_fb = V8SearchConfig(cand_ckpt="c.st", opp_ckpt="o.pth", shortlist_m=4, margin_thr=2.0)
        eng_fb = _make_eng(cfg_fb)
        ch_fb, g_fb = eng_fb._gate_cohort_hard_roots(
            0, n_hero, tok_f32, desc, lc, logits, None, None, None, None
        )
        assert ch_fb.shape == (n_hero,) and (g_fb is None or g_fb["is_s4w_hard"] is None)
    finally:
        if prev_env is None:
            os.environ.pop("HYDRA3_DISABLE_CPP_ROOT_GATE", None)
        else:
            os.environ["HYDRA3_DISABLE_CPP_ROOT_GATE"] = prev_env


def main() -> int:
    tests = (
        test_god_equation_arithmetic_kl_anchor_crn_and_strategy_fusion,
        test_seq_halving_exact_crn_pairing_and_survival,
        test_vgrp_fail_fast_missing_and_corrupt,
        test_cli_cleanliness_zero_legacy_flags_and_portfolio_crn_invariance,
        test_engine_portfolio_crn_and_open_leaf_vgrp_fallback,
        test_midpoint_buckets_and_model_grouped_balanced_waves,
        test_three_slot_fused_step_pack_parity_and_compaction,
        test_fix2a_precollect_threaded_no_double_collect_and_parity,
        test_agari_certified_root_gate_and_summary_json,
        test_same_tile_discard_twin_collapse_and_false_hard_turn_suppression,
        test_infonce_warmup_uses_bfloat16_not_float32,
        test_p2_1_crn_se_eliminated_prior_and_fallback_denominator,
        test_danger_sorted_sqmc_unbiasedness_variance_reduction_and_threat_keys,
        test_asympcs_paired_crn_adaptive_k_early_stop_and_safety,
        test_safebayes_riichi_tempering_ess_bisection_multi_riichi_and_pipeline,
        test_p0_1_sqmc_dyadic_van_der_corput_prefix_unbiasedness,
        test_p1_2_safebayes_target_k_worlds_no_shutoff_under_infonce,
        test_p1_3_asympcs_bounded_range_variance_floor,
        test_p1_4_twin_collapse_logaddexp_mass_preservation,
        test_wave6a_four_slot_default_and_small_bucket_inline_h2d,
        test_wave5a_randomly_shifted_van_der_corput_prefix_stratification,
        test_wave6b_threat_aware_gate,
        test_wave6b_inject_safe_shortlist,
        test_wave6b_ataraxos_prior_kl_floor,
        test_wave9_direct_desc_u32_parity_qb4_and_zero_i8_stablehlo,
        test_wave14_b1_sinkhorn_gauge_invariance_and_edge_cases,
        test_wave14_safebayes_furiten_interp_tsumogiri_twin_fused_riichi_bonferroni_and_seams,
        test_wave16_lean_conformance_sinkhorn_mis_safebayes_threat_and_bonferroni,
        test_wave18_extract_zero_risk_and_kokushi_guard,
        test_wave18_b2_danger_fallback_and_zero_risk_injection,
        test_wave18_stratify_defensive_two_pass_dedup_and_backfill,
        test_wave18_collapse_red5_dominated_and_oorasu_guard,
        test_wave20_safebayes_ess_floor_and_policy_only_sb_jit,
        test_wave22_safebayes_nonfinite_lls_masked_to_neginf_and_excluded_from_resample,
        test_wave24_rank1_defaults_and_small_games_cohort_cap,
        test_wave24_rank2_s4w_segregation_and_cross_stage_overlap_parity,
        test_wave24_rank3_tail_buckets_alignment_and_async_h2d_policy,
        test_wave24_rank4_infonce_buckets_vectorized_threat_resample_and_concurrent_physics,
        test_wave24_rank5_ext_eval_pool_thread_cap,
        test_wave27a_extract_dep_phys_6d_exact_bits_bounds_and_edges,
        test_wave27a_apply_dep_phys_residual_noop_clamp_ess_guard_and_runtime_wiring,
        test_wave31a_merged_cohort_search_bit_exact_parity,
        test_wave31a_oorasu_4th_must_push_kl_guard,
        test_wave32b_cube_compress_sample_hard_worlds_moments_and_noop,
        test_wave32b_engine_cube_compress_seq_halving_end_to_end,
        test_wave46a_infonce_static_indexed_gather_bit_exact_and_zero_eager_recompiles,
        test_wave46a_s4w_first_6slot_wave_schedule_bit_exact_parity,
        test_wave61b_stage7_joint_dfa_lpl_wiring,
        test_wave66b_report6_defensive_mis_and_rank_cube_wiring,
        test_wave69a_wire_v8_retro_s7_seams,
        test_wave114b_subset_rng_mixing_and_unpadded_mixed_sentinel,
        test_wave120a_win1a_s4w_no_split_and_no_e1_s4w_merge,
        test_wave120a_win1b_multislot_tail_coalescing_bit_exact_parity,
        test_wave120a_hard_gate_threat_only_and_b2_thr,
        test_wave120a_win3c_single_buffer_u32_rollout_jit_0ulp_parity,
        test_wave136d_3v1_anti_gridlock_mp_pikl_margin_gate_ggse,
        test_wave141b_fused_p3_single_jit_and_const_args_parity,
        test_wave143c_mp_pikl_deterministic_mode_vs_sampled,
        test_wave143c_per_root_s1_s2_overlap_0ulp_parity,
        test_wave143c_merged_mis_1call_and_hard_root_accum_parity,
        test_wave145e_packed_tok_pub_rollout_and_p3_fused_0ulp_parity,
        test_wave148e_fused_group_step_cpp_coalesce_and_dead_work_parity,
        test_wave148e_cpp_coalesce_async_aliasing_and_live_jax_parity,
        test_wave148g_cpp_search_select_batch_wiring_and_parity,
        test_wave148h_cpp_root_gate_batch_wiring_and_parity,
    )
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}", flush=True)
    print(f"ALL {len(tests)} TESTS PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
