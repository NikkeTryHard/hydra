"""Unit tests for Hydra3 v8 Clean Minimal God-Equation Search Engine.

Zero external test-runner dependency: runs directly via
`python3 -u hydra3_v8/tests/test_search_v8_tpu.py` and stays 100% pytest-compatible.
"""

from __future__ import annotations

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
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    DESC_COL_PRIMARY_RED,
    INFONCE_G_BUCKETS,
    KIND_DISCARD,
    KIND_RIICHI_DISCARD,
    KIND_RON,
    KIND_TSUMO,
    KIND_TSUMOGIRI,
    ROLLOUT_BUCKETS,
    TOK_HERO_SEAT_ROW,
    TOK_MATCH_COL_CERT_BOTTOM,
    TOK_MATCH_COL_CERT_TOP,
    TOK_MATCH_COL_IS_HAITEI,
    TOK_MATCH_COL_STILL_4TH_ENDS,
    TOK_MATCH_ROW,
    TOK_OPP_SEAT_SLICE,
    TOK_SEAT_COL_RIICHI,
    _van_der_corput_perm_np,
    apply_root_agari_and_twin_gate_np,
    asympcs_prune_survivors,
    build_v8_summary_dict,
    compute_world_threat_keys_np,
    infonce_systematic_resample_np,
    pick_bucket,
    plan_adaptive_k_stages,
    plan_crn_waves,
    plan_model_grouped_crn_waves,
    safebayes_temper_weights_np,
    same_tile_discard_twin_mask_np,
    sample_hard_worlds,
    score_safebayes_riichi_batched,
    warmup_v8_tpu_buckets,
)
from hydra3_v8.search_v8_tpu import (  # noqa: E402
    V8SearchConfig,
    V8SearchEngine,
    V8SearchTelemetry,
    assign_world_portfolio_models,
    build_arg_parser,
    build_shortlist,
    parse_rollout_portfolio,
    plan_seq_halving_stages,
    resolve_b2_logit_bias,
    resolve_vgrp_ckpt_path,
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

    # Strict zero-bloat CLI: only the 33 explicit Hydra v8 flags, zero legacy bloat flags.
    assert len(non_help_actions) == 33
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
    assert cfg.shortlist_m == 4
    assert math.isclose(cfg.tau, 0.025)
    assert cfg.max_rollout_ply == 128
    assert cfg.seq_halving is False
    assert cfg.agari_certified is True
    assert cfg.sqmc_stage0 is False
    assert cfg.adaptive_k is False
    assert math.isclose(cfg.adaptive_alpha, 0.05)
    assert cfg.adaptive_k_min == 32
    assert math.isclose(cfg.safebayes_eta, 0.0)
    assert math.isclose(cfg.safebayes_eps, 1.0e-4)
    assert math.isclose(cfg.safebayes_ess_floor, 0.25)
    assert cfg.portfolio_paths() == ("a.st",)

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
        def _fn(inf_p: Any, bf16_1d: np.ndarray, tail_u32: np.ndarray) -> np.ndarray:
            del inf_p, bf16_1d
            model_calls[model_id] += 1
            return np.zeros((int(tail_u32.size),), dtype=np.int32)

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
    """Verify 1.5x midpoint buckets (up to 6144), model-grouped P=1 CRN waves, and balanced splits."""
    assert ROLLOUT_BUCKETS == (128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144)
    expected_picks = (
        (1, 128),
        (128, 128),
        (129, 256),
        (257, 384),
        (385, 512),
        (513, 768),
        (769, 1024),
        (1025, 1536),
        (1537, 2048),
        (2049, 3072),
        (3073, 4096),
        (4096, 4096),
        (4097, 6144),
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

    # Single-model (num_models=1) single-wave >=512 lanes splits evenly into 2 waves for overlap.
    cpos_sm = [np.arange(4, dtype=np.int32) for _ in range(25)]
    cact_sm = [np.arange(4, dtype=np.int32) for _ in range(25)]
    sm_waves = plan_crn_waves(
        cpos_sm, cact_sm, k_st=22, wave_cap=4096, buckets=ROLLOUT_BUCKETS, num_models=1
    )
    sm_sizes = [int(w.pair_cand_pos.size) for w in sm_waves]
    assert sm_sizes == [48, 52]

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
        def _fn(inf_p: Any, bf16_1d: np.ndarray, tail_u32: np.ndarray) -> np.ndarray:
            del inf_p, bf16_1d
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
                lane_root[sl] = copy_idx[rl]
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

        def _submit_flat(self, flat_np: np.ndarray, bucket: int, m_idx: int) -> Any:
            ev = self.sp.events
            if len(ev) >= 2 and ev[-2][0] == "step_pack" and ev[-1][0] == "collect":
                assert int(bucket) <= 1024
                self.precollect_hits += 1
            elif ev and ev[-1][0] == "step_pack" and int(bucket) > 1024:
                self.direct_above_1024 += 1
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
        def _fn(inf_p: Any, bf16_1d: np.ndarray, tail_u32: np.ndarray) -> np.ndarray:
            del inf_p, bf16_1d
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

    assert eng_pre.precollect_hits > 0
    assert eng_pre.direct_above_1024 > 0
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
                rg = int(copy_idx[rl, 0])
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
    """Verify P0-1: Van der Corput permutation eliminates SQMC prefix-quantile bias."""
    assert _van_der_corput_perm_np(8).tolist() == [0, 4, 2, 6, 1, 5, 3, 7]
    assert _van_der_corput_perm_np(1).tolist() == [0]
    assert _van_der_corput_perm_np(6).tolist() == [0, 4, 2, 1, 5, 3]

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
    )
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}", flush=True)
    print(f"ALL {len(tests)} TESTS PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
