"""Fast pure-CPU tests for Report #5/#7 3-component, solo-gap, flow & paired-quad forensics."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import hydra3_v8.eval_3comp_forensics as f3c  # noqa: E402
from hydra3_v8.eval_3comp_forensics import (  # noqa: E402
    _chi2_sf,
    cochran_q_heterogeneity,
    decompose_pl120_from_rank_probs,
    format_markdown_report,
    load_eval_forensics,
    main,
    net_fourth_occupancy_flow,
    paired_quad_comparison,
    raw_bidirectional_avoid4_from_counts,
    symmetric_freq_severity_decomp,
)

_G1792_DIR = _REPO_ROOT / "v7/v7.2/runs/official_zero_rl_14m/v74_fix16_textbook_5m_rl_ext/evals"
_G2560_DIR = _REPO_ROOT / "v8/evals/phase3_long_rnad_5120g"
_G1280_DIR = _REPO_ROOT / "v7/v7.2/runs/official_zero_rl_14m/v8_phase2a_rnad_reset256/evals"


def test_pure_numpy_zero_jax_import() -> None:
    assert "jax" not in sys.modules or "jax" not in vars(f3c)
    assert not any(
        getattr(v, "__name__", "").startswith(("jax", "scipy")) for v in vars(f3c).values()
    )


def test_report5_s11_3comp_decomposition_and_batches() -> None:
    # Report #5 §1.1 exact 8,192g g1792 three-bot rank distributions.
    cases = (
        (
            [0.2609535646041471, 0.26278714171649564, 0.23763334857637972, 0.23862594510297747],
            (0.438, 1.424, 1.365, 3.227),
        ),
        (
            [0.2545251011010205, 0.23554372192973494, 0.24155826933537472, 0.26837290763387006],
            (0.181, -0.596, -2.205, -2.620),
        ),
        (
            [0.2394594270928479, 0.24283883131813544, 0.24707290753951827, 0.2706288340494988],
            (-0.422, -1.062, -2.475, -3.959),
        ),
    )
    for probs, (e1, e2, e4, etot) in cases:
        dec = decompose_pl120_from_rank_probs(probs)
        assert (round(float(dec.first), 3), round(float(dec.top2), 3)) == (e1, e2)
        assert (round(float(dec.avoid4), 3), round(float(dec.total), 3)) == (e4, etot)
        assert dec.max_abs_err <= 1.0e-12

    # Uniform, pure vertices, renormalization guard within 1e-5, empty & 3D batches.
    u = decompose_pl120_from_rank_probs([0.25, 0.25, 0.25, 0.25])
    assert (float(u.first), float(u.top2), float(u.avoid4), float(u.total)) == (0.0, 0.0, 0.0, 0.0)
    u_noisy = decompose_pl120_from_rank_probs([0.250001, 0.250001, 0.250001, 0.250001])
    assert math.isclose(float(u_noisy.total), 0.0, abs_tol=1.0e-12)
    assert math.isclose(float(np.sum(u_noisy.rank_probs)), 1.0, abs_tol=1.0e-15)

    corners = decompose_pl120_from_rank_probs(np.eye(4))
    np.testing.assert_allclose(corners.total, [90.0, 50.0, -10.0, -130.0], atol=1.0e-12)
    np.testing.assert_allclose(corners.first, [30.0, -10.0, -10.0, -10.0], atol=1.0e-12)
    np.testing.assert_allclose(corners.top2, [30.0, 30.0, -30.0, -30.0], atol=1.0e-12)
    np.testing.assert_allclose(corners.avoid4, [30.0, 30.0, 30.0, -90.0], atol=1.0e-12)

    rng = np.random.default_rng(11901)
    batch = rng.dirichlet(np.ones(4), size=(3, 5, 8))
    bdec = decompose_pl120_from_rank_probs(batch)
    assert bdec.total.shape == (3, 5, 8)
    assert bdec.max_abs_err <= 1.0e-12
    np.testing.assert_allclose(bdec.first + bdec.top2 + bdec.avoid4, bdec.total, atol=1.0e-12)
    empty = decompose_pl120_from_rank_probs(np.empty((0, 4), dtype=np.float64))
    assert empty.total.shape == (0,) and empty.max_abs_err == 0.0

    # Cross-check against live local 8k g1792 JSONs when present on disk.
    for fname, exp_tot in (
        ("eval_s2_ext_0ply_actor.eval_ema_vs_mortal0308_8192g_s91000.json", 3.227),
        ("eval_s2_ext_0ply_actor.eval_ema_vs_epsilon760_8192g_s91000.json", -2.620),
        ("eval_s2_ext_0ply_actor.eval_ema_vs_v71_8192g_s91000.json", -3.959),
    ):
        fp = _G1792_DIR / fname
        if fp.is_file():
            s = load_eval_forensics(fp)
            assert round(float(s["decomp"].total), 3) == exp_tot
            assert math.isclose(float(s["decomp"].total), float(s["pl"][0]), abs_tol=1.0e-12)


def test_report7_s11_raw_bidirectional_avoid4_counts() -> None:
    # Report #7 §1.1 & Lean Theorem 135 exact rational reconstructions at N = 2048.
    mortal = raw_bidirectional_avoid4_from_counts(467, 1492, 2048)
    epsilon = raw_bidirectional_avoid4_from_counts(539, 1574, 2048)
    h711 = raw_bidirectional_avoid4_from_counts(541, 1582, 2048)
    assert math.isclose(mortal, 1335.0 / 512.0, abs_tol=1.0e-15)
    assert math.isclose(epsilon, -975.0 / 512.0, abs_tol=1.0e-15)
    assert math.isclose(h711, -1125.0 / 512.0, abs_tol=1.0e-15)
    assert (round(mortal, 4), round(epsilon, 4), round(h711, 4)) == (2.6074, -1.9043, -2.1973)

    # Boundary & algebraic equivalence with -60 * (f1/N - (N - f3)/N).
    assert raw_bidirectional_avoid4_from_counts(0, 0, 100) == 60.0
    assert raw_bidirectional_avoid4_from_counts(100, 100, 100) == -60.0
    assert raw_bidirectional_avoid4_from_counts(40, 60, 100) == 0.0
    rng = np.random.default_rng(135)
    for n_dir in (1, 17, 512, 4096):
        f1, f3 = int(rng.integers(0, n_dir + 1)), int(rng.integers(0, n_dir + 1))
        got = raw_bidirectional_avoid4_from_counts(f1, f3, n_dir)
        ref = -60.0 * (f1 / n_dir - (n_dir - f3) / n_dir)
        assert math.isclose(got, ref, abs_tol=1.0e-13)


def test_report7_s21_symmetric_freq_severity_decomp() -> None:
    # Concrete Report #7 deal-in rates & conditional rank-drop severities.
    fwd = symmetric_freq_severity_decomp(0.1177, 0.4260, 0.1234, 0.4261)
    rev = symmetric_freq_severity_decomp(0.1234, 0.4261, 0.1177, 0.4260)
    assert fwd.abs_err <= 1.0e-14
    assert math.isclose(fwd.exposure + fwd.severity, fwd.delta, abs_tol=1.0e-14)
    assert math.isclose(fwd.exposure_share + fwd.severity_share, 1.0, abs_tol=1.0e-14)
    assert math.isclose(fwd.delta + rev.delta, 0.0, abs_tol=1.0e-15)
    assert math.isclose(fwd.exposure + rev.exposure, 0.0, abs_tol=1.0e-15)
    assert math.isclose(fwd.severity + rev.severity, 0.0, abs_tol=1.0e-15)
    assert fwd.exposure_share > 0.99

    # Pure exposure, pure severity, and zero-delta edge cases.
    pure_e = symmetric_freq_severity_decomp(0.10, 0.40, 0.15, 0.40)
    assert pure_e.severity == 0.0 and math.isclose(pure_e.exposure_share, 1.0, abs_tol=1.0e-14)
    pure_s = symmetric_freq_severity_decomp(0.12, 0.35, 0.12, 0.48)
    assert pure_s.exposure == 0.0 and math.isclose(pure_s.severity_share, 1.0, abs_tol=1.0e-14)
    zero_d = symmetric_freq_severity_decomp(0.10, 0.40, 0.20, 0.20)
    assert abs(zero_d.delta) <= 1.0e-15 and math.isnan(zero_d.exposure_share)
    assert math.isnan(zero_d.severity_share) and math.isclose(zero_d.exposure, -zero_d.severity)

    # Randomized conservation and swap-antisymmetry sweep.
    rng = np.random.default_rng(138)
    for d0, r0, d1, r1 in rng.uniform(0.0, 2.0, size=(200, 4)):
        a = symmetric_freq_severity_decomp(float(d0), float(r0), float(d1), float(r1))
        b = symmetric_freq_severity_decomp(float(d1), float(r1), float(d0), float(r0))
        assert a.abs_err <= 1.0e-14
        assert abs(a.exposure + b.exposure) <= 1.0e-14
        assert abs(a.severity + b.severity) <= 1.0e-14


def test_report7_s22_fourth_occupancy_flow_and_final_entry() -> None:
    # 6 hand-crafted trajectories exercising every Report #7 §2.2 edge case:
    # 6 trajectories: multi-cycle + 1->1 swap, always 4th ("started_4th"), start-4th->esc->reenter,
    # start-4th->esc, never 4th (0->0 stays), and final-step entry.
    b_traj = np.array(
        [
            [0, 1, 1, 0, 1, 1],
            [1, 1, 1, 1, 1, 1],
            [1, 0, 1, 1, 1, 1],
            [1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 1],
        ],
        dtype=np.int64,
    )
    causes = np.array(
        [
            ["dealin", "swap", "win", "tsumo", "swap"],
            ["swap", "dealin", "tsumo", "swap", "dealin"],
            ["win", "dealin", "swap", "swap", "swap"],
            ["win", "opp", "opp", "opp", "opp"],
            ["opp", "opp", "opp", "opp", "opp"],
            ["opp", "opp", "opp", "opp", "ryuukyoku"],
        ],
        dtype=object,
    )
    led = net_fourth_occupancy_flow(b_traj, causes)
    assert (led.initial_fourth_count, led.terminal_fourth_count, led.net_change) == (3, 4, 1)
    assert led.flow_conservation_err == 0 and led.final_entry_conservation_err == 0
    assert led.entries == {"dealin": 2, "tsumo": 1, "ryuukyoku": 1, "win": 0, "swap": 0, "opp": 0}
    assert led.exits == {"dealin": 0, "tsumo": 0, "ryuukyoku": 0, "win": 3, "swap": 0, "opp": 0}
    assert led.net_flow == {"dealin": 2, "tsumo": 1, "ryuukyoku": 1, "win": -3, "swap": 0, "opp": 0}
    assert sum(led.net_flow.values()) == led.net_change and led.cand_swaps == 10
    assert led.final_entry_counts == {"started_4th": 1, "tsumo": 1, "dealin": 1, "ryuukyoku": 1}

    # Integer cause IDs, boolean b_traj, T=0, and M=0 edge cases.
    led_t0 = net_fourth_occupancy_flow(np.array([[1], [0], [1]], dtype=bool), np.empty((3, 0), int))
    assert led_t0.net_change == 0 and led_t0.final_entry_counts == {"started_4th": 2}
    assert led_t0.flow_conservation_err == 0 and led_t0.final_entry_conservation_err == 0
    led_m0 = net_fourth_occupancy_flow(np.empty((0, 4), int), np.empty((0, 3), int))
    assert led_m0.terminal_fourth_count == 0 and led_m0.final_entry_counts == {}

    # Monte Carlo cross-check against explicit brute-force loop over 400 trajectories.
    rng = np.random.default_rng(136137)
    b_mc = rng.integers(0, 2, size=(400, 16))
    c_mc = rng.integers(0, 5, size=(400, 15))
    mc = net_fourth_occupancy_flow(b_mc, c_mc)
    assert mc.flow_conservation_err == 0 and mc.final_entry_conservation_err == 0
    ref_net: dict[int, int] = dict.fromkeys(range(5), 0)
    ref_final: dict[int | str, int] = {}
    for row_b, row_c in zip(b_mc, c_mc):
        for t in range(15):
            ref_net[int(row_c[t])] += int(row_b[t + 1]) - int(row_b[t])
        if row_b[-1] == 1:
            zeros = np.flatnonzero(row_b == 0)
            key: int | str = "started_4th" if zeros.size == 0 else int(row_c[int(zeros[-1])])
            ref_final[key] = ref_final.get(key, 0) + 1
    assert mc.net_flow == ref_net and mc.final_entry_counts == ref_final


def test_paired_quad_comparison_and_cochran_q_exactness() -> None:
    rng = np.random.default_rng(11905)
    common = rng.normal(0.0, 20.0, size=512)
    b_q = common + rng.normal(0.0, 10.0, size=512)
    a_q = common + 2.5 + rng.normal(0.0, 10.0, size=512)
    st = paired_quad_comparison(a_q, b_q, alpha=0.05)
    diffs = a_q - b_q
    exp_se = float(np.std(diffs, ddof=1) / math.sqrt(512))
    assert st.n_quads == 512
    assert math.isclose(st.mean_diff, float(np.mean(diffs)), abs_tol=1.0e-13)
    assert math.isclose(st.se_paired, exp_se, abs_tol=1.0e-13)
    assert math.isclose(st.z, st.mean_diff / exp_se, abs_tol=1.0e-13)
    assert math.isclose(st.p_value, math.erfc(abs(st.z) / math.sqrt(2.0)), abs_tol=1.0e-15)
    assert math.isclose(st.ci_hi - st.ci_lo, 2.0 * 1.959963984540054 * exp_se, abs_tol=1.0e-11)
    assert 0.70 < st.r_ab < 0.90 and st.variance_reduction_ratio > 3.0
    assert math.isclose(
        st.variance_reduction_ratio, (st.se_unpaired / st.se_paired) ** 2, abs_tol=1.0e-12
    )

    # Constant-shift (exact dyadic integers) and identical-array degenerate paired edge cases.
    st_id = paired_quad_comparison(a_q, a_q)
    assert st_id.mean_diff == 0.0 and st_id.se_paired == 0.0 and st_id.z == 0.0
    assert st_id.p_value == 1.0 and math.isinf(st_id.variance_reduction_ratio)
    exact_b = np.array([1.0, 2.0, 4.0, 8.0], dtype=np.float64)
    st_shift = paired_quad_comparison(exact_b + 3.0, exact_b)
    assert st_shift.mean_diff == 3.0 and st_shift.se_paired == 0.0
    assert math.isinf(st_shift.z) and st_shift.z > 0.0 and st_shift.p_value == 0.0

    # Cochran's Q exact cross-check against g2560 - g1280 (Q = 6.191, df = 2, p = 0.04525).
    q_res = cochran_q_heterogeneity([-0.987669, 0.810515, 1.954972], [0.831395, 0.907775, 0.856924])
    assert q_res.df == 2
    assert round(q_res.q, 2) == 6.19
    assert math.isclose(q_res.p_value, math.exp(-0.5 * q_res.q), abs_tol=1.0e-15)
    assert math.isclose(q_res.p_value, 0.04525, abs_tol=1.0e-4)

    # Live JSON cross-check on g2560 - g1280 when present locally.
    bot_files = (
        ("cert_8k_mortal0308_gen02560.json", "cert_8k_mortal0308_eval_ema.json"),
        ("cert_8k_epsilon760_gen02560.json", "cert_8k_epsilon760_eval_ema.json"),
        ("cert_8k_v71_gen02560.json", "cert_8k_v71_eval_ema.json"),
    )
    if all((_G2560_DIR / fa).is_file() and (_G1280_DIR / fb).is_file() for fa, fb in bot_files):
        ds, ses = [], []
        for fa, fb in bot_files:
            sa = load_eval_forensics(_G2560_DIR / fa)
            sb = load_eval_forensics(_G1280_DIR / fb)
            pq = paired_quad_comparison(sa["quads"], sb["quads"])
            ds.append(pq.mean_diff)
            ses.append(pq.se_paired)
        q_live = cochran_q_heterogeneity(ds, ses)
        assert math.isclose(q_live.q, 6.191158, abs_tol=1.0e-5)
        assert math.isclose(q_live.p_value, 0.045249, abs_tol=1.0e-5)

    # Exact chi2 survival closed forms (df=1,2,3,4,6) & gamma recurrence across both branches.
    for qv in (0.05, 0.5, 2.0, 6.19, 15.0, 40.0):
        x = 0.5 * qv
        assert math.isclose(_chi2_sf(qv, 1), math.erfc(math.sqrt(x)), abs_tol=1.0e-14)
        assert math.isclose(_chi2_sf(qv, 2), math.exp(-x), abs_tol=1.0e-14)
        assert math.isclose(
            _chi2_sf(qv, 3),
            math.erfc(math.sqrt(x)) + math.sqrt(2 * qv / math.pi) * math.exp(-x),
            abs_tol=1.0e-13,
        )
        assert math.isclose(_chi2_sf(qv, 4), (1.0 + x) * math.exp(-x), abs_tol=1.0e-13)
        assert math.isclose(
            _chi2_sf(qv, 6), (1.0 + x + 0.5 * x * x) * math.exp(-x), abs_tol=1.0e-13
        )
        for df in (3, 4, 7, 12, 25):
            a = 0.5 * df
            step = math.exp(a * math.log(x) - x - math.lgamma(a + 1.0))
            assert math.isclose(_chi2_sf(qv, df + 2) - _chi2_sf(qv, df), step, abs_tol=1.0e-13)


def test_cli_single_paired_unpaired_and_raw_modes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def _mk_json(
        name: str, rr: list[float], v1: float, v3_cand: float, quads: list[float], seed: int
    ) -> Path:
        rec = {
            "opp_type": "mortal0308",
            "games_completed": 2048,
            "seed": seed,
            "bidirectional": True,
            "indep_dir_seeds": True,
            "rank_rates": rr,
            "arena_pl120_se": 0.80,
            "dir_1v3": {"arena_pl_raw": v1 / 120.0, "arena_pl_raw_se": 0.90 / 120.0},
            "dir_3v1_opp": {"arena_pl_raw": -v3_cand / 120.0, "arena_pl_raw_se": 0.85 / 120.0},
            "quad_pl120_net": quads,
        }
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(rec), encoding="utf-8")
        return p

    pa = _mk_json("run_a", [0.27, 0.26, 0.24, 0.23], 3.0, 5.0, [4.0, 6.0, 2.0, 8.0], 91000)
    pb = _mk_json("run_b", [0.25, 0.25, 0.25, 0.25], 0.0, 0.0, [1.0, 2.0, 0.0, 3.0], 91000)
    pc = _mk_json("run_c", [0.25, 0.25, 0.25, 0.25], 0.0, 0.0, [1.0, 2.0, 0.0, 3.0], 81000)

    assert main([str(pa)]) == 0
    out_single = capsys.readouterr().out
    assert (
        "`run_a`" in out_single
        and "+5.000 ± 0.850" in out_single
        and "+2.000 ± 1.238" in out_single
    )

    assert main([str(pa), str(pb)]) == 0
    out_pair = capsys.readouterr().out
    assert "**Paired (`n=4` quads):**" in out_pair and "**`A - B`**" in out_pair

    assert main([str(pa), str(pc)]) == 0
    out_unpair = capsys.readouterr().out
    assert "**Unpaired:**" in out_unpair

    # Raw recovery fallback from (raw_mean_rank, raw_pt_7d, raw_arena_pl_raw).
    p_raw = np.array([0.28, 0.26, 0.24, 0.22], dtype=np.float64)
    legacy = {
        "label": "legacy_raw",
        "rank_rates": [0.25, 0.25, 0.25, 0.25],
        "raw_mean_rank": float(p_raw @ [1, 2, 3, 4]),
        "raw_pt_7d": float(p_raw @ [90, 45, 0, -135]),
        "raw_arena_pl_raw": float(p_raw @ [90, 50, -10, -130]) / 120.0,
    }
    s_raw = load_eval_forensics(legacy, use_raw=True)
    np.testing.assert_allclose(s_raw["decomp"].rank_probs, p_raw, atol=1.0e-12)
    assert "legacy_raw" in format_markdown_report(s_raw)


def test_fail_closed_validation_on_bad_inputs(tmp_path: Path) -> None:
    bad_calls = (
        (ValueError, "trailing dim 4", lambda: decompose_pl120_from_rank_probs([0.5, 0.5])),
        (ValueError, ">= 0", lambda: decompose_pl120_from_rank_probs([-0.01, 0.51, 0.25, 0.25])),
        (ValueError, "sum to 1", lambda: decompose_pl120_from_rank_probs([0.3, 0.3, 0.3, 0.3])),
        (
            ValueError,
            "finite",
            lambda: decompose_pl120_from_rank_probs([0.25, math.nan, 0.25, 0.5]),
        ),
        (ValueError, "Invalid counts", lambda: raw_bidirectional_avoid4_from_counts(0, 0, 0)),
        (ValueError, "Invalid counts", lambda: raw_bidirectional_avoid4_from_counts(-1, 5, 10)),
        (ValueError, "Invalid counts", lambda: raw_bidirectional_avoid4_from_counts(5, 11, 10)),
        (TypeError, "integer", lambda: raw_bidirectional_avoid4_from_counts(True, 5, 10)),
        (ValueError, "finite", lambda: symmetric_freq_severity_decomp(0.1, math.inf, 0.2, 0.3)),
        (ValueError, "Shape mismatch", lambda: net_fourth_occupancy_flow([[0, 1, 0]], [[0, 1, 2]])),
        (ValueError, r"\{0, 1\}", lambda: net_fourth_occupancy_flow([[0, 2]], [[0]])),
        (TypeError, "bool or int", lambda: net_fourth_occupancy_flow([[0.0, 1.0]], [[0]])),
        (ValueError, "reserved", lambda: net_fourth_occupancy_flow([[0, 1]], [["started_4th"]])),
        (ValueError, "equal length", lambda: paired_quad_comparison([1.0, 2.0], [1.0, 2.0, 3.0])),
        (ValueError, "len >= 2", lambda: paired_quad_comparison([1.0], [1.0])),
        (ValueError, "alpha", lambda: paired_quad_comparison([1.0, 2.0], [1.0, 2.5], alpha=1.5)),
        (ValueError, "ses > 0", lambda: cochran_q_heterogeneity([1.0, 2.0], [0.5, 0.0])),
        (ValueError, "len >= 2", lambda: cochran_q_heterogeneity([1.0], [0.5])),
        (ValueError, "rank_rates", lambda: load_eval_forensics({"opp_type": "mortal0308"})),
    )
    for exc_t, pat, fn in bad_calls:
        with pytest.raises(exc_t, match=pat):
            fn()
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(TypeError, match="JSON object"):
        load_eval_forensics(bad_json)


def test_paired_directional_quads_and_solo_gap_exactness(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rng, n = np.random.default_rng(12901), 64
    c1, c3 = rng.normal(0.0, 18.0, size=n), rng.normal(0.0, 18.0, size=n)
    q1_b, q1_a = c1 + rng.normal(0.0, 6.0, size=n), c1 + 2.0 + rng.normal(0.0, 6.0, size=n)
    q3_b_c, q3_a_c = c3 + rng.normal(0.0, 6.0, size=n), c3 + 5.5 + rng.normal(0.0, 6.0, size=n)
    q3_a_o, q3_b_o = -q3_a_c, -q3_b_c
    r1_a, r1_b, r3_a_o, r3_b_o = q1_a + 1.25, q1_b - 0.50, q3_a_o - 0.75, q3_b_o + 0.25
    qkeys = (
        "quad_pl120_net",
        "quad_pl120_1v3",
        "quad_pl120_3v1_opp",
        "quad_raw_pl120_net",
        "quad_raw_pl120_1v3",
        "quad_raw_pl120_3v1_opp",
    )

    def _w(
        name: str, seed: int, q1: np.ndarray, q3o: np.ndarray, r1: np.ndarray, r3o: np.ndarray
    ) -> Path:
        qn, rn = 0.5 * (q1 - q3o), 0.5 * (r1 - r3o)
        rec: dict[str, object] = {
            "opp_type": "mortal0308",
            "games_completed": 512,
            "seed": seed,
            "bidirectional": True,
            "indep_dir_seeds": True,
            "rank_rates": [0.25] * 4,
            "raw_rank_rates": [0.25] * 4,
            "arena_pl120": float(np.mean(qn)),
            "arena_pl120_se": float(np.std(qn, ddof=1) / math.sqrt(n)),
            "raw_arena_pl_raw": float(np.mean(rn)) / 120.0,
            "dir_1v3": {"arena_pl_raw": float(np.mean(q1)) / 120.0},
            "dir_3v1_opp": {"arena_pl_raw": float(np.mean(q3o)) / 120.0},
            **{k: v.tolist() for k, v in zip(qkeys, (qn, q1, q3o, rn, r1, r3o))},
        }
        fp = tmp_path / f"{name}.json"
        fp.write_text(json.dumps(rec), encoding="utf-8")
        return fp

    pa = _w("cand_a", 91000, q1_a, q3_a_o, r1_a, r3_a_o)
    pb = _w("cand_b", 91000, q1_b, q3_b_o, r1_b, r3_b_o)
    pc = _w("cand_c", 81000, q1_b, q3_b_o, r1_b, r3_b_o)
    sa, sb, sc = load_eval_forensics(pa), load_eval_forensics(pb), load_eval_forensics(pc)
    assert sa["quad_1v3"] is not None and sa["quad_3v1"] is not None
    np.testing.assert_allclose(sa["quad_1v3"], q1_a, atol=1.0e-12)
    np.testing.assert_allclose(sa["quad_3v1"], -q3_a_o, atol=1.0e-12)
    np.testing.assert_allclose(0.5 * (sa["quad_1v3"] + sa["quad_3v1"]), sa["quads"], atol=1.0e-12)
    np.testing.assert_allclose(0.5 * (q1_a - q3_a_o), sa["quads"], atol=1.0e-12)

    def _fmt(a1: np.ndarray, b1: np.ndarray, a3: np.ndarray, b3: np.ndarray) -> tuple[str, float]:
        s1, s3 = paired_quad_comparison(a1, b1), paired_quad_comparison(a3, b3)
        dg, seg = s3.mean_diff - s1.mean_diff, math.hypot(s1.se_paired, s3.se_paired)
        assert s1.variance_reduction_ratio > 3.0 and s3.variance_reduction_ratio > 3.0
        line = (
            "**Paired directions:** "
            f"`1v3 = {s1.mean_diff:+.3f} ± {s1.se_paired:.3f} (z={s1.z:+.2f}, "
            f"VR={s1.variance_reduction_ratio:.2f}x)` | `3v1 = {s3.mean_diff:+.3f} ± "
            f"{s3.se_paired:.3f} (z={s3.z:+.2f}, VR={s3.variance_reduction_ratio:.2f}x)` | "
            f"`solo_gap = {dg:+.3f} ± {seg:.3f} (z={dg / seg:+.2f})`"
        )
        return line, seg

    exp_dir, seg = _fmt(q1_a, q1_b, q3_a_c, q3_b_c)
    assert not math.isclose(
        seg, paired_quad_comparison(q3_a_c - q1_a, q3_b_c - q1_b).se_paired, rel_tol=1.0e-3
    )
    md_lines = format_markdown_report(sa, sb).splitlines()
    assert md_lines[-2].startswith("**Paired (`n=64` quads):**") and md_lines[-1] == exp_dir
    assert "**Paired directions:**" not in format_markdown_report(sa, sc)
    assert format_markdown_report(sa, sc, allow_meta_mismatch=True).splitlines()[-1] == exp_dir
    assert main(["--raw", str(pa), str(pb)]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == _fmt(r1_a, r1_b, -r3_a_o, -r3_b_o)[0]


def test_legacy_json_backward_compat_without_directional_quads(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base: dict[str, object] = {"opp_type": "epsilon760", "games_completed": 1024, "seed": 91000}
    base |= {"bidirectional": True, "indep_dir_seeds": True, "arena_pl120_se": 0.95}
    base |= {"dir_1v3": {"arena_pl_raw": 0.01}, "dir_3v1_opp": {"arena_pl_raw": -0.02}}
    pa, pb = tmp_path / "leg_a.json", tmp_path / "leg_b.json"
    pa.write_text(
        json.dumps(base | {"rank_rates": [0.27, 0.26, 0.24, 0.23], "quad_pl120_net": [3, 5, 1, 7]}),
        encoding="utf-8",
    )
    pb.write_text(
        json.dumps(base | {"rank_rates": [0.25] * 4, "quad_pl120_net": [1, 2, 0, 3]}),
        encoding="utf-8",
    )
    sa, sb = load_eval_forensics(pa), load_eval_forensics(pb)
    assert sa["quad_1v3"] is None and sa["quad_3v1"] is None
    assert sb["quad_1v3"] is None and sb["quad_3v1"] is None
    md = format_markdown_report(sa, sb)
    assert "**Paired (`n=4` quads):**" in md and "**Paired directions:**" not in md
    assert md.splitlines()[-1].startswith("**Paired (`n=4` quads):**")
    keys = ("hdr", "meta", "pl", "decomp", "dirs", "quads")
    assert format_markdown_report({k: sa[k] for k in keys}, {k: sb[k] for k in keys}) == md
    d1 = json.loads(pa.read_text(encoding="utf-8")) | {"quad_pl120_1v3": [3.0, 5.0, 1.0, 7.0]}
    s1_a, s1_b = load_eval_forensics(d1), load_eval_forensics(d1 | {"label": "leg_b"})
    assert s1_a["quad_1v3"] is not None and s1_a["quad_3v1"] is None
    assert "**Paired directions:**" not in format_markdown_report(s1_a, s1_b)
    assert main([str(pa), str(pb)]) == 0 and capsys.readouterr().out.strip() == md
