"""Fast pure-Python unit tests for 3-threshold PL120 decomposition in TPU external eval."""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import json
import math
import os
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
_EVAL_EXT_MOD_PATH = _TPU_PKG_ROOT / "hydra3_tpu" / "ext" / "eval_ext_tpu.py"
_EVAL_EXT_CLI_PATH = _TPU_PKG_ROOT / "scripts" / "eval_ext_tpu.py"
_V8_PL120_PATH = _REPO_ROOT / "hydra3_v8" / "pl120_decomp.py"

if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))


def _load_module_from_path(name: str, path: Path) -> Any:
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _get_eval_ext_mod() -> Any:
    try:
        import safetensors  # noqa: F401
    except ModuleNotFoundError:
        # Pure-Python summary/decomp tests never read `.safetensors` files; stub only
        # when running under a minimal pytest env (e.g. pixi py315) without safetensors.
        if "safetensors" not in sys.modules:
            st_stub: Any = types.ModuleType("safetensors")
            st_stub.safe_open = None
            st_np_stub: Any = types.ModuleType("safetensors.numpy")
            st_np_stub.load_file = None
            st_np_stub.save_file = None
            sys.modules["safetensors"] = st_stub
            sys.modules["safetensors.numpy"] = st_np_stub
    from hydra3_tpu.ext import eval_ext_tpu

    return eval_ext_tpu


def _get_eval_cli_mod() -> Any:
    return _load_module_from_path("_hydra3_tpu_eval_ext_cli_pl120_test", _EVAL_EXT_CLI_PATH)


def _get_v8_pl120_mod() -> Any:
    return _load_module_from_path("_hydra3_v8_pl120_decomp_ref_test", _V8_PL120_PATH)


def _assert_raises(exc_type: type[BaseException], fn: Callable[[], Any]) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__}, but no exception was raised")


def _capture_print_summary(cli_mod: Any, rec: dict[str, Any]) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cli_mod._print_summary(rec)
    return buf.getvalue()


def test_decompose_pl120_uniform_and_pure_vertices() -> None:
    mod = _get_eval_ext_mod()

    # Uniform distribution -> exact +0.0 across all components and zero identity error.
    uni = mod.decompose_pl120_thresholds([0.25, 0.25, 0.25, 0.25])
    assert set(uni) == {
        "pl120_first",
        "pl120_top2",
        "pl120_avoid4",
        "pl120_total",
        "identity_abs_err",
    }
    for key, val in uni.items():
        assert isinstance(val, float)
        assert val == 0.0, f"{key}={val}"
        assert math.copysign(1.0, val) > 0.0, f"Unexpected -0.0 in {key}"

    # All 4 pure simplex vertices -> exact centered PL120 payoffs (+90, +50, -10, -130).
    expected_vertices = [
        ([1.0, 0.0, 0.0, 0.0], (30.0, 30.0, 30.0, 90.0)),
        ([0.0, 1.0, 0.0, 0.0], (-10.0, 30.0, 30.0, 50.0)),
        ([0.0, 0.0, 1.0, 0.0], (-10.0, -30.0, 30.0, -10.0)),
        ([0.0, 0.0, 0.0, 1.0], (-10.0, -30.0, -90.0, -130.0)),
    ]
    for vec, (e_first, e_top2, e_avoid4, e_total) in expected_vertices:
        out = mod.decompose_pl120_thresholds(vec)
        assert out["pl120_first"] == e_first
        assert out["pl120_top2"] == e_top2
        assert out["pl120_avoid4"] == e_avoid4
        assert out["pl120_total"] == e_total
        assert out["identity_abs_err"] == 0.0


def test_decompose_pl120_matches_v8_reference_dirichlet_and_real_rates() -> None:
    mod = _get_eval_ext_mod()
    v8_mod = _get_v8_pl120_mod()

    rng = np.random.default_rng(892026)
    draws = rng.dirichlet(np.ones(4, dtype=np.float64), size=50)
    for idx, row in enumerate(draws):
        # Exercise both Python list and 1D NumPy array inputs.
        inp: Any = row.tolist() if (idx % 2 == 0) else row
        got = mod.decompose_pl120_thresholds(inp)
        ref = v8_mod.decompose_pl120_from_rank_probs(row)
        assert abs(got["pl120_first"] - float(ref.pl120_first)) < 1.0e-12
        assert abs(got["pl120_top2"] - float(ref.pl120_top2)) < 1.0e-12
        assert abs(got["pl120_avoid4"] - float(ref.pl120_avoid4)) < 1.0e-12
        assert abs(got["pl120_total"] - float(ref.pl120_total)) < 1.0e-12
        assert got["identity_abs_err"] < 1.0e-12

    # Certified 8,192g g1792 rank distributions (Mortal, Epsilon, Hydra 7.1.1).
    real_cases = [
        (
            [0.2609535646041471, 0.26278714171649564, 0.23763334857637972, 0.23862594510297747],
            3.227471551047159,
        ),
        (
            [0.2545251011010205, 0.23554372192973494, 0.24155826933537472, 0.26837290763387006],
            -2.619615490178261,
        ),
        (
            [0.2394594270928479, 0.24283883131813544, 0.24707290753951827, 0.2706288340494988],
            -3.9591874975669397,
        ),
    ]
    for rates, expected_pl120 in real_cases:
        got = mod.decompose_pl120_thresholds(rates)
        ref = v8_mod.decompose_pl120_from_rank_probs(rates)
        assert abs(got["pl120_first"] - float(ref.pl120_first)) < 1.0e-12
        assert abs(got["pl120_top2"] - float(ref.pl120_top2)) < 1.0e-12
        assert abs(got["pl120_avoid4"] - float(ref.pl120_avoid4)) < 1.0e-12
        assert abs(got["pl120_total"] - float(ref.pl120_total)) < 1.0e-12
        assert abs(got["pl120_total"] - expected_pl120) < 1.0e-12
        assert got["identity_abs_err"] < 1.0e-12

    # Also cross-check live saved 8k JSONs if present on disk.
    eval_dir = _REPO_ROOT / "v7/v7.2/runs/official_zero_rl_14m/v74_fix16_textbook_5m_rl_ext/evals"
    for fname in (
        "eval_s2_ext_0ply_actor.eval_ema_vs_mortal0308_8192g_s91000.json",
        "eval_s2_ext_0ply_actor.eval_ema_vs_epsilon760_8192g_s91000.json",
        "eval_s2_ext_0ply_actor.eval_ema_vs_v71_8192g_s91000.json",
    ):
        p = eval_dir / fname
        if p.is_file():
            rec = json.loads(p.read_text(encoding="utf-8"))
            got = mod.decompose_pl120_thresholds(rec["rank_rates"])
            ref = v8_mod.decompose_eval_json(rec)
            assert abs(got["pl120_first"] - ref.first) < 1.0e-12
            assert abs(got["pl120_top2"] - ref.top2) < 1.0e-12
            assert abs(got["pl120_avoid4"] - ref.avoid4) < 1.0e-12
            assert abs(got["pl120_total"] - float(rec["aivat_arena_pl120"])) < 1.0e-12
            assert got["identity_abs_err"] < 1.0e-12


def test_decompose_pl120_rejects_malformed_and_nonfinite_inputs() -> None:
    mod = _get_eval_ext_mod()

    bad_type_inputs: list[Any] = [
        None,
        "1234",
        b"1234",
        [True, False, False, False],
    ]
    for bad in bad_type_inputs:
        _assert_raises(TypeError, lambda b=bad: mod.decompose_pl120_thresholds(b))

    bad_value_inputs: list[Any] = [
        [],
        [0.5, 0.5],
        [0.2, 0.2, 0.2, 0.2, 0.2],
        [0.25, math.nan, 0.25, 0.25],
        [0.25, math.inf, 0.25, 0.25],
        [0.25, -math.inf, 0.25, 0.25],
        ["a", "b", "c", "d"],
        np.zeros((4, 2), dtype=np.float64),
    ]
    for bad in bad_value_inputs:
        _assert_raises(ValueError, lambda b=bad: mod.decompose_pl120_thresholds(b))


def test_build_eval_json_summary_attaches_aivat_and_raw_pl120_decomp() -> None:
    mod = _get_eval_ext_mod()
    v8_mod = _get_v8_pl120_mod()

    rng = np.random.default_rng(7701)
    nq = 128

    def _make_correlated_quads(bias: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cv = rng.normal(0.0, 1.0, size=(nq, mod.AIVAT_CHANNELS))
        # Center CVs so Hotelling T^2 zero-bias guard passes cleanly.
        cv -= np.mean(cv, axis=0, keepdims=True)
        logits = bias[None, :] + 0.35 * np.column_stack(
            (cv[:, 0], 0.5 * cv[:, 1], -0.5 * cv[:, 1], -cv[:, 0])
        )
        logits -= np.max(logits, axis=-1, keepdims=True)
        probs = np.exp(logits)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        scores = 25000.0 + 4000.0 * (probs[:, 0] - probs[:, 3])
        return probs, scores, cv

    p1, sc1, cv1 = _make_correlated_quads(np.array([0.12, 0.05, -0.04, -0.13]))
    p3, sc3, cv3 = _make_correlated_quads(np.array([-0.06, -0.02, 0.03, 0.05]))

    cfg = mod.ExtEvalConfig(
        cand_ckpt="__synthetic__",
        opp_type="mortal0308",
        opp_ckpt="__synthetic__",
        games=nq * 8,
        cohort_batch=32,
        seed=91000,
        bidirectional=True,
        use_aivat=True,
    )
    combat = mod.EvalCombatCounts(kyokus=400, wins=90, tsumos=30, dealins=45, riichis=70, calls=110)
    rec = mod.build_eval_json_summary(
        cfg,
        quads_1v3_p=p1,
        quads_1v3_score=sc1,
        quads_1v3_cv=cv1,
        quads_3v1_p=p3,
        quads_3v1_score=sc3,
        quads_3v1_cv=cv3,
        combat_1v3=combat,
        combat_3v1=combat,
        eval_wall_s=1.25,
    )

    assert rec["aivat_applied"] is True
    decomp = rec["pl120_decomp"]
    raw_decomp = rec["raw_pl120_decomp"]

    # Top-level convenience floats match nested `pl120_decomp`.
    assert rec["pl120_first"] == decomp["pl120_first"]
    assert rec["pl120_top2"] == decomp["pl120_top2"]
    assert rec["pl120_avoid4"] == decomp["pl120_avoid4"]
    assert abs(decomp["pl120_total"] - rec["aivat_arena_pl120"]) < 1.0e-12
    assert decomp["identity_abs_err"] < 1.0e-12

    # Raw (pre-AIVAT) rank rates and decomposition match exact raw_arena_pl_raw.
    assert len(rec["raw_rank_rates"]) == 4
    assert abs(sum(rec["raw_rank_rates"]) - 1.0) < 1.0e-12
    assert abs(raw_decomp["pl120_total"] - 120.0 * rec["raw_arena_pl_raw"]) < 1.0e-12
    assert raw_decomp["identity_abs_err"] < 1.0e-12

    # Exact parity with hydra3_v8.pl120_decomp.decompose_eval_json on both AIVAT and raw.
    br = v8_mod.decompose_eval_json(rec)
    assert br.aivat is not None and br.raw is not None
    assert abs(decomp["pl120_first"] - float(br.aivat.pl120_first)) < 1.0e-12
    assert abs(decomp["pl120_top2"] - float(br.aivat.pl120_top2)) < 1.0e-12
    assert abs(decomp["pl120_avoid4"] - float(br.aivat.pl120_avoid4)) < 1.0e-12
    assert abs(raw_decomp["pl120_first"] - float(br.raw.pl120_first)) < 1.0e-12
    assert abs(raw_decomp["pl120_top2"] - float(br.raw.pl120_top2)) < 1.0e-12
    assert abs(raw_decomp["pl120_avoid4"] - float(br.raw.pl120_avoid4)) < 1.0e-12

    # Per-direction sub-dicts also carry valid decompositions.
    for dir_key in ("dir_1v3", "dir_3v1_opp"):
        sub = rec[dir_key]
        assert sub["pl120_decomp"]["identity_abs_err"] < 1.0e-12
        assert sub["raw_pl120_decomp"]["identity_abs_err"] < 1.0e-12
        assert abs(sub["pl120_decomp"]["pl120_total"] - 120.0 * sub["arena_pl_raw"]) < 1.0e-12
        assert (
            abs(sub["raw_pl120_decomp"]["pl120_total"] - 120.0 * sub["raw_arena_pl_raw"]) < 1.0e-12
        )

    # Non-bidirectional, non-AIVAT mode: raw and primary decompositions are identical.
    cfg_raw = mod.ExtEvalConfig(
        cand_ckpt="__synthetic__",
        opp_type="mortal0308",
        opp_ckpt="__synthetic__",
        games=nq * 4,
        cohort_batch=32,
        seed=91000,
        bidirectional=False,
        use_aivat=False,
    )
    rec_raw = mod.build_eval_json_summary(
        cfg_raw,
        quads_1v3_p=p1,
        quads_1v3_score=sc1,
        quads_1v3_cv=cv1,
        quads_3v1_p=np.empty((0, 4), dtype=np.float64),
        quads_3v1_score=np.empty((0,), dtype=np.float64),
        quads_3v1_cv=np.empty((0, mod.AIVAT_CHANNELS), dtype=np.float64),
        combat_1v3=combat,
        combat_3v1=mod.EvalCombatCounts(),
        eval_wall_s=0.5,
    )
    assert rec_raw["aivat_applied"] is False
    assert rec_raw["raw_rank_rates"] == rec_raw["rank_rates"]
    assert rec_raw["raw_pl120_decomp"] == rec_raw["pl120_decomp"]

    # Empty quads (nq == 0) fall back cleanly to uniform [0.25]*4 -> exact 0.0 decomposition.
    rec_empty = mod.build_eval_json_summary(
        cfg_raw,
        quads_1v3_p=np.empty((0, 4), dtype=np.float64),
        quads_1v3_score=np.empty((0,), dtype=np.float64),
        quads_1v3_cv=np.empty((0, mod.AIVAT_CHANNELS), dtype=np.float64),
        quads_3v1_p=np.empty((0, 4), dtype=np.float64),
        quads_3v1_score=np.empty((0,), dtype=np.float64),
        quads_3v1_cv=np.empty((0, mod.AIVAT_CHANNELS), dtype=np.float64),
        combat_1v3=mod.EvalCombatCounts(),
        combat_3v1=mod.EvalCombatCounts(),
        eval_wall_s=0.1,
    )
    assert rec_empty["pl120_decomp"]["pl120_total"] == 0.0
    assert rec_empty["raw_pl120_decomp"]["pl120_total"] == 0.0


def _minimal_legacy_summary() -> dict[str, Any]:
    return {
        "opp_type": "mortal0308",
        "opp_prec": "fp32",
        "games_completed": 8192,
        "quads_completed": 2048,
        "seed": 91000,
        "bidirectional": True,
        "games_per_sec": 48.2,
        "eval_wall_s": 170.0,
        "aivat_arena_pl120": 3.23,
        "aivat_arena_pl120_se": 1.15,
        "arena_pl_raw_ci95_lo": 0.008,
        "arena_pl_raw_ci95_hi": 0.045,
        "arena_pl120_cs95_lo": 0.50,
        "arena_pl120_cs95_hi": 5.95,
        "pt_7d": 1.25,
        "pt_7d_se": 0.90,
        "pt_9d_rel": 1.10,
        "mean_rank": 2.4550,
        "mean_rank_se": 0.0120,
        "stable_dan_houou": 7.45,
        "aivat_applied": True,
        "aivat_vr_factor": 1.55,
        "aivat_oof_r2": 0.3550,
        "aivat_best_lambda": 30.0,
        "aivat_hotelling_p": 0.42,
        "aivat_hausman_z": 0.15,
        "aivat_max_abs_z": 1.40,
        "combat_kyokus": 0,
    }


def test_print_summary_with_and_without_pl120_decomp() -> None:
    cli_mod = _get_eval_cli_mod()

    # 1. With nested `pl120_decomp`: prints exact line immediately beneath `PL120:`.
    rec_with = _minimal_legacy_summary()
    rec_with["pl120_decomp"] = {
        "pl120_first": 0.44,
        "pl120_top2": 1.42,
        "pl120_avoid4": 1.37,
        "pl120_total": 3.23,
        "identity_abs_err": 0.0,
    }
    lines_with = _capture_print_summary(cli_mod, rec_with).splitlines()
    pl120_idx = next(i for i, ln in enumerate(lines_with) if ln.startswith("  PL120:"))
    assert (
        lines_with[pl120_idx + 1]
        == "  PL120-Decomp: 1st=+0.44 | Top2=+1.42 | Avoid4=+1.37 (sum=+3.23)"
    )

    # 2. With only top-level `pl120_first`/`pl120_top2`/`pl120_avoid4` floats (no nested dict).
    rec_flat = _minimal_legacy_summary()
    rec_flat["pl120_first"] = -0.42
    rec_flat["pl120_top2"] = -1.06
    rec_flat["pl120_avoid4"] = -2.48
    lines_flat = _capture_print_summary(cli_mod, rec_flat).splitlines()
    assert any(
        ln == "  PL120-Decomp: 1st=-0.42 | Top2=-1.06 | Avoid4=-2.48 (sum=-3.96)"
        for ln in lines_flat
    )

    # 3. Legacy JSON without any `pl120_decomp` keys: backward compatible, zero crash.
    rec_legacy = _minimal_legacy_summary()
    out_legacy = _capture_print_summary(cli_mod, rec_legacy)
    assert "  PL120:" in out_legacy
    assert "PL120-Decomp:" not in out_legacy

    # 4. Malformed / non-finite `pl120_decomp`: gracefully skipped without crashing.
    for bad_decomp in (
        "corrupt",
        {"pl120_first": math.nan, "pl120_top2": 1.0, "pl120_avoid4": 1.0},
        {"pl120_first": True, "pl120_top2": 1.0, "pl120_avoid4": 1.0},
    ):
        rec_bad = _minimal_legacy_summary()
        rec_bad["pl120_decomp"] = bad_decomp
        out_bad = _capture_print_summary(cli_mod, rec_bad)
        assert "  PL120:" in out_bad
        assert "PL120-Decomp:" not in out_bad


def test_hydra3_tpu_eval_ext_has_no_hydra3_v8_import() -> None:
    """Keep `hydra3_tpu` self-contained with zero imports from `hydra3_v8`."""
    for path in (_EVAL_EXT_MOD_PATH, _EVAL_EXT_CLI_PATH):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("hydra3_v8"), (
                        f"Forbidden hydra3_v8 import in {path}:{node.lineno}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod_name = node.module or ""
                assert not mod_name.startswith("hydra3_v8"), (
                    f"Forbidden hydra3_v8 import in {path}:{node.lineno}"
                )


def test_eval_combat_counts_legacy_15_slot_zero_pad_compat() -> None:
    """Legacy 15-slot mocks & empty arrays zero-pad cleanly with zero div-by-zero."""
    mod = _get_eval_ext_mod()
    assert mod.K_EVAL_COMBAT_SLOTS == 31

    legacy15 = [
        400,
        92,
        34,
        48,
        76,
        120,
        14,
        552000,
        240000,
        10,
        3,
        40,
        6,
        50,
        20,
    ]
    for raw in (legacy15, np.asarray(legacy15, dtype=np.int64)):
        c = mod.EvalCombatCounts.from_array(raw)
        assert c.kyokus == 400 and c.wins == 92 and c.dealins == 48
        assert c.s1_2nd_count == 40 and c.s1_2nd_to_4th_count == 6
        assert c.s4_4th_count == 50 and c.s4_4th_escape_count == 20
        for attr in (
            "s1_3rd_count",
            "s1_3rd_to_4th_count",
            "kyoku_2nd3rd_count",
            "kyoku_2nd3rd_to_4th_count",
            "s4_2nd3rd_count",
            "s4_2nd3rd_to_4th_count",
            "non1st_wins",
            "win_no_rank_improve",
            "oorasu_non1st_wins",
            "oorasu_win_no_rank_improve",
            "dealer_kyokus",
            "dealer_ext",
            "dealer_4th_kyokus",
            "dealer_4th_ext",
            "dealin_rank_drop",
            "dealin_drop_to_4th",
        ):
            assert getattr(c, attr) == 0, f"Expected 0 for legacy slot {attr}"

        d = mod.combat_counts_to_dict(c)
        ab = d["avoid4_buckets"]
        assert set(ab) == {
            "b1_entry_4th",
            "b2_oorasu_escape",
            "b3_wins_no_rank_gain",
            "b4_dealer_extension",
            "b5_dealin_rank_impact",
        }
        assert ab["b1_entry_4th"]["s1_2nd3rd_count"] == 40
        assert abs(ab["b1_entry_4th"]["s1_2nd3rd_to_4th_rate"] - 6.0 / 40.0) < 1.0e-12
        assert ab["b1_entry_4th"]["s1_3rd_to_4th_rate"] == 0.0
        assert ab["b1_entry_4th"]["kyoku_2nd3rd_to_4th_rate"] == 0.0
        assert ab["b1_entry_4th"]["s4_2nd3rd_to_4th_rate"] == 0.0
        assert abs(ab["b2_oorasu_escape"]["s4_4th_escape_rate"] - 0.4) < 1.0e-12
        assert abs(ab["b2_oorasu_escape"]["cert_bottom_win_share"] - 0.3) < 1.0e-12
        assert ab["b3_wins_no_rank_gain"]["win_no_rank_improve_rate"] == 0.0
        assert ab["b4_dealer_extension"]["dealer_ext_rate"] == 0.0
        assert ab["b5_dealin_rank_impact"]["dealin_non_rank_drop"] == 48
        assert ab["b5_dealin_rank_impact"]["dealin_non_rank_drop_share"] == 1.0
        assert ab["b5_dealin_rank_impact"]["dealin_rank_drop_share"] == 0.0

    for empty_raw in (None, [], np.zeros((0,), dtype=np.int64)):
        d0 = mod.combat_counts_to_dict(mod.EvalCombatCounts.from_array(empty_raw))
        for bucket in d0["avoid4_buckets"].values():
            for val in bucket.values():
                assert math.isfinite(float(val)) and float(val) == 0.0


def test_eval_combat_counts_31_slot_avoid4_buckets_and_add() -> None:
    """Exact 31-slot Avoid4 5-bucket counts, sums, and rate identities."""
    mod = _get_eval_ext_mod()
    raw_1v3 = np.array(
        [
            800,
            180,
            60,
            100,
            150,
            240,
            25,
            1080000,
            520000,
            20,
            5,
            40,
            4,
            50,
            18,
            # 15..20: Bucket 1
            60,
            21,
            400,
            44,
            80,
            12,
            # 21..24: Bucket 3
            130,
            39,
            25,
            10,
            # 25..28: Bucket 4
            200,
            64,
            50,
            15,
            # 29..30: Bucket 5
            45,
            18,
        ],
        dtype=np.int64,
    )
    raw_3v1 = np.array(
        [
            1200,
            270,
            90,
            150,
            210,
            360,
            35,
            1620000,
            780000,
            30,
            7,
            60,
            9,
            75,
            27,
            # 15..20: Bucket 1
            90,
            29,
            600,
            56,
            120,
            18,
            # 21..24: Bucket 3
            200,
            60,
            35,
            14,
            # 25..28: Bucket 4
            300,
            96,
            70,
            21,
            # 29..30: Bucket 5
            65,
            22,
        ],
        dtype=np.int64,
    )
    assert raw_1v3.shape == (31,) and raw_3v1.shape == (31,)

    c1 = mod.EvalCombatCounts.from_array(raw_1v3)
    c3 = mod.EvalCombatCounts.from_array(raw_3v1)
    call = c1 + c3
    assert call == mod.EvalCombatCounts.from_array(raw_1v3 + raw_3v1)

    d1 = mod.combat_counts_to_dict(c1)
    ab1 = d1["avoid4_buckets"]

    # Bucket 1: entry into 4th from 2nd/3rd.
    b1 = ab1["b1_entry_4th"]
    assert b1["s1_2nd_count"] == 40 and b1["s1_2nd_to_4th_count"] == 4
    assert b1["s1_3rd_count"] == 60 and b1["s1_3rd_to_4th_count"] == 21
    assert b1["s1_2nd3rd_count"] == 100 and b1["s1_2nd3rd_to_4th_count"] == 25
    assert abs(b1["s1_2nd_to_4th_rate"] - 0.10) < 1.0e-12
    assert abs(b1["s1_3rd_to_4th_rate"] - 0.35) < 1.0e-12
    assert abs(b1["s1_2nd3rd_to_4th_rate"] - 0.25) < 1.0e-12
    assert abs(b1["kyoku_2nd3rd_to_4th_rate"] - 44.0 / 400.0) < 1.0e-12
    assert abs(b1["s4_2nd3rd_to_4th_rate"] - 12.0 / 80.0) < 1.0e-12

    # Bucket 2: Oorasu escape from 4th.
    b2 = ab1["b2_oorasu_escape"]
    assert b2["s4_4th_count"] == 50 and b2["s4_4th_escape_count"] == 18
    assert abs(b2["s4_4th_escape_rate"] - 0.36) < 1.0e-12
    assert abs(b2["cert_bottom_win_share"] - 0.25) < 1.0e-12

    # Bucket 3: wins failing to improve placement.
    b3 = ab1["b3_wins_no_rank_gain"]
    assert b3["non1st_wins"] == 130 and b3["win_no_rank_improve"] == 39
    assert abs(b3["win_no_rank_improve_rate"] - 0.30) < 1.0e-12
    assert b3["oorasu_non1st_wins"] == 25 and b3["oorasu_win_no_rank_improve"] == 10
    assert abs(b3["oorasu_win_no_rank_improve_rate"] - 0.40) < 1.0e-12

    # Bucket 4: dealer continuation & extension.
    b4 = ab1["b4_dealer_extension"]
    assert b4["dealer_kyokus"] == 200 and b4["dealer_ext"] == 64
    assert abs(b4["dealer_ext_rate"] - 0.32) < 1.0e-12
    assert b4["dealer_4th_kyokus"] == 50 and b4["dealer_4th_ext"] == 15
    assert abs(b4["dealer_4th_ext_rate"] - 0.30) < 1.0e-12

    # Bucket 5: rank-changing vs non-rank-changing direct deal-ins.
    b5 = ab1["b5_dealin_rank_impact"]
    assert b5["dealins"] == 100
    assert b5["dealin_rank_drop"] == 45 and b5["dealin_non_rank_drop"] == 55
    assert b5["dealin_drop_to_4th"] == 18
    assert abs(b5["dealin_rank_drop_share"] - 0.45) < 1.0e-12
    assert abs(b5["dealin_non_rank_drop_share"] - 0.55) < 1.0e-12
    assert abs((b5["dealin_rank_drop_share"] + b5["dealin_non_rank_drop_share"]) - 1.0) < 1.0e-12
    assert abs(b5["dealin_drop_to_4th_share"] - 0.18) < 1.0e-12
    assert abs(b5["dealin_rank_drop_per_kyoku"] - d1["dealin_rate"] * 0.45) < 1.0e-12
    assert abs(b5["dealin_drop_to_4th_per_kyoku"] - 18.0 / 800.0) < 1.0e-12

    # Verify summed `combat_all` preserves exact additive counts across all 5 buckets.
    dall = mod.combat_counts_to_dict(call)
    ab_all = dall["avoid4_buckets"]
    assert ab_all["b1_entry_4th"]["s1_2nd3rd_count"] == 250
    assert ab_all["b1_entry_4th"]["s1_2nd3rd_to_4th_count"] == 63
    assert ab_all["b1_entry_4th"]["kyoku_2nd3rd_to_4th_count"] == 100
    assert ab_all["b1_entry_4th"]["s4_2nd3rd_to_4th_count"] == 30
    assert ab_all["b3_wins_no_rank_gain"]["win_no_rank_improve"] == 99
    assert ab_all["b4_dealer_extension"]["dealer_ext"] == 160
    assert ab_all["b4_dealer_extension"]["dealer_4th_ext"] == 36
    assert ab_all["b5_dealin_rank_impact"]["dealin_rank_drop"] == 110
    assert ab_all["b5_dealin_rank_impact"]["dealin_non_rank_drop"] == 140
    assert ab_all["b5_dealin_rank_impact"]["dealin_drop_to_4th"] == 40


def main() -> int:
    for fn in (
        test_decompose_pl120_uniform_and_pure_vertices,
        test_decompose_pl120_matches_v8_reference_dirichlet_and_real_rates,
        test_decompose_pl120_rejects_malformed_and_nonfinite_inputs,
        test_build_eval_json_summary_attaches_aivat_and_raw_pl120_decomp,
        test_print_summary_with_and_without_pl120_decomp,
        test_hydra3_tpu_eval_ext_has_no_hydra3_v8_import,
        test_eval_combat_counts_legacy_15_slot_zero_pad_compat,
        test_eval_combat_counts_31_slot_avoid4_buckets_and_add,
    ):
        fn()
        print(f"PASS: {fn.__name__}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
