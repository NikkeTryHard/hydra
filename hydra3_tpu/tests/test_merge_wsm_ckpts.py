"""Fast CPU unit tests for offline WSM checkpoint merging & weight-space geometry."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT_PATH = _REPO_ROOT / "hydra3_tpu" / "scripts" / "merge_wsm_ckpts.py"


def _load_wsm_module() -> Any:
    spec = importlib.util.spec_from_file_location("merge_wsm_ckpts_mod", str(_SCRIPT_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


wsm = _load_wsm_module()

_REAL_CKPT_GLOB = (
    _REPO_ROOT
    / "v7"
    / "v7.2"
    / "runs"
    / "official_zero_rl_14m"
    / "v8_phase3_long_rnad_5120g"
    / "actor.eval_ema.gen*.safetensors"
)


def _write_ckpt(
    path: Path,
    tensors: dict[str, np.ndarray],
    dtypes: dict[str, str] | None = None,
    meta: dict[str, str] | None = None,
) -> Path:
    dt_map = dtypes if dtypes is not None else dict.fromkeys(tensors, "F32")
    md = {"arch": "5m_clean", "wire_version": "6", "max_events": "72"}
    if meta is not None:
        md.update(meta)
    wsm.save_safetensors_atomic(path, tensors, dt_map, md)
    return path


def _read_ckpt(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str], dict[str, str]]:
    with wsm._open_safetensors(path) as view:
        arrays = {k: view.read_f64(k) for k in sorted(view.specs)}
        dtypes = {k: view.specs[k][0] for k in sorted(view.specs)}
        return arrays, dtypes, dict(view.meta)


def test_no_jax_import() -> None:
    """Ensure merge_wsm_ckpts stays pure NumPy + safetensors with zero JAX dependency."""
    tree = ast.parse(_SCRIPT_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(not a.name.startswith("jax") for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("jax")


@pytest.mark.parametrize("k", [2, 4, 8, 16])
@pytest.mark.parametrize("mode", ["uniform", "one_minus_sqrt", "cosine", "ema"])
def test_thm31_telescoping_identity_all_schedules(k: int, mode: str) -> None:
    """Verify exact WSM Thm 3.1 Abel-summation telescoping identity to < 1e-13."""
    rng = np.random.default_rng(20261227 + k * 31 + wsm.WSM_MODES.index(mode))
    theta0 = rng.normal(0.0, 2.0, size=(7, 11))
    deltas = rng.normal(0.0, 0.5, size=(k - 1, 7, 11))
    thetas = [theta0]
    for i in range(k - 1):
        thetas.append(thetas[-1] + deltas[i])
    stack = np.stack(thetas, axis=0)

    weights = wsm.compute_wsm_weights(k, mode, ema_beta=0.82 if mode == "ema" else None)
    assert weights.shape == (k,)
    assert abs(float(np.sum(weights)) - 1.0) < 1e-15
    assert bool(np.all(weights >= 0.0))

    cum_w = wsm.cumulative_update_weights(weights)
    assert abs(float(cum_w[0]) - 1.0) < 1e-15

    lhs = np.tensordot(weights, stack, axes=([0], [0]))
    rhs = theta0 + np.tensordot(cum_w[1:], deltas, axes=([0], [0]))
    assert float(np.max(np.abs(lhs - rhs))) < 1e-13


def _ref_interval_avg(mode: str, t: np.ndarray) -> np.ndarray:
    """Independent 16-pt Gauss-Legendre quadrature of (1/(t1-t0)) int_{t0}^{t1} w(u) du."""
    nodes, qweights = np.polynomial.legendre.leggauss(16)
    if mode == "one_minus_sqrt":
        # Substitute x = sqrt(u), du = 2x dx so integrand (1 - x) * 2x is polynomial (exact!).
        x0, x1 = np.sqrt(t[:-1, None]), np.sqrt(t[1:, None])
        x = 0.5 * (x0 + x1) + 0.5 * (x1 - x0) * nodes[None, :]
        integral = 0.5 * (x1[:, 0] - x0[:, 0]) * np.sum((1.0 - x) * 2.0 * x * qweights[None, :], 1)
        return integral / (t[1:] - t[:-1])
    pts = 0.5 * (t[:-1, None] + t[1:, None]) + 0.5 * (t[1:, None] - t[:-1, None]) * nodes[None, :]
    vals = 1.0 - pts if mode == "uniform" else np.square(np.sin(0.5 * math.pi * (1.0 - pts)))
    return 0.5 * np.sum(vals * qweights[None, :], axis=1)


@pytest.mark.parametrize(
    "gens",
    [
        [1000, 1500, 3500, 5500],
        [1000, 1001, 5000],
        [1000, 4999, 5000],
    ],
)
def test_uneven_and_skewed_gens_exact_thm31_interval_averages(gens: list[int]) -> None:
    """Verify exact closed-form Thm 3.1 Eq. 5 interval averages on uneven & skewed spacings."""
    k = len(gens)
    g = np.asarray(gens, dtype=np.float64)
    t = (g - g[0]) / float(g[-1] - g[0])
    rng = np.random.default_rng(99 + gens[1])
    theta0 = rng.normal(size=(16,))
    deltas = rng.normal(size=(k - 1, 16))
    stack = np.stack([theta0, *(theta0 + np.cumsum(deltas, axis=0))], axis=0)

    for mode in ("uniform", "one_minus_sqrt", "cosine"):
        w = wsm.compute_wsm_weights(k, mode, gens=gens)
        cum = wsm.cumulative_update_weights(w)
        ref_w_int = _ref_interval_avg(mode, t)
        ref_decay = np.concatenate(([1.0], ref_w_int, [0.0]))
        ref_c = ref_decay[:-1] - ref_decay[1:]

        assert bool(np.all(w >= 0.0))
        assert abs(float(np.sum(w)) - 1.0) < 1e-15
        assert bool(np.all(np.diff(cum) <= 0.0))
        np.testing.assert_allclose(cum[1:], ref_w_int, atol=1e-14)
        np.testing.assert_allclose(w, ref_c, atol=1e-14)

        lhs = np.tensordot(w, stack, axes=([0], [0]))
        rhs = theta0 + np.tensordot(cum[1:], deltas, axes=([0], [0]))
        assert float(np.max(np.abs(lhs - rhs))) < 1e-13

    # Also verify EMA (half-life & beta) and custom telescoping on skewed gens.
    for kw in ({"ema_half_life": 1500.0}, {"ema_beta": 0.8}):
        w_ema = wsm.compute_wsm_weights(k, "ema", gens=gens, **kw)
        cum_ema = wsm.cumulative_update_weights(w_ema)
        lhs = np.tensordot(w_ema, stack, axes=([0], [0]))
        rhs = theta0 + np.tensordot(cum_ema[1:], deltas, axes=([0], [0]))
        assert float(np.max(np.abs(lhs - rhs))) < 1e-13


def test_skewed_spacing_mirror_and_ema_gens_consistency() -> None:
    """Verify exact weights on [1000,1500,3500,5500], skewed mirror symmetry, and gens-aware EMA."""
    w4 = wsm.compute_wsm_weights(4, "uniform", gens=[1000, 1500, 3500, 5500])
    np.testing.assert_allclose(w4, [1 / 18, 5 / 18, 8 / 18, 4 / 18], atol=1e-15)

    w_left = wsm.compute_wsm_weights(3, "uniform", gens=[1000, 1001, 5000])
    w_right = wsm.compute_wsm_weights(3, "uniform", gens=[1000, 4999, 5000])
    np.testing.assert_allclose(w_left, [0.000125, 0.5, 0.499875], atol=1e-15)
    np.testing.assert_allclose(w_right, [0.499875, 0.5, 0.000125], atol=1e-15)
    np.testing.assert_allclose(w_left, w_right[::-1], atol=1e-15)

    # EMA with beta respects gens spacing: near-coincident checkpoints get near-equal weights.
    w_ema_skew = wsm.compute_wsm_weights(3, "ema", gens=[1000, 1001, 5000], ema_beta=0.5)
    assert abs(float(w_ema_skew[1] - w_ema_skew[0])) < 1e-3
    assert float(w_ema_skew[2]) > 3.5 * float(w_ema_skew[1])

    # Evenly spaced gens matches Tian Fig. 2 exact u = linspace(0, 1, K+1) and geometric EMA.
    even_gens = [1280, 2560, 3840, 5120]
    for mode in ("uniform", "one_minus_sqrt", "cosine"):
        np.testing.assert_allclose(
            wsm.compute_wsm_weights(4, mode, gens=even_gens),
            wsm.compute_wsm_weights(4, mode),
            atol=1e-15,
        )
    w_hl = wsm.compute_wsm_weights(4, "ema", gens=even_gens, ema_half_life=1280.0)
    w_beta = wsm.compute_wsm_weights(4, "ema", gens=even_gens, ema_beta=0.5)
    np.testing.assert_allclose(w_hl, w_beta, atol=1e-15)
    np.testing.assert_allclose(w_hl, [1 / 15, 2 / 15, 4 / 15, 8 / 15], atol=1e-15)


@pytest.mark.parametrize("k", [4, 8, 16])
def test_one_minus_sqrt_analytical_and_front_loaded(k: int) -> None:
    """Verify `1-sqrt` cumulative weights match 1 - sqrt(u), decrease, and front-load vs linear."""
    w_sqrt = wsm.compute_wsm_weights(k, "one_minus_sqrt")
    w_lin = wsm.compute_wsm_weights(k, "uniform")
    w_cos = wsm.compute_wsm_weights(k, "cosine")

    cum_sqrt = wsm.cumulative_update_weights(w_sqrt)
    cum_lin = wsm.cumulative_update_weights(w_lin)
    cum_cos = wsm.cumulative_update_weights(w_cos)

    u = np.arange(k, dtype=np.float64) / float(k)
    np.testing.assert_allclose(cum_sqrt, 1.0 - np.sqrt(u), atol=1e-14)
    np.testing.assert_allclose(cum_lin, 1.0 - u, atol=1e-14)
    np.testing.assert_allclose(cum_cos, 0.5 * (1.0 + np.cos(math.pi * u)), atol=1e-14)

    assert bool(np.all(np.diff(cum_sqrt) < 0.0))
    assert bool(np.all(np.diff(w_sqrt) < 0.0))
    assert float(w_sqrt[0]) > float(w_lin[0])
    assert bool(np.all(cum_sqrt[1:] < cum_lin[1:]))


def test_bf16_rne_edge_cases_and_negative_nan_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify BF16 RNE (-0.0, subnormals, ties, carry, overflow) and -NaN wraparound fix."""
    # Exact bit patterns: +0.0, -0.0, subnormal min, subnormal ties, normal ties, exponent carry.
    edge_vals = np.array(
        [
            0.0,
            -0.0,
            2.0**-133,  # min BF16 subnormal -> 0x0001
            2.0**-134,  # tie to even 0 -> 0x0000
            3.0 * (2.0**-134),  # tie to even 2 -> 0x0002
            1.0 + 2.0**-8,  # tie to even 1.0 -> 0x3F80
            1.0 + 2.0**-7 + 2.0**-8,  # tie to even -> 0x3F82
            float(np.float32(1.9999999)),  # exponent carry -> 2.0 (0x4000)
        ],
        dtype=np.float64,
    )
    expected_u16 = np.array(
        [0x0000, 0x8000, 0x0001, 0x0000, 0x0002, 0x3F80, 0x3F82, 0x4000], dtype="<u2"
    )
    if wsm._ml_dtypes is not None:
        np.testing.assert_array_equal(wsm._f64_to_bf16_u16(edge_vals), expected_u16)

    monkeypatch.setattr(wsm, "_ml_dtypes", None)
    np.testing.assert_array_equal(wsm._f64_to_bf16_u16(edge_vals), expected_u16)

    # Negative NaN (0xFFFFFFFF / 0xFFC00000 in FP32) MUST map to 0x7FC0, never wrap to +0.0!
    neg_nans_f64 = np.array(
        [0xFFFFFFFFFFFFFFFF, 0xFFF8000000000000, 0x7FF8000000000001], dtype="<u8"
    ).view("<f8")
    bf_nans = wsm._f64_to_bf16_u16(neg_nans_f64)
    np.testing.assert_array_equal(bf_nans, np.array([0x7FC0, 0x7FC0, 0x7FC0], dtype="<u2"))

    # save_safetensors_atomic must fail closed BEFORE cast on negative NaN and AFTER cast on overflow.
    with pytest.raises(ValueError, match="Non-finite"):
        wsm.save_safetensors_atomic(
            tmp_path / "nan.safetensors", {"w": neg_nans_f64}, {"w": "BF16"}, {}
        )
    with pytest.raises(ValueError, match="overflowed"):
        wsm.save_safetensors_atomic(
            tmp_path / "ovf.safetensors",
            {"w": np.array([3.4028235e38, -3.4028235e38], dtype=np.float64)},
            {"w": "BF16"},
            {},
        )


def test_weight_validation_fail_closed() -> None:
    """Verify invalid WSM schedule parameters raise ValueError."""
    with pytest.raises(ValueError, match="Invalid WSM"):
        wsm.compute_wsm_weights(1, "uniform")
    with pytest.raises(ValueError, match="Invalid WSM"):
        wsm.compute_wsm_weights(4, "bogus")
    with pytest.raises(ValueError, match="strictly increasing"):
        wsm.compute_wsm_weights(3, "one_minus_sqrt", gens=[100, 100, 200])
    with pytest.raises(ValueError, match="at most one"):
        wsm.compute_wsm_weights(3, "ema", ema_beta=0.9, ema_half_life=2.0)
    with pytest.raises(ValueError, match="ema_beta"):
        wsm.compute_wsm_weights(3, "ema", ema_beta=1.0)
    with pytest.raises(ValueError, match="ema_half_life"):
        wsm.compute_wsm_weights(3, "ema", ema_half_life=0.0)
    with pytest.raises(ValueError, match="non-negative"):
        wsm.compute_wsm_weights(3, "custom", custom_weights=[1.0, -0.1, 1.0])
    with pytest.raises(ValueError, match="positive"):
        wsm.compute_wsm_weights(3, "custom", custom_weights=[0.0, 0.0, 0.0])


def test_fp64_accumulation_mixed_dtypes_alignment_and_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify FP64 accumulation, 8-byte alignment, key ordering, canary/style4 hygiene, BF16 RNE."""
    dtypes = {
        "a_f16": "F16",
        "stem.w": "F32",
        "layers.0.w_qgkv": "BF16",
        "z_f64": "F64",
        "scorer.w_out": "F32",
    }
    x1 = float(np.float32(1e-3))
    vals = [
        {
            "a_f16": np.array([0.25, -0.75], dtype=np.float64),
            "stem.w": np.array([1e6, 0.25], dtype=np.float64),
            "layers.0.w_qgkv": np.array([[1.0, -2.0], [0.5, 4.0]], dtype=np.float64),
            "z_f64": np.array([1.0], dtype=np.float64),
            "scorer.w_out": np.array([1.0, 2.0, 3.0], dtype=np.float64),
        },
        {
            "a_f16": np.array([0.75, -0.25], dtype=np.float64),
            "stem.w": np.array([x1, 0.75], dtype=np.float64),
            "layers.0.w_qgkv": np.array([[2.0, -1.0], [1.5, 2.0]], dtype=np.float64),
            "z_f64": np.array([2.0], dtype=np.float64),
            "scorer.w_out": np.array([2.0, 3.0, 4.0], dtype=np.float64),
        },
        {
            "a_f16": np.array([1.25, 0.25], dtype=np.float64),
            "stem.w": np.array([-1e6, 1.25], dtype=np.float64),
            "layers.0.w_qgkv": np.array([[3.0, 0.0], [2.5, 0.0]], dtype=np.float64),
            "z_f64": np.array([3.0], dtype=np.float64),
            "scorer.w_out": np.array([3.0, 4.0, 5.0], dtype=np.float64),
        },
        {
            "a_f16": np.array([1.75, 0.75], dtype=np.float64),
            "stem.w": np.array([x1, 1.75], dtype=np.float64),
            "layers.0.w_qgkv": np.array([[4.0, 1.0], [3.5, -2.0]], dtype=np.float64),
            "z_f64": np.array([4.0], dtype=np.float64),
            "scorer.w_out": np.array([4.0, 5.0, 6.0], dtype=np.float64),
        },
    ]
    naive_f32 = np.float32(0.0)
    for arrs in vals:
        naive_f32 = np.float32(naive_f32 + np.float32(0.25) * np.float32(arrs["stem.w"][0]))
    assert abs(float(naive_f32) - 0.5 * x1) > 1e-4

    paths: list[Path] = []
    for idx, (gen, arrs) in enumerate(zip([1280, 2560, 3840, 5120], vals)):
        p = tmp_path / f"actor.eval_ema.gen{gen:05d}.safetensors"
        _write_ckpt(
            p,
            arrs,
            dtypes=dtypes,
            meta={
                "gen": str(gen),
                "canary_logit_hash": f"stalehash000000{idx}",
                "style4": f"[0.3{idx},0.18,0.12,0.11]",
            },
        )
        paths.append(p)

    out_path = tmp_path / "merged.uniform.safetensors"
    report = wsm.merge_checkpoints(paths, mode="uniform", output_path=out_path)
    assert out_path.is_file()
    assert not list(tmp_path.glob("*.tmp.*"))

    # Verify 8-byte header alignment and descending-itemsize natural offset alignment.
    raw_bytes = out_path.read_bytes()
    (hdr_len,) = struct.unpack("<Q", raw_bytes[:8])
    assert (8 + hdr_len) % 8 == 0
    hdr = json.loads(raw_bytes[8 : 8 + hdr_len].decode("utf-8"))
    tensor_keys_in_order = [k for k in hdr if k != "__metadata__"]
    assert tensor_keys_in_order == ["z_f64", "scorer.w_out", "stem.w", "a_f16", "layers.0.w_qgkv"]
    for k in tensor_keys_in_order:
        align = wsm._ST_DTYPES[hdr[k]["dtype"]][1]
        assert hdr[k]["data_offsets"][0] % align == 0

    loaded_arrs, loaded_dts, loaded_meta = _read_ckpt(out_path)
    assert loaded_dts == dtypes
    np.testing.assert_allclose(loaded_arrs["stem.w"], [0.5 * x1, 1.0], atol=1e-9)
    np.testing.assert_allclose(loaded_arrs["layers.0.w_qgkv"], [[2.5, -0.5], [2.0, 1.0]], atol=1e-3)
    np.testing.assert_allclose(loaded_arrs["a_f16"], [1.0, 0.0], atol=1e-3)
    np.testing.assert_allclose(loaded_arrs["z_f64"], [2.5], atol=1e-15)
    np.testing.assert_allclose(loaded_arrs["scorer.w_out"], [2.5, 3.5, 4.5], atol=1e-7)

    assert "canary_logit_hash" not in loaded_meta
    assert "style4" not in loaded_meta
    assert loaded_meta["wsm_latest_style4"] == "[0.33,0.18,0.12,0.11]"
    assert loaded_meta["arch"] == "5m_clean"
    assert loaded_meta["wire_version"] == "6"
    assert loaded_meta["gen"] == "5120"
    assert loaded_meta["wsm_mode"] == "uniform"
    assert loaded_meta["wsm_num_ckpts"] == "4"
    assert json.loads(loaded_meta["wsm_weights_json"]) == report["weights"]
    assert json.loads(loaded_meta["wsm_sources_json"]) == [p.name for p in paths]

    # Pure-NumPy BF16 RNE fallback matches ml_dtypes.bfloat16 bit-for-bit.
    out_fallback = tmp_path / "merged.fallback.safetensors"
    monkeypatch.setattr(wsm, "_ml_dtypes", None)
    wsm.merge_checkpoints(paths, mode="uniform", output_path=out_fallback)
    assert out_fallback.read_bytes() == out_path.read_bytes()


def test_compatibility_order_duplicate_and_parser_guards(tmp_path: Path) -> None:
    """Verify key/shape/dtype/meta/NaN, duplicate/reversed ckpts, and malformed header guards."""
    base_arr = {"stem.w": np.ones((2, 3)), "scorer.w_out": np.ones((3,))}
    p0 = _write_ckpt(tmp_path / "actor.gen100.safetensors", base_arr, meta={"gen": "100"})
    p1 = _write_ckpt(tmp_path / "actor.gen200.safetensors", base_arr, meta={"gen": "200"})

    # Duplicate paths fail closed in both resolve_checkpoints and merge_checkpoints.
    with pytest.raises(ValueError, match="Duplicate"):
        wsm.resolve_checkpoints(ckpts=[p0, p0])
    with pytest.raises(ValueError, match="Duplicate"):
        wsm.merge_checkpoints([p0, p0.parent / "." / p0.name], stats_only=True)

    # Reversed or duplicate generations fail closed unless ignore_gen_spacing=True.
    with pytest.raises(ValueError, match="strictly increasing"):
        wsm.merge_checkpoints([p1, p0], stats_only=True)
    p0_dup_gen = _write_ckpt(tmp_path / "alt.gen100.safetensors", base_arr, meta={"gen": "100"})
    with pytest.raises(ValueError, match="strictly increasing"):
        wsm.merge_checkpoints([p0, p0_dup_gen], stats_only=True)
    rep_override = wsm.merge_checkpoints([p1, p0], stats_only=True, ignore_gen_spacing=True)
    assert rep_override["generations"] is None
    assert abs(rep_override["layer_groups"]["stem"]["cos_first_last"] - 1.0) < 1e-15
    assert rep_override["layer_groups"]["stem"]["cos_first_last"] <= 1.0

    # Key, shape, dtype, and expanded metadata mismatches fail closed.
    p_key = _write_ckpt(tmp_path / "c_key.safetensors", {"stem.w": np.ones((2, 3))})
    with pytest.raises(ValueError, match="Tensor key mismatch"):
        wsm.merge_checkpoints([p0, p_key], stats_only=True)
    p_shape = _write_ckpt(
        tmp_path / "c_shape.safetensors", {"stem.w": np.ones((3, 2)), "scorer.w_out": np.ones((3,))}
    )
    with pytest.raises(ValueError, match="Spec mismatch"):
        wsm.merge_checkpoints([p0, p_shape], stats_only=True)
    p_dtype = _write_ckpt(
        tmp_path / "c_dtype.safetensors", base_arr, dtypes={"stem.w": "BF16", "scorer.w_out": "F32"}
    )
    with pytest.raises(ValueError, match="Spec mismatch"):
        wsm.merge_checkpoints([p0, p_dtype], stats_only=True)
    for field, val in (
        ("arch", "14m_clean"),
        ("wire_version", "7"),
        ("enable_s3_equiv", "1"),
        ("directed_graph_bias", "1"),
        ("rec_loops", "2"),
    ):
        pm = _write_ckpt(tmp_path / f"c_{field}.safetensors", base_arr, meta={field: val})
        with pytest.raises(ValueError, match=f"Metadata '{field}' mismatch"):
            wsm.merge_checkpoints([p0, pm], stats_only=True)

    # Malformed safetensors headers & NaN payloads fail closed.
    def _write_raw(name: str, hdr: Any, body: bytes) -> Path:
        path = tmp_path / name
        hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
        path.write_bytes(struct.pack("<Q", len(hb)) + hb + body)
        return path

    p_bad_meta = _write_raw("bad_meta.safetensors", {"__metadata__": ["not-a-dict"]}, b"")
    with pytest.raises(TypeError, match="__metadata__"):
        wsm.merge_checkpoints([p0, p_bad_meta], stats_only=True)

    p_neg_sh = _write_raw(
        "neg_sh.safetensors",
        {"stem.w": {"dtype": "F32", "shape": [-1, 3], "data_offsets": [0, 0]}},
        b"",
    )
    with pytest.raises(ValueError, match="Negative shape"):
        wsm.merge_checkpoints([p0, p_neg_sh], stats_only=True)

    p_bad_off = _write_raw(
        "bad_off.safetensors",
        {"stem.w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4, 8]}},
        b"\x00" * 4,
    )
    with pytest.raises(ValueError, match="Invalid data_offsets"):
        wsm.merge_checkpoints([p0, p_bad_off], stats_only=True)

    # Truncated header/payload triggers explicit EOF / length error.
    p_trunc = tmp_path / "trunc.safetensors"
    p_trunc.write_bytes(b"\x00\x00\x00")
    with pytest.raises(ValueError, match="Truncated"):
        wsm.merge_checkpoints([p0, p_trunc], stats_only=True)
    p_short_hdr = tmp_path / "short_hdr.safetensors"
    p_short_hdr.write_bytes(struct.pack("<Q", 64) + b"{}")
    with pytest.raises(ValueError, match="Invalid safetensors header length"):
        wsm.merge_checkpoints([p0, p_short_hdr], stats_only=True)

    raw_stem = np.full((2, 3), np.nan, dtype="<f4").tobytes()
    raw_out = np.ones((3,), dtype="<f4").tobytes()
    p_nan = _write_raw(
        "c_nan.safetensors",
        {
            "__metadata__": {"arch": "5m_clean", "wire_version": "6", "max_events": "72"},
            "stem.w": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, len(raw_stem)]},
            "scorer.w_out": {
                "dtype": "F32",
                "shape": [3],
                "data_offsets": [len(raw_stem), len(raw_stem) + len(raw_out)],
            },
        },
        raw_stem + raw_out,
    )
    with pytest.raises(ValueError, match="Non-finite"):
        wsm.merge_checkpoints([p0, p_nan], stats_only=True)


def test_ckpt_glob_numeric_gen_sort_last_n_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify --ckpt-glob sorts gen64 < gen256 < gen1024 < gen5120 and CLI works end-to-end."""
    for gen in (5120, 256, 1024, 64):
        scale = float(gen) / 1000.0
        _write_ckpt(
            tmp_path / f"actor.eval_ema.gen{gen}.safetensors",
            {
                "stem.w": np.array([1.0, scale], dtype=np.float64),
                "layers.0.w_o": np.array([2.0, -scale], dtype=np.float64),
                "event_gru.dw1_w": np.array([1.0, 0.5 * scale], dtype=np.float64),
                "scorer.w_mid": np.array([3.0, 0.25 * scale], dtype=np.float64),
                "scorer.w_out": np.array([1.0, 2.0 * scale], dtype=np.float64),
            },
            meta={"gen": str(gen), "canary_logit_hash": "deadbeef"},
        )

    glob_pat = str(tmp_path / "actor.eval_ema.gen*.safetensors")
    ordered = wsm.resolve_checkpoints(ckpt_glob=glob_pat)
    assert [wsm.extract_gen_from_path(p) for p in ordered] == [64, 256, 1024, 5120]

    tail3 = wsm.resolve_checkpoints(ckpt_glob=glob_pat, last_n=3)
    assert [wsm.extract_gen_from_path(p) for p in tail3] == [256, 1024, 5120]

    with pytest.raises(ValueError, match="last_n"):
        wsm.resolve_checkpoints(ckpt_glob=glob_pat, last_n=1)

    json_out = tmp_path / "stats.json"
    rc = wsm.main(
        ["--ckpt-glob", glob_pat, "--last-n", "3", "--stats-only", "--json-out", str(json_out)]
    )
    assert rc == 0
    stdout_rep: dict[str, Any] = json.loads(capsys.readouterr().out)
    file_rep: dict[str, Any] = json.loads(json_out.read_text(encoding="utf-8"))
    assert stdout_rep == file_rep
    assert stdout_rep["generations"] == [256, 1024, 5120]
    assert set(stdout_rep["layer_groups"]) == {
        "stem",
        "transformer",
        "event_gru",
        "scorer",
        "readout_w_out",
    }

    p_a = _write_ckpt(
        tmp_path / "a.safetensors",
        {"stem.w": np.array([3.0, 0.0]), "readout.w_tile": np.array([4.0, 0.0])},
    )
    p_b = _write_ckpt(
        tmp_path / "b.safetensors",
        {"stem.w": np.array([3.0, 4.0]), "readout.w_tile": np.array([4.0, 3.0])},
    )
    g_rep = wsm.merge_checkpoints([p_a, p_b], mode="uniform", stats_only=True)
    assert abs(g_rep["pairwise_cosine"][0][1] - math.sqrt(0.5)) < 1e-12
    assert abs(g_rep["rel_l2_from_first"][1] - 1.0) < 1e-12
    assert abs(g_rep["layer_groups"]["readout_w_out"]["l2_norm_ratio_last_vs_first"] - 1.25) < 1e-12


def test_real_v8_phase3_long_rnad_5120g_stats_only() -> None:
    """Read-only weight-space trajectory audit on real g1280..g5120 checkpoints when synced."""
    matches = sorted(_REAL_CKPT_GLOB.parent.glob(_REAL_CKPT_GLOB.name))
    if len(matches) < 2:
        pytest.skip(f"Local synced checkpoints not present at {_REAL_CKPT_GLOB}")

    paths = wsm.resolve_checkpoints(ckpt_glob=str(_REAL_CKPT_GLOB))
    report = wsm.merge_checkpoints(paths, mode="one_minus_sqrt", stats_only=True)

    assert report["stats_only"] is True
    assert report["output"] is None
    assert report["generations"] == [1280, 2560, 3840, 5120]
    assert report["num_tensors"] == 102
    assert report["total_params"] == 5_456_450
    assert report["min_pairwise_cosine"] > 0.99
    assert report["rel_l2_from_first"][0] == 0.0
    assert all(x > 0.0 for x in report["rel_l2_from_first"][1:])
    for grp in ("stem", "transformer", "event_gru", "scorer", "readout_w_out", "critic", "belief"):
        assert grp in report["layer_groups"]
        assert report["layer_groups"][grp]["l2_norms"][0] > 0.0
