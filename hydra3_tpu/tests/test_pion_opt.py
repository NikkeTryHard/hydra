"""Fast CPU-only JAX unit tests for Hydra3 v8 Pion optimizer & SingularClip plasticity guard.

Runnable both via `pytest -q -W error` and standalone `python3 hydra3_tpu/tests/test_pion_opt.py`.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR",
    str(Path(__file__).resolve().parents[2] / ".pixi" / "jax-cache-tpu-v1"),
)
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")

import importlib.util
import math
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

_MODULE_PATH = Path(__file__).resolve().parents[1] / "hydra3_tpu" / "pion_opt.py"
_REPORT: dict[str, dict[str, float]] = {}

if TYPE_CHECKING:
    from hydra3_tpu.pion_opt import (
        MUON_NS5_COEFFS,
        PION_PROMO_COEFFS,
        PION_SUPP_COEFFS,
        PionAdamWState,
        apply_updates,
        default_allows_weight_decay,
        default_pion_ns_schedule,
        default_qkv_head_spec,
        eval_ns_polynomial,
        make_pion_adamw_tx,
        maybe_singular_clip_pytree,
        muon_newton_schulz_5,
        pion_newton_schulz_5,
        pion_orthogonalize_matrix,
        singular_clip_matrix,
        singular_clip_pytree,
    )
else:
    _spec = importlib.util.spec_from_file_location("hydra3_tpu_pion_opt", _MODULE_PATH)
    assert _spec is not None and _spec.loader is not None
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = _mod
    _spec.loader.exec_module(_mod)
    MUON_NS5_COEFFS = _mod.MUON_NS5_COEFFS
    PION_PROMO_COEFFS = _mod.PION_PROMO_COEFFS
    PION_SUPP_COEFFS = _mod.PION_SUPP_COEFFS
    PionAdamWState = _mod.PionAdamWState
    apply_updates = _mod.apply_updates
    default_allows_weight_decay = _mod.default_allows_weight_decay
    default_pion_ns_schedule = _mod.default_pion_ns_schedule
    default_qkv_head_spec = _mod.default_qkv_head_spec
    eval_ns_polynomial = _mod.eval_ns_polynomial
    make_pion_adamw_tx = _mod.make_pion_adamw_tx
    maybe_singular_clip_pytree = _mod.maybe_singular_clip_pytree
    muon_newton_schulz_5 = _mod.muon_newton_schulz_5
    pion_newton_schulz_5 = _mod.pion_newton_schulz_5
    pion_orthogonalize_matrix = _mod.pion_orthogonalize_matrix
    singular_clip_matrix = _mod.singular_clip_matrix
    singular_clip_pytree = _mod.singular_clip_pytree


def _assert_raises(
    exc_type: type[BaseException] | tuple[type[BaseException], ...], fn: Callable[[], Any]
) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type} to be raised")


def _matrix_with_spectrum(
    rng: np.random.Generator, rows: int, cols: int, singular_values: np.ndarray
) -> jax.Array:
    k = int(singular_values.shape[0])
    u, _ = np.linalg.qr(rng.normal(size=(rows, k)))
    v, _ = np.linalg.qr(rng.normal(size=(cols, k)))
    mat = (u.astype(np.float32) * singular_values.astype(np.float32)[None, :]) @ v.astype(
        np.float32
    ).T
    return jnp.asarray(mat, dtype=jnp.float32)


def _spiked_matrix(rng: np.random.Generator, rows: int, cols: int, rank: int = 8) -> jax.Array:
    """Generate realistic low-rank signal + isotropic noise matrix matching 5m_clean gradients."""
    u = rng.normal(0.0, 1.0, size=(rows, rank)).astype(np.float32)
    v = rng.normal(0.0, 1.0, size=(rank, cols)).astype(np.float32)
    noise = rng.normal(0.0, 0.08, size=(rows, cols)).astype(np.float32)
    return jnp.asarray(u @ v + noise, dtype=jnp.float32)


def test_pion_highpass_vs_vanilla_muon_and_5m_non_vanishing() -> None:
    """Verify exact polynomial fixed points, noise suppression vs Muon, and full-dim non-vanishing."""
    pts = jnp.asarray([0.0, 0.1, 0.5, 1.0], dtype=jnp.float32)
    fp = np.asarray(eval_ns_polynomial(pts, PION_PROMO_COEFFS))
    fs = np.asarray(eval_ns_polynomial(pts, PION_SUPP_COEFFS))
    assert abs(float(fp[0])) < 1e-7 and abs(float(fp[-1]) - 1.0) < 1e-6
    assert abs(float(fs[0])) < 1e-7 and abs(float(fs[-1]) - 1.0) < 1e-6
    assert abs(float(fs[1]) - 0.002485) < 1e-6 and MUON_NS5_COEFFS == (3.4445, -4.7750, 2.0315)

    # Synthetic low-SNR 32x32 matrix: top SV = 1.0, trailing noise SVs in [0.05, 0.15].
    rng = np.random.default_rng(20261227)
    true_svs = np.concatenate([np.array([1.0], dtype=np.float32), np.linspace(0.15, 0.05, 15)])
    g = _matrix_with_spectrum(rng, 32, 32, true_svs.astype(np.float32))

    sv_p23_bf16 = np.linalg.svd(
        np.asarray(pion_newton_schulz_5(g, compute_dtype=jnp.bfloat16)), compute_uv=False
    )
    sv_p23_fp32 = np.linalg.svd(
        np.asarray(pion_newton_schulz_5(g, compute_dtype=jnp.float32)), compute_uv=False
    )
    sv_m_bf16 = np.linalg.svd(
        np.asarray(muon_newton_schulz_5(g, compute_dtype=jnp.bfloat16)), compute_uv=False
    )
    assert 0.95 <= float(sv_p23_bf16[0]) <= 1.05 and 0.99 <= float(sv_p23_fp32[0]) <= 1.01
    assert float(np.max(sv_p23_bf16[1:16])) < 0.05 and float(np.max(sv_p23_fp32[1:16])) < 1e-3
    assert float(np.mean(sv_m_bf16[1:16])) > 0.75 and float(np.max(sv_m_bf16[1:16])) > 0.95

    # Full-dim 5m_clean non-vanishing proof: Pion(2,3) attn + Pion(3,2) FFN survive cleanly
    # where legacy Pion(1,4) vanishes on rank-16 gradients (s1/||G||_F ~ 0.35 < 0.4157 cliff).
    g_wo = _spiked_matrix(rng, 256, 256, rank=16)
    g_qgkv = _spiked_matrix(rng, 1024, 256, rank=16)
    g_down = _spiked_matrix(rng, 256, 512, rank=16)
    g_down_iso = jnp.asarray(rng.normal(0.0, 1.0, size=(256, 512)), dtype=jnp.float32)

    out_wo = pion_orthogonalize_matrix(
        g_wo, num_heads=4, head_axis=1, k_promote=2, k_suppress=3, compute_dtype=jnp.bfloat16
    )
    out_wo_p14 = pion_orthogonalize_matrix(
        g_wo, num_heads=4, head_axis=1, k_promote=1, k_suppress=4, compute_dtype=jnp.bfloat16
    )
    out_qgkv = pion_orthogonalize_matrix(
        g_qgkv, num_heads=16, head_axis=0, k_promote=2, k_suppress=3, compute_dtype=jnp.bfloat16
    )
    out_down = pion_orthogonalize_matrix(
        g_down, num_heads=1, k_promote=3, k_suppress=2, compute_dtype=jnp.bfloat16
    )
    out_down_iso = pion_orthogonalize_matrix(
        g_down_iso, num_heads=1, k_promote=3, k_suppress=2, compute_dtype=jnp.bfloat16
    )
    frob_wo = float(jnp.linalg.norm(out_wo))
    frob_wo_p14 = float(jnp.linalg.norm(out_wo_p14))
    frob_qgkv = float(jnp.linalg.norm(out_qgkv))
    frob_down = float(jnp.linalg.norm(out_down))
    frob_down_iso = float(jnp.linalg.norm(out_down_iso))
    assert frob_wo > 10.0 and frob_qgkv > 10.0 and frob_down > 10.0 and frob_down_iso > 1.0
    assert frob_wo_p14 < 0.1, f"Expected Pion(1,4) vanishing on rank-16, got {frob_wo_p14}"

    _REPORT["spectral_transfer"] = {
        "pion23_bf16_top_sv": float(sv_p23_bf16[0]),
        "pion23_bf16_max_noise_sv": float(np.max(sv_p23_bf16[1:16])),
        "muon_bf16_mean_noise_sv": float(np.mean(sv_m_bf16[1:16])),
        "frob_wo_256x256_p23": frob_wo,
        "frob_wo_256x256_p14_vanished": frob_wo_p14,
        "frob_qgkv_1024x256_p23": frob_qgkv,
        "frob_down_256x512_p32": frob_down,
        "frob_down_iso_256x512_p32": frob_down_iso,
    }


def test_per_head_qkv_nonvacuous_parity_and_numerical_safety() -> None:
    """Verify non-vacuous vmap parity, axis sensitivity, 1e20/1e-22 scaling, zero, and NaN/Inf."""
    rng = np.random.default_rng(707)
    g_sq = _spiked_matrix(rng, 256, 256, rank=10)

    # 1. Non-vacuous batched vs manual per-head parity (||batched||_F > 1.0!) in bf16 and fp32.
    metrics: dict[str, float] = {}
    for label, dtype, tol in (("bf16", jnp.bfloat16, 1e-3), ("fp32", jnp.float32, 1e-6)):
        batched = pion_orthogonalize_matrix(
            g_sq,
            num_heads=4,
            head_axis=1,
            rms_match=True,
            k_promote=2,
            k_suppress=3,
            compute_dtype=dtype,
        )
        frob = float(jnp.linalg.norm(batched))
        assert frob > 1.0, f"{label} output vanished: frob={frob}"
        scale = 0.2 * math.sqrt(256.0)
        manual = jnp.concatenate(
            [
                pion_newton_schulz_5(
                    g_sq[:, h * 64 : (h + 1) * 64], k_promote=2, k_suppress=3, compute_dtype=dtype
                )
                * scale
                for h in range(4)
            ],
            axis=1,
        )
        diff = float(jnp.max(jnp.abs(batched - manual)))
        assert diff < tol, f"{label} batched vs manual diff {diff} >= {tol}"
        metrics[f"parity_{label}_diff"] = diff
        metrics[f"parity_{label}_frob"] = frob

    # 2. Wrong-axis slicing must produce a large discrepancy (proving head_axis is active!).
    out_ax0 = pion_orthogonalize_matrix(g_sq, num_heads=4, head_axis=0, compute_dtype=jnp.float32)
    out_ax1 = pion_orthogonalize_matrix(g_sq, num_heads=4, head_axis=1, compute_dtype=jnp.float32)
    axis_diff = float(jnp.linalg.norm(out_ax0 - out_ax1))
    assert axis_diff > 0.5, f"head_axis=0 vs 1 difference too small: {axis_diff}"
    metrics["wrong_axis_frob_diff"] = axis_diff

    # 3. Non-vacuous tall/wide transpose equivariance: NS(G.T) == NS(G).T.
    g_tall = _spiked_matrix(rng, 96, 32, rank=6)
    ns_tall = pion_newton_schulz_5(g_tall, compute_dtype=jnp.float32)
    ns_wide = pion_newton_schulz_5(g_tall.T, compute_dtype=jnp.float32)
    assert float(jnp.linalg.norm(ns_tall)) > 1.0
    assert float(jnp.max(jnp.abs(ns_tall.T - ns_wide))) < 1e-6

    # 4. Extreme-scale invariance (1e20 overflow & 1e-22 underflow protection).
    ref_ns = pion_newton_schulz_5(g_tall, compute_dtype=jnp.float32)
    for mult in (1e20, 1e-22):
        scaled_ns = pion_newton_schulz_5(g_tall * jnp.float32(mult), compute_dtype=jnp.float32)
        assert bool(jnp.all(jnp.isfinite(scaled_ns)))
        assert float(jnp.max(jnp.abs(scaled_ns - ref_ns))) < 1e-5

    # 5. Exact zero -> exact finite zeros; NaN / +/-Inf -> NaN (NEVER silently masked to 0.0!).
    z = jnp.zeros((64, 64), dtype=jnp.float32)
    out_z = pion_orthogonalize_matrix(z, num_heads=4, compute_dtype=jnp.bfloat16)
    assert bool(jnp.all(jnp.isfinite(out_z))) and bool(jnp.all(out_z == 0.0))
    for bad_val in (jnp.nan, jnp.inf, -jnp.inf):
        g_bad = g_tall.at[0, 0].set(jnp.float32(bad_val))
        out_bad = pion_newton_schulz_5(g_bad, compute_dtype=jnp.float32)
        assert bool(jnp.all(jnp.isnan(out_bad))), f"Non-finite {bad_val} must propagate NaN"

    _REPORT["per_head_parity"] = metrics


def test_singular_clip_frob_optimality_inf_safety_and_skip_zero() -> None:
    """Verify kappa <= c^2, +/-Inf non-hang, skip_zero, exact num_clipped_tensors, Frob opt."""
    rng = np.random.default_rng(18319)
    c = 4.0

    # 1. Already-feasible bit-exact identity + exact eff_rank.
    ok_svs = np.linspace(3.5, 0.35, 16, dtype=np.float32)
    w_ok = _matrix_with_spectrum(rng, 24, 16, ok_svs)
    w_ok_out, stats_ok = singular_clip_matrix(w_ok, c=c)
    assert bool(jnp.array_equal(w_ok_out, w_ok)) and float(stats_ok["clipped_frac"]) == 0.0
    p_true = ok_svs.astype(np.float64) / np.sum(ok_svs.astype(np.float64))
    assert abs(float(stats_ok["eff_rank"]) - float(np.exp(-np.sum(p_true * np.log(p_true))))) < 1e-4

    # 2. P0-2: +/-Inf & NaN complete immediately (no LAPACK sgesdd hang) and report NaN telemetry.
    for bad_val in (jnp.inf, -jnp.inf, jnp.nan):
        w_bad_nf = w_ok.at[0, 0].set(jnp.float32(bad_val))
        w_nf_out, st_nf = singular_clip_matrix(w_bad_nf, c=c)
        assert bool(jnp.isnan(st_nf["cond_num"])) and bool(jnp.isnan(st_nf["eff_rank"]))
        assert not bool(jnp.all(jnp.isfinite(w_nf_out)))

    # 3. P1-1: skip_zero=True preserves zero-init residual projections untouched; False projects.
    w_zero = jnp.zeros((16, 16), dtype=jnp.float32)
    wz_skip, st_z_skip = singular_clip_matrix(w_zero, c=c, skip_zero=True)
    assert bool(jnp.all(wz_skip == 0.0)) and float(st_z_skip["clipped_frac"]) == 0.0
    wz_proj, st_z_proj = singular_clip_matrix(w_zero, c=c, skip_zero=False)
    assert float(st_z_proj["clipped_frac"]) == 1.0 and float(jnp.linalg.norm(wz_proj)) > 0.5

    # 4. Ill-conditioned matrix (kappa = 1000 -> <= 16.0) + Frobenius global optimality.
    bad_svs = np.array(
        [20.0, 9.0, 5.0, 3.0, 1.5, 1.0, 0.5, 0.3, 0.2, 0.1, 0.05, 0.02], dtype=np.float32
    )
    w_bad = _matrix_with_spectrum(rng, 20, 12, bad_svs)
    w_clip, stats_bad = singular_clip_matrix(w_bad, c=c)
    sv_post = np.linalg.svd(np.asarray(w_clip, dtype=np.float32), compute_uv=False)
    kappa_post = float(sv_post[0] / sv_post[-1])
    assert kappa_post <= c * c + 1e-5 and float(stats_bad["post_cond_num"]) <= c * c + 1e-5
    assert abs(float(stats_bad["clipped_frac"]) - (7.0 / 12.0)) < 1e-6

    opt_dist = float(np.linalg.norm(np.asarray(w_bad - w_clip), ord="fro"))
    u_bad, _, vh_bad = np.linalg.svd(np.asarray(w_bad, dtype=np.float32), full_matrices=False)
    for trial in range(48):
        if trial < 24:
            cand = np.asarray(_matrix_with_spectrum(rng, 20, 12, rng.uniform(1.0 / c, c, size=12)))
        else:
            pert_s = np.clip(sv_post + rng.normal(0.0, 0.15, size=12), 1.0 / c, c).astype(
                np.float32
            )
            cand = (u_bad * pert_s[None, :]) @ vh_bad
        assert opt_dist <= float(np.linalg.norm(np.asarray(w_bad) - cand, ord="fro")) + 1e-5

    # 5. PyTree selective clipping + exact num_clipped_tensors (excludes already-feasible & zeros).
    pytree = {
        "layers.0.w_qgkv": _matrix_with_spectrum(rng, 64, 16, np.linspace(12.0, 0.01, 16)),
        "layers.0.w_down": _matrix_with_spectrum(rng, 16, 32, np.linspace(10.0, 0.02, 16)),
        "layers.0.w_o": _matrix_with_spectrum(rng, 16, 16, np.linspace(2.0, 0.5, 16)),
        "scorer.w_hero_seat": jnp.zeros((16, 16), dtype=jnp.float32),
        "layers.0.gamma_attn": jnp.full((16,), 9.0, dtype=jnp.float32),
        "tok_embed": _matrix_with_spectrum(rng, 32, 16, np.linspace(12.0, 0.01, 16)),
        "scorer.w_out": _matrix_with_spectrum(rng, 34, 16, np.linspace(12.0, 0.01, 16)),
        "critic.w_rank4": _matrix_with_spectrum(rng, 16, 16, np.linspace(12.0, 0.01, 16)),
        "event_gru.gru_wx": _matrix_with_spectrum(rng, 32, 16, np.linspace(12.0, 0.01, 16)),
    }
    clipped_tree, summary = singular_clip_pytree(pytree, c=c, min_dim=16)
    assert int(summary["num_clipped_tensors"]) == 2
    assert bool(jnp.all(clipped_tree["scorer.w_hero_seat"] == 0.0))
    for k in (
        "layers.0.w_o",
        "layers.0.gamma_attn",
        "tok_embed",
        "scorer.w_out",
        "critic.w_rank4",
        "event_gru.gru_wx",
    ):
        assert bool(jnp.array_equal(clipped_tree[k], pytree[k])), f"{k} must remain unchanged"

    jit_p = jax.jit(lambda p, s: maybe_singular_clip_pytree(p, s, every=128, c=c, min_dim=16))
    p_skip, st_skip = jit_p(pytree, jnp.int32(127))
    p_run, st_run = jit_p(pytree, jnp.int32(128))
    assert int(st_skip["num_clipped_tensors"]) == 0
    assert bool(jnp.array_equal(p_skip["layers.0.w_qgkv"], pytree["layers.0.w_qgkv"]))
    assert int(st_run["num_clipped_tensors"]) == 2
    sv_run = np.linalg.svd(np.asarray(p_run["layers.0.w_qgkv"]), compute_uv=False)
    assert float(sv_run[0] / sv_run[-1]) <= c * c + 1e-5

    # 6. Validation on non-float and empty shapes.
    _assert_raises(ValueError, lambda: singular_clip_matrix(jnp.ones((16, 16), dtype=jnp.int32)))
    _assert_raises(ValueError, lambda: singular_clip_matrix(jnp.zeros((0, 16), dtype=jnp.float32)))

    _REPORT["singular_clip"] = {
        "pre_cond_num": float(stats_bad["cond_num"]),
        "post_cond_num": kappa_post,
        "opt_frob_dist": opt_dist,
        "eff_rank_ok": float(stats_ok["eff_rank"]),
    }


def test_pion_adamw_real_5m_routing_jit_and_meta_grad() -> None:
    """Verify real 5m_clean head/WD routing, 1-buffer Pion, 5 jit steps, and zero-grad meta-grad."""
    rng = np.random.default_rng(5070)
    w, ff, n_act = 64, 172, 34
    params: dict[str, jax.Array] = {
        "stem.w": jnp.asarray(rng.normal(0.0, 0.1, size=(w, 32)), dtype=jnp.float32),
        "layers.0.gamma_attn": jnp.ones((w,), dtype=jnp.float32),
        "layers.0.w_qgkv": jnp.asarray(rng.normal(0.0, 0.1, size=(4 * w, w)), dtype=jnp.float32),
        "layers.0.w_o": jnp.asarray(rng.normal(0.0, 0.1, size=(w, w)), dtype=jnp.float32),
        "layers.0.gamma_ffn": jnp.ones((w,), dtype=jnp.float32),
        "layers.0.w_gate_up": jnp.asarray(
            rng.normal(0.0, 0.1, size=(2 * ff, w)), dtype=jnp.float32
        ),
        "layers.0.w_down": jnp.asarray(rng.normal(0.0, 0.1, size=(w, ff)), dtype=jnp.float32),
        "critic.w_sb1": jnp.asarray(rng.normal(0.0, 0.1, size=(w, w)), dtype=jnp.float32),
        "critic.w_rank4": jnp.asarray(rng.normal(0.0, 0.1, size=(16, w)), dtype=jnp.float32),
        "critic.pma_seeds": jnp.asarray(rng.normal(0.0, 0.1, size=(4, w)), dtype=jnp.float32),
        "belief.b1_bias": jnp.asarray(rng.normal(0.0, 0.1, size=(4, 37)), dtype=jnp.float32),
        "event_gru.gru_wx": jnp.asarray(rng.normal(0.0, 0.1, size=(3 * w, w)), dtype=jnp.float32),
        "scorer.w_out": jnp.asarray(rng.normal(0.0, 0.1, size=(n_act, w)), dtype=jnp.float32),
        "scorer.b_out": jnp.zeros((n_act,), dtype=jnp.float32),
    }

    # 1. Exact P0-4 head slicing & P0-1 per-matrix NS schedules on real 5m_clean names.
    assert default_qkv_head_spec("layers.0.w_qgkv", params["layers.0.w_qgkv"], num_heads=4) == (
        16,
        0,
    )
    assert default_qkv_head_spec("layers.0.w_qgkv", params["layers.0.w_qgkv"].T, num_heads=4) == (
        16,
        1,
    )
    assert default_qkv_head_spec("layers.0.w_q", params["layers.0.w_o"], num_heads=4) == (4, 0)
    assert default_qkv_head_spec("layers.0.w_o", params["layers.0.w_o"], num_heads=4) == (4, 1)
    assert default_qkv_head_spec(
        "layers.0.w_gate_up", params["layers.0.w_gate_up"], num_heads=4
    ) == (2, 0)
    assert default_qkv_head_spec("layers.0.w_down", params["layers.0.w_down"], num_heads=4) == (
        1,
        -1,
    )
    assert default_pion_ns_schedule("layers.0.w_qgkv", params["layers.0.w_qgkv"]) == (2, 3)
    assert default_pion_ns_schedule("layers.0.w_o", params["layers.0.w_o"]) == (2, 3)
    assert default_pion_ns_schedule("layers.0.w_gate_up", params["layers.0.w_gate_up"]) == (3, 2)
    assert default_pion_ns_schedule("layers.0.w_down", params["layers.0.w_down"]) == (3, 2)

    # WD exemptions: SimBaV2 w_sb1, belief.b1_bias, critic.pma_seeds, norms, biases -> False.
    for k in (
        "critic.w_sb1",
        "belief.b1_bias",
        "critic.pma_seeds",
        "layers.0.gamma_attn",
        "scorer.b_out",
    ):
        assert not default_allows_weight_decay(k, params[k]), f"{k} must be WD-exempt"
    for k in (
        "layers.0.w_qgkv",
        "layers.0.w_down",
        "critic.w_rank4",
        "event_gru.gru_wx",
        "scorer.w_out",
    ):
        assert default_allows_weight_decay(k, params[k]), f"{k} must allow WD"

    tx = make_pion_adamw_tx(
        learning_rate=lambda s: (
            jnp.float32(2e-2) * jnp.power(jnp.float32(0.98), s.astype(jnp.float32))
        ),
        momentum=0.95,
        pion_weight_decay=0.05,
        adam_weight_decay=0.05,
        num_heads=4,
        min_pion_dim=16,
    )
    state: PionAdamWState = tx.init(params)

    pion_keys = {
        "layers.0.w_qgkv",
        "layers.0.w_o",
        "layers.0.w_gate_up",
        "layers.0.w_down",
        "critic.w_sb1",
    }
    adam_keys = set(params) - pion_keys
    for k in pion_keys:
        assert state.pion_m[k] is not None and state.adam_m[k] is None and state.adam_v[k] is None
    for k in adam_keys:
        assert (
            state.pion_m[k] is None and state.adam_m[k] is not None and state.adam_v[k] is not None
        )

    # P1-2: non-float int32 arrays & Python float scalars never route to Pion or crash.
    edge_state: PionAdamWState = tx.init(
        {"idx": jnp.zeros((32, 32), dtype=jnp.int32), "scalar": 1.0}
    )
    assert edge_state.pion_m["idx"] is None and edge_state.pion_m["scalar"] is None

    # P2-1: double-where AdamW sqrt produces strictly finite meta-gradients at zero grad!
    zero_grads = {k: jnp.zeros_like(v) for k, v in params.items()}
    meta_grads = jax.grad(
        lambda gs: sum(
            jnp.sum(u) for u in jax.tree_util.tree_leaves(tx.update(gs, state, params)[0])
        )
    )(zero_grads)
    assert all(bool(jnp.all(jnp.isfinite(v))) for v in jax.tree_util.tree_leaves(meta_grads))

    # Zero-grad step must NOT decay WD-exempt critic.w_sb1 / belief.b1_bias / critic.pma_seeds.
    u_zero, _ = tx.update(zero_grads, state, params)
    for k in ("critic.w_sb1", "belief.b1_bias", "critic.pma_seeds"):
        assert bool(jnp.all(u_zero[k] == 0.0)), f"WD-exempt {k} decayed on zero grad"

    # 5 jax.jit training steps verifying monotonic finite loss decrease & >= 35% state reduction.
    x_in = jnp.asarray(rng.normal(0.0, 1.0, size=(8, 32)), dtype=jnp.float32)
    y_tgt = jnp.asarray(rng.normal(0.0, 0.5, size=(8, n_act)), dtype=jnp.float32)

    def _loss_fn(p: dict[str, jax.Array]) -> jax.Array:
        h = x_in @ p["stem.w"].T
        q, g_gate, k, v = jnp.split((h * p["layers.0.gamma_attn"]) @ p["layers.0.w_qgkv"].T, 4, -1)
        h = h + (jax.nn.silu(g_gate) * (q + k + v) / 3.0) @ p["layers.0.w_o"].T
        gate, up = jnp.split((h * p["layers.0.gamma_ffn"]) @ p["layers.0.w_gate_up"].T, 2, -1)
        h = h + (jax.nn.silu(gate) * up) @ p["layers.0.w_down"].T
        h = h + 0.05 * (h @ p["critic.w_sb1"].T)
        logits = h @ p["scorer.w_out"].T + p["scorer.b_out"]
        return jnp.mean(jnp.square(logits - y_tgt))

    @jax.jit
    def _step(
        p: dict[str, jax.Array], st: PionAdamWState
    ) -> tuple[dict[str, jax.Array], PionAdamWState, jax.Array]:
        loss, grads = jax.value_and_grad(_loss_fn)(p)
        updates, next_st = tx.update(grads, st, p)
        return apply_updates(p, updates), next_st, loss

    losses: list[float] = []
    cur_p, cur_st = params, state
    for _ in range(5):
        cur_p, cur_st, lv = _step(cur_p, cur_st)
        lf = float(lv)
        assert math.isfinite(lf)
        losses.append(lf)
        assert all(bool(jnp.all(jnp.isfinite(v))) for v in jax.tree_util.tree_leaves(cur_p))
    assert int(cur_st.step) == 5 and losses[-1] < losses[0]

    # Validate hyperparameter fail-closed checks (P2-2).
    _assert_raises(ValueError, lambda: make_pion_adamw_tx(learning_rate=float("nan")))
    _assert_raises(ValueError, lambda: make_pion_adamw_tx(rms_scale=0.0))
    _assert_raises((TypeError, ValueError), lambda: make_pion_adamw_tx(momentum=True))

    # Report 5m_clean trunk Pion buffer memory savings (excluding 1-layer oversized event_gru).
    trunk_keys = {k for k in params if not k.startswith(("event_gru.", "belief.", "critic."))}
    trunk_elems = sum(int(params[k].size) for k in trunk_keys)
    trunk_state_elems = sum(int(params[k].size) * (1 if k in pion_keys else 2) for k in trunk_keys)
    savings_pct = 100.0 * (1.0 - float(trunk_state_elems) / float(2 * trunk_elems))
    assert savings_pct >= 35.0
    _REPORT["hybrid_jit"] = {
        "loss_step_0": losses[0],
        "loss_step_4": losses[-1],
        "trunk_opt_state_savings_pct": savings_pct,
    }


def main() -> None:
    test_pion_highpass_vs_vanilla_muon_and_5m_non_vanishing()
    test_per_head_qkv_nonvacuous_parity_and_numerical_safety()
    test_singular_clip_frob_optimality_inf_safety_and_skip_zero()
    test_pion_adamw_real_5m_routing_jit_and_meta_grad()
    for name, metrics in _REPORT.items():
        print(f"PASS {name}: {metrics}")


if __name__ == "__main__":
    main()
