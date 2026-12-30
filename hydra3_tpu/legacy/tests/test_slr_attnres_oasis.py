"""Fast CPU-only JAX unit tests for S-LR-AttnRes, OASIS Softmax_1, and Saunshi block reg.

Runnable both via `pytest` and standalone `python3 hydra3_tpu/tests/test_slr_attnres_oasis.py`.
"""

from __future__ import annotations

# ruff: noqa: E402
import importlib.util
import math
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")

import jax
import jax.numpy as jnp
import numpy as np

_MODULE_PATH = (
    Path(__file__).resolve().parents[2] / "hydra3_tpu" / "legacy" / "slr_attnres_oasis.py"
)
_REPORT: dict[str, dict[str, float]] = {}

if TYPE_CHECKING:
    from hydra3_tpu.legacy.slr_attnres_oasis import (
        OASIS_BETA_INIT,
        count_slr_attnres_params,
        init_slr_attnres_params,
        measure_kurtosis_and_max_norm,
        oasis_beta_from_raw,
        saunshi_cosine_block_reg,
        saunshi_stack_cosine_reg,
        slr_attnres_combine,
        slr_attnres_param_summary,
        slr_attnres_residual_delta,
        softmax1,
        softmax1_with_null_mass,
    )
else:
    _spec = importlib.util.spec_from_file_location("hydra3_tpu_slr_attnres_oasis", _MODULE_PATH)
    assert _spec is not None and _spec.loader is not None
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = _mod
    _spec.loader.exec_module(_mod)
    OASIS_BETA_INIT = _mod.OASIS_BETA_INIT
    count_slr_attnres_params = _mod.count_slr_attnres_params
    init_slr_attnres_params = _mod.init_slr_attnres_params
    measure_kurtosis_and_max_norm = _mod.measure_kurtosis_and_max_norm
    oasis_beta_from_raw = _mod.oasis_beta_from_raw
    saunshi_cosine_block_reg = _mod.saunshi_cosine_block_reg
    saunshi_stack_cosine_reg = _mod.saunshi_stack_cosine_reg
    slr_attnres_combine = _mod.slr_attnres_combine
    slr_attnres_param_summary = _mod.slr_attnres_param_summary
    slr_attnres_residual_delta = _mod.slr_attnres_residual_delta
    softmax1 = _mod.softmax1
    softmax1_with_null_mass = _mod.softmax1_with_null_mass


def _assert_raises_value_error(fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError(f"Expected ValueError from {fn.__name__}")


def test_softmax1_bounds_masking_extremes_and_grad_safety() -> None:
    """Verify Softmax_1 bounds, +/-1e4 stability, +inf/NaN/axis guards, and -inf -> softmax."""
    rng = np.random.default_rng(260517887)
    logits = jnp.asarray(rng.normal(0.0, 2.0, size=(8, 4, 12)), dtype=jnp.float32)

    weights, null_mass = softmax1_with_null_mass(logits, axis=-1)
    assert bool(jnp.array_equal(weights, softmax1(logits, axis=-1)))
    prob_sum = jnp.sum(weights, axis=-1)
    assert bool(jnp.all(weights >= 0.0)) and bool(jnp.all(prob_sum < 1.0))
    assert bool(jnp.all(null_mass > 0.0)) and bool(jnp.all(null_mass <= 1.0))
    assert float(jnp.max(jnp.abs(prob_sum + null_mass - 1.0))) < 1e-6

    for z_ext, nb in (
        (jnp.asarray([1e4, 1e4 - 1.0, -1e4], dtype=jnp.float32), 0.0),
        (jnp.asarray([-1e4, -1e4, -1e4], dtype=jnp.float32), 0.0),
        (jnp.asarray([1e4, 1e4], dtype=jnp.float32), 1e4),
    ):
        w_e, nm_e = softmax1_with_null_mass(z_ext, axis=-1, null_bias=nb)
        g_e = jax.grad(lambda x, b=nb: jnp.sum(softmax1(x, axis=-1, null_bias=b) ** 2))(z_ext)
        assert bool(jnp.all(jnp.isfinite(w_e))) and bool(jnp.isfinite(nm_e))
        assert bool(jnp.all(jnp.isfinite(g_e)))
    w_match, nm_match = softmax1_with_null_mass(
        jnp.asarray([1e4, 1e4], dtype=jnp.float32), axis=-1, null_bias=1e4
    )
    assert float(jnp.max(jnp.abs(w_match - 1.0 / 3.0))) < 1e-6
    assert abs(float(nm_match) - 1.0 / 3.0) < 1e-6

    # Partial and all-masked rows (finite and -inf null_bias): exact 0.0 and finite grads.
    z_m = jnp.asarray([[1.0, 1e4, -2.0], [5.0, -5.0, 0.0], [1e4, -1e4, 3.0]], dtype=jnp.float32)
    mask = jnp.asarray([[True, False, True], [False, False, False], [True, True, False]])
    w_m, nm_m = softmax1_with_null_mass(z_m, axis=-1, mask=mask)
    assert (
        float(w_m[0, 1]) == 0.0
        and bool(jnp.all(w_m[1] == 0.0))
        and abs(float(nm_m[1]) - 1.0) < 1e-7
    )
    assert float(jnp.max(jnp.abs(jnp.sum(w_m, axis=-1) + nm_m - 1.0))) < 1e-6
    g_m = jax.grad(lambda x: jnp.sum(softmax1(x, axis=-1, mask=mask) * jnp.arange(3.0)))(z_m)
    assert (
        bool(jnp.all(jnp.isfinite(g_m)))
        and float(g_m[0, 1]) == 0.0
        and bool(jnp.all(g_m[1] == 0.0))
    )
    w_mi, nm_mi = softmax1_with_null_mass(z_m, axis=-1, mask=mask, null_bias=-jnp.inf)
    g_mi = jax.grad(
        lambda x: jnp.sum(softmax1(x, axis=-1, mask=mask, null_bias=-jnp.inf) * jnp.arange(3.0))
    )(z_m)
    assert (
        bool(jnp.all(w_mi[1] == 0.0))
        and float(nm_mi[1]) == 0.0
        and bool(jnp.all(jnp.isfinite(g_mi)))
    )

    # P1 #2: null_bias=+inf -> exact (0.0, 1.0) with finite grads; NaN propagates cleanly.
    z_fin = jnp.asarray([1.0, 1e4, -3.0], dtype=jnp.float32)
    w_pinf, nm_pinf = softmax1_with_null_mass(z_fin, axis=-1, null_bias=jnp.inf)
    assert bool(jnp.all(w_pinf == 0.0)) and float(nm_pinf) == 1.0
    g_pinf_z, g_pinf_b = jax.grad(
        lambda x, b: (
            jnp.sum(softmax1_with_null_mass(x, axis=-1, null_bias=b)[0])
            + softmax1_with_null_mass(x, axis=-1, null_bias=b)[1]
        ),
        argnums=(0, 1),
    )(z_fin, jnp.float32(jnp.inf))
    assert bool(jnp.all(jnp.isfinite(g_pinf_z))) and bool(jnp.isfinite(g_pinf_b))

    w_nb_nan, nm_nb_nan = softmax1_with_null_mass(z_fin, axis=-1, null_bias=jnp.nan)
    assert bool(jnp.all(jnp.isnan(w_nb_nan))) and bool(jnp.isnan(nm_nb_nan))
    w_inf_inf, nm_inf_inf = softmax1_with_null_mass(
        jnp.asarray([jnp.inf, 1.0], dtype=jnp.float32), axis=-1, null_bias=jnp.inf
    )
    assert bool(jnp.all(jnp.isnan(w_inf_inf))) and bool(jnp.isnan(nm_inf_inf))
    w_z_nan, nm_z_nan = softmax1_with_null_mass(
        jnp.asarray([jnp.nan, 1.0], dtype=jnp.float32), axis=-1, null_bias=0.0
    )
    assert bool(jnp.all(jnp.isnan(w_z_nan))) and bool(jnp.isnan(nm_z_nan))

    # P2 #6: out-of-bounds and bool axis validation.
    for bad_axis in (99, -4, 3, True):
        _assert_raises_value_error(softmax1_with_null_mass, logits, axis=bad_axis)

    # null_bias -> -inf recovers exact standard softmax and matching gradients.
    w_inf, nm_inf = softmax1_with_null_mass(logits, axis=-1, null_bias=-jnp.inf)
    w_neg, nm_neg = softmax1_with_null_mass(logits, axis=-1, null_bias=-1e4)
    w_ref = jax.nn.softmax(logits, axis=-1)
    max_inf_err = float(jnp.max(jnp.abs(w_inf - w_ref)))
    assert max_inf_err < 1e-6 and float(jnp.max(jnp.abs(w_neg - w_ref))) < 1e-6
    assert float(jnp.max(jnp.abs(nm_inf))) == 0.0 and float(jnp.max(jnp.abs(nm_neg))) == 0.0
    probe = jnp.asarray(rng.normal(size=logits.shape), dtype=jnp.float32)
    g_s1 = jax.grad(lambda x: jnp.sum(softmax1(x, axis=-1, null_bias=-jnp.inf) * probe))(logits)
    g_ref = jax.grad(lambda x: jnp.sum(jax.nn.softmax(x, axis=-1) * probe))(logits)
    assert float(jnp.max(jnp.abs(g_s1 - g_ref))) < 1e-5
    z_fd, b_fd, eps_fd = jnp.asarray([0.5, -0.7, 1.3], dtype=jnp.float32), jnp.float32(0.25), 1e-3
    g_b = float(jax.grad(lambda b: softmax1_with_null_mass(z_fd, axis=-1, null_bias=b)[1])(b_fd))
    fd_b = float(
        softmax1_with_null_mass(z_fd, axis=-1, null_bias=b_fd + eps_fd)[1]
        - softmax1_with_null_mass(z_fd, axis=-1, null_bias=b_fd - eps_fd)[1]
    ) / (2.0 * eps_fd)
    assert abs(g_b - fd_b) < 1e-4
    _REPORT["softmax1"] = {
        "sum_plus_null_err": float(jnp.max(jnp.abs(prob_sum + null_mass - 1.0))),
        "neg_inf_softmax_err": max_inf_err,
        "null_bias_fd_err": abs(g_b - fd_b),
    }


def test_slr_attnres_param_budget_zero_init_and_jit() -> None:
    """Verify <=768 param budget, 0% key-cache tail slice, 0.0 warm-start, JIT & P2 #7."""
    p32 = count_slr_attnres_params(num_layers=6, num_blocks=3, key_rank=32)
    p64 = count_slr_attnres_params(num_layers=6, num_blocks=3, key_rank=64)
    assert p32 == 384 and p64 == 768
    assert all(count_slr_attnres_params(6, 3, r) <= 768 for r in (32, 40, 48, 56, 64))
    s32 = slr_attnres_param_summary(num_layers=6, num_blocks=3, key_rank=32)
    s64 = slr_attnres_param_summary(num_layers=6, num_blocks=3, key_rank=64)
    assert s32["extra_key_cache_bytes"] == 0 and float(s64["pct_of_base"]) < 0.015
    assert sum(int(a.size) for a in init_slr_attnres_params(6, 32).values()) == p32
    assert abs(float(oasis_beta_from_raw()) - OASIS_BETA_INIT) < 5e-4

    rng = np.random.default_rng(260709694)
    sources = jnp.asarray(rng.normal(0.0, 1.0, size=(3, 16, 39, 256)), dtype=jnp.float32)
    q_zero = jnp.zeros((32,), dtype=jnp.float32)
    q_rand = jnp.asarray(rng.normal(0.0, 0.5, size=(32,)), dtype=jnp.float32)

    comb_s1, w_s1 = slr_attnres_combine(sources, q_zero, key_rank=32, use_softmax1=True)
    comb_sm, w_sm = slr_attnres_combine(sources, q_zero, key_rank=32, use_softmax1=False)
    assert comb_s1.shape == (16, 39, 256) and comb_sm.shape == (16, 39, 256)
    assert w_s1.shape == (3, 16, 39)
    assert float(jnp.max(jnp.abs(w_s1 - 0.25))) < 1e-6
    assert float(jnp.max(jnp.abs(w_sm - 1.0 / 3.0))) < 1e-6

    # N=1 with softmax1 retains active null path (weight = 0.5 at query_r=0, < 1).
    _, w_single = slr_attnres_combine(sources[:1], q_zero, key_rank=32, use_softmax1=True)
    assert float(jnp.max(jnp.abs(w_single - 0.5))) < 1e-6

    # Tail-slice invariance, zero-init warm-start bypass, and OASIS token-to-depth coupling.
    _, w_orig = slr_attnres_combine(sources, q_rand, key_rank=32)
    _, w_pert = slr_attnres_combine(sources.at[..., :-32].add(7.5), q_rand, key_rank=32)
    assert bool(jnp.array_equal(w_orig, w_pert))
    alpha_zero = jnp.float32(0.0)
    out_ws, w_ws = slr_attnres_residual_delta(
        [sources[0], sources[1], sources[2]], q_zero, alpha_zero, key_rank=32
    )
    ws_err = float(jnp.max(jnp.abs(out_ws - sources[-1])))
    assert ws_err == 0.0 and float(jnp.max(jnp.abs(w_ws - 0.25))) < 1e-6
    out_full, _ = slr_attnres_residual_delta(sources, q_rand, jnp.float32(1.0), key_rank=32)
    assert float(jnp.max(jnp.abs(out_full - slr_attnres_combine(sources, q_rand)[0]))) < 1e-6

    psi_b = jnp.stack([jnp.full((16, 39), v, dtype=jnp.float32) for v in (0.95, 0.05, 0.05)])
    psi_tok = jnp.full((16, 39), 0.95, dtype=jnp.float32)
    _, w_cb = slr_attnres_combine(
        sources, q_zero, null_coupling_beta=jnp.float32(2.0), token_null_mass=psi_b
    )
    _, w_ct = slr_attnres_combine(
        sources, q_zero, null_coupling_beta=jnp.float32(2.0), token_null_mass=psi_tok
    )
    assert float(jnp.mean(w_cb[0])) < float(jnp.mean(w_cb[1]))
    assert float(jnp.mean(jnp.sum(w_ct, axis=0))) < 0.75

    # P2 #7b: reject token-level / scalar token_null_mass when use_softmax1=False.
    _assert_raises_value_error(
        slr_attnres_combine, sources, q_zero, use_softmax1=False, token_null_mass=psi_tok
    )
    _assert_raises_value_error(
        slr_attnres_combine, sources, q_zero, use_softmax1=False, token_null_mass=jnp.float32(0.5)
    )
    _, w_ablate = slr_attnres_combine(
        sources,
        q_zero,
        use_softmax1=False,
        null_coupling_beta=jnp.float32(2.0),
        token_null_mass=psi_b,
    )
    assert float(jnp.mean(w_ablate[0])) < float(jnp.mean(w_ablate[1]))

    # P2 #7a: overflow-proof key RMSNorm for sources scaled to 1e19, 1e30, and all-zero.
    for scale in (1e19, 1e30):
        s_huge = sources * jnp.float32(scale)
        y_h, w_h = slr_attnres_combine(s_huge, q_rand, key_rank=32)
        assert bool(jnp.all(jnp.isfinite(y_h))) and bool(jnp.all(jnp.isfinite(w_h)))
        assert float(jnp.max(jnp.abs(w_h - w_orig))) < 1e-5
        gs_h, gq_h = jax.grad(
            lambda s_, q_: jnp.mean(slr_attnres_combine(s_, q_, key_rank=32)[1] ** 2),
            argnums=(0, 1),
        )(s_huge, q_rand)
        assert bool(jnp.all(jnp.isfinite(gs_h))) and bool(jnp.all(jnp.isfinite(gq_h)))
    s_zero = jnp.zeros_like(sources)
    gs_z, gq_z = jax.grad(
        lambda s_, q_: jnp.mean(slr_attnres_combine(s_, q_, key_rank=32)[0] ** 2),
        argnums=(0, 1),
    )(s_zero, q_rand)
    assert bool(jnp.all(jnp.isfinite(gs_z))) and bool(jnp.all(jnp.isfinite(gq_z)))

    @jax.jit
    def _vg(
        srcs: jax.Array, q: jax.Array, gate: jax.Array, beta: jax.Array, psi: jax.Array
    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
        def _loss(s_: jax.Array, q_: jax.Array, g_: jax.Array, b_: jax.Array) -> jax.Array:
            y, _ = slr_attnres_residual_delta(
                s_, q_, g_, key_rank=32, null_coupling_beta=b_, token_null_mass=psi
            )
            return jnp.mean(y * y)

        return jax.value_and_grad(_loss, argnums=(0, 1, 2, 3))(srcs, q, gate, beta)

    loss_ws, grads_ws = _vg(sources, q_zero, alpha_zero, jnp.float32(OASIS_BETA_INIT), psi_b)
    assert math.isfinite(float(loss_ws)) and abs(float(grads_ws[2])) > 1e-6
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in grads_ws)

    loss_a, grads_a = _vg(
        sources.astype(jnp.bfloat16), q_rand, jnp.float32(0.5), jnp.float32(OASIS_BETA_INIT), psi_b
    )
    assert math.isfinite(float(loss_a)) and float(jnp.linalg.norm(grads_a[1])) > 1e-6
    assert abs(float(grads_a[3])) > 1e-7 and all(bool(jnp.all(jnp.isfinite(g))) for g in grads_a)

    _REPORT["slr_attnres"] = {
        "params_d6_n3_r32": float(p32),
        "params_d6_n3_r64": float(p64),
        "pct_of_5m_r32": float(s32["pct_of_base"]),
        "pct_of_5m_r64": float(s64["pct_of_base"]),
        "warm_start_max_abs_err": ws_err,
        "step0_gate_grad": float(grads_ws[2]),
    }


def test_oasis_softmax1_suppresses_null_token_outlier_vs_standard_softmax() -> None:
    """Verify Softmax_1 null routing, deep kurtosis suppression, and P1 #3 overflow safety."""
    z_dead = jnp.asarray([-5.0, -6.0, -7.0], dtype=jnp.float32)
    vals_unit = jnp.eye(3, dtype=jnp.float32)
    p_std = jax.nn.softmax(z_dead, axis=-1)
    p_s1, null_s1 = softmax1_with_null_mass(z_dead, axis=-1)
    norm_std = float(jnp.linalg.norm(p_std @ vals_unit))
    norm_s1 = float(jnp.linalg.norm(p_s1 @ vals_unit))
    assert abs(float(jnp.sum(p_std)) - 1.0) < 1e-6 and norm_std > 0.65
    assert float(null_s1) > 0.9899 and float(jnp.sum(p_s1)) < 0.011 and norm_s1 < 0.02
    assert float(softmax1_with_null_mass(z_dead - 0.5, axis=-1)[1]) > 0.993

    rng = np.random.default_rng(2605)
    b_sz, s_len, width, key_rank = 16, 39, 256, 32
    base_act = jnp.asarray(rng.normal(0.0, 1.0, size=(b_sz, s_len, width)), dtype=jnp.float32)
    dead_mask = (jnp.arange(s_len)[None, :, None] == 0).astype(jnp.float32)
    q_dir = jnp.zeros((key_rank,), dtype=jnp.float32).at[0].set(6.0)
    sink_vec = jnp.zeros((b_sz, s_len, width), dtype=jnp.float32).at[..., 0].set(45.0)

    def _dkey(lead: float) -> jax.Array:
        return jnp.full((b_sz, s_len, key_rank), -0.25, dtype=jnp.float32).at[..., 0].set(lead)

    src0 = jnp.where(dead_mask > 0.0, sink_vec.at[..., -key_rank:].set(_dkey(-0.85)), base_act)
    src1 = jnp.where(
        dead_mask > 0.0,
        (base_act * 0.5).at[..., -key_rank:].set(_dkey(-1.02)),
        jnp.asarray(rng.normal(0.0, 1.0, size=(b_sz, s_len, width)), jnp.float32),
    )
    src2 = jnp.where(
        dead_mask > 0.0,
        (base_act * 0.5).at[..., -key_rank:].set(_dkey(-1.19)),
        jnp.asarray(rng.normal(0.0, 1.0, size=(b_sz, s_len, width)), jnp.float32),
    )
    sources = jnp.stack([src0, src1, src2], axis=0)
    stats_std = measure_kurtosis_and_max_norm(
        slr_attnres_combine(sources, q_dir, key_rank=key_rank, use_softmax1=False)[0]
    )
    stats_oasis = measure_kurtosis_and_max_norm(
        slr_attnres_combine(sources, q_dir, key_rank=key_rank, use_softmax1=True)[0]
    )
    assert float(stats_std["kurtosis"]) > 30.0 and float(stats_oasis["kurtosis"]) < 5.0
    assert float(stats_oasis["max_norm"]) < 0.25 * float(stats_std["max_norm"])
    assert abs(float(stats_oasis["kurtosis"]) - float(stats_oasis["excess_kurtosis"]) - 3.0) < 1e-5

    # P1 #3: overflow-proof measure_kurtosis_and_max_norm up to bf16 3e38 with finite grads.
    extreme_cases = [
        (jnp.asarray([1e10, -1e10], dtype=jnp.float32), 1.0),
        (jnp.asarray([1.0] * 99 + [1e10], dtype=jnp.float32), 98.0101),
        (jnp.asarray([1e20, 1e20], dtype=jnp.float32), 0.0),
        (jnp.asarray([3e38, 3e38, 3e38, 3e38], dtype=jnp.bfloat16), 0.0),
        (jnp.asarray([3e38, -3e38, -3e38, -3e38], dtype=jnp.bfloat16), 7.0 / 3.0),
        (jnp.zeros((4,), dtype=jnp.float32), 0.0),
    ]
    for arr, expected_k in extreme_cases:
        st = measure_kurtosis_and_max_norm(arr)
        assert all(bool(jnp.isfinite(v)) for v in st.values())
        assert abs(float(st["kurtosis"]) - expected_k) < 5e-2
        if float(st["max_norm"]) > 1e15:
            assert abs(float(st["rms_norm"]) - float(st["max_norm"])) / float(st["max_norm"]) < 1e-4
        arr_f32 = arr.astype(jnp.float32)
        for key in ("kurtosis", "max_norm", "rms_norm"):
            gk = jax.grad(lambda x, k=key: measure_kurtosis_and_max_norm(x)[k])(arr_f32)
            assert bool(jnp.all(jnp.isfinite(gk)))

    _REPORT["oasis_suppression"] = {
        "dead_null_mass": float(null_s1),
        "dead_norm_std": norm_std,
        "dead_norm_s1": norm_s1,
        "kurtosis_std": float(stats_std["kurtosis"]),
        "kurtosis_oasis": float(stats_oasis["kurtosis"]),
        "max_norm_std": float(stats_std["max_norm"]),
        "max_norm_oasis": float(stats_oasis["max_norm"]),
    }


def test_saunshi_cosine_block_reg_exact_bounds_and_grad() -> None:
    """Verify Saunshi reg bounds, scale invariance, P0 #1 / P1 #4 / P1 #5 regressions."""
    rng = np.random.default_rng(250217416)
    block_a = {
        "w_qgkv": jnp.asarray(rng.normal(0.0, 0.2, (128, 32)), jnp.float32),
        "w_o": jnp.asarray(rng.normal(0.0, 0.2, (32, 32)), jnp.float32),
        "w_gate_up": jnp.asarray(rng.normal(0.0, 0.2, (96, 32)), jnp.float32),
        "w_down": jnp.asarray(rng.normal(0.0, 0.2, (32, 48)), jnp.float32),
        "gamma_pre_attn": jnp.ones((32,), jnp.float32),
        "b_graph": jnp.zeros((4, 16), jnp.float32),
    }
    b_sc = {k: (v * 3.7 if v.ndim == 2 else jnp.full_like(v, -9.0)) for k, v in block_a.items()}
    b_neg = {k: (-2.5 * v if v.ndim == 2 else v) for k, v in block_a.items()}
    reg_ident = float(saunshi_cosine_block_reg(block_a, block_a))
    reg_scaled = float(saunshi_cosine_block_reg(block_a, b_sc))
    reg_neg = float(saunshi_cosine_block_reg(block_a, b_neg))
    reg_orth = float(
        saunshi_cosine_block_reg(
            {"w": jnp.asarray([[1.0, 0.0], [0.0, 0.0]], jnp.float32)},
            {"w": jnp.asarray([[0.0, 1.0], [0.0, 0.0]], jnp.float32)},
        )
    )
    # P1 #5: identical 5m_clean dict with zero-init b_graph gives exact 0.0 (not 0.200).
    assert abs(reg_ident) < 1e-6 and abs(reg_scaled) < 1e-6
    assert abs(float(saunshi_cosine_block_reg(block_a, block_a, exclude_suffixes=())) - 0.2) < 1e-6
    assert abs(reg_neg - 2.0) < 1e-6 and abs(reg_orth - 1.0) < 1e-6

    # P1 #5: 3D stacked weights, np.ndarray support, and float vs int dtype mismatch guard.
    w3a = rng.normal(0.0, 0.2, (2, 16, 16)).astype(np.float32)
    assert abs(float(saunshi_cosine_block_reg({"w3": w3a}, {"w3": w3a * 2.0}))) < 1e-6
    assert abs(float(saunshi_cosine_block_reg({"w3": w3a}, {"w3": -w3a})) - 2.0) < 1e-6
    _assert_raises_value_error(
        saunshi_cosine_block_reg,
        {"w": jnp.ones((4, 4), jnp.float32)},
        {"w": jnp.ones((4, 4), jnp.int32)},
    )

    # P1 #4: scale-invariant cosine reg across 1e-25..1e35 and 0.0 with finite grads.
    wa_base = jnp.asarray(rng.normal(0.0, 1.0, (16, 16)), jnp.float32)
    wb_base = jnp.asarray(rng.normal(0.0, 1.0, (16, 16)), jnp.float32)
    ref_reg = float(saunshi_cosine_block_reg(wa_base, wb_base))
    for scale, eps_v in ((1e-25, 1e-30), (1e-5, 1e-8), (1e20, 1e-8), (1e35, 1e-8)):
        a_s, b_s = wa_base * jnp.float32(scale), wb_base * jnp.float32(scale)
        val_s, (ga_s, gb_s) = jax.value_and_grad(
            lambda x, y, e=eps_v: saunshi_cosine_block_reg(x, y, eps=e), argnums=(0, 1)
        )(a_s, b_s)
        assert abs(float(val_s) - ref_reg) < 1e-5
        assert bool(jnp.all(jnp.isfinite(ga_s))) and bool(jnp.all(jnp.isfinite(gb_s)))

    block_zero = jax.tree_util.tree_map(jnp.zeros_like, block_a)
    reg_z_ab, g_ab = jax.value_and_grad(saunshi_cosine_block_reg, (0, 1))(block_zero, block_a)
    reg_z_zz, g_zz = jax.value_and_grad(saunshi_cosine_block_reg, (0, 1))(block_zero, block_zero)
    assert abs(float(reg_z_ab) - 1.0) < 1e-6 and abs(float(reg_z_zz) - 1.0) < 1e-6
    for tree in (*g_ab, *g_zz):
        assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree_util.tree_leaves(tree))

    block_b = {
        k: jnp.asarray(rng.normal(0.0, 0.2, v.shape), jnp.float32) for k, v in block_a.items()
    }
    reg_before, grad_a = jax.jit(jax.value_and_grad(saunshi_cosine_block_reg, 0))(block_a, block_b)
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree_util.tree_leaves(grad_a))
    assert float(jnp.max(jnp.abs(grad_a["gamma_pre_attn"]))) == 0.0
    reg_after = float(
        saunshi_cosine_block_reg(
            jax.tree_util.tree_map(lambda p, g: p - 0.1 * g, block_a, grad_a), block_b
        )
    )
    assert reg_after < float(reg_before)

    # P0 #1: no RecursionError on nested mismatch, relative multi-layer pairing, collision guard.
    _assert_raises_value_error(
        saunshi_cosine_block_reg,
        {"layers.0.w": {"sub_a": wa_base}},
        {"layers.1.w": {"sub_b": wb_base}},
    )
    ml_a = {"layers.0.w_o": wa_base, "layers.1.w_o": wb_base}
    ml_b = {"layers.2.w_o": wa_base, "layers.3.w_o": -wb_base}
    assert abs(float(saunshi_cosine_block_reg(ml_a, ml_b)) - 1.0) < 1e-6
    _assert_raises_value_error(
        saunshi_cosine_block_reg,
        {"layers.0.w_o": wa_base, "layers.00.w_o": wb_base},
        {"layers.2.w_o": wa_base, "layers.3.w_o": wb_base},
    )

    stack = [{"w": jnp.asarray(rng.normal(0.0, 0.2, (16, 16)), jnp.float32)} for _ in range(6)]
    stack_reg = float(saunshi_stack_cosine_reg(stack, block_size=2))
    manual_reg = float(
        jnp.mean(jnp.asarray([saunshi_cosine_block_reg(stack[i], stack[i + 2]) for i in range(4)]))
    )
    assert abs(stack_reg - manual_reg) < 1e-6
    pref_a = {f"layers.0.{k}": v for k, v in block_a.items()}
    pref_b = {f"layers.1.{k}": v for k, v in block_a.items()}
    assert abs(float(saunshi_cosine_block_reg(pref_a, pref_b))) < 1e-6
    _REPORT["saunshi_reg"] = {
        "ident": reg_ident,
        "scaled": reg_scaled,
        "orth": reg_orth,
        "negated": reg_neg,
        "zero_block": float(reg_z_ab),
        "step_before": float(reg_before),
        "step_after": reg_after,
        "stack_d6_k2": stack_reg,
    }


def main() -> None:
    test_softmax1_bounds_masking_extremes_and_grad_safety()
    test_slr_attnres_param_budget_zero_init_and_jit()
    test_oasis_softmax1_suppresses_null_token_outlier_vs_standard_softmax()
    test_saunshi_cosine_block_reg_exact_bounds_and_grad()
    for name, metrics in _REPORT.items():
        print(f"PASS {name}: {metrics}")


if __name__ == "__main__":
    main()
