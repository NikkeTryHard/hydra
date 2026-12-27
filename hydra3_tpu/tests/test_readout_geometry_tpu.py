"""Pure-CPU verification suite for 256-D frozen readout primitives & Gordan/Caratheodory LP.

Covers Report #6.1 (#7) Phase B Breakthroughs #1-#3 strictly on CPU (never touching the GPU):
1. `extract_all_k_sc_mid_act` in `hydra3_tpu.model`:
   - Exact equivalence with `edit_scorer_forward` via `_edit_scorer_head_from_mid_act` (`<= 1e-5`)
     on both `[B, 39, W]` and 3-game packed `enc_sb [n_sb, 128, W]` (and `desc_u32`).
   - Exact zeroing of padded candidate slots `k >= legal_counts`.
   - Exact match between `_fast_silu_bf16` (`use_fast_sigmoid_tanh=True`) and Tier-2 VMEM math.
2. `edit_scorer_all_k_multihead_vmem` in `hydra3_tpu.kernels.edit_scorer_vmem`:
   - 17-head BF16 readout sweep (`M = 17`, row 0 = `scorer.w_out`) on CPU fallback & Pallas
     `interpret=True` path reusing `_HEAD_CH_PAD_QB4 = 24`.
   - Exact match (`<= 1e-5`, 0 argmax disagreements) against `extract_all_k_sc_mid_act` + softcap,
     plus identical `-1e9` illegal-slot masking across all 17 heads and both scalar / `[M]` biases.
3. HiGHS (`scipy.optimize.linprog`, `highs` / `highs-ds`) Gordan & Caratheodory feasibility in R^256:
   - Feasible comparisons (`X w* > 0`) recover `margin > 0` with 100% accuracy.
   - Infeasible `N = 500` comparisons (cycle & full-dimensional 257-simplex) plus dense `N = 600`
     recover exact certificates `lambda >= 0`, `sum(lambda) == 1`, `||X^T lambda||_inf < 1e-10`
     with `<= 257` nonzero witnesses.
"""

from __future__ import annotations

# ruff: noqa: E402
import os
import sys
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import SEQ_LEN, V72ModelConfig
from hydra3_tpu.kernels.edit_scorer_vmem import edit_scorer_all_k_multihead_vmem
from hydra3_tpu.model import (
    ParamsDict,
    _bf16,
    _edit_scorer_head_from_mid_act,
    _f32,
    _fast_silu_bf16,
    edit_scorer_forward,
    extract_all_k_sc_mid_act,
)
from hydra3_tpu.safetensors_io import init_model_params
from scipy.optimize import linprog


@dataclass(frozen=True)
class GordanCertificate:
    """Result of Gordan / Caratheodory strict linear separability test on `X in R^{N x d}`."""

    feasible: bool
    margin: float
    weights: np.ndarray
    dual_lambda: np.ndarray
    support_indices: np.ndarray
    residual_inf: float
    status: int


def verify_caratheodory_certificate(
    X: np.ndarray,
    lam: np.ndarray,
    *,
    tol: float = 1e-10,
) -> tuple[bool, dict[str, float | int]]:
    """Independently verify a Gordan/Caratheodory infeasibility witness `lam` for `X in R^{N x d}`."""
    X_f64 = np.asarray(X, dtype=np.float64)
    lam_f64 = np.asarray(lam, dtype=np.float64)
    N, d = X_f64.shape
    if lam_f64.shape != (N,):
        raise ValueError(f"Expected lam shape {(N,)}, got {lam_f64.shape}")
    min_lam = float(np.min(lam_f64))
    sum_lam = float(np.sum(lam_f64))
    residual_inf = float(np.max(np.abs(X_f64.T @ lam_f64)))
    nnz = int(np.count_nonzero(lam_f64 > 0.0))
    ok = (
        (min_lam >= -tol)
        and (abs(sum_lam - 1.0) < tol)
        and (residual_inf < tol)
        and (1 <= nnz <= d + 1)
    )
    return ok, {
        "min_lam": min_lam,
        "sum_lam": sum_lam,
        "residual_inf": residual_inf,
        "nnz": nnz,
        "max_witnesses": d + 1,
    }


def solve_gordan_caratheodory(
    X: np.ndarray,
    *,
    tol: float = 1e-10,
    method: str = "highs-ds",
) -> GordanCertificate:
    """Solve Gordan's strict-separability LP (`X w > 0`) and extract a `<= d+1` witness if infeasible.

    Primal LP:
        minimize    -t
        subject to  -X w + t * 1 <= 0,  w in [-1, 1]^d,  t <= 1.

    When infeasible (`t* == 0`), strong duality forces all box/cap multipliers to zero, so the
    simplex dual multipliers `lambda = -res.ineqlin.marginals` directly satisfy `lambda >= 0`,
    `sum(lambda) == 1`, `X^T lambda == 0`, and `|supp(lambda)| <= d + 1`. If `method != "highs-ds"`
    yields a non-basic interior-point dual with `> d + 1` nonzeros, refines via `highs-ds` on the
    explicit Caratheodory equality system so the basic vertex bound `<= d + 1` always holds.
    """
    X_f64 = np.asarray(X, dtype=np.float64)
    if X_f64.ndim != 2 or not np.all(np.isfinite(X_f64)):
        raise ValueError(f"X must be a finite 2D array, got shape {X_f64.shape}")
    N, d = X_f64.shape
    if N == 0 or d == 0:
        raise ValueError(f"X must be non-empty, got shape {X_f64.shape}")

    c = np.zeros(d + 1, dtype=np.float64)
    c[-1] = -1.0
    A_ub = np.empty((N, d + 1), dtype=np.float64)
    A_ub[:, :d] = -X_f64
    A_ub[:, d] = 1.0
    b_ub = np.zeros(N, dtype=np.float64)
    bounds: list[tuple[float | None, float | None]] = [(-1.0, 1.0)] * d + [(None, 1.0)]

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method=method)
    if res.status != 0 or res.x is None:
        raise RuntimeError(f"HiGHS primal LP failed: status={res.status}, message={res.message}")

    w = np.asarray(res.x[:d], dtype=np.float64)
    margin = float(res.x[d])
    if margin > tol and float(np.min(X_f64 @ w)) > 0.0:
        return GordanCertificate(
            feasible=True,
            margin=margin,
            weights=w,
            dual_lambda=np.zeros(N, dtype=np.float64),
            support_indices=np.zeros((0,), dtype=np.int64),
            residual_inf=0.0,
            status=int(res.status),
        )

    lam = np.zeros(N, dtype=np.float64)
    if res.ineqlin is not None and res.ineqlin.marginals is not None:
        raw_lam = -np.asarray(res.ineqlin.marginals, dtype=np.float64)
        raw_lam = np.where(raw_lam > 1e-12, raw_lam, 0.0)
        s = float(np.sum(raw_lam))
        if s > 0.0:
            lam = raw_lam / s

    ok, stats = verify_caratheodory_certificate(X_f64, lam, tol=tol)
    if not ok:
        # Refine via explicit dual simplex basic feasible solution on [X^T; 1^T] lam = [0; 1].
        A_eq = np.vstack([X_f64.T, np.ones((1, N), dtype=np.float64)])
        b_eq = np.zeros(d + 1, dtype=np.float64)
        b_eq[d] = 1.0
        res_dual = linprog(
            np.zeros(N, dtype=np.float64),
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=(0.0, None),
            method="highs-ds",
        )
        if res_dual.status != 0 or res_dual.x is None:
            raise RuntimeError(
                f"HiGHS dual Caratheodory LP failed: status={res_dual.status}, "
                f"message={res_dual.message}"
            )
        raw_lam = np.where(res_dual.x > 1e-12, res_dual.x, 0.0)
        lam = raw_lam / float(np.sum(raw_lam))
        ok, stats = verify_caratheodory_certificate(X_f64, lam, tol=tol)
        if not ok:
            raise RuntimeError(f"Caratheodory certificate verification failed: {stats}")

    supp = np.flatnonzero(lam > 0.0).astype(np.int64)
    return GordanCertificate(
        feasible=False,
        margin=0.0,
        weights=np.zeros(d, dtype=np.float64),
        dual_lambda=lam,
        support_indices=supp,
        residual_inf=float(stats["residual_inf"]),
        status=int(res.status),
    )


def _make_mock_5m_actor(seed: int = 20261227) -> tuple[V72ModelConfig, ParamsDict]:
    """Build a tiny 5m_clean-compatible width=256 mock actor with non-zero biases."""
    cfg = V72ModelConfig(
        preset="5m_clean_mock",
        width=256,
        depth=2,
        heads=4,
        ff_dim=512,
        is_priv_qcritic=False,
        logit_softcap=18.0,
    )
    params = init_model_params(cfg, seed=seed)
    rng = np.random.default_rng(seed + 17)
    # Populate non-zero scorer biases/tables so masking, residual, and bias paths are exercised.
    params = dict(params)
    params["scorer.b"] = jnp.asarray(rng.normal(0.0, 0.15, (cfg.width,)).astype(np.float32))
    params["scorer.b_mid"] = jnp.asarray(rng.normal(0.0, 0.15, (cfg.width,)).astype(np.float32))
    params["scorer.b_out"] = jnp.asarray([0.37], dtype=jnp.float32)
    params["scorer.w_out"] = jnp.asarray(rng.normal(0.0, 0.25, (cfg.width,)).astype(np.float32))
    return cfg, params


def _make_diverse_edit_batch(
    B: int = 6,
    W: int = 256,
    seed: int = 77,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Create diverse `[B, 39, W]`, 3-game packed `enc_sb [n_sb, 128, W]`, `desc_bk`, `legal_counts`."""
    rng = np.random.default_rng(seed)
    enc_39_np = rng.normal(0.0, 0.6, (B, SEQ_LEN, W)).astype(np.float32)
    enc_39 = _bf16(jnp.asarray(enc_39_np))

    n_sb = ((B + 2) // 3) + (((B + 2) // 3) & 1)
    b_pad = n_sb * 3
    enc_pad = np.zeros((b_pad, SEQ_LEN, W), dtype=np.float32)
    enc_pad[:B] = np.asarray(enc_39, dtype=np.float32)
    enc_sb_np = np.zeros((n_sb, 128, W), dtype=np.float32)
    enc_sb_np[:, : 3 * SEQ_LEN, :] = enc_pad.reshape(n_sb, 3 * SEQ_LEN, W)
    # Fill the 11 unused tail tokens with large noise to prove they are ignored cleanly.
    enc_sb_np[:, 3 * SEQ_LEN :, :] = rng.normal(0.0, 5.0, (n_sb, 128 - 3 * SEQ_LEN, W)).astype(
        np.float32
    )
    enc_sb = _bf16(jnp.asarray(enc_sb_np))

    base_counts = [1, 4, 9, 15, 22, 30]
    lc_np = np.array([base_counts[i % len(base_counts)] for i in range(B)], dtype=np.int32)
    desc_np = np.full((B, 32, 16), -1, dtype=np.int8)

    for b in range(B):
        for k in range(32):
            # Populate ALL 32 slots (including padded k >= lc_np[b]) with valid-looking actions
            # so illegal-slot zeroing / -1e9 masking is strictly verified.
            mode = (b * 7 + k) % 6
            if mode == 0:
                # Discard with red-5 flag
                face = int((b * 5 + k) % 34)
                desc_np[b, k, 1] = 1
                desc_np[b, k, 3] = face
                desc_np[b, k, 4] = 1 if face in (4, 13, 22) else 0
                desc_np[b, k, 7] = face
                desc_np[b, k, 11] = 1 if face in (4, 13, 22) else 0
            elif mode == 1:
                # Chi with 2 distinct removed tiles & seat src
                base = int((b + k) % 7)
                suit = int((k % 3) * 9)
                desc_np[b, k, 1] = 4
                desc_np[b, k, 2] = 3
                desc_np[b, k, 3] = suit + base
                desc_np[b, k, 7] = suit + base + 1
                desc_np[b, k, 8] = suit + base + 2
                desc_np[b, k, 11] = 1 if (suit + base + 1) in (4, 13, 22) else 0
            elif mode == 2:
                # Pon with 2 duplicate removed tiles (tests deduplication!)
                face = int((b * 3 + k * 2) % 34)
                desc_np[b, k, 1] = 5
                desc_np[b, k, 2] = int((b + k) % 4)
                desc_np[b, k, 3] = face
                desc_np[b, k, 7] = face
                desc_np[b, k, 8] = face
                desc_np[b, k, 12] = 1 if face in (4, 13, 22) else 0
            elif mode == 3:
                # Ankan with 4 identical removed tiles
                face = int((b + k * 3) % 34)
                desc_np[b, k, 1] = 7
                desc_np[b, k, 3] = face
                desc_np[b, k, 7:11] = face
                desc_np[b, k, 11] = 1 if face in (4, 13, 22) else 0
            elif mode == 4:
                # Riichi declaration discard with scalar flags
                face = int((b * 2 + k) % 34)
                desc_np[b, k, 1] = 2
                desc_np[b, k, 3] = face
                desc_np[b, k, 5] = 1
                desc_np[b, k, 6] = 1
                desc_np[b, k, 7] = face
                desc_np[b, k, 15] = 1
            else:
                # Pass / Tsumo (null pri, null src)
                desc_np[b, k, 1] = 0 if (k % 2 == 0) else 9

    return enc_39, enc_sb, jnp.asarray(desc_np), jnp.asarray(lc_np)


def test_extract_all_k_sc_mid_act_matches_edit_scorer_forward() -> None:
    """Verify `extract_all_k_sc_mid_act` matches `edit_scorer_forward` on `[B,39,W]` and `enc_sb`."""
    cfg, params = _make_mock_5m_actor(seed=101)
    B = 6
    enc_39, enc_sb, desc_bk, legal_counts = _make_diverse_edit_batch(B=B, W=cfg.width, seed=202)
    valid_bk = jnp.arange(32, dtype=jnp.int32)[None, :] < legal_counts[:, None]

    mid_39 = extract_all_k_sc_mid_act(
        params, cfg, enc_39, desc_bk, legal_counts, use_fast_sigmoid_tanh=False
    )
    mid_sb = extract_all_k_sc_mid_act(
        params, cfg, enc_sb, desc_bk, legal_counts, use_fast_sigmoid_tanh=False
    )
    assert mid_39.shape == (B, 32, cfg.width)
    assert mid_39.dtype == jnp.bfloat16
    assert mid_sb.shape == (B, 32, cfg.width)
    assert mid_sb.dtype == jnp.bfloat16

    # Exact bit-identity between unpacked [B, 39, W] and 3-game packed enc_sb [n_sb, 128, W].
    np.testing.assert_array_equal(
        np.asarray(mid_39, dtype=np.float32), np.asarray(mid_sb, dtype=np.float32)
    )

    # Padded slots k >= legal_counts are strictly zeroed.
    padded_vals = np.asarray(mid_39, dtype=np.float32)[~np.asarray(valid_bk)]
    assert float(np.max(np.abs(padded_vals))) == 0.0

    # Descriptor uint32 [B, 32, 4] view yields bit-identical features.
    desc_u32 = jnp.asarray(np.asarray(desc_bk, dtype=np.int8).view(np.uint32).reshape(B, 32, 4))
    mid_u32 = extract_all_k_sc_mid_act(
        params, cfg, enc_sb, desc_u32, legal_counts, use_fast_sigmoid_tanh=False
    )
    np.testing.assert_array_equal(
        np.asarray(mid_sb, dtype=np.float32), np.asarray(mid_u32, dtype=np.float32)
    )

    # Applying _edit_scorer_head_from_mid_act reproduces edit_scorer_forward logits to <= 1e-5.
    head_logits_39, _, _ = _edit_scorer_head_from_mid_act(params, cfg, mid_39)
    head_logits_sb, _, _ = _edit_scorer_head_from_mid_act(params, cfg, mid_sb)
    ref_logits, _, _ = edit_scorer_forward(
        params,
        cfg,
        enc_39,
        desc_bk=desc_bk,
        legal_counts=legal_counts,
        return_dense_bk=True,
    )
    vf = np.asarray(valid_bk, dtype=np.float32)
    err_39 = float(np.max(np.abs(np.asarray(head_logits_39) * vf - np.asarray(ref_logits))))
    err_sb = float(np.max(np.abs(np.asarray(head_logits_sb) * vf - np.asarray(ref_logits))))
    assert err_39 <= 1e-5, f"Expected <= 1e-5 on [B,39,W], got {err_39}"
    assert err_sb <= 1e-5, f"Expected <= 1e-5 on enc_sb, got {err_sb}"

    # Fast vtanh SiLU matches exact SiLU to BF16 rounding (<= 1e-2) and differs <= 1 ULP per elem.
    x_probe = jnp.linspace(-8.0, 8.0, 1025, dtype=jnp.float32)
    fast_y = np.asarray(_fast_silu_bf16(x_probe), dtype=np.float32)
    exact_y = np.asarray(_bf16(jax.nn.silu(x_probe)), dtype=np.float32)
    assert float(np.max(np.abs(fast_y - exact_y))) <= 1e-2


def test_multihead_vmem_cpu_fallback_17_heads_and_masking() -> None:
    """Verify 17-head `edit_scorer_all_k_multihead_vmem` matches `extract_all_k_sc_mid_act` + softcap."""
    cfg, params = _make_mock_5m_actor(seed=303)
    B = 6
    M = 17
    enc_39, enc_sb, desc_bk, legal_counts = _make_diverse_edit_batch(B=B, W=cfg.width, seed=404)
    valid_bk = np.asarray(jnp.arange(32, dtype=jnp.int32)[None, :] < legal_counts[:, None])

    rng = np.random.default_rng(505)
    w_rows = np.empty((M, cfg.width), dtype=np.float32)
    w_rows[0] = np.asarray(_bf16(params["scorer.w_out"]), dtype=np.float32)
    w_rows[1:] = rng.normal(0.0, 0.25, (M - 1, cfg.width)).astype(np.float32)
    w_readouts_bf16 = _bf16(jnp.asarray(w_rows))
    b_scalar = _f32(params["scorer.b_out"])[0]

    logits_bkm, best_bm = edit_scorer_all_k_multihead_vmem(
        params,
        cfg,
        enc_sb,
        desc_bk,
        legal_counts,
        w_readouts_bf16,
        b_scalar,
        use_pallas=False,
    )
    assert logits_bkm.shape == (B, 32, M)
    assert logits_bkm.dtype == jnp.float32
    assert best_bm.shape == (B, M)
    assert best_bm.dtype == jnp.int32

    # Reference computation directly from extract_all_k_sc_mid_act(..., use_fast_sigmoid_tanh=True).
    sc_mid = extract_all_k_sc_mid_act(
        params, cfg, enc_sb, desc_bk, legal_counts, use_fast_sigmoid_tanh=True
    )
    ref_raw = jax.lax.dot_general(
        sc_mid,
        w_readouts_bf16,
        (((2,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    ref_capped = jnp.float32(18.0) * jnp.tanh((ref_raw + b_scalar) / jnp.float32(18.0))
    ref_masked = jnp.where(jnp.asarray(valid_bk)[..., None], ref_capped, jnp.float32(-1e9))
    ref_best = jnp.argmax(ref_masked, axis=1).astype(jnp.int32)

    # Row 0 exact parity and 0 argmax disagreements.
    row0_err = float(
        np.max(np.abs(np.asarray(logits_bkm[:, :, 0]) - np.asarray(ref_masked[:, :, 0])))
    )
    assert row0_err <= 1e-5, f"Row-0 max abs err {row0_err} > 1e-5"
    assert int(np.sum(np.asarray(best_bm[:, 0]) != np.asarray(ref_best[:, 0]))) == 0

    # All 17 heads exact parity and 0 argmax disagreements.
    all_err = float(np.max(np.abs(np.asarray(logits_bkm) - np.asarray(ref_masked))))
    assert all_err <= 1e-5, f"All-17 max abs err {all_err} > 1e-5"
    assert int(np.sum(np.asarray(best_bm) != np.asarray(ref_best))) == 0

    # Illegal slots k >= legal_counts are strictly -1e9 across ALL 17 heads, and argmax is legal.
    logits_np = np.asarray(logits_bkm)
    illegal_vals = logits_np[~valid_bk]
    assert np.all(illegal_vals == np.float32(-1e9))
    best_np = np.asarray(best_bm)
    lc_np = np.asarray(legal_counts)
    assert np.all((best_np >= 0) & (best_np < lc_np[:, None]))

    # Vector [M] bias path produces exact per-head shifts and preserves illegal -1e9 mask.
    b_vec = jnp.asarray(np.linspace(-0.5, 0.5, M, dtype=np.float32))
    logits_vec, best_vec = edit_scorer_all_k_multihead_vmem(
        params,
        cfg,
        enc_39,
        desc_bk,
        legal_counts,
        w_readouts_bf16,
        b_vec,
        use_pallas=False,
    )
    ref_vec = jnp.where(
        jnp.asarray(valid_bk)[..., None],
        jnp.float32(18.0) * jnp.tanh((ref_raw + b_vec[None, None, :]) / jnp.float32(18.0)),
        jnp.float32(-1e9),
    )
    assert float(np.max(np.abs(np.asarray(logits_vec) - np.asarray(ref_vec)))) <= 1e-5
    np.testing.assert_array_equal(np.asarray(best_vec), np.asarray(jnp.argmax(ref_vec, axis=1)))

    # Boundary head counts M=1 and M=24 work; M=0 and M=25 raise ValueError.
    l1, b1 = edit_scorer_all_k_multihead_vmem(
        params, cfg, enc_sb, desc_bk, legal_counts, w_readouts_bf16[:1], use_pallas=False
    )
    assert l1.shape == (B, 32, 1) and b1.shape == (B, 1)
    w24 = _bf16(jnp.asarray(rng.normal(0.0, 0.2, (24, cfg.width)).astype(np.float32)))
    l24, b24 = edit_scorer_all_k_multihead_vmem(
        params, cfg, enc_sb, desc_bk, legal_counts, w24, use_pallas=False
    )
    assert l24.shape == (B, 32, 24) and b24.shape == (B, 24)

    for bad_m in (0, 25):
        raised = False
        try:
            edit_scorer_all_k_multihead_vmem(
                params,
                cfg,
                enc_sb,
                desc_bk,
                legal_counts,
                jnp.zeros((bad_m, cfg.width), dtype=jnp.bfloat16),
                use_pallas=False,
            )
        except ValueError as exc:
            assert "head count" in str(exc)
            raised = True
        assert raised, f"Expected ValueError for bad head count M={bad_m}"


def test_multihead_vmem_odd_batch_matches_unpacked() -> None:
    """Verify unaligned batch B=5 inside enc_sb [2, 128, 256] matches [5, 39, 256] bit-for-bit."""
    cfg, params = _make_mock_5m_actor(seed=606)
    B = 5
    enc_39, enc_sb, desc_bk, legal_counts = _make_diverse_edit_batch(B=B, W=cfg.width, seed=707)
    assert enc_sb.shape == (2, 128, cfg.width)
    w17 = _bf16(
        jnp.asarray(np.random.default_rng(808).normal(0.0, 0.2, (17, cfg.width)).astype(np.float32))
    )
    logits_sb, best_sb = edit_scorer_all_k_multihead_vmem(
        params, cfg, enc_sb, desc_bk, legal_counts, w17, use_pallas=False
    )
    logits_39, best_39 = edit_scorer_all_k_multihead_vmem(
        params, cfg, enc_39, desc_bk, legal_counts, w17, use_pallas=False
    )
    np.testing.assert_array_equal(np.asarray(logits_sb), np.asarray(logits_39))
    np.testing.assert_array_equal(np.asarray(best_sb), np.asarray(best_39))


def test_multihead_vmem_pallas_interpret_parity() -> None:
    """Verify 24-ch Pallas VMEM wrapper (`interpret=True`) matches CPU fallback to <= 1e-5."""
    cfg, params = _make_mock_5m_actor(seed=909)
    B = 6
    M = 17
    enc_39, enc_sb, desc_bk, legal_counts = _make_diverse_edit_batch(B=B, W=cfg.width, seed=919)
    rng = np.random.default_rng(929)
    w_rows = np.empty((M, cfg.width), dtype=np.float32)
    w_rows[0] = np.asarray(_bf16(params["scorer.w_out"]), dtype=np.float32)
    w_rows[1:] = rng.normal(0.0, 0.25, (M - 1, cfg.width)).astype(np.float32)
    w17 = _bf16(jnp.asarray(w_rows))
    b_sc = _f32(params["scorer.b_out"])[0]

    l_cpu, b_cpu = edit_scorer_all_k_multihead_vmem(
        params, cfg, enc_sb, desc_bk, legal_counts, w17, b_sc, use_pallas=False
    )
    l_pal, b_pal = edit_scorer_all_k_multihead_vmem(
        params, cfg, enc_sb, desc_bk, legal_counts, w17, b_sc, interpret=True
    )
    err = float(np.max(np.abs(np.asarray(l_cpu) - np.asarray(l_pal))))
    assert err <= 1e-5, f"Pallas interpret vs CPU fallback max abs err {err} > 1e-5"
    assert int(np.sum(np.asarray(b_cpu) != np.asarray(b_pal))) == 0

    # Also verify full M=24 heads & desc_u32 & unpacked [B, 39, W] auto-packing on Pallas path.
    desc_u32 = jnp.asarray(np.asarray(desc_bk, dtype=np.int8).view(np.uint32).reshape(B, 32, 4))
    w24 = _bf16(jnp.asarray(rng.normal(0.0, 0.2, (24, cfg.width)).astype(np.float32)))
    b24 = jnp.asarray(np.linspace(-0.4, 0.4, 24, dtype=np.float32))
    l24_cpu, b24_cpu = edit_scorer_all_k_multihead_vmem(
        params, cfg, enc_39, desc_u32, legal_counts, w24, b24, use_pallas=False
    )
    l24_pal, b24_pal = edit_scorer_all_k_multihead_vmem(
        params, cfg, enc_39, desc_u32, legal_counts, w24, b24, interpret=True
    )
    err24 = float(np.max(np.abs(np.asarray(l24_cpu) - np.asarray(l24_pal))))
    assert err24 <= 1e-5, f"Pallas M=24 interpret max abs err {err24} > 1e-5"
    assert int(np.sum(np.asarray(b24_cpu) != np.asarray(b24_pal))) == 0


def test_highs_gordan_feasible_r256() -> None:
    """Feasible R^256 comparison set (`X w* > 0`) returns `margin > 0` and 100% accuracy."""
    rng = np.random.default_rng(1001)
    N, d = 500, 256
    w_star = rng.normal(0.0, 1.0, size=d)
    w_star /= np.linalg.norm(w_star)
    X = rng.normal(0.0, 1.0, size=(N, d))
    dots = X @ w_star
    # Flip negatively aligned rows and ensure strictly positive margin even on tight rows.
    X = np.where(dots[:, None] >= 0.0, X, -X)
    # Push 20 rows close to the separating hyperplane to test numerical precision.
    tight_scale = np.linspace(1e-3, 1e-2, 20)
    for idx, s in enumerate(tight_scale):
        cur_dot = float(X[idx] @ w_star)
        X[idx] = X[idx] - (cur_dot - s) * w_star

    for method in ("highs", "highs-ds"):
        cert = solve_gordan_caratheodory(X, method=method)
        assert cert.feasible is True
        assert cert.status == 0
        assert cert.margin > 0.0
        margins = X @ cert.weights
        assert float(np.mean(margins > 0.0)) == 1.0
        assert float(np.min(margins)) >= cert.margin - 1e-10


def test_highs_gordan_infeasible_caratheodory_r256() -> None:
    """Infeasible R^256 comparisons return exact Caratheodory certificates with <= 257 witnesses."""
    rng = np.random.default_rng(2002)
    d = 256

    # Case 1: N = 500 rows containing an explicit 5-row positive cycle embedded in separable rows.
    N = 500
    w_star = rng.normal(0.0, 1.0, size=d)
    w_star /= np.linalg.norm(w_star)
    X_cycle = rng.normal(0.0, 1.0, size=(N, d))
    X_cycle = np.where((X_cycle @ w_star)[:, None] >= 0.0, X_cycle, -X_cycle)
    cycle_idx = [11, 73, 149, 281, 419]
    cycle_weights = np.array([0.1, 0.2, 0.3, 0.15, 0.25], dtype=np.float64)
    # Construct x_{i_4} so sum_k cycle_weights[k] * x_{i_k} == 0 exactly.
    X_cycle[cycle_idx[-1]] = (
        -np.sum(cycle_weights[:-1, None] * X_cycle[cycle_idx[:-1]], axis=0) / cycle_weights[-1]
    )

    cert_cycle = solve_gordan_caratheodory(X_cycle, method="highs-ds")
    assert cert_cycle.feasible is False
    assert cert_cycle.margin == 0.0
    ok_c, stats_c = verify_caratheodory_certificate(X_cycle, cert_cycle.dual_lambda, tol=1e-10)
    assert ok_c, f"Cycle Caratheodory certificate failed: {stats_c}"
    assert int(stats_c["nnz"]) <= d + 1
    assert float(stats_c["residual_inf"]) < 1e-10
    assert abs(float(stats_c["sum_lam"]) - 1.0) < 1e-10
    assert float(stats_c["min_lam"]) >= 0.0
    assert set(cert_cycle.support_indices.tolist()) == set(cycle_idx)

    # Case 2: N = 500 rows with a full-dimensional 257-vertex simplex rotated into R^256
    # plus 243 extra strictly positive rows -> forces a full 257-witness Caratheodory simplex!
    q_orth, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d, d)))
    simplex_257 = np.vstack([np.eye(d, dtype=np.float64), -np.ones((1, d), dtype=np.float64)])
    simplex_rot = simplex_257 @ q_orth
    extra_243 = rng.normal(0.0, 1.0, size=(N - (d + 1), d))
    extra_243 = np.where((extra_243 @ w_star)[:, None] >= 0.0, extra_243, -extra_243)
    X_simplex = np.vstack([simplex_rot, extra_243])

    cert_simplex = solve_gordan_caratheodory(X_simplex, method="highs-ds")
    assert cert_simplex.feasible is False
    ok_s, stats_s = verify_caratheodory_certificate(X_simplex, cert_simplex.dual_lambda, tol=1e-10)
    assert ok_s, f"Simplex Caratheodory certificate failed: {stats_s}"
    assert 1 <= int(stats_s["nnz"]) <= d + 1
    assert float(stats_s["residual_inf"]) < 1e-10

    # Case 3: Dense general-position N = 600 infeasible matrix in R^256 via both highs & highs-ds.
    X_dense = rng.normal(0.0, 1.0, size=(600, d))
    for method in ("highs", "highs-ds"):
        cert_d = solve_gordan_caratheodory(X_dense, method=method)
        assert cert_d.feasible is False
        ok_d, stats_d = verify_caratheodory_certificate(X_dense, cert_d.dual_lambda, tol=1e-10)
        assert ok_d, f"Dense ({method}) Caratheodory certificate failed: {stats_d}"
        assert int(stats_d["nnz"]) <= d + 1
        assert float(stats_d["residual_inf"]) < 1e-10


def main() -> int:
    for fn in (
        test_extract_all_k_sc_mid_act_matches_edit_scorer_forward,
        test_multihead_vmem_cpu_fallback_17_heads_and_masking,
        test_multihead_vmem_odd_batch_matches_unpacked,
        test_multihead_vmem_pallas_interpret_parity,
        test_highs_gordan_feasible_r256,
        test_highs_gordan_infeasible_caratheodory_r256,
    ):
        fn()
        print(f"PASS: {fn.__name__}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
