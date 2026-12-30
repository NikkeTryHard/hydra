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


__all__ = [
    "SEQ_LEN",
    "_REPO_ROOT",
    "_TPU_PKG_ROOT",
    "GordanCertificate",
    "ParamsDict",
    "Path",
    "V72ModelConfig",
    "_bf16",
    "_edit_scorer_head_from_mid_act",
    "_f32",
    "_fast_silu_bf16",
    "_make_diverse_edit_batch",
    "_make_mock_5m_actor",
    "dataclass",
    "edit_scorer_all_k_multihead_vmem",
    "edit_scorer_forward",
    "extract_all_k_sc_mid_act",
    "init_model_params",
    "jax",
    "jnp",
    "linprog",
    "np",
    "os",
    "solve_gordan_caratheodory",
    "sys",
    "verify_caratheodory_certificate",
]
