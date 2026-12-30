from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

EVENT_DIM: int = 128
EVENT_CONV_KERNEL: int = 5
EVENT_EMB_ROWS: int = 66
GRAPH_EDGE_TYPES: int = 16
GRAPH_EDGE_TYPES_DIRECTED: int = 24
BOARDMIX_CHANNELS: int = 64
CAND_TARGET_DIM: int = 4
HEAD_DIM: int = 64
BELIEF_RANK: int = 128
PMA_SEEDS: int = 4
HL_GAUSS_BINS: int = 21
HL_GAUSS_MIN: float = -24000.0
HL_GAUSS_MAX: float = 24000.0
HL_GAUSS_SIGMA: float = 1800.0
SCORE_UNIT_PTS: float = 100.0
ACTION_KIND_COUNT: int = 13
SCALAR_FLAG_COUNT: int = 14
READOUT_GLOB_SLOTS: int = 4
READOUT_MODE_EDIT: str = "edit_scorer"
READOUT_MODE_PER_TILE: str = "per_tile"
K_SUBS_PER_BLK: int = 4
MAX_ATTNRES_SOURCES: int = 8
RED5_FACES: tuple[int, int, int] = (4, 13, 22)
VR2_AIVAT_CHANNELS: int = 20
VR2_RIDGE_DIM: int = 21

# Exact 5-step Polar Express Remez coefficients (opt_muon_v72.cu:22-28)
POLAR_EXPRESS_5: tuple[tuple[float, float, float], ...] = (
    (8.013236, -22.925757, 16.599415),
    (3.607024, -2.648598, 0.511924),
    (2.653628, -1.939234, 0.435039),
    (1.949647, -1.317431, 0.371711),
    (1.877922, -1.255627, 0.377704),
)

# Exact Pion High-Pass NS coefficients (arXiv:2605.19282 Eqs. 7-8, strictly P-then-S order)
PION_PROMO: tuple[float, float, float] = (1.875, -1.25, 0.375)
PION_SUPP: tuple[float, float, float] = (0.0, 2.5, -1.5)

UtilityMode = Literal["arena", "tenhou", "mean_rank", "chase1", "avoid4"]
KernelBackend = Literal["xla", "tier15", "tier2"]


def payoff_vector_f64(
    mode: UtilityMode = "arena",
    lambda_4th: float = 8.5,
    entropic_risk_beta: float = 0.0,
) -> np.ndarray:
    """Return exact FP64 4-place payoff vector u4 with optional entropic risk tilt.

    Matches v72_config.hpp:29-56 untouched when `abs(entropic_risk_beta) < 1e-7`. For
    non-zero `entropic_risk_beta` in `[-5.0, 5.0]`, applies the Lean #158
    (`entropic_risk_tilt_order_and_avoid4_monotone` / Fei & Xu arXiv:2405.02724)
    exponential tilt `raw = expm1(beta * u0) / beta` followed by positive affine
    mean+std matching to `u0`.
    """
    beta = float(entropic_risk_beta)
    if (not math.isfinite(beta)) or abs(beta) > 5.0:
        raise ValueError(
            f"entropic_risk_beta must be finite and in [-5.0, 5.0], got {entropic_risk_beta!r}"
        )
    if mode == "arena":
        # Exact affine normalization 1.2 * (s_h + 1/12) of equal-field PL score
        u0 = np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float64)
    elif mode == "tenhou":
        u0 = np.array([1.0, 0.5, 0.0, -float(lambda_4th) / 6.0], dtype=np.float64)
    elif mode == "mean_rank":
        u0 = np.array([1.0, 1.0 / 3.0, -1.0 / 3.0, -1.0], dtype=np.float64)
    elif mode == "chase1":
        u0 = np.array([1.35, 0.35, -0.35, -1.35], dtype=np.float64)
    elif mode == "avoid4":
        u0 = np.array([0.85, 0.55, 0.15, -1.55], dtype=np.float64)
    else:
        raise ValueError(f"Unknown utility mode: {mode!r}")
    if abs(beta) < 1.0e-7:
        return u0
    raw = np.expm1(beta * u0) / beta
    u_beta = u0.mean() + (raw - raw.mean()) * (u0.std() / raw.std())
    return np.asarray(u_beta, dtype=np.float64)


def payoff_vector(
    mode: UtilityMode = "arena",
    lambda_4th: float = 8.5,
    entropic_risk_beta: float = 0.0,
) -> np.ndarray:
    """Return exact 4-place payoff vector u4 (v72_config.hpp:29-56)."""
    return payoff_vector_f64(
        mode=mode,
        lambda_4th=lambda_4th,
        entropic_risk_beta=entropic_risk_beta,
    ).astype(np.float32)


# Wave-3 mean+var-matched (mean=+0.10, std=0.83066239) multi-utility training profiles
MULTI_UTILITY_PROFILES: dict[str, tuple[float, float, float, float]] = {
    "arena": (1.0, 0.6, 0.0, -1.2),
    "miai_a": (1.432023, 0.100000, -0.344008, -0.788015),
    "miai_b": (1.214451, 0.471484, -0.271484, -1.014451),
    "avoid4": (0.579565, 0.579565, 0.579565, -1.338695),
}


def parse_multi_utility_mix(spec: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Parse multi-utility profile mix spec (e.g. 'arena:0.5,miai_a:0.2,miai_b:0.15,avoid4:0.15').

    Returns `(names, probs_f64[K], u4_table_f32[K, 4])`, or empty arrays when `spec.strip() == ""`.
    """
    s = str(spec).strip()
    if not s:
        return (
            [],
            np.zeros((0,), dtype=np.float64),
            np.zeros((0, 4), dtype=np.float32),
        )
    names: list[str] = []
    weights: list[float] = []
    seen: set[str] = set()
    for raw_tok in s.split(","):
        tok = raw_tok.strip()
        if not tok:
            raise ValueError(f"Empty entry in multi_utility_mix={spec!r}")
        if ":" in tok:
            raw_name, raw_w = tok.split(":", 1)
        elif "=" in tok:
            raw_name, raw_w = tok.split("=", 1)
        else:
            raise ValueError(
                f"Invalid multi_utility_mix entry {tok!r} in {spec!r}; expected 'name:weight'"
            )
        name = raw_name.strip().lower()
        if name not in MULTI_UTILITY_PROFILES:
            raise ValueError(
                f"Unknown multi-utility profile {name!r}; valid={sorted(MULTI_UTILITY_PROFILES)}"
            )
        if name in seen:
            raise ValueError(f"Duplicate multi-utility profile {name!r} in {spec!r}")
        seen.add(name)
        try:
            w = float(raw_w.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid weight {raw_w!r} for profile {name!r} in {spec!r}") from exc
        if (not math.isfinite(w)) or w <= 0.0:
            raise ValueError(
                f"Weight for multi-utility profile {name!r} must be finite and > 0.0, got {w!r}"
            )
        names.append(name)
        weights.append(w)
    probs = np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(probs))
    if abs(w_sum - 1.0) > 1.0e-5:
        raise ValueError(
            f"multi_utility_mix weights must sum to 1.0 (within 1e-5), got {w_sum:.8f} from {spec!r}"
        )
    probs = probs / w_sum
    u4_table = np.asarray([MULTI_UTILITY_PROFILES[nm] for nm in names], dtype=np.float32)
    return names, probs, u4_table


EDM2_MAX_SIGMA_REL: float = math.sqrt(1.0 / 12.0)


def edm2_key_for_sigma(sigma: float) -> str:
    """Format canonical EDM2 profile key (e.g. 0.03->edm2_003, 0.075->edm2_0075, 0.10->edm2_010)."""
    s = float(sigma)
    if (not math.isfinite(s)) or not (0.0 < s < EDM2_MAX_SIGMA_REL):
        raise ValueError(
            f"EDM2 sigma_rel must be finite and in (0, sqrt(1/12)≈{EDM2_MAX_SIGMA_REL:.6f}), got {sigma!r}"
        )
    scaled = s * 100.0
    if abs(scaled - round(scaled)) < 1.0e-6:
        return f"edm2_{round(scaled):03d}"
    return f"edm2_{f'{s:.4f}'.rstrip('0').replace('.', '')}"


def parse_edm2_sigmas(spec: str, *, expected_count: int | None = 2) -> tuple[float, ...]:
    """Parse comma-separated EDM2 sigma_rel CLI string into validated tuple[float, ...]."""
    parts = [tok.strip() for tok in str(spec).split(",") if tok.strip()]
    if not parts:
        raise ValueError(f"--edm2-sigmas must be a comma-separated list of floats, got {spec!r}")
    sigmas = tuple(float(tok) for tok in parts)
    for s in sigmas:
        if (not math.isfinite(s)) or not (0.0 < s < EDM2_MAX_SIGMA_REL):
            raise ValueError(
                f"--edm2-sigmas values must be in (0, sqrt(1/12)≈{EDM2_MAX_SIGMA_REL:.6f}), got {spec!r}"
            )
    if len({round(s, 9) for s in sigmas}) != len(sigmas):
        raise ValueError(f"--edm2-sigmas must contain distinct values, got {spec!r}")
    if expected_count is not None and len(sigmas) != expected_count:
        raise ValueError(
            f"--edm2-sigmas currently requires exactly {expected_count} live slots for trainer.py, "
            f"got {len(sigmas)} ({spec!r}); use scripts/make_edm2_v72.py for post-hoc synthesis"
        )
    return sigmas


def resolve_default_vgrp_ckpt(
    *,
    preset: str,
    opd_mode: str = "off",
    repo_root: Path | None = None,
    colab_assets_dir: Path | None = None,
) -> str:
    """Resolve default V_GRP binary for TPU training without loading H3GRP1 under hybrid_4ply.

    For ``21m``, checks ``vgrp_h3grp2_v2_21m_s1.bin`` in ``/content/assets/`` and
    ``v7/v7.2/assets/`` before falling back to legacy ``vgrp_h3grp2.bin``. Never returns
    ``H3GRP1`` ``grp_v71.bin`` when ``opd_mode == "hybrid_4ply"``.
    """
    root = Path(__file__).resolve().parents[3] if repo_root is None else Path(repo_root)
    colab_dir = Path("/content/assets") if colab_assets_dir is None else Path(colab_assets_dir)
    v72_dir = root / "v7" / "v7.2" / "assets"
    v71_dir = root / "v7" / "v7.1" / "assets"
    preset_norm = str(preset).strip().lower()
    is_hybrid_opd = str(opd_mode).strip().lower() == "hybrid_4ply"

    candidates: list[Path] = []
    if preset_norm == "21m":
        candidates.extend(
            [
                colab_dir / "vgrp_h3grp2_v2_21m_s1.bin",
                v72_dir / "vgrp_h3grp2_v2_21m_s1.bin",
            ]
        )
    candidates.extend(
        [
            colab_dir / "vgrp_h3grp2.bin",
            v72_dir / "vgrp_h3grp2.bin",
        ]
    )
    if not is_hybrid_opd:
        candidates.append(v71_dir / "grp_v71.bin")

    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return ""


def hlgauss_bin_edges() -> jax.Array:
    """Return exact 22 bin edges for 21-bin HL-Gauss on [-24000, +24000]."""
    bw = (HL_GAUSS_MAX - HL_GAUSS_MIN) / float(HL_GAUSS_BINS)
    edges = np.array(
        [HL_GAUSS_MIN + k * bw for k in range(HL_GAUSS_BINS)] + [HL_GAUSS_MAX],
        dtype=np.float32,
    )
    return jnp.asarray(edges, dtype=jnp.float32)
