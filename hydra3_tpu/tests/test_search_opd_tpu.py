"""Fast pure-CPU pytest suite for Phase 4C Design-C TPU Search & K=1 Online OPD.

Run strictly on CPU so the local RTX 5070 GPU is never touched:
    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" python3 hydra3_tpu/tests/test_search_opd_tpu.py
"""

from __future__ import annotations

# ruff: noqa: E402
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")
_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
_TPU_SCRIPTS_DIR = _TPU_PKG_ROOT / "scripts"
for _p in (str(_TPU_PKG_ROOT), str(_TPU_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_search_tpu  # type: ignore[import-not-found]
import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    MAX_EVENTS,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    V72ModelConfig,
)
from hydra3_tpu.eval_tpu import pack_eval_infer_params
from hydra3_tpu.model import forward_model
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.search_opd_tpu import (
    DESC_COL_DECLARE_RIICHI,
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    KIND_ANKAN,
    KIND_CHI,
    KIND_DISCARD,
    KIND_PASS,
    KIND_RIICHI_DISCARD,
    KIND_RON,
    KIND_TSUMO,
    KIND_TSUMOGIRI,
    MAX_ACTIONS_BK,
    TOK_HERO_SEAT_ROW,
    TOK_MATCH_COL_CERT_BOTTOM,
    TOK_MATCH_COL_IS_HAITEI,
    TOK_MATCH_COL_LIVE_WALL,
    TOK_MATCH_COL_LIVE_WALL_LT4,
    TOK_MATCH_COL_OORASU,
    TOK_MATCH_COL_OPP_RIICHI_ANY,
    TOK_MATCH_COL_ROUND_IDX2,
    TOK_MATCH_COL_ROUND_IDX3,
    TOK_MATCH_COL_ROUND_SOUTH,
    TOK_MATCH_COL_SOUTH_PLUS,
    TOK_MATCH_COL_STILL_4TH_ENDS,
    TOK_MATCH_ROW,
    TOK_SEAT_COL_RIICHI,
    _masked_log_softmax_probs,
    _merge_twin_logits,
    _pairwise_discard_twins,
    compute_ess_bayes_weights,
    compute_hard_turn_mask,
    compute_purified_search_target,
    extract_public_turn_flags,
    make_stage1_privq_broadcast_fn,
    opd_override_calibration_slope,
    opd_skew_kl_loss,
    select_stage2_escalation,
)


def _base_turn_batch(bsz: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    logits = np.zeros((bsz, MAX_ACTIONS_BK), dtype=np.float32)
    logits[:, 0] = 3.0
    logits[:, 1:] = 0.0
    lc = np.full((bsz,), 4, dtype=np.int32)
    desc = np.zeros((bsz, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc[:, :, DESC_COL_KIND] = KIND_DISCARD
    tok = np.zeros((bsz, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.float32)
    return logits, lc, desc, tok


def test_hard_turn_mask_public_invariance_and_triggers() -> None:
    """Verify 0% hidden-state bias and exact triggers for margin, Riichi, Call, OppRiichi, Oorasu."""
    # Row 0: easy discard (margin 3.0 >= 1.40) -> False
    # Row 1: close top-2 margin (0.8 < 1.40) -> True
    # Row 2: Riichi/Dama decision (wide margin, kind=3) -> True
    # Row 3: contested Call/Pass (p_call ~ 0.15 in [0.05, 0.95], wide margin > 1.40) -> True
    # Row 4: uncontested Call/Pass (p_call ~ 0.01 < 0.05) -> False
    # Row 5: opponent Riichi with p_max ~ 0.88 < 0.96 (margin 2.0 > 1.40) -> True
    # Row 6: opponent Riichi with p_max ~ 0.985 >= 0.96 -> False
    # Row 7: South-4 Oorasu (wide margin) -> True
    # Row 8: forced single action (lc == 1, even in Oorasu) -> False
    logits, lc, desc, tok = _base_turn_batch(9)
    logits[1, 0], logits[1, 1] = 2.0, 1.2
    desc[2, 1, DESC_COL_KIND] = KIND_RIICHI_DISCARD
    desc[2, 1, DESC_COL_DECLARE_RIICHI] = 1
    lc[3] = 2
    desc[3, 0, DESC_COL_KIND], desc[3, 1, DESC_COL_KIND] = KIND_PASS, KIND_CHI
    logits[3, 0], logits[3, 1] = 1.75, 0.0  # margin=1.75 > 1.40, p_call=0.148 in [0.05, 0.95]
    lc[4] = 2
    desc[4, 0, DESC_COL_KIND], desc[4, 1, DESC_COL_KIND] = KIND_PASS, KIND_CHI
    logits[4, 0], logits[4, 1] = 4.6, 0.0  # p_call ~ 0.0099 < 0.05
    lc[5] = 2
    logits[5, 0], logits[5, 1] = 2.0, 0.0  # p_max = 0.881 < 0.96, margin 2.0 > 1.40
    tok[5, TOK_MATCH_ROW, TOK_MATCH_COL_OPP_RIICHI_ANY] = 1.0
    lc[6] = 2
    logits[6, 0], logits[6, 1] = 4.2, 0.0  # p_max = 0.985 >= 0.96
    tok[6, TOK_MATCH_ROW, TOK_MATCH_COL_OPP_RIICHI_ANY] = 1.0
    tok[7, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU] = 1.0
    lc[8] = 1
    tok[8, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU] = 1.0

    got = np.asarray(
        compute_hard_turn_mask(
            jnp.asarray(logits), jnp.asarray(lc), jnp.asarray(desc), jnp.asarray(tok), 1.40
        )
    )
    expected = np.array([False, True, True, True, False, True, False, True, False], dtype=np.bool_)
    assert np.array_equal(got, expected), f"got={got} expected={expected}"

    # Verify 100% invariance when arbitrary privileged columns [128..143] are appended & perturbed.
    rng = np.random.default_rng(123)
    tok_priv_a = np.concatenate(
        [tok, rng.normal(size=(9, SEQ_LEN, PRIV_EXTRA_COLS)).astype(np.float32)], -1
    )
    tok_priv_b = np.concatenate(
        [tok, rng.normal(scale=99.0, size=(9, SEQ_LEN, PRIV_EXTRA_COLS)).astype(np.float32)], -1
    )
    got_a = np.asarray(
        compute_hard_turn_mask(
            jnp.asarray(logits), jnp.asarray(lc), jnp.asarray(desc), jnp.asarray(tok_priv_a)
        )
    )
    got_b = np.asarray(
        compute_hard_turn_mask(
            jnp.asarray(logits), jnp.asarray(lc), jnp.asarray(desc), jnp.asarray(tok_priv_b)
        )
    )
    assert np.array_equal(got_a, got) and np.array_equal(got_b, got)

    # Verify Stage-2 escalation gate: agreement wide -> False; disagreement/close/Riichi/Oorasu -> True
    q0 = np.zeros((5, MAX_ACTIONS_BK), dtype=np.float32)
    lg5 = np.zeros((5, MAX_ACTIONS_BK), dtype=np.float32)
    lg5[:, 0] = 2.0
    lc5 = np.full((5,), 3, dtype=np.int32)
    q0[0, 0], q0[0, 1], q0[0, 2] = 0.40, 0.00, -0.10  # agrees + wide margin -> Stage 1 resolves
    q0[1, 0], q0[1, 1] = 0.00, 0.30  # disagrees with actor -> escalate
    q0[2, 0], q0[2, 1] = 0.10, 0.09  # razor close with tiny actor gap -> escalate
    lg5[2, 0], lg5[2, 1] = 0.1, 0.0
    q0[3, 0] = 0.50  # Riichi -> escalate
    q0[4, 0] = 0.50  # Oorasu -> escalate
    esc = np.asarray(
        select_stage2_escalation(
            jnp.asarray(lg5),
            jnp.asarray(q0),
            jnp.asarray(lc5),
            jnp.array([False, False, False, True, False]),
            jnp.array([False, False, False, False, True]),
            tau=0.03,
            margin_delta=0.035,
        )
    )
    assert np.array_equal(esc, np.array([False, True, True, True, True], dtype=np.bool_))


def test_ess_bayes_weights_valid_mask_and_ess_floor() -> None:
    """Verify world_valid==0 hard mask, exact sum=1.0, ESS >= target*n_valid, and all-invalid safety."""
    rng = np.random.default_rng(7)
    g_sz, k_w = 8, 32
    ll = rng.normal(scale=8.0, size=(g_sz, k_w)).astype(np.float32)
    valid = np.ones((g_sz, k_w), dtype=np.uint8)
    valid[0, :12] = 0
    ll[0, :12] = 1000.0  # huge log-lik on INVALID worlds must get EXACT 0 weight!
    ll[1] = np.linspace(0.0, 0.1, k_w, dtype=np.float32)  # gentle -> beta* = 1.0
    ll[2, 0] = 500.0  # extreme spike -> bisection tempers to meet ESS floor
    valid[3, :] = 0  # all invalid -> 0 weights, 0 ESS, 0 valid_frac, ZERO NaN!
    valid[4, 16:] = 0
    ll[4, 0] = 1.0e5

    target_r = 0.45
    w_norm, ess_r, v_frac = compute_ess_bayes_weights(
        jnp.asarray(ll), jnp.asarray(valid), target_ess_ratio=target_r
    )
    w_np, ess_np, vf_np = np.asarray(w_norm), np.asarray(ess_r), np.asarray(v_frac)
    assert np.all(np.isfinite(w_np)) and np.all(np.isfinite(ess_np)) and np.all(np.isfinite(vf_np))
    assert np.all(w_np[valid == 0] == 0.0), "Invalid worlds must receive exact 0.0 weight"
    assert np.allclose(w_np[3], 0.0) and ess_np[3] == 0.0 and vf_np[3] == 0.0

    for g in range(g_sz):
        if g == 3:
            continue
        n_v = int(np.sum(valid[g] > 0))
        assert abs(float(np.sum(w_np[g])) - 1.0) < 1.0e-5
        ess_val = 1.0 / float(np.sum(w_np[g] ** 2))
        assert ess_val >= target_r * n_v - 1.0e-3, f"row {g}: ESS={ess_val} < {target_r * n_v}"
        assert abs(vf_np[g] - (n_v / k_w)) < 1.0e-6


def test_theorem_g4_jensen_gap_nonneg_and_strict_on_disagreement() -> None:
    """Verify delta_jensen >= -1e-6 on random multi-world matrices and > 0 when worlds disagree."""
    rng = np.random.default_rng(42)
    g_sz, k_w = 12, 32
    logits = rng.normal(scale=1.5, size=(g_sz, MAX_ACTIONS_BK)).astype(np.float32)
    lc = rng.integers(2, 18, size=(g_sz,), dtype=np.int32)
    q_priv = rng.normal(scale=0.6, size=(g_sz, k_w, MAX_ACTIONS_BK)).astype(np.float32)
    ll = rng.normal(scale=1.5, size=(g_sz, k_w)).astype(np.float32)
    valid = (rng.uniform(size=(g_sz, k_w)) > 0.1).astype(np.uint8)
    valid[:, 0:2] = 1
    w_norm, ess_r, v_frac = compute_ess_bayes_weights(jnp.asarray(ll), jnp.asarray(valid))

    tgt = compute_purified_search_target(
        jnp.asarray(logits),
        jnp.asarray(lc),
        jnp.asarray(q_priv),
        w_norm,
        ess_r,
        v_frac,
        eq_logits=jnp.asarray(logits),
    )
    dj = np.asarray(tgt.delta_jensen)
    assert np.all(np.isfinite(dj)) and float(np.min(dj)) >= -1.0e-6

    # Row 0: pure world shift Q[k, a] = c_k + q_bar[a] -> delta_jensen == 0
    # Row 1: strong world disagreement (half worlds prefer a=0, half prefer a=1) -> delta_jensen > 0
    q2 = np.zeros((2, k_w, MAX_ACTIONS_BK), dtype=np.float32)
    shifts = rng.normal(size=(k_w, 1)).astype(np.float32)
    q2[0, :, :4] = shifts + np.array([[0.3, -0.1, 0.0, 0.2]], dtype=np.float32)
    q2[1, : k_w // 2, 0], q2[1, : k_w // 2, 1] = 1.0, -1.0
    q2[1, k_w // 2 :, 0], q2[1, k_w // 2 :, 1] = -1.0, 1.0
    w_unif = jnp.full((2, k_w), 1.0 / k_w, dtype=jnp.float32)
    z_lg2 = jnp.zeros((2, MAX_ACTIONS_BK), dtype=jnp.float32)
    t2 = compute_purified_search_target(
        z_lg2,
        jnp.array([4, 4], dtype=jnp.int32),
        jnp.asarray(q2),
        w_unif,
        jnp.ones((2,), dtype=jnp.float32),
        jnp.ones((2,), dtype=jnp.float32),
        eq_logits=z_lg2,
        tau_opd=0.10,
        beta_eq=0.02,
    )
    dj2 = np.asarray(t2.delta_jensen)
    assert abs(float(dj2[0])) < 1.0e-5, f"Shift-invariant Jensen gap should be 0, got {dj2[0]}"
    assert float(dj2[1]) > 0.25, (
        f"Disagreeing worlds must yield strict Jensen gap > 0, got {dj2[1]}"
    )


def test_completed_q_positive_support_and_cert_bottom_mask() -> None:
    """Verify Action-Specific Completed-Q has 0 dead zeros, 0 padded mass, and CertBottom <= 1e-5."""
    g_sz, k_w = 3, 16
    lc = np.array([6, 5, 4], dtype=np.int32)
    logits = np.zeros((g_sz, MAX_ACTIONS_BK), dtype=np.float32)
    logits[0, :6] = [12.0, 0.0, -5.0, -12.0, -15.0, -17.0]  # sharp prior
    logits[1, :5] = [1.0, 0.8, 0.5, -0.5, 4.0]  # slot 4 is CertBottom Tsumo!
    logits[2, :4] = [0.2, 0.1, 0.0, -0.1]

    q_priv_0 = np.zeros((g_sz, k_w, MAX_ACTIONS_BK), dtype=np.float32)
    q_priv_0[0, :, :6] = [
        0.1,
        0.3,
        -0.2,
        -0.6,
        0.9,
        -0.9,
    ]  # slot 4 unrolled high outlier -> capped!
    q_priv_0[1, :, :5] = [0.2, 0.5, 0.1, -0.3, 0.95]
    q_priv_0[2, :, :4] = [0.0, 0.4, -0.1, -0.2]

    shortlist = np.zeros((g_sz, MAX_ACTIONS_BK), dtype=np.bool_)
    shortlist[0, :2] = True
    shortlist[1, :3] = True
    shortlist[2, :2] = True
    u_leaf = q_priv_0 + 0.15  # uniform +0.15 Stage-2 level shift
    u_leaf[0, :, 1] += 0.25
    cert_bot = np.zeros((g_sz, MAX_ACTIONS_BK), dtype=np.bool_)
    cert_bot[1, 4] = True

    w_unif = jnp.full((g_sz, k_w), 1.0 / k_w, dtype=jnp.float32)
    tgt = compute_purified_search_target(
        jnp.asarray(logits),
        jnp.asarray(lc),
        jnp.asarray(q_priv_0),
        w_unif,
        jnp.ones((g_sz,), dtype=jnp.float32),
        jnp.ones((g_sz,), dtype=jnp.float32),
        shortlist_mask=jnp.asarray(shortlist),
        u_leaf=jnp.asarray(u_leaf),
        eq_logits=jnp.asarray(logits),
        cert_bottom_mask=jnp.asarray(cert_bot),
    )
    sig = np.asarray(tgt.sigma_star)
    q_comp = np.asarray(tgt.q_completed)

    for g in range(g_sz):
        lcg = int(lc[g])
        assert abs(float(np.sum(sig[g])) - 1.0) < 1.0e-5
        assert float(np.sum(sig[g, lcg:])) == 0.0, "Zero padded mass required"
        for a in range(lcg):
            if cert_bot[g, a]:
                assert sig[g, a] <= 1.0e-5, f"CertBottom slot must be <= 1e-5, got {sig[g, a]}"
            else:
                assert sig[g, a] > 0.0, f"Dead zero sigma* at g={g}, a={a}"

    # Unrolled action-specific ordering preserved & outlier capped by v_mix (not dead zeros!)
    assert q_comp[0, 2] > q_comp[0, 3] > q_comp[0, 5]
    assert q_comp[0, 4] <= max(float(q_comp[0, 0]), float(q_comp[0, 1])) + 1.0e-4
    assert np.all(np.asarray(tgt.w_surp) >= 0.25)


def test_opd_skew_kl_loss_grad_finite_diff_padded_and_revival() -> None:
    """Verify exact gradient parity (<1e-3), NaN-safety on K=1..32, and collapsed 0.001 revival."""
    rng = np.random.default_rng(99)
    b_sz = 6
    lc = jnp.array([2, 3, 5, 8, 17, 32], dtype=jnp.int32)
    logits_np = rng.normal(scale=1.2, size=(b_sz, MAX_ACTIONS_BK)).astype(np.float32)
    raw_t = np.abs(rng.normal(size=(b_sz, MAX_ACTIONS_BK)).astype(np.float32)) + 0.05
    valid_m = np.arange(MAX_ACTIONS_BK)[None, :] < np.asarray(lc)[:, None]
    sigma_np = np.where(valid_m, raw_t, 0.0)
    sigma_np /= np.sum(sigma_np, axis=-1, keepdims=True)
    weights = jnp.array([1.0, 0.5, 2.0, 1.5, 0.8, 1.2], dtype=jnp.float32)

    def _loss_only(lg: jax.Array) -> jax.Array:
        val, _ = opd_skew_kl_loss(lg, jnp.asarray(sigma_np), lc, weights)
        return val

    def _ref_loss_f64(lg64: np.ndarray) -> float:
        w64 = np.asarray(weights, dtype=np.float64)
        tot = 0.0
        for i in range(b_sz):
            k = int(lc[i])
            z = lg64[i, :k] - np.max(lg64[i, :k])
            q = np.exp(z) / np.sum(np.exp(z))
            p = sigma_np[i, :k].astype(np.float64)
            srkl = float(np.sum(q * np.clip(np.log(q) - np.log(0.90 * p + 0.10 * q), -3.0, 3.0)))
            skl = float(np.sum(p * np.clip(np.log(p) - np.log(0.10 * p + 0.90 * q), -3.0, 3.0)))
            tot += float(w64[i]) * (0.85 * srkl + 0.15 * skl)
        return tot / float(np.sum(w64))

    g_ana = np.asarray(jax.grad(_loss_only)(jnp.asarray(logits_np)), dtype=np.float64)
    eps = 1.0e-6
    max_rel = 0.0
    for row in range(b_sz):
        for col in range(int(lc[row])):
            lp = logits_np.astype(np.float64)
            lm = logits_np.astype(np.float64)
            lp[row, col] += eps
            lm[row, col] -= eps
            g_num = (_ref_loss_f64(lp) - _ref_loss_f64(lm)) / (2.0 * eps)
            denom = max(abs(g_num), abs(g_ana[row, col]), 1.0e-6)
            max_rel = max(max_rel, abs(g_ana[row, col] - g_num) / denom)
    assert max_rel < 1.0e-3, f"Analytical vs finite-diff max_rel_err={max_rel:.3e} >= 1e-3"
    # Padded slots must have exact 0.0 gradient!
    assert float(np.max(np.abs(g_ana[~valid_m]))) == 0.0

    # Full K=0..32 sweep (33 rows including lc=0 padding + exact 0.0 CertBottom target slot!)
    lc_sweep = jnp.arange(0, 33, dtype=jnp.int32)
    lg_sweep = jnp.asarray(rng.normal(scale=4.0, size=(33, MAX_ACTIONS_BK)).astype(np.float32))
    sig_sweep = np.zeros((33, MAX_ACTIONS_BK), dtype=np.float32)
    for k in range(1, 33):
        sig_sweep[k, :k] = 1.0 / float(k)
    sig_sweep[4, 3] = 0.0
    sig_sweep[4, :3] = 1.0 / 3.0
    loss_sw, tel_sw = opd_skew_kl_loss(
        lg_sweep,
        jnp.asarray(sig_sweep),
        lc_sweep,
        delta_jensen=jnp.full((33,), 0.05, dtype=jnp.float32),
        gamma_purif=jnp.full((33,), 0.80, dtype=jnp.float32),
    )
    g_sw = jax.grad(lambda z: opd_skew_kl_loss(z, jnp.asarray(sig_sweep), lc_sweep)[0])(lg_sweep)
    assert bool(jnp.isfinite(loss_sw)) and bool(jnp.all(jnp.isfinite(g_sw)))
    for k in (
        "opd_kl_rev",
        "opd_top1_overlap",
        "opd_override_rate",
        "opd_jensen_gap",
        "opd_purif_gamma",
    ):
        assert k in tel_sw and bool(jnp.isfinite(tel_sw[k]))

    # Collapsed 0.001 action revival when sigma* favors it (0.50 mass on collapsed action 1!)
    lg_col = jnp.array([[float(np.log(0.999 / 0.001)), 0.0] + [0.0] * 30], dtype=jnp.float32)
    sig_col = jnp.array([[0.50, 0.50] + [0.0] * 30], dtype=jnp.float32)
    lc_col = jnp.array([2], dtype=jnp.int32)
    g_col = jax.grad(lambda z: opd_skew_kl_loss(z, sig_col, lc_col)[0])(lg_col)
    assert float(g_col[0, 1]) < -1.0e-3, (
        f"Expected strong negative grad pulling up 0.001 action, got {g_col[0, 1]}"
    )
    z_cur = lg_col
    for _ in range(40):
        z_cur = z_cur - 40.0 * jax.grad(lambda z: opd_skew_kl_loss(z, sig_col, lc_col)[0])(z_cur)
    p_after = float(jax.nn.softmax(z_cur[0, :2])[1])
    assert p_after > 0.25, f"Collapsed 0.001 action failed to revive: p_after={p_after:.4f}"

    # Calibration slope canary
    pg = jnp.array([0.05, 0.10, 0.20, 0.30, 0.40], dtype=jnp.float32)
    rg = 0.75 * pg + 0.02
    slope = float(opd_override_calibration_slope(pg, rg, jnp.ones_like(pg)))
    assert abs(slope - 0.75) < 1.0e-4


def test_stage1_privq_broadcast_exact_parity_and_eval_cli() -> None:
    """Verify Stage-1 broadcast PrivQ matches full forward_model and test eval_search_tpu CLI."""
    cfg = V72ModelConfig(
        preset="tiny_s4", width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=True
    )
    params = init_model_params(cfg, seed=11)
    inf_params = pack_eval_infer_params(params, cfg, None)
    rng = np.random.default_rng(17)
    g_roots, k_w = 2, 4
    tok_pub = rng.normal(scale=0.3, size=(g_roots, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32)
    events = rng.integers(0, 65535, size=(g_roots, MAX_EVENTS), dtype=np.uint32)
    ev_lens = np.array([12, 5], dtype=np.int32)
    desc = np.zeros((g_roots, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc[:, :, DESC_COL_KIND] = KIND_DISCARD
    desc[:, :, 3] = np.arange(MAX_ACTIONS_BK, dtype=np.int8)[None, :] % 34
    lc = np.array([5, 3], dtype=np.int32)
    priv_extra = rng.normal(scale=0.3, size=(g_roots * k_w, SEQ_LEN, PRIV_EXTRA_COLS)).astype(
        np.float32
    )

    bcast_fn = make_stage1_privq_broadcast_fn(cfg, num_worlds=k_w)
    q_bcast = np.asarray(
        bcast_fn(
            inf_params,
            jnp.asarray(tok_pub, jnp.bfloat16),
            jnp.asarray(events),
            jnp.asarray(ev_lens),
            jnp.asarray(desc),
            jnp.asarray(lc),
            jnp.asarray(priv_extra, jnp.bfloat16),
        )
    )
    ref_out = forward_model(
        params,
        cfg,
        jnp.repeat(jnp.asarray(tok_pub, jnp.bfloat16), k_w, axis=0),
        tokens_priv_extra_bf16=jnp.asarray(priv_extra, jnp.bfloat16),
        events_u32=jnp.repeat(jnp.asarray(events), k_w, axis=0),
        event_lens=jnp.repeat(jnp.asarray(ev_lens), k_w, axis=0),
        desc_bk=jnp.repeat(jnp.asarray(desc), k_w, axis=0),
        legal_counts=jnp.repeat(jnp.asarray(lc), k_w, axis=0),
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
    )
    assert ref_out.action_logits is not None
    q_ref = np.asarray(ref_out.action_logits).reshape(g_roots, k_w, MAX_ACTIONS_BK)
    assert float(np.max(np.abs(q_bcast - q_ref))) < 1.0e-5

    # Smoke-test eval_search_tpu CLI parser + DesignCSearchCoordinator + P1-25 telemetry fields!
    parsed = eval_search_tpu.build_arg_parser().parse_args(
        [
            "--search-mode",
            "design_c_2stage",
            "--cand-ckpt",
            "__synthetic__",
            "--privq-ckpt",
            "__synthetic__",
            "--eq-ckpt",
            "__synthetic__",
            "--opp-type",
            "hydra711",
            "--games",
            "16",
            "--seed",
            "91000",
            "--k1-worlds",
            "4",
            "--k-worlds",
            "4",
            "--wave-size",
            "8",
            "--rollout-depth",
            "6",
            "--tau",
            "0.07",
            "--beta-mag",
            "0.02",
        ]
    )
    scfg = eval_search_tpu.SearchEvalConfig.from_namespace(parsed)
    assert scfg.ext_opp_type() == "v71"
    assert abs(scfg.resolved_oorasu_tau() - 0.07) < 1.0e-7
    assert abs(scfg.c_q - 0.90) < 1.0e-7
    assert abs(scfg.stage2_rollout_blend - 1.00) < 1.0e-7
    assert not scfg.allow_stage1_override

    class _MockSearchPool:
        def sample_worlds(
            self, game_indices: np.ndarray, k_worlds: int, **_: Any
        ) -> dict[str, np.ndarray]:
            gn = int(game_indices.shape[0])
            wv = np.ones((gn, k_worlds), dtype=np.uint8)
            wv[0, 0] = 0  # inject 1 riichi-invalid world
            return {
                "priv_extra": np.zeros((gn * k_worlds, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.float32),
                "world_valid": wv,
                "log_lik_delta": np.zeros((gn, k_worlds), dtype=np.float32),
            }

        def rollout_shortlist(
            self,
            game_indices: np.ndarray,
            shortlist_mask: np.ndarray,
            k_worlds: int,
            rollout_depth: int,
            **_: Any,
        ) -> dict[str, np.ndarray]:
            del shortlist_mask, rollout_depth
            gn = int(game_indices.shape[0])
            u = np.zeros((gn, k_worlds, MAX_ACTIONS_BK), dtype=np.float32)
            u[:, :, 1] = 0.60  # Stage-2 strongly favors action 1
            return {"u_leaf": u}

    def _mock_actor(tok_in: np.ndarray, *_: Any) -> dict[str, np.ndarray]:
        b = int(tok_in.shape[0])
        lg = np.zeros((b, MAX_ACTIONS_BK), dtype=np.float32)
        lg[:, 0] = 3.0  # row 0 easy; row 1 close margin; row 2 Oorasu + CertBottom top-1 on slot 2
        lg[1, 0], lg[1, 1] = 0.4, 0.2
        lg[2, 2] = 5.0
        return {"action_logits": lg}

    def _mock_eq(tok_in: Any, *_: Any) -> np.ndarray:
        b = int(tok_in.shape[0])
        lg = np.zeros((b, MAX_ACTIONS_BK), dtype=np.float32)
        lg[:, 0] = 1.5
        return lg

    tok_e = np.zeros((3, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.float32)
    tok_e[2, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU] = 1.0
    tok_e[2, TOK_MATCH_ROW, TOK_MATCH_COL_CERT_BOTTOM] = 1.0
    desc_e = np.zeros((3, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc_e[:, :, DESC_COL_KIND] = KIND_DISCARD
    desc_e[2, 2, DESC_COL_KIND] = KIND_TSUMO
    lc_e = np.array([4, 4, 3], dtype=np.int32)

    coord = eval_search_tpu.DesignCSearchCoordinator(
        scfg,
        actor_forward_fn=_mock_actor,
        eq_forward_fn=_mock_eq,
        stage1_privq_fn=bcast_fn,
        privq_params=inf_params,
        search_pool=_MockSearchPool(),
    )
    acts = coord.select_actions(
        tok_e,
        np.zeros((3, MAX_EVENTS), dtype=np.uint32),
        np.zeros((3,), dtype=np.int32),
        desc_e,
        lc_e,
    )
    assert acts.shape == (3,) and int(acts[0]) == 0 and int(acts[2]) != 2
    t_out = coord.telemetry.to_dict()
    for req_key in (
        "riichi_invalid_worlds",
        "agari_cert_applied",
        "bayes_ess_ratio",
        "jensen_gap",
        "hard_turn_rate",
        "tier1_resolve_rate",
        "search_override_rate",
    ):
        assert req_key in t_out, f"Missing P1-25 telemetry field {req_key}"
    assert t_out["riichi_invalid_worlds"] >= 1 and t_out["agari_cert_applied"] >= 1


def test_actor_minibatch_loss_opd_hook_parity_and_1ply_trainer() -> None:
    """Verify actor_minibatch_loss OPD blend (0-overhead when None) & 1ply end-to-end trainer."""
    from hydra3_tpu.config import V72RlConfig
    from hydra3_tpu.rl_loss import actor_minibatch_loss
    from hydra3_tpu.trainer import Hydra3TpuTrainer, make_initial_train_state

    cfg = V72ModelConfig(
        preset="tiny_opd", width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=False
    )
    qcfg = V72ModelConfig(
        preset="tiny_opd", width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=True
    )
    rl_off = V72RlConfig(
        gens=4,
        batch_per_cohort=4,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        opt_mode="adamw",
        opd_mode="off",
    )
    rl_on = V72RlConfig(
        gens=4,
        batch_per_cohort=4,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        opt_mode="adamw",
        opd_mode="1ply",
        allow_biased_1ply_opd=True,
        opd_lambda=0.70,
        opd_tau=0.10,
        opd_beta_eq=0.02,
        opd_c_q=0.45,
    )
    params = init_model_params(cfg, seed=21)
    rng = np.random.default_rng(23)
    b_sz = 6
    tok_pub = jnp.asarray(
        rng.normal(scale=0.2, size=(b_sz, SEQ_LEN, PUBLIC_WIRE_WIDTH)), jnp.bfloat16
    )
    events = jnp.asarray(rng.integers(0, 1024, size=(b_sz, MAX_EVENTS), dtype=np.uint32))
    ev_lens = jnp.array([4, 3, 2, 5, 1, 6], dtype=jnp.int32)
    desc = np.zeros((b_sz, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc[:, :, DESC_COL_KIND] = KIND_DISCARD
    desc[:, :, 3] = np.arange(MAX_ACTIONS_BK, dtype=np.int8)[None, :] % 34
    desc_j = jnp.asarray(desc)
    lc = jnp.array([4, 5, 3, 6, 2, 4], dtype=jnp.int32)
    valid_m = np.arange(MAX_ACTIONS_BK)[None, :] < np.asarray(lc)[:, None]
    old_lp = jnp.asarray(
        np.where(valid_m, -np.log(np.asarray(lc, dtype=np.float32)[:, None]), -1.0e30),
        dtype=jnp.float32,
    )
    q_priv = jnp.asarray(
        np.where(valid_m, rng.normal(scale=0.5, size=(b_sz, MAX_ACTIONS_BK)), 0.0),
        dtype=jnp.float32,
    )
    common_kw = {
        "tokens_bf16": tok_pub,
        "events_u32": events,
        "event_lens": ev_lens,
        "desc_bk": desc_j,
        "legal_counts": lc,
        "chosen_local": jnp.zeros((b_sz,), dtype=jnp.int32),
        "old_logp": old_lp,
        "ema_logp": old_lp,
        "q_priv": q_priv,
        "adv_td": jnp.asarray(rng.normal(scale=0.2, size=(b_sz,)), dtype=jnp.float32),
        "hero_mask": jnp.ones((b_sz,), dtype=jnp.bool_),
        "rank4_soft_tgt": jnp.full((b_sz, 4, 4), 0.25, dtype=jnp.float32),
        "hlgauss_tgt": jnp.zeros((b_sz,), dtype=jnp.float32),
        "hlgauss_mask": jnp.ones((b_sz,), dtype=jnp.float32),
        "b1_target_u8": jnp.zeros((b_sz, 4, 37), dtype=jnp.uint8),
        "b2_wait_u64": jnp.zeros((b_sz, 3, 2), dtype=jnp.uint32),
        "b2_danger_u64": jnp.zeros((b_sz, 3, 2), dtype=jnp.uint32),
        "alpha_q": jnp.float32(1.0),
        "ent_scale": jnp.float32(1.0),
    }

    # 1. Zero overhead / exact bit-parity when opd_sigma_star is None
    l_off, aux_off = actor_minibatch_loss(params, cfg, rl_off, **common_kw)
    l_none, aux_none = actor_minibatch_loss(params, cfg, rl_on, **common_kw)
    assert float(jnp.abs(l_off - l_none)) == 0.0
    assert "loss_opd" not in aux_off and "loss_opd" not in aux_none

    # 2. K=1 welch_z0=0.0 purification has zero NaNs & gamma_purif == 1.0
    ones_b = jnp.ones((b_sz,), dtype=jnp.float32)
    tgt1 = compute_purified_search_target(
        old_lp,
        lc,
        q_priv[:, None, :],
        ones_b[:, None],
        ones_b,
        ones_b,
        eq_logits=old_lp,
        tau_opd=0.10,
        beta_eq=0.02,
        c_q=0.45,
        welch_z0=0.0,
    )
    assert bool(jnp.all(jnp.isfinite(tgt1.sigma_star)))
    assert bool(jnp.allclose(tgt1.gamma_purif, 1.0))

    # 3. OPD active on hard rows only (including zero-sum target fallback row 4 -> safe!)
    sigma_in = np.asarray(tgt1.sigma_star, dtype=np.float32).copy()
    sigma_in[4, :] = 0.0
    hard_m = jnp.array([True, False, True, False, True, False], dtype=jnp.bool_)
    (l_opd_tot, aux_opd), grads = jax.value_and_grad(
        lambda p: actor_minibatch_loss(
            p,
            cfg,
            rl_on,
            opd_sigma_star=jnp.asarray(sigma_in),
            opd_hard_mask=hard_m,
            opd_surp_w=tgt1.w_surp,
            opd_delta_jensen=tgt1.delta_jensen,
            opd_gamma_purif=tgt1.gamma_purif,
            **common_kw,
        ),
        has_aux=True,
    )(params)
    assert bool(jnp.isfinite(l_opd_tot))
    assert float(aux_opd["loss_opd"]) >= 0.0
    assert abs(float(aux_opd["opd_hard_frac"]) - (2.0 / 6.0)) < 1.0e-5
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(grads))

    # 4. End-to-end Hydra3TpuTrainer run_generation with opd_mode="1ply" on real MahCuTpuPool
    import math
    import os

    import _mahcu_tpu_ext as mext

    repo_root = Path(__file__).resolve().parents[2]
    tables_cand = [
        Path(os.environ["MAHCU_TABLES_DIR"]) if os.environ.get("MAHCU_TABLES_DIR") else None,
        repo_root / "mahcu" / "assets",
        Path("/home/cachybtw/dev/hydra3/mahcu/assets"),
    ]
    tables_dir = next(
        (p for p in tables_cand if p is not None and (p / "hand_cache.bin").exists()), None
    )
    assert tables_dir is not None, "hand_cache.bin not found (set MAHCU_TABLES_DIR)"
    pool = mext.MahCuTpuPool(str(tables_dir), 4, 2, 2, 777, 0, 16)
    for c in range(2):
        pool.reset_cohort(c, True)
    qparams = init_model_params(qcfg, seed=22)
    st = make_initial_train_state(params, qparams, cfg, qcfg, seed=99, use_muon=False)
    rl_blocked = V72RlConfig(
        gens=4,
        batch_per_cohort=4,
        num_cohorts=2,
        horizon=4,
        opd_mode="1ply",
        allow_biased_1ply_opd=False,
    )
    try:
        Hydra3TpuTrainer(
            cfg,
            qcfg,
            rl_blocked,
            pack_steps=2,
            seed=99,
            auto_warmup_compile=False,
            tables_dir=str(tables_dir),
        )
        raise AssertionError("P0-07: expected ValueError for opd_mode='1ply' without opt-in")
    except ValueError:
        pass
    trainer = Hydra3TpuTrainer(
        cfg,
        qcfg,
        rl_on,
        pack_steps=2,
        seed=99,
        auto_warmup_compile=False,
        tables_dir=str(tables_dir),
    )
    try:
        st2, m = trainer.run_generation(st, pool, gen=1)
        assert float(m["nonfinite"]) == 0.0
        for mk in (
            "opd_loss",
            "opd_kl_rev",
            "opd_override_rate",
            "opd_hard_frac",
            "opd_purif_gamma",
        ):
            assert mk in m and math.isfinite(float(m[mk])), f"Missing/nonfinite {mk}={m.get(mk)}"
        assert float(m["opd_hard_frac"]) > 0.0
        assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree.leaves(st2.actor))
    finally:
        trainer.close()

    # 5. End-to-end Hydra3TpuTrainer run_generation with opd_mode="hybrid_4ply" (real BeliefSearchPool!)
    rl_hyb = V72RlConfig(
        gens=4,
        batch_per_cohort=4,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        opt_mode="adamw",
        opd_mode="hybrid_4ply",
        opd_lambda=0.70,
        opd_k_worlds=4,
        opd_shortlist_m=2,
        opd_rollout_depth=2,
        opd_max_roots=4,
        opd_purif_z0=1.25,
    )
    trainer_h = Hydra3TpuTrainer(
        cfg,
        qcfg,
        rl_hyb,
        pack_steps=2,
        seed=101,
        auto_warmup_compile=False,
        tables_dir=str(tables_dir),
    )
    try:
        st3, mh = trainer_h.run_generation(st2, pool, gen=2)
        assert float(mh["nonfinite"]) == 0.0
        assert float(mh["opd_hard_frac"]) > 0.0
        for mk in ("opd_loss", "opd_kl_rev", "opd_jensen_gap", "opd_purif_gamma"):
            assert mk in mh and math.isfinite(float(mh[mk])), f"hybrid {mk}={mh.get(mk)}"
        assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree.leaves(st3.actor))
    finally:
        trainer_h.close()


def test_s0c_eq_logits_fail_fast_and_stage1_ban() -> None:
    """Verify G0..G3 eq_logits=None fail-fast and raw Stage-1 standalone override ban."""
    lg = jnp.zeros((2, MAX_ACTIONS_BK), dtype=jnp.float32)
    lc = jnp.array([4, 4], dtype=jnp.int32)
    q0 = jnp.zeros((2, 8, MAX_ACTIONS_BK), dtype=jnp.float32)
    w = jnp.full((2, 8), 1.0 / 8.0, dtype=jnp.float32)
    ones = jnp.ones((2,), dtype=jnp.float32)

    # beta_eq > 0 with eq_logits=None must fail-fast by default!
    try:
        compute_purified_search_target(lg, lc, q0, w, ones, ones, beta_eq=0.02, eq_logits=None)
        raise AssertionError("Expected ValueError when beta_eq > 0 and eq_logits is None")
    except ValueError:
        pass

    # Explicit opt-in via allow_self_eq=True or beta_eq=0.0 succeeds cleanly.
    t_zero = compute_purified_search_target(lg, lc, q0, w, ones, ones, beta_eq=0.0, eq_logits=None)
    t_self = compute_purified_search_target(
        lg, lc, q0, w, ones, ones, beta_eq=0.02, eq_logits=None, allow_self_eq=True
    )
    assert bool(jnp.all(jnp.isfinite(t_zero.sigma_star)))
    assert bool(jnp.all(jnp.isfinite(t_self.sigma_star)))

    # Raw Stage-1 standalone mode must fail-fast unless allow_stage1_override=True.
    bad_s1 = eval_search_tpu.SearchEvalConfig(
        search_mode="stage1_privq",
        cand_ckpt="__syn__",
        privq_ckpt="__syn__",
        allow_stage1_override=False,
    )
    try:
        bad_s1.validate()
        raise AssertionError("Expected ValueError for stage1_privq without allow_stage1_override")
    except ValueError:
        pass

    # Coordinator with beta_mag > 0 and no eq_forward_fn must fail-fast unless allow_self_eq=True.
    cfg_no_eq = eval_search_tpu.SearchEvalConfig(
        search_mode="design_c_2stage",
        cand_ckpt="__syn__",
        privq_ckpt="__syn__",
        k1_worlds=8,
        k_worlds=4,
        wave_size=16,
        beta_mag=0.02,
        allow_self_eq=False,
    )
    try:
        eval_search_tpu.DesignCSearchCoordinator(
            cfg_no_eq, actor_forward_fn=lambda *_: {"action_logits": np.zeros((1, 32), np.float32)}
        )
        raise AssertionError("Expected ValueError when beta_mag > 0 without eq_forward_fn")
    except ValueError:
        pass


def test_s0c_twin_mass_merge_shortlist_dedup_and_sashikomi() -> None:
    """Verify RC-4 twin mass merge (Replay #01 fix), shortlist dedup, and Oorasu Sashikomi slot."""
    # Replay #01 scenario: safe 1m split 44.7% (DISCARD) + 40.9% (TSUMOGIRI) vs live 6s 14.4%.
    p_d1, p_t1, p_6s = 0.447, 0.409, 0.144
    lg = np.full((1, MAX_ACTIONS_BK), -30.0, dtype=np.float32)
    lg[0, 0] = math.log(p_d1)
    lg[0, 1] = math.log(p_t1)
    lg[0, 2] = math.log(p_6s)
    desc = np.zeros((1, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc[0, 0, DESC_COL_KIND], desc[0, 0, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 0
    desc[0, 1, DESC_COL_KIND], desc[0, 1, DESC_COL_PRIMARY_FACE] = KIND_TSUMOGIRI, 0
    desc[0, 2, DESC_COL_KIND], desc[0, 2, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 23
    lc = np.array([3], dtype=np.int32)

    # Mild Q edge for 6s (+0.10) would beat unmerged 44.7% (-ln(2) handicap), but NOT merged 85.6%!
    k_w = 16
    q0 = np.zeros((1, k_w, MAX_ACTIONS_BK), dtype=np.float32)
    q0[0, :, 2] = 0.10
    w = jnp.full((1, k_w), 1.0 / k_w, dtype=jnp.float32)
    ones = jnp.ones((1,), dtype=jnp.float32)

    tgt = compute_purified_search_target(
        jnp.asarray(lg),
        jnp.asarray(lc),
        jnp.asarray(q0),
        w,
        ones,
        ones,
        eq_logits=jnp.asarray(lg),
        desc_bk=jnp.asarray(desc),
        tau_opd=0.07,
        beta_eq=0.02,
        c_q=0.45,
        welch_z0=0.0,
    )
    sig = np.asarray(tgt.sigma_star[0])
    assert int(tgt.best_idx[0]) == 0, (
        f"Merged 85.6% twin 1m must stay #1, got {int(tgt.best_idx[0])}"
    )
    assert not bool(tgt.override_mask[0])
    assert abs(float(np.sum(sig[:3])) - 1.0) < 1.0e-5
    assert float(sig[0] + sig[1]) > float(sig[2])

    # Verify exact zero-bias sigma* == pi at Q == 0 with twin merge.
    tgt_zero = compute_purified_search_target(
        jnp.asarray(lg),
        jnp.asarray(lc),
        jnp.zeros_like(jnp.asarray(q0)),
        w,
        ones,
        ones,
        eq_logits=jnp.asarray(lg),
        desc_bk=jnp.asarray(desc),
        tau_opd=0.07,
        beta_eq=0.02,
        welch_z0=0.0,
    )
    assert np.allclose(np.asarray(tgt_zero.sigma_star[0, :3]), [p_d1, p_t1, p_6s], atol=1.0e-5)

    # Shortlist deduplication + Oorasu Sashikomi slot test (hero_rank <= 3 & rud > 0.015):
    # 5 legal actions: slots 0 & 1 are twins of face 0; slot 2 face 5; slot 3 face 10 (Sashikomi);
    # slot 4 face 15. Row 0: rank 2, rud=0.010 <= 0.015 (skip); Row 1: rank 3, rud=0.22 > 0.015
    # (take slot 3); Row 2: rank 4 (4th place), rud=0.22 > 0.015 (strictly exclude!).
    cfg = eval_search_tpu.SearchEvalConfig(
        search_mode="design_c_2stage",
        cand_ckpt="__syn__",
        privq_ckpt="__syn__",
        shortlist_m=3,
        k1_worlds=8,
        k_worlds=4,
        wave_size=16,
        allow_self_eq=True,
    )
    coord = eval_search_tpu.DesignCSearchCoordinator(
        cfg, actor_forward_fn=lambda *_: {"action_logits": np.zeros((1, 32), np.float32)}
    )
    lg_sl = np.full((3, MAX_ACTIONS_BK), -10.0, dtype=np.float32)
    lg_sl[:, :5] = [2.0, 1.9, 1.0, -1.0, 0.5]
    q_sl = np.zeros((3, MAX_ACTIONS_BK), dtype=np.float32)
    desc_sl = np.zeros((3, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc_sl[:, 0, DESC_COL_KIND], desc_sl[:, 0, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 0
    desc_sl[:, 1, DESC_COL_KIND], desc_sl[:, 1, DESC_COL_PRIMARY_FACE] = KIND_TSUMOGIRI, 0
    desc_sl[:, 2, DESC_COL_KIND], desc_sl[:, 2, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 5
    desc_sl[:, 3, DESC_COL_KIND], desc_sl[:, 3, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 10
    desc_sl[:, 4, DESC_COL_KIND], desc_sl[:, 4, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 15
    rud = np.zeros((3, 34), dtype=np.float32)
    rud[0, 10] = 0.010  # below 0.015 threshold
    rud[1, 10] = 0.22  # above 0.015 threshold on 3rd place -> include!
    rud[2, 10] = 0.22  # above 0.015 threshold on 4th place -> exclude!
    sl_m = coord._build_shortlist_mask(
        lg_sl,
        q_sl,
        np.full((3,), 5, dtype=np.int32),
        np.zeros((3, MAX_ACTIONS_BK), dtype=np.bool_),
        desc_arr=desc_sl,
        ron_util_delta=rud,
        is_oorasu=np.array([True, True, True], dtype=np.bool_),
        hero_rank=np.array([2, 3, 4], dtype=np.int32),
    )
    assert bool(np.all(sl_m[:, 0])) and not bool(np.any(sl_m[:, 1])), (
        "Duplicate twin slot 1 must be deduplicated across all rows"
    )
    assert not bool(sl_m[0, 3]), "rud=0.010 <= 0.015 must NOT take a Sashikomi slot"
    assert bool(sl_m[1, 3]), "Oorasu rank-3 rud=0.22 > 0.015 must take a Sashikomi slot"
    assert not bool(sl_m[2, 3]), "Oorasu 4th-place hero_rank=4 must NOT take a Sashikomi slot"
    assert np.array_equal(np.sum(sl_m, axis=-1), np.array([3, 3, 3]))

    tok_rk = np.zeros((4, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.float32)
    for r_i in range(4):
        tok_rk[r_i, TOK_HERO_SEAT_ROW, 20 + r_i] = 1.0
    assert np.array_equal(eval_search_tpu._extract_hero_rank_np(tok_rk), np.array([1, 2, 3, 4]))


def test_s0c_epistemic_floor_and_4way_safety_guard() -> None:
    """Verify RC-2 se_eff epistemic floor, 4-way safety guard, and split-half sign agreement."""
    k_w = 16
    w = jnp.full((5, k_w), 1.0 / k_w, dtype=jnp.float32)
    ones = jnp.ones((5,), dtype=jnp.float32)
    lc = np.full((5,), 3, dtype=np.int32)
    lg = np.full((5, MAX_ACTIONS_BK), -20.0, dtype=np.float32)
    desc = np.zeros((5, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc[:, :, DESC_COL_KIND] = KIND_DISCARD
    desc[:, 0, DESC_COL_PRIMARY_FACE] = 0
    desc[:, 1, DESC_COL_PRIMARY_FACE] = 5
    desc[:, 2, DESC_COL_PRIMARY_FACE] = 10

    # Row 0: tiny mu=0.015 with 0 sampling variance -> epistemic floor sigma_epi=0.015 caps z=1.0 < 2.0 -> VETO!
    lg[0, :3] = [0.2, 0.0, -5.0]
    # Row 1: low prior candidate pi(1) ~ 0.05 < 0.12 even with huge Q -> VETO!
    lg[1, :3] = [2.9, 0.0, -5.0]
    # Row 2: Ankan candidate with pi(1) ~ 0.22 (< 0.30 Ankan floor) -> VETO!
    lg[2, :3] = [1.26, 0.0, -5.0]
    desc[2, 1, DESC_COL_KIND] = KIND_ANKAN
    # Row 3: split-half sign disagreement (even worlds: +0.50, odd worlds: -0.05) -> VETO!
    lg[3, :3] = [0.2, 0.0, -5.0]
    # Row 4: clean strong override (pi(1) ~ 0.35 >= 0.08, both halves +0.45, z >> 2.5) -> ALLOW!
    lg[4, :3] = [0.6, 0.0, -5.0]

    q0 = np.zeros((5, k_w, MAX_ACTIONS_BK), dtype=np.float32)
    q0[0, :, 1] = 0.015
    q0[1, :, 1] = 0.80
    q0[2, :, 1] = 0.60
    q0[3, 0::2, 1] = 0.50
    q0[3, 1::2, 1] = -0.05
    q0[4, :, 1] = 0.45

    tgt = compute_purified_search_target(
        jnp.asarray(lg),
        jnp.asarray(lc),
        jnp.asarray(q0),
        w,
        ones,
        ones,
        eq_logits=jnp.asarray(lg),
        desc_bk=jnp.asarray(desc),
        tau_opd=0.07,
        beta_eq=0.02,
        c_q=0.45,
        welch_z0=1.50,
        sigma_epi=0.015,
        enable_safety_guard=True,
    )
    best = np.asarray(tgt.best_idx)
    ov = np.asarray(tgt.override_mask)
    assert float(tgt.z_crn[0]) < 1.5, f"Epistemic floor failed on row 0: z={float(tgt.z_crn[0])}"
    assert int(best[0]) == 0 and not bool(ov[0]), "Row 0 (z < 2.0 under sigma_epi) must veto"
    assert int(best[1]) == 0 and not bool(ov[1]), "Row 1 (pi_cand < 0.12) must veto"
    assert int(best[2]) == 0 and not bool(ov[2]), "Row 2 (Ankan pi_cand < 0.30) must veto"
    assert int(best[3]) == 0 and not bool(ov[3]), "Row 3 (split-half sign clash) must veto"
    assert int(best[4]) == 1 and bool(ov[4]), "Row 4 (clean strong override) must pass guard"


def test_s0c_k1_gt_k2_mfmc_cv_variance_reduction_and_latched_blend() -> None:
    """Verify nested CRN K1=128 > K2=32 MFMC CV reduces estimator MSE vs plain K2 average."""
    rng = np.random.default_rng(2026)
    n_trials, k1, k2 = 64, 128, 32
    true_u = np.array([0.10, 0.25, -0.05], dtype=np.float32)

    # Correlated Stage-1 PrivQ (q0) and Stage-2 rollout (u_leaf) sharing nested K2 worlds.
    z_world = rng.normal(0.0, 0.40, size=(n_trials, k1, 3)).astype(np.float32)
    q0 = np.zeros((n_trials, k1, MAX_ACTIONS_BK), dtype=np.float32)
    q0[:, :, :3] = true_u[None, None, :] + z_world
    u_leaf = np.zeros((n_trials, k2, MAX_ACTIONS_BK), dtype=np.float32)
    eps_s2 = rng.normal(0.0, 0.12, size=(n_trials, k2, 3)).astype(np.float32)
    u_leaf[:, :, :3] = true_u[None, None, :] + 0.90 * z_world[:, :k2, :] + eps_s2

    lc = jnp.full((n_trials,), 3, dtype=jnp.int32)
    lg = jnp.zeros((n_trials, MAX_ACTIONS_BK), dtype=jnp.float32)
    w1 = jnp.full((n_trials, k1), 1.0 / k1, dtype=jnp.float32)
    ones = jnp.ones((n_trials,), dtype=jnp.float32)
    sl = np.zeros((n_trials, MAX_ACTIONS_BK), dtype=np.bool_)
    sl[:, :3] = True

    tgt_mfmc = compute_purified_search_target(
        lg,
        lc,
        jnp.asarray(q0),
        w1,
        ones,
        ones,
        shortlist_mask=jnp.asarray(sl),
        u_leaf=jnp.asarray(u_leaf),
        q_1ply=jnp.asarray(q0[:, :k2, :]),
        eq_logits=lg,
        stage2_rollout_blend=1.0,
    )
    q_mfmc = np.asarray(tgt_mfmc.q_completed[:, :3])
    q_plain = np.mean(u_leaf[:, :, :3], axis=1)
    mse_mfmc = float(np.mean((q_mfmc - true_u[None, :]) ** 2))
    mse_plain = float(np.mean((q_plain - true_u[None, :]) ** 2))
    assert mse_mfmc < 0.65 * mse_plain, (
        f"Nested K1>K2 MFMC CV must cut variance strongly: mse_mfmc={mse_mfmc:.5f} vs plain={mse_plain:.5f}"
    )

    # Verify leaf_latched-aware stage2_rollout_blend: 0.50 on open leaves, 1.0 on latched leaves.
    q0_b = np.zeros((1, 4, MAX_ACTIONS_BK), dtype=np.float32)
    u_b = np.zeros((1, 4, MAX_ACTIONS_BK), dtype=np.float32)
    u_b[0, :, 0] = 1.0  # latched -> keeps 1.0
    u_b[0, :, 1] = 1.0  # open -> blended 0.50 * 0.0 + 0.50 * 1.0 = 0.50
    lat_b = np.zeros((1, 4, MAX_ACTIONS_BK), dtype=np.bool_)
    lat_b[0, :, 0] = True
    sl_b = np.zeros((1, MAX_ACTIONS_BK), dtype=np.bool_)
    sl_b[0, :2] = True
    tgt_b = compute_purified_search_target(
        jnp.zeros((1, MAX_ACTIONS_BK), dtype=jnp.float32),
        jnp.array([2], dtype=jnp.int32),
        jnp.asarray(q0_b),
        jnp.full((1, 4), 0.25, dtype=jnp.float32),
        jnp.ones((1,), dtype=jnp.float32),
        jnp.ones((1,), dtype=jnp.float32),
        shortlist_mask=jnp.asarray(sl_b),
        u_leaf=jnp.asarray(u_b),
        leaf_latched=jnp.asarray(lat_b),
        eq_logits=jnp.zeros((1, MAX_ACTIONS_BK), dtype=jnp.float32),
        stage2_rollout_blend=0.50,
    )
    assert abs(float(tgt_b.q_completed[0, 0]) - 1.0) < 1.0e-5
    assert abs(float(tgt_b.q_completed[0, 1]) - 0.5) < 1.0e-5

    # Verify stratified K1->K2 defensive nesting keeps exact defensive ratio in prefix 0..K2-1.
    perm = eval_search_tpu._stratified_k1_to_k2_perm(128, 32, 20)
    assert perm is not None and perm.shape == (128,) and np.unique(perm).size == 128
    n_def_prefix = int(np.sum(perm[:32] >= 108))
    assert n_def_prefix == 5, f"Expected 5/32 defensive worlds matching 20/128, got {n_def_prefix}"


def test_s0c_ura_certified_certbottom_and_lw3_keiten_routing() -> None:
    """Verify RC-7 unified CertBottom preserves Riichi Ron and liveWall<=3 Keiten routing."""
    # Row 0: Tsumo with col 114=1 -> SUPPRESSED in both search_opd_tpu & eval_search_tpu.
    # Row 1: Riichi Ron with col 116=1, hero_riichi=1 -> MUST NOT BE SUPPRESSED (ura escape!).
    # Row 2: Non-Riichi Ron with col 116=1, hero_riichi=0, haitei=0 -> SUPPRESSED (0 ura!).
    # Row 3: Non-Riichi Houtei Ron with col 116=1, haitei=1 -> NOT suppressed (live_wall==0).
    logits, lc, desc, tok = _base_turn_batch(4)
    lc[:] = 2
    desc[0, 0, DESC_COL_KIND], desc[0, 1, DESC_COL_KIND] = KIND_TSUMO, KIND_DISCARD
    tok[0, TOK_MATCH_ROW, TOK_MATCH_COL_CERT_BOTTOM] = 1.0

    desc[1, 0, DESC_COL_KIND], desc[1, 1, DESC_COL_KIND] = KIND_RON, KIND_PASS
    tok[1, TOK_MATCH_ROW, TOK_MATCH_COL_STILL_4TH_ENDS] = 1.0
    tok[1, TOK_HERO_SEAT_ROW, TOK_SEAT_COL_RIICHI] = 1.0

    desc[2, 0, DESC_COL_KIND], desc[2, 1, DESC_COL_KIND] = KIND_RON, KIND_PASS
    tok[2, TOK_MATCH_ROW, TOK_MATCH_COL_STILL_4TH_ENDS] = 1.0

    desc[3, 0, DESC_COL_KIND], desc[3, 1, DESC_COL_KIND] = KIND_RON, KIND_PASS
    tok[3, TOK_MATCH_ROW, TOK_MATCH_COL_STILL_4TH_ENDS] = 1.0
    tok[3, TOK_MATCH_ROW, TOK_MATCH_COL_IS_HAITEI] = 1.0

    flags_j = extract_public_turn_flags(jnp.asarray(desc), jnp.asarray(lc), jnp.asarray(tok))
    _, cb_np, _, _, _, _ = eval_search_tpu._stage0_flags_and_hard_mask_np(
        logits, lc, desc, tok, margin_thr=1.40
    )
    cb_j = np.asarray(flags_j.cert_bottom_mask)
    assert np.array_equal(cb_j, cb_np), "search_opd_tpu and eval_search_tpu CertBottom diverged!"
    assert bool(cb_np[0, 0]), "Row 0 ura-certified Tsumo must be suppressed"
    assert not bool(cb_np[1, 0]), "Row 1 Riichi Ron must NOT be suppressed on pre-ura col 116!"
    assert bool(cb_np[2, 0]), "Row 2 non-Riichi non-Haitei Ron must be suppressed"
    assert not bool(cb_np[3, 0]), "Row 3 Houtei Ron (live_wall==0) must not be blindly suppressed"

    # Verify Pluribus multi-style world assignment (50% blueprint + 25% style1 + 25% style2).
    smap2 = eval_search_tpu._build_world_style_map(32, 2)
    assert int(np.sum(smap2 == 0)) == 16
    assert int(np.sum(smap2 == 1)) == 8
    assert int(np.sum(smap2 == 2)) == 8

    # Verify liveWall == 0 analytical routing bypasses BOTH Stage-1 PrivQ and Stage-2 rollout!
    class _Lw3MockPool:
        def __init__(self) -> None:
            self.lw3_calls = 0
            self.rollout_calls = 0
            self.sample_k_seen: list[int] = []

        def sample_worlds(
            self, game_indices: np.ndarray, k_worlds: int, **_: Any
        ) -> dict[str, np.ndarray]:
            gn = int(game_indices.shape[0])
            self.sample_k_seen.append(int(k_worlds))
            return {
                "priv_extra": np.zeros((gn, k_worlds, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.float32),
                "world_valid": np.ones((gn, k_worlds), dtype=np.uint8),
                "log_lik_delta": np.zeros((gn, k_worlds), dtype=np.float32),
            }

        def eval_live_wall_le3(
            self, game_indices: np.ndarray, k_worlds: int
        ) -> dict[str, np.ndarray]:
            self.lw3_calls += 1
            gn = int(game_indices.shape[0])
            u = np.zeros((gn, k_worlds, MAX_ACTIONS_BK), dtype=np.float32)
            u[:, :, 1] = 0.50  # Keiten tenpai discard slot 1 strongly beats noten slot 0
            return {"is_active": np.ones((gn,), dtype=np.uint8), "action_util": u}

        def rollout_shortlist(
            self,
            game_indices: np.ndarray,
            shortlist_mask: np.ndarray,
            k_worlds: int,
            _: int,
            **__: Any,
        ) -> dict[str, np.ndarray]:
            del shortlist_mask
            self.rollout_calls += 1
            return {"u_leaf": np.zeros((int(game_indices.shape[0]), k_worlds, 32), np.float32)}

    cfg_lw3 = eval_search_tpu.SearchEvalConfig(
        search_mode="design_c_2stage",
        cand_ckpt="__syn__",
        privq_ckpt="__syn__",
        k1_worlds=8,
        k_worlds=4,
        wave_size=8,
        allow_self_eq=True,
    )
    pool_lw3 = _Lw3MockPool()
    s1_privq_calls = [0]

    def _counting_stage1_privq(_p: Any, tok_g: jax.Array, *_: Any) -> jax.Array:
        s1_privq_calls[0] += 1
        return jnp.zeros((tok_g.shape[0], 8, MAX_ACTIONS_BK), dtype=jnp.float32)

    coord_lw3 = eval_search_tpu.DesignCSearchCoordinator(
        cfg_lw3,
        actor_forward_fn=lambda tok_in, *_: {
            "action_logits": np.tile(
                np.array([[0.3, 0.1] + [-10.0] * 30], dtype=np.float32), (tok_in.shape[0], 1)
            )
        },
        stage1_privq_fn=_counting_stage1_privq,
        privq_params={},
        search_pool=pool_lw3,
    )
    tok_lw3 = np.zeros((1, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.float32)
    tok_lw3[0, TOK_MATCH_ROW, TOK_MATCH_COL_LIVE_WALL_LT4] = 1.0
    desc_lw3 = np.zeros((1, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc_lw3[0, 0, DESC_COL_KIND], desc_lw3[0, 0, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 0
    desc_lw3[0, 1, DESC_COL_KIND], desc_lw3[0, 1, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 5
    acts_lw3 = coord_lw3.select_actions(
        tok_lw3,
        np.zeros((1, MAX_EVENTS), dtype=np.uint32),
        np.zeros((1,), dtype=np.int32),
        desc_lw3,
        np.array([2], dtype=np.int32),
    )
    assert s1_privq_calls[0] == 0, (
        f"lw == 0 analytical roots must bypass Stage-1 PrivQ, got {s1_privq_calls[0]} call(s)"
    )
    assert pool_lw3.sample_k_seen == [4], (
        f"Expected K2=4 direct sampling, got {pool_lw3.sample_k_seen}"
    )
    assert pool_lw3.lw3_calls == 1 and pool_lw3.rollout_calls == 0
    assert int(acts_lw3[0]) == 1, f"Expected Keiten override to slot 1, got {int(acts_lw3[0])}"
    assert coord_lw3.telemetry.live_wall_le3_turns == 1


def test_r3b_twin_logaddexp_mass_conservation_and_prior_pinning() -> None:
    """Verify exact twin logaddexp mass conservation (R3 1v3_q2_s1 t=128) & Q==0 prior pinning."""
    # 1. Exact mass conservation: discard X=0.361, tsumogiri X=0.350, other=0.289 -> 0.711 / 0.289.
    p_d, p_t, p_o = 0.361, 0.350, 0.289
    lg = np.full((1, MAX_ACTIONS_BK), -30.0, dtype=np.float32)
    lg[0, 0], lg[0, 1], lg[0, 2] = math.log(p_d), math.log(p_t), math.log(p_o)
    desc = np.zeros((1, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc[0, 0, DESC_COL_KIND], desc[0, 0, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 7
    desc[0, 1, DESC_COL_KIND], desc[0, 1, DESC_COL_PRIMARY_FACE] = KIND_TSUMOGIRI, 7
    desc[0, 2, DESC_COL_KIND], desc[0, 2, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 19
    lc = np.array([3], dtype=np.int32)
    act_ok = jnp.asarray(np.arange(MAX_ACTIONS_BK)[None, :] < lc[:, None])

    is_twin_ij, is_dup_twin = _pairwise_discard_twins(jnp.asarray(desc), act_ok, jnp.asarray(lg))
    act_canon = act_ok & (~is_dup_twin)
    lg_merged = _merge_twin_logits(jnp.asarray(lg), is_twin_ij, act_canon, is_dup_twin)
    _, pi_canon = _masked_log_softmax_probs(lg_merged, act_canon)
    pi_c = np.asarray(pi_canon[0])
    assert abs(float(pi_c[0]) - 0.711) < 1.0e-5, f"Expected pi_canon[X]=0.711, got {pi_c[0]:.6f}"
    assert float(pi_c[1]) == 0.0, f"Duplicate twin slot must be masked, got {pi_c[1]:.6f}"
    assert abs(float(pi_c[2]) - 0.289) < 1.0e-5, f"Expected non-twin=0.289, got {pi_c[2]:.6f}"

    # 2. Twin mass conservation preserves guard_min_pi (prevents 1.54x non-twin inflation bypass).
    lg_g = np.full((1, MAX_ACTIONS_BK), -30.0, dtype=np.float32)
    lg_g[0, 0], lg_g[0, 1], lg_g[0, 2], lg_g[0, 3] = (
        math.log(0.45),
        math.log(0.44),
        math.log(0.06),
        math.log(0.05),
    )
    desc_g = np.zeros((1, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc_g[0, 0, DESC_COL_KIND], desc_g[0, 0, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 7
    desc_g[0, 1, DESC_COL_KIND], desc_g[0, 1, DESC_COL_PRIMARY_FACE] = KIND_TSUMOGIRI, 7
    desc_g[0, 2, DESC_COL_KIND], desc_g[0, 2, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 19
    desc_g[0, 3, DESC_COL_KIND], desc_g[0, 3, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 25
    k_w = 16
    q_g = np.zeros((1, k_w, MAX_ACTIONS_BK), dtype=np.float32)
    q_g[0, :, 2] = 0.60  # huge Q on 6% non-twin (< guard_min_pi=0.08) -> must still be vetoed!
    w = jnp.full((1, k_w), 1.0 / k_w, dtype=jnp.float32)
    ones = jnp.ones((1,), dtype=jnp.float32)
    tgt_g = compute_purified_search_target(
        jnp.asarray(lg_g),
        jnp.array([4], dtype=jnp.int32),
        jnp.asarray(q_g),
        w,
        ones,
        ones,
        eq_logits=jnp.asarray(lg_g),
        desc_bk=jnp.asarray(desc_g),
        tau_opd=0.035,
        beta_eq=0.01,
        c_q=0.90,
        welch_z0=0.85,
        sigma_epi=0.006,
        enable_safety_guard=True,
        guard_min_pi=0.08,
    )
    assert int(tgt_g.best_idx[0]) == 0 and not bool(tgt_g.override_mask[0]), (
        "6% non-twin must stay vetoed by guard_min_pi=0.08 instead of inflating above 0.08"
    )

    # 3. Q == 0 and c_q == 0 pin prior_best to exact 0-ply argmax even when twin sum exceeds top-1!
    p_x0, p_x1, p_y = 0.28, 0.27, 0.45  # true 0-ply argmax is slot 2 (0.45), twin sum is 0.55!
    lg_pin = np.full((1, MAX_ACTIONS_BK), -30.0, dtype=np.float32)
    lg_pin[0, 0], lg_pin[0, 1], lg_pin[0, 2] = math.log(p_x0), math.log(p_x1), math.log(p_y)
    tgt_q0 = compute_purified_search_target(
        jnp.asarray(lg_pin),
        jnp.asarray(lc),
        jnp.zeros((1, k_w, MAX_ACTIONS_BK), dtype=jnp.float32),
        w,
        ones,
        ones,
        eq_logits=jnp.asarray(lg_pin),
        desc_bk=jnp.asarray(desc),
        tau_opd=0.035,
        beta_eq=0.01,
        c_q=0.90,
        welch_z0=0.0,
        enable_safety_guard=False,
    )
    assert int(tgt_q0.best_idx[0]) == 2, (
        f"Q == 0 must pin exact 0-ply argmax (slot 2), got {int(tgt_q0.best_idx[0])}"
    )
    assert not bool(tgt_q0.override_mask[0])
    assert np.allclose(np.asarray(tgt_q0.sigma_star[0, :3]), [p_x0, p_x1, p_y], atol=1.0e-5)

    q_nonzero = np.zeros((1, k_w, MAX_ACTIONS_BK), dtype=np.float32)
    q_nonzero[0, :, 0] = 0.50
    tgt_cq0 = compute_purified_search_target(
        jnp.asarray(lg_pin),
        jnp.asarray(lc),
        jnp.asarray(q_nonzero),
        w,
        ones,
        ones,
        eq_logits=jnp.asarray(lg_pin),
        desc_bk=jnp.asarray(desc),
        tau_opd=0.035,
        beta_eq=0.01,
        c_q=0.0,
        welch_z0=0.0,
        enable_safety_guard=False,
    )
    assert int(tgt_cq0.best_idx[0]) == 2 and not bool(tgt_cq0.override_mask[0])
    assert np.allclose(np.asarray(tgt_cq0.sigma_star[0, :3]), [p_x0, p_x1, p_y], atol=1.0e-5)

    # Shortlist m=1 must also pin true 0-ply argmax (slot 2), never flip to merged twin slot 0.
    cfg_m1 = eval_search_tpu.SearchEvalConfig(
        search_mode="design_c_2stage",
        cand_ckpt="__syn__",
        privq_ckpt="__syn__",
        shortlist_m=1,
        k1_worlds=8,
        k_worlds=4,
        wave_size=16,
        allow_self_eq=True,
    )
    coord_m1 = eval_search_tpu.DesignCSearchCoordinator(
        cfg_m1, actor_forward_fn=lambda *_: {"action_logits": np.zeros((1, 32), np.float32)}
    )
    sl_m1 = coord_m1._build_shortlist_mask(
        lg_pin,
        np.zeros((1, MAX_ACTIONS_BK), dtype=np.float32),
        lc,
        np.zeros((1, MAX_ACTIONS_BK), dtype=np.bool_),
        desc_arr=desc,
    )
    assert bool(sl_m1[0, 2]) and int(np.sum(sl_m1[0])) == 1


def test_r3b_replay_logger_11_search_fields_and_dir_split() -> None:
    """Verify ReplayLogger preserves all 11 search_meta fields & splits 1v3/3v1 budget evenly."""
    from hydra3_tpu.ext.replay_logger import ReplayLogger

    class _MockExtPool:
        batch_per_cohort = 6

        def debug_cohort_summary(self, _cohort: int) -> dict[str, np.ndarray]:
            return {
                "lane_quad": np.array([0, 1, 2, 0, 1, 2], dtype=np.int32),
                "lane_dir": np.array([0, 0, 0, 1, 1, 1], dtype=np.int32),
                "lane_seat": np.array([0, 0, 0, 1, 1, 1], dtype=np.int32),
                "hero_nn_lanes": np.arange(6, dtype=np.int32),
            }

    tok = np.zeros((6, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.float32)
    tok[:, TOK_HERO_SEAT_ROW, 20] = 1.0  # 1st place
    tok[:, TOK_MATCH_ROW, 0] = 1.0  # East
    tok[:, TOK_MATCH_ROW, 3] = 1.0  # E1
    desc = np.zeros((6, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc[:, 0, DESC_COL_KIND], desc[:, 0, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 0
    desc[:, 1, DESC_COL_KIND], desc[:, 1, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 9
    lc = np.full((6,), 2, dtype=np.int32)
    prep = {
        "cohort_done": False,
        "n_hero": 6,
        "hero_tok_pad128_u16": tok,
        "hero_desc_bk": desc,
        "hero_legal_counts": lc,
    }
    logits = np.full((6, MAX_ACTIONS_BK), -10.0, dtype=np.float32)
    logits[:, 0], logits[:, 1] = 1.0, 0.5
    chosen = np.array([1, 0, 0, 1, 0, 0], dtype=np.int32)
    search_meta: dict[str, np.ndarray] = {
        "logits": logits,
        "base_action": np.zeros((6,), dtype=np.int32),
        "search_action": chosen,
        "hard_turn": np.array([True, False, False, True, False, False], dtype=np.bool_),
        "stage2_used": np.array([True, False, False, True, False, False], dtype=np.bool_),
        "q_s1_base": np.array([0.12345, 0.0, 0.0, -0.25, 0.0, 0.0], dtype=np.float32),
        "q_s1_cand": np.array([0.23456, 0.0, 0.0, 0.31, 0.0, 0.0], dtype=np.float32),
        "q_s2_base": np.array([0.11111, 0.0, 0.0, -0.15, 0.0, 0.0], dtype=np.float32),
        "q_s2_cand": np.array([0.34567, 0.0, 0.0, 0.42, 0.0, 0.0], dtype=np.float32),
        "z_crn": np.array([2.71828, 0.0, 0.0, np.nan, 0.0, 0.0], dtype=np.float32),
        "gamma": np.array([0.87654, 0.0, 0.0, 0.91, 0.0, 0.0], dtype=np.float32),
        "latched_frac": np.array([0.625, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        "di_base": np.array([0.0412, 0.0, 0.0, 0.012, 0.0, 0.0], dtype=np.float32),
        "di_cand": np.array([0.0189, 0.0, 0.0, 0.005, 0.0, 0.0], dtype=np.float32),
        "is_lw": np.array([False, False, False, True, False, False], dtype=np.bool_),
        "is_sashikomi": np.array([True, False, False, False, False, False], dtype=np.bool_),
    }

    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "replays.jsonl"
        logger = ReplayLogger(out_p, max_games=4, opp_type="mortal0308", expected_1v3_games=1024)
        logger.on_cohort_prepared(0, _MockExtPool(), prep)
        logger.on_hero_actions(0, prep, chosen, search_meta=search_meta)
        logger.finalize()

        def _reject_nan(tok_s: str) -> Any:
            raise ValueError(f"Invalid non-finite JSON token: {tok_s}")

        rows = [
            json.loads(line, parse_constant=_reject_nan)
            for line in out_p.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    assert len(rows) == 4, f"Expected 4 games written, got {len(rows)}"
    dir_counts = {"1v3": 0, "3v1": 0}
    by_id = {}
    for row in rows:
        dir_counts[row["dir"]] += 1
        by_id[row["game_id"]] = row
    assert dir_counts == {"1v3": 2, "3v1": 2}, f"Expected 2/2 1v3/3v1 split, got {dir_counts}"

    # Slot 0 (1v3_q0_s0): finite override -> ALL 11 new fields present as plain float/bool!
    s0 = by_id["1v3_q0_s0"]["turns"][0]["search"]
    expected_11: dict[str, tuple[type, Any]] = {
        "q_s1_base": (float, 0.1235),
        "q_s1_cand": (float, 0.2346),
        "q_s2_base": (float, 0.1111),
        "q_s2_cand": (float, 0.3457),
        "z_crn": (float, 2.7183),
        "gamma": (float, 0.8765),
        "latched_frac": (float, 0.625),
        "di_base": (float, 0.0412),
        "di_cand": (float, 0.0189),
        "is_lw": (bool, False),
        "is_sashikomi": (bool, True),
    }
    for k_name, (exp_t, exp_v) in expected_11.items():
        assert k_name in s0, f"Missing search_meta field {k_name!r} in replay turn"
        assert type(s0[k_name]) is exp_t, f"Expected {exp_t} for {k_name}, got {type(s0[k_name])}"
        assert s0[k_name] == exp_v, f"{k_name}: got {s0[k_name]!r}, expected {exp_v!r}"

    # Slot 1 (1v3_q1_s0): non-override -> no "search" block.
    assert "search" not in by_id["1v3_q1_s0"]["turns"][0]

    # Slot 3 (3v1_q0_s1): NaN z_crn skipped cleanly while other 10 fields preserved.
    s3 = by_id["3v1_q0_s1"]["turns"][0]["search"]
    assert "z_crn" not in s3, "NaN float must be omitted for valid JSON"
    assert s3["is_lw"] is True and s3["is_sashikomi"] is False
    assert s3["q_s2_cand"] == 0.42 and s3["latched_frac"] == 1.0


def test_r3b_speed_defaults_and_e1_e3_safe_skip() -> None:
    """Verify Wave-5/Round-3B speed CLI defaults and E1-E3 safe early Stage-2 skip encoding."""
    dflt = eval_search_tpu.SearchEvalConfig()
    assert dflt.cohort_batch == 1024
    assert dflt.k1_worlds == 32 and dflt.k_worlds == 32
    assert dflt.rollout_depth == 8 and dflt.oorasu_rollout_depth == 12
    assert dflt.lw_exact_max == 0
    assert dflt.dynamic_shortlist_m is True
    assert dflt.use_split_half_guard is True
    assert abs(dflt.margin_thr - 1.15) < 1.0e-7
    assert abs(dflt.margin_delta - 0.013) < 1.0e-7
    assert abs(dflt.dedup_margin_gate - 0.65) < 1.0e-7
    assert abs(dflt.s1_disagree_z_min - 0.45) < 1.0e-7
    assert eval_search_tpu._resolve_s2_buckets(2048) == (64, 128, 256, 512, 768, 1024, 1536, 2048)

    # Rows 0..2: E1/E2/E3 safe pure discard (lw=30 > 20, wide margin 1.5 > 0.65) -> True!
    # Row 3: E4 (col 6) -> False!
    # Row 4: S1 (col 1 + col 3 + col 108) -> False!
    # Row 5: E3 with lw=20 (not > 20) -> False!
    lg, lc, desc, tok = _base_turn_batch(6)
    lg[:, 0], lg[:, 1] = 1.5, 0.0
    for r_i in range(6):
        desc[r_i, :, DESC_COL_PRIMARY_FACE] = np.arange(MAX_ACTIONS_BK, dtype=np.int8) % 34
    tok[0, TOK_MATCH_ROW, 0], tok[0, TOK_MATCH_ROW, 3] = 1.0, 1.0  # E1
    tok[1, TOK_MATCH_ROW, 0], tok[1, TOK_MATCH_ROW, 4] = 1.0, 1.0  # E2
    tok[2, TOK_MATCH_ROW, 0], tok[2, TOK_MATCH_ROW, 5] = 1.0, 1.0  # E3
    tok[3, TOK_MATCH_ROW, 0], tok[3, TOK_MATCH_ROW, 6] = 1.0, 1.0  # E4
    tok[4, TOK_MATCH_ROW, 1], tok[4, TOK_MATCH_ROW, 3] = 1.0, 1.0  # S1
    tok[4, TOK_MATCH_ROW, 108] = 1.0
    tok[5, TOK_MATCH_ROW, 0], tok[5, TOK_MATCH_ROW, 5] = 1.0, 1.0  # E3 (lw=20)
    valid = np.arange(MAX_ACTIONS_BK, dtype=np.int32)[None, :] < lc[:, None]
    f_arr = np.zeros((6,), dtype=np.bool_)
    lw_arr = np.array([30, 30, 30, 30, 30, 20], dtype=np.int32)
    skip = eval_search_tpu._compute_safe_early_s2_skip_mask_np(
        lg, lc, desc, tok, valid, f_arr, f_arr, lw_arr
    )
    expected = np.array([True, True, True, False, False, False], dtype=np.bool_)
    assert np.array_equal(skip, expected), f"E1-E3 skip got={skip} expected={expected}"


def test_w5a_dynamic_shortlist_and_grouped_rollout() -> None:
    """Verify S2 dynamic shortlist m in {2, 3} and zero-dead-lane grouped rollout_shortlist."""
    cfg_dyn = eval_search_tpu.SearchEvalConfig(
        search_mode="design_c_2stage",
        cand_ckpt="__syn__",
        privq_ckpt="__syn__",
        shortlist_m=4,
        dynamic_shortlist_m=True,
        guard_min_pi=0.08,
        k1_worlds=8,
        k_worlds=4,
        wave_size=16,
        allow_self_eq=True,
    )
    coord = eval_search_tpu.DesignCSearchCoordinator(
        cfg_dyn, actor_forward_fn=lambda *_: {"action_logits": np.zeros((1, 32), np.float32)}
    )
    # Row 0: lc==2 -> m=2 (no dead 3rd/4th slots).
    # Row 1: lc==4, p3=0.05 < 0.08, no def/sash -> m=2.
    # Row 2: lc==4, p3=0.14 >= 0.08, no def/sash -> m=3 (capped at 3, not 4).
    # Row 3: lc==4, p3=0.05 < 0.08, Oorasu Sashikomi fires on slot 3 -> m=3 with slot 3.
    # Row 4: lc==4, p3=0.05 < 0.08, def anchor fires on slot 3 (di=0.0 vs max=0.12) -> m=3.
    lg = np.full((5, MAX_ACTIONS_BK), -30.0, dtype=np.float32)
    lg[0, :2] = [math.log(0.60), math.log(0.40)]
    for r_i in (1, 3, 4):
        lg[r_i, :4] = [math.log(0.70), math.log(0.22), math.log(0.05), math.log(0.03)]
    lg[2, :4] = [math.log(0.50), math.log(0.30), math.log(0.14), math.log(0.06)]
    lc = np.array([2, 4, 4, 4, 4], dtype=np.int32)
    desc = np.zeros((5, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc[:, :, DESC_COL_KIND] = KIND_DISCARD
    for s_i in range(4):
        desc[:, s_i, DESC_COL_PRIMARY_FACE] = s_i * 5
    q0 = np.zeros((5, MAX_ACTIONS_BK), dtype=np.float32)
    cb = np.zeros((5, MAX_ACTIONS_BK), dtype=np.bool_)
    rud = np.zeros((5, 34), dtype=np.float32)
    rud[3, 15] = 0.20  # slot 3 face=15
    di = np.zeros((5, 34), dtype=np.float32)
    di[4, 0], di[4, 5], di[4, 10], di[4, 15] = 0.12, 0.08, 0.05, 0.00
    sl = coord._build_shortlist_mask(
        lg,
        q0,
        lc,
        cb,
        desc_arr=desc,
        deal_in_prob=di,
        ron_util_delta=rud,
        is_oorasu=np.array([False, False, False, True, False], dtype=np.bool_),
        hero_rank=np.array([1, 1, 1, 2, 1], dtype=np.int32),
    )
    assert np.array_equal(np.sum(sl, axis=-1), np.array([2, 2, 3, 3, 3])), (
        f"Unexpected dynamic shortlist counts: {np.sum(sl, axis=-1)}"
    )
    assert bool(sl[3, 3]) and int(coord._last_sashikomi_slot[3]) == 3
    assert bool(sl[4, 3]) and not bool(sl[1, 2]) and bool(sl[2, 2])

    # Fixed --no-dynamic-shortlist-m with shortlist_m=4 still emits 4 slots on lc==4,
    # and --shortlist-m 2 stays 2.
    cfg_fix4 = eval_search_tpu.SearchEvalConfig(
        search_mode="design_c_2stage",
        cand_ckpt="__syn__",
        privq_ckpt="__syn__",
        shortlist_m=4,
        dynamic_shortlist_m=False,
        k1_worlds=8,
        k_worlds=4,
        wave_size=16,
        allow_self_eq=True,
    )
    coord_fix4 = eval_search_tpu.DesignCSearchCoordinator(
        cfg_fix4, actor_forward_fn=lambda *_: {"action_logits": np.zeros((1, 32), np.float32)}
    )
    sl_fix4 = coord_fix4._build_shortlist_mask(lg, q0, lc, cb, desc_arr=desc)
    assert np.array_equal(np.sum(sl_fix4, axis=-1), np.array([2, 4, 4, 4, 4]))

    cfg_m2 = eval_search_tpu.SearchEvalConfig(
        search_mode="design_c_2stage",
        cand_ckpt="__syn__",
        privq_ckpt="__syn__",
        shortlist_m=2,
        k1_worlds=8,
        k_worlds=4,
        wave_size=16,
        allow_self_eq=True,
    )
    coord_m2 = eval_search_tpu.DesignCSearchCoordinator(
        cfg_m2, actor_forward_fn=lambda *_: {"action_logits": np.zeros((1, 32), np.float32)}
    )
    sl_m2 = coord_m2._build_shortlist_mask(lg, q0, lc, cb, desc_arr=desc)
    assert np.array_equal(np.sum(sl_m2, axis=-1), np.array([2, 2, 2, 2, 2]))

    # Grouped rollout_shortlist: verify zero -1 dead lanes and exact root-order reassembly across
    # G==0, all-m==2, all-m==3, and interleaved mixed m==2 / m==3 roots.
    class _FakeSp:
        def __init__(self, cap: int) -> None:
            self.batch_size = cap
            self.seen_cands: list[np.ndarray] = []
            self._views: list[dict[str, np.ndarray]] = [self._alloc(cap), self._alloc(cap)]
            self._n_lanes = [0, 0]

        @staticmethod
        def _alloc(cap: int) -> dict[str, np.ndarray]:
            return {
                "tok_pub_u16": np.zeros((cap, 39, 128), dtype=np.uint16),
                "priv_extra_u16": np.zeros((cap, 39, 16), dtype=np.uint16),
                "events_u32": np.zeros((cap, 72), dtype=np.uint32),
                "event_lens": np.zeros((cap,), dtype=np.int32),
                "desc_bk": np.zeros((cap, 32, 16), dtype=np.int8),
                "legal_counts": np.ones((cap,), dtype=np.int32),
                "root_seat": np.zeros((cap,), dtype=np.int32),
                "actor_seat": np.zeros((cap,), dtype=np.int32),
                "active": np.zeros((cap,), dtype=np.uint8),
                "latched": np.zeros((cap,), dtype=np.uint8),
                "leaf_util": np.zeros((cap,), dtype=np.float32),
            }

        def load_stage2_wave(
            self,
            slot_id: int,
            sb_list: list[bytes],
            w_sub: np.ndarray,
            cands: np.ndarray,
            **_: Any,
        ) -> int:
            del sb_list
            self.seen_cands.append(np.array(cands, dtype=np.int32, copy=True))
            gs, m_loc = int(cands.shape[0]), int(cands.shape[1])
            k_w = int(w_sub.shape[1])
            n_lanes = gs * m_loc * k_w
            self._n_lanes[slot_id] = n_lanes
            sv = self._views[slot_id]
            sv["active"][:] = 0
            sv["latched"][:] = 0
            sv["leaf_util"][:] = 0.0
            for li in range(gs):
                for si in range(m_loc):
                    cid = int(cands[li, si])
                    for kw in range(k_w):
                        lane = (li * m_loc + si) * k_w + kw
                        sv["leaf_util"][lane] = float(cid) + 0.01 * float(kw)
                        if (kw & 1) == 0:
                            sv["latched"][lane] = 1
                        else:
                            sv["active"][lane] = 1
            return int(np.sum(sv["active"][:n_lanes]))

        def step_wave(self, slot_id: int, acts: np.ndarray, **_: Any) -> int:
            del acts
            sv = self._views[slot_id]
            n_l = self._n_lanes[slot_id]
            sv["latched"][:n_l] = 1
            sv["active"][:n_l] = 0
            return 0

        def get_slot_views(self, slot_id: int) -> dict[str, np.ndarray]:
            return self._views[slot_id]

        def encode_open_leaves_priv(self, slot_id: int) -> None:
            del slot_id

    sp_fake = _FakeSp(cap=32)
    adapter = eval_search_tpu.NativeBeliefSearchAdapter(
        mext=None,
        eval_pool=None,
        search_pool_cpp=sp_fake,
        stage2_actor_fn=lambda _p, tok, *_: jnp.zeros((tok.shape[0],), dtype=jnp.int32),
        stage2_boot_fn=lambda _p, tok, *_: jnp.zeros((tok.shape[0],), dtype=jnp.float32),
        actor_params={},
        privq_boot_params={},
        payoff=np.array([1.0, 0.5, -0.5, -1.0], dtype=np.float32),
        sharding=None,
        s2_cap=32,
        s2_buckets=(16, 32),
    )
    k_test = 4
    n_roots = 5
    for g_i in range(n_roots):
        aids = np.arange(32, dtype=np.int32) + 100 * (g_i + 1)
        adapter._last_worlds[g_i] = (
            b"sb",
            np.zeros((k_test, 4, 37), dtype=np.uint8),
            np.ones((k_test,), dtype=np.uint8),
            aids,
        )

    # Edge case 1: G == 0
    r_empty = adapter.rollout_shortlist(
        np.zeros((0,), dtype=np.int32), np.zeros((0, 32), dtype=np.bool_), k_test, 2
    )
    assert r_empty["u_leaf"].shape == (0, k_test, 32) and len(sp_fake.seen_cands) == 0

    # Edge case 2: Mixed interleaved m = [2, 3, 2, 3, 2]
    sl_mix = np.zeros((n_roots, 32), dtype=np.bool_)
    picks_expected = [[0, 2], [0, 1, 4], [1, 3], [0, 2, 5], [0, 6]]
    for g_i, pks in enumerate(picks_expected):
        sl_mix[g_i, pks] = True
    r_mix = adapter.rollout_shortlist(np.arange(n_roots, dtype=np.int32), sl_mix, k_test, 2)
    widths = sorted({int(c.shape[1]) for c in sp_fake.seen_cands})
    assert widths == [2, 3], f"Expected separate m=2 and m=3 waves, got widths={widths}"
    assert all(bool(np.all(c >= 0)) for c in sp_fake.seen_cands), (
        f"Found dead -1 padding lanes in grouped rollout_shortlist: {sp_fake.seen_cands}"
    )
    u_mix = r_mix["u_leaf"]
    lat_mix = r_mix["leaf_latched"]
    assert u_mix.shape == (n_roots, k_test, 32) and lat_mix.shape == (n_roots, k_test, 32)
    for g_i, pks in enumerate(picks_expected):
        for a_i in range(32):
            if a_i in pks:
                expected_u = np.array(
                    [float(100 * (g_i + 1) + a_i) + 0.01 * kw for kw in range(k_test)],
                    dtype=np.float32,
                )
                assert np.allclose(u_mix[g_i, :, a_i], expected_u, atol=1.0e-5)
                assert bool(np.all(lat_mix[g_i, :, a_i]))
            else:
                assert np.allclose(u_mix[g_i, :, a_i], 0.0)
                assert not bool(np.any(lat_mix[g_i, :, a_i]))

    # Edge case 3 & 4: All-m==2 and All-m==3 batches
    sp_fake.seen_cands.clear()
    sl_all2 = np.zeros((3, 32), dtype=np.bool_)
    sl_all2[:, [0, 1]] = True
    adapter.rollout_shortlist(np.arange(3, dtype=np.int32), sl_all2, k_test, 2)
    assert [int(c.shape[1]) for c in sp_fake.seen_cands] == [2] * len(sp_fake.seen_cands)
    assert all(bool(np.all(c >= 0)) for c in sp_fake.seen_cands)

    sp_fake.seen_cands.clear()
    sl_all3 = np.zeros((3, 32), dtype=np.bool_)
    sl_all3[:, [0, 1, 2]] = True
    adapter.rollout_shortlist(np.arange(3, dtype=np.int32), sl_all3, k_test, 2)
    assert [int(c.shape[1]) for c in sp_fake.seen_cands] == [3] * len(sp_fake.seen_cands)
    assert all(bool(np.all(c >= 0)) for c in sp_fake.seen_cands)


def test_w5a_stage0_high_conf_cap_and_cert_bottom_unconditional() -> None:
    """Verify S3 p1 >= 0.96 cap on Oorasu/Riichi while CertBottom fires unconditionally at 0.99."""
    logits, lc, desc, tok = _base_turn_batch(7)
    for r_i in range(7):
        desc[r_i, :, DESC_COL_PRIMARY_FACE] = np.arange(MAX_ACTIONS_BK, dtype=np.int8) % 34

    # Row 0: Oorasu, p1 ~ 0.988 >= 0.96 -> False
    logits[0, 0] = 5.5
    tok[0, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU] = 1.0
    # Row 1: Oorasu, p1 ~ 0.870 < 0.96 -> True
    logits[1, 0] = 3.0
    tok[1, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU] = 1.0
    # Row 2: Riichi node, p1 ~ 0.988 >= 0.96 -> False
    logits[2, 0] = 5.5
    desc[2, 1, DESC_COL_KIND] = KIND_RIICHI_DISCARD
    desc[2, 1, DESC_COL_DECLARE_RIICHI] = 1
    # Row 3: Riichi node, p1 ~ 0.870 < 0.96 -> True
    logits[3, 0] = 3.0
    desc[3, 1, DESC_COL_KIND] = KIND_RIICHI_DISCARD
    desc[3, 1, DESC_COL_DECLARE_RIICHI] = 1
    # Row 4: Oorasu CertBottom Tsumo at p1 ~ 0.993 >= 0.96 -> True (unconditional!)
    logits[4, 0] = 6.0
    desc[4, 0, DESC_COL_KIND] = KIND_TSUMO
    tok[4, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU] = 1.0
    tok[4, TOK_MATCH_ROW, TOK_MATCH_COL_CERT_BOTTOM] = 1.0
    # Row 5: Oorasu non-Riichi non-Haitei CertBottom Ron at p1 ~ 0.993 >= 0.96 -> True!
    logits[5, 0] = 6.0
    desc[5, 0, DESC_COL_KIND] = KIND_RON
    tok[5, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU] = 1.0
    tok[5, TOK_MATCH_ROW, TOK_MATCH_COL_STILL_4TH_ENDS] = 1.0
    # Row 6: Oorasu twin-merged p1_eff = 0.50 + 0.48 = 0.98 >= 0.96 -> False
    lc[6] = 3
    logits[6, :3] = [math.log(0.50), math.log(0.48), math.log(0.02)]
    desc[6, 0, DESC_COL_KIND], desc[6, 0, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 0
    desc[6, 1, DESC_COL_KIND], desc[6, 1, DESC_COL_PRIMARY_FACE] = KIND_TSUMOGIRI, 0
    desc[6, 2, DESC_COL_KIND], desc[6, 2, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 9
    tok[6, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU] = 1.0

    got_jax = np.asarray(
        compute_hard_turn_mask(
            jnp.asarray(logits), jnp.asarray(lc), jnp.asarray(desc), jnp.asarray(tok), 1.40
        )
    )
    got_np, cb_np, _, _, _, _ = eval_search_tpu._stage0_flags_and_hard_mask_np(
        logits, lc, desc, tok, margin_thr=1.40
    )
    expected = np.array([False, True, False, True, True, True, False], dtype=np.bool_)
    assert np.array_equal(got_jax, expected), f"JAX got={got_jax} expected={expected}"
    assert np.array_equal(got_np, expected), f"NumPy got={got_np} expected={expected}"
    assert bool(cb_np[4, 0]) and bool(cb_np[5, 0])


def test_w5a_s1_disagree_z_min_and_p2_guard_exemptions_and_cli() -> None:
    """Verify S4 s1_disagree_z_min filter, P2 guard_min_pi exemptions, and CLI knob exposure."""
    # 1. S4: s1_disagree_z_min filters noisy Stage-1 disagreements while keeping razor_close & Oorasu.
    k1 = 16
    lg = np.full((4, MAX_ACTIONS_BK), -10.0, dtype=np.float32)
    lg[0, :3] = [1.0, 0.0, -5.0]  # wide prior margin; noisy s1_disagree (z ~ 0.23 < 0.45)
    lg[1, :3] = [1.0, 0.0, -5.0]  # wide prior margin; clean s1_disagree (z ~ 7.5 >= 0.45)
    lg[2, :3] = [0.1, 0.0, -5.0]  # razor_close (s1_u gap 0.0035 < 0.013) -> keep!
    lg[3, :3] = [0.5, 0.0, -5.0]  # Oorasu with dedup_margin 0.5 < 0.65 -> keep!
    lc = np.full((4,), 3, dtype=np.int32)
    desc = np.zeros((4, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc[:, :, DESC_COL_KIND] = KIND_DISCARD
    for s_i in range(3):
        desc[:, s_i, DESC_COL_PRIMARY_FACE] = s_i * 4

    q_priv = np.zeros((4, k1, MAX_ACTIONS_BK), dtype=np.float32)
    q_priv[0, 0::2, 1] = 1.06
    q_priv[0, 1::2, 1] = -0.94  # mu=0.06, se~0.258 -> z~0.23 < 0.45
    q_priv[1, :, 1] = 0.06  # mu=0.06, se=sigma_epi=0.008 -> z=7.5 >= 0.45
    w_u = jnp.full((4, k1), 1.0 / k1, dtype=jnp.float32)
    q_bar = jnp.einsum("gk,gka->ga", w_u, jnp.asarray(q_priv))
    is_rii = jnp.zeros((4,), dtype=jnp.bool_)
    is_oo = jnp.array([False, False, False, True], dtype=jnp.bool_)

    esc_filt = np.asarray(
        select_stage2_escalation(
            jnp.asarray(lg),
            q_bar,
            jnp.asarray(lc),
            is_rii,
            is_oo,
            tau=0.035,
            margin_delta=0.013,
            desc_bk=jnp.asarray(desc),
            dedup_margin_gate=0.65,
            s1_disagree_z_min=0.45,
            q_priv_0=jnp.asarray(q_priv),
            w_norm=w_u,
            sigma_epi=0.008,
        )
    )
    assert np.array_equal(esc_filt, np.array([False, True, True, True], dtype=np.bool_)), (
        f"Expected [False, True, True, True], got {esc_filt}"
    )
    esc_explicit_z = np.asarray(
        select_stage2_escalation(
            jnp.asarray(lg),
            q_bar,
            jnp.asarray(lc),
            is_rii,
            is_oo,
            tau=0.035,
            margin_delta=0.013,
            desc_bk=jnp.asarray(desc),
            dedup_margin_gate=0.65,
            s1_disagree_z_min=0.45,
            z_s1=jnp.array([0.20, 0.80, 0.0, 0.0], dtype=jnp.float32),
        )
    )
    assert np.array_equal(esc_explicit_z, np.array([False, True, True, True], dtype=np.bool_))
    esc_legacy = np.asarray(
        select_stage2_escalation(
            jnp.asarray(lg),
            q_bar,
            jnp.asarray(lc),
            is_rii,
            is_oo,
            tau=0.035,
            margin_delta=0.013,
            desc_bk=jnp.asarray(desc),
            dedup_margin_gate=0.65,
            s1_disagree_z_min=0.0,
        )
    )
    assert np.array_equal(esc_legacy, np.array([True, True, True, True], dtype=np.bool_))

    # 2. P2: Strong deal-in drop (>= 0.04) and explicit is_sashikomi exempt from guard_min_pi
    #    when pi_cand >= 0.01 and z >= guard_z_min; sub-0.01 junk and low-z remain vetoed.
    k_w = 16
    w5 = jnp.full((5, k_w), 1.0 / k_w, dtype=jnp.float32)
    ones5 = jnp.ones((5,), dtype=jnp.float32)
    lc5 = np.full((5,), 3, dtype=np.int32)
    desc5 = np.zeros((5, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc5[:, :, DESC_COL_KIND] = KIND_DISCARD
    for s_i in range(3):
        desc5[:, s_i, DESC_COL_PRIMARY_FACE] = s_i * 5

    lg5 = np.full((5, MAX_ACTIONS_BK), -30.0, dtype=np.float32)
    # Row 0: normal low-prior (pi=0.03 < 0.08), no drop, no sash -> VETO
    lg5[0, :3] = [math.log(0.95), math.log(0.03), math.log(0.02)]
    # Row 1: strong deal-in drop (0.10 -> 0.02, drop=0.08 >= 0.04), pi=0.03 >= 0.01 -> ALLOW
    lg5[1, :3] = [math.log(0.95), math.log(0.03), math.log(0.02)]
    # Row 2: strong deal-in drop, sub-floor junk pi=0.005 < 0.01 -> VETO
    lg5[2, :3] = [math.log(0.975), math.log(0.005), math.log(0.02)]
    # Row 3: explicit is_sashikomi on slot 1, pi=0.025 >= 0.01 -> ALLOW
    lg5[3, :3] = [math.log(0.955), math.log(0.025), math.log(0.02)]
    # Row 4: split-half disagreeing candidate (tested with use_split_half_guard True vs False)
    lg5[4, :3] = [math.log(0.55), math.log(0.40), math.log(0.05)]

    q5 = np.zeros((5, k_w, MAX_ACTIONS_BK), dtype=np.float32)
    q5[0, :, 1] = 0.40
    q5[1, :, 1] = 0.40
    q5[2, :, 1] = 0.60
    q5[3, :, 1] = 0.45
    q5[4, 0::2, 1] = 0.50
    q5[4, 1::2, 1] = -0.05

    di5 = np.zeros((5, MAX_ACTIONS_BK), dtype=np.float32)
    di5[0, :3] = [0.02, 0.02, 0.02]
    di5[1, :3] = [0.10, 0.02, 0.05]
    di5[2, :3] = [0.10, 0.02, 0.05]
    di5[3, :3] = [0.02, 0.02, 0.02]
    di5[4, :3] = [0.02, 0.02, 0.02]

    sash5 = np.zeros((5, MAX_ACTIONS_BK), dtype=np.bool_)
    sash5[3, 1] = True

    tgt_sh_on = compute_purified_search_target(
        jnp.asarray(lg5),
        jnp.asarray(lc5),
        jnp.asarray(q5),
        w5,
        ones5,
        ones5,
        eq_logits=jnp.asarray(lg5),
        desc_bk=jnp.asarray(desc5),
        dealin_probs_bk=jnp.asarray(di5),
        is_sashikomi=jnp.asarray(sash5),
        tau_opd=0.035,
        beta_eq=0.01,
        c_q=0.90,
        welch_z0=0.85,
        sigma_epi=0.006,
        enable_safety_guard=True,
        use_split_half_guard=True,
        guard_z_min=1.50,
        guard_min_pi=0.08,
    )
    assert np.array_equal(np.asarray(tgt_sh_on.best_idx), np.array([0, 1, 0, 1, 0])), (
        f"Unexpected best_idx with split-half ON: {np.asarray(tgt_sh_on.best_idx)}"
    )
    assert np.array_equal(
        np.asarray(tgt_sh_on.override_mask), np.array([False, True, False, True, False])
    )

    tgt_sh_off = compute_purified_search_target(
        jnp.asarray(lg5),
        jnp.asarray(lc5),
        jnp.asarray(q5),
        w5,
        ones5,
        ones5,
        eq_logits=jnp.asarray(lg5),
        desc_bk=jnp.asarray(desc5),
        dealin_probs_bk=jnp.asarray(di5),
        is_sashikomi=jnp.asarray(sash5),
        tau_opd=0.035,
        beta_eq=0.01,
        c_q=0.90,
        welch_z0=0.85,
        sigma_epi=0.006,
        enable_safety_guard=True,
        use_split_half_guard=False,
        guard_z_min=1.50,
        guard_min_pi=0.08,
    )
    assert int(tgt_sh_off.best_idx[4]) == 1 and bool(tgt_sh_off.override_mask[4]), (
        "Disabling use_split_half_guard must unlock row 4"
    )

    # Exempted Sashikomi candidate with z < guard_z_min must still be vetoed (isolating ok_z).
    lg_lz = np.full((1, MAX_ACTIONS_BK), -30.0, dtype=np.float32)
    lg_lz[0, :3] = [math.log(0.80), math.log(0.04), math.log(0.16)]
    q_lz = np.zeros((1, k_w, MAX_ACTIONS_BK), dtype=np.float32)
    q_lz[0, :, 1] = 0.25
    tgt_low_z = compute_purified_search_target(
        jnp.asarray(lg_lz),
        jnp.asarray(lc5[3:4]),
        jnp.asarray(q_lz),
        w5[3:4],
        ones5[3:4],
        ones5[3:4],
        eq_logits=jnp.asarray(lg_lz),
        desc_bk=jnp.asarray(desc5[3:4]),
        is_sashikomi=jnp.asarray(sash5[3:4]),
        tau_opd=0.035,
        beta_eq=0.01,
        c_q=0.90,
        welch_z0=0.85,
        sigma_epi=0.20,  # z = 0.25 / 0.20 = 1.25 < guard_z_min=1.50
        enable_safety_guard=True,
        guard_z_min=1.50,
        guard_min_pi=0.08,
    )
    assert int(tgt_low_z.best_idx[0]) == 0 and not bool(tgt_low_z.override_mask[0])
    tgt_low_z_ok = compute_purified_search_target(
        jnp.asarray(lg_lz),
        jnp.asarray(lc5[3:4]),
        jnp.asarray(q_lz),
        w5[3:4],
        ones5[3:4],
        ones5[3:4],
        eq_logits=jnp.asarray(lg_lz),
        desc_bk=jnp.asarray(desc5[3:4]),
        is_sashikomi=jnp.asarray(sash5[3:4]),
        tau_opd=0.035,
        beta_eq=0.01,
        c_q=0.90,
        welch_z0=0.85,
        sigma_epi=0.20,
        enable_safety_guard=True,
        guard_z_min=1.00,
        guard_min_pi=0.08,
    )
    assert int(tgt_low_z_ok.best_idx[0]) == 1 and bool(tgt_low_z_ok.override_mask[0])

    # 3. Verify all S2-S4 & P2 CLI knobs parse cleanly in eval_search_tpu.build_arg_parser().
    parsed = eval_search_tpu.build_arg_parser().parse_args(
        [
            "--cand-ckpt",
            "__syn__",
            "--privq-ckpt",
            "__syn__",
            "--opp-type",
            "mortal0308",
            "--no-dynamic-shortlist-m",
            "--no-use-split-half-guard",
            "--s1-disagree-z-min",
            "0.55",
            "--welch-z0",
            "0.60",
            "--sigma-epi-s2",
            "0.004",
            "--guard-z-min",
            "1.20",
            "--guard-min-pi",
            "0.05",
            "--guard-blueprint-veto-pi",
            "0.90",
            "--guard-blueprint-veto-z",
            "1.90",
            "--oorasu-tau",
            "0.025",
            "--margin-delta",
            "0.015",
            "--dedup-margin-gate",
            "0.70",
        ]
    )
    scfg = eval_search_tpu.SearchEvalConfig.from_namespace(parsed)
    assert scfg.dynamic_shortlist_m is False
    assert scfg.use_split_half_guard is False
    assert abs(scfg.s1_disagree_z_min - 0.55) < 1.0e-7
    assert abs(scfg.welch_z0 - 0.60) < 1.0e-7
    assert abs(scfg.sigma_epi_s2 - 0.004) < 1.0e-7
    assert abs(scfg.guard_z_min - 1.20) < 1.0e-7
    assert abs(scfg.guard_min_pi - 0.05) < 1.0e-7
    assert abs(scfg.guard_blueprint_veto_pi - 0.90) < 1.0e-7
    assert abs(scfg.guard_blueprint_veto_z - 1.90) < 1.0e-7
    assert abs(scfg.resolved_oorasu_tau() - 0.025) < 1.0e-7
    assert abs(scfg.margin_delta - 0.015) < 1.0e-7
    assert abs(scfg.dedup_margin_gate - 0.70) < 1.0e-7


def test_w6c_sparta_ev_guard_vs_welch_antifilter() -> None:
    """Verify SPARTA fixed-EV guard rescues sparse +2.7 PL120 folds while rejecting +0.5 flips."""
    k_w = 32
    g_sz = 6
    w = jnp.full((g_sz, k_w), 1.0 / k_w, dtype=jnp.float32)
    ones = jnp.ones((g_sz,), dtype=jnp.float32)
    lc = np.full((g_sz,), 3, dtype=np.int32)
    desc = np.zeros((g_sz, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc[:, :, DESC_COL_KIND] = KIND_DISCARD
    for s_i in range(3):
        desc[:, s_i, DESC_COL_PRIMARY_FACE] = s_i * 5

    lg = np.full((g_sz, MAX_ACTIONS_BK), -30.0, dtype=np.float32)
    for r_i in (0, 2, 3, 4, 5):
        lg[r_i, :3] = [math.log(0.55), math.log(0.40), math.log(0.05)]
    # Row 1: razor-close prior so Ataraxos KL picks slot 1 even for tiny +0.005 (+0.5 PL120) gain.
    lg[1, :3] = [math.log(0.51), math.log(0.489), math.log(0.001)]

    q = np.zeros((g_sz, k_w, MAX_ACTIONS_BK), dtype=np.float32)
    # Row 0: sparse Bernoulli deal-in fold (2/32 even worlds hit +0.432 -> mean +0.027 = +2.7 PL120,
    # high SE so z ~ 1.37 < 1.50 AND odd-half mean = 0.0 -> Welch-z + split-half kills it!).
    q[0, [0, 2], 1] = 0.432
    # Row 1: +0.5 PL120 coin-flip (0.005 < 0.015) -> SPARTA must reject.
    q[1, :, 1] = 0.005
    # Row 2: +1.2 PL120 non-tactical (0.012 < 0.015) -> SPARTA must reject.
    q[2, :, 1] = 0.012
    # Row 3: +1.2 PL120 tactical South-4/Opp-Riichi (0.012 >= 0.010) -> SPARTA must pass.
    q[3, :, 1] = 0.012
    # Row 4: strictly riskier discard (di 0.02 -> 0.08) with +2.0 PL120 (< 2*0.015) -> reject.
    q[4, :, 1] = 0.020
    # Row 5: strictly riskier discard (di 0.02 -> 0.08) with +3.5 PL120 (>= 2*0.015) -> pass.
    q[5, :, 1] = 0.035

    di = np.full((g_sz, MAX_ACTIONS_BK), 0.02, dtype=np.float32)
    di[0, 0], di[0, 1] = 0.06, 0.00  # safer fold on Row 0
    di[4, 0], di[4, 1] = 0.02, 0.08
    di[5, 0], di[5, 1] = 0.02, 0.08
    tact = np.array([False, False, False, True, False, False], dtype=np.bool_)

    tgt_welch = compute_purified_search_target(
        jnp.asarray(lg),
        jnp.asarray(lc),
        jnp.asarray(q),
        w,
        ones,
        ones,
        eq_logits=jnp.asarray(lg),
        desc_bk=jnp.asarray(desc),
        dealin_probs_bk=jnp.asarray(di),
        tau_opd=0.035,
        beta_eq=0.010,
        c_q=0.90,
        welch_z0=0.85,
        sigma_epi=0.006,
        enable_safety_guard=True,
        use_split_half_guard=True,
        guard_z_min=1.50,
        guard_min_pi=0.08,
        sparta_ev_mode=False,
    )
    assert int(tgt_welch.best_idx[0]) == 0 and not bool(tgt_welch.override_mask[0]), (
        "Welch-z + split-half must exhibit the anti-filter failure on sparse +2.7 PL120 fold"
    )
    assert float(tgt_welch.gamma_purif[0]) < 0.85

    tgt_sparta = compute_purified_search_target(
        jnp.asarray(lg),
        jnp.asarray(lc),
        jnp.asarray(q),
        w,
        ones,
        ones,
        eq_logits=jnp.asarray(lg),
        desc_bk=jnp.asarray(desc),
        dealin_probs_bk=jnp.asarray(di),
        is_tactical_high=jnp.asarray(tact),
        tau_opd=0.020,
        beta_eq=0.0,
        c_q=1.0,
        welch_z0=0.85,
        sigma_epi=0.006,
        enable_safety_guard=True,
        use_split_half_guard=True,
        guard_z_min=1.50,
        guard_min_pi=0.08,
        sparta_ev_mode=True,
        sparta_dq_min=0.015,
        sparta_dq_min_tactical=0.010,
    )
    expected_best = np.array([1, 0, 0, 1, 0, 1], dtype=np.int32)
    expected_ov = np.array([True, False, False, True, False, True], dtype=np.bool_)
    assert np.array_equal(np.asarray(tgt_sparta.best_idx), expected_best), (
        f"SPARTA best_idx={np.asarray(tgt_sparta.best_idx)} expected={expected_best}"
    )
    assert np.array_equal(np.asarray(tgt_sparta.override_mask), expected_ov)
    assert np.allclose(np.asarray(tgt_sparta.gamma_purif), 1.0, atol=1.0e-6), (
        f"SPARTA mode must disable welch_z0 shrinkage: gamma={np.asarray(tgt_sparta.gamma_purif)}"
    )


def test_w6c_host_stage2_post_np_parity() -> None:
    """Verify _run_stage2_post_np matches JAX _stage2_post_jit (<1e-5) in welch_z & sparta_ev."""
    rng = np.random.default_rng(20261219)
    g_sz, k1, k2 = 12, 16, 8
    lc = rng.integers(3, 10, size=(g_sz,), dtype=np.int32)
    lg = rng.normal(scale=1.1, size=(g_sz, MAX_ACTIONS_BK)).astype(np.float32)
    eq_lg = rng.normal(scale=1.0, size=(g_sz, MAX_ACTIONS_BK)).astype(np.float32)
    desc = np.zeros((g_sz, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc[:, :, DESC_COL_KIND] = KIND_DISCARD
    for g_i in range(g_sz):
        desc[g_i, :, DESC_COL_PRIMARY_FACE] = np.arange(MAX_ACTIONS_BK, dtype=np.int8) % 34
    # Inject same-tile (DISCARD, TSUMOGIRI) twins on rows 0..2, Ankan on row 3, CertBottom/CertTop on 4..5.
    for g_i in range(3):
        desc[g_i, 1, DESC_COL_KIND] = KIND_TSUMOGIRI
        desc[g_i, 1, DESC_COL_PRIMARY_FACE] = desc[g_i, 0, DESC_COL_PRIMARY_FACE]
    desc[3, 1, DESC_COL_KIND] = KIND_ANKAN
    desc[4, 2, DESC_COL_KIND] = KIND_TSUMO
    desc[5, 1, DESC_COL_KIND] = KIND_RON

    q_priv = rng.normal(scale=0.18, size=(g_sz, k1, MAX_ACTIONS_BK)).astype(np.float32)
    u_leaf = q_priv[:, :k2, :] + rng.normal(scale=0.06, size=(g_sz, k2, MAX_ACTIONS_BK)).astype(
        np.float32
    )
    # Give several rows strong clear edges so both modes produce mix of overrides & holds.
    u_leaf[0, :, 2] += 0.14
    u_leaf[1, [0, 2], 2] += 0.28
    u_leaf[6, :, 1] += 0.04
    u_leaf[7, :, 1] += 0.012
    lg[0, 0], lg[0, 2] = 0.2, 0.0
    lg[1, 0], lg[1, 2] = 0.2, 0.0
    lg[6, 0], lg[6, 1] = 0.3, 0.1
    lg[7, 0], lg[7, 1] = 0.3, 0.1

    ll = rng.normal(scale=0.8, size=(g_sz, k1)).astype(np.float32)
    wv = (rng.uniform(size=(g_sz, k1)) > 0.08).astype(np.uint8)
    wv[:, :4] = 1
    w_norm, ess_r, v_frac = eval_search_tpu._compute_ess_bayes_weights_np(ll, wv, 0.45)

    valid_m = np.arange(MAX_ACTIONS_BK, dtype=np.int32)[None, :] < lc[:, None]
    sl_m = np.zeros((g_sz, MAX_ACTIONS_BK), dtype=np.bool_)
    sl_m[:, :3] = True
    sl_m &= valid_m
    cb_m = np.zeros((g_sz, MAX_ACTIONS_BK), dtype=np.bool_)
    cb_m[4, 2] = True
    ct_m = np.zeros((g_sz, MAX_ACTIONS_BK), dtype=np.bool_)
    ct_m[5, 1] = True
    lat_m = rng.uniform(size=(g_sz, k2, MAX_ACTIONS_BK)) > 0.4
    di_bk = (rng.uniform(0.0, 0.12, size=(g_sz, MAX_ACTIONS_BK)) * valid_m).astype(np.float32)
    top2_s = np.array([g_i % 2 == 0 for g_i in range(g_sz)], dtype=np.bool_)
    sash_m = np.zeros((g_sz, MAX_ACTIONS_BK), dtype=np.bool_)
    sash_m[8, 1] = True
    tact_h = np.array([g_i in (1, 7, 9) for g_i in range(g_sz)], dtype=np.bool_)
    tau_arr = np.where(tact_h, np.float32(0.030), np.float32(0.035))

    _, _, _, stage2_post_jit = eval_search_tpu._get_search_jits()
    esc_pad = jnp.arange(g_sz, dtype=jnp.int32)

    for sparta_mode in (False, True):
        for blend_val, obs_k in ((1.0, 0), (0.65, 3)):
            np_out = eval_search_tpu._run_stage2_post_np(
                lg,
                lc,
                q_priv,
                w_norm,
                ess_r,
                v_frac,
                shortlist_mask=sl_m,
                u_leaf=u_leaf,
                q_1ply=q_priv[:, :k2, :],
                eq_logits=eq_lg,
                cert_bottom_mask=cb_m,
                cert_top_mask=ct_m,
                desc_bk=desc,
                leaf_latched=lat_m,
                dealin_probs_bk=di_bk,
                hero_top2_south=top2_s,
                is_sashikomi=sash_m,
                is_tactical_high=tact_h,
                tau_opd=tau_arr,
                beta_eq=0.010,
                c_q=0.90,
                sigma_epi=0.006,
                welch_z0=0.85,
                stage2_rollout_blend=blend_val,
                mfmc_gamma_min=0.60,
                mfmc_gamma_max=0.90,
                allow_self_eq=False,
                enable_safety_guard=True,
                use_split_half_guard=True,
                guard_z_min=1.50,
                guard_min_pi=0.08,
                di_guard_delta=0.015,
                di_guard_z_min=2.00,
                sparta_ev_mode=sparta_mode,
                sparta_dq_min=0.015,
                sparta_dq_min_tactical=0.010,
                obscuro_k=obs_k,
                obscuro_min_p=0.05,
            )
            jit_out = stage2_post_jit(
                esc_pad,
                jnp.asarray(lg),
                jnp.asarray(eq_lg),
                jnp.asarray(lc),
                jnp.asarray(desc),
                jnp.asarray(q_priv),
                jnp.asarray(w_norm),
                jnp.asarray(ess_r),
                jnp.asarray(v_frac),
                jnp.asarray(cb_m),
                jnp.asarray(ct_m),
                jnp.asarray(tau_arr),
                jnp.asarray(sl_m),
                jnp.asarray(u_leaf),
                jnp.asarray(lat_m),
                None,
                None,
                jnp.asarray(di_bk),
                jnp.asarray(top2_s),
                jnp.asarray(sash_m),
                jnp.asarray(tact_h),
                beta_mag=0.010,
                c_q=0.90,
                sigma_epi=0.006,
                welch_z0=0.85,
                obscuro_k=obs_k,
                obscuro_min_p=0.05,
                stage2_rollout_blend=blend_val,
                mfmc_gamma_max=0.90,
                allow_self_eq=False,
                enable_safety_guard=True,
                use_split_half_guard=True,
                guard_z_min=1.50,
                guard_min_pi=0.08,
                di_guard_delta=0.015,
                di_guard_z_min=2.00,
                sparta_ev_mode=sparta_mode,
                sparta_dq_min=0.015,
                sparta_dq_min_tactical=0.010,
            )
            ref_tgt = compute_purified_search_target(
                jnp.asarray(lg),
                jnp.asarray(lc),
                jnp.asarray(q_priv),
                jnp.asarray(w_norm),
                jnp.asarray(ess_r),
                jnp.asarray(v_frac),
                shortlist_mask=jnp.asarray(sl_m),
                u_leaf=jnp.asarray(u_leaf),
                q_1ply=jnp.asarray(q_priv[:, :k2, :]),
                eq_logits=jnp.asarray(eq_lg),
                cert_bottom_mask=jnp.asarray(cb_m),
                cert_top_mask=jnp.asarray(ct_m),
                desc_bk=jnp.asarray(desc),
                leaf_latched=jnp.asarray(lat_m),
                dealin_probs_bk=jnp.asarray(di_bk),
                hero_top2_south=jnp.asarray(top2_s),
                is_sashikomi=jnp.asarray(sash_m),
                is_tactical_high=jnp.asarray(tact_h),
                tau_opd=jnp.asarray(tau_arr),
                beta_eq=0.010,
                c_q=0.90,
                sigma_epi=0.006,
                welch_z0=0.85,
                stage2_rollout_blend=blend_val,
                mfmc_gamma_min=0.60,
                mfmc_gamma_max=0.90,
                allow_self_eq=False,
                enable_safety_guard=True,
                use_split_half_guard=True,
                guard_z_min=1.50,
                guard_min_pi=0.08,
                di_guard_delta=0.015,
                di_guard_z_min=2.00,
                sparta_ev_mode=sparta_mode,
                sparta_dq_min=0.015,
                sparta_dq_min_tactical=0.010,
            )
            j_best, j_ov, j_jen, j_gam, j_z, j_q = [np.asarray(x) for x in jit_out]
            rows_g = np.arange(g_sz, dtype=np.int32)
            act_ok = valid_m & (~cb_m)
            prior_b = np.argmax(np.where(act_ok, lg, np.float32(-1.0e30)), axis=-1).astype(np.int32)
            assert np.array_equal(np_out["best_action"], j_best), (
                f"sparta={sparta_mode} blend={blend_val} obs={obs_k}: best mismatch"
            )
            assert np.array_equal(np_out["override"], j_ov)
            assert float(np.max(np.abs(np_out["q_cand"] - j_q[rows_g, j_best]))) < 1.0e-5
            assert float(np.max(np.abs(np_out["q_base"] - j_q[rows_g, prior_b]))) < 1.0e-5
            assert float(np.max(np.abs(np_out["q_completed"] - j_q))) < 1.0e-5
            assert float(np.max(np.abs(np_out["z_crn"] - j_z))) < 1.0e-5
            assert float(np.max(np.abs(np_out["gamma"] - j_gam))) < 1.0e-5
            assert float(np.max(np.abs(np_out["delta_jensen"] - j_jen))) < 1.0e-5
            assert (
                float(np.max(np.abs(np_out["sigma_star"] - np.asarray(ref_tgt.sigma_star))))
                < 1.0e-5
            )


def test_w6c_tactical_only_and_h6_active_compaction_parity() -> None:
    """Verify --tactical-only regime filter, H6 active compaction (2048->512) & boot skip, CLI."""
    # 1. --tactical-only: 14-row matrix across quiet E1-E3/S2 vs all 6 high-leverage regimes.
    logits, lc, desc, tok = _base_turn_batch(14)
    for r_i in range(14):
        desc[r_i, :, DESC_COL_PRIMARY_FACE] = np.arange(MAX_ACTIONS_BK, dtype=np.int8) % 34
    tok[:, TOK_MATCH_ROW, TOK_MATCH_COL_LIVE_WALL] = 40.0 / 70.0  # normal mid-hand lw=40

    # Row 0: Quiet East-1 close-margin discard -> False
    tok[0, TOK_MATCH_ROW, 0], tok[0, TOK_MATCH_ROW, 3] = 1.0, 1.0
    logits[0, 0], logits[0, 1] = 1.2, 1.0
    # Row 1: Quiet East-3 close-margin discard -> False
    tok[1, TOK_MATCH_ROW, 0], tok[1, TOK_MATCH_ROW, 5] = 1.0, 1.0
    logits[1, 0], logits[1, 1] = 1.1, 1.0
    # Row 2: Quiet South-2 close-margin discard -> False
    tok[2, TOK_MATCH_ROW, TOK_MATCH_COL_ROUND_SOUTH] = 1.0
    tok[2, TOK_MATCH_ROW, 4], tok[2, TOK_MATCH_ROW, TOK_MATCH_COL_SOUTH_PLUS] = 1.0, 1.0
    logits[2, 0], logits[2, 1] = 1.1, 1.0
    # Row 3: Opp-Riichi (p1 ~ 0.87 < 0.96) -> True
    tok[3, TOK_MATCH_ROW, TOK_MATCH_COL_OPP_RIICHI_ANY] = 1.0
    # Row 4: Riichi/Dama node (p1 ~ 0.87 < 0.96) -> True
    desc[4, 1, DESC_COL_KIND] = KIND_RIICHI_DISCARD
    desc[4, 1, DESC_COL_DECLARE_RIICHI] = 1
    # Row 5: Contested Call (has_call & margin 0.6 < 1.15) -> True
    lc[5] = 2
    desc[5, 0, DESC_COL_KIND], desc[5, 1, DESC_COL_KIND] = KIND_PASS, KIND_CHI
    logits[5, 0], logits[5, 1] = 0.6, 0.0
    # Row 6: Uncontested Call (has_call & p_call ~ 0.01 < 0.05) -> False
    lc[6] = 2
    desc[6, 0, DESC_COL_KIND], desc[6, 1, DESC_COL_KIND] = KIND_PASS, KIND_CHI
    logits[6, 0], logits[6, 1] = 4.6, 0.0
    # Row 7: South-3 (round_wind=1, round_idx&3=2, p1 < 0.96) -> True
    tok[7, TOK_MATCH_ROW, TOK_MATCH_COL_ROUND_SOUTH] = 1.0
    tok[7, TOK_MATCH_ROW, TOK_MATCH_COL_ROUND_IDX2] = 1.0
    tok[7, TOK_MATCH_ROW, TOK_MATCH_COL_SOUTH_PLUS] = 1.0
    # Row 8: South-4 Oorasu (p1 < 0.96) -> True
    tok[8, TOK_MATCH_ROW, TOK_MATCH_COL_ROUND_SOUTH] = 1.0
    tok[8, TOK_MATCH_ROW, TOK_MATCH_COL_ROUND_IDX3] = 1.0
    tok[8, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU] = 1.0
    tok[8, TOK_MATCH_ROW, TOK_MATCH_COL_SOUTH_PLUS] = 1.0
    # Row 9: South-4 slam-dunk (p1 ~ 0.988 >= 0.96) -> False
    logits[9, 0] = 5.5
    tok[9, TOK_MATCH_ROW, TOK_MATCH_COL_ROUND_SOUTH] = 1.0
    tok[9, TOK_MATCH_ROW, TOK_MATCH_COL_ROUND_IDX3] = 1.0
    tok[9, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU] = 1.0
    tok[9, TOK_MATCH_ROW, TOK_MATCH_COL_SOUTH_PLUS] = 1.0
    # Row 10: East-1 late live wall (lw == 12 <= 12) -> True
    tok[10, TOK_MATCH_ROW, 0], tok[10, TOK_MATCH_ROW, 3] = 1.0, 1.0
    tok[10, TOK_MATCH_ROW, TOK_MATCH_COL_LIVE_WALL] = 12.0 / 70.0
    # Row 11: East-1 lw == 13 (> 12, quiet wide margin) -> False
    tok[11, TOK_MATCH_ROW, 0], tok[11, TOK_MATCH_ROW, 3] = 1.0, 1.0
    tok[11, TOK_MATCH_ROW, TOK_MATCH_COL_LIVE_WALL] = 13.0 / 70.0
    # Row 12: CertBottom Tsumo at p1 ~ 0.993 >= 0.96 -> True (unconditional!)
    logits[12, 0] = 6.0
    desc[12, 0, DESC_COL_KIND] = KIND_TSUMO
    tok[12, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU] = 1.0
    tok[12, TOK_MATCH_ROW, TOK_MATCH_COL_CERT_BOTTOM] = 1.0
    # Row 13: Forced single action lc==1 in South-4 -> False
    lc[13] = 1
    tok[13, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU] = 1.0

    expected_tact = np.array(
        [
            False,
            False,
            False,
            True,
            True,
            True,
            False,
            True,
            True,
            False,
            True,
            False,
            True,
            False,
        ],
        dtype=np.bool_,
    )
    got_jax = np.asarray(
        compute_hard_turn_mask(
            jnp.asarray(logits),
            jnp.asarray(lc),
            jnp.asarray(desc),
            jnp.asarray(tok),
            1.15,
            tactical_only=True,
        )
    )
    got_np, _, _, _, _, _ = eval_search_tpu._stage0_flags_and_hard_mask_np(
        logits, lc, desc, tok, margin_thr=1.15, tactical_only=True
    )
    assert np.array_equal(got_jax, expected_tact), f"JAX tactical_only={got_jax}"
    assert np.array_equal(got_np, expected_tact), f"NumPy tactical_only={got_np}"

    # 2. H6 Active-Lane Compaction (2048 -> 512) + n_open == 0 boot skip + deep-root isolation.
    class _CompactionSp:
        def __init__(self, cap: int = 2048, *, latch_all_at_ply: int = 99) -> None:
            self.batch_size = cap
            self.latch_all_at_ply = latch_all_at_ply
            self._views = [self._alloc(cap), self._alloc(cap)]
            self._n_lanes = [0, 0]
            self._ply = [0, 0]
            self._lane_cid = [np.zeros((cap,), dtype=np.int32), np.zeros((cap,), dtype=np.int32)]
            self.active_buckets_seen: list[int] = []
            self.seen_wave_shapes: list[tuple[int, int]] = []

        @staticmethod
        def _alloc(cap: int) -> dict[str, np.ndarray]:
            return {
                "tok_pub_u16": np.zeros((cap, 39, 128), dtype=np.uint16),
                "priv_extra_u16": np.zeros((cap, 39, 16), dtype=np.uint16),
                "events_u32": np.zeros((cap, 72), dtype=np.uint32),
                "event_lens": np.zeros((cap,), dtype=np.int32),
                "desc_bk": np.zeros((cap, 32, 16), dtype=np.int8),
                "legal_counts": np.ones((cap,), dtype=np.int32),
                "root_seat": np.zeros((cap,), dtype=np.int32),
                "actor_seat": np.zeros((cap,), dtype=np.int32),
                "active": np.zeros((cap,), dtype=np.uint8),
                "latched": np.zeros((cap,), dtype=np.uint8),
                "leaf_util": np.zeros((cap,), dtype=np.float32),
            }

        def load_stage2_wave(
            self,
            slot_id: int,
            sb_list: list[bytes],
            w_sub: np.ndarray,
            cands: np.ndarray,
            active_bucket: int = 0,
            **_: Any,
        ) -> int:
            del sb_list
            self.active_buckets_seen.append(int(active_bucket))
            gs, m_loc = int(cands.shape[0]), int(cands.shape[1])
            k_w = int(w_sub.shape[1])
            self.seen_wave_shapes.append((gs, m_loc))
            n_lanes = gs * m_loc * k_w
            self._n_lanes[slot_id] = n_lanes
            self._ply[slot_id] = 0
            sv = self._views[slot_id]
            sv["active"][:] = 0
            sv["latched"][:] = 0
            sv["leaf_util"][:] = 0.0
            for li in range(gs):
                for si in range(m_loc):
                    cid = int(cands[li, si])
                    for kw in range(k_w):
                        lane = (li * m_loc + si) * k_w + kw
                        self._lane_cid[slot_id][lane] = cid
                        sv["tok_pub_u16"][lane, 0, 0] = np.uint16((cid + kw) & 0xFFFF)
                        sv["priv_extra_u16"][lane, 0, 0] = np.uint16((cid + 3 * kw) & 0xFFFF)
                        sv["legal_counts"][lane] = 4
                        sv["active"][lane] = 1
            return n_lanes

        def step_wave(self, slot_id: int, acts: np.ndarray, **_: Any) -> int:
            sv = self._views[slot_id]
            n_l = self._n_lanes[slot_id]
            self._ply[slot_id] += 1
            p = self._ply[slot_id]
            act_m = sv["active"][:n_l] > 0
            sv["leaf_util"][:n_l] += np.where(
                act_m, 0.01 * acts[:n_l].astype(np.float32) + 0.001 * float(p), 0.0
            )
            # After ply 3 (so entering ply >= 3), latch all lanes except 400 scattered lanes!
            if p >= self.latch_all_at_ply:
                sv["latched"][:n_l] = 1
                sv["active"][:n_l] = 0
            elif p == 3:
                keep = (np.arange(n_l, dtype=np.int32) % 5) == 0  # 410 / 2048 -> bucket 512!
                latch_now = act_m & (~keep)
                sv["latched"][:n_l] = np.where(latch_now, 1, sv["latched"][:n_l])
                sv["active"][:n_l] = np.where(latch_now, 0, sv["active"][:n_l])
            return int(np.sum(sv["active"][:n_l]))

        def get_slot_views(self, slot_id: int) -> dict[str, np.ndarray]:
            return self._views[slot_id]

        def encode_open_leaves_priv(self, slot_id: int) -> None:
            del slot_id

    def _run_compaction_case(
        compact_flag: bool, depth: int, latch_all: int
    ) -> tuple[dict[str, np.ndarray], list[int], list[int], list[int]]:
        sp = _CompactionSp(cap=2048, latch_all_at_ply=latch_all)
        actor_bs: list[int] = []
        boot_bs: list[int] = []

        def _det_actor(_p: Any, tok: jax.Array, *_: Any) -> jax.Array:
            actor_bs.append(int(tok.shape[0]))
            return (tok[:, 0, 0].astype(jnp.int32) % 4).astype(jnp.int32)

        def _det_boot(_p: Any, tok: jax.Array, priv: jax.Array, *_: Any) -> jax.Array:
            boot_bs.append(int(tok.shape[0]))
            return (
                tok[:, 0, 0].astype(jnp.float32) * 1.0e-3
                + priv[:, 0, 0].astype(jnp.float32) * 5.0e-4
            )

        ad = eval_search_tpu.NativeBeliefSearchAdapter(
            mext=None,
            eval_pool=None,
            search_pool_cpp=sp,
            stage2_actor_fn=_det_actor,
            stage2_boot_fn=_det_boot,
            actor_params={},
            privq_boot_params={},
            payoff=np.array([1.0, 0.5, -0.5, -1.0], dtype=np.float32),
            sharding=None,
            s2_cap=2048,
            s2_buckets=(256, 512, 768, 1024, 1536, 2048),
            compact_active_lanes=compact_flag,
        )
        g_n, k_n = 32, 32
        sl_2 = np.zeros((g_n, 32), dtype=np.bool_)
        sl_2[:, [0, 3]] = True
        for gi in range(g_n):
            ad._last_worlds[gi] = (
                b"sb",
                np.zeros((k_n, 4, 37), dtype=np.uint8),
                np.ones((k_n,), dtype=np.uint8),
                np.arange(32, dtype=np.int32) + 50 * (gi + 1),
            )
        out = ad.rollout_shortlist(np.arange(g_n, dtype=np.int32), sl_2, k_n, depth)
        return out, actor_bs, boot_bs, sp.active_buckets_seen

    out_cmp, act_cmp, boot_cmp, ab_seen = _run_compaction_case(True, depth=5, latch_all=99)
    out_raw, act_raw, boot_raw, _ = _run_compaction_case(False, depth=5, latch_all=99)
    assert ab_seen == [2048], (
        f"Expected single 2048 wave without pointless 2x1024 split, got {ab_seen}"
    )
    assert act_raw == [2048] * 5 and boot_raw == [2048]
    assert act_cmp == [2048, 2048, 2048, 512, 512], f"Expected 2048->512 compaction, got {act_cmp}"
    assert boot_cmp == [512], f"Expected compacted boot at [512], got {boot_cmp}"
    assert np.array_equal(out_cmp["u_leaf"], out_raw["u_leaf"]), (
        "H6 active-lane compaction must produce bit-exact identical u_leaf"
    )
    assert np.array_equal(out_cmp["leaf_latched"], out_raw["leaf_latched"])

    # 100% latched at depth 5 (latch_all_at_ply=5): S2_PrivQ_Boot skipped completely (0 calls!).
    out_lat, _, boot_lat, _ = _run_compaction_case(True, depth=5, latch_all=5)
    assert boot_lat == [], f"100%-latched wave must skip S2_PrivQ_Boot completely, got {boot_lat}"
    assert bool(np.all(out_lat["leaf_latched"][:, :, 0]))

    # Deep-root isolation: 1 deep root (oo_depth=6) + 3 normal roots (rollout_depth=4) split cleanly.
    sp_iso = _CompactionSp(cap=512, latch_all_at_ply=99)
    ad_iso = eval_search_tpu.NativeBeliefSearchAdapter(
        mext=None,
        eval_pool=None,
        search_pool_cpp=sp_iso,
        stage2_actor_fn=lambda _p, tok, *_: jnp.zeros((tok.shape[0],), dtype=jnp.int32),
        stage2_boot_fn=lambda _p, tok, *_: jnp.zeros((tok.shape[0],), dtype=jnp.float32),
        actor_params={},
        privq_boot_params={},
        payoff=np.array([1.0, 0.5, -0.5, -1.0], dtype=np.float32),
        sharding=None,
        s2_cap=512,
        s2_buckets=(256, 512),
    )
    for gi in range(4):
        ad_iso._last_worlds[gi] = (
            b"sb",
            np.zeros((4, 4, 37), dtype=np.uint8),
            np.ones((4,), dtype=np.uint8),
            np.arange(32, dtype=np.int32),
        )
    sl_iso = np.zeros((4, 32), dtype=np.bool_)
    sl_iso[:, [0, 1]] = True
    ad_iso.rollout_shortlist(
        np.arange(4, dtype=np.int32),
        sl_iso,
        4,
        4,
        oorasu_rollout_depth=6,
        deep_root_mask=np.array([False, True, False, False], dtype=np.bool_),
    )
    assert sorted(sp_iso.seen_wave_shapes) == [(1, 2), (3, 2)], (
        f"Deep root must be isolated from normal roots, got waves={sp_iso.seen_wave_shapes}"
    )

    # 3. Verify all Wave-6 CLI flags parse cleanly.
    parsed = eval_search_tpu.build_arg_parser().parse_args(
        [
            "--cand-ckpt",
            "__syn__",
            "--privq-ckpt",
            "__syn__",
            "--opp-type",
            "mortal0308",
            "--guard-mode",
            "sparta_ev",
            "--sparta-dq-min",
            "0.018",
            "--sparta-dq-min-tactical",
            "0.011",
            "--tactical-only",
            "--open-leaf-mode",
            "vgrp_only",
            "--oracle-belief",
            "--rao-blackwell-ply0-dealin",
            "--no-compact-active-lanes",
            "--no-host-stage2-post",
        ]
    )
    scfg = eval_search_tpu.SearchEvalConfig.from_namespace(parsed)
    scfg.validate()
    assert scfg.guard_mode == "sparta_ev"
    assert abs(scfg.sparta_dq_min - 0.018) < 1.0e-7
    assert abs(scfg.sparta_dq_min_tactical - 0.011) < 1.0e-7
    assert scfg.tactical_only is True
    assert scfg.open_leaf_mode == "vgrp_only"
    assert scfg.oracle_belief is True
    assert scfg.rao_blackwell_ply0_dealin is True
    assert scfg.compact_active_lanes is False
    assert scfg.host_stage2_post is False


def test_s1_opd_p0_1_guard_reject_reverts_sigma_star_and_w_surp() -> None:
    """Verify OPD-P0-1: guard-rejected overrides revert sigma_star==pi & w_surp==0 (JAX & NumPy)."""
    k_w = 16
    w = jnp.full((3, k_w), 1.0 / k_w, dtype=jnp.float32)
    ones = jnp.ones((3,), dtype=jnp.float32)
    lc = np.array([3, 3, 3], dtype=np.int32)
    desc = np.zeros((3, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc[:, :, DESC_COL_KIND] = KIND_DISCARD
    for s_i in range(3):
        desc[:, s_i, DESC_COL_PRIMARY_FACE] = s_i * 5

    lg = np.full((3, MAX_ACTIONS_BK), -30.0, dtype=np.float32)
    # Row 0: low-prior candidate pi=0.03 < guard_min_pi=0.08 -> guard REJECTS in both modes!
    lg[0, :3] = [math.log(0.95), math.log(0.03), math.log(0.02)]
    # Row 1: strong clean override pi=0.35 -> guard ACCEPTS in both modes!
    lg[1, :3] = [math.log(0.55), math.log(0.35), math.log(0.10)]
    # Row 2: no override (Q == 0) -> prior_best kept, not guard-rejected.
    lg[2, :3] = [math.log(0.60), math.log(0.30), math.log(0.10)]

    q0 = np.zeros((3, k_w, MAX_ACTIONS_BK), dtype=np.float32)
    q0[0, :, 1] = 0.50
    q0[1, :, 1] = 0.45

    valid_m = np.arange(MAX_ACTIONS_BK, dtype=np.int32)[None, :] < lc[:, None]
    _, pi_ref = eval_search_tpu._masked_log_softmax_probs_np(lg, valid_m)

    for sparta_mode in (False, True):
        tgt = compute_purified_search_target(
            jnp.asarray(lg),
            jnp.asarray(lc),
            jnp.asarray(q0),
            w,
            ones,
            ones,
            eq_logits=jnp.asarray(lg),
            desc_bk=jnp.asarray(desc),
            tau_opd=0.035,
            beta_eq=0.0,
            c_q=0.90,
            welch_z0=0.85,
            sigma_epi=0.006,
            enable_safety_guard=True,
            guard_z_min=1.50,
            guard_min_pi=0.08,
            sparta_ev_mode=sparta_mode,
            sparta_dq_min=0.015,
        )
        np_out = eval_search_tpu._run_stage2_post_np(
            lg,
            lc,
            q0,
            np.asarray(w),
            np.asarray(ones),
            np.asarray(ones),
            eq_logits=lg,
            desc_bk=desc,
            tau_opd=0.035,
            beta_eq=0.0,
            c_q=0.90,
            welch_z0=0.85,
            sigma_epi=0.006,
            enable_safety_guard=True,
            guard_z_min=1.50,
            guard_min_pi=0.08,
            sparta_ev_mode=sparta_mode,
            sparta_dq_min=0.015,
        )
        # Row 0 rejected: sigma_star == pi_act_ok, w_surp == 0.0, guard_rejected == True, override == False.
        assert bool(tgt.guard_rejected[0]) and not bool(tgt.override_mask[0])
        assert int(tgt.best_idx[0]) == 0
        assert np.allclose(np.asarray(tgt.sigma_star[0]), pi_ref[0], atol=1.0e-6)
        assert float(tgt.w_surp[0]) == 0.0 and abs(float(tgt.dq_gain[0])) < 1.0e-6
        # Row 1 accepted: override_mask == True, guard_rejected == False, w_surp > 0, dq_gain ~ 0.45.
        assert bool(tgt.override_mask[1]) and not bool(tgt.guard_rejected[1])
        assert int(tgt.best_idx[1]) == 1 and float(tgt.w_surp[1]) > 0.25
        assert abs(float(tgt.dq_gain[1]) - 0.45) < 1.0e-5
        # Row 2 non-override: guard_rejected == False, override_mask == False.
        assert not bool(tgt.guard_rejected[2]) and not bool(tgt.override_mask[2])
        # Exact JAX <-> NumPy parity.
        assert np.array_equal(np.asarray(tgt.guard_rejected), np_out["guard_rejected"])
        assert np.array_equal(np.asarray(tgt.override_mask), np_out["override_mask"])
        assert np.allclose(np.asarray(tgt.sigma_star), np_out["sigma_star"], atol=1.0e-6)
        assert np.allclose(np.asarray(tgt.w_surp), np_out["w_surp"], atol=1.0e-6)
        assert np.allclose(np.asarray(tgt.dq_gain), np_out["dq_gain"], atol=1.0e-6)


def test_s1_shift_invariant_completed_q_and_skip_stage1() -> None:
    """Verify shift-invariant q_unr=v_s_bar (q_center==0 outside S, +C invariance) & --skip-stage1-privq."""
    k_w = 16
    g_sz = 3
    lc = np.array([5, 6, 4], dtype=np.int32)
    lg = np.full((g_sz, MAX_ACTIONS_BK), -30.0, dtype=np.float32)
    lg[0, :5] = [math.log(0.45), math.log(0.30), math.log(0.15), math.log(0.06), math.log(0.04)]
    lg[1, :6] = [
        math.log(0.50),
        math.log(0.25),
        math.log(0.10),
        math.log(0.07),
        math.log(0.05),
        math.log(0.03),
    ]
    lg[2, :4] = [math.log(0.40), math.log(0.35), math.log(0.15), math.log(0.10)]
    sl = np.zeros((g_sz, MAX_ACTIONS_BK), dtype=np.bool_)
    sl[:, :2] = True  # Only slots 0 and 1 searched; slots 2..lc-1 unsearched!

    rng = np.random.default_rng(722)
    u_base = np.zeros((g_sz, k_w, MAX_ACTIONS_BK), dtype=np.float32)
    u_base[:, :, :2] = rng.normal(loc=0.10, scale=0.15, size=(g_sz, k_w, 2)).astype(np.float32)
    u_base[0, :, 1] += 0.12
    q0_zero = np.zeros_like(u_base)
    w = jnp.full((g_sz, k_w), 1.0 / k_w, dtype=jnp.float32)
    ones = jnp.ones((g_sz,), dtype=jnp.float32)

    valid_m = np.arange(MAX_ACTIONS_BK, dtype=np.int32)[None, :] < lc[:, None]
    _, pi_canon = eval_search_tpu._masked_log_softmax_probs_np(lg, valid_m)

    t_base = compute_purified_search_target(
        jnp.asarray(lg),
        jnp.asarray(lc),
        jnp.asarray(q0_zero),
        w,
        ones,
        ones,
        shortlist_mask=jnp.asarray(sl),
        u_leaf=jnp.asarray(u_base),
        beta_eq=0.0,
        tau_opd=0.035,
        c_q=0.90,
        mfmc_gamma_max=0.0,
        sparta_ev_mode=True,
        skip_stage1_privq=True,
    )
    np_base = eval_search_tpu._run_stage2_post_np(
        lg,
        lc,
        q0_zero,
        np.asarray(w),
        np.asarray(ones),
        np.asarray(ones),
        shortlist_mask=sl,
        u_leaf=u_base,
        beta_eq=0.0,
        tau_opd=0.035,
        c_q=0.90,
        mfmc_gamma_max=0.0,
        sparta_ev_mode=True,
        skip_stage1_privq=True,
    )
    assert np.allclose(np.asarray(t_base.sigma_star), np_base["sigma_star"], atol=1.0e-6)
    assert float(np.min(np.asarray(t_base.delta_jensen))) >= -1.0e-6

    # Check q_center(a not in S) == 0.0 identically for every legal unsearched slot!
    q_comp = np.asarray(t_base.q_completed)
    q_center = q_comp - np.sum(pi_canon * q_comp, axis=-1, keepdims=True)
    unsearched = valid_m & (~sl)
    assert float(np.max(np.abs(q_center[unsearched]))) < 1.0e-6, (
        f"Unsearched q_center must be 0.0, got max={float(np.max(np.abs(q_center[unsearched]))):.3e}"
    )

    # Exact shift invariance across 1st..4th place (+0.85 and -1.30 shifts)!
    for shift_c in (0.85, -1.30):
        u_shifted = u_base + np.float32(shift_c)
        t_sh = compute_purified_search_target(
            jnp.asarray(lg),
            jnp.asarray(lc),
            jnp.asarray(q0_zero),
            w,
            ones,
            ones,
            shortlist_mask=jnp.asarray(sl),
            u_leaf=jnp.asarray(u_shifted),
            beta_eq=0.0,
            tau_opd=0.035,
            c_q=0.90,
            mfmc_gamma_max=0.0,
            sparta_ev_mode=True,
            skip_stage1_privq=True,
        )
        np_sh = eval_search_tpu._run_stage2_post_np(
            lg,
            lc,
            q0_zero,
            np.asarray(w),
            np.asarray(ones),
            np.asarray(ones),
            shortlist_mask=sl,
            u_leaf=u_shifted,
            beta_eq=0.0,
            tau_opd=0.035,
            c_q=0.90,
            mfmc_gamma_max=0.0,
            sparta_ev_mode=True,
            skip_stage1_privq=True,
        )
        assert (
            float(np.max(np.abs(np.asarray(t_sh.sigma_star) - np.asarray(t_base.sigma_star))))
            < 1.0e-6
        )
        assert float(np.max(np.abs(np_sh["sigma_star"] - np_base["sigma_star"]))) < 1.0e-6
        assert (
            float(np.max(np.abs(np.asarray(t_sh.delta_jensen) - np.asarray(t_base.delta_jensen))))
            < 1.0e-5
        )

    # Verify --skip-stage1-privq coordinator bypasses Stage-1 PrivQ (0 calls) and escalates straight to S2.
    s1_calls = [0]
    s2_calls = [0]

    class _SkipS1Pool:
        def sample_worlds(
            self, game_indices: np.ndarray, k_worlds: int, **_: Any
        ) -> dict[str, np.ndarray]:
            gn = int(game_indices.shape[0])
            return {
                "priv_extra": np.zeros((gn, k_worlds, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.float32),
                "world_valid": np.ones((gn, k_worlds), dtype=np.uint8),
                "log_lik_delta": np.zeros((gn, k_worlds), dtype=np.float32),
            }

        def rollout_shortlist(
            self,
            game_indices: np.ndarray,
            shortlist_mask: np.ndarray,
            k_worlds: int,
            _: int,
            **__: Any,
        ) -> dict[str, np.ndarray]:
            del shortlist_mask
            s2_calls[0] += 1
            gn = int(game_indices.shape[0])
            u = np.zeros((gn, k_worlds, MAX_ACTIONS_BK), dtype=np.float32)
            u[:, :, 1] = 0.25
            return {"u_leaf": u}

    cfg_sk = eval_search_tpu.SearchEvalConfig(
        search_mode="design_c_2stage",
        cand_ckpt="__syn__",
        privq_ckpt="",
        open_leaf_mode="vpub_actor",
        skip_stage1_privq=True,
        beta_mag=0.0,
        tau=0.0,
        k1_worlds=4,
        k_worlds=4,
        wave_size=8,
        guard_mode="sparta_ev",
    )
    cfg_sk.validate()
    coord_sk = eval_search_tpu.DesignCSearchCoordinator(
        cfg_sk,
        actor_forward_fn=lambda tok_in, *_: {
            "action_logits": np.tile(
                np.array([[0.3, 0.1, -0.5] + [-20.0] * 29], dtype=np.float32), (tok_in.shape[0], 1)
            )
        },
        stage1_privq_fn=lambda *_: s1_calls.__setitem__(0, s1_calls[0] + 1),
        search_pool=_SkipS1Pool(),
    )
    tok_sk = np.zeros((2, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.float32)
    desc_sk = np.zeros((2, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc_sk[:, :, DESC_COL_KIND] = KIND_DISCARD
    for si in range(3):
        desc_sk[:, si, DESC_COL_PRIMARY_FACE] = si * 4
    acts_sk = coord_sk.select_actions(
        tok_sk,
        np.zeros((2, MAX_EVENTS), dtype=np.uint32),
        np.zeros((2,), dtype=np.int32),
        desc_sk,
        np.array([3, 3], dtype=np.int32),
    )
    assert s1_calls[0] == 0 and s2_calls[0] == 1
    assert np.array_equal(acts_sk, np.array([1, 1], dtype=np.int32))
    assert coord_sk.telemetry.tier1_resolved_turns == 0 and coord_sk.telemetry.stage2_turns == 2


def test_s1_pathb_p1_1_p1_2_p0_3_vpub_vgrp_infonce_and_opd_shards() -> None:
    """Verify PathB-P1-1, P1-2, P0-3, C4 vpub_actor, vgrp_only guard, C1 InfoNCE, & S3 OPD shards."""
    from hydra3_tpu.search_opd_tpu import TOK_MATCH_COL_MAX_OPP_MELDS

    # 1. PathB-P1-1: 2+ opp melds, p_call in [0.05, 0.95], late-wall slam-dunk cap & lw==0 exempt.
    lg, lc, desc, tok = _base_turn_batch(6)
    for r_i in range(6):
        desc[r_i, :, DESC_COL_PRIMARY_FACE] = np.arange(MAX_ACTIONS_BK, dtype=np.int8) % 34
    tok[:, TOK_MATCH_ROW, TOK_MATCH_COL_LIVE_WALL] = 40.0 / 70.0
    # Row 0: 2 opp open melds (col 100 = 0.50 > 0.375) with not_slam_dunk -> True
    tok[0, TOK_MATCH_ROW, TOK_MATCH_COL_MAX_OPP_MELDS] = 0.50
    # Row 1: 1 opp open meld (col 100 = 0.25 <= 0.375) quiet E1 -> False
    tok[1, TOK_MATCH_ROW, TOK_MATCH_COL_MAX_OPP_MELDS] = 0.25
    # Row 2: Contested call with margin 2.0 (p_call ~ 0.119 in [0.05, 0.95]) -> True!
    lc[2] = 2
    desc[2, 0, DESC_COL_KIND], desc[2, 1, DESC_COL_KIND] = KIND_PASS, KIND_CHI
    lg[2, 0], lg[2, 1] = 2.0, 0.0
    # Row 3: Late wall lw=10 with slam-dunk p1 ~ 0.99 >= 0.96 -> False (capped!)
    lg[3, 0] = 6.0
    tok[3, TOK_MATCH_ROW, TOK_MATCH_COL_LIVE_WALL] = 10.0 / 70.0
    # Row 4: Exact Haitei lw==0 with slam-dunk p1 ~ 0.99 >= 0.96 -> True (exempt!)
    lg[4, 0] = 6.0
    tok[4, TOK_MATCH_ROW, TOK_MATCH_COL_LIVE_WALL] = 0.0
    tok[4, TOK_MATCH_ROW, TOK_MATCH_COL_LIVE_WALL_LT4] = 1.0
    # Row 5: 2 opp melds with slam-dunk p1 ~ 0.99 >= 0.96 -> False
    lg[5, 0] = 6.0
    tok[5, TOK_MATCH_ROW, TOK_MATCH_COL_MAX_OPP_MELDS] = 0.50

    exp_p11 = np.array([True, False, True, False, True, False], dtype=np.bool_)
    got_p11_j = np.asarray(
        compute_hard_turn_mask(
            jnp.asarray(lg),
            jnp.asarray(lc),
            jnp.asarray(desc),
            jnp.asarray(tok),
            1.15,
            tactical_only=True,
        )
    )
    got_p11_n, _, _, _, _, _ = eval_search_tpu._stage0_flags_and_hard_mask_np(
        lg, lc, desc, tok, margin_thr=1.15, tactical_only=True
    )
    assert np.array_equal(got_p11_j, exp_p11), f"P1-1 JAX={got_p11_j} exp={exp_p11}"
    assert np.array_equal(got_p11_n, exp_p11), f"P1-1 NumPy={got_p11_n} exp={exp_p11}"

    # 2. PathB-P1-2: sparta_ev_mode ok_kan & hero_top2_south tighter deal-in guard (JAX == NumPy).
    k_w = 8
    w4 = jnp.full((4, k_w), 1.0 / k_w, dtype=jnp.float32)
    o4 = jnp.ones((4,), dtype=jnp.float32)
    lc4 = np.full((4,), 3, dtype=np.int32)
    desc4 = np.zeros((4, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc4[:, :, DESC_COL_KIND] = KIND_DISCARD
    for si in range(3):
        desc4[:, si, DESC_COL_PRIMARY_FACE] = si * 4
    # Row 0: Ankan with pi=0.20 < guard_kan_min_pi=0.30, dq=0.05 -> REJECT!
    desc4[0, 1, DESC_COL_KIND] = KIND_ANKAN
    # Row 1: Ankan with pi=0.38 >= 0.30, dq=0.020 < 2*0.015=0.030 -> REJECT!
    desc4[1, 1, DESC_COL_KIND] = KIND_ANKAN
    # Row 2: Discard with di_cand - di_pri = 0.015, hero_top2_south=True (> 0.01 threshold) & dq=0.020 < 0.030 -> REJECT!
    # Row 3: Same discard with di_cand - di_pri = 0.015, hero_top2_south=False (<= 0.02 threshold) & dq=0.020 -> ACCEPT!
    lg4 = np.full((4, MAX_ACTIONS_BK), -30.0, dtype=np.float32)
    lg4[0, :3] = [math.log(0.75), math.log(0.20), math.log(0.05)]
    lg4[1, :3] = [math.log(0.55), math.log(0.38), math.log(0.07)]
    lg4[2, :3] = [math.log(0.55), math.log(0.38), math.log(0.07)]
    lg4[3, :3] = [math.log(0.55), math.log(0.38), math.log(0.07)]
    q4 = np.zeros((4, k_w, MAX_ACTIONS_BK), dtype=np.float32)
    q4[0, :, 1] = 0.050
    q4[1, :, 1] = 0.020
    q4[2, :, 1] = 0.020
    q4[3, :, 1] = 0.020
    di4 = np.zeros((4, MAX_ACTIONS_BK), dtype=np.float32)
    di4[2, 0], di4[2, 1] = 0.020, 0.035
    di4[3, 0], di4[3, 1] = 0.020, 0.035
    top2_4 = np.array([False, False, True, False], dtype=np.bool_)

    t_p12 = compute_purified_search_target(
        jnp.asarray(lg4),
        jnp.asarray(lc4),
        jnp.asarray(q4),
        w4,
        o4,
        o4,
        desc_bk=jnp.asarray(desc4),
        dealin_probs_bk=jnp.asarray(di4),
        hero_top2_south=jnp.asarray(top2_4),
        tau_opd=0.02,
        beta_eq=0.0,
        c_q=1.0,
        sparta_ev_mode=True,
        sparta_dq_min=0.015,
    )
    n_p12 = eval_search_tpu._run_stage2_post_np(
        lg4,
        lc4,
        q4,
        np.asarray(w4),
        np.asarray(o4),
        np.asarray(o4),
        desc_bk=desc4,
        dealin_probs_bk=di4,
        hero_top2_south=top2_4,
        tau_opd=0.02,
        beta_eq=0.0,
        c_q=1.0,
        sparta_ev_mode=True,
        sparta_dq_min=0.015,
    )
    assert np.array_equal(np.asarray(t_p12.best_idx), np.array([0, 0, 0, 1], dtype=np.int32))
    assert np.array_equal(np.asarray(t_p12.best_idx), n_p12["best_action"])
    assert np.allclose(np.asarray(t_p12.sigma_star), n_p12["sigma_star"], atol=1.0e-6)

    # 3. PathB-P0-3: _resolve_s2_buckets includes (64, 128, ...), _plan_s2_subwaves keeps 1920 as 1 wave,
    #    shortlist_slot3_min_pi decoupled from guard_min_pi.
    bks = eval_search_tpu._resolve_s2_buckets(2048)
    assert bks[:2] == (64, 128) and bks[-1] == 2048
    plan_1920 = eval_search_tpu._plan_s2_subwaves(10, 192, 2048, bks)
    assert len(plan_1920) == 1 and plan_1920[0][1] == 2048 and int(plan_1920[0][0].size) == 10

    cfg_sl3 = eval_search_tpu.SearchEvalConfig(
        cand_ckpt="__syn__",
        privq_ckpt="__syn__",
        guard_min_pi=0.03,
        shortlist_slot3_min_pi=0.10,
        shortlist_m=3,
        dynamic_shortlist_m=True,
        k1_worlds=4,
        k_worlds=4,
        wave_size=8,
        beta_mag=0.0,
    )
    coord_sl3 = eval_search_tpu.DesignCSearchCoordinator(
        cfg_sl3, actor_forward_fn=lambda *_: {"action_logits": np.zeros((1, 32), np.float32)}
    )
    lg_sl3 = np.full((1, MAX_ACTIONS_BK), -30.0, dtype=np.float32)
    lg_sl3[0, :4] = [math.log(0.70), math.log(0.20), math.log(0.06), math.log(0.04)]
    sl3_m = coord_sl3._build_shortlist_mask(
        lg_sl3,
        np.zeros((1, MAX_ACTIONS_BK), dtype=np.float32),
        np.array([4], dtype=np.int32),
        np.zeros((1, MAX_ACTIONS_BK), dtype=np.bool_),
    )
    assert int(np.sum(sl3_m[0])) == 2, (
        "pi=0.06 < shortlist_slot3_min_pi=0.10 must stay m=2 despite guard_min_pi=0.03"
    )

    # 4. PathB-P0-1 + Path C4: vgrp_only raises RuntimeError without vgrp_oracle; vpub_actor aligns
    #    via skip_hero_turn=True and indexes exact rel_seat = (root_seat - actor_seat) & 3.
    class _VpubMockSp:
        def __init__(self) -> None:
            self.batch_size = 64
            self.skip_hero_calls = 0
            self.vgrp_calls = 0
            self._v = [
                {
                    "tok_pub_u16": np.zeros((64, 39, 128), dtype=np.uint16),
                    "events_u32": np.zeros((64, 72), dtype=np.uint32),
                    "event_lens": np.zeros((64,), dtype=np.int32),
                    "desc_bk": np.zeros((64, 32, 16), dtype=np.int8),
                    "legal_counts": np.ones((64,), dtype=np.int32),
                    "root_seat": np.array([2, 2, 2, 2] + [0] * 60, dtype=np.int32),
                    "actor_seat": np.array([1, 2, 0, 3] + [0] * 60, dtype=np.int32),
                    "active": np.array([1, 1, 1, 1] + [0] * 60, dtype=np.uint8),
                    "latched": np.zeros((64,), dtype=np.uint8),
                    "leaf_util": np.zeros((64,), dtype=np.float32),
                }
            ] * 2

        def load_stage2_wave(self, slot_id: int, *_: Any, **__: Any) -> int:
            sv = self._v[slot_id]
            sv["active"][:4] = 1
            sv["actor_seat"][:4] = [1, 2, 0, 3]
            return 4

        def step_wave(
            self, slot_id: int, acts: np.ndarray, *, skip_hero_turn: bool = False, **__: Any
        ) -> int:
            del acts
            sv = self._v[slot_id]
            if skip_hero_turn:
                self.skip_hero_calls += 1
                # Advance opponent lanes 0 & 2 to Hero seat 2; leave lane 3 on seat 3 (residual <0.5% test!).
                sv["actor_seat"][0] = 2
                sv["actor_seat"][2] = 2
            return int(np.sum(sv["active"][:4]))

        def eval_open_leaves_vgrp(self, slot_id: int, **_: Any) -> None:
            self.vgrp_calls += 1
            self._v[slot_id]["leaf_util"][:4] = 0.123

        def get_slot_views(self, slot_id: int) -> dict[str, np.ndarray]:
            return self._v[slot_id]

    sp_vp = _VpubMockSp()
    ad_vgrp_none = eval_search_tpu.NativeBeliefSearchAdapter(
        mext=None,
        eval_pool=None,
        search_pool_cpp=sp_vp,
        stage2_actor_fn=lambda _p, tok, *_: jnp.zeros((tok.shape[0],), dtype=jnp.int32),
        actor_params={},
        payoff=np.array([1.0, 0.5, -0.5, -1.0], dtype=np.float32),
        sharding=None,
        s2_cap=64,
        s2_buckets=(64,),
        vgrp_oracle=None,
        open_leaf_mode="vgrp_only",
    )
    ad_vgrp_none._last_worlds[0] = (
        b"sb",
        np.zeros((2, 4, 37), dtype=np.uint8),
        np.ones((2,), dtype=np.uint8),
        np.arange(32, dtype=np.int32),
    )
    sl_1 = np.zeros((1, 32), dtype=np.bool_)
    sl_1[0, :2] = True
    try:
        ad_vgrp_none.rollout_shortlist(np.array([0], dtype=np.int32), sl_1, 2, 1)
        raise AssertionError("vgrp_only with vgrp_oracle=None must raise RuntimeError")
    except RuntimeError:
        pass
    ad_vgrp_none.vgrp_oracle = object()
    r_vgrp = ad_vgrp_none.rollout_shortlist(np.array([0], dtype=np.int32), sl_1, 2, 1)
    assert sp_vp.vgrp_calls == 1 and np.allclose(r_vgrp["u_leaf"][0, :, :2], 0.123, atol=1.0e-5)

    # Path C4 vpub_actor: u_4seats returns [0.1, 0.2, 0.3, 0.4]; lanes 0,1,2 have rel_seat=0 -> 0.1,
    # lane 3 has root_seat=2, actor_seat=3 -> rel_seat=(2-3)&3 = 3 -> 0.4!
    ad_vpub = eval_search_tpu.NativeBeliefSearchAdapter(
        mext=None,
        eval_pool=None,
        search_pool_cpp=sp_vp,
        stage2_actor_fn=lambda _p, tok, *_: jnp.zeros((tok.shape[0],), dtype=jnp.int32),
        stage2_vpub_fn=lambda _p, tok, *_: jnp.broadcast_to(
            jnp.array([[0.1, 0.2, 0.3, 0.4]], dtype=jnp.float32), (tok.shape[0], 4)
        ),
        actor_params={},
        vpub_params={},
        payoff=np.array([1.0, 0.5, -0.5, -1.0], dtype=np.float32),
        sharding=None,
        s2_cap=64,
        s2_buckets=(64,),
        open_leaf_mode="vpub_actor",
    )
    ad_vpub._last_worlds[0] = ad_vgrp_none._last_worlds[0]
    r_vp = ad_vpub.rollout_shortlist(np.array([0], dtype=np.int32), sl_1, 2, 1)
    assert sp_vp.skip_hero_calls >= 1
    assert np.allclose(r_vp["u_leaf"][0, :, 0], [0.1, 0.1], atol=1.0e-5)
    assert np.allclose(r_vp["u_leaf"][0, :, 1], [0.1, 0.4], atol=1.0e-5)

    # 5. Path C1 InfoNCE systematic resampling + OPD-P1-8 21m vgrp auto-detect.
    w_prop = np.arange(2 * 16 * 4 * 37, dtype=np.uint8).reshape(2, 16, 4, 37)
    wv_prop = np.ones((2, 16), dtype=np.uint8)
    wv_prop[0, 0] = 0  # invalid world with huge score must NEVER be selected!
    sc_prop = np.zeros((2, 16), dtype=np.float32)
    sc_prop[0, 0] = 999.0
    sc_prop[0, 7] = 20.0
    w_res, wv_res, ll_res, ess_ic = eval_search_tpu._infonce_systematic_resample_np(
        w_prop, wv_prop, sc_prop, k_out=4, temp=1.0, seed=42
    )
    assert w_res.shape == (2, 4, 4, 37) and np.all(wv_res == 1) and np.all(ll_res == 0.0)
    assert np.array_equal(w_res[0, 0], w_prop[0, 7])
    assert 0.0 < float(ess_ic[0]) < 0.25 and abs(float(ess_ic[1]) - 1.0) < 1.0e-5
    vgrp_21m = eval_search_tpu._resolve_vgrp_ckpt_path("", "21m")
    if (_REPO_ROOT / "v7" / "v7.2" / "assets" / "vgrp_h3grp2_v2_21m_s1.bin").is_file():
        assert vgrp_21m.endswith("vgrp_h3grp2_v2_21m_s1.bin")

    # 6. S3 OpdShardWriter atomic .npz shard creation + exact 12-key schema & shapes.
    with tempfile.TemporaryDirectory() as td:
        writer = eval_search_tpu.OpdShardWriter(td, shard_size=3)
        for batch_i in range(2):
            n_b = 2
            writer.append(
                tok_pub_128=np.full((n_b, SEQ_LEN, PUBLIC_WIRE_WIDTH), float(batch_i), np.float32),
                events_u32=np.zeros((n_b, MAX_EVENTS), dtype=np.uint32),
                event_lens=np.full((n_b,), 5, dtype=np.int32),
                desc_bk=np.zeros((n_b, MAX_ACTIONS_BK, 16), dtype=np.int8),
                legal_counts=np.full((n_b,), 4, dtype=np.int32),
                sigma_star=np.full((n_b, MAX_ACTIONS_BK), 0.25, dtype=np.float32),
                q_completed=np.zeros((n_b, MAX_ACTIONS_BK), dtype=np.float32),
                old_logits=np.zeros((n_b, MAX_ACTIONS_BK), dtype=np.float32),
                override_mask=np.array([True, False], dtype=np.bool_),
                dq_gain=np.array([0.05, 0.0], dtype=np.float32),
                gamma_purif=np.ones((n_b,), dtype=np.float32),
                delta_jensen=np.zeros((n_b,), dtype=np.float32),
            )
        writer.flush()
        assert writer.shards_written == 2 and writer.total_written == 4
        s0_path = Path(td) / "shard_0000.npz"
        s1_path = Path(td) / "shard_0001.npz"
        assert s0_path.is_file() and s1_path.is_file()
        with np.load(s0_path) as d0, np.load(s1_path) as d1:
            assert set(d0.files) == set(eval_search_tpu.OpdShardWriter.SHARD_KEYS)
            assert d0["tok_pub_u16"].shape == (3, SEQ_LEN, PUBLIC_WIRE_WIDTH)
            assert d0["tok_pub_u16"].dtype == np.uint16
            assert d0["events_u32"].shape == (3, MAX_EVENTS)
            assert d0["event_lens"].shape == (3,)
            assert d0["desc_bk"].shape == (3, MAX_ACTIONS_BK, 16)
            assert d0["legal_counts"].shape == (3,)
            assert d0["sigma_star"].shape == (3, MAX_ACTIONS_BK)
            assert d0["q_completed"].shape == (3, MAX_ACTIONS_BK)
            assert d0["old_logits"].shape == (3, MAX_ACTIONS_BK)
            assert d0["override_mask"].shape == (3,) and d0["override_mask"].dtype == np.bool_
            assert d0["dq_gain"].shape == (3,) and d0["gamma_purif"].shape == (3,)
            assert d0["delta_jensen"].shape == (3,)
            assert d1["tok_pub_u16"].shape == (1, SEQ_LEN, PUBLIC_WIRE_WIDTH)

    # 7. CLI parsing for all new S1 Track 2 flags.
    parsed_s1 = eval_search_tpu.build_arg_parser().parse_args(
        [
            "--cand-ckpt",
            "__syn__",
            "--opp-type",
            "mortal0308",
            "--open-leaf-mode",
            "vpub_actor",
            "--vpub-ckpt",
            "__vpub__",
            "--skip-stage1-privq",
            "--rollout-style-mode",
            "root",
            "--shortlist-slot3-min-pi",
            "0.09",
            "--infonce-rescorer-ckpt",
            "__ic__",
            "--k-prop",
            "192",
            "--infonce-temp",
            "0.85",
            "--dump-opd-shards-out",
            "/tmp/opd_shards_test",
            "--opd-shard-size",
            "4096",
            "--beta-mag",
            "0.0",
        ]
    )
    scfg_s1 = eval_search_tpu.SearchEvalConfig.from_namespace(parsed_s1)
    scfg_s1.validate()
    assert scfg_s1.open_leaf_mode == "vpub_actor" and scfg_s1.vpub_ckpt == "__vpub__"
    assert scfg_s1.skip_stage1_privq is True and scfg_s1.rollout_style_mode == "root"
    assert abs(scfg_s1.shortlist_slot3_min_pi - 0.09) < 1.0e-7
    assert scfg_s1.infonce_rescorer_ckpt == "__ic__" and scfg_s1.k_prop == 192
    assert abs(scfg_s1.infonce_temp - 0.85) < 1.0e-7
    assert scfg_s1.dump_opd_shards_out == "/tmp/opd_shards_test" and scfg_s1.opd_shard_size == 4096


def test_sol_fix1_infonce_bucket_pad_and_zero_eager_pad() -> None:
    """Verify Fix #1: InfoNCE pads w_ids to _INFONCE_G_BUCKETS before gather_enc_jit & skips eager pad."""
    valid_buckets = set(eval_search_tpu._INFONCE_G_BUCKETS)
    assert valid_buckets == {16, 32, 64, 128}
    assert eval_search_tpu._pick_infonce_g_bucket(1) == 16
    assert eval_search_tpu._pick_infonce_g_bucket(16) == 16
    assert eval_search_tpu._pick_infonce_g_bucket(17) == 32
    assert eval_search_tpu._pick_infonce_g_bucket(65) == 128

    seen_gather_shapes: list[int] = []
    orig_get_jits = eval_search_tpu._get_search_jits
    real_gather, real_gather_b2w, real_s1_post, real_s2_post = orig_get_jits()

    def _wrapped_gather(enc_all: jax.Array, w_ids: jax.Array) -> jax.Array:
        seen_gather_shapes.append(int(w_ids.shape[0]))
        return real_gather(enc_all, w_ids)

    def _mock_get_jits() -> tuple[Any, Any, Any, Any]:
        return _wrapped_gather, real_gather_b2w, real_s1_post, real_s2_post

    class _InfoNceMockPool:
        def __init__(self) -> None:
            self.bnet_sample_fn = None
            self.infonce_score_fn = lambda _p, enc, w: (
                jnp.sum(enc[:, 0, :1], axis=-1)
                + jnp.zeros((enc.shape[0], w.shape[1]), dtype=jnp.float32)
            )
            self.seen_enc_shapes: list[tuple[int, int]] = []

        def sample_worlds(
            self, game_indices: np.ndarray, k_worlds: int, **kw: Any
        ) -> dict[str, np.ndarray]:
            gn = int(game_indices.shape[0])
            enc = kw["encoded"]
            self.seen_enc_shapes.append((int(enc.shape[0]), int(kw["n_real"])))
            return {
                "priv_extra": np.zeros((gn, k_worlds, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.uint16),
                "world_valid": np.ones((gn, k_worlds), dtype=np.uint8),
                "log_lik_delta": np.zeros((gn, k_worlds), dtype=np.float32),
            }

        def rollout_shortlist(
            self,
            game_indices: np.ndarray,
            shortlist_mask: np.ndarray,
            k_worlds: int,
            _: int,
            **__: Any,
        ) -> dict[str, np.ndarray]:
            del shortlist_mask
            gn = int(game_indices.shape[0])
            u = np.zeros((gn, k_worlds, MAX_ACTIONS_BK), dtype=np.float32)
            u[:, :, 0] = 0.2
            return {"u_leaf": u}

    # Part A: skip_s1=True across dynamic n_hard counts (1, 3, 14, 17, 33, 65) + skip_s1=False.
    eval_search_tpu._get_search_jits = _mock_get_jits  # type: ignore[assignment]
    try:
        sp_ic = _InfoNceMockPool()
        cfg_sk = eval_search_tpu.SearchEvalConfig(
            search_mode="design_c_2stage",
            cand_ckpt="__syn__",
            privq_ckpt="",
            open_leaf_mode="vpub_actor",
            skip_stage1_privq=True,
            beta_mag=0.0,
            tau=0.0,
            k1_worlds=4,
            k_worlds=4,
            wave_size=8,
            guard_mode="sparta_ev",
        )
        coord_sk = eval_search_tpu.DesignCSearchCoordinator(
            cfg_sk,
            actor_forward_fn=lambda tok_in, *_: {
                "action_logits": np.tile(
                    np.array([[0.3, 0.2, -0.5] + [-20.0] * 29], dtype=np.float32),
                    (tok_in.shape[0], 1),
                ),
                "encoded": jnp.ones((int(tok_in.shape[0]), SEQ_LEN, 8), dtype=jnp.float32),
            },
            search_pool=sp_ic,
        )
        for n_h in (1, 3, 14, 17, 33, 65):
            tok_h = np.zeros((n_h, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.float32)
            desc_h = np.zeros((n_h, MAX_ACTIONS_BK, 16), dtype=np.int8)
            desc_h[:, :, DESC_COL_KIND] = KIND_DISCARD
            for si in range(3):
                desc_h[:, si, DESC_COL_PRIMARY_FACE] = si * 4
            coord_sk.select_actions(
                tok_h,
                np.zeros((n_h, MAX_EVENTS), dtype=np.uint32),
                np.zeros((n_h,), dtype=np.int32),
                desc_h,
                np.full((n_h,), 3, dtype=np.int32),
            )
        assert seen_gather_shapes == [16, 16, 16, 32, 64, 128], (
            f"Expected exact _INFONCE_G_BUCKETS shapes, got {seen_gather_shapes}"
        )
        assert all(s in valid_buckets for s in seen_gather_shapes)

        # Also check non-skip-s1 branch (_prep_cpu_wave) when g_wave=3 is NOT in _INFONCE_G_BUCKETS.
        seen_gather_shapes.clear()
        cfg_s1 = eval_search_tpu.SearchEvalConfig(
            search_mode="design_c_2stage",
            cand_ckpt="__syn__",
            privq_ckpt="__syn__",
            open_leaf_mode="vpub_actor",
            skip_stage1_privq=False,
            beta_mag=0.0,
            k1_worlds=4,
            k_worlds=4,
            wave_size=12,
        )
        coord_s1 = eval_search_tpu.DesignCSearchCoordinator(
            cfg_s1,
            actor_forward_fn=lambda tok_in, *_: {
                "action_logits": np.tile(
                    np.array([[0.3, 0.2, -0.5] + [-20.0] * 29], dtype=np.float32),
                    (tok_in.shape[0], 1),
                ),
                "encoded": jnp.ones((int(tok_in.shape[0]), SEQ_LEN, 8), dtype=jnp.float32),
            },
            stage1_privq_fn=lambda _p, tok_w, *_: jnp.zeros(
                (int(tok_w.shape[0]), 4, MAX_ACTIONS_BK), dtype=jnp.float32
            ),
            privq_params={},
            search_pool=sp_ic,
        )
        tok_3 = np.zeros((3, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.float32)
        desc_3 = np.zeros((3, MAX_ACTIONS_BK, 16), dtype=np.int8)
        desc_3[:, :, DESC_COL_KIND] = KIND_DISCARD
        coord_s1.select_actions(
            tok_3,
            np.zeros((3, MAX_EVENTS), dtype=np.uint32),
            np.zeros((3,), dtype=np.int32),
            desc_3,
            np.full((3,), 3, dtype=np.int32),
        )
        assert seen_gather_shapes == [16], f"Non-skip-s1 must pad to 16, got {seen_gather_shapes}"
    finally:
        eval_search_tpu._get_search_jits = orig_get_jits  # type: ignore[assignment]

    # Part B: _score_worlds_infonce passes pre-padded enc_dev directly (zero eager slice/repeat/concat).
    received_encs: list[Any] = []

    def _ic_score(_params: Any, e_in: jax.Array, w_in: jax.Array) -> jax.Array:
        received_encs.append(e_in)
        w_sum = jnp.sum(w_in.astype(jnp.float32), axis=(-2, -1)) * np.float32(1.0e-3)
        e_mean = jnp.mean(e_in, axis=(-2, -1))[:, None]
        return e_mean + w_sum

    ad_ic = eval_search_tpu.NativeBeliefSearchAdapter(
        mext=None,
        eval_pool=None,
        search_pool_cpp=object(),
        stage2_actor_fn=lambda *_: jnp.zeros((1,), dtype=jnp.int32),
        actor_params={},
        payoff=np.array([1.0, 0.5, -0.5, -1.0], dtype=np.float32),
        sharding=None,
        infonce_score_fn=_ic_score,
        infonce_params={},
        k_prop=8,
    )
    rng = np.random.default_rng(101)
    enc_real = rng.normal(size=(5, SEQ_LEN, 8)).astype(np.float32)
    enc_padded_np = np.concatenate([enc_real, np.repeat(enc_real[-1:], 11, axis=0)], axis=0)
    enc_padded_d = jax.device_put(enc_padded_np)
    enc_unpadded_d = jax.device_put(enc_real)
    w_prop = rng.integers(0, 4, size=(5, 8, 4, 37), dtype=np.uint8)

    sc_fast = ad_ic._score_worlds_infonce(enc_padded_d, w_prop, n_real=5)
    assert len(received_encs) == 1 and received_encs[0] is enc_padded_d, (
        "Pre-padded enc_dev must be passed directly with zero eager slice/repeat/concat"
    )
    sc_fallback = ad_ic._score_worlds_infonce(enc_unpadded_d, w_prop, n_real=5)
    assert len(received_encs) == 2 and received_encs[1] is not enc_unpadded_d
    assert np.allclose(sc_fast, sc_fallback, atol=1.0e-6)


def test_sol_fix2_ragged_stage2_wave_packing_and_paused_lanes() -> None:
    """Verify Fix #2: ragged packing <= 2 waves, bit-exact parity vs rect, and paused lanes skipped."""
    # Part A: _plan_s2_ragged_waves balancing checks.
    bks = eval_search_tpu._resolve_s2_buckets(2048)
    # 50 pairs, single style, k=32 (1600 lanes <= 2048) -> splits cleanly into 2x1024 ping-pong!
    w_lone = eval_search_tpu._plan_s2_ragged_waves(
        np.arange(50, dtype=np.int32) // 2,
        np.arange(50, dtype=np.int32) % 2,
        np.full((50,), 24, dtype=np.int32),
        np.zeros((50,), dtype=np.int32),
        32,
        2048,
        bks,
    )
    assert len(w_lone) == 2 and [w[3] for w in w_lone] == [1024, 1024]
    # 104 pairs across 2 styles (52 + 52) -> exact 2 balanced waves [2048, 2048]!
    w_two_st = eval_search_tpu._plan_s2_ragged_waves(
        np.arange(104, dtype=np.int32) // 2,
        np.arange(104, dtype=np.int32) % 2,
        np.where((np.arange(104) % 13) == 0, 32, 24).astype(np.int32),
        (np.arange(104, dtype=np.int32) % 2),
        32,
        2048,
        bks,
    )
    assert len(w_two_st) == 2 and [w[3] for w in w_two_st] == [2048, 2048]

    # Part B: End-to-end ragged vs rectangular rollout parity + paused-lane exclusion.
    class _DualMockSp:
        def __init__(self, cap: int, *, enable_ragged: bool) -> None:
            self.batch_size = cap
            self.n_loads = 0
            self.seen_indexed_checks: list[tuple[int, int]] = []
            self._slots = [self._make_slot(cap) for _ in range(2)]
            if not enable_ragged:
                # Hide ragged hooks on rectangular baseline instance.
                self._hide_ragged = True
            else:
                self._hide_ragged = False

        @staticmethod
        def _make_slot(cap: int) -> dict[str, Any]:
            return {
                "tok_pub_u16": np.zeros((cap, 39, 128), dtype=np.uint16),
                "events_u32": np.zeros((cap, 72), dtype=np.uint32),
                "event_lens": np.zeros((cap,), dtype=np.int32),
                "desc_bk": np.zeros((cap, 32, 16), dtype=np.int8),
                "legal_counts": np.full((cap,), 4, dtype=np.int32),
                "root_seat": np.zeros((cap,), dtype=np.int32),
                "actor_seat": np.zeros((cap,), dtype=np.int32),
                "active": np.zeros((cap,), dtype=np.uint8),
                "latched": np.zeros((cap,), dtype=np.uint8),
                "leaf_util": np.zeros((cap,), dtype=np.float32),
                "max_ply": np.zeros((cap,), dtype=np.int32),
                "ply_done": np.zeros((cap,), dtype=np.int32),
                "n_lanes": 0,
                "lane_sig": np.zeros((cap,), dtype=np.float32),
            }

        def __getattribute__(self, name: str) -> Any:
            if name in (
                "load_stage2_wave_ragged",
                "count_steppable_active",
            ) and object.__getattribute__(self, "_hide_ragged"):
                raise AttributeError(name)
            return object.__getattribute__(self, name)

        def _init_lane(
            self, sv: dict[str, Any], lane: int, root_id: int, cand_act: int, world_k: int, mp: int
        ) -> None:
            sv["active"][lane] = 1
            sv["latched"][lane] = 0
            sv["root_seat"][lane] = root_id & 3
            sv["actor_seat"][lane] = (root_id + 1) & 3
            sv["max_ply"][lane] = mp
            sv["ply_done"][lane] = 0
            sig = np.float32(root_id * 100.0 + cand_act * 1.0 + world_k * 0.1)
            sv["lane_sig"][lane] = sig
            sv["tok_pub_u16"][lane, 0, 0] = np.uint16(
                (root_id * 37 + cand_act * 7 + world_k) & 0xFFFF
            )
            sv["leaf_util"][lane] = sig

        def load_stage2_wave(
            self,
            slot: int,
            sb_list: list[bytes],
            worlds: np.ndarray,
            cands: np.ndarray,
            **_: Any,
        ) -> int:
            self.n_loads += 1
            sv = self._slots[slot]
            sv["active"][:] = 0
            sv["latched"][:] = 0
            sv["max_ply"][:] = 0
            sv["ply_done"][:] = 0
            g_n, m_n = int(cands.shape[0]), int(cands.shape[1])
            k_n = int(worlds.shape[1])
            sv["n_lanes"] = g_n * m_n * k_n
            act_cnt = 0
            for gi in range(g_n):
                rid = int(sb_list[gi].decode("ascii"))
                for ai in range(m_n):
                    ca = int(cands[gi, ai])
                    for ki in range(k_n):
                        lane = (gi * m_n + ai) * k_n + ki
                        if ca >= 0:
                            self._init_lane(sv, lane, rid, ca, ki, 0)
                            act_cnt += 1
            return act_cnt

        def load_stage2_wave_ragged(
            self,
            slot: int,
            sb_list: list[bytes],
            worlds: np.ndarray,
            pair_root_idx: np.ndarray,
            pair_cand_actions: np.ndarray,
            *,
            world_valid: np.ndarray | None = None,
            pair_max_ply: np.ndarray | None = None,
            wave_seed: int = 1,
            payoff: Any = None,
            active_bucket: int = 0,
        ) -> int:
            del world_valid, wave_seed, payoff, active_bucket
            self.n_loads += 1
            sv = self._slots[slot]
            sv["active"][:] = 0
            sv["latched"][:] = 0
            sv["max_ply"][:] = 0
            sv["ply_done"][:] = 0
            n_p = int(pair_root_idx.size)
            k_n = int(worlds.shape[1])
            sv["n_lanes"] = n_p * k_n
            act_cnt = 0
            for p_i in range(n_p):
                rid = int(sb_list[int(pair_root_idx[p_i])].decode("ascii"))
                ca = int(pair_cand_actions[p_i])
                mp = 0 if pair_max_ply is None else int(pair_max_ply[p_i])
                for ki in range(k_n):
                    lane = p_i * k_n + ki
                    self._init_lane(sv, lane, rid, ca, ki, mp)
                    act_cnt += 1
            return act_cnt

        def count_steppable_active(self, slot: int) -> int:
            sv = self._slots[slot]
            n_l = int(sv["n_lanes"])
            act = sv["active"][:n_l] > 0
            mp = sv["max_ply"][:n_l]
            pd = sv["ply_done"][:n_l]
            return int(np.sum(act & ((mp <= 0) | (pd < mp))))

        def pack_slot_flat_pub_u32(self, slot: int, bucket: int) -> np.ndarray:
            sv = self._slots[slot]
            out = np.zeros((bucket,), dtype=np.uint32)
            out[:bucket] = sv["tok_pub_u16"][:bucket, 0, 0].astype(np.uint32)
            return out

        def pack_slot_flat_pub_indexed_u32(
            self, slot: int, lane_idx: np.ndarray, bucket: int
        ) -> np.ndarray:
            sv = self._slots[slot]
            mp = sv["max_ply"][lane_idx]
            pd = sv["ply_done"][lane_idx]
            # During active rollout (count_steppable_active > 0), NO paused lane may be packed!
            if (not self._hide_ragged) and self.count_steppable_active(slot) > 0:
                paused_passed = int(np.sum((mp > 0) & (pd >= mp)))
                self.seen_indexed_checks.append((int(lane_idx.size), paused_passed))
            out = np.zeros((bucket,), dtype=np.uint32)
            n_s = int(lane_idx.size)
            out[:n_s] = sv["tok_pub_u16"][lane_idx, 0, 0].astype(np.uint32)
            return out

        def step_wave(
            self, slot: int, acts: np.ndarray, *, skip_hero_turn: bool = False, **__: Any
        ) -> int:
            sv = self._slots[slot]
            n_l = int(sv["n_lanes"])
            act_cnt = 0
            for lane in range(n_l):
                if sv["active"][lane] == 0:
                    continue
                if skip_hero_turn:
                    if sv["actor_seat"][lane] == sv["root_seat"][lane]:
                        act_cnt += 1
                        continue
                    sv["actor_seat"][lane] = (int(sv["actor_seat"][lane]) + 1) & 3
                    sv["leaf_util"][lane] += np.float32(0.01)
                    act_cnt += 1
                    continue
                mp = int(sv["max_ply"][lane])
                if mp > 0 and int(sv["ply_done"][lane]) >= mp:
                    # Paused lane stays active=1 for final V_pub evaluation!
                    act_cnt += 1
                    continue
                sv["ply_done"][lane] += 1
                sv["actor_seat"][lane] = (int(sv["actor_seat"][lane]) + 1) & 3
                sv["leaf_util"][lane] += np.float32(0.25 + 0.05 * int(acts[lane]))
                # Latch lane 0-world of even roots at ply 2 to exercise mixed latch + open!
                if sv["ply_done"][lane] == 2 and (int(sv["tok_pub_u16"][lane, 0, 0]) % 7 == 0):
                    sv["active"][lane] = 0
                    sv["latched"][lane] = 1
                else:
                    act_cnt += 1
            return act_cnt

        def get_slot_views(self, slot: int) -> dict[str, Any]:
            return self._slots[slot]

    # 12 roots with mixed m in {1, 2, 3} and mixed is_deep (rollout_depth=3, oo_depth=5), k=4.
    g_n, k_n = 12, 4
    sl_mix = np.zeros((g_n, 32), dtype=np.bool_)
    deep_m = np.zeros((g_n,), dtype=np.bool_)
    for gi in range(g_n):
        m_g = (gi % 3) + 1  # 1, 2, 3 mixed!
        sl_mix[gi, :m_g] = True
        deep_m[gi] = gi in (0, 1, 5, 10)  # mixed normal (d=3) & Oorasu deep (d=5) across m=1,2,3!

    bks_test = (64, 128, 256, 512)
    flat_actor_jits = {
        b: (lambda _p, flat_u32, _ban: (flat_u32 & jnp.uint32(3)).astype(jnp.int32))
        for b in bks_test
    }
    vpub_fn = lambda _p, tok, *_: jnp.broadcast_to(
        (tok[:, 0, 0].astype(jnp.float32) * np.float32(1.0e-4))[:, None]
        + jnp.array([[0.11, 0.22, 0.33, 0.44]], dtype=jnp.float32),
        (tok.shape[0], 4),
    )

    for use_styles in (False, True):
        sp_rag = _DualMockSp(512, enable_ragged=True)
        sp_rec = _DualMockSp(512, enable_ragged=False)
        style_ps = [{"s": 1}] if use_styles else []
        ad_rag = eval_search_tpu.NativeBeliefSearchAdapter(
            mext=None,
            eval_pool=None,
            search_pool_cpp=sp_rag,
            stage2_actor_fn=lambda _p, tok, *_: (tok[:, 0, 0] & 3).astype(jnp.int32),
            stage2_actor_flat_jits=flat_actor_jits,
            stage2_vpub_fn=vpub_fn,
            actor_params={"s": 0},
            style_actor_params=style_ps,
            rollout_style_mode="root",
            vpub_params={},
            payoff=np.array([1.0, 0.5, -0.5, -1.0], dtype=np.float32),
            sharding=None,
            s2_cap=512,
            s2_buckets=bks_test,
            open_leaf_mode="vpub_actor",
        )
        ad_rec = eval_search_tpu.NativeBeliefSearchAdapter(
            mext=None,
            eval_pool=None,
            search_pool_cpp=sp_rec,
            stage2_actor_fn=lambda _p, tok, *_: (tok[:, 0, 0] & 3).astype(jnp.int32),
            stage2_actor_flat_jits=flat_actor_jits,
            stage2_vpub_fn=vpub_fn,
            actor_params={"s": 0},
            style_actor_params=style_ps,
            rollout_style_mode="root",
            vpub_params={},
            payoff=np.array([1.0, 0.5, -0.5, -1.0], dtype=np.float32),
            sharding=None,
            s2_cap=512,
            s2_buckets=bks_test,
            open_leaf_mode="vpub_actor",
        )
        for gi in range(g_n):
            rec = (
                str(gi).encode("ascii"),
                np.zeros((k_n, 4, 37), dtype=np.uint8),
                np.ones((k_n,), dtype=np.uint8),
                np.arange(32, dtype=np.int32) + 10 * gi,
            )
            ad_rag._last_worlds[gi] = rec
            ad_rec._last_worlds[gi] = rec

        # Disable V_pub leaf override difference by using latched leaf_util via boot_fn == sv["leaf_util"]
        out_rag = ad_rag.rollout_shortlist(
            np.arange(g_n, dtype=np.int32),
            sl_mix,
            k_n,
            3,
            oorasu_rollout_depth=5,
            deep_root_mask=deep_m,
        )
        out_rec = ad_rec.rollout_shortlist(
            np.arange(g_n, dtype=np.int32),
            sl_mix,
            k_n,
            3,
            oorasu_rollout_depth=5,
            deep_root_mask=deep_m,
        )
        assert sp_rag.n_loads <= 2, f"Expected <= 2 ragged subwaves, got {sp_rag.n_loads}"
        assert sp_rec.n_loads >= 6, f"Expected >= 6 rect subwaves, got {sp_rec.n_loads}"
        assert np.array_equal(out_rag["u_leaf"], out_rec["u_leaf"]), (
            f"Ragged vs rect u_leaf mismatch (use_styles={use_styles})"
        )
        assert np.array_equal(out_rag["leaf_latched"], out_rec["leaf_latched"]), (
            f"Ragged vs rect leaf_latched mismatch (use_styles={use_styles})"
        )
        # Confirm indexed actor calls occurred during ply >= 3 and passed ZERO paused lanes!
        assert sp_rag.seen_indexed_checks, "Expected compacted/filtered indexed actor calls"
        assert all(paused == 0 for _, paused in sp_rag.seen_indexed_checks), (
            f"Paused lanes were redundantly passed to actor: {sp_rag.seen_indexed_checks}"
        )


def test_sol_fix4_async_vpub_cleanup_overlap_and_parity() -> None:
    """Verify Fix #4: async phase='cleanup' overlaps 2 slots & matches sync 3-ply V_pub bit-identically."""
    events: list[tuple[str, int]] = []

    class _OverlapCleanupSp:
        def __init__(self) -> None:
            self.batch_size = 64
            self._slots = [self._mk() for _ in range(2)]

        @staticmethod
        def _mk() -> dict[str, Any]:
            return {
                "tok_pub_u16": np.zeros((64, 39, 128), dtype=np.uint16),
                "events_u32": np.zeros((64, 72), dtype=np.uint32),
                "event_lens": np.zeros((64,), dtype=np.int32),
                "desc_bk": np.zeros((64, 32, 16), dtype=np.int8),
                "legal_counts": np.full((64,), 4, dtype=np.int32),
                "root_seat": np.zeros((64,), dtype=np.int32),
                "actor_seat": np.zeros((64,), dtype=np.int32),
                "active": np.zeros((64,), dtype=np.uint8),
                "latched": np.zeros((64,), dtype=np.uint8),
                "leaf_util": np.zeros((64,), dtype=np.float32),
                "n_lanes": 0,
            }

        def load_stage2_wave(
            self, slot: int, sb_list: list[bytes], worlds: np.ndarray, cands: np.ndarray, **_: Any
        ) -> int:
            sv = self._slots[slot]
            sv["active"][:] = 0
            sv["latched"][:] = 0
            g_n, m_n = int(cands.shape[0]), int(cands.shape[1])
            k_n = int(worlds.shape[1])
            n_l = g_n * m_n * k_n
            sv["n_lanes"] = n_l
            for lane in range(n_l):
                gi = lane // (m_n * k_n)
                rid = int(sb_list[gi].decode("ascii"))
                sv["active"][lane] = 1
                sv["root_seat"][lane] = 2
                # Lane % 4 == 0 starts 3 plies away, 1 starts 2 away, 2 starts 1 away, 3 at Hero.
                sv["actor_seat"][lane] = (2 + 1 + (lane % 4)) & 3
                sv["tok_pub_u16"][lane, 0, 0] = np.uint16(10 * rid + lane)
                sv["leaf_util"][lane] = np.float32(0.0)
            events.append(("load", slot))
            return n_l

        def pack_slot_flat_pub_indexed_u32(
            self, slot: int, lane_idx: np.ndarray, bucket: int
        ) -> np.ndarray:
            events.append(("pack_idx", slot))
            sv = self._slots[slot]
            out = np.zeros((bucket,), dtype=np.uint32)
            out[: int(lane_idx.size)] = sv["tok_pub_u16"][lane_idx, 0, 0].astype(np.uint32)
            return out

        def step_wave(
            self, slot: int, acts: np.ndarray, *, skip_hero_turn: bool = False, **__: Any
        ) -> int:
            sv = self._slots[slot]
            n_l = int(sv["n_lanes"])
            events.append(("step_cleanup" if skip_hero_turn else "step_actor", slot))
            act_cnt = 0
            for lane in range(n_l):
                if sv["active"][lane] == 0:
                    continue
                if skip_hero_turn and sv["actor_seat"][lane] == sv["root_seat"][lane]:
                    act_cnt += 1
                    continue
                sv["actor_seat"][lane] = (int(sv["actor_seat"][lane]) + 1) & 3
                sv["tok_pub_u16"][lane, 0, 0] = np.uint16(
                    int(sv["tok_pub_u16"][lane, 0, 0]) + int(acts[lane]) + 1
                )
                # Latch lane 0 on cleanup when it reaches seat 0 to test early latch during cleanup!
                if skip_hero_turn and lane == 0 and sv["actor_seat"][lane] == 0:
                    sv["active"][lane] = 0
                    sv["latched"][lane] = 1
                    sv["leaf_util"][lane] = np.float32(0.777)
                else:
                    act_cnt += 1
            return act_cnt

        def get_slot_views(self, slot: int) -> dict[str, Any]:
            return self._slots[slot]

    def _vpub_eval(_p: Any, flat_u32: jax.Array) -> jax.Array:
        base = flat_u32.astype(jnp.float32) * np.float32(1.0e-3)
        return base[:, None] + jnp.array([[0.1, 0.2, 0.3, 0.4]], dtype=jnp.float32)

    # 2 subwaves (root 0 has m=1, root 1 has m=2 -> Slot 0 & Slot 1 run concurrently!).
    sp_ov = _OverlapCleanupSp()
    ad_ov = eval_search_tpu.NativeBeliefSearchAdapter(
        mext=None,
        eval_pool=None,
        search_pool_cpp=sp_ov,
        stage2_actor_fn=lambda _p, tok, *_: jnp.ones((tok.shape[0],), dtype=jnp.int32),
        stage2_actor_flat_jits={64: lambda _p, fl, _b: jnp.ones((fl.shape[0],), dtype=jnp.int32)},
        stage2_vpub_flat_jits={64: _vpub_eval},
        actor_params={},
        vpub_params={},
        payoff=np.array([1.0, 0.5, -0.5, -1.0], dtype=np.float32),
        sharding=None,
        s2_cap=64,
        s2_buckets=(64,),
        open_leaf_mode="vpub_actor",
    )
    for gi in range(2):
        ad_ov._last_worlds[gi] = (
            str(gi).encode("ascii"),
            np.zeros((4, 4, 37), dtype=np.uint8),
            np.ones((4,), dtype=np.uint8),
            np.arange(32, dtype=np.int32),
        )
    sl_2 = np.zeros((2, 32), dtype=np.bool_)
    sl_2[0, 0] = True
    sl_2[1, :2] = True
    out_2slot = ad_ov.rollout_shortlist(np.array([0, 1], dtype=np.int32), sl_2, 4, 1)

    # Prove Slot 0 and Slot 1 interleaved during cleanup (Slot 1 stepped between Slot 0 cleanup steps)!
    c_steps = [slot for ev, slot in events if ev == "step_cleanup"]
    assert 0 in c_steps and 1 in c_steps, f"Expected both slots in cleanup, got {c_steps}"
    interleaved = any(c_steps[i] != c_steps[i + 1] for i in range(len(c_steps) - 1))
    assert interleaved, f"Cleanup plies must interleave across slots 0 & 1, got {c_steps}"

    # Bit-exact parity vs independent single-wave runs (equivalent to synchronous per-wave cleanup).
    for gi in range(2):
        sp_ref = _OverlapCleanupSp()
        ad_ref = eval_search_tpu.NativeBeliefSearchAdapter(
            mext=None,
            eval_pool=None,
            search_pool_cpp=sp_ref,
            stage2_actor_fn=lambda _p, tok, *_: jnp.ones((tok.shape[0],), dtype=jnp.int32),
            stage2_actor_flat_jits={
                64: lambda _p, fl, _b: jnp.ones((fl.shape[0],), dtype=jnp.int32)
            },
            stage2_vpub_flat_jits={64: _vpub_eval},
            actor_params={},
            vpub_params={},
            payoff=np.array([1.0, 0.5, -0.5, -1.0], dtype=np.float32),
            sharding=None,
            s2_cap=64,
            s2_buckets=(64,),
            open_leaf_mode="vpub_actor",
        )
        ad_ref._last_worlds[gi] = ad_ov._last_worlds[gi]
        out_single = ad_ref.rollout_shortlist(
            np.array([gi], dtype=np.int32), sl_2[gi : gi + 1], 4, 1
        )
        assert np.array_equal(out_2slot["u_leaf"][gi], out_single["u_leaf"][0])
        assert np.array_equal(out_2slot["leaf_latched"][gi], out_single["leaf_latched"][0])


def test_sol_fix5_zeros_ban_dev_single_device_put_parity() -> None:
    """Verify Fix #5: _zeros_ban_dev[bucket] uses single-array device_put & matches 2-array parity."""
    seen_ban_objs: list[Any] = []
    seen_puts: list[str] = []

    class _BanMockSp:
        def __init__(self) -> None:
            self.batch_size = 64
            self._sv = {
                "tok_pub_u16": np.zeros((64, 39, 128), dtype=np.uint16),
                "events_u32": np.zeros((64, 72), dtype=np.uint32),
                "event_lens": np.zeros((64,), dtype=np.int32),
                "desc_bk": np.zeros((64, 32, 16), dtype=np.int8),
                "legal_counts": np.full((64,), 4, dtype=np.int32),
                "root_seat": np.zeros((64,), dtype=np.int32),
                "actor_seat": np.zeros((64,), dtype=np.int32),
                "active": np.zeros((64,), dtype=np.uint8),
                "latched": np.zeros((64,), dtype=np.uint8),
                "leaf_util": np.zeros((64,), dtype=np.float32),
            }
            self._n_l = 0

        def load_stage2_wave(
            self, slot: int, sb_list: list[bytes], worlds: np.ndarray, cands: np.ndarray, **_: Any
        ) -> int:
            del slot, sb_list
            self._n_l = int(cands.shape[0]) * int(cands.shape[1]) * int(worlds.shape[1])
            self._sv["active"][:] = 0
            self._sv["active"][: self._n_l] = 1
            self._sv["latched"][:] = 0
            self._sv["root_seat"][: self._n_l] = 0
            self._sv["actor_seat"][: self._n_l] = 0
            self._sv["leaf_util"][: self._n_l] = 0.0
            return self._n_l

        def pack_slot_flat_pub_u32(self, slot: int, bucket: int) -> np.ndarray:
            del slot
            return np.arange(bucket, dtype=np.uint32)

        def step_wave(self, slot: int, acts: np.ndarray, **__: Any) -> int:
            del slot
            self._sv["leaf_util"][: self._n_l] += acts[: self._n_l].astype(np.float32) + np.float32(
                0.5
            )
            return self._n_l

        def encode_open_leaves_priv(self, slot: int) -> None:
            del slot

        def pack_slot_flat_boot_u32(self, slot: int, bucket: int) -> np.ndarray:
            del slot
            return np.zeros((bucket,), dtype=np.uint32)

        def get_slot_views(self, slot: int) -> dict[str, Any]:
            del slot
            return self._sv

    def _actor_flat(_p: Any, flat_d: jax.Array, ban_d: jax.Array) -> jax.Array:
        seen_ban_objs.append(ban_d)
        return jnp.where(ban_d, jnp.int32(2), jnp.int32(1))

    sp_b = _BanMockSp()
    ad_b = eval_search_tpu.NativeBeliefSearchAdapter(
        mext=None,
        eval_pool=None,
        search_pool_cpp=sp_b,
        stage2_actor_fn=lambda *_: jnp.ones((64,), dtype=jnp.int32),
        stage2_actor_flat_jits={64: _actor_flat},
        stage2_boot_flat_jits={64: lambda _p, fl: jnp.zeros((fl.shape[0],), dtype=jnp.float32)},
        actor_params={},
        privq_boot_params={},
        payoff=np.array([1.0, 0.5, -0.5, -1.0], dtype=np.float32),
        sharding=None,
        s2_cap=64,
        s2_buckets=(64,),
        open_leaf_mode="privq",
    )
    ad_b._last_worlds[0] = (
        b"sb",
        np.zeros((4, 4, 37), dtype=np.uint8),
        np.ones((4,), dtype=np.uint8),
        np.arange(32, dtype=np.int32),
    )
    sl_1 = np.zeros((1, 32), dtype=np.bool_)
    sl_1[0, :2] = True

    orig_device_put = jax.device_put

    def _spy_device_put(x: Any, *args: Any, **kwargs: Any) -> Any:
        seen_puts.append("tuple" if isinstance(x, tuple) else "single")
        return orig_device_put(x, *args, **kwargs)

    jax.device_put = _spy_device_put  # type: ignore[assignment]
    try:
        # 1. No Dama -> single-array device_put + reused device-resident _zeros_ban_dev[64].
        out_nodama = ad_b.rollout_shortlist(np.array([0], dtype=np.int32), sl_1, 4, 3)
        assert 64 in ad_b._zeros_ban_dev
        z_dev = ad_b._zeros_ban_dev[64]
        assert len(seen_ban_objs) == 3 and all(b is z_dev for b in seen_ban_objs)
        # 1 put for _zeros_ban_dev[64], 3 single puts for actor flat_u32, 1 single put for boot.
        assert all(p == "single" for p in seen_puts), f"Expected only single puts, got {seen_puts}"
        assert np.allclose(out_nodama["u_leaf"][0, :, :2], 0.0)

        # 2. With Dama on slot 0 (Hero turn) -> 2-array tuple device_put with ban_rii[lane]==True!
        seen_ban_objs.clear()
        seen_puts.clear()
        desc_d = np.zeros((1, 32, 16), dtype=np.int8)
        desc_d[0, 0, DESC_COL_KIND] = KIND_DISCARD
        desc_d[0, 0, DESC_COL_PRIMARY_FACE] = 5
        desc_d[0, 1, DESC_COL_KIND] = KIND_RIICHI_DISCARD
        desc_d[0, 1, DESC_COL_PRIMARY_FACE] = 5
        desc_d[0, 1, DESC_COL_DECLARE_RIICHI] = 1
        ad_b.rollout_shortlist(
            np.array([0], dtype=np.int32),
            sl_1,
            4,
            2,
            desc_bk=desc_d,
            legal_counts=np.array([2], dtype=np.int32),
        )
        assert len(seen_ban_objs) == 2
        assert all(b is not z_dev for b in seen_ban_objs)
        assert bool(np.all(np.asarray(seen_ban_objs[0])[:4]))
        assert not bool(np.any(np.asarray(seen_ban_objs[0])[4:]))
        assert seen_puts[:2] == ["tuple", "tuple"]
    finally:
        jax.device_put = orig_device_put  # type: ignore[assignment]


def test_pathb_v73_vpub_infonce_opd_shards_and_guards(tmp_path: Path | None = None) -> None:
    """Verify Hydra 7.3 (wire_version=7) Path-B CLI normalization, E2E eval, OPD shards, & guards."""
    from dataclasses import replace

    from hydra3_tpu.config import (
        CAND_FEAT_COLS_V73,
        MAX_EVENTS_V73,
        TOK_EXT_COLS_V73,
    )
    from hydra3_tpu.infonce_rescorer import (
        InfoNCERescorerConfig,
        init_infonce_rescorer_params,
        save_infonce_rescorer,
    )
    from hydra3_tpu.safetensors_io import save_safetensors_params

    def _expect_value_error(match: str, fn: Any) -> None:
        try:
            fn()
        except ValueError as exc:
            if match not in str(exc):
                raise AssertionError(
                    f"Expected ValueError containing {match!r}, got {str(exc)!r}"
                ) from exc
            return
        raise AssertionError(f"Expected ValueError containing {match!r}, but none was raised")

    def _run(root: Path) -> None:
        tables_cand = [
            Path(os.environ["MAHCU_TABLES_DIR"]) if os.environ.get("MAHCU_TABLES_DIR") else None,
            _REPO_ROOT / "mahcu" / "assets",
            Path("/home/cachybtw/dev/hydra3/mahcu/assets"),
        ]
        tables_dir = next(
            (p for p in tables_cand if p is not None and (p / "hand_cache.bin").exists()), None
        )
        assert tables_dir is not None, "hand_cache.bin not found (set MAHCU_TABLES_DIR)"

        tiny_v7 = V72ModelConfig(
            preset="tiny",
            width=64,
            depth=1,
            heads=1,
            ff_dim=128,
            is_priv_qcritic=False,
            wire_version=7,
        )
        tiny_v6 = V72ModelConfig(
            preset="tiny",
            width=64,
            depth=1,
            heads=1,
            ff_dim=128,
            is_priv_qcritic=False,
            wire_version=6,
        )

        actor_v7_path = root / "actor_tiny_v7.safetensors"
        vpub_v7_path = root / "vpub_tiny_v7.safetensors"
        vpub_v6_path = root / "vpub_tiny_v6.safetensors"
        ic_v7_path = root / "infonce_tiny_v7.safetensors"
        ic_v6_path = root / "infonce_tiny_v6.safetensors"
        ic_bad_w_path = root / "infonce_bad_width_v7.safetensors"
        opd_dir = root / "opd_shards_v7"

        actor_p7 = init_model_params(tiny_v7, seed=101, zero_init_v73=False)
        vpub_p7 = init_model_params(tiny_v7, seed=102, zero_init_v73=False)
        vpub_p6 = init_model_params(tiny_v6, seed=103)
        save_safetensors_params(actor_v7_path, actor_p7, cfg=tiny_v7)
        save_safetensors_params(vpub_v7_path, vpub_p7, metadata={"wire_version": "7"}, cfg=tiny_v7)
        save_safetensors_params(vpub_v6_path, vpub_p6, metadata={"wire_version": "6"}, cfg=tiny_v6)

        ic_cfg = InfoNCERescorerConfig(
            actor_width=64, width=32, depth=1, heads=2, ff_dim=64, dropout=0.0
        )
        ic_p = init_infonce_rescorer_params(ic_cfg, jax.random.PRNGKey(104))
        save_infonce_rescorer(ic_v7_path, ic_p, ic_cfg, wire_version=7)
        save_infonce_rescorer(ic_v6_path, ic_p, ic_cfg, wire_version=6)

        ic_bad_w_cfg = InfoNCERescorerConfig(
            actor_width=128, width=32, depth=1, heads=2, ff_dim=64, dropout=0.0
        )
        ic_bad_w_p = init_infonce_rescorer_params(ic_bad_w_cfg, jax.random.PRNGKey(105))
        save_infonce_rescorer(ic_bad_w_path, ic_bad_w_p, ic_bad_w_cfg, wire_version=7)

        parsed = eval_search_tpu.build_arg_parser().parse_args(
            [
                "--search-mode",
                "path_b",
                "--wire-version",
                "7",
                "--opp-wire-version",
                "7",
                "--cand-ckpt",
                str(actor_v7_path),
                "--cand-arch",
                "tiny",
                "--vpub-ckpt",
                str(vpub_v7_path),
                "--infonce-rescorer-ckpt",
                str(ic_v7_path),
                "--opp-type",
                "v72",
                "--opp-ckpt",
                str(actor_v7_path),
                "--opp-arch",
                "tiny",
                "--tables",
                str(tables_dir),
                "--games",
                "4",
                "--cohort-batch",
                "4",
                "--no-bidirectional",
                "--no-use-aivat",
                "--seed",
                "12345",
                "--k-prop",
                "8",
                "--k1-worlds",
                "4",
                "--k-worlds",
                "4",
                "--wave-size",
                "8",
                "--shortlist-m",
                "2",
                "--rollout-depth",
                "1",
                "--oorasu-rollout-depth",
                "1",
                "--beta-mag",
                "0.0",
                "--guard-mode",
                "sparta_ev",
                "--tactical-only",
                "--infonce-unique-pps",
                "--infonce-min-ess-frac",
                "0.35",
                "--kernel-backend",
                "xla",
                "--num-threads",
                "2",
                "--opd-dump-dir",
                str(opd_dir),
                "--opd-shard-size",
                "64",
            ]
        )
        cfg_v7 = eval_search_tpu.SearchEvalConfig.from_namespace(parsed)
        cfg_v7.validate()
        assert cfg_v7.search_mode == "design_c_2stage"
        assert cfg_v7.skip_stage1_privq is True
        assert cfg_v7.open_leaf_mode == "vpub_actor"
        assert cfg_v7.dump_opd_shards_out == str(opd_dir)
        assert cfg_v7.wire_version == 7
        assert cfg_v7.infonce_unique_pps is True
        assert abs(cfg_v7.infonce_min_ess_frac - 0.35) < 1.0e-7

        orig_from_preset_desc = V72ModelConfig.__dict__["from_preset"]
        orig_from_preset_bound = V72ModelConfig.from_preset
        orig_adapter_cls = eval_search_tpu.NativeBeliefSearchAdapter
        call_counts = {"vpub": 0, "infonce": 0}

        def _tiny_from_preset(
            cls: type[V72ModelConfig],
            name: str,
            *,
            is_priv_qcritic: bool = False,
            enable_qboost_4seat: bool = False,
            enable_graph_bias: bool = True,
            wire_version: int = 6,
        ) -> V72ModelConfig:
            if name == "tiny":
                return cls(
                    preset="tiny",
                    width=64,
                    depth=1,
                    heads=1,
                    ff_dim=128,
                    is_priv_qcritic=is_priv_qcritic,
                    enable_qboost_4seat=enable_qboost_4seat,
                    enable_graph_bias=enable_graph_bias,
                    wire_version=int(wire_version),
                )
            return orig_from_preset_bound(
                name,
                is_priv_qcritic=is_priv_qcritic,
                enable_qboost_4seat=enable_qboost_4seat,
                enable_graph_bias=enable_graph_bias,
                wire_version=wire_version,
            )

        class _CountingAdapter(eval_search_tpu.NativeBeliefSearchAdapter):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                if kwargs.get("stage2_vpub_fn") is not None:
                    raw_vp = kwargs["stage2_vpub_fn"]

                    def _wrapped_vp(*a: Any, **kw: Any) -> Any:
                        call_counts["vpub"] += 1
                        return raw_vp(*a, **kw)

                    kwargs["stage2_vpub_fn"] = _wrapped_vp
                if kwargs.get("stage2_vpub_flat_jits"):
                    wrapped_flat: dict[int, Any] = {}
                    for bk, raw_fn in dict(kwargs["stage2_vpub_flat_jits"]).items():

                        def _make_w(fn: Any) -> Any:
                            def _w(*a: Any, **kw: Any) -> Any:
                                call_counts["vpub"] += 1
                                return fn(*a, **kw)

                            return _w

                        wrapped_flat[bk] = _make_w(raw_fn)
                    kwargs["stage2_vpub_flat_jits"] = wrapped_flat
                if kwargs.get("infonce_score_fn") is not None:
                    raw_ic = kwargs["infonce_score_fn"]

                    def _wrapped_ic(*a: Any, **kw: Any) -> Any:
                        call_counts["infonce"] += 1
                        return raw_ic(*a, **kw)

                    kwargs["infonce_score_fn"] = _wrapped_ic
                super().__init__(*args, **kwargs)

        V72ModelConfig.from_preset = classmethod(_tiny_from_preset)  # type: ignore[method-assign]
        eval_search_tpu.NativeBeliefSearchAdapter = _CountingAdapter  # type: ignore[misc]
        try:
            summary = eval_search_tpu.evaluate_search_tpu(cfg_v7)
            assert int(summary["search_wire_version"]) == 7
            assert summary["search_open_leaf_mode"] == "vpub_actor"
            assert summary["search_skip_stage1_privq"] is True
            assert int(summary["games_completed"]) >= 4
            assert int(summary["search_stage2_turns"]) > 0
            assert call_counts["vpub"] > 0, f"Expected positive V_pub calls, got {call_counts}"
            assert call_counts["infonce"] > 0, f"Expected positive InfoNCE calls, got {call_counts}"
            assert 0.0 < float(summary["infonce_ess_frac"]) <= 1.0
            assert int(summary["opd_roots_dumped"]) > 0
            assert int(summary["opd_shards_written"]) >= 1

            shards = sorted(opd_dir.glob("shard_*.npz"))
            assert shards, f"Expected >= 1 OPD shard in {opd_dir}"
            expected_keys = set(
                eval_search_tpu.OpdShardWriter.SHARD_KEYS
                + eval_search_tpu.OpdShardWriter.V73_EXTRA_KEYS
            )
            total_rows = 0
            for sp in shards:
                with np.load(sp) as data:
                    assert set(data.files) == expected_keys
                    n_rows = int(data["legal_counts"].shape[0])
                    assert n_rows > 0
                    total_rows += n_rows
                    assert data["events_u32"].shape == (n_rows, MAX_EVENTS_V73)
                    assert data["events_u32"].dtype == np.uint32
                    assert data["tok_ext_u16"].shape == (n_rows, SEQ_LEN, TOK_EXT_COLS_V73)
                    assert data["tok_ext_u16"].dtype == np.uint16
                    assert data["cand_feat_u16"].shape == (
                        n_rows,
                        MAX_ACTIONS_BK,
                        CAND_FEAT_COLS_V73,
                    )
                    assert data["cand_feat_u16"].dtype == np.uint16
                    assert bool(np.all(np.isfinite(data["sigma_star"])))
                    assert bool(np.all(np.isfinite(data["q_completed"])))
            assert total_rows == int(summary["opd_roots_dumped"])

            # Fail-closed guard (a): v6 vpub_ckpt rejected under wire_version=7.
            _expect_value_error(
                "vpub_ckpt wire_version mismatch",
                lambda: eval_search_tpu.evaluate_search_tpu(
                    replace(cfg_v7, vpub_ckpt=str(vpub_v6_path), dump_opd_shards_out="")
                ),
            )
            # Fail-closed guard (b): v6 infonce_rescorer_ckpt rejected under wire_version=7.
            _expect_value_error(
                "infonce_rescorer_ckpt wire_version mismatch",
                lambda: eval_search_tpu.evaluate_search_tpu(
                    replace(cfg_v7, infonce_rescorer_ckpt=str(ic_v6_path), dump_opd_shards_out="")
                ),
            )
            # Fail-closed guard (c): infonce_rescorer_ckpt with k_prop <= k_worlds rejected.
            _expect_value_error(
                "--k-prop > --k-worlds",
                lambda: eval_search_tpu.evaluate_search_tpu(
                    replace(cfg_v7, k_prop=4, k_worlds=4, dump_opd_shards_out="")
                ),
            )
            # Fail-closed guard (d): mismatched actor_width in infonce_rescorer_ckpt rejected.
            _expect_value_error(
                "actor_width mismatch",
                lambda: eval_search_tpu.evaluate_search_tpu(
                    replace(
                        cfg_v7,
                        infonce_rescorer_ckpt=str(ic_bad_w_path),
                        dump_opd_shards_out="",
                    )
                ),
            )
            # Fail-closed guard (e): select_actions with wire_version=7 and tok_ext_u16=None.
            coord_guard = eval_search_tpu.DesignCSearchCoordinator(
                replace(cfg_v7, dump_opd_shards_out=""),
                actor_forward_fn=lambda *_: {
                    "action_logits": np.zeros((1, MAX_ACTIONS_BK), dtype=np.float32)
                },
            )
            try:
                _expect_value_error(
                    "tok_ext_u16",
                    lambda: coord_guard.select_actions(
                        np.zeros((1, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.uint16),
                        np.zeros((1, MAX_EVENTS_V73), dtype=np.uint32),
                        np.ones((1,), dtype=np.int32),
                        np.zeros((1, MAX_ACTIONS_BK, 16), dtype=np.int8),
                        np.ones((1,), dtype=np.int32),
                        tok_ext_u16=None,
                        cand_feat_u16=np.zeros(
                            (1, MAX_ACTIONS_BK, CAND_FEAT_COLS_V73), dtype=np.uint16
                        ),
                    ),
                )
            finally:
                coord_guard.close()
        finally:
            V72ModelConfig.from_preset = orig_from_preset_desc  # type: ignore[method-assign]
            eval_search_tpu.NativeBeliefSearchAdapter = orig_adapter_cls  # type: ignore[misc]

    if tmp_path is not None:
        _run(tmp_path)
    else:
        with tempfile.TemporaryDirectory() as td:
            _run(Path(td))


def test_rank2_infonce_unique_pps_ht_unbiased_and_ess_floor() -> None:
    """Verify Rank #2 Unique-PPS InfoNCE resampling: zero dupes, ESS floor, HT unbiasedness, edge cases."""
    rng = np.random.default_rng(20261220)
    g_sz, k_prop, k_out = 4, 192, 32
    w_in = np.zeros((g_sz, k_prop, 4, 37), dtype=np.uint8)
    for g in range(g_sz):
        w_in[g, :, 0, 0] = np.arange(k_prop, dtype=np.uint8)
        w_in[g, :, 0, 1] = np.uint8(g)
    wv_in = np.ones((g_sz, k_prop), dtype=np.uint8)
    scores = rng.normal(0.0, 0.35, size=(g_sz, k_prop)).astype(np.float32)
    # Inject skewed spikes so raw ESS << 0.35 while retaining certainty-set worlds after tempering.
    scores[0, 0:3] = [8.2, 7.1, 6.2]
    scores[1, 10:14] = [7.8, 7.0, 6.4, 5.8]
    scores[2, 50:52] = [8.6, 6.8]
    scores[3, 20:23] = [8.0, 7.2, 6.1]
    wv_in[3, :12] = 0
    scores[3, :12] = 500.0

    # 1. Legacy mode (unique_pps=False, min_ess_frac=0.0): exact zero ll_out & bit-identity.
    w_leg, wv_leg, ll_leg, ess_leg = eval_search_tpu._infonce_systematic_resample_np(
        w_in, wv_in, scores, k_out=k_out, temp=1.0, seed=42, unique_pps=False, min_ess_frac=0.0
    )
    assert np.array_equal(ll_leg, np.zeros((g_sz, k_out), dtype=np.float32))
    assert np.all(wv_leg == 1)
    assert bool(np.all(ess_leg < 0.10)), f"Expected skewed raw ESS < 0.10, got {ess_leg}"
    assert int(np.min(w_leg[3, :, 0, 0])) >= 12

    # 2. Unique-PPS mode (unique_pps=True, min_ess_frac=0.35).
    min_ess = 0.35
    w_pps, wv_pps, ll_pps, ess_pps = eval_search_tpu._infonce_systematic_resample_np(
        w_in, wv_in, scores, k_out=k_out, temp=1.0, seed=42, unique_pps=True, min_ess_frac=min_ess
    )
    assert bool(np.all(wv_pps == 1))
    assert bool(np.all(np.isfinite(ll_pps))) and bool(np.all(np.isfinite(ess_pps)))
    for g in range(g_sz):
        idx_g = w_pps[g, :, 0, 0].astype(np.int64)
        # (a) Strictly unique indices (0 duplicates) and zero invalid selections.
        assert len(set(idx_g.tolist())) == k_out, f"Root {g}: duplicate worlds in {idx_g}"
        if g == 3:
            assert int(np.min(idx_g)) >= 12
        # (b) Tempered Kish-ESS meets floor.
        assert float(ess_pps[g]) >= 0.349, f"Root {g}: ess_frac={ess_pps[g]} < 0.349"
        # (c) Finite, non-constant log importance weights with normalized softmax == 1.0.
        ll_g = ll_pps[g].astype(np.float64)
        assert float(np.ptp(ll_g)) > 1.0e-3, f"Root {g}: expected non-constant ll_out, got {ll_g}"
        sm_g = np.exp(ll_g - float(np.max(ll_g)))
        sm_g /= float(np.sum(sm_g))
        assert abs(float(np.sum(sm_g)) - 1.0) < 1.0e-6
        assert abs(float(np.sum(np.exp(ll_g))) - 1.0) < 1.0e-5

    # (c) Unbiased Horvitz-Thompson expectation over 400 independent RNG draws.
    f_vals = 0.5 * np.sin(np.arange(k_prop, dtype=np.float64) * 0.23) + 0.5 * np.cos(
        np.arange(k_prop, dtype=np.float64) * 0.07
    )
    exact_exp = np.zeros((g_sz,), dtype=np.float64)
    for g in range(g_sz):
        valid_idx = np.flatnonzero(wv_in[g] > 0)
        s_v = scores[g, valid_idx].astype(np.float64)
        p_v, ess_r = eval_search_tpu._softmax_and_ess_f64(s_v, 1.0)
        if ess_r < min_ess:
            lo, hi = 1.0, 64.0
            for _ in range(10):
                mid = 0.5 * (lo + hi)
                if eval_search_tpu._softmax_and_ess_f64(s_v, mid)[1] >= min_ess:
                    hi = mid
                else:
                    lo = mid
            p_v, ess_r = eval_search_tpu._softmax_and_ess_f64(s_v, hi)
        assert abs(float(ess_pps[g]) - ess_r) < 1.0e-5
        exact_exp[g] = float(np.sum(p_v * f_vals[valid_idx]))

    n_draws = 400
    ht_sum = np.zeros((g_sz,), dtype=np.float64)
    for draw_i in range(n_draws):
        wd, wvd, lld, _ = eval_search_tpu._infonce_systematic_resample_np(
            w_in,
            wv_in,
            scores,
            k_out=k_out,
            temp=1.0,
            seed=10000 + draw_i * 7919,
            unique_pps=True,
            min_ess_frac=min_ess,
        )
        assert bool(np.all(wvd == 1))
        for g in range(g_sz):
            idx_g = wd[g, :, 0, 0].astype(np.int64)
            assert len(set(idx_g.tolist())) == k_out
            ll_g = lld[g].astype(np.float64)
            w_ht = np.exp(ll_g - float(np.max(ll_g)))
            w_ht /= float(np.sum(w_ht))
            ht_sum[g] += float(np.sum(w_ht * f_vals[idx_g]))

    ht_mean = ht_sum / float(n_draws)
    for g in range(g_sz):
        err = abs(float(ht_mean[g] - exact_exp[g]))
        assert err < 0.015, (
            f"Root {g}: HT mean={ht_mean[g]:.5f} vs exact={exact_exp[g]:.5f} (err={err:.5f})"
        )

    # (d) Edge cases: n_valid == 0 and n_valid == 5 < K_out=32 succeed cleanly with zero NaN/Inf.
    w_edge = w_in[:2].copy()
    wv_edge = np.zeros((2, k_prop), dtype=np.uint8)
    valid5 = [3, 17, 42, 99, 150]
    wv_edge[1, valid5] = 1
    sc_edge = scores[:2].copy()
    sc_edge[1, valid5] = [4.0, 1.5, 0.2, -0.5, -2.0]

    w_eo, wv_eo, ll_eo, ess_eo = eval_search_tpu._infonce_systematic_resample_np(
        w_edge,
        wv_edge,
        sc_edge,
        k_out=k_out,
        temp=1.0,
        seed=777,
        unique_pps=True,
        min_ess_frac=min_ess,
    )
    assert bool(np.all(np.isfinite(ll_eo))) and bool(np.all(np.isfinite(ess_eo)))
    assert bool(np.all(wv_eo[0] == 0)) and float(ess_eo[0]) == 0.0
    assert bool(np.all(wv_eo[1, :5] == 1)) and bool(np.all(wv_eo[1, 5:] == 0))
    assert w_eo[1, :5, 0, 0].astype(np.int64).tolist() == valid5
    assert float(ess_eo[1]) >= 0.349
    wn_e, er_e, vf_e = eval_search_tpu._compute_ess_bayes_weights_np(ll_eo, wv_eo, 0.45)
    assert bool(np.all(np.isfinite(wn_e))) and bool(np.all(np.isfinite(er_e)))
    assert bool(np.all(wn_e[0] == 0.0)) and float(vf_e[0]) == 0.0
    assert abs(float(np.sum(wn_e[1, :5])) - 1.0) < 1.0e-5 and bool(np.all(wn_e[1, 5:] == 0.0))

    # (e) P1-1: 1 < n_v <= k_o (n_v=12, k_o=32) hits min_ess_frac >= 0.349 (including extreme
    # spike requiring dynamic hi > 64 doubling) and downstream beta=1.0 HT normalization preserves
    # exact weights without target_ess_ratio=0.45 re-tempering distortion.
    valid12 = [2, 9, 17, 25, 40, 55, 71, 88, 102, 129, 150, 177]
    w_12_in = w_in[:2].copy()
    wv_12_in = np.zeros((2, k_prop), dtype=np.uint8)
    wv_12_in[:, valid12] = 1
    sc_12_in = np.zeros((2, k_prop), dtype=np.float32)
    sc_12_in[0, valid12] = [8.5, 1.0, 0.2, 0.0, -0.2, -0.4, -0.6, -0.8, -1.0, -1.2, -1.5, -2.0]
    sc_12_in[1, valid12] = [300.0] + [0.0] * 11
    _, wv_12, ll_12, ess_12 = eval_search_tpu._infonce_systematic_resample_np(
        w_12_in,
        wv_12_in,
        sc_12_in,
        k_out=k_out,
        temp=1.0,
        seed=909,
        unique_pps=True,
        min_ess_frac=min_ess,
    )
    assert bool(np.all(wv_12[:, :12] == 1)) and bool(np.all(wv_12[:, 12:] == 0))
    assert float(ess_12[0]) >= 0.349 and float(ess_12[1]) >= 0.349
    wn_ht_np, er_ht_np, vf_ht_np = eval_search_tpu._compute_ess_bayes_weights_np(
        ll_12, wv_12, 0.45, bypass_ess_temper=True
    )
    wn_ht_jx, er_ht_jx, vf_ht_jx = compute_ess_bayes_weights(
        jnp.asarray(ll_12), jnp.asarray(wv_12), 0.45, bypass_ess_temper=True
    )
    wn_tmp_np, _, _ = eval_search_tpu._compute_ess_bayes_weights_np(
        ll_12, wv_12, 0.45, bypass_ess_temper=False
    )
    assert np.allclose(wn_ht_np, np.asarray(wn_ht_jx), atol=1.0e-6)
    assert np.allclose(er_ht_np, np.asarray(er_ht_jx), atol=1.0e-6)
    assert np.allclose(vf_ht_np, np.asarray(vf_ht_jx), atol=1.0e-6)
    for r_i in range(2):
        ll_v = ll_12[r_i, :12].astype(np.float64)
        ex_v = np.exp(ll_v - float(np.max(ll_v)))
        w_exact = (ex_v / float(np.sum(ex_v))).astype(np.float32)
        assert np.allclose(wn_ht_np[r_i, :12], w_exact, atol=1.0e-6)
        assert bool(np.all(wn_ht_np[r_i, 12:] == 0.0))
        assert (
            float(er_ht_np[r_i]) >= 0.349
            and abs(float(er_ht_np[r_i]) - float(ess_12[r_i])) < 1.0e-4
        )
        assert abs(float(vf_ht_np[r_i]) - (12.0 / float(k_out))) < 1.0e-6
        assert float(np.max(np.abs(wn_tmp_np[r_i, :12] - w_exact))) > 1.0e-3

    # (f) P1-1: n_v=40 > k_o=32 PPS HT weights with ess_ht in [0.35, 0.45) preserve exact beta=1.0
    # HT weights when bypass_ess_temper=True, whereas 0.45 re-tempering distorts them.
    w_40_in = w_in[:1].copy()
    wv_40_in = np.zeros((1, k_prop), dtype=np.uint8)
    wv_40_in[0, :40] = 1
    sc_40_in = np.zeros((1, k_prop), dtype=np.float32)
    sc_40_in[0, 0] = 10.0
    _, wv_40, ll_40, ess_40 = eval_search_tpu._infonce_systematic_resample_np(
        w_40_in,
        wv_40_in,
        sc_40_in,
        k_out=k_out,
        temp=1.0,
        seed=1234,
        unique_pps=True,
        min_ess_frac=min_ess,
    )
    assert bool(np.all(wv_40 == 1)) and float(ess_40[0]) >= 0.349
    ll_40_v = ll_40[0].astype(np.float64)
    ex_40 = np.exp(ll_40_v - float(np.max(ll_40_v)))
    w_40_exact = (ex_40 / float(np.sum(ex_40))).astype(np.float32)
    wn_40_ht, er_40_ht, _ = eval_search_tpu._compute_ess_bayes_weights_np(
        ll_40, wv_40, 0.45, bypass_ess_temper=True
    )
    wn_40_jx, er_40_jx, _ = compute_ess_bayes_weights(
        jnp.asarray(ll_40), jnp.asarray(wv_40), 0.45, bypass_ess_temper=True
    )
    wn_40_tmp, _, _ = eval_search_tpu._compute_ess_bayes_weights_np(
        ll_40, wv_40, 0.45, bypass_ess_temper=False
    )
    assert np.allclose(wn_40_ht[0], w_40_exact, atol=1.0e-6)
    assert np.allclose(wn_40_ht, np.asarray(wn_40_jx), atol=1.0e-6)
    assert np.allclose(er_40_ht, np.asarray(er_40_jx), atol=1.0e-6)
    assert 0.349 <= float(er_40_ht[0]) < 0.45
    assert float(np.max(np.abs(wn_40_tmp[0] - w_40_exact))) > 1.0e-3


def test_rank3_hybrid_sparta_z_min_and_risky_di_guard_parity() -> None:
    """Verify Rank #3 Hybrid SPARTA-EV sparta_z_min + risky-DI guard & NumPy/JAX bit-exact parity."""
    g_sz, k_w = 4, 32
    sigma_epi = 0.006
    lc = np.full((g_sz,), 3, dtype=np.int32)
    desc = np.zeros((g_sz, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc[:, :, DESC_COL_KIND] = KIND_DISCARD
    for s_i in range(3):
        desc[:, s_i, DESC_COL_PRIMARY_FACE] = s_i * 5

    lg = np.full((g_sz, MAX_ACTIONS_BK), -30.0, dtype=np.float32)
    lg[:, :3] = [math.log(0.55), math.log(0.40), math.log(0.05)]
    sl = np.zeros((g_sz, MAX_ACTIONS_BK), dtype=np.bool_)
    sl[:, :3] = True
    w_unif = np.full((g_sz, k_w), 1.0 / float(k_w), dtype=np.float32)
    ones_g = np.ones((g_sz,), dtype=np.float32)
    tact = np.ones((g_sz,), dtype=np.bool_)

    # Construct exact balanced +/-s world spreads around each root's target (dq, z_crn):
    # var(E[d]) = s^2 / (K - 1), se_eff = sqrt(s^2 / 31 + sigma_epi^2) = dq / z_target.
    targets = (
        (0.018, 0.70),  # Root 0: low-SNR non-dealin discard
        (0.018, 0.70),  # Root 1: low-SNR strong deal-in drop (exempt from sparta_z_min)
        (0.025, 1.10),  # Root 2: suicidal risky deal-in push (2*0.010=0.020 default vs 0.045/1.50)
        (0.065, 2.40),  # Root 3: high-confidence genuine risky push (passes tightened guard)
    )
    u_leaf = np.zeros((g_sz, k_w, MAX_ACTIONS_BK), dtype=np.float32)
    u_leaf[:, :, 2] = -0.20
    for g_i, (dq_t, z_t) in enumerate(targets):
        se_req = dq_t / z_t
        spread = math.sqrt((k_w - 1) * (se_req * se_req - sigma_epi * sigma_epi))
        u_leaf[g_i, : k_w // 2, 1] = np.float32(dq_t + spread)
        u_leaf[g_i, k_w // 2 :, 1] = np.float32(dq_t - spread)

    di_bk = np.zeros((g_sz, MAX_ACTIONS_BK), dtype=np.float32)
    di_bk[0, 0], di_bk[0, 1] = 0.00, 0.00
    di_bk[1, 0], di_bk[1, 1] = 0.20, 0.05  # strong_di_drop (0.20 - 0.05 = 0.15 >= 0.04)
    di_bk[2, 0], di_bk[2, 1] = 0.06, 0.40  # risky_disc (0.40 > 0.06 + 0.02)
    di_bk[3, 0], di_bk[3, 1] = 0.05, 0.14  # risky_disc (0.14 > 0.05 + 0.02)

    configs = (
        (0.0, 0.0, 0.0, [1, 1, 1, 1], [True, True, True, True]),
        (1.25, 0.045, 1.50, [0, 1, 0, 1], [False, True, False, True]),
        (0.0, 0.045, 1.50, [1, 1, 0, 1], [True, True, False, True]),
    )
    for z_min, r_dq_min, r_z_min, exp_best, exp_ov in configs:
        np_out = eval_search_tpu._run_stage2_post_np(
            lg,
            lc,
            None,
            w_unif,
            ones_g,
            ones_g,
            shortlist_mask=sl,
            u_leaf=u_leaf,
            desc_bk=desc,
            dealin_probs_bk=di_bk,
            is_tactical_high=tact,
            tau_opd=0.020,
            beta_eq=0.0,
            c_q=1.0,
            sigma_epi=sigma_epi,
            sparta_ev_mode=True,
            sparta_dq_min=0.015,
            sparta_dq_min_tactical=0.010,
            sparta_z_min=z_min,
            sparta_risky_di_dq_min=r_dq_min,
            sparta_risky_di_z_min=r_z_min,
            skip_stage1_privq=True,
        )
        jax_out = compute_purified_search_target(
            jnp.asarray(lg),
            jnp.asarray(lc),
            None,
            jnp.asarray(w_unif),
            jnp.asarray(ones_g),
            jnp.asarray(ones_g),
            shortlist_mask=jnp.asarray(sl),
            u_leaf=jnp.asarray(u_leaf),
            desc_bk=jnp.asarray(desc),
            dealin_probs_bk=jnp.asarray(di_bk),
            is_tactical_high=jnp.asarray(tact),
            tau_opd=0.020,
            beta_eq=0.0,
            c_q=1.0,
            sigma_epi=sigma_epi,
            sparta_ev_mode=True,
            sparta_dq_min=0.015,
            sparta_dq_min_tactical=0.010,
            sparta_z_min=z_min,
            sparta_risky_di_dq_min=r_dq_min,
            sparta_risky_di_z_min=r_z_min,
            skip_stage1_privq=True,
        )

        # Verify exact synthetic (dq, z_crn) calibration on both implementations.
        exp_dq = np.array([t[0] for t in targets], dtype=np.float32)
        exp_z = np.array([t[1] for t in targets], dtype=np.float32)
        assert np.allclose(
            np_out["q_completed"][:, 1] - np_out["q_completed"][:, 0], exp_dq, atol=1.0e-5
        )
        assert np.allclose(np_out["z_crn"], exp_z, atol=1.0e-4)
        assert np.allclose(np.asarray(jax_out.z_crn), exp_z, atol=1.0e-4)

        exp_best_arr = np.array(exp_best, dtype=np.int32)
        exp_ov_arr = np.array(exp_ov, dtype=np.bool_)
        exp_rej_arr = ~exp_ov_arr
        j_best = np.asarray(jax_out.best_idx, dtype=np.int32)
        j_ov = np.asarray(jax_out.override_mask, dtype=np.bool_)
        j_rej = np.asarray(jax_out.guard_rejected, dtype=np.bool_)

        assert np.array_equal(np_out["best_action"], exp_best_arr), (
            f"cfg=({z_min},{r_dq_min},{r_z_min}) np best={np_out['best_action']} exp={exp_best_arr}"
        )
        assert np.array_equal(np_out["override_mask"], exp_ov_arr)
        assert np.array_equal(np_out["guard_rejected"], exp_rej_arr)
        assert np.array_equal(j_best, np_out["best_action"])
        assert np.array_equal(j_ov, np_out["override_mask"])
        assert np.array_equal(j_rej, np_out["guard_rejected"])
        assert float(np.max(np.abs(np_out["sigma_star"] - np.asarray(jax_out.sigma_star)))) < 1.0e-6
        assert float(np.max(np.abs(np_out["dq_gain"] - np.asarray(jax_out.dq_gain)))) < 1.0e-6

        # Rejected overrides must revert sigma_star cleanly to pi (OPD-P0-1).
        pi_ref = np.array([0.55, 0.40, 0.05], dtype=np.float32)
        for r_i in range(g_sz):
            if exp_rej_arr[r_i]:
                assert np.allclose(np_out["sigma_star"][r_i, :3], pi_ref, atol=1.0e-5)
                assert np.allclose(np.asarray(jax_out.sigma_star)[r_i, :3], pi_ref, atol=1.0e-5)

    # P0-3 regression: q_best (2) != best_god (1) != prior_best (0), with z_crn=z(2,0)=3.0 >= 2.0
    # and z_ov=z(1,0)=0.60. Both eval_search_tpu and search_opd_tpu must gate sparta_z_min and
    # sparta_risky_di_z_min on z_ov (0.60), NOT z_crn (3.0).
    g_sz2 = 2
    lc2 = np.full((g_sz2,), 3, dtype=np.int32)
    desc2 = desc[:g_sz2].copy()
    pi2 = np.array([0.55, 0.44, 0.01], dtype=np.float32)
    lg2 = np.full((g_sz2, MAX_ACTIONS_BK), -30.0, dtype=np.float32)
    lg2[:, :3] = np.log(pi2)[None, :]
    sl2 = np.zeros((g_sz2, MAX_ACTIONS_BK), dtype=np.bool_)
    sl2[:, :3] = True
    w_unif2 = np.full((g_sz2, k_w), 1.0 / float(k_w), dtype=np.float32)
    ones2 = np.ones((g_sz2,), dtype=np.float32)
    tact2 = np.ones((g_sz2,), dtype=np.bool_)
    u_leaf2 = np.zeros((g_sz2, k_w, MAX_ACTIONS_BK), dtype=np.float32)
    # Root 0: non-risky discard (dq1=0.030, z_ov=0.60; dq2=0.045, z_crn=3.0)
    # Root 1: risky deal-in discard (dq1=0.050 >= 0.045, z_ov=0.60; dq2=0.065, z_crn=3.0)
    ov_specs = ((0.030, 0.60, 0.045, 3.00), (0.050, 0.60, 0.065, 3.00))
    for g_i, (dq1, z1, dq2, z2) in enumerate(ov_specs):
        se1, se2 = dq1 / z1, dq2 / z2
        sp1 = math.sqrt((k_w - 1) * (se1 * se1 - sigma_epi * sigma_epi))
        sp2 = math.sqrt((k_w - 1) * (se2 * se2 - sigma_epi * sigma_epi))
        u_leaf2[g_i, : k_w // 2, 1] = np.float32(dq1 + sp1)
        u_leaf2[g_i, k_w // 2 :, 1] = np.float32(dq1 - sp1)
        u_leaf2[g_i, : k_w // 2, 2] = np.float32(dq2 + sp2)
        u_leaf2[g_i, k_w // 2 :, 2] = np.float32(dq2 - sp2)

    di_bk2 = np.zeros((g_sz2, MAX_ACTIONS_BK), dtype=np.float32)
    di_bk2[1, 0], di_bk2[1, 1] = 0.05, 0.20  # risky_disc on Root 1 only

    p03_configs = (
        (0.0, 0.0, 0.0, [1, 1], [True, True]),  # legacy default 0.0 accepts best_god=1
        (1.25, 0.0, 0.0, [0, 0], [False, False]),  # sparta_z_min rejects on z_ov=0.60 != z_crn=3.0
        (0.0, 0.045, 1.50, [1, 0], [True, False]),  # risky_di_z_min rejects Root 1 on z_ov=0.60
    )
    for z_min, r_dq_min, r_z_min, exp_best2, exp_ov2 in p03_configs:
        np_out2 = eval_search_tpu._run_stage2_post_np(
            lg2,
            lc2,
            None,
            w_unif2,
            ones2,
            ones2,
            shortlist_mask=sl2,
            u_leaf=u_leaf2,
            desc_bk=desc2,
            dealin_probs_bk=di_bk2,
            is_tactical_high=tact2,
            tau_opd=0.020,
            beta_eq=0.0,
            c_q=1.0,
            sigma_epi=sigma_epi,
            sparta_ev_mode=True,
            sparta_dq_min=0.015,
            sparta_dq_min_tactical=0.010,
            sparta_z_min=z_min,
            sparta_risky_di_dq_min=r_dq_min,
            sparta_risky_di_z_min=r_z_min,
            skip_stage1_privq=True,
        )
        jax_out2 = compute_purified_search_target(
            jnp.asarray(lg2),
            jnp.asarray(lc2),
            None,
            jnp.asarray(w_unif2),
            jnp.asarray(ones2),
            jnp.asarray(ones2),
            shortlist_mask=jnp.asarray(sl2),
            u_leaf=jnp.asarray(u_leaf2),
            desc_bk=jnp.asarray(desc2),
            dealin_probs_bk=jnp.asarray(di_bk2),
            is_tactical_high=jnp.asarray(tact2),
            tau_opd=0.020,
            beta_eq=0.0,
            c_q=1.0,
            sigma_epi=sigma_epi,
            sparta_ev_mode=True,
            sparta_dq_min=0.015,
            sparta_dq_min_tactical=0.010,
            sparta_z_min=z_min,
            sparta_risky_di_dq_min=r_dq_min,
            sparta_risky_di_z_min=r_z_min,
            skip_stage1_privq=True,
        )
        assert np.allclose(np_out2["z_crn"], np.array([3.0, 3.0], dtype=np.float32), atol=1.0e-4)
        assert np.allclose(
            np.asarray(jax_out2.z_crn), np.array([3.0, 3.0], dtype=np.float32), atol=1.0e-4
        )
        assert np.array_equal(
            np.argmax(np_out2["q_completed"][:, :3], axis=-1), np.array([2, 2], dtype=np.int64)
        )
        exp_b2 = np.array(exp_best2, dtype=np.int32)
        exp_o2 = np.array(exp_ov2, dtype=np.bool_)
        exp_r2 = ~exp_o2
        assert np.array_equal(np_out2["best_action"], exp_b2)
        assert np.array_equal(np_out2["override_mask"], exp_o2)
        assert np.array_equal(np_out2["guard_rejected"], exp_r2)
        assert np.array_equal(np.asarray(jax_out2.best_idx, dtype=np.int32), exp_b2)
        assert np.array_equal(np.asarray(jax_out2.override_mask, dtype=np.bool_), exp_o2)
        assert np.array_equal(np.asarray(jax_out2.guard_rejected, dtype=np.bool_), exp_r2)
        assert float(np.max(np.abs(np_out2["sigma_star"] - np.asarray(jax_out2.sigma_star)))) < 1e-6
        assert float(np.max(np.abs(np_out2["dq_gain"] - np.asarray(jax_out2.dq_gain)))) < 1e-6
        for r_i in range(g_sz2):
            if exp_r2[r_i]:
                assert np.allclose(np_out2["sigma_star"][r_i, :3], pi2, atol=1.0e-5)
                assert np.allclose(np.asarray(jax_out2.sigma_star)[r_i, :3], pi2, atol=1.0e-5)


def test_bucket_b_oorasu_contest_gate_ht_bypass_and_pass1c_infonce() -> None:
    """Verify P1 Oorasu exemption under tactical_contest_gate, P1-1 coordinator HT bypass & P1-5 Pass 1c."""
    from hydra3_tpu.search_opd_tpu import TOK_MATCH_COL_MAX_OPP_MELDS, TOK_MATCH_COL_ROUND_WEST

    # 1. P1: Under tactical_contest_gate, Oorasu (OORASU / South-4 / West) uses not_slam_dunk
    # (< 0.96), while opp_2melds, South-3, and late_wall remain gated by close_margin.
    lg, lc, desc, tok = _base_turn_batch(8)
    for r_i in range(8):
        desc[r_i, :, DESC_COL_PRIMARY_FACE] = np.arange(MAX_ACTIONS_BK, dtype=np.int8) % 34
    tok[:, TOK_MATCH_ROW, TOK_MATCH_COL_LIVE_WALL] = 40.0 / 70.0
    # Default row logits: [2.5, 0.0, 0.0, 0.0] -> margin=2.5 > 1.15 (NOT close_margin),
    # p_top1 = e^2.5 / (e^2.5 + 3) = 0.802 < 0.96 (passes not_slam_dunk).
    lg[:, 0] = 2.5
    lg[:, 1:4] = 0.0
    # Row 0: explicit Oorasu flag (non-slam-dunk, wide margin) -> True
    tok[0, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU] = 1.0
    # Row 1: South-4 (ROUND_SOUTH + ROUND_IDX3, wide margin) -> True
    tok[1, TOK_MATCH_ROW, TOK_MATCH_COL_ROUND_SOUTH] = 1.0
    tok[1, TOK_MATCH_ROW, TOK_MATCH_COL_ROUND_IDX3] = 1.0
    # Row 2: West round (ROUND_WEST, wide margin) -> True
    tok[2, TOK_MATCH_ROW, TOK_MATCH_COL_ROUND_WEST] = 1.0
    # Row 3: Oorasu slam-dunk (p1 ~ 0.996 >= 0.96) -> False
    lg[3, 0] = 6.5
    tok[3, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU] = 1.0
    # Row 4: South-3 with wide margin (NOT close_margin) -> False
    tok[4, TOK_MATCH_ROW, TOK_MATCH_COL_ROUND_SOUTH] = 1.0
    tok[4, TOK_MATCH_ROW, TOK_MATCH_COL_ROUND_IDX2] = 1.0
    # Row 5: South-3 with close_margin (margin=0.5 < 1.15) -> True
    lg[5, 0], lg[5, 1] = 0.5, 0.0
    tok[5, TOK_MATCH_ROW, TOK_MATCH_COL_ROUND_SOUTH] = 1.0
    tok[5, TOK_MATCH_ROW, TOK_MATCH_COL_ROUND_IDX2] = 1.0
    # Row 6: opp_2melds with wide margin (NOT close_margin) -> False
    tok[6, TOK_MATCH_ROW, TOK_MATCH_COL_MAX_OPP_MELDS] = 0.50
    # Row 7: late_wall lw=10 with wide margin (NOT close_margin) -> False
    tok[7, TOK_MATCH_ROW, TOK_MATCH_COL_LIVE_WALL] = 10.0 / 70.0

    got_cg, _, _, _, _, _ = eval_search_tpu._stage0_flags_and_hard_mask_np(
        lg,
        lc,
        desc,
        tok,
        margin_thr=1.15,
        tactical_only=True,
        tactical_contest_gate=True,
    )
    exp_cg = np.array([True, True, True, False, False, True, False, False], dtype=np.bool_)
    assert np.array_equal(got_cg, exp_cg), f"tactical_contest_gate got={got_cg} exp={exp_cg}"

    # 2. P1-1 & P1-5: Coordinator end-to-end HT beta=1.0 bypass across Pass 1a (skip_s1),
    # Pass 1b (Stage-1), and Pass 1c (lw==0), plus Pass 1c non-None encoded forwarding to InfoNCE.
    w_ht_vec = np.array([0.76, 0.08, 0.08, 0.08], dtype=np.float32)
    ll_ht_vec = np.log(w_ht_vec).astype(np.float32)
    ess_ht_exp = float(1.0 / (4.0 * float(np.sum(w_ht_vec * w_ht_vec))))  # 0.4189 < 0.45

    class _HtInfoNceMockPool:
        def __init__(self, *, unique_pps: bool) -> None:
            self.bnet_sample_fn = None
            self.infonce_score_fn = lambda _p, enc, w: jnp.zeros(
                (enc.shape[0], w.shape[1]), dtype=jnp.float32
            )
            self.infonce_unique_pps = unique_pps
            self.seen_calls: list[tuple[int, int, Any]] = []

        def sample_worlds(
            self, game_indices: np.ndarray, k_worlds: int, **kw: Any
        ) -> dict[str, np.ndarray]:
            gn = int(game_indices.shape[0])
            enc = kw.get("encoded")
            self.seen_calls.append((gn, k_worlds, None if enc is None else int(enc.shape[0])))
            return {
                "priv_extra": np.zeros((gn, k_worlds, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.uint16),
                "world_valid": np.ones((gn, k_worlds), dtype=np.uint8),
                "log_lik_delta": np.tile(ll_ht_vec[None, :k_worlds], (gn, 1)),
                "infonce_ess_frac": np.full((gn,), ess_ht_exp, dtype=np.float32),
            }

        def eval_live_wall_le3(
            self, game_indices: np.ndarray, k_worlds: int
        ) -> dict[str, np.ndarray]:
            gn = int(game_indices.shape[0])
            u = np.zeros((gn, k_worlds, MAX_ACTIONS_BK), dtype=np.float32)
            u[:, 0, 1] = 1.0
            return {"is_active": np.ones((gn,), dtype=np.uint8), "action_util": u}

        def rollout_shortlist(
            self,
            game_indices: np.ndarray,
            shortlist_mask: np.ndarray,
            k_worlds: int,
            _: int,
            **__: Any,
        ) -> dict[str, np.ndarray]:
            del shortlist_mask
            gn = int(game_indices.shape[0])
            u = np.zeros((gn, k_worlds, MAX_ACTIONS_BK), dtype=np.float32)
            u[:, 0, 1] = 1.0
            return {"u_leaf": u}

    def _actor_fn(tok_in: np.ndarray, *_: Any) -> dict[str, Any]:
        bsz_loc = int(tok_in.shape[0])
        logits_loc = np.full((bsz_loc, MAX_ACTIONS_BK), -20.0, dtype=np.float32)
        logits_loc[:, :3] = [math.log(0.55), math.log(0.40), math.log(0.05)]
        return {
            "action_logits": logits_loc,
            "encoded": jnp.ones((bsz_loc, SEQ_LEN, 8), dtype=jnp.float32),
        }

    # (a) Pass 1a (skip_s1=True): unique_pps=True preserves exact beta=1.0 weight 0.76 vs <0.74.
    tok_b = np.zeros((2, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.float32)
    tok_b[:, TOK_MATCH_ROW, TOK_MATCH_COL_LIVE_WALL] = 40.0 / 70.0
    desc_b = np.zeros((2, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc_b[:, :, DESC_COL_KIND] = KIND_DISCARD
    for si in range(3):
        desc_b[:, si, DESC_COL_PRIMARY_FACE] = si * 4
    ev_b = np.zeros((2, MAX_EVENTS), dtype=np.uint32)
    el_b = np.zeros((2,), dtype=np.int32)
    lc_b = np.full((2,), 3, dtype=np.int32)

    sp_ht = _HtInfoNceMockPool(unique_pps=True)
    cfg_ht = eval_search_tpu.SearchEvalConfig(
        search_mode="design_c_2stage",
        cand_ckpt="__syn__",
        privq_ckpt="",
        open_leaf_mode="vpub_actor",
        skip_stage1_privq=True,
        infonce_unique_pps=True,
        target_ess_ratio=0.45,
        beta_mag=0.0,
        tau=0.10,
        c_q=1.0,
        k1_worlds=4,
        k_worlds=4,
        wave_size=8,
        guard_mode="sparta_ev",
        host_stage2_post=True,
    )
    coord_ht = eval_search_tpu.DesignCSearchCoordinator(
        cfg_ht, actor_forward_fn=_actor_fn, search_pool=sp_ht
    )
    coord_ht.record_debug_meta = True
    acts_ht = coord_ht.select_actions(tok_b, ev_b, el_b, desc_b, lc_b)
    assert np.array_equal(acts_ht, np.array([1, 1], dtype=np.int32))
    assert coord_ht.last_batch_debug is not None
    assert abs(float(coord_ht.last_batch_debug["q_s2_cand"][0]) - 0.76) < 1.0e-4
    assert abs(float(coord_ht.telemetry.to_dict()["bayes_ess_ratio"]) - ess_ht_exp) < 1.0e-4

    sp_not_ht = _HtInfoNceMockPool(unique_pps=False)
    coord_not_ht = eval_search_tpu.DesignCSearchCoordinator(
        eval_search_tpu.SearchEvalConfig(
            search_mode="design_c_2stage",
            cand_ckpt="__syn__",
            privq_ckpt="",
            open_leaf_mode="vpub_actor",
            skip_stage1_privq=True,
            infonce_unique_pps=False,
            target_ess_ratio=0.45,
            beta_mag=0.0,
            tau=0.10,
            c_q=1.0,
            k1_worlds=4,
            k_worlds=4,
            wave_size=8,
            guard_mode="sparta_ev",
            host_stage2_post=True,
        ),
        actor_forward_fn=_actor_fn,
        search_pool=sp_not_ht,
    )
    coord_not_ht.record_debug_meta = True
    coord_not_ht.select_actions(tok_b, ev_b, el_b, desc_b, lc_b)
    assert coord_not_ht.last_batch_debug is not None
    assert float(coord_not_ht.last_batch_debug["q_s2_cand"][0]) < 0.745
    assert float(coord_not_ht.telemetry.to_dict()["bayes_ess_ratio"]) >= 0.449

    # (b) Pass 1b (Stage-1) + Pass 1c (lw==0) together: Pass 1c forwards non-None encoded (padded
    # to _INFONCE_G_BUCKETS) to InfoNCE and both Stage-1 & Pass 1c preserve beta=1.0 HT weights.
    tok_mix = tok_b.copy()
    tok_mix[1, TOK_MATCH_ROW, TOK_MATCH_COL_LIVE_WALL] = 0.0
    tok_mix[1, TOK_MATCH_ROW, TOK_MATCH_COL_LIVE_WALL_LT4] = 1.0
    tok_mix[1, TOK_MATCH_ROW, TOK_MATCH_COL_IS_HAITEI] = 1.0
    sp_mix = _HtInfoNceMockPool(unique_pps=True)
    cfg_mix = eval_search_tpu.SearchEvalConfig(
        search_mode="design_c_2stage",
        cand_ckpt="__syn__",
        privq_ckpt="__syn__",
        open_leaf_mode="vpub_actor",
        skip_stage1_privq=False,
        allow_stage1_override=True,
        rollout_depth=0,
        enable_live_wall_le3_solver=True,
        lw_exact_max=0,
        infonce_unique_pps=True,
        target_ess_ratio=0.45,
        beta_mag=0.0,
        tau=0.10,
        c_q=1.0,
        k1_worlds=4,
        k_worlds=4,
        wave_size=8,
        guard_mode="sparta_ev",
        host_stage2_post=True,
    )

    def _s1_privq_fn(_p: Any, tok_w: jax.Array, *_: Any) -> jax.Array:
        q_out = np.zeros((int(tok_w.shape[0]), 4, MAX_ACTIONS_BK), dtype=np.float32)
        q_out[:, 0, 1] = 1.0
        return jnp.asarray(q_out)

    coord_mix = eval_search_tpu.DesignCSearchCoordinator(
        cfg_mix,
        actor_forward_fn=_actor_fn,
        stage1_privq_fn=_s1_privq_fn,
        privq_params={},
        search_pool=sp_mix,
    )
    coord_mix.record_debug_meta = True
    acts_mix = coord_mix.select_actions(tok_mix, ev_b, el_b, desc_b, lc_b)
    assert np.array_equal(acts_mix, np.array([1, 1], dtype=np.int32))
    assert len(sp_mix.seen_calls) == 2
    assert all(
        enc_sz in set(eval_search_tpu._INFONCE_G_BUCKETS) for _, _, enc_sz in sp_mix.seen_calls
    ), f"Expected Pass 1b + Pass 1c to forward bucketed encoded to InfoNCE, got {sp_mix.seen_calls}"
    assert coord_mix.last_batch_debug is not None
    assert abs(float(coord_mix.last_batch_debug["q_s1_cand"][0]) - 0.76) < 1.0e-4
    assert abs(float(coord_mix.last_batch_debug["q_s2_cand"][1]) - 0.76) < 1.0e-4
    assert abs(float(coord_mix.telemetry.to_dict()["bayes_ess_ratio"]) - ess_ht_exp) < 1.0e-4


def main() -> int:
    tests = [
        test_hard_turn_mask_public_invariance_and_triggers,
        test_ess_bayes_weights_valid_mask_and_ess_floor,
        test_theorem_g4_jensen_gap_nonneg_and_strict_on_disagreement,
        test_completed_q_positive_support_and_cert_bottom_mask,
        test_opd_skew_kl_loss_grad_finite_diff_padded_and_revival,
        test_stage1_privq_broadcast_exact_parity_and_eval_cli,
        test_s0c_eq_logits_fail_fast_and_stage1_ban,
        test_s0c_twin_mass_merge_shortlist_dedup_and_sashikomi,
        test_s0c_epistemic_floor_and_4way_safety_guard,
        test_s0c_k1_gt_k2_mfmc_cv_variance_reduction_and_latched_blend,
        test_s0c_ura_certified_certbottom_and_lw3_keiten_routing,
        test_r3b_twin_logaddexp_mass_conservation_and_prior_pinning,
        test_r3b_replay_logger_11_search_fields_and_dir_split,
        test_r3b_speed_defaults_and_e1_e3_safe_skip,
        test_w5a_dynamic_shortlist_and_grouped_rollout,
        test_w5a_stage0_high_conf_cap_and_cert_bottom_unconditional,
        test_w5a_s1_disagree_z_min_and_p2_guard_exemptions_and_cli,
        test_w6c_sparta_ev_guard_vs_welch_antifilter,
        test_w6c_host_stage2_post_np_parity,
        test_w6c_tactical_only_and_h6_active_compaction_parity,
        test_s1_opd_p0_1_guard_reject_reverts_sigma_star_and_w_surp,
        test_s1_shift_invariant_completed_q_and_skip_stage1,
        test_s1_pathb_p1_1_p1_2_p0_3_vpub_vgrp_infonce_and_opd_shards,
        test_sol_fix1_infonce_bucket_pad_and_zero_eager_pad,
        test_sol_fix2_ragged_stage2_wave_packing_and_paused_lanes,
        test_sol_fix4_async_vpub_cleanup_overlap_and_parity,
        test_sol_fix5_zeros_ban_dev_single_device_put_parity,
        test_pathb_v73_vpub_infonce_opd_shards_and_guards,
        test_rank2_infonce_unique_pps_ht_unbiased_and_ess_floor,
        test_rank3_hybrid_sparta_z_min_and_risky_di_guard_parity,
        test_bucket_b_oorasu_contest_gate_ht_bypass_and_pass1c_infonce,
        test_actor_minibatch_loss_opd_hook_parity_and_1ply_trainer,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"ALL {len(tests)} TESTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
