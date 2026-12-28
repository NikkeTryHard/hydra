"""CPU unit and JAX gradient/training tests for Report #9 Wave B distillation (`B0 + B1`)."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import math
import os
import sys
import tempfile
import types
from pathlib import Path
from typing import Self

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "hydra3_tpu")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from hydra3_v8.distill_r9_wave_b_tpu import (  # noqa: E402
    FORBIDDEN_EVAL_SEEDS,
    PL120_SCALE,
    Z_80,
    Z_90,
    DistillConfig,
    assert_disjoint_clusters,
    distill_actor_tpu,
    evaluate_bank_c_gate_np,
    evaluate_student_bank_c_gate_np,
    is_trainable_param,
    kish_bessel_paired_stats_np,
    make_stratified_batches,
    masked_categorical_fkl_loss,
    nominate_bank_a_challenger_np,
    predict_actor_probs_batched,
    save_distilled_checkpoint,
    validate_internal_opp_ckpt,
    validate_wave_b_seed,
    verify_bank_b_root_np,
)


def _install_safetensors_shim_if_missing() -> None:
    """Provide a working pure-Python `safetensors` shim when running under local pixi CPU."""
    if "safetensors" in sys.modules or importlib.util.find_spec("safetensors") is not None:
        return
    import json
    import struct

    st_mod = types.ModuleType("safetensors")
    st_np_mod = types.ModuleType("safetensors.numpy")
    st_mod.__spec__ = importlib.machinery.ModuleSpec("safetensors", loader=None)
    st_np_mod.__spec__ = importlib.machinery.ModuleSpec("safetensors.numpy", loader=None)

    def _raw_read(path: str | Path) -> tuple[dict[str, str], dict[str, np.ndarray]]:
        raw = Path(path).read_bytes()
        n = int(struct.unpack("<Q", raw[:8])[0])
        hdr = json.loads(raw[8 : 8 + n].decode("utf-8"))
        meta, pay = dict(hdr.pop("__metadata__", {})), memoryview(raw)[8 + n :]
        out = {
            k: np.frombuffer(pay[i["data_offsets"][0] : i["data_offsets"][1]], np.float32)
            .reshape(i["shape"])
            .copy()
            for k, i in hdr.items()
        }
        return meta, out

    class _SafeOpen:
        def __init__(self, path: str, framework: str = "numpy") -> None:
            self._meta, self._tensors = _raw_read(path)

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

        def keys(self) -> list[str]:
            return list(self._tensors.keys())

        def metadata(self) -> dict[str, str]:
            return dict(self._meta)

        def get_tensor(self, k: str) -> np.ndarray:
            return self._tensors[k]

    def _save_file(
        tensors: dict[str, np.ndarray], path: str, metadata: dict[str, str] | None = None
    ) -> None:
        hdr: dict[str, object] = {}
        if metadata:
            hdr["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
        chunks: list[bytes] = []
        off = 0
        for k in sorted(tensors):
            arr = np.ascontiguousarray(tensors[k], dtype=np.float32)
            raw = arr.tobytes()
            hdr[k] = {
                "dtype": "F32",
                "shape": list(arr.shape),
                "data_offsets": [off, off + len(raw)],
            }
            chunks.append(raw)
            off += len(raw)
        hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
        with open(path, "wb") as fh:
            fh.write(struct.pack("<Q", len(hb)) + hb)
            fh.writelines(chunks)

    def _load_file(path: str) -> dict[str, np.ndarray]:
        return _raw_read(path)[1]

    st_mod.__dict__["safe_open"] = _SafeOpen
    st_mod.__dict__["numpy"] = st_np_mod
    st_np_mod.__dict__["save_file"] = _save_file
    st_np_mod.__dict__["load_file"] = _load_file
    sys.modules["safetensors"] = st_mod
    sys.modules["safetensors.numpy"] = st_np_mod


_install_safetensors_shim_if_missing()

from hydra3_tpu.config import V72ModelConfig, make_v72_model_config, payoff_vector  # noqa: E402
from hydra3_tpu.safetensors_io import (  # noqa: E402
    compute_canary_logit_hash,
    expected_param_specs,
    init_model_params,
    load_safetensors_metadata,
    load_safetensors_params,
)


def _tiny_actor_cfg() -> V72ModelConfig:
    return V72ModelConfig(
        preset="tiny_wave_b",
        width=64,
        depth=2,
        heads=1,
        ff_dim=128,
        enable_event_gru=False,
        enable_attn_res=False,
        wire_version=6,
    )


def _make_synth_dataset(
    n_rows: int,
    params: dict[str, jax.Array],
    cfg: V72ModelConfig,
    seed: int,
    *,
    is_override: bool,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    tok = rng.normal(0.0, 0.25, size=(n_rows, 39, cfg.wire_width)).astype(np.float32)
    tok_u16 = (tok.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
    ev = np.zeros((n_rows, cfg.max_events), dtype=np.uint32)
    el = np.zeros((n_rows,), dtype=np.int32)
    db = np.full((n_rows, 32, 16), -1, dtype=np.int8)
    lc = rng.integers(3, 8, size=(n_rows,), dtype=np.int32)
    for i in range(n_rows):
        for k in range(int(lc[i])):
            db[i, k, 0] = k
            db[i, k, 1] = 1
            db[i, k, 3] = (k * 3 + i) % 34
            db[i, k, 7] = (k * 3 + i) % 34
    base_data = {
        "tok_pub": tok_u16,
        "events_u32": ev,
        "event_lens": el,
        "desc_bk": db,
        "legal_counts": lc,
    }
    pi0 = predict_actor_probs_batched(params, cfg, base_data, batch_size=min(32, max(4, n_rows)))
    tgt = pi0.copy()
    if is_override:
        for i in range(n_rows):
            k_n = int(lc[i])
            order = np.argsort(-pi0[i, :k_n])
            a0, a1 = int(order[0]), int(order[1])
            shift = min(0.12, 0.5 * float(pi0[i, a0]))
            tgt[i, a0] -= shift
            tgt[i, a1] += shift
    weights = (
        rng.uniform(0.5, 1.5, size=(n_rows,)).astype(np.float32)
        if is_override
        else np.ones(n_rows, dtype=np.float32)
    )
    return {**base_data, "target_q": tgt.astype(np.float32), "weights": weights}


def test_pl120_unit_conversion_exact() -> None:
    """Requirement 1: `u4 = payoff_vector('arena')` satisfies `100 * (u4 - 0.10) == (+90,+50,-10,-130)`."""
    u4 = np.asarray(payoff_vector("arena"), dtype=np.float64)
    np.testing.assert_allclose(u4, np.array([1.0, 0.6, 0.0, -1.2]), atol=1.0e-6)
    pl120 = PL120_SCALE * (u4 - 0.10)
    np.testing.assert_allclose(pl120, np.array([90.0, 50.0, -10.0, -130.0]), atol=1.0e-4)
    assert PL120_SCALE == 100.0


def test_kish_bessel_paired_se_uniform_weighted_and_guards() -> None:
    """Requirement 2a: Exact uniform SE, weighted Kish-Bessel formula, CRN pairing, and ESS<=1 guard."""
    rng = np.random.default_rng(75001)
    k = 64
    q0 = rng.normal(0.1, 0.5, size=k)
    q1 = q0 + rng.normal(0.05, 0.08, size=k)
    unif = np.full(k, 1.0 / k, dtype=np.float64)
    st_u = kish_bessel_paired_stats_np(q0, q1, unif)
    d = q1 - q0
    assert math.isclose(st_u.delta, float(np.mean(d)), rel_tol=0.0, abs_tol=1.0e-14)
    assert math.isclose(st_u.ess, float(k), rel_tol=0.0, abs_tol=1.0e-12)
    assert math.isclose(
        st_u.se, float(np.std(d, ddof=1) / math.sqrt(k)), rel_tol=0.0, abs_tol=1.0e-14
    )

    # Common per-world baseline cancels out bit-for-bit in paired contrast.
    noise_w = rng.normal(0.0, 10.0, size=k)
    st_shift = kish_bessel_paired_stats_np(q0 + noise_w, q1 + noise_w, unif)
    assert math.isclose(st_shift.delta, st_u.delta, rel_tol=0.0, abs_tol=1.0e-12)
    assert math.isclose(st_shift.se, st_u.se, rel_tol=0.0, abs_tol=1.0e-12)

    # Non-uniform weights match Kish-Bessel equation directly.
    raw_w = rng.exponential(1.0, size=k)
    p = raw_w / np.sum(raw_w)
    st_w = kish_bessel_paired_stats_np(q0, q1, raw_w)
    s2 = float(np.sum(p * p))
    exp_delta = float(np.sum(p * d))
    exp_se = math.sqrt((s2 / (1.0 - s2)) * float(np.sum(p * (d - exp_delta) ** 2)))
    assert math.isclose(st_w.ess, 1.0 / s2, rel_tol=1.0e-12)
    assert math.isclose(st_w.se, exp_se, rel_tol=1.0e-12)

    # Degenerate single-world ESS <= 1.0001 returns infinite SE safely.
    deg_w = np.zeros(k, dtype=np.float64)
    deg_w[0] = 1.0
    st_deg = kish_bessel_paired_stats_np(q0, q1, deg_w)
    assert st_deg.ess <= 1.0001 and math.isinf(st_deg.se)


def test_bank_a_nomination_and_bank_b_verify_all_gates() -> None:
    """Requirement 2b: Bank-A V2_ref nomination + Bank-B tilt, tail preservation, weights & rejection gates."""
    b = np.array([0.55, 0.25, 0.15, 0.05], dtype=np.float64)
    qh = np.array([0.00, 0.06, 0.05, -0.02], dtype=np.float64)
    qo = np.zeros((3, 4), dtype=np.float64)
    qo[0, 1] = 0.20  # Heavy leakage on action 1 -> D_A[1] = 0.06 - 0.05 = 0.01 < D_A[2] = 0.05
    nom = nominate_bank_a_challenger_np(b, qh, qo, lam=0.05, gam=0.25)
    assert nom.nominated and nom.a1_local == 2
    assert nom.d_a[2] > 0.0 and nom.p_pikl_a[2] > b[2]

    # Negative challenger is never nominated.
    nom_neg = nominate_bank_a_challenger_np(
        b, np.array([0.0, -0.01, -0.02, -0.03]), np.zeros((3, 4))
    )
    assert not nom_neg.nominated

    # Positive Bank-B verification root with 64 worlds per class.
    pi_full = np.array([0.50, 0.20, 0.15, 0.10, 0.05], dtype=np.float64)
    k = 64
    p_u = np.full(k, 1.0 / k, dtype=np.float64)
    q0_c0 = np.zeros(k)
    q1_c0 = np.full(k, 0.08) + np.linspace(-0.01, 0.01, k)
    q0_c1 = np.zeros(k)
    q1_c1 = np.full(k, 0.05) + np.linspace(-0.01, 0.01, k)
    teacher_s = np.array([nom.p_pikl_a[0], nom.p_pikl_a[2]], dtype=np.float64)

    res = verify_bank_b_root_np(
        pi_full, 0, 2, q0_c0, q1_c0, p_u, q0_c1, q1_c1, p_u, teacher_pi_s=teacher_s
    )
    assert res.override_mask and res.reject_reason == ""
    assert res.beta > 0.0 and res.moved_mass >= 0.005
    assert res.kl_full <= 0.05 + 1.0e-12 and res.tv_full <= 0.15 + 1.0e-12
    assert math.isclose(float(np.sum(res.q_full)), 1.0, abs_tol=1.0e-12)
    # Unscored tail actions {1, 3, 4} preserved verbatim.
    np.testing.assert_allclose(res.q_full[[1, 3, 4]], pi_full[[1, 3, 4]], atol=1.0e-14)
    # Exact Theorem #234 lower bound and reliability weight.
    exp_lcb = 100.0 * res.moved_mass * (res.delta_pool - Z_80 * res.se_pool)
    assert math.isclose(res.lcb_pool_pl120, exp_lcb, rel_tol=1.0e-12)
    exp_w = float(np.clip(exp_lcb / 0.25, 0.25, 2.0) * min(1.0, min(res.ess_0, res.ess_1) / 32.0))
    assert math.isclose(res.weight, exp_w, rel_tol=1.0e-12)

    # Rejection gate 1: low ESS (< 16).
    w_low = np.zeros(k)
    w_low[:10] = 0.1
    r_ess = verify_bank_b_root_np(
        pi_full, 0, 2, q0_c0, q1_c0, w_low, q0_c1, q1_c1, p_u, teacher_pi_s=teacher_s
    )
    assert (not r_ess.override_mask) and r_ess.reject_reason == "low_ess" and r_ess.weight == 0.0
    np.testing.assert_allclose(r_ess.q_full, pi_full, atol=1.0e-14)

    # Rejection gate 2: class-1 severe harm (lcb_1 < -0.50) even when pooled gain > +0.25.
    r_harm = verify_bank_b_root_np(
        pi_full,
        0,
        2,
        q0_c0,
        np.full(k, 0.20),
        p_u,
        q0_c1,
        np.full(k, -0.10),
        p_u,
        teacher_pi_s=teacher_s,
    )
    assert (not r_harm.override_mask) and r_harm.reject_reason == "class_harm"
    np.testing.assert_allclose(r_harm.q_full, pi_full, atol=1.0e-14)

    # Rejection gate 3: delta_0 <= 0 even when delta_1 is huge.
    r_d0 = verify_bank_b_root_np(
        pi_full,
        0,
        2,
        q0_c0,
        np.full(k, -0.002),
        p_u,
        q0_c1,
        np.full(k, 0.20),
        p_u,
        teacher_pi_s=teacher_s,
    )
    assert (not r_d0.override_mask) and r_d0.reject_reason == "delta0_le_0"

    # Rejection gate 4: gain below min_gain_pl120 (0.25).
    r_small = verify_bank_b_root_np(
        pi_full,
        0,
        2,
        q0_c0,
        np.full(k, 0.01),
        p_u,
        q0_c1,
        np.full(k, 0.01),
        p_u,
        teacher_pi_s=teacher_s,
    )
    assert (not r_small.override_mask) and r_small.reject_reason == "gain_below_min"

    # Rejection gate 5: high noise (delta_pool - z_80 * se_pool <= 0 -> beta == 0).
    noisy = np.where(np.arange(k) % 2 == 0, 0.50, -0.46)
    r_noisy = verify_bank_b_root_np(
        pi_full, 0, 2, q0_c0, noisy, p_u, q0_c1, noisy, p_u, teacher_pi_s=teacher_s
    )
    assert (not r_noisy.override_mask) and r_noisy.beta == 0.0

    # ESS damping check when min(ess_0, ess_1) == 20 (< 32).
    w_20 = np.zeros(k)
    w_20[:20] = 1.0 / 20.0
    r_20 = verify_bank_b_root_np(
        pi_full, 0, 2, q0_c0, q1_c0, w_20, q0_c1, q1_c1, p_u, teacher_pi_s=teacher_s
    )
    assert r_20.override_mask
    exp_w20 = float(np.clip(r_20.lcb_pool_pl120 / 0.25, 0.25, 2.0) * (20.0 / 32.0))
    assert math.isclose(r_20.weight, exp_w20, rel_tol=1.0e-12)


def test_bank_c_gate1_and_gate2_clustered_se_and_leakage() -> None:
    """Requirement 3: Cluster disjointness, exact cluster SE scaling, Gate 1 & Gate 2 checks."""
    # Disjoint cluster check must raise on overlap.
    with pytest.raises(ValueError, match="overlap"):
        assert_disjoint_clusters(np.array([1, 2, 3]), np.array([3, 4, 5]))

    # Construct 32 clusters, 4 roots per cluster (128 roots total) with identical values per cluster.
    n_cl, per_cl = 32, 4
    c_vals = np.linspace(0.02, 0.08, n_cl)  # arena delta per cluster
    val_cids = np.repeat(np.arange(1000, 1000 + n_cl, dtype=np.int64), per_cl)
    train_cids = np.arange(0, 500, dtype=np.int64)
    n = n_cl * per_cl
    pi_0 = np.tile(np.array([0.70, 0.30]), (n, 1))
    q_t = np.tile(np.array([0.55, 0.45]), (n, 1))
    q_c = np.column_stack([np.zeros(n), np.repeat(c_vals, per_cl)])
    ov = np.ones(n, dtype=bool)

    g1 = evaluate_bank_c_gate_np(pi_0, q_t, q_c, ov, val_cids, train_cids)
    assert g1.passed and g1.n_clusters == n_cl
    # Exact cluster SE matches ddof=1 SE across the 32 cluster gains (2x larger than naive i.i.d. SE).
    cl_gains = 100.0 * 0.15 * c_vals
    exp_se = float(np.std(cl_gains, ddof=1) / math.sqrt(n_cl))
    assert math.isclose(g1.g_tab, float(np.mean(cl_gains)), rel_tol=1.0e-12)
    assert math.isclose(g1.se_cluster, exp_se, rel_tol=1.0e-12)
    assert math.isclose(g1.lcb90, g1.g_tab - Z_90 * g1.se_cluster, rel_tol=1.0e-12)

    # Gate 1 fails when override gain < 0.25 PL120.
    g1_low = evaluate_bank_c_gate_np(pi_0, q_t, q_c * 0.1, ov, val_cids, train_cids)
    assert (not g1_low.passed) and ("g_tab_ov_below_min" in g1_low.fail_reasons)

    # Gate 2 PASS case: student moves argmax to a1 (greedy > 0), retains >= 50%, anchor KL <= 0.010, top1 >= 98.5%.
    pi_st = np.tile(np.array([0.45, 0.55]), (n, 1))
    anc0 = np.tile(np.array([0.80, 0.15, 0.05]), (200, 1))
    anc_st = np.tile(np.array([0.79, 0.16, 0.05]), (200, 1))
    g2 = evaluate_student_bank_c_gate_np(pi_0, pi_st, q_c, g1.g_tab, val_cids, anc0, anc_st)
    assert g2.passed and g2.retention_ratio >= 0.50 and g2.g_greedy > 0.0
    assert g2.anchor_kl <= 0.010 and g2.anchor_top1_agree == 1.0

    # Gate 2 FAIL on anchor KL > 0.010 and top-1 < 98.5%.
    anc_bad = np.tile(np.array([0.40, 0.55, 0.05]), (200, 1))
    g2_bad = evaluate_student_bank_c_gate_np(pi_0, pi_st, q_c, g1.g_tab, val_cids, anc0, anc_bad)
    assert (not g2_bad.passed) and ("anchor_kl_above_max" in g2_bad.fail_reasons)
    assert "anchor_top1_below_min" in g2_bad.fail_reasons

    # Gate 2 FAIL when greedy does not beat g5120 (student never flips argmax).
    pi_noflip = np.tile(np.array([0.58, 0.42]), (n, 1))
    g2_gr = evaluate_student_bank_c_gate_np(pi_0, pi_noflip, q_c, g1.g_tab, val_cids, anc0, anc_st)
    assert (not g2_gr.passed) and ("greedy_le_base" in g2_gr.fail_reasons)

    # MAJOR #4 regression: out-of-pair argmax flip to unverified a2 MUST NOT be credited +g_greedy,
    # and both out-of-pair flip rate (>0.01) and tail-mass drift (>0.02) MUST fail Gate 2.
    a0_arr = np.zeros(n, dtype=np.int32)
    a1_arr = np.ones(n, dtype=np.int32)
    nom_mask = np.ones(n, dtype=bool)
    p0_full = np.tile(np.array([0.50, 0.30, 0.20, 0.0]), (n, 1))
    # Student puts argmax on unverified a2=2 (`0.42 > 0.38 > 0.20`) while st_pair=[0.20, 0.38] looks like a1 won!
    ps_full_oop = np.tile(np.array([0.20, 0.38, 0.42, 0.0]), (n, 1))
    g2_oop = evaluate_student_bank_c_gate_np(
        p0_full[:, :2],
        ps_full_oop[:, :2],
        q_c,
        g1.g_tab,
        val_cids,
        anc0,
        anc_st,
        pi_0_full=p0_full,
        pi_student_full=ps_full_oop,
        a0_idx=a0_arr,
        a1_idx=a1_arr,
        nominated_mask=nom_mask,
    )
    assert g2_oop.g_greedy == 0.0 and g2_oop.greedy_override_rate == 0.0
    assert g2_oop.out_of_pair_flip_count == n and g2_oop.out_of_pair_flip_rate == 1.0
    assert g2_oop.mean_tail_drift > 0.20
    assert (not g2_oop.passed) and ("greedy_le_base" in g2_oop.fail_reasons)
    assert "out_of_pair_flip_above_max" in g2_oop.fail_reasons
    assert "tail_drift_above_max" in g2_oop.fail_reasons

    # Clean in-pair student with half non-nominated roots: only nominated roots credited & collateral tracked.
    nom_half = np.arange(n) < (n // 2)
    ps_full_clean = p0_full.copy()
    ps_full_clean[nom_half] = np.array([0.35, 0.45, 0.20, 0.0])  # exact 0.0 tail drift, flips to a1
    q_c_half = np.where(nom_half[:, None], q_c, 0.0)
    g2_clean = evaluate_student_bank_c_gate_np(
        p0_full[:, :2],
        ps_full_clean[:, :2],
        q_c_half,
        0.5 * g1.g_tab,
        val_cids,
        anc0,
        anc_st,
        pi_0_full=p0_full,
        pi_student_full=ps_full_clean,
        a0_idx=a0_arr,
        a1_idx=a1_arr,
        nominated_mask=nom_half,
    )
    assert g2_clean.passed and g2_clean.out_of_pair_flip_count == 0
    assert g2_clean.mean_tail_drift < 1.0e-12 and g2_clean.non_nom_kl == 0.0
    assert g2_clean.non_nom_top1_agree == 1.0 and g2_clean.greedy_override_rate == 1.0
    # Collateral damage on non-nominated roots MUST fail Gate 2 via `non_nom_kl_above_max`.
    ps_full_col = ps_full_clean.copy()
    ps_full_col[~nom_half] = np.array([0.20, 0.50, 0.30, 0.0])
    g2_col = evaluate_student_bank_c_gate_np(
        p0_full[:, :2],
        ps_full_col[:, :2],
        q_c_half,
        0.5 * g1.g_tab,
        val_cids,
        anc0,
        anc_st,
        pi_0_full=p0_full,
        pi_student_full=ps_full_col,
        a0_idx=a0_arr,
        a1_idx=a1_arr,
        nominated_mask=nom_half,
    )
    assert (not g2_col.passed) and ("non_nom_kl_above_max" in g2_col.fail_reasons)
    assert g2_col.non_nom_top1_agree == 0.0


def test_anti_leakage_validators() -> None:
    """Requirement 5a: Reject forbidden eval seeds and external opponent checkpoints."""
    for s in FORBIDDEN_EVAL_SEEDS:
        with pytest.raises(ValueError, match="forbidden"):
            validate_wave_b_seed(s)
    assert validate_wave_b_seed(751000) == 751000
    assert validate_wave_b_seed(764000) == 764000

    for bad_p in (
        "/content/ext_opps/mortal_0308.safetensors",
        "/content/ext_opps/epsilon_v760.weights.bin",
        "/content/ext_opps/hydra_v711.safetensors",
        "/content/runs/v71_actor.safetensors",
    ):
        with pytest.raises(ValueError, match="forbidden"):
            validate_internal_opp_ckpt(bad_p)
    with pytest.raises(ValueError, match="opp_type='v72'"):
        validate_internal_opp_ckpt(
            "/content/runs/v8_ckpts/bc_actor.latest.safetensors", opp_type="mortal0308"
        )
    for ok_p in (
        "/content/runs/v8_phase3_long_rnad_5120g/actor.eval_ema.safetensors",
        "/content/runs/v8_ckpts/rl_g1792_actor.eval_ema.safetensors",
        "/content/runs/v8_ckpts/rl_g1280_actor.eval_ema.safetensors",
        "/content/runs/v8_ckpts/bc_actor.latest.safetensors",
    ):
        assert validate_internal_opp_ckpt(ok_p) == ok_p


def test_masked_categorical_fkl_exact_zero_and_gradient() -> None:
    """Requirement 4a: Exact 0 loss & 0 grad when pi==q, and exact dL/dz == pi - q on legal slots."""
    rng = np.random.default_rng(75002)
    b, k_max = 6, 32
    lc = jnp.asarray([2, 3, 5, 8, 14, 32], dtype=jnp.int32)
    valid = np.arange(k_max)[None, :] < np.asarray(lc)[:, None]

    # Build exact q with some legal zeros and garbage logits on illegal slots.
    q_np = np.zeros((b, k_max), dtype=np.float32)
    z_match = rng.uniform(-1.0e5, 1.0e5, size=(b, k_max)).astype(np.float32)
    for i in range(b):
        k_n = int(lc[i])
        raw = rng.uniform(0.05, 1.0, size=k_n).astype(np.float32)
        q_np[i, :k_n] = raw / np.sum(raw)
        z_match[i, :k_n] = np.log(q_np[i, :k_n])

    w_ones = jnp.ones((b,), dtype=jnp.float32)
    loss_0, kl_0 = masked_categorical_fkl_loss(jnp.asarray(z_match), jnp.asarray(q_np), lc, w_ones)
    grad_0 = jax.grad(lambda z: masked_categorical_fkl_loss(z, jnp.asarray(q_np), lc, w_ones)[0])(
        jnp.asarray(z_match)
    )
    assert abs(float(loss_0)) < 1.0e-6
    np.testing.assert_allclose(np.asarray(kl_0), 0.0, atol=1.0e-6)
    np.testing.assert_allclose(np.asarray(grad_0), 0.0, atol=1.0e-6)

    # Arbitrary logits with a legal slot having q_k == 0 and huge garbage on illegal slots.
    q_np[2, 4] = 0.0
    q_np[2, :5] /= np.sum(q_np[2, :5])
    z_rand = rng.normal(0.0, 1.5, size=(b, k_max)).astype(np.float32)
    z_rand[~valid] = 1.0e6
    w_row = jnp.asarray([1.0], dtype=jnp.float32)
    for i in range(b):
        zi = jnp.asarray(z_rand[i : i + 1])
        qi = jnp.asarray(q_np[i : i + 1])
        lci = lc[i : i + 1]
        gi = np.asarray(
            jax.grad(lambda z, _q=qi, _l=lci: masked_categorical_fkl_loss(z, _q, _l, w_row)[0])(zi)
        )[0]
        k_n = int(lc[i])
        ex = np.exp(z_rand[i, :k_n] - np.max(z_rand[i, :k_n]))
        pi_i = ex / np.sum(ex)
        np.testing.assert_allclose(gi[:k_n], pi_i - q_np[i, :k_n], atol=1.0e-6)
        np.testing.assert_allclose(gi[k_n:], 0.0, atol=0.0)


def test_5m_clean_trainable_mask_and_stratified_batching() -> None:
    """Requirement 4b: Verify `5m_clean` trainable splits and 50/50 stratified minibatch structure."""
    cfg_5m = make_v72_model_config("5m_clean")
    specs = expected_param_specs(cfg_5m)
    sc_keys = {k for k in specs if is_trainable_param(k, "scorer_only")}
    assert "final_norm.gamma" in sc_keys
    assert all(k.startswith("scorer.") or k == "final_norm.gamma" for k in sc_keys)
    assert not any(
        k.startswith(("stem.", "layers.", "event_gru.", "critic.", "belief.")) for k in sc_keys
    )
    assert len(sc_keys) == sum(1 for k in specs if k.startswith("scorer.")) + 1
    assert all(is_trainable_param(k, "full_actor") for k in specs)

    cfg = _tiny_actor_cfg()
    p0 = init_model_params(cfg, seed=11)
    ov = _make_synth_dataset(10, p0, cfg, 75101, is_override=True)
    anc = _make_synth_dataset(12, p0, cfg, 75102, is_override=False)
    batches = list(
        make_stratified_batches(ov, anc, batch_size=8, epochs=2, lambda_anc=1.0, seed=75103)
    )
    assert len(batches) == 2 * math.ceil(10 / 4)
    for mb in batches:
        assert mb["tok_pub"].shape[0] == 8
        assert int(np.sum(mb["is_override"])) == 4
        assert int(np.sum(~mb["is_override"])) == 4
        np.testing.assert_allclose(mb["weights"][4:], 1.0, atol=0.0)


def test_distill_full_actor_vs_scorer_only_early_stop_and_ckpt_roundtrip() -> None:
    """Requirement 4c: End-to-end JAX distillation (`full_actor`, `scorer_only`, early-stop, safetensors)."""
    cfg = _tiny_actor_cfg()
    p0 = init_model_params(cfg, seed=42)
    p0_np = {k: np.asarray(v, dtype=np.float32).copy() for k, v in p0.items()}
    ov = _make_synth_dataset(16, p0, cfg, 75201, is_override=True)
    anc = _make_synth_dataset(16, p0, cfg, 75202, is_override=False)

    # 1. Full-actor mode lowers override KL, updates trunk+scorer, keeps critic/belief bit-identical.
    res_full = distill_actor_tpu(
        p0,
        cfg,
        ov,
        anc,
        DistillConfig(
            mode="full_actor",
            lr=5.0e-3,
            batch_size=8,
            epochs=3,
            anchor_kl_stop=0.5,
            eval_every_steps=4,
            seed=75203,
        ),
    )
    assert not res_full.early_stopped and res_full.steps_run == 12
    assert res_full.final_ov_kl < res_full.history[0]["ov_kl"]
    assert not np.array_equal(np.asarray(res_full.params["layers.0.w_o"]), p0_np["layers.0.w_o"])
    assert not np.array_equal(np.asarray(res_full.params["scorer.w_out"]), p0_np["scorer.w_out"])
    for k, v0 in p0_np.items():
        if k.startswith(("critic.", "belief.")):
            np.testing.assert_array_equal(np.asarray(res_full.params[k]), v0)

    # 2. Scorer-only mode lowers override KL while keeping ALL trunk/critic/belief bit-identical.
    res_sc = distill_actor_tpu(
        p0,
        cfg,
        ov,
        anc,
        DistillConfig(
            mode="scorer_only",
            lr=5.0e-3,
            batch_size=8,
            epochs=3,
            anchor_kl_stop=0.5,
            eval_every_steps=4,
            seed=75204,
        ),
    )
    assert not res_sc.early_stopped and res_sc.steps_run == 12
    assert res_sc.final_ov_kl < res_sc.history[0]["ov_kl"]
    assert not np.array_equal(np.asarray(res_sc.params["scorer.w_out"]), p0_np["scorer.w_out"])
    for k, v0 in p0_np.items():
        if not is_trainable_param(k, "scorer_only"):
            np.testing.assert_array_equal(np.asarray(res_sc.params[k]), v0)

    # 3. MAJOR #3 regression: early-stop on eval 1 rolls back safely to initial p0 (`anchor_kl == 0.0`).
    res_es = distill_actor_tpu(
        p0,
        cfg,
        ov,
        anc,
        DistillConfig(
            mode="full_actor",
            lr=1.0e-1,
            batch_size=8,
            epochs=5,
            anchor_kl_stop=1.0e-4,
            eval_every_steps=1,
            seed=75205,
        ),
    )
    assert res_es.early_stopped and res_es.stop_reason == "anchor_kl_exceeded"
    assert (
        res_es.steps_run == 1 and res_es.final_anchor_kl > 1.0e-4 and res_es.best_anchor_kl == 0.0
    )
    for k, v0 in p0_np.items():
        np.testing.assert_array_equal(np.asarray(res_es.params[k]), v0)
    pr_es_anc = predict_actor_probs_batched(res_es.params, cfg, anc, batch_size=8)
    np.testing.assert_allclose(pr_es_anc, anc["target_q"], atol=1.0e-6)

    # 4. Checkpoint save/load round-trip + MAJOR #6 regression (preserve parent critic base_meta verbatim).
    with tempfile.TemporaryDirectory() as td:
        ckpt_p = Path(td) / "actor_wave_b_full_actor.safetensors"
        parent_meta = {"privq_factorization_a": "true", "enable_dist_q_rank4": "true"}
        canary = save_distilled_checkpoint(
            ckpt_p,
            res_full.params,
            cfg,
            base_meta=parent_meta,
            git_sha="deadbeef",
            step=res_full.steps_run,
            total_decisions=96,
            mode="full_actor",
            parent_ckpt="/content/runs/v8_phase3_long_rnad_5120g/actor.eval_ema.safetensors",
        )
        assert len(canary) == 16
        meta = load_safetensors_metadata(ckpt_p)
        assert meta["arch"] == cfg.preset and meta["wire_version"] == "6"
        assert meta["canary_logit_hash"] == canary and meta["distill_wave"] == "r9_wave_b"
        assert meta["privq_factorization_a"] == "true"
        assert meta["enable_dist_q_rank4"] == "true"
        loaded = load_safetensors_params(ckpt_p, cfg, strict=True)
        assert compute_canary_logit_hash(loaded, cfg) == canary
        pr_before = predict_actor_probs_batched(res_full.params, cfg, ov, batch_size=8)
        pr_after = predict_actor_probs_batched(loaded, cfg, ov, batch_size=8)
        np.testing.assert_allclose(pr_before, pr_after, atol=0.0)
