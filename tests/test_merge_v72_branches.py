"""Fast CPU unit tests for scripts/merge_v72_branches.py (MRG-3: SLERP, Bone Soups, RegMean++)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import merge_v72_branches as mrg_mod  # noqa: E402
from _common.safetensors_io import (  # noqa: E402
    read_safetensors_header,
    read_tensor_f32,
    sha256_file,
    write_safetensors_atomic,
)


def _make_meta(
    *,
    gen: int = 320,
    ema_kind: str = "edm2_0075",
    is_ema: str = "true",
    enable_s3_equiv: str = "true",
    arch: str = "5m_clean",
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    meta: dict[str, str] = {
        "arch": arch,
        "backend": "tier2",
        "git_sha": "testsha01",
        "opt_mode": "pion",
        "privq_factorization_a": "true",
        "wire_version": "7",
        "wire_features_v2": "true",
        "enable_event_gru": "true",
        "enable_s3_equiv": enable_s3_equiv,
        "directed_graph_bias": "true",
        "enable_cand_direct": "true",
        "ema_kind": ema_kind,
        "is_ema": is_ema,
        "gen": str(gen),
        "total_decisions": str(gen * 65536),
    }
    if extra:
        meta.update(extra)
    return meta


def _write_ckpt(path: Path, tensors: dict[str, np.ndarray], meta: dict[str, str]) -> Path:
    write_safetensors_atomic(
        path,
        {k: np.asarray(v, dtype=np.float32) for k, v in tensors.items()},
        meta,
    )
    return path


def _load_ckpt(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    info, meta, base = read_safetensors_header(path)
    out: dict[str, np.ndarray] = {}
    with path.open("rb") as fh:
        for k, entry in info.items():
            out[k] = read_tensor_f32(fh, base, entry, k, path).copy()
    return out, meta


def _make_s3_mini_5m_tensors(
    rng: np.random.Generator, *, w: int = 8, f: int = 16
) -> dict[str, np.ndarray]:
    """Create a miniature S3-equivariant checkpoint with exact 5m_clean tensor names."""
    sb1 = rng.standard_normal((w, w)).astype(np.float64)
    sb1 /= np.linalg.norm(sb1, axis=-1, keepdims=True)
    sb2 = rng.standard_normal((w, w)).astype(np.float64)
    sb2 /= np.linalg.norm(sb2, axis=-1, keepdims=True)

    raw: dict[str, np.ndarray] = {
        "stem.w": rng.standard_normal((w, 12)).astype(np.float32) * 0.2,
        "stem.pos_emb": rng.standard_normal((39, w)).astype(np.float32) * 0.1,
        "stem.gamma": np.ones((w,), dtype=np.float32),
        "event_gru.emb_table": rng.standard_normal((56, 8)).astype(np.float32) * 0.1,
        "event_gru.gru_wx": rng.standard_normal((8, 24)).astype(np.float32) * 0.2,
        "event_gru.gru_bx": rng.standard_normal((24,)).astype(np.float32) * 0.1,
        "layers.0.gamma_pre_attn": np.ones((w,), dtype=np.float32),
        "layers.0.w_qgkv": rng.standard_normal((4 * w, w)).astype(np.float32) * 0.2,
        "layers.0.gamma_q": np.ones((w,), dtype=np.float32),
        "layers.0.gamma_k": np.ones((w,), dtype=np.float32),
        "layers.0.w_o": rng.standard_normal((w, w)).astype(np.float32) * 0.2,
        "layers.0.gamma_pre_ffn": np.ones((w,), dtype=np.float32),
        "layers.0.w_gate_up": rng.standard_normal((2 * f, w)).astype(np.float32) * 0.2,
        "layers.0.w_down": rng.standard_normal((w, f)).astype(np.float32) * 0.2,
        "final_norm.gamma": np.ones((w,), dtype=np.float32),
        "scorer.w_tile_prim": rng.standard_normal((w, w)).astype(np.float32) * 0.2,
        "scorer.w_cand_feat": rng.standard_normal((w, 6)).astype(np.float32) * 0.2,
        "scorer.b": rng.standard_normal((w,)).astype(np.float32) * 0.1,
        "scorer.w_mid": rng.standard_normal((w, w)).astype(np.float32) * 0.2,
        "scorer.b_mid": rng.standard_normal((w,)).astype(np.float32) * 0.1,
        "scorer.w_out": rng.standard_normal((w,)).astype(np.float32) * 0.2,
        "scorer.b_out": rng.standard_normal((1,)).astype(np.float32) * 0.1,
        "belief.w_b1_seat": rng.standard_normal((6, w)).astype(np.float32) * 0.2,
        "belief.w_b1_tile": rng.standard_normal((6, w)).astype(np.float32) * 0.2,
        "belief.w_b1_red5": rng.standard_normal((3 * 6, w)).astype(np.float32) * 0.2,
        "belief.b1_bias": rng.standard_normal((4, 37)).astype(np.float32) * 0.1,
        "belief.w_b2_wait": rng.standard_normal((3, w)).astype(np.float32) * 0.2,
        "belief.b_b2_wait": rng.standard_normal((3,)).astype(np.float32) * 0.1,
        "belief.w_b2_danger": rng.standard_normal((3, w)).astype(np.float32) * 0.2,
        "belief.b_b2_danger": rng.standard_normal((3,)).astype(np.float32) * 0.1,
        "reading.w_opp_seat": rng.standard_normal((8, w)).astype(np.float32) * 0.2,
        "reading.b_opp_seat": rng.standard_normal((8,)).astype(np.float32) * 0.1,
        "reading.w_tile_dpts": rng.standard_normal((3, w)).astype(np.float32) * 0.2,
        "reading.b_tile_dpts": rng.standard_normal((3,)).astype(np.float32) * 0.1,
        "critic.pma_seeds": rng.standard_normal((4, w)).astype(np.float32) * 0.2,
        "critic.w_in": rng.standard_normal((w, 4 * w)).astype(np.float32) * 0.2,
        "critic.b_in": rng.standard_normal((w,)).astype(np.float32) * 0.1,
        "critic.w_sb1": sb1.astype(np.float32),
        "critic.w_sb2": sb2.astype(np.float32),
        "critic.alpha_sb1": np.array([0.25], dtype=np.float32),
        "critic.alpha_sb2": np.array([0.25], dtype=np.float32),
        "critic.w_rank4": rng.standard_normal((16, w)).astype(np.float32) * 0.2,
        "critic.b_rank4": rng.standard_normal((16,)).astype(np.float32) * 0.1,
        "critic.w_hlgauss": rng.standard_normal((21, w)).astype(np.float32) * 0.2,
        "critic.b_hlgauss": rng.standard_normal((21,)).astype(np.float32) * 0.1,
    }
    return mrg_mod.project_s3_equiv_numpy(raw)


def test_shared_anchor_gate_rejects_independent_seeds(tmp_path: Path) -> None:
    """Strictly reject early anchors, predating branches, mismatched parents, and independent seeds."""
    w = {"layers.0.w_o": np.eye(4, dtype=np.float32)}

    # 1. Anchor gen < 64 rejected unless --force-early-anchor.
    early_anc = _write_ckpt(tmp_path / "early_anc.safetensors", w, _make_meta(gen=16))
    b1 = _write_ckpt(tmp_path / "b1.safetensors", w, _make_meta(gen=320))
    b2 = _write_ckpt(tmp_path / "b2.safetensors", w, _make_meta(gen=320))
    with pytest.raises(ValueError, match="min_anchor_gen"):
        mrg_mod.validate_branch_ancestry(early_anc, [b1, b2], mode="slerp")
    mrg_mod.validate_branch_ancestry(early_anc, [b1, b2], mode="slerp", force_early_anchor=True)

    # 2. Branch predating mature anchor rejected.
    anc = _write_ckpt(tmp_path / "anc.safetensors", w, _make_meta(gen=320))
    anc_sha = sha256_file(anc)
    old_b = _write_ckpt(tmp_path / "old_b.safetensors", w, _make_meta(gen=128))
    with pytest.raises(ValueError, match="predates anchor"):
        mrg_mod.validate_branch_ancestry(anc, [old_b, b2], mode="slerp")

    # 3. Conflicting parent_ckpt_sha256 rejected.
    p_ok = _write_ckpt(
        tmp_path / "p_ok.safetensors",
        w,
        _make_meta(gen=640, extra={"parent_ckpt_sha256": anc_sha[:16]}),
    )
    p_bad = _write_ckpt(
        tmp_path / "p_bad.safetensors",
        w,
        _make_meta(gen=640, extra={"parent_ckpt_sha256": "deadbeef12345678"}),
    )
    with pytest.raises(ValueError, match="mismatched ancestry"):
        mrg_mod.validate_branch_ancestry(anc, [p_ok, p_bad], mode="slerp")

    # 4. Independent from-scratch seeds without matching parent SHA rejected.
    s1 = _write_ckpt(
        tmp_path / "s1.safetensors",
        w,
        _make_meta(gen=640, extra={"from_scratch": "true", "seed": "741001"}),
    )
    s2 = _write_ckpt(
        tmp_path / "s2.safetensors",
        w,
        _make_meta(gen=640, extra={"from_scratch": "true", "seed": "741002"}),
    )
    with pytest.raises(ValueError, match="independent from-scratch seeds"):
        mrg_mod.validate_branch_ancestry(anc, [s1, s2], mode="slerp")

    # 5. Valid sibling branches sharing anchor SHA pass (even across CUDA '1' vs TPU 'true').
    p_cuda = _write_ckpt(
        tmp_path / "p_cuda.safetensors",
        w,
        _make_meta(
            gen=640,
            is_ema="1",
            extra={
                "backend": "cuda",
                "privq_factorization_a": "1",
                "enable_s3_equiv": "1",
                "parent_ckpt_sha256": anc_sha[:16],
            },
        ),
    )
    anc_m, br_ms, _ = mrg_mod.validate_branch_ancestry(anc, [p_ok, p_cuda], mode="slerp")
    assert anc_m is not None and len(br_ms) == 2


def test_slerp_norm_preservation_karcher_order_invariance_and_liti(tmp_path: Path) -> None:
    """Verify exact SLERP norm preservation, M=3 Karcher invariance, LITI, and S3 preservation."""
    rng = np.random.default_rng(101)
    anc_t = _make_s3_mini_5m_tensors(rng)

    # Construct orthogonal S3-equivariant task vectors of exact equal norm r=2.0 on layers.0.w_o.
    d1_raw = _make_s3_mini_5m_tensors(np.random.default_rng(102))
    d2_raw = _make_s3_mini_5m_tensors(np.random.default_rng(103))
    d3_raw = _make_s3_mini_5m_tensors(np.random.default_rng(104))

    w_shape = anc_t["layers.0.w_o"].shape
    e1 = np.zeros(w_shape, dtype=np.float32)
    e2 = np.zeros(w_shape, dtype=np.float32)
    e3 = np.zeros(w_shape, dtype=np.float32)
    e1[0, 0] = 2.0
    e2[0, 1] = 2.0
    e3[0, 2] = 2.0
    d1_raw["layers.0.w_o"] = e1
    d2_raw["layers.0.w_o"] = e2
    d3_raw["layers.0.w_o"] = e3

    b1_t = {k: anc_t[k] + 0.25 * d1_raw[k] for k in anc_t}
    b2_t = {k: anc_t[k] + 0.25 * d2_raw[k] for k in anc_t}
    b3_t = {k: anc_t[k] + 0.25 * d3_raw[k] for k in anc_t}
    b1_t["layers.0.w_o"] = anc_t["layers.0.w_o"] + e1
    b2_t["layers.0.w_o"] = anc_t["layers.0.w_o"] + e2
    b3_t["layers.0.w_o"] = anc_t["layers.0.w_o"] + e3

    # M=2 equal-norm orthogonal task vectors: SLERP preserves exact norm 2.0 (linear would be sqrt(2)).
    m2 = mrg_mod.merge_slerp_tensors(anc_t, [b1_t, b2_t], liti_alpha=1.0)
    delta_m2 = m2["layers.0.w_o"] - anc_t["layers.0.w_o"].astype(np.float64)
    assert float(np.linalg.norm(delta_m2)) == pytest.approx(2.0, abs=1e-6)
    np.testing.assert_allclose(
        delta_m2[0, :2], np.array([np.sqrt(2.0), np.sqrt(2.0)], dtype=np.float64), atol=1e-6
    )

    # M=2 with LITI alpha=0.85 scales exact task vector by 0.85.
    m2_liti = mrg_mod.merge_slerp_tensors(anc_t, [b1_t, b2_t], liti_alpha=0.85)
    delta_liti = m2_liti["layers.0.w_o"] - anc_t["layers.0.w_o"].astype(np.float64)
    np.testing.assert_allclose(delta_liti, 0.85 * delta_m2, atol=1e-6)
    # S3 equivariance is preserved BEFORE any post-hoc projection!
    s3_res = mrg_mod.verify_s3_equivariance(m2_liti, tol=1e-6)
    assert s3_res["passed"] is True and s3_res["max_err"] < 1e-6

    # M=3 Karcher mean: exact norm 2.0 and strictly order-invariant across permutations!
    m3_abc = mrg_mod.merge_slerp_tensors(anc_t, [b1_t, b2_t, b3_t], liti_alpha=1.0)
    m3_cab = mrg_mod.merge_slerp_tensors(anc_t, [b3_t, b1_t, b2_t], liti_alpha=1.0)
    delta_m3 = m3_abc["layers.0.w_o"] - anc_t["layers.0.w_o"].astype(np.float64)
    assert float(np.linalg.norm(delta_m3)) == pytest.approx(2.0, abs=1e-6)
    for k in anc_t:
        np.testing.assert_allclose(m3_abc[k], m3_cab[k], atol=1e-6)

    # CLI end-to-end check + SimBaV2 unit-sphere preservation.
    anc_p = _write_ckpt(tmp_path / "anc.safetensors", anc_t, _make_meta(gen=320))
    b1_p = _write_ckpt(tmp_path / "b1.safetensors", b1_t, _make_meta(gen=640))
    b2_p = _write_ckpt(tmp_path / "b2.safetensors", b2_t, _make_meta(gen=640))
    out_p = tmp_path / "merged_slerp.safetensors"
    rep_p = tmp_path / "merged_slerp.json"
    rc = mrg_mod.main(
        [
            "--mode",
            "slerp",
            "--anchor",
            str(anc_p),
            "--branches",
            str(b1_p),
            str(b2_p),
            "--liti-alpha",
            "0.85",
            "--out",
            str(out_p),
            "--json-report",
            str(rep_p),
        ]
    )
    assert rc == 0
    out_t, out_m = _load_ckpt(out_p)
    assert out_m["ema_kind"] == "merge_slerp_liti"
    assert out_m["soup_renorm_simbav2_rows"] == "true"
    for sb_k in ("critic.w_sb1", "critic.w_sb2"):
        np.testing.assert_allclose(np.linalg.norm(out_t[sb_k], axis=-1), np.ones(8), atol=1e-5)
    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    assert rep["s3_verification"]["passed"] is True


def test_bone_soups_exact_inversion_and_convex_control(tmp_path: Path) -> None:
    """Verify Bone Soups B^{-1} mu exact preference recovery and conservative convex control."""
    lam, lam_conv, B = mrg_mod.solve_bone_soup_weights(3, beta=0.70, target_pref=[1.0, 0.0, 0.0])
    np.testing.assert_allclose(lam, np.array([17.0 / 11.0, -3.0 / 11.0, -3.0 / 11.0]), atol=1e-12)
    np.testing.assert_allclose(B.T @ lam, np.array([1.0, 0.0, 0.0]), atol=1e-12)
    assert float(np.sum(lam)) == pytest.approx(1.0, abs=1e-12)
    assert np.all(lam_conv >= 0.0) and float(np.sum(lam_conv)) == pytest.approx(1.0, abs=1e-12)

    # Singular beta == 1/n must raise ValueError.
    with pytest.raises(ValueError, match="singular"):
        mrg_mod.solve_bone_soup_weights(3, beta=1.0 / 3.0)

    # Construct 3 branches whose task vectors equal exact linear mixtures B @ [u0, u1, u2].
    rng = np.random.default_rng(202)
    anc_t = _make_s3_mini_5m_tensors(rng)
    u_vecs = [_make_s3_mini_5m_tensors(np.random.default_rng(203 + i)) for i in range(3)]
    branches: list[Path] = []
    for i in range(3):
        bt = {
            k: anc_t[k] + sum(float(B[i, j]) * 0.1 * u_vecs[j][k] for j in range(3)) for k in anc_t
        }
        branches.append(_write_ckpt(tmp_path / f"bone_b{i}.safetensors", bt, _make_meta(gen=640)))
    anc_p = _write_ckpt(tmp_path / "bone_anc.safetensors", anc_t, _make_meta(gen=320))
    out_bone = tmp_path / "bone_merged.safetensors"
    out_conv = tmp_path / "bone_convex.safetensors"
    rc = mrg_mod.main(
        [
            "--mode",
            "bone",
            "--anchor",
            str(anc_p),
            "--branches",
            *(str(p) for p in branches),
            "--bone-beta",
            "0.70",
            "--target-pref",
            "1,0,0",
            "--out",
            str(out_bone),
            "--convex-control-out",
            str(out_conv),
        ]
    )
    assert rc == 0
    bone_t, bone_m = _load_ckpt(out_bone)
    conv_t, conv_m = _load_ckpt(out_conv)
    assert bone_m["ema_kind"] == "merge_bone_soup"
    assert conv_m["ema_kind"] == "merge_bone_convex_control"
    # Exact preference recovery on pure linear weights (excluding unit-sphere renormed w_sb1/2).
    np.testing.assert_allclose(
        bone_t["layers.0.w_qgkv"],
        anc_t["layers.0.w_qgkv"] + 0.1 * u_vecs[0]["layers.0.w_qgkv"],
        atol=1e-5,
    )
    assert mrg_mod.verify_s3_equivariance(bone_t, tol=1e-5)["passed"] is True
    assert mrg_mod.verify_s3_equivariance(conv_t, tol=1e-5)["passed"] is True


def test_regmean_closed_form_bias_shift_s3_red5_and_sequential_cal(tmp_path: Path) -> None:
    """Verify RegMean++ closed-form MSE, bias alignment, S3 red-5 Gram symmetrization, & SimBaV2."""
    # 1. Alpha guard strictly rejects alpha == 1.0 and alpha < 0.50.
    with pytest.raises(ValueError, match="alpha"):
        mrg_mod.shrink_gram_f64(np.eye(4), alpha=1.0)
    with pytest.raises(ValueError, match="alpha"):
        mrg_mod.shrink_gram_f64(np.eye(4), alpha=0.40)

    # 2. Orthogonal-subspace biased linear test: RegMean++ beats naive linear average and zeroes mean shift.
    rng = np.random.default_rng(303)
    d_in, d_out, n_samp = 8, 4, 256
    x1 = np.zeros((n_samp, d_in), dtype=np.float64)
    x2 = np.zeros((n_samp, d_in), dtype=np.float64)
    x1[:, :4] = rng.standard_normal((n_samp, 4)) + np.array([2.0, -1.5, 1.0, 0.5])
    x2[:, 4:] = rng.standard_normal((n_samp, 4)) + np.array([-1.0, 2.5, -0.5, 1.5])

    w1 = rng.standard_normal((d_out, d_in))
    w2 = rng.standard_normal((d_out, d_in))
    b1 = rng.standard_normal((d_out,))
    b2 = rng.standard_normal((d_out,))

    g1, mu1 = (x1.T @ x1) / n_samp, np.mean(x1, axis=0)
    g2, mu2 = (x2.T @ x2) / n_samp, np.mean(x2, axis=0)

    w_rm, b_rm = mrg_mod.regmean_merge_linear_f64(
        [w1, w2],
        [g1, g2],
        [0.5, 0.5],
        alpha=0.98,
        biases_list=[b1, b2],
        means_list=[mu1, mu2],
    )
    assert b_rm is not None
    w_lin = 0.5 * (w1 + w2)
    b_lin = 0.5 * (b1 + b2)

    mse_rm = 0.5 * (
        float(np.mean((x1 @ w_rm.T + b_rm - (x1 @ w1.T + b1)) ** 2))
        + float(np.mean((x2 @ w_rm.T + b_rm - (x2 @ w2.T + b2)) ** 2))
    )
    mse_lin = 0.5 * (
        float(np.mean((x1 @ w_lin.T + b_lin - (x1 @ w1.T + b1)) ** 2))
        + float(np.mean((x2 @ w_lin.T + b_lin - (x2 @ w2.T + b2)) ** 2))
    )
    # Orthogonal subspaces eliminate weight cross-interference (> 10x lower MSE than linear average),
    # reaching the irreducible 0.25 * mean((b1 - b2)^2) bias floor.
    bias_floor = 0.25 * float(np.mean((b1 - b2) ** 2))
    assert mse_rm < 0.15 * mse_lin
    assert abs(mse_rm - bias_floor) < 0.05

    # Exact weighted mean-output residual must be zero (< 1e-12) due to mean-shift bias alignment!
    mean_err = 0.5 * (
        np.mean(x1 @ w_rm.T + b_rm - (x1 @ w1.T + b1), axis=0)
        + np.mean(x2 @ w_rm.T + b_rm - (x2 @ w2.T + b2), axis=0)
    )
    np.testing.assert_allclose(mean_err, np.zeros(d_out), atol=1e-12)

    # With shared bias (b1 == b2), RegMean++ eliminates almost 100% of error (< 0.5% of linear MSE).
    w_rm_sb, b_rm_sb = mrg_mod.regmean_merge_linear_f64(
        [w1, w2],
        [g1, g2],
        [0.5, 0.5],
        alpha=0.98,
        biases_list=[b1, b1],
        means_list=[mu1, mu2],
    )
    assert b_rm_sb is not None
    mse_rm_sb = 0.5 * (
        float(np.mean((x1 @ w_rm_sb.T + b_rm_sb - (x1 @ w1.T + b1)) ** 2))
        + float(np.mean((x2 @ w_rm_sb.T + b_rm_sb - (x2 @ w2.T + b1)) ** 2))
    )
    mse_lin_sb = 0.5 * (
        float(np.mean((x1 @ w_lin.T + b1 - (x1 @ w1.T + b1)) ** 2))
        + float(np.mean((x2 @ w_lin.T + b1 - (x2 @ w2.T + b1)) ** 2))
    )
    assert mse_rm_sb < 0.005 * mse_lin_sb

    # 3. Verify [in, out] layout (event_gru.gru_wx) produces exact transposed solution + bias shift.
    w_io, b_io = mrg_mod.regmean_merge_linear_f64(
        [w1.T, w2.T],
        [g1, g2],
        [0.5, 0.5],
        alpha=0.98,
        layout="in_out",
        biases_list=[b1, b2],
        means_list=[mu1, mu2],
    )
    assert b_io is not None
    np.testing.assert_allclose(w_io, w_rm.T, atol=1e-12)
    np.testing.assert_allclose(b_io, b_rm, atol=1e-12)

    # 4. Exact S3 Gram symmetrization on belief.w_b1_red5 (sums G_0m + G_0p + G_0s before Cholesky).
    r_dim, w_dim = 6, 8
    w_r5_a = np.tile(rng.standard_normal((1, r_dim, w_dim)), (3, 1, 1)).reshape(3 * r_dim, w_dim)
    w_r5_b = np.tile(rng.standard_normal((1, r_dim, w_dim)), (3, 1, 1)).reshape(3 * r_dim, w_dim)
    suit_g_a = np.stack([a.T @ a / 32.0 for a in rng.standard_normal((3, 32, w_dim))], axis=0)
    suit_g_b = np.stack([a.T @ a / 32.0 for a in rng.standard_normal((3, 32, w_dim))], axis=0)
    w_r5_m = mrg_mod.regmean_merge_s3_red5_f64(
        [w_r5_a, w_r5_b], [suit_g_a, suit_g_b], [0.5, 0.5], alpha=0.90
    )
    w_r5_suits = w_r5_m.reshape(3, r_dim, w_dim)
    np.testing.assert_array_equal(w_r5_suits[0], w_r5_suits[1])
    np.testing.assert_array_equal(w_r5_suits[0], w_r5_suits[2])
    # Must match single-suit RegMean++ solved directly on G_0m + G_0p + G_0s!
    w_r5_ref, _ = mrg_mod.regmean_merge_linear_f64(
        [w_r5_a[:r_dim], w_r5_b[:r_dim]],
        [np.sum(suit_g_a, axis=0), np.sum(suit_g_b, axis=0)],
        [0.5, 0.5],
        alpha=0.90,
    )
    np.testing.assert_allclose(w_r5_suits[0], w_r5_ref, atol=1e-12)

    # 5. End-to-end sequential --cal-npz CLI test on exact 5m_clean keys + SimBaV2 + NaP cap + S3.
    anc_t = _make_s3_mini_5m_tensors(np.random.default_rng(401))
    b1_t = {
        k: anc_t[k] + 0.08 * v
        for k, v in _make_s3_mini_5m_tensors(np.random.default_rng(402)).items()
    }
    b2_t = {
        k: anc_t[k] + 0.08 * v
        for k, v in _make_s3_mini_5m_tensors(np.random.default_rng(403)).items()
    }
    # Ensure scorer.w_out exceeds nap_w_out_cap=0.50 so we verify cap enforcement too.
    b1_t["scorer.w_out"] = np.ones((8,), dtype=np.float32) * 0.6
    b2_t["scorer.w_out"] = np.ones((8,), dtype=np.float32) * 0.6

    anc_p = _write_ckpt(tmp_path / "rm_anc.safetensors", anc_t, _make_meta(gen=320))
    b1_p = _write_ckpt(tmp_path / "rm_b1.safetensors", b1_t, _make_meta(gen=640))
    b2_p = _write_ckpt(tmp_path / "rm_b2.safetensors", b2_t, _make_meta(gen=640))

    cal1_p = tmp_path / "cal1.npz"
    cal2_p = tmp_path / "cal2.npz"
    cal_rng = np.random.default_rng(404)
    np.savez(cal1_p, tok_pub=cal_rng.standard_normal((16, 39, 12)).astype(np.float32) + 0.3)
    np.savez(cal2_p, tok_pub=cal_rng.standard_normal((16, 39, 12)).astype(np.float32) - 0.3)

    out_rm = tmp_path / "merged_regmean.safetensors"
    rep_rm = tmp_path / "merged_regmean.json"
    rc = mrg_mod.main(
        [
            "--mode",
            "regmean",
            "--anchor",
            str(anc_p),
            "--branches",
            str(b1_p),
            str(b2_p),
            "--alpha",
            "0.90",
            "--cal-npz",
            str(cal1_p),
            str(cal2_p),
            "--nap-w-out-cap",
            "0.50",
            "--out",
            str(out_rm),
            "--json-report",
            str(rep_rm),
        ]
    )
    assert rc == 0
    rm_t, rm_m = _load_ckpt(out_rm)
    rep = json.loads(rep_rm.read_text(encoding="utf-8"))

    assert rm_m["ema_kind"] == "merge_regmean_pp"
    assert rm_m["soup_renorm_simbav2_rows"] == "true"
    assert rep["s3_verification"]["passed"] is True
    assert rep["s3_verification"]["max_err"] < 1e-5
    assert rep["nap_w_out_capped"] is True
    assert float(np.linalg.norm(rm_t["scorer.w_out"])) <= 0.50 + 1e-5

    merged_layers = set(rep["mode_diagnostics"]["merged_linear_layers"])
    for expected_key in (
        "stem.w",
        "layers.0.w_qgkv",
        "layers.0.w_o",
        "layers.0.w_gate_up",
        "layers.0.w_down",
        "belief.w_b1_seat",
        "belief.w_b1_tile",
        "belief.w_b1_red5",
        "belief.w_b2_wait",
        "belief.w_b2_danger",
        "reading.w_opp_seat",
        "reading.w_tile_dpts",
        "critic.w_in",
        "critic.w_sb1",
        "critic.w_sb2",
        "critic.w_rank4",
        "critic.w_hlgauss",
    ):
        assert expected_key in merged_layers

    aligned_biases = set(rep["mode_diagnostics"]["bias_aligned_keys"])
    for expected_b in (
        "belief.b_b2_wait",
        "belief.b_b2_danger",
        "reading.b_opp_seat",
        "reading.b_tile_dpts",
        "critic.b_in",
        "critic.b_rank4",
        "critic.b_hlgauss",
    ):
        assert expected_b in aligned_biases

    for sb_k in ("critic.w_sb1", "critic.w_sb2"):
        np.testing.assert_allclose(np.linalg.norm(rm_t[sb_k], axis=-1), np.ones(8), atol=1e-5)

    # 6. Verify shared scorer.b mean-shift alignment via --gram-npz archive.
    g_rng = np.random.default_rng(505)
    g_p1 = tmp_path / "g1.npz"
    g_p2 = tmp_path / "g2.npz"
    x_prim_1 = g_rng.standard_normal((32, 8)) + 1.0
    x_prim_2 = g_rng.standard_normal((32, 8)) - 1.0
    x_cf_1 = g_rng.standard_normal((32, 6)) + 0.5
    x_cf_2 = g_rng.standard_normal((32, 6)) - 0.5
    np.savez(
        g_p1,
        **{
            "scorer.w_tile_prim__gram": (x_prim_1.T @ x_prim_1) / 32.0,
            "scorer.w_tile_prim__mean": np.mean(x_prim_1, axis=0),
            "scorer.w_cand_feat__gram": (x_cf_1.T @ x_cf_1) / 32.0,
            "scorer.w_cand_feat__mean": np.mean(x_cf_1, axis=0),
        },
    )
    np.savez(
        g_p2,
        **{
            "scorer.w_tile_prim__gram": (x_prim_2.T @ x_prim_2) / 32.0,
            "scorer.w_tile_prim__mean": np.mean(x_prim_2, axis=0),
            "scorer.w_cand_feat__gram": (x_cf_2.T @ x_cf_2) / 32.0,
            "scorer.w_cand_feat__mean": np.mean(x_cf_2, axis=0),
        },
    )
    out_sc = tmp_path / "merged_scorer_gram.safetensors"
    rep_sc = tmp_path / "merged_scorer_gram.json"
    rc_sc = mrg_mod.main(
        [
            "--mode",
            "regmean",
            "--anchor",
            str(anc_p),
            "--branches",
            str(b1_p),
            str(b2_p),
            "--alpha",
            "0.90",
            "--gram-npz",
            str(g_p1),
            str(g_p2),
            "--out",
            str(out_sc),
            "--json-report",
            str(rep_sc),
        ]
    )
    assert rc_sc == 0
    rep_sc_d = json.loads(rep_sc.read_text(encoding="utf-8"))
    assert "scorer.b" in rep_sc_d["mode_diagnostics"]["bias_aligned_keys"]
