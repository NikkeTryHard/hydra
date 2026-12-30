"""TPU v6e MLIR/VMEM budget, 8-combo Pallas gradcheck, and centering parity for `sol_1ch_v73`."""

from __future__ import annotations

import contextlib
import functools
import itertools
import os
from collections.abc import Iterator
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR", str(Path(__file__).resolve().parents[2] / ".pixi/jax-cache-tpu-v1")
)
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "1.0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hydra3_tpu.config import V72ModelConfig
from hydra3_tpu.kernels import edit_scorer_actor1ch_sol_vmem as sol_vmem
from hydra3_tpu.kernels.edit_scorer_vmem import (
    edit_scorer_all_k_multihead_vmem,
    edit_scorer_all_k_vmem,
    edit_scorer_chosen_vmem,
)
from hydra3_tpu.model import edit_scorer_chosen_forward, edit_scorer_forward
from hydra3_tpu.model.scorer_dispatch import _dispatch_edit_scorer

try:
    import _s4_v73_kernels_common as _s4c
except ModuleNotFoundError:
    from tests import _s4_v73_kernels_common as _s4c


@contextlib.contextmanager
def _sol_enabled() -> Iterator[None]:
    prev = os.environ.get("HYDRA3_EDIT_SCORER_SOL")
    os.environ["HYDRA3_EDIT_SCORER_SOL"] = "1"
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("HYDRA3_EDIT_SCORER_SOL", None)
        else:
            os.environ["HYDRA3_EDIT_SCORER_SOL"] = prev


def _vmem_by_name(fn, *specs) -> dict[str, dict[str, object]]:
    jxr = jax.make_jaxpr(jax.jit(fn))(*specs)
    return {
        b["name"]: b
        for b in (
            _s4c._compute_vmem_logical_and_physical(eq) for eq in _s4c._walk_pallas_calls(jxr)
        )
    }


def _make_cfg(
    *,
    width: int = 256,
    has_v73: bool = True,
    pre_rmsnorm: bool = False,
    fp32_head: bool = False,
    cand_direct: bool = False,
) -> V72ModelConfig:
    return V72ModelConfig(
        preset="5m_clean",
        width=width,
        depth=4,
        heads=width // 64,
        ff_dim=width * 2,
        enable_attn_res=False,
        wire_version=7 if has_v73 else 6,
        enable_cand_direct=cand_direct,
        enable_scorer_pre_rmsnorm=pre_rmsnorm,
        scorer_fp32_head=fp32_head,
    )


def _make_scorer_params(
    cfg: V72ModelConfig, *, seed: int, has_v73: bool, cand_direct: bool = False
) -> dict[str, jax.Array]:
    """Init rich non-zero scorer parameters without external `safetensors` dependency."""
    sc = _s4c._make_v73_scorer_params(int(cfg.width), is_priv=False, seed=seed)
    if not has_v73:
        for k in ("scorer.w_hero_seat", "scorer.chi_geom_emb", "scorer.w_cand_feat"):
            sc.pop(k, None)
    if cand_direct:
        rng = np.random.default_rng(seed + 101)
        sc["scorer.w_cand_direct"] = jnp.asarray(rng.normal(0.0, 0.35, (13, 16)), dtype=jnp.float32)
    return sc


def _make_rich_v73_desc(rng: np.random.Generator, b_sz: int, lc: np.ndarray) -> np.ndarray:
    """Build 16-byte descriptors activating all 38 shared rows (incl. Chi-L/M/R & src==0)."""
    desc = np.full((b_sz, 32, 16), -1, dtype=np.int8)
    for g in range(b_sz):
        for k in range(int(lc[g])):
            desc[g, k, :7] = [
                k,
                (g * 7 + k) % 13,
                (g + k) % 5,
                34 if ((g + k) % 9 == 0) else int(rng.integers(0, 34)),
                (g + k) & 1,
                ((g + k) >> 1) & 1,
                ((g + k) >> 2) & 1,
            ]
            n_ed = (g + k) % 5
            t0 = int(rng.integers(0, 34))
            eds = [
                t0 if (j == 0 or ((g + k) % (j + 2) == 0)) else int(rng.integers(0, 34))
                for j in range(4)
            ]
            for j in range(4):
                desc[g, k, 7 + j] = np.int8(eds[j] if j < n_ed else 127)
                desc[g, k, 11 + j] = np.int8(1 if (j < n_ed and ((g + k + j) & 1)) else 0)
            desc[g, k, 15] = np.int8(((g + k) >> 3) & 1)

    chi_rows = [
        [0, 4, 3, 2, 0, 0, 0, 3, 4, -1, -1, 0, 0, 0, 0, 0],  # Chi-L
        [1, 4, 3, 2, 0, 0, 0, 4, 3, -1, -1, 0, 1, 0, 0, 0],  # Chi-L reversed
        [2, 4, 0, 5, 1, 0, 1, 4, 6, -1, -1, 1, 0, 0, 0, 1],  # Chi-M + src==0
        [3, 4, 3, 8, 0, 1, 0, 6, 7, -1, -1, 0, 0, 0, 0, 0],  # Chi-R
        [4, 5, 2, 5, 0, 0, 0, 4, 6, -1, -1, 0, 0, 0, 0, 0],  # non-Chi decoy
        [5, 5, 0, 13, 1, 0, 1, 13, 13, -1, -1, 0, 1, 0, 0, 1],  # Pon + src==0
        [6, 7, -1, 22, 0, 1, 0, 22, 22, 22, 22, 0, 0, 0, 1, 0],  # Ankan cnt33
        [7, 0, -1, -1, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0],  # Pass null pri+src
    ]
    for g in range(b_sz):
        if int(lc[g]) >= 8:
            for k, row in enumerate(chi_rows):
                desc[g, k] = np.asarray(row, dtype=np.int8)
            break
    for g in range(b_sz):
        if int(lc[g]) >= 24:
            for j, row in enumerate(chi_rows[:4]):
                desc[g, 16 + j] = np.asarray(row, dtype=np.int8)
            break
    return desc


def _assert_grad_parity(
    label: str,
    lg_sol: jax.Array,
    lg_ref: jax.Array,
    gp_sol: dict[str, jax.Array],
    gp_ref: dict[str, jax.Array],
    genc_sol: jax.Array,
    genc_ref: jax.Array,
    *,
    keys: list[str],
    fwd_tol: float = 2.5e-2,
    fwd_rel_tol: float = 1.0e-2,
    enc_tol: float = 3.0e-2,
    rel_tol: float = 1.5e-2,
    min_cos_tol: float = 0.9998,
) -> tuple[float, float, float, str, float]:
    ls, lr = lg_sol.astype(jnp.float32), lg_ref.astype(jnp.float32)
    d_fwd = float(jnp.max(jnp.abs(ls - lr)))
    fwd_rel = float(jnp.linalg.norm(ls - lr) / jnp.maximum(jnp.linalg.norm(lr), 1.0e-6))
    assert d_fwd < fwd_tol, f"{label}: fwd max diff {d_fwd:.3e} >= {fwd_tol:.3e}"
    assert fwd_rel < fwd_rel_tol, f"{label}: fwd rel_l2 {fwd_rel:.3e} >= {fwd_rel_tol:.3e}"
    gs, gr = genc_sol.astype(jnp.float32), genc_ref.astype(jnp.float32)
    d_enc = float(jnp.max(jnp.abs(gs - gr)))
    enc_rel = float(jnp.linalg.norm(gs - gr) / jnp.maximum(jnp.linalg.norm(gr), 1.0e-6))
    assert d_enc < enc_tol, f"{label}: denc max diff {d_enc:.3e} >= {enc_tol:.3e}"
    assert enc_rel < rel_tol, f"{label}: denc rel_l2 {enc_rel:.3e} >= {rel_tol:.3e}"
    worst_rel, worst_k, min_cos = 0.0, "", 1.0
    for k in keys:
        a = np.asarray(gp_sol[k], dtype=np.float32)
        b = np.asarray(gp_ref[k], dtype=np.float32)
        assert np.all(np.isfinite(a)), f"{label}: non-finite sol grad for {k}"
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if max(na, nb) <= 1.0e-5:
            assert float(np.max(np.abs(a - b))) < 1.0e-4, f"{label}: zero-grad mismatch for {k}"
            continue
        rel = float(np.linalg.norm(a - b)) / max(nb, 1.0e-6)
        cos = float(np.dot(a.ravel(), b.ravel())) / max(na * nb, 1.0e-30)
        min_cos = min(min_cos, cos)
        if rel > worst_rel:
            worst_rel, worst_k = rel, k
        assert cos >= min_cos_tol, f"{label}: param {k} cos={cos:.6f} < {min_cos_tol}"
        assert rel < rel_tol, f"{label}: param {k} rel_l2={rel:.3e} >= {rel_tol:.3e}"
    return d_fwd, d_enc, min_cos, worst_k, worst_rel


def _run_sol_vs_ref_gradcheck(
    label: str,
    cfg: V72ModelConfig,
    sc_params: dict[str, jax.Array],
    enc_b39: jax.Array,
    enc_sb: jax.Array,
    desc_np: np.ndarray,
    cf_bk: jax.Array | None,
    lc_np: np.ndarray,
    wt: jax.Array,
    *,
    use_u32: bool = False,
    check_rollout_primal: bool = False,
) -> tuple[jax.Array, dict[str, jax.Array], tuple[float, float, float, str, float]]:
    orig_b = int(enc_b39.shape[0])
    desc_i8 = jnp.asarray(desc_np)
    desc_kw = (
        {"desc_u32": jnp.asarray(desc_np.view(np.uint32).reshape(orig_b, 32, 4))}
        if use_u32
        else {"desc_bk": desc_i8}
    )
    lc = jnp.asarray(lc_np)

    def _loss_sol(pp, ee_sb):
        lg = edit_scorer_all_k_vmem(
            pp,
            cfg,
            enc_sb=ee_sb,
            orig_B=orig_b,
            cand_feat_bf16=cf_bk,
            legal_counts=lc,
            return_dense_bk=True,
            sb_per_tile=4,
            interpret=True,
            **desc_kw,
        )[0]
        return jnp.sum(lg * wt), lg

    def _loss_ref(pp, ee_b39):
        lg = edit_scorer_forward(
            pp,
            cfg,
            ee_b39,
            desc_bk=desc_i8,
            cand_feat_bf16=cf_bk,
            legal_counts=lc,
            return_dense_bk=True,
        )[0]
        return jnp.sum(lg * wt), lg

    (_, lg_sol), (gp_sol, genc_sb_sol) = jax.value_and_grad(
        _loss_sol, argnums=(0, 1), has_aux=True
    )(sc_params, enc_sb)
    if check_rollout_primal:
        lg_ro = edit_scorer_all_k_vmem(
            sc_params,
            cfg,
            enc_sb=enc_sb,
            orig_B=orig_b,
            cand_feat_bf16=cf_bk,
            legal_counts=lc,
            return_dense_bk=True,
            sb_per_tile=4,
            interpret=True,
            **desc_kw,
        )[0]
        assert float(jnp.max(jnp.abs(lg_ro - lg_sol))) <= 1.0e-6

    (_, lg_ref), (gp_ref, genc_ref) = jax.value_and_grad(_loss_ref, argnums=(0, 1), has_aux=True)(
        sc_params, enc_b39
    )
    stats = _assert_grad_parity(
        label,
        lg_sol,
        lg_ref,
        gp_sol,
        gp_ref,
        _s4c._unpack_enc_3g_sb(genc_sb_sol, orig_b),
        genc_ref,
        keys=sorted(sc_params),
    )
    return lg_sol, gp_sol, stats


def test_tpu_v6e_mlir_and_vmem_budgets() -> None:
    """Offline TPU v6e Mosaic MLIR lowering + VMEM budgets for `ro` & `trn` at W=384 and W=512."""
    with _sol_enabled():
        sol_vmem._ACTOR1CH_SOL_V73_CACHE.clear()
        sol_vmem._ACTOR1CH_SOL_CACHE.clear()

        # 1. Legacy Wire-6 (all flags OFF) still routes to untouched legacy `sol_1ch` kernel.
        cfg_leg = _make_cfg(width=384, has_v73=False, pre_rmsnorm=False, fp32_head=False)
        p_leg_s = jax.tree.map(
            lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype),
            _make_scorer_params(cfg_leg, seed=7300, has_v73=False),
        )
        hlo_leg, mods_leg = _s4c._export_and_audit_mosaic(
            lambda p, e, d, lc: edit_scorer_all_k_vmem(
                p, cfg_leg, enc_sb=e, orig_B=256, desc_u32=d, legal_counts=lc, return_dense_bk=True
            )[0],
            p_leg_s,
            jax.ShapeDtypeStruct((88, 128, 384), jnp.bfloat16),
            jax.ShapeDtypeStruct((256, 32, 4), jnp.uint32),
            jax.ShapeDtypeStruct((256,), jnp.int32),
        )
        assert "hydra_es_sol1ch_fwd_ro_s4" in hlo_leg and "hydra_es_sol1ch_v73_" not in hlo_leg
        assert "hydra_es_sol1ch_fwd_ro_s4" in mods_leg

        # 2. Full v7.3 + Pre-RMSNorm + FP32 head across B in (256, 512, 2048) at W=384.
        cfg_384 = _make_cfg(width=384, has_v73=True, pre_rmsnorm=True, fp32_head=True)
        p_384_s = jax.tree.map(
            lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype),
            _make_scorer_params(cfg_384, seed=7301, has_v73=True),
        )
        for b_sz, n_sb, exp_s in ((256, 88, 4), (512, 176, 8), (2048, 688, 8)):
            specs = (
                p_384_s,
                jax.ShapeDtypeStruct((n_sb, 128, 384), jnp.bfloat16),
                jax.ShapeDtypeStruct((b_sz, 32, 4), jnp.uint32),
                jax.ShapeDtypeStruct((b_sz, 32, 16), jnp.bfloat16),
                jax.ShapeDtypeStruct((b_sz,), jnp.int32),
            )

            def _fn_ro(p, e, d, cf, lc, nb=b_sz):
                return edit_scorer_all_k_vmem(
                    p,
                    cfg_384,
                    enc_sb=e,
                    orig_B=nb,
                    desc_u32=d,
                    cand_feat_bf16=cf,
                    legal_counts=lc,
                    return_dense_bk=True,
                )[0]

            def _fn_trn(p, e, d, cf, lc, nb=b_sz):
                return jax.value_and_grad(
                    lambda pp, ee: jnp.sum(_fn_ro(pp, ee, d, cf, lc, nb=nb)), argnums=(0, 1)
                )(p, e)

            sol_vmem._ACTOR1CH_SOL_V73_CACHE.clear()
            hlo_ro, mods_ro = _s4c._export_and_audit_mosaic(_fn_ro, *specs)
            ro_name = f"hydra_es_sol1ch_v73_fwd_ro_s{exp_s}"
            assert ro_name in hlo_ro and ro_name in mods_ro
            _s4c._assert_clean_mosaic_mlir(ro_name, mods_ro[ro_name], allow_scf_for=False)

            sol_vmem._ACTOR1CH_SOL_V73_CACHE.clear()
            hlo_trn, mods_trn = _s4c._export_and_audit_mosaic(_fn_trn, *specs)
            tf_name = f"hydra_es_sol1ch_v73_fwd_trn_s{exp_s}"
            tb_name = f"hydra_es_sol1ch_v73_bwd_s{exp_s}"
            assert tf_name in hlo_trn and tb_name in hlo_trn
            _s4c._assert_clean_mosaic_mlir(tf_name, mods_trn[tf_name], allow_scf_for=False)
            _s4c._assert_clean_mosaic_mlir(tb_name, mods_trn[tb_name], allow_scf_for=False)

            vmem_map = _vmem_by_name(_fn_trn, *specs)
            vfwd, vbwd = vmem_map[tf_name], vmem_map[tb_name]
            assert vfwd["limit_mib"] == 92.0 and vbwd["limit_mib"] == 92.0
            assert float(vfwd["physical_mib"]) <= 20.0
            assert float(vbwd["physical_mib"]) <= 30.0
            print(
                f"PASS MLIR W=384 B={b_sz:4d} s={exp_s}: "
                f"FWD={vfwd['logical_mib']:.2f}/{vfwd['physical_mib']:.2f} MiB "
                f"BWD={vbwd['logical_mib']:.2f}/{vbwd['physical_mib']:.2f} MiB",
                flush=True,
            )

        # 3. Verify W=512 B=2048 BWD VMEM stays <= 40 MiB (well below 92 MiB limit).
        cfg_512 = _make_cfg(width=512, has_v73=True, pre_rmsnorm=True, fp32_head=True)
        p_512_s = jax.tree.map(
            lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype),
            _make_scorer_params(cfg_512, seed=7302, has_v73=True),
        )
        v512 = _vmem_by_name(
            lambda p, e, d, cf, lc: jax.grad(
                lambda pp, ee: jnp.sum(
                    edit_scorer_all_k_vmem(
                        pp,
                        cfg_512,
                        enc_sb=ee,
                        orig_B=2048,
                        desc_u32=d,
                        cand_feat_bf16=cf,
                        legal_counts=lc,
                        return_dense_bk=True,
                    )[0]
                ),
                argnums=(0, 1),
            )(p, e),
            p_512_s,
            jax.ShapeDtypeStruct((688, 128, 512), jnp.bfloat16),
            jax.ShapeDtypeStruct((2048, 32, 4), jnp.uint32),
            jax.ShapeDtypeStruct((2048, 32, 16), jnp.bfloat16),
            jax.ShapeDtypeStruct((2048,), jnp.int32),
        )
        vb512 = v512["hydra_es_sol1ch_v73_bwd_s8"]
        assert float(vb512["physical_mib"]) <= 40.0
        print(
            f"PASS VMEM W=512 B=2048 s=8: BWD={vb512['logical_mib']:.2f}/{vb512['physical_mib']:.2f} MiB",
            flush=True,
        )


_ALL_8_COMBOS = list(itertools.product((False, True), (False, True), (False, True)))


@pytest.mark.parametrize(
    ("has_v73", "pre_rmsnorm", "fp32_head"),
    _ALL_8_COMBOS,
    ids=[f"v73_{int(v)}-rms_{int(r)}-fp32_{int(f)}" for v, r, f in _ALL_8_COMBOS],
)
def test_pallas_interpret_8combo_fwd_bwd_gradcheck(
    has_v73: bool, pre_rmsnorm: bool, fp32_head: bool
) -> None:
    """Full Pallas `detect_races=True` FWD+BWD gradcheck across all 8 (v73, rms, fp32) combos."""
    seed = 7310 + int(has_v73) * 4 + int(pre_rmsnorm) * 2 + int(fp32_head)
    rng = np.random.default_rng(seed)
    cfg = _make_cfg(width=256, has_v73=has_v73, pre_rmsnorm=pre_rmsnorm, fp32_head=fp32_head)
    sc_params = _make_scorer_params(cfg, seed=seed, has_v73=has_v73)
    orig_b = 23
    lc_np = np.asarray(
        [12, 0, 1, 29, 14, 16, 25, 32, 9, 15, 22, 11, 18, 13, 27, 10, 1, 19, 14, 30, 8, 24, 15],
        dtype=np.int32,
    )
    enc_b39 = jnp.asarray(rng.normal(0.0, 0.35, size=(orig_b, 39, 256)), dtype=jnp.bfloat16)
    enc_sb, _ = _s4c._pack_enc_3g_sb(enc_b39, align_sb=8)
    desc_np = _make_rich_v73_desc(rng, orig_b, lc_np)
    cf_bk = (
        jnp.asarray(rng.normal(0.0, 0.6, size=(orig_b, 32, 16)), dtype=jnp.bfloat16)
        if has_v73
        else None
    )
    wt = jnp.asarray(rng.normal(0.0, 0.5, size=(orig_b, 32)), dtype=jnp.float32)

    with _sol_enabled():
        label = f"v73={int(has_v73)} rms={int(pre_rmsnorm)} fp32={int(fp32_head)}"
        lg_sol, gp_sol, (d_fwd, d_enc, min_cos, worst_k, worst_rel) = _run_sol_vs_ref_gradcheck(
            label,
            cfg,
            sc_params,
            enc_b39,
            enc_sb,
            desc_np,
            cf_bk,
            lc_np,
            wt,
            check_rollout_primal=True,
        )
        if fp32_head:
            assert all(float(jnp.max(jnp.abs(lg_sol[i]))) == 0.0 for i in (1, 2, 16))
            assert float(jnp.max(jnp.abs(gp_sol["scorer.b_out"]))) < 1.0e-5
        print(
            f"PASS {label}: fwd={d_fwd:.2e} denc={d_enc:.2e} "
            f"min_cos={min_cos:.6f} worst={worst_k} rel={worst_rel:.2e}",
            flush=True,
        )


def test_pallas_interpret_regimes_lc1_and_cand_direct() -> None:
    """Verify lo-only, hi-active u32, multitile, lc=1 centering, cand_direct, and fallbacks."""
    rng = np.random.default_rng(7399)
    cfg = _make_cfg(width=256, has_v73=True, pre_rmsnorm=True, fp32_head=True, cand_direct=True)
    sc_cd = _make_scorer_params(cfg, seed=7399, has_v73=True, cand_direct=True)
    sc_nocd = {k: v for k, v in sc_cd.items() if k != "scorer.w_cand_direct"}

    regimes = (
        ("lo_only_lc1", 8, 23, np.asarray([1, 0, 12, 14, 15, 1] + [10] * 17, np.int32), False),
        ("hi_active_u32", 8, 24, np.asarray([1, 28, 16, 32] * 6, np.int32), True),
        ("multitile_0_1", 16, 47, np.asarray([12] * 24 + [26] * 23, np.int32), False),
        ("multitile_1_0", 16, 47, np.asarray([29] * 24 + [11] * 23, np.int32), True),
    )

    with _sol_enabled():
        for label, n_sb, orig_b, lc_np, use_u32 in regimes:
            enc_b39 = jnp.asarray(rng.normal(0.0, 0.35, (orig_b, 39, 256)), dtype=jnp.bfloat16)
            enc_sb, n_sb_chk = _s4c._pack_enc_3g_sb(enc_b39, align_sb=n_sb)
            assert n_sb_chk == n_sb
            desc_np = _make_rich_v73_desc(rng, orig_b, lc_np)
            cf_bk = jnp.asarray(rng.normal(0.0, 0.6, (orig_b, 32, 16)), dtype=jnp.bfloat16)
            wt = jnp.asarray(rng.normal(0.0, 0.5, (orig_b, 32)), dtype=jnp.float32)
            _run_sol_vs_ref_gradcheck(
                label, cfg, sc_nocd, enc_b39, enc_sb, desc_np, cf_bk, lc_np, wt, use_u32=use_u32
            )

        # End-to-end cand_direct centering parity via `_dispatch_edit_scorer` (`skip_score_center`).
        orig_b = 24
        lc_cd = np.asarray([1, 14, 28, 12] * 6, dtype=np.int32)
        enc_b39 = jnp.asarray(rng.normal(0.0, 0.35, (orig_b, 39, 256)), dtype=jnp.bfloat16)
        enc_sb, _ = _s4c._pack_enc_3g_sb(enc_b39, align_sb=8)
        desc_i8 = jnp.asarray(_make_rich_v73_desc(rng, orig_b, lc_cd))
        cf_bk = jnp.asarray(rng.normal(0.0, 0.6, (orig_b, 32, 16)), dtype=jnp.bfloat16)
        lc = jnp.asarray(lc_cd)
        wt = jnp.asarray(rng.normal(0.0, 0.5, (orig_b, 32)), dtype=jnp.float32)
        ops_vmem = {
            "edit_scorer_all_k": functools.partial(
                edit_scorer_all_k_vmem, sb_per_tile=4, interpret=True
            )
        }

        def _loss_disp(pp, ee_sb):
            lg = _dispatch_edit_scorer(
                pp,
                cfg,
                ee_sb,
                is_sb=True,
                orig_b=orig_b,
                get_enc_b39=lambda: _s4c._unpack_enc_3g_sb(ee_sb, orig_b),
                ops=ops_vmem,
                has_v73_scorer=True,
                cf_bf=cf_bk,
                ch_cf_bf=None,
                cand_feat_bf16=cf_bk,
                chosen_desc_i8=None,
                chosen_cand_feat_bf16=None,
                desc_i8=None,
                cand_game_id=None,
                desc_bk=desc_i8,
                desc_u32=None,
                cand_offsets=None,
                legal_counts=lc,
                return_dense_bk=True,
                cand_readout_idx=None,
                u4=None,
                emit_regret_head=False,
                fix_qmse_jacobian=False,
                skip_q_pub_head=True,
            )[0]
            assert lg is not None
            return jnp.sum(lg * wt), lg

        def _loss_ref_cd(pp, ee_b39):
            lg = edit_scorer_forward(
                pp,
                cfg,
                ee_b39,
                desc_bk=desc_i8,
                cand_feat_bf16=cf_bk,
                legal_counts=lc,
                return_dense_bk=True,
            )[0]
            return jnp.sum(lg * wt), lg

        (_, lg_disp), (gp_disp, genc_sb_disp) = jax.value_and_grad(
            _loss_disp, argnums=(0, 1), has_aux=True
        )(sc_cd, enc_sb)
        (_, lg_ref_cd), (gp_ref_cd, genc_ref_cd) = jax.value_and_grad(
            _loss_ref_cd, argnums=(0, 1), has_aux=True
        )(sc_cd, enc_b39)
        assert float(jnp.max(jnp.abs(lg_disp[0]))) == 0.0
        _assert_grad_parity(
            "cand_direct_e2e",
            lg_disp,
            lg_ref_cd,
            gp_disp,
            gp_ref_cd,
            _s4c._unpack_enc_3g_sb(genc_sb_disp, orig_b),
            genc_ref_cd,
            keys=sorted(sc_cd),
        )

        # Clean fallback checks: ops.py non-sol_1ch (`encoded`), ops_chosen.py, and v73_ext multihead.
        lg_fb = edit_scorer_all_k_vmem(
            sc_nocd,
            cfg,
            encoded=enc_b39,
            desc_bk=desc_i8,
            cand_feat_bf16=cf_bk,
            legal_counts=lc,
            return_dense_bk=True,
        )[0]
        lg_fb_ref = edit_scorer_forward(
            sc_nocd,
            cfg,
            enc_b39,
            desc_bk=desc_i8,
            cand_feat_bf16=cf_bk,
            legal_counts=lc,
            return_dense_bk=True,
        )[0]
        assert float(jnp.max(jnp.abs(lg_fb - lg_fb_ref))) < 1.0e-5
        lg_ch_vmem = edit_scorer_chosen_vmem(
            sc_nocd,
            cfg,
            enc_sb=enc_sb,
            orig_B=orig_b,
            chosen_desc_i8=desc_i8[:, 0, :],
            chosen_cand_feat_bf16=cf_bk[:, 0, :],
        )[0]
        lg_ch_ref = edit_scorer_chosen_forward(
            sc_nocd, cfg, enc_b39, desc_i8[:, 0, :], chosen_cand_feat_bf16=cf_bk[:, 0, :]
        )[0]
        assert float(jnp.max(jnp.abs(lg_ch_vmem - lg_ch_ref))) < 1.0e-5
        w_mh = jnp.stack([sc_nocd["scorer.w_out"], sc_nocd["scorer.w_out"] * 0.5], axis=0).astype(
            jnp.bfloat16
        )
        mh_lg, _ = edit_scorer_all_k_multihead_vmem(
            sc_nocd, cfg, enc_sb, desc_i8, lc, w_mh, cand_feat_bf16=cf_bk, use_pallas=True
        )
        mh_ref, _ = edit_scorer_all_k_multihead_vmem(
            sc_nocd, cfg, enc_sb, desc_i8, lc, w_mh, cand_feat_bf16=cf_bk, use_pallas=False
        )
        assert float(jnp.max(jnp.abs(mh_lg - mh_ref))) < 1.0e-5
