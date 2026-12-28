"""Wave-149B CPU parity, race-detection, and offline TPU v6e MLIR tests for Actor 1-Ch SOL EditScorer."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR",
    str(Path(__file__).resolve().parents[2] / ".pixi" / "jax-cache-tpu-v1"),
)
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "1.0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import V72ModelConfig
from hydra3_tpu.kernels.edit_scorer_vmem import edit_scorer_all_k_vmem
from hydra3_tpu.safetensors_io import init_model_params
from jax import export


def _make_rich_desc(rng: np.random.Generator, b_sz: int, lc: np.ndarray) -> np.ndarray:
    """Build rich 16-byte descriptors activating all 35 shared rows, red-5s, multisets & edits."""
    desc = np.zeros((b_sz, 32, 16), dtype=np.int8)
    for g in range(b_sz):
        k_g = int(lc[g])
        for k in range(k_g):
            # Hit all 13 kinds (0..12), null_prim (pri>=34), null_seat (src>=4), and all scal bits!
            kind = (g * 7 + k) % 13
            src = (g + k) % 5  # 4 triggers null_seat
            pri = 34 if ((g + k) % 9 == 0) else int(rng.integers(0, 34))
            desc[g, k, 1] = np.int8(kind)
            desc[g, k, 2] = np.int8(src)
            desc[g, k, 3] = np.int8(pri)
            desc[g, k, 4] = np.int8((g + k) & 1)
            desc[g, k, 5] = np.int8(((g + k) >> 1) & 1)
            desc[g, k, 6] = np.int8(((g + k) >> 2) & 1)
            # Edit tiles rf0..rf3 with deliberate duplicates to hit cnt30, cnt31, cnt32, cnt33, red_sum!
            n_ed = (g + k) % 5
            t0 = int(rng.integers(0, 34))
            t1 = t0 if ((g + k) % 3 == 0) else int(rng.integers(0, 34))
            t2 = t0 if ((g + k) % 4 == 0) else int(rng.integers(0, 34))
            t3 = t0 if ((g + k) % 6 == 0) else int(rng.integers(0, 34))
            eds = [t0, t1, t2, t3]
            for j in range(4):
                desc[g, k, 7 + j] = np.int8(eds[j] if j < n_ed else 127)
                desc[g, k, 11 + j] = np.int8(1 if (j < n_ed and ((g + k + j) & 1)) else 0)
            desc[g, k, 15] = np.int8(((g + k) >> 3) & 1)
    return desc


def test_tpu_v6e_mlir_exports_all_prod_batches() -> None:
    """Offline TPU v6e Mosaic MLIR exports pass for rollout & training at B=256/512/2048/8192."""
    cfg = V72ModelConfig(
        preset="5m_clean",
        width=256,
        depth=6,
        heads=4,
        ff_dim=512,
        enable_attn_res=False,
        enable_graph_bias=True,
    )
    params = init_model_params(cfg, seed=14920)
    sc_keys = sorted(k for k in params if k.startswith("scorer."))
    sc_params = {k: params[k] for k in sc_keys}
    prev = os.environ.get("HYDRA3_EDIT_SCORER_SOL")
    try:
        os.environ["HYDRA3_EDIT_SCORER_SOL"] = "1"
        for b_sz, n_sb, exp_s in ((256, 88, 4), (512, 176, 8), (2048, 688, 8), (8192, 2736, 8)):
            enc_spec = jax.ShapeDtypeStruct((n_sb, 128, 256), jnp.bfloat16)
            du32_spec = jax.ShapeDtypeStruct((b_sz, 32, 4), jnp.uint32)
            lc_spec = jax.ShapeDtypeStruct((b_sz,), jnp.int32)
            p_spec = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), sc_params)

            # 1) Rollout primal (0 extra HBM saved)
            exp_ro = export.export(
                jax.jit(
                    lambda p, e, d, lc, nb=b_sz: edit_scorer_all_k_vmem(
                        p,
                        cfg,
                        enc_sb=e,
                        orig_B=nb,
                        desc_u32=d,
                        legal_counts=lc,
                        return_dense_bk=True,
                        interpret=False,
                    )[0]
                ),
                platforms=("tpu",),
            )(p_spec, enc_spec, du32_spec, lc_spec)
            mlir_ro = exp_ro.mlir_module()
            assert f"hydra_es_sol1ch_fwd_ro_s{exp_s}" in mlir_ro
            assert "xi1" not in mlir_ro or "memref<" not in mlir_ro

            # 2) Training value_and_grad (saved h1_lo_t + dsilu_lo, 0 Phase-1 remat on lo!)
            exp_trn = export.export(
                jax.jit(
                    lambda p, e, d, lc, nb=b_sz: jax.value_and_grad(
                        lambda pp, ee: jnp.sum(
                            edit_scorer_all_k_vmem(
                                pp,
                                cfg,
                                enc_sb=ee,
                                orig_B=nb,
                                desc_u32=d,
                                legal_counts=lc,
                                return_dense_bk=True,
                                interpret=False,
                            )[0]
                        ),
                        argnums=(0, 1),
                    )(p, e)
                ),
                platforms=("tpu",),
            )(p_spec, enc_spec, du32_spec, lc_spec)
            mlir_trn = exp_trn.mlir_module()
            assert f"hydra_es_sol1ch_fwd_trn_s{exp_s}" in mlir_trn
            assert f"hydra_es_sol1ch_bwd_s{exp_s}" in mlir_trn
            print(
                f"PASS TPU v6e MLIR B={b_sz:4d} (n_sb={n_sb:4d}, s={exp_s}): "
                f"ro={len(mlir_ro)} trn={len(mlir_trn)}",
                flush=True,
            )
    finally:
        if prev is None:
            os.environ.pop("HYDRA3_EDIT_SCORER_SOL", None)
        else:
            os.environ["HYDRA3_EDIT_SCORER_SOL"] = prev


def test_pallas_interpret_fwd_and_bwd_parity_all_regimes() -> None:
    """Real Pallas `detect_races=True` FWD+BWD parity across lo-only, hi-active, multi-tile & u32."""
    cfg = V72ModelConfig(
        preset="5m_clean",
        width=256,
        depth=4,
        heads=4,
        ff_dim=512,
        enable_attn_res=False,
        enable_graph_bias=True,
    )
    params = init_model_params(cfg, seed=14921)
    sc_keys = sorted(k for k in params if k.startswith("scorer."))
    sc_params = {k: params[k] for k in sc_keys}
    rng = np.random.default_rng(14921)

    cases = (
        ("lo_only_s4_i8", 8, 23, np.full((23,), 14, dtype=np.int32), 4, False),
        ("mixed_hi_s4_u32", 8, 24, np.asarray([10, 28, 16, 32] * 6, dtype=np.int32), 4, True),
        (
            "multitile_0_then_1",
            16,
            47,
            np.concatenate([np.full((24,), 12, np.int32), np.full((23,), 25, np.int32)]),
            4,
            False,
        ),
        (
            "multitile_1_then_0",
            16,
            47,
            np.concatenate([np.full((24,), 29, np.int32), np.full((23,), 11, np.int32)]),
            4,
            True,
        ),
    )

    prev = os.environ.get("HYDRA3_EDIT_SCORER_SOL")
    try:
        for label, n_sb, orig_b, lc_np, sb_pt, use_u32 in cases:
            enc_sb = jnp.asarray(rng.normal(0.0, 0.35, size=(n_sb, 128, 256)), dtype=jnp.bfloat16)
            desc_i8 = _make_rich_desc(rng, orig_b, lc_np)
            desc_kw = (
                {"desc_u32": jnp.asarray(desc_i8.view(np.uint32).reshape(orig_b, 32, 4))}
                if use_u32
                else {"desc_bk": jnp.asarray(desc_i8)}
            )
            lc = jnp.asarray(lc_np)
            wt = jnp.asarray(rng.normal(0.0, 0.5, size=(orig_b, 32)), dtype=jnp.float32)

            def _run(
                mode_flag: str,
                ee_in=enc_sb,
                ob_in=orig_b,
                lc_in=lc,
                sb_in=sb_pt,
                dk_in=desc_kw,
                wt_in=wt,
            ):
                os.environ["HYDRA3_EDIT_SCORER_SOL"] = mode_flag

                def _loss(pp, ee):
                    lg = edit_scorer_all_k_vmem(
                        pp,
                        cfg,
                        enc_sb=ee,
                        orig_B=ob_in,
                        legal_counts=lc_in,
                        return_dense_bk=True,
                        sb_per_tile=sb_in,
                        interpret=True,
                        **dk_in,
                    )[0]
                    return jnp.sum(lg * wt_in), lg

                return jax.value_and_grad(_loss, argnums=(0, 1), has_aux=True)(sc_params, ee_in)

            # Check primal rollout path too (save_lo_for_bwd=False)
            os.environ["HYDRA3_EDIT_SCORER_SOL"] = "1"
            lg_ro = edit_scorer_all_k_vmem(
                sc_params,
                cfg,
                enc_sb=enc_sb,
                orig_B=orig_b,
                legal_counts=lc,
                return_dense_bk=True,
                sb_per_tile=sb_pt,
                interpret=True,
                **desc_kw,
            )[0]

            (_, lg_sol), (gp_sol, genc_sol) = _run("1")
            (_, lg_ref), (gp_ref, genc_ref) = _run("0")

            d_ro = float(jnp.max(jnp.abs(lg_ro - lg_sol)))
            assert d_ro <= 1.0e-6, f"{label}: rollout vs train fwd mismatch {d_ro}"
            d_fwd = float(jnp.max(jnp.abs(lg_sol - lg_ref)))
            assert d_fwd < 2.0e-3, f"{label}: fwd max diff {d_fwd:.3e}"

            d_enc = float(
                jnp.max(jnp.abs(genc_sol.astype(jnp.float32) - genc_ref.astype(jnp.float32)))
            )
            assert d_enc < 2.0e-2, f"{label}: denc max diff {d_enc:.3e}"
            worst_rel = 0.0
            worst_k = ""
            min_cos = 1.0
            for k in sc_keys:
                a = np.asarray(gp_sol[k], dtype=np.float32)
                b = np.asarray(gp_ref[k], dtype=np.float32)
                na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
                denom = max(nb, 1.0e-6)
                rel = float(np.linalg.norm(a - b)) / denom
                if max(na, nb) > 1.0e-6:
                    cos = float(np.dot(a.ravel(), b.ravel())) / max(na * nb, 1.0e-30)
                    min_cos = min(min_cos, cos)
                    assert cos >= 0.9999, f"{label}: param {k} cos={cos:.6f}"
                if rel > worst_rel:
                    worst_rel, worst_k = rel, k
                assert rel < 1.0e-2, f"{label}: param {k} rel_l2={rel:.3e}"
            print(
                f"PASS {label:20s} (detect_races=True): fwd={d_fwd:.2e} denc={d_enc:.2e} "
                f"min_cos={min_cos:.7f} worst_grad={worst_k} rel={worst_rel:.2e}",
                flush=True,
            )
    finally:
        if prev is None:
            os.environ.pop("HYDRA3_EDIT_SCORER_SOL", None)
        else:
            os.environ["HYDRA3_EDIT_SCORER_SOL"] = prev


def main() -> int:
    for fn in (
        test_tpu_v6e_mlir_exports_all_prod_batches,
        test_pallas_interpret_fwd_and_bwd_parity_all_regimes,
    ):
        fn()
        print(f"PASS {fn.__name__}", flush=True)
    print("ALL 2 WAVE-149B TESTS PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
