"""TPU v6e MLIR/VMEM budget, Pallas gradcheck, and BC/RL end-to-end tests for fused `chosen_mid_act`."""

from __future__ import annotations

import contextlib
import functools
import importlib.machinery
import importlib.util
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import patch

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR", str(Path(__file__).resolve().parents[2] / ".pixi/jax-cache-tpu-v1")
)
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "1.0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")

if "safetensors" not in sys.modules and importlib.util.find_spec("safetensors") is None:
    _st: Any = ModuleType("safetensors")
    _st_np: Any = ModuleType("safetensors.numpy")
    _st.__spec__ = importlib.machinery.ModuleSpec("safetensors", loader=None)
    _st_np.__spec__ = importlib.machinery.ModuleSpec("safetensors.numpy", loader=None)
    _st.__path__, _st.safe_open, _st.numpy = [], (lambda *a, **k: None), _st_np
    _st_np.load_file, _st_np.save_file = (lambda *a, **k: {}), (lambda *a, **k: None)
    sys.modules["safetensors"], sys.modules["safetensors.numpy"] = _st, _st_np

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hydra3_tpu.cli.train_bc import loss as bc_loss_mod
from hydra3_tpu.cli.train_bc.types import BcBatch, BcTrainConfig
from hydra3_tpu.config import V72ModelConfig, V72RlConfig
from hydra3_tpu.kernels import edit_scorer_actor1ch_sol_vmem as sol_vmem
from hydra3_tpu.kernels.edit_scorer_vmem import edit_scorer_all_k_vmem
from hydra3_tpu.model import (
    _bf16,
    _f32,
    backbone_forward,
    edit_scorer_forward,
    extract_all_k_sc_mid_act,
)
from hydra3_tpu.rl_loss import actor_mb_aux as rl_aux_mod
from hydra3_tpu.rl_loss import actor_minibatch_loss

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


def _vmem_by_name(fn: Any, *specs: Any) -> dict[str, dict[str, Any]]:
    jxr = jax.make_jaxpr(jax.jit(fn))(*specs)
    return {
        b["name"]: b
        for b in (_s4c._compute_vmem_logical_and_physical(e) for e in _s4c._walk_pallas_calls(jxr))
    }


def _make_cfg(
    width: int = 256, *, v73: bool = True, rms: bool = False, fp32: bool = False
) -> V72ModelConfig:
    return V72ModelConfig(
        preset="5m_clean",
        width=width,
        depth=4,
        heads=width // 64,
        ff_dim=width * 2,
        enable_event_gru=False,
        enable_attn_res=False,
        enable_graph_bias=True,
        wire_version=7 if v73 else 6,
        enable_cand_direct=False,
        enable_scorer_pre_rmsnorm=rms,
        scorer_fp32_head=fp32,
    )


def _make_scorer_params(cfg: V72ModelConfig, *, seed: int, has_v73: bool) -> dict[str, jax.Array]:
    sc = _s4c._make_v73_scorer_params(int(cfg.width), is_priv=False, seed=seed)
    if not has_v73:
        for k in ("scorer.w_hero_seat", "scorer.chi_geom_emb", "scorer.w_cand_feat"):
            sc.pop(k, None)
    return sc


def _make_full_actor_params(cfg: V72ModelConfig, *, seed: int) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    W, H, F = int(cfg.width), int(cfg.heads), int(cfg.ff_dim)
    ones_w = jnp.ones((W,), jnp.float32)

    def _rn(shape: tuple[int, ...], s: float = 0.05) -> jax.Array:
        return jnp.asarray(rng.normal(0.0, s, shape).astype(np.float32))

    p: dict[str, jax.Array] = {
        "stem.w": _rn((W, cfg.wire_width), 0.06),
        "stem.pos_emb": _rn((39, W)),
        "stem.gamma": ones_w,
        "final_norm.gamma": ones_w,
        "cand_target.w": _rn((4, W), 0.10),
        "cand_target.b": _rn((4,)),
    }
    if cfg.has_tok_ext:
        p["stem.w_ext"] = _rn((W, cfg.tok_ext_cols), 0.06)
    en = 11 if cfg.directed_graph_bias else 9
    w_sh = [("w_qgkv", (4 * W, W)), ("b_graph", (H, en)), ("w_o", (W, W))]
    w_sh += [("w_gate_up", (2 * F, W)), ("w_down", (W, F))]
    for i in range(cfg.depth):
        for k, sh in w_sh:
            p[f"layers.{i}.{k}"] = _rn(sh)
        for k in ("gamma_pre_attn", "gamma_q", "gamma_k", "gamma_pre_ffn"):
            p[f"layers.{i}.{k}"] = ones_w
    p.update(_make_scorer_params(cfg, seed=seed + 17, has_v73=cfg.wire_version >= 7))
    return p


def _make_rich_desc(rng: np.random.Generator, b_sz: int, lc: np.ndarray) -> np.ndarray:
    desc = np.full((b_sz, 32, 16), -1, dtype=np.int8)
    valid = np.arange(32)[None, :] < lc[:, None]
    gk = np.arange(b_sz)[:, None] + np.arange(32)[None, :]
    d = np.zeros((b_sz, 32, 16), dtype=np.int8)
    d[..., 0] = np.arange(32, dtype=np.int8)[None, :]
    d[..., 1] = ((np.arange(b_sz)[:, None] * 7 + np.arange(32)[None, :]) % 13).astype(np.int8)
    d[..., 2] = (gk % 5).astype(np.int8)
    d[..., 3] = np.where((gk % 9) == 0, 34, rng.integers(0, 34, (b_sz, 32))).astype(np.int8)
    d[..., 4], d[..., 5], d[..., 6] = (gk & 1), ((gk >> 1) & 1), ((gk >> 2) & 1)
    n_ed = gk % 5
    t0 = rng.integers(0, 34, (b_sz, 32))
    for j in range(4):
        ed_j = np.where((j == 0) | ((gk % (j + 2)) == 0), t0, rng.integers(0, 34, (b_sz, 32)))
        d[..., 7 + j] = np.where(j < n_ed, ed_j, 127).astype(np.int8)
        d[..., 11 + j] = np.where(j < n_ed, (gk + j) & 1, 0).astype(np.int8)
    d[..., 15] = ((gk >> 3) & 1).astype(np.int8)
    desc = np.where(valid[..., None], d, desc)
    chi = np.asarray(
        [
            [0, 4, 3, 2, 0, 0, 0, 3, 4, -1, -1, 0, 0, 0, 0, 0],
            [1, 4, 0, 5, 1, 0, 1, 4, 6, -1, -1, 1, 0, 0, 0, 1],
            [2, 4, 3, 8, 0, 1, 0, 6, 7, -1, -1, 0, 0, 0, 0, 0],
            [3, 5, 0, 13, 1, 0, 1, 13, 13, -1, -1, 0, 1, 0, 0, 1],
        ],
        dtype=np.int8,
    )
    for thr, off in ((8, 0), (24, 16)):
        for g in np.flatnonzero(lc >= thr)[:4]:
            desc[int(g), off : off + 4] = chi
    return desc


def _ref_chosen_mid(
    p: Any,
    cfg: V72ModelConfig,
    enc: jax.Array,
    d: jax.Array,
    lc: jax.Array,
    cf: jax.Array | None,
    ch: jax.Array,
) -> jax.Array:
    mid = extract_all_k_sc_mid_act(
        p, cfg, enc, d, lc, cand_feat_bf16=cf, use_fast_sigmoid_tanh=True
    )
    ch_i = ch.astype(jnp.int32)
    clip = jnp.clip(ch_i, 0, 31)
    ok = (ch_i >= 0) & (ch_i < 32) & (clip < jnp.clip(lc.astype(jnp.int32), 0, 32))
    picked = _bf16(mid[jnp.arange(int(enc.shape[0]), dtype=jnp.int32), clip])
    return jnp.where(ok[:, None], picked, jnp.bfloat16(0.0))


def _cos_pair(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a.ravel(), b.ravel())) / max(
        float(np.linalg.norm(a)) * float(np.linalg.norm(b)), 1e-30
    )


def _assert_cos(
    label: str,
    gp_s: dict[str, jax.Array],
    gp_r: dict[str, jax.Array],
    ge_s: jax.Array,
    ge_r: jax.Array,
    keys: list[str],
    tol: float = 0.99997,
) -> tuple[float, str, float]:
    gs, gr = np.asarray(ge_s, np.float32), np.asarray(ge_r, np.float32)
    assert np.all(np.isfinite(gs)), f"{label}: non-finite denc"
    enc_cos = _cos_pair(gs, gr) if max(np.linalg.norm(gs), np.linalg.norm(gr)) > 1e-5 else 1.0
    assert enc_cos >= tol, f"{label}: denc cos={enc_cos:.6f} < {tol}"
    min_c, wk, wrel = enc_cos, "denc", 0.0
    for k in keys:
        a, b = np.asarray(gp_s[k], np.float32), np.asarray(gp_r[k], np.float32)
        assert np.all(np.isfinite(a)), f"{label}: non-finite grad {k}"
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if max(na, nb) <= 1e-5:
            assert float(np.max(np.abs(a - b))) < 1e-4, f"{label}: zero-grad mismatch {k}"
            continue
        rel, cos = float(np.linalg.norm(a - b)) / max(nb, 1e-6), _cos_pair(a, b)
        min_c = min(min_c, cos)
        if rel > wrel:
            wrel, wk = rel, k
        assert cos >= tol, f"{label}: {k} cos={cos:.6f} < {tol}"
    return min_c, wk, wrel


def _sol_all_k_ch(
    p: Any,
    cfg: V72ModelConfig,
    e: jax.Array,
    orig_b: int,
    d: jax.Array,
    lc: jax.Array,
    ch: jax.Array,
    **extra: Any,
) -> tuple[jax.Array, jax.Array]:
    sink: list[jax.Array | None] = []
    d_key = "desc_u32" if extra.pop("u32", False) else "desc_bk"
    kw = {"enc_sb": e, "orig_B": orig_b, "legal_counts": lc, "return_dense_bk": True}
    kw.update({"emit_chosen_idx": ch, "chosen_mid_out": sink, d_key: d, **extra})
    lg = edit_scorer_all_k_vmem(p, cfg, **kw)[0]
    assert sink and sink[0] is not None
    return lg, sink[0]


def test_tpu_v6e_mlir_and_vmem_chosen_mid() -> None:
    """Offline `TPU v6 lite` Mosaic MLIR + VMEM audit for W=384 B=256/512/4096 & W=512 B=4096."""
    sds = jax.ShapeDtypeStruct
    with _sol_enabled():
        sol_vmem._ACTOR1CH_SOL_V73_CACHE.clear()
        sol_vmem._ACTOR1CH_SOL_CACHE.clear()
        cfg_leg = _make_cfg(384, v73=False, rms=False, fp32=False)
        p_leg = jax.tree.map(
            lambda x: sds(x.shape, x.dtype), _make_scorer_params(cfg_leg, seed=8200, has_v73=False)
        )
        leg_s = (
            p_leg,
            sds((88, 128, 384), jnp.bfloat16),
            sds((256, 32, 4), jnp.uint32),
            sds((256,), jnp.int32),
        )
        hlo_l, mods_l = _s4c._export_and_audit_mosaic(
            lambda p, e, d, lc: edit_scorer_all_k_vmem(
                p, cfg_leg, enc_sb=e, orig_B=256, desc_u32=d, legal_counts=lc, return_dense_bk=True
            )[0],
            *leg_s,
        )
        assert "hydra_es_sol1ch_fwd_ro_s4" in hlo_l and "hydra_es_sol1ch_v73_" not in hlo_l
        assert "hydra_es_sol1ch_fwd_ro_s4" in mods_l
        hlo_lc, mods_lc = _s4c._export_and_audit_mosaic(
            lambda p, e, d, lc, ch: _sol_all_k_ch(p, cfg_leg, e, 256, d, lc, ch, u32=True),
            *leg_s,
            sds((256,), jnp.int32),
        )
        k_lc = "hydra_es_sol1ch_v73_fwd_ro_s4_ch"
        assert k_lc in hlo_lc and k_lc in mods_lc
        _s4c._assert_clean_mosaic_mlir(k_lc, mods_lc[k_lc], allow_scf_for=False)

        for W, b_sz, n_sb, exp_s, fwd_cap, bwd_cap in (
            (384, 256, 88, 4, 20.0, 30.0),
            (384, 512, 176, 8, 20.0, 30.0),
            (384, 4096, 1376, 8, 20.0, 30.0),
            (512, 4096, 1376, 8, 20.0, 40.0),
        ):
            cfg = _make_cfg(W, v73=True, rms=True, fp32=True)
            p_s = jax.tree.map(
                lambda x: sds(x.shape, x.dtype),
                _make_scorer_params(cfg, seed=8201 + W + b_sz, has_v73=True),
            )
            specs = (
                p_s,
                sds((n_sb, 128, W), jnp.bfloat16),
                sds((b_sz, 32, 4), jnp.uint32),
                sds((b_sz, 32, 16), jnp.bfloat16),
                sds((b_sz,), jnp.int32),
                sds((b_sz,), jnp.int32),
            )

            def _ro(p, e, d, cf, lc, ch, _c=cfg, _nb=b_sz):
                return _sol_all_k_ch(p, _c, e, _nb, d, lc, ch, cand_feat_bf16=cf, u32=True)

            def _trn(p, e, d, cf, lc, ch, _fn=_ro):
                def _loss(pp, ee):
                    lg, cm = _fn(pp, ee, d, cf, lc, ch)
                    return jnp.sum(lg) + jnp.sum(cm.astype(jnp.float32))

                return jax.value_and_grad(_loss, argnums=(0, 1))(p, e)

            sol_vmem._ACTOR1CH_SOL_V73_CACHE.clear()
            hlo_r, mods_r = _s4c._export_and_audit_mosaic(_ro, *specs)
            ro_n = f"hydra_es_sol1ch_v73_fwd_ro_s{exp_s}_ch"
            assert ro_n in hlo_r and ro_n in mods_r
            _s4c._assert_clean_mosaic_mlir(ro_n, mods_r[ro_n], allow_scf_for=False)

            sol_vmem._ACTOR1CH_SOL_V73_CACHE.clear()
            hlo_t, mods_t = _s4c._export_and_audit_mosaic(_trn, *specs)
            tf_n = f"hydra_es_sol1ch_v73_fwd_trn_s{exp_s}_ch"
            tb_n = f"hydra_es_sol1ch_v73_bwd_s{exp_s}_ch"
            assert tf_n in hlo_t and tb_n in hlo_t
            _s4c._assert_clean_mosaic_mlir(tf_n, mods_t[tf_n], allow_scf_for=False)
            _s4c._assert_clean_mosaic_mlir(tb_n, mods_t[tb_n], allow_scf_for=False)
            vmap = _vmem_by_name(_trn, *specs)
            vf, vb = vmap[tf_n], vmap[tb_n]
            assert vf["limit_mib"] == 92.0 and vb["limit_mib"] == 92.0
            assert float(vf["physical_mib"]) <= fwd_cap and float(vb["physical_mib"]) <= bwd_cap
            print(
                f"PASS MLIR _ch W={W} B={b_sz:4d} s={exp_s}: "
                f"FWD={vf['logical_mib']:.2f}/{vf['physical_mib']:.2f} MiB "
                f"BWD={vb['logical_mib']:.2f}/{vb['physical_mib']:.2f} MiB",
                flush=True,
            )


def _check_regime(
    lbl: str,
    cfg: V72ModelConfig,
    sc: dict[str, jax.Array],
    enc_b39: jax.Array,
    enc_sb: jax.Array,
    desc_i8: jax.Array,
    cf_bk: jax.Array | None,
    lc_np: np.ndarray,
    ch_np: np.ndarray,
    w_lg: jax.Array,
    w_ch: jax.Array,
    *,
    extras: bool,
) -> None:
    orig_b, lc, ch_idx = int(enc_b39.shape[0]), jnp.asarray(lc_np), jnp.asarray(ch_np)
    vg = functools.partial(jax.value_and_grad, argnums=(0, 1), has_aux=True)
    ek = {"cand_feat_bf16": cf_bk, "sb_per_tile": 4, "interpret": True}

    def _sol(pp: Any, ee: jax.Array, *, sg: bool, wl: jax.Array, wc: jax.Array):
        lg, cm = _sol_all_k_ch(pp, cfg, ee, orig_b, desc_i8, lc, ch_idx, **ek)
        c_use = jax.lax.stop_gradient(cm) if sg else cm
        return jnp.sum(lg * wl) + jnp.sum(c_use.astype(jnp.float32) * wc), cm

    def _ref(pp: Any, ee: jax.Array):
        rkw = {
            "desc_bk": desc_i8,
            "cand_feat_bf16": cf_bk,
            "legal_counts": lc,
            "return_dense_bk": True,
        }
        lg = edit_scorer_forward(pp, cfg, ee, **rkw)[0]
        cm = _ref_chosen_mid(pp, cfg, ee, desc_i8, lc, cf_bk, ch_idx)
        return jnp.sum(lg * w_lg) + jnp.sum(cm.astype(jnp.float32) * w_ch), cm

    (_, cm_s), (gp_s, ge_sb) = vg(functools.partial(_sol, sg=False, wl=w_lg, wc=w_ch))(sc, enc_sb)
    (_, cm_r), (gp_r, ge_r) = vg(_ref)(sc, enc_b39)
    assert cm_s.shape == (orig_b, 256) and cm_s.dtype == jnp.bfloat16
    cms_f, cmr_f = np.asarray(_f32(cm_s)), np.asarray(_f32(cm_r))
    cm_diff, cm_cos = float(np.max(np.abs(cms_f - cmr_f))), _cos_pair(cms_f, cmr_f)
    cm_rel = float(np.linalg.norm(cms_f - cmr_f)) / max(float(np.linalg.norm(cmr_f)), 1e-6)
    assert cm_rel < 1e-2 and cm_cos >= 0.99997, f"{lbl}: cm rel={cm_rel:.3e} cos={cm_cos:.6f}"
    ok = (ch_np >= 0) & (ch_np < np.clip(lc_np, 0, 32))
    assert all(float(np.max(np.abs(cms_f[i]))) == 0.0 for i in range(orig_b) if not ok[i])
    keys = sorted(sc)
    mc, wk, wr = _assert_cos(lbl, gp_s, gp_r, _s4c._unpack_enc_3g_sb(ge_sb, orig_b), ge_r, keys)
    if extras:
        _, (gsg, esg) = vg(functools.partial(_sol, sg=True, wl=w_lg, wc=w_ch))(sc, enc_sb)
        bkw = {
            "orig_B": orig_b,
            "desc_bk": desc_i8,
            "legal_counts": lc,
            "return_dense_bk": True,
            **ek,
        }
        _, (gbase, ebase) = vg(
            lambda pp, ee: (jnp.sum(edit_scorer_all_k_vmem(pp, cfg, enc_sb=ee, **bkw)[0] * w_lg), 0)
        )(sc, enc_sb)
        v73_b = cfg.wire_version >= 7 or cfg.enable_scorer_pre_rmsnorm or cfg.scorer_fp32_head
        _assert_cos(
            f"{lbl}_sg",
            gsg,
            gbase,
            _s4c._unpack_enc_3g_sb(esg, orig_b),
            _s4c._unpack_enc_3g_sb(ebase, orig_b),
            keys,
            tol=0.999999 if v73_b else 0.99997,
        )
        _, (gch, _) = vg(functools.partial(_sol, sg=False, wl=jnp.zeros_like(w_lg), wc=w_ch))(
            sc, enc_sb
        )
        assert float(jnp.max(jnp.abs(gch["scorer.w_out"]))) == 0.0
        assert float(jnp.max(jnp.abs(gch["scorer.b_out"]))) == 0.0
        assert float(jnp.linalg.norm(gch["scorer.w_mid"])) > 1e-3
    print(
        f"PASS {lbl}: cm={cm_diff:.2e} cm_cos={cm_cos:.6f} min_cos={mc:.6f} worst={wk} rel={wr:.2e}",
        flush=True,
    )


@pytest.mark.parametrize(
    ("has_v73", "pre_rmsnorm", "fp32_head"),
    [(True, True, True), (True, True, False), (False, False, False)],
    ids=["v73_rms_fp32", "v73_rms_bf16", "v72_plain"],
)
def test_pallas_interpret_chosen_mid_fwd_bwd_gradcheck(
    has_v73: bool, pre_rmsnorm: bool, fp32_head: bool
) -> None:
    """`interpret=True` (`detect_races=True`) gradcheck across lo-only, hi-active, multitile, edge ch."""
    seed = 8300 + int(has_v73) * 4 + int(pre_rmsnorm) * 2 + int(fp32_head)
    rng = np.random.default_rng(seed)
    cfg = _make_cfg(256, v73=has_v73, rms=pre_rmsnorm, fp32=fp32_head)
    sc = _make_scorer_params(cfg, seed=seed, has_v73=has_v73)
    regimes = (
        (
            "lo_only",
            8,
            23,
            [0, 1, 12, 14, 15, 1, 8, 10] + [11] * 15,
            [0, 0, -1, 14, 35, 0, 7, 2] + [3] * 15,
        ),
        ("hi_act", 8, 24, [0, 1, 28, 16, 32, 24, 18, 15] * 3, [0, 0, 27, 16, 31, -1, 18, 15] * 3),
        (
            "mt_0_1",
            16,
            47,
            [12] * 24 + [26] * 23,
            [5, -1, 11, 12] * 6 + [25, 17, 3, -1] * 5 + [20, 16, 29],
        ),
        (
            "mt_1_0",
            16,
            47,
            [29] * 24 + [11] * 23,
            [28, 16, 4, -1] * 6 + [10, 0, 11, -1] * 5 + [9, 1, 2],
        ),
    )
    with _sol_enabled():
        for i, (rn, n_sb, orig_b, lc_l, ch_l) in enumerate(regimes):
            lc_np, ch_np = np.asarray(lc_l, np.int32), np.asarray(ch_l, np.int32)
            enc_b39 = jnp.asarray(rng.normal(0.0, 0.35, (orig_b, 39, 256)), jnp.bfloat16)
            enc_sb, n_chk = _s4c._pack_enc_3g_sb(enc_b39, align_sb=n_sb)
            assert n_chk == n_sb
            desc_i8 = jnp.asarray(_make_rich_desc(rng, orig_b, lc_np))
            cf = (
                jnp.asarray(rng.normal(0.0, 0.6, (orig_b, 32, 16)), jnp.bfloat16)
                if has_v73
                else None
            )
            wl = jnp.asarray(rng.normal(0.0, 0.4, (orig_b, 32)), jnp.float32)
            wc = jnp.asarray(rng.normal(0.0, 0.4, (orig_b, 256)), jnp.float32)
            lbl = f"v73={int(has_v73)} rms={int(pre_rmsnorm)} fp32={int(fp32_head)} {rn}"
            _check_regime(
                lbl, cfg, sc, enc_b39, enc_sb, desc_i8, cf, lc_np, ch_np, wl, wc, extras=(i == 1)
            )


def _make_tiled_sol_kernel_ops() -> dict[str, Any]:
    def _stem(p: Any, c: V72ModelConfig, tp: jax.Array, eg: Any, **kw: Any):
        del eg
        enc = backbone_forward(
            p,
            c,
            tp,
            tokens_priv_extra_bf16=kw.get("tokens_priv_extra_bf16"),
            tokens_ext_bf16=kw.get("tokens_ext_bf16"),
            kernel_ops={},
        )
        return (*_s4c._pack_enc_3g_sb(enc, align_sb=8), int(tp.shape[0]))

    class _Vert:
        def stack_weights(self, params: Any, *, cfg: V72ModelConfig) -> Any:
            return None

        def prestacked_sb(self, sw: Any, c: V72ModelConfig, r0_sb: jax.Array) -> jax.Array:
            return r0_sb

    es = functools.partial(edit_scorer_all_k_vmem, sb_per_tile=4, interpret=True)
    return {
        "use_tiled_enc_sb": True,
        "_interpret": True,
        "stem_pack_3g": _stem,
        "backbone_vert_train": _Vert(),
        "edit_scorer_all_k": es,
    }


def test_actor_bc_and_rl_microbatch_loss_eliminates_unpack_and_matches_ref() -> None:
    """End-to-end `actor_bc_microbatch_loss` & RL `actor_minibatch_loss` parity + bypass proof."""
    rng = np.random.default_rng(8401)
    cfg = _make_cfg(256, v73=True, rms=True, fp32=True)
    params = _make_full_actor_params(cfg, seed=8401)
    B = 24
    lc_np = np.asarray([1, 14, 28, 12, 20, 6, 17, 10] * 3, np.int32)
    desc_j = jnp.asarray(_make_rich_desc(rng, B, lc_np), jnp.int8)
    ch_j = jnp.asarray([0, 7, 25, 4, 18, 2, 16, 9] * 3, jnp.int32)
    tok_pub = jnp.asarray(rng.normal(0.0, 0.3, (B, 39, cfg.wire_width)), jnp.bfloat16)
    tok_ext = jnp.asarray(rng.normal(0.0, 0.3, (B, 39, cfg.tok_ext_cols)), jnp.bfloat16)
    cf_bk = jnp.asarray(rng.normal(0.0, 0.5, (B, 32, 16)), jnp.bfloat16)
    aw, cm = np.ones((B,), np.float32), np.ones((B,), np.float32)
    aw[5], cm[1::3] = 0.0, 0.0
    dpts_j = jnp.asarray(rng.normal(500.0, 4500.0, (B,)).astype(np.float32))
    cm_j = jnp.asarray(cm, jnp.float32)

    def _u16(x: jax.Array) -> jax.Array:
        return jax.lax.bitcast_convert_type(x, jnp.uint16)

    mask_u8 = jnp.asarray((np.arange(32)[None, :] < lc_np[:, None]).astype(np.uint8))
    aw_j = jnp.asarray(aw, jnp.float32)
    mb_f: list[Any] = [_u16(tok_pub), None, _u16(tok_ext), _u16(cf_bk), None, None, desc_j]
    mb_f += [mask_u8, ch_j, aw_j, None, None, dpts_j, cm_j, None, None, None]
    mb, tiled_ops = BcBatch(*mb_f), _make_tiled_sol_kernel_ops()

    def _forbid(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("Fallback unpack/cand_target_head_forward should be bypassed!")

    with _sol_enabled():
        for sg in (False, True):
            bc_kw: dict[str, Any] = {"preset": "5m_clean", "wire_version": 7, "batch_size": B}
            bc_kw.update(
                {"grad_accum": 1, "b1_weight": 0.0, "b2_weight": 0.0, "train_privq": False}
            )
            bc_kw.update({"cand_target_weight": 0.15, "cand_target_stop_grad": sg})
            bc_cfg = BcTrainConfig(**bc_kw, cand_target_all_rows=False)

            def _bc(pp: Any, ops: dict[str, Any], _bc: BcTrainConfig = bc_cfg):
                return bc_loss_mod.actor_bc_microbatch_loss(pp, cfg, _bc, mb, kernel_ops=ops)

            vg_bc = functools.partial(jax.value_and_grad, has_aux=True)
            with (
                patch.object(bc_loss_mod, "unpack_games_3_3d", side_effect=_forbid),
                patch.object(bc_loss_mod, "cand_target_head_forward", side_effect=_forbid),
            ):
                (ls, as_), gps = vg_bc(functools.partial(_bc, ops=tiled_ops))(params)
            (lr, ar), gpr = vg_bc(functools.partial(_bc, ops={}))(params)
            d_ct = abs(float(as_["l_cand_target"]) - float(ar["l_cand_target"]))
            assert float(as_["l_cand_target"]) > 0.1 and d_ct < 2e-3
            assert abs(float(ls) - float(lr)) < 2e-3
            for k in ("cand_target.w", "cand_target.b", "scorer.w_mid", "scorer.w_out", "stem.w"):
                a, b = np.asarray(gps[k], np.float32), np.asarray(gpr[k], np.float32)
                if max(float(np.linalg.norm(a)), float(np.linalg.norm(b))) > 1e-5:
                    assert _cos_pair(a, b) >= 0.9999, f"BC sg={sg} {k}: cos={_cos_pair(a, b)}"
            print(f"PASS BC sg={sg}: l_ct={float(as_['l_cand_target']):.5f} diff={d_ct:.2e}")

        rl_c: dict[str, Any] = {"b1_weight": 0.0, "b2_weight": 0.0, "kl_ema_beta": 0.0}
        rl_c.update({"cand_target_weight": 0.10, "use_q_boost": False, "dr_control_variate": False})
        rl_cfg = V72RlConfig(**rl_c, alpha_q_start=0.0, alpha_q_end=0.0)
        z_b2 = jnp.zeros((B, 3, 2), jnp.uint32)
        rl_kw: dict[str, Any] = {"tokens_bf16": tok_pub, "tokens_ext_bf16": tok_ext}
        rl_kw.update({"desc_bk": desc_j, "cand_feat_bf16": cf_bk, "chosen_local": ch_j})
        rl_kw.update(
            {"events_u32": jnp.zeros((B, 72), jnp.uint32), "event_lens": jnp.zeros((B,), jnp.int32)}
        )
        rl_kw.update(
            {
                "legal_counts": jnp.asarray(lc_np, jnp.int32),
                "q_priv": jnp.zeros((B, 32), jnp.float32),
            }
        )
        rl_kw.update(
            {"old_logp": jnp.full((B, 32), -2.5, jnp.float32), "hero_mask": jnp.asarray(aw > 0.0)}
        )
        rl_kw.update({"adv_td": jnp.asarray(rng.normal(0.0, 0.5, (B,)), jnp.float32)})
        rl_kw.update({"rank4_soft_tgt": jnp.full((B, 4, 4), 0.25, jnp.float32)})
        rl_kw.update({"hlgauss_tgt": dpts_j, "hlgauss_mask": cm_j, "b2_wait_u64": z_b2})
        rl_kw.update({"b1_target_u8": jnp.zeros((B, 4, 37), jnp.uint8), "b2_danger_u64": z_b2})
        rl_kw.update({"alpha_q": jnp.float32(0.0), "ent_scale": jnp.float32(0.01)})
        rl_kw["skip_actor_value_head"] = True
        with patch.object(rl_aux_mod, "cand_target_head_forward", side_effect=_forbid):
            (rls, ras), rgps = jax.value_and_grad(
                lambda pp: actor_minibatch_loss(pp, cfg, rl_cfg, kernel_ops=tiled_ops, **rl_kw),
                has_aux=True,
            )(params)
        (rlr, rar), rgpr = jax.value_and_grad(
            lambda pp: actor_minibatch_loss(pp, cfg, rl_cfg, kernel_ops={}, **rl_kw), has_aux=True
        )(params)
        d_rl = abs(float(ras["loss_cand_target"]) - float(rar["loss_cand_target"]))
        assert float(ras["loss_cand_target"]) > 0.1 and d_rl < 2e-3
        assert abs(float(rls) - float(rlr)) < 2e-3
        for k in ("cand_target.w", "scorer.w_mid"):
            assert (
                _cos_pair(np.asarray(rgps[k], np.float32), np.asarray(rgpr[k], np.float32))
                >= 0.9999
            )
        print(f"PASS RL e2e: l_ct={float(ras['loss_cand_target']):.5f} diff={d_rl:.2e}", flush=True)
