"""Fast CPU tests for EditScorer Pre-RMSNorm, FP32-head + valid-logit centering, and metadata."""

from __future__ import annotations

import dataclasses
import importlib.util
import re
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import WIRE_VERSION_V72, WIRE_VERSION_V73, V72ModelConfig
from hydra3_tpu.config.model_ckpt import infer_model_cfg_from_ckpt
from hydra3_tpu.ext.eval_ext.model_loaders import _resolve_v72_cfg_from_ckpt
from hydra3_tpu.model import stem as model_stem
from hydra3_tpu.rl_loss.kl_cov import _score_tapped_loop_logits
from hydra3_tpu.safetensors_io import (
    init_model_params,
    load_safetensors_metadata,
    params_to_numpy_f32,
    save_safetensors_numpy,
)

from hydra3_tpu import model as hm

allclose = np.testing.assert_allclose


def _assert_raises_val_err(pattern: str, fn: Callable[[], Any]) -> None:
    try:
        fn()
    except ValueError as exc:
        if not re.search(pattern, str(exc)):
            raise AssertionError(f"ValueError {str(exc)!r} did not match {pattern!r}") from exc
        return
    raise AssertionError(f"Expected ValueError matching {pattern!r}, but call succeeded")


def _load_merge_wsm_module() -> Any:
    path = Path(__file__).resolve().parents[1] / "scripts" / "merge_wsm_ckpts.py"
    spec = importlib.util.spec_from_file_location("merge_wsm_ckpts_under_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_tiny_cfg(
    *, with_cand_direct: bool = False, pre_rms: bool = False, fp32_head: bool = False
) -> V72ModelConfig:
    return V72ModelConfig(
        preset="tiny_test",
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        enable_event_gru=False,
        enable_attn_res=False,
        enable_graph_bias=False,
        wire_version=WIRE_VERSION_V73 if with_cand_direct else WIRE_VERSION_V72,
        enable_cand_direct=with_cand_direct,
        enable_scorer_pre_rmsnorm=pre_rms,
        scorer_fp32_head=fp32_head,
    )


def _make_scorer_batch(cfg: V72ModelConfig, *, seed: int = 123) -> SimpleNamespace:
    rng = np.random.default_rng(seed)
    lc = np.array([5, 1, 0, 7], dtype=np.int32)
    B, K, W = int(lc.shape[0]), 32, int(cfg.width)
    params = dict(init_model_params(cfg, seed=seed + 7))
    for key, mu, sd, sh in (
        ("scorer.b", 0.0, 0.3, (W,)),
        ("scorer.b_mid", 0.05, 0.2, (W,)),
        ("scorer.w_out", 0.1, 0.25, (W,)),
        ("scorer.w_cand_direct", 0.0, 0.35, (13, 16)),
        ("scorer.w_cand_feat", 0.0, 0.25, (W, 16)),
        ("scorer.w_hero_seat", 0.0, 0.2, (W, W)),
        ("scorer.chi_geom_emb", 0.0, 0.25, (3, W)),
    ):
        if key in params:
            params[key] = jnp.asarray(rng.normal(mu, sd, sh).astype(np.float32))
    params["scorer.b_out"] = jnp.asarray(np.array([0.73125], dtype=np.float32))

    enc = jnp.asarray(rng.normal(0.0, 0.7, (B, 39, W)).astype(np.float32), dtype=jnp.bfloat16)
    tok = jnp.asarray(rng.normal(0.0, 0.3, (B, 39, cfg.wire_width)), dtype=jnp.bfloat16)
    tok_ext = (
        jnp.asarray(rng.normal(0.0, 0.3, (B, 39, cfg.tok_ext_cols)), dtype=jnp.bfloat16)
        if cfg.has_tok_ext
        else None
    )
    desc_bk = np.full((B, K, 16), -1, dtype=np.int8)
    desc_bk[:, :, [0, 1, 3, 7]] = [20, 1, 12, 12]
    cf_bk = rng.normal(2.5, 1.0, (B, K, 16)).astype(np.float32)

    v_desc, v_cf, v_gid = [], [], []
    offsets, cur = np.zeros((B,), dtype=np.int32), 0
    for b in range(B):
        offsets[b] = cur
        for k in range(int(lc[b])):
            row = np.full((16,), -1, dtype=np.int8)
            if k == 0 and b == 3:
                row[[0, 1, 2, 3, 7, 8, 11, 12]] = [79, 4, 3, 4, 3, 5, 0, 1]
            elif k == 1 and b == 0:
                row[[0, 1, 2, 3, 7, 8, 11, 12]] = [76, 5, 2, 13, 13, 13, 1, 0]
            elif k == int(lc[b]) - 1 and b == 0:
                row[[0, 1]] = [84, 10]
            else:
                face = (b * 7 + k * 3) % 34
                row[[0, 1, 2, 3, 4, 7]] = [face, 1, 0, face, int(k % 2), face]
            desc_bk[b, k] = row
            cf_bk[b, k] = rng.normal(0.0, 0.7, (16,)).astype(np.float32)
            v_desc.append(row)
            v_cf.append(cf_bk[b, k])
            v_gid.append(b)
        cur += int(lc[b])

    for p in range(5):
        pad_row = np.full((16,), -1, dtype=np.int8)
        pad_row[[0, 1, 3, 7]] = [5, 1, 5, 5]
        v_desc.append(pad_row)
        v_cf.append(rng.normal(3.0, 1.0, (16,)).astype(np.float32))
        v_gid.append(B + (p % 2))

    return SimpleNamespace(
        params=params,
        enc=enc,
        tok=tok,
        tok_ext=tok_ext,
        desc_bk=jnp.asarray(desc_bk, dtype=jnp.int8),
        desc_i8=jnp.asarray(np.stack(v_desc), dtype=jnp.int8),
        cf_bk=jnp.asarray(cf_bk, dtype=jnp.bfloat16),
        cf_tc=jnp.asarray(np.stack(v_cf), dtype=jnp.bfloat16),
        gid=jnp.asarray(np.asarray(v_gid, dtype=np.int32)),
        offs=jnp.asarray(offsets, dtype=jnp.int32),
        lc=jnp.asarray(lc, dtype=jnp.int32),
        mask=jnp.asarray(np.arange(K)[None, :] < lc[:, None], dtype=jnp.bool_),
        B=B,
        K=K,
        n_valid=cur,
    )


def _assert_dense_tc_match(bk: np.ndarray, tc: np.ndarray, lc: np.ndarray, atol: float) -> None:
    idx = 0
    for b, n_raw in enumerate(lc):
        n = int(n_raw)
        if n > 0:
            allclose(bk[b, :n], tc[idx : idx + n], atol=atol)
            idx += n
        allclose(bk[b, n:], 0.0, atol=1e-6)


def _assert_valid_sums_zero(bk: np.ndarray, lc: np.ndarray) -> None:
    for b, n_raw in enumerate(lc):
        if int(n_raw) > 0:
            allclose(np.sum(bk[b, : int(n_raw)]), 0.0, atol=1e-5)


def _central_fd(
    fn: Callable[[jax.Array], jax.Array], arr: jax.Array, idx: Any, eps: float
) -> float:
    e = jnp.zeros_like(arr).at[idx].set(eps)
    return float((fn(arr + e) - fn(arr - e)) / (2.0 * eps))


def _check_param_fd(
    loss_fn: Callable[[Any], jax.Array], params: Any, key: str, idx: Any, grad_val: float
) -> None:
    def _f(val: jax.Array) -> jax.Array:
        return loss_fn({**params, key: val})

    allclose(grad_val, _central_fd(_f, params[key], idx, 1e-3), atol=2e-3, rtol=2e-2)


def _fwd_dense(
    p: Any, cfg: V72ModelConfig, e: jax.Array, b: SimpleNamespace, cd: bool
) -> jax.Array:
    cf = b.cf_bk if cd else None
    return hm.edit_scorer_forward(
        p, cfg, e, desc_bk=b.desc_bk, cand_feat_bf16=cf, legal_counts=b.lc, return_dense_bk=True
    )[0]


def _fwd_rag(p: Any, cfg: V72ModelConfig, e: jax.Array, b: SimpleNamespace, cd: bool) -> jax.Array:
    cf = b.cf_tc if cd else None
    return hm.edit_scorer_forward(p, cfg, e, b.desc_i8, b.gid, cand_feat_bf16=cf)[0]


def test_centering_primitives_fwd_and_finite_diff_vjp() -> None:
    """Dense `[B, K]` and ragged `[TC]` centering match in fwd + VJP including lc=1, lc=0, pad."""
    rng = np.random.default_rng(7)
    lc = np.array([5, 1, 0, 7], dtype=np.int32)
    B, K = len(lc), 12
    valid_bk = jnp.asarray(np.arange(K)[None, :] < lc[:, None], dtype=jnp.bool_)
    raw_np = rng.normal(3.5, 2.0, (B, K)).astype(np.float32)
    raw_np[~np.asarray(valid_bk)] = 999.0
    raw_bk = jnp.asarray(raw_np)

    raw_tc_v = [float(raw_np[b, k]) for b in range(B) for k in range(int(lc[b]))] + [777.0] * 3
    gid_v = [b for b in range(B) for _ in range(int(lc[b]))] + [B, B + 3, -1]
    n_valid = len(raw_tc_v) - 3
    raw_tc, gid = jnp.asarray(raw_tc_v, dtype=jnp.float32), jnp.asarray(gid_v, dtype=jnp.int32)

    out_bk = np.asarray(hm._center_valid_logits_bk_fp32(raw_bk, valid_bk))
    out_tc = np.asarray(hm._center_valid_logits_tc_fp32(raw_tc, gid, B))
    shifted = np.asarray(hm._center_valid_logits_bk_fp32(raw_bk + 42.25, valid_bk))
    allclose(out_bk, shifted, atol=1e-5)
    allclose(out_bk[1], 0.0, atol=1e-6)  # lc == 1
    allclose(out_bk[2], 0.0, atol=1e-6)  # lc == 0
    allclose(out_tc[n_valid:], 0.0, atol=1e-6)
    _assert_dense_tc_match(out_bk, out_tc, lc, atol=1e-6)
    _assert_valid_sums_zero(out_bk, lc)

    w_bk = jnp.asarray(rng.normal(0.0, 1.0, (B, K)).astype(np.float32))
    w_tc_vals = [float(w_bk[b, k]) for b in range(B) for k in range(int(lc[b]))] + [5.0, -3.0, 2.0]
    w_tc = jnp.asarray(w_tc_vals, dtype=jnp.float32)

    def loss_bk(x: jax.Array) -> jax.Array:
        return jnp.sum(jnp.sin(hm._center_valid_logits_bk_fp32(x, valid_bk)) * w_bk)

    def loss_tc(x: jax.Array) -> jax.Array:
        return jnp.sum(jnp.sin(hm._center_valid_logits_tc_fp32(x, gid, B)) * w_tc)

    g_bk, g_tc = np.asarray(jax.grad(loss_bk)(raw_bk)), np.asarray(jax.grad(loss_tc)(raw_tc))
    assert np.all(np.isfinite(g_bk)) and np.all(np.isfinite(g_tc))
    allclose(g_bk[1], 0.0, atol=1e-6)
    allclose(g_bk[2], 0.0, atol=1e-6)
    allclose(g_tc[n_valid:], 0.0, atol=1e-6)
    _assert_dense_tc_match(g_bk, g_tc, lc, atol=1e-6)
    _assert_valid_sums_zero(g_bk, lc)
    for i in range(raw_tc.shape[0]):
        allclose(g_tc[i], _central_fd(loss_tc, raw_tc, i, 1e-3), atol=2e-4, rtol=1e-3)


def _check_pure_jax_combo(pre_rms: bool, fp32_head: bool, with_cd: bool) -> None:
    cfg = _make_tiny_cfg(with_cand_direct=with_cd, pre_rms=pre_rms, fp32_head=fp32_head)
    b = _make_scorer_batch(cfg, seed=101 + int(with_cd))
    params, enc, lc = b.params, b.enc, np.asarray(b.lc)
    cf_bk = b.cf_bk if with_cd else None

    out_bk = np.asarray(_fwd_dense(params, cfg, enc, b, with_cd))
    mk = {"desc_bk": b.desc_bk, "cand_feat_bf16": cf_bk, "legal_mask": b.mask}
    out_mask = np.asarray(hm.edit_scorer_forward(params, cfg, enc, return_dense_bk=True, **mk)[0])
    sk = {
        "desc_bk": b.desc_bk,
        "cand_feat_bf16": cf_bk,
        "cand_offsets": b.offs,
        "legal_counts": b.lc,
    }
    out_scat = np.asarray(hm.edit_scorer_forward(params, cfg, enc, b.desc_i8, b.gid, **sk)[0])
    out_rag = np.asarray(_fwd_rag(params, cfg, enc, b, with_cd))

    allclose(out_bk, out_mask, atol=0.0)
    assert np.all(np.isfinite(out_bk)) and np.all(np.isfinite(out_rag))
    allclose(out_bk[2], 0.0, atol=1e-6)  # lc == 0
    if fp32_head:
        allclose(out_bk[1], 0.0, atol=1e-6)  # lc == 1 centered -> 0
        allclose(out_rag[b.n_valid :], 0.0, atol=1e-6)
    _assert_dense_tc_match(out_bk, out_scat, lc, atol=1e-6)
    _assert_dense_tc_match(out_bk, out_rag, lc, atol=2e-5)

    if fp32_head:
        nc_cfg = dataclasses.replace(cfg, logit_softcap=0.0)
        nc_np = np.asarray(_fwd_dense(params, nc_cfg, enc, b, with_cd))
        _assert_valid_sums_zero(nc_np, lc)
        allclose(out_bk, 18.0 * np.tanh(nc_np / 18.0), atol=1e-5)

    w_bk = jnp.asarray(np.random.default_rng(55).normal(0.0, 1.0, (b.B, b.K)).astype(np.float32))
    pad_n = int(b.desc_i8.shape[0]) - b.n_valid
    w_tc_v = [float(w_bk[g, k]) for g in range(b.B) for k in range(int(lc[g]))] + [0.0] * pad_n
    w_tc = jnp.asarray(w_tc_v, dtype=jnp.float32)

    def loss_d(p: Any, e: jax.Array) -> jax.Array:
        return jnp.sum(_fwd_dense(p, cfg, e, b, with_cd) * w_bk)

    def loss_r(p: Any, e: jax.Array) -> jax.Array:
        return jnp.sum(_fwd_rag(p, cfg, e, b, with_cd) * w_tc)

    gp_d, ge_d = jax.grad(loss_d, argnums=(0, 1))(params, enc)
    gp_r, ge_r = jax.grad(loss_r, argnums=(0, 1))(params, enc)
    assert np.all(np.isfinite(np.asarray(ge_d))) and np.all(np.isfinite(np.asarray(ge_r)))
    allclose(np.asarray(ge_d), np.asarray(ge_r), atol=3e-4, rtol=2e-3)
    keys = ["scorer.w_out", "scorer.b_out", "scorer.b_mid", "scorer.w_mid"]
    if with_cd:
        keys.append("scorer.w_cand_direct")
    for k in keys:
        assert np.all(np.isfinite(np.asarray(gp_d[k])))
        allclose(np.asarray(gp_d[k]), np.asarray(gp_r[k]), atol=3e-4, rtol=2e-3)
    if fp32_head:
        allclose(np.asarray(gp_d["scorer.b_out"]), 0.0, atol=1e-5)
        allclose(np.asarray(gp_r["scorer.b_out"]), 0.0, atol=1e-5)

    # Sub-BF16 FP32 scorer.w_out sensitivity (delta=1e-5 erased in BF16, preserved in FP32)
    w_big = jnp.where(jnp.abs(params["scorer.w_out"]) < 1.0, 1.5, params["scorer.w_out"])
    delta_w = jnp.full_like(w_big, jnp.float32(1.0e-5))
    assert bool(jnp.all(hm._bf16(w_big + delta_w) == hm._bf16(w_big)))
    lg_b = _fwd_dense({**params, "scorer.w_out": w_big}, cfg, enc, b, with_cd)
    lg_p = _fwd_dense({**params, "scorer.w_out": w_big + delta_w}, cfg, enc, b, with_cd)
    max_diff = float(jnp.max(jnp.abs(lg_p - lg_b)))
    if fp32_head:
        assert max_diff > 1.0e-6

        def loss_p(p: Any) -> jax.Array:
            return loss_d(p, enc)

        for idx_w in (0, 17, 63):
            _check_param_fd(
                loss_p, params, "scorer.w_out", idx_w, float(gp_d["scorer.w_out"][idx_w])
            )
        if with_cd:
            g_cd = float(gp_d["scorer.w_cand_direct"][1, 3])
            _check_param_fd(loss_p, params, "scorer.w_cand_direct", (1, 3), g_cd)
    else:
        assert max_diff == 0.0

    mid_all = hm.extract_all_k_sc_mid_act(
        params, cfg, enc, b.desc_bk, b.lc, cand_feat_bf16=cf_bk, use_fast_sigmoid_tanh=False
    )
    assert mid_all.dtype == (jnp.float32 if fp32_head else jnp.bfloat16)
    allclose(np.asarray(mid_all[2], dtype=np.float32), 0.0, atol=0.0)
    mid_ch = hm.extract_chosen_sc_mid_act(
        params, cfg, enc, b.desc_bk[:, 0, :], b.cf_bk[:, 0, :] if with_cd else None
    )
    assert mid_ch.dtype == mid_all.dtype
    tol = 2e-4 if fp32_head else 2e-2
    for g in (0, 1, 3):
        allclose(
            np.asarray(mid_ch[g], dtype=np.float32),
            np.asarray(mid_all[g, 0], dtype=np.float32),
            atol=tol,
        )


def test_pure_jax_pre_rmsnorm_fp32_head_parity_and_gradcheck() -> None:
    """Dense `[B, 32]` vs ragged `[TC]` fwd/grad parity, centering, d_b_out=0, FP32 w_out."""
    for pre_rms, fp32_h in ((True, False), (False, True), (True, True)):
        for with_cd in (False, True):
            _check_pure_jax_combo(pre_rms, fp32_h, with_cd)


def test_pre_rmsnorm_scale_invariance_and_custom_gather_reject() -> None:
    """Verify pre-RMSNorm scale invariance and custom_gather_fn ValueError guard."""
    cfg = _make_tiny_cfg(pre_rms=True, fp32_head=True)
    b = _make_scorer_batch(cfg, seed=202)
    a_t = jnp.asarray(np.random.default_rng(9).normal(0.0, 2.0, (4, cfg.width)), dtype=jnp.float32)
    m1 = hm._edit_scorer_mid_act(
        b.params, a_t, enable_pre_rmsnorm=True, rms_eps=0.0, fp32_head=True
    )
    m2 = hm._edit_scorer_mid_act(
        b.params, a_t * 5.0, enable_pre_rmsnorm=True, rms_eps=0.0, fp32_head=True
    )
    allclose(np.asarray(m1), np.asarray(m2), atol=1e-5)

    def _dummy_gather(*_args: Any) -> jax.Array:
        return jnp.zeros((b.desc_i8.shape[0], cfg.width), dtype=jnp.bfloat16)

    _assert_raises_val_err(
        "enable_scorer_pre_rmsnorm",
        lambda: hm.edit_scorer_forward(
            b.params, cfg, b.enc, b.desc_i8, b.gid, custom_gather_fn=_dummy_gather
        ),
    )


def test_dispatch_and_kl_cov_cand_direct_post_vmem_centering() -> None:
    """`scorer_dispatch` & `kl_cov` pass `skip_score_center=True` so post-VMEM owns centering."""
    for name in (
        "_apply_cand_direct_post_vmem",
        "_cand_direct_delta",
        "_center_valid_logits_bk_fp32",
        "_center_valid_logits_tc_fp32",
    ):
        assert getattr(model_stem, name) is getattr(hm, name)

    assert hm._fn_accepts_kwarg(hm.edit_scorer_forward, "skip_score_center") is True
    assert hm._fn_accepts_kwarg(lambda x: x, "skip_score_center") is False
    cfg = _make_tiny_cfg(with_cand_direct=True, pre_rms=True, fp32_head=True)
    b = _make_scorer_batch(cfg, seed=303)
    seen: list[dict[str, Any]] = []

    def stub_all_k(
        p: Any,
        c: V72ModelConfig,
        encoded: Any = None,
        desc_i8: Any = None,
        cand_game_id: Any = None,
        *,
        skip_score_center: bool = False,
        enc_sb: Any = None,
        orig_B: int | None = None,
        **rest: Any,
    ) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
        seen.append({"skip_score_center": skip_score_center, "softcap": c.logit_softcap})
        p_no_cd = {k: v for k, v in p.items() if k != "scorer.w_cand_direct"}
        enc_u = (
            enc_sb[:, :117, :].reshape(-1, 39, enc_sb.shape[-1])[: int(orig_B or 0)]
            if enc_sb is not None
            else encoded
        )
        return hm.edit_scorer_forward(
            p_no_cd, c, enc_u, desc_i8, cand_game_id, skip_score_center=skip_score_center, **rest
        )

    shared_kw: dict[str, Any] = {
        "desc_i8": b.desc_i8,
        "cand_game_id": b.gid,
        "desc_bk": b.desc_bk,
        "cand_feat_bf16": b.cf_bk,
        "cand_offsets": b.offs,
        "legal_counts": b.lc,
    }
    fm_kw = {
        **shared_kw,
        "tokens_ext_bf16": b.tok_ext,
        "skip_value_head": True,
        "skip_belief_heads": True,
    }
    ops = {"edit_scorer_all_k": stub_all_k}
    for dense in (True, False):
        seen.clear()
        ref = hm.forward_model(
            b.params, cfg, b.tok, return_dense_bk=dense, kernel_ops={}, **fm_kw
        ).action_logits
        disp = hm.forward_model(
            b.params, cfg, b.tok, return_dense_bk=dense, kernel_ops=ops, **fm_kw
        ).action_logits
        assert seen == [{"skip_score_center": True, "softcap": 0.0}]
        assert ref is not None and disp is not None
        allclose(np.asarray(disp), np.asarray(ref), atol=1e-5)

    n_sb = (b.B + 2) // 3
    enc_pad = jnp.concatenate(
        [b.enc, jnp.zeros((n_sb * 3 - b.B, 39, cfg.width), dtype=b.enc.dtype)]
    )
    enc_sb = jnp.concatenate(
        [
            enc_pad.reshape(n_sb, 117, cfg.width),
            jnp.zeros((n_sb, 11, cfg.width), dtype=b.enc.dtype),
        ],
        axis=1,
    )
    seen.clear()
    tap_lg = _score_tapped_loop_logits(
        b.params, cfg, enc_sb, b.B, use_dense_bk=True, kernel_ops=ops, **shared_kw
    )
    assert seen == [{"skip_score_center": True, "softcap": 0.0}]
    allclose(np.asarray(tap_lg), np.asarray(_fwd_dense(b.params, cfg, b.enc, b, True)), atol=1e-5)


def test_default_off_bit_exact_identity() -> None:
    """Default `(False, False)` preserves bit-exact baseline behavior."""
    cfg_def = V72ModelConfig.from_preset("4m_nogru")
    assert cfg_def.enable_scorer_pre_rmsnorm is False and cfg_def.scorer_fp32_head is False

    cfg = _make_tiny_cfg(with_cand_direct=True)
    b = _make_scorer_batch(cfg, seed=404)
    p = b.params
    a_c = jnp.asarray(
        np.random.default_rng(17).normal(0.0, 1.5, (4, 32, cfg.width)), dtype=jnp.float32
    )
    hact = hm._bf16(jax.nn.silu(a_c))
    v_c = (
        hm._f32(hm._gemm_bf16(hact, p["scorer.w_mid"]))
        + hm._f32(hm._bf16(p["scorer.b_mid"]))
        + hm._f32(hact)
    )
    cur_mid = hm._edit_scorer_mid_act(p, a_c)
    assert cur_mid.dtype == jnp.bfloat16 and np.array_equal(
        np.asarray(cur_mid), np.asarray(hm._bf16(jax.nn.silu(v_c)))
    )

    out_bk = _fwd_dense(p, cfg, b.enc, b, True)
    mid_all = hm.extract_all_k_sc_mid_act(
        p, cfg, b.enc, b.desc_bk, b.lc, cand_feat_bf16=b.cf_bk, use_fast_sigmoid_tanh=False
    )
    w_out = hm._bf16(p["scorer.w_out"])[None, :]
    delta_bk = hm._cand_direct_delta(p, b.desc_bk[..., 1].astype(jnp.int32), b.cf_bk, b.mask)
    raw_ref = (
        hm._gemm_bf16_to_f32(mid_all, w_out)[..., 0] + hm._f32(p["scorer.b_out"])[0] + delta_bk
    )
    ref_bk = (18.0 * jnp.tanh(raw_ref / 18.0)) * b.mask.astype(jnp.float32)
    assert np.array_equal(np.asarray(out_bk), np.asarray(ref_bk))


def test_privq_and_per_tile_fail_closed_guards() -> None:
    """Reject illegal PrivQ / `per_tile` combinations fail-closed; allow valid PrivQ pre-RMSNorm."""
    for pat, kw in (
        ("scorer_fp32_head", {"is_priv_qcritic": True, "scorer_fp32_head": True}),
        ("readout_mode", {"readout_mode": "per_tile", "enable_scorer_pre_rmsnorm": True}),
        ("readout_mode", {"readout_mode": "per_tile", "scorer_fp32_head": True}),
    ):
        _assert_raises_val_err(pat, lambda kw=kw: V72ModelConfig(**kw))
        _assert_raises_val_err(pat, lambda kw=kw: V72ModelConfig.from_preset("14m", **kw))

    a_fp32 = V72ModelConfig.from_preset(
        "14m", enable_scorer_pre_rmsnorm=True, scorer_fp32_head=True
    )
    _assert_raises_val_err(
        "scorer_fp32_head", lambda: dataclasses.replace(a_fp32, is_priv_qcritic=True)
    )
    _assert_raises_val_err(
        "readout_mode", lambda: dataclasses.replace(a_fp32, readout_mode="per_tile")
    )

    priv_pre = V72ModelConfig.from_preset(
        "14m", is_priv_qcritic=True, enable_scorer_pre_rmsnorm=True
    )
    assert priv_pre.enable_scorer_pre_rmsnorm is True and priv_pre.scorer_fp32_head is False
    pt_cfg = V72ModelConfig.from_preset("14m", readout_mode="per_tile")
    assert pt_cfg.enable_scorer_pre_rmsnorm is False and pt_cfg.scorer_fp32_head is False


def test_metadata_roundtrip_save_infer_wsm_merge_and_eval_ext() -> None:
    """Round-trip save -> infer -> merge_wsm_ckpts (pass + fail-closed) -> eval_ext resolver."""
    wsm = _load_merge_wsm_module()
    base_cfg = V72ModelConfig.from_preset("4m_nogru")
    np_a = params_to_numpy_f32(init_model_params(base_cfg, seed=11))
    np_b = params_to_numpy_f32(init_model_params(base_cfg, seed=22))
    keys, shapes = list(np_a), {k: tuple(int(d) for d in v.shape) for k, v in np_a.items()}

    with tempfile.TemporaryDirectory() as td:
        tmp, paths = Path(td), {}
        for pre_rms, fp32_h in ((False, False), (True, False), (False, True), (True, True)):
            cfg_c = V72ModelConfig.from_preset(
                "4m_nogru", enable_scorer_pre_rmsnorm=pre_rms, scorer_fp32_head=fp32_h
            )
            p = tmp / f"ckpt_{int(pre_rms)}_{int(fp32_h)}_gen001.safetensors"
            save_safetensors_numpy(p, np_a, metadata={"arch": "4m_nogru"}, cfg=cfg_c)
            meta = load_safetensors_metadata(p)
            assert ("enable_scorer_pre_rmsnorm" in meta) is pre_rms
            assert (meta.get("enable_scorer_pre_rmsnorm") == "true") is pre_rms
            assert ("scorer_fp32_head" in meta) is fp32_h
            assert (meta.get("scorer_fp32_head") == "true") is fp32_h
            for r_cfg in (
                infer_model_cfg_from_ckpt(keys, shapes, metadata=meta),
                _resolve_v72_cfg_from_ckpt(str(p), "auto"),
            ):
                assert r_cfg.enable_scorer_pre_rmsnorm is pre_rms
                assert r_cfg.scorer_fp32_head is fp32_h
            paths[(pre_rms, fp32_h)] = p

        inf_yes = infer_model_cfg_from_ckpt(
            keys, shapes, metadata={"enable_scorer_pre_rmsnorm": "YES", "scorer_fp32_head": "1"}
        )
        assert inf_yes.enable_scorer_pre_rmsnorm is True and inf_yes.scorer_fp32_head is True
        priv_meta = {"enable_scorer_pre_rmsnorm": "true", "scorer_fp32_head": "true"}
        priv_inf = infer_model_cfg_from_ckpt(keys, shapes, is_priv_qcritic=True, metadata=priv_meta)
        assert priv_inf.enable_scorer_pre_rmsnorm is True and priv_inf.scorer_fp32_head is False

        cfg_tt = V72ModelConfig.from_preset(
            "4m_nogru", enable_scorer_pre_rmsnorm=True, scorer_fp32_head=True
        )
        p_g2 = tmp / "ckpt_1_1_gen002.safetensors"
        save_safetensors_numpy(p_g2, np_b, metadata={"arch": "4m_nogru"}, cfg=cfg_tt)
        merged_out = tmp / "merged_1_1.safetensors"
        res = wsm.merge_checkpoints(
            [paths[(True, True)], p_g2], mode="uniform", output_path=merged_out
        )
        assert res["num_ckpts"] == 2
        m_cfg = _resolve_v72_cfg_from_ckpt(str(merged_out), "auto")
        assert m_cfg.enable_scorer_pre_rmsnorm is True and m_cfg.scorer_fp32_head is True

        for bad_pair in (
            (paths[(False, False)], paths[(True, False)]),
            (paths[(False, False)], paths[(False, True)]),
            (paths[(True, False)], paths[(True, True)]),
        ):
            _assert_raises_val_err(
                r"Metadata .* mismatch",
                lambda bp=bad_pair: wsm.merge_checkpoints(bp, mode="uniform", stats_only=True),
            )


def main() -> None:
    tests = [
        test_centering_primitives_fwd_and_finite_diff_vjp,
        test_pure_jax_pre_rmsnorm_fp32_head_parity_and_gradcheck,
        test_pre_rmsnorm_scale_invariance_and_custom_gather_reject,
        test_dispatch_and_kl_cov_cand_direct_post_vmem_centering,
        test_default_off_bit_exact_identity,
        test_privq_and_per_tile_fail_closed_guards,
        test_metadata_roundtrip_save_infer_wsm_merge_and_eval_ext,
    ]
    t0 = time.perf_counter()
    for fn in tests:
        ts = time.perf_counter()
        fn()
        print(f"[PASS] {fn.__name__} ({time.perf_counter() - ts:.2f}s)")
    print(f"ALL {len(tests)}/{len(tests)} tests PASSED in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
