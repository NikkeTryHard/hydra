"""CPU regression tests for Wave-4 hostile-audit fixes (P1-1, P1-2, P2)."""

from __future__ import annotations

import dataclasses
import importlib.util
import re
import tempfile
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import WIRE_VERSION_V73, V72ModelConfig, V72RlConfig
from hydra3_tpu.kernels.edit_scorer_vmem import edit_scorer_all_k_multihead_vmem
from hydra3_tpu.rl_loss.opd_chosen import _chosen_q_rank4_opp_ce_loss
from hydra3_tpu.rl_loss.privq import privq_minibatch_loss, privq_tv_loss
from hydra3_tpu.safetensors_io import init_model_params

from hydra3_tpu import model as hm

allclose = np.testing.assert_allclose
_RAND_SUFFIXES = frozenset(
    {
        "b",
        "b_mid",
        "w_out",
        "w_q_rank4",
        "b_q_rank4",
        "w_q_rank4_opp",
        "b_q_rank4_opp",
        "w_cand_feat",
        "w_hero_seat",
        "chi_geom_emb",
    }
)


def _tiny_cfg(width: int, **kw: Any) -> V72ModelConfig:
    a = {"preset": "tiny_r12", "width": width, "depth": 1, "heads": 1, "ff_dim": 128}
    b = {"wire_version": WIRE_VERSION_V73, "enable_event_gru": False, "enable_attn_res": False}
    c = {"enable_graph_bias": False, "enable_cand_direct": False}
    return V72ModelConfig(**{**a, **b, **c, **kw})


def _pack_enc_sb(enc_39: jax.Array) -> jax.Array:
    B, W = int(enc_39.shape[0]), int(enc_39.shape[2])
    n_sb = ((B + 2) // 3) + (((B + 2) // 3) & 1)
    pad_b, z = n_sb * 3 - B, jnp.bfloat16(0.0)
    ep = jnp.pad(enc_39, ((0, pad_b), (0, 0), (0, 0)), constant_values=z) if pad_b else enc_39
    return jnp.pad(ep.reshape(n_sb, 117, W), ((0, 0), (0, 11), (0, 0)), constant_values=z)


def _make_desc_cf(B: int, K: int, lc: np.ndarray, seed: int) -> tuple[jax.Array, jax.Array]:
    rng = np.random.default_rng(seed)
    desc = np.full((B, K, 16), -1, dtype=np.int8)
    desc[:, :, [0, 1, 3, 7]] = [20, 1, 12, 12]
    cf = rng.normal(0.0, 0.7, (B, K, 16)).astype(np.float32)
    for b in range(B):
        for k in range(int(lc[b])):
            row = np.full((16,), -1, dtype=np.int8)
            if (b, k) == (3, 0):
                row[[0, 1, 2, 3, 7, 8, 11, 12]] = [79, 4, 3, 4, 3, 5, 0, 1]
            elif (b, k) == (0, 1):
                row[[0, 1, 2, 3, 7, 8, 11, 12]] = [76, 5, 2, 13, 13, 13, 1, 0]
            elif b == 0 and k == int(lc[b]) - 1:
                row[[0, 1]] = [84, 10]
            else:
                f = (b * 7 + k * 3) % 34
                row[[0, 1, 2, 3, 4, 7]] = [f, 1, 0, f, int(k % 2), f]
            desc[b, k] = row
    return jnp.asarray(desc, dtype=jnp.int8), jnp.asarray(cf, dtype=jnp.bfloat16)


def _init_rand(cfg: V72ModelConfig, seed: int, rng: np.random.Generator) -> dict[str, jax.Array]:
    p = dict(init_model_params(cfg, seed=seed))
    for k, val in list(p.items()):
        if k.startswith("scorer.") and k.split(".", 1)[1] in _RAND_SUFFIXES:
            p[k] = jnp.asarray(rng.normal(0.0, 0.25, val.shape).astype(np.float32))
    return p


def test_multihead_vmem_fp32_head_and_pre_rmsnorm() -> None:
    """P1-1: `edit_scorer_all_k_multihead_vmem` honors `scorer_fp32_head` + `pre_rmsnorm`."""
    lc_np = np.array([5, 1, 0, 7, 4, 6], dtype=np.int32)
    B, K, W = int(lc_np.shape[0]), 32, 128
    lc, valid_bk = jnp.asarray(lc_np, jnp.int32), np.arange(K)[None, :] < lc_np[:, None]
    desc_bk, cf_bk = _make_desc_cf(B, K, lc_np, seed=41)
    rng = np.random.default_rng(77)
    enc_39 = jnp.asarray(rng.normal(0.0, 0.7, (B, 39, W)).astype(np.float32), jnp.bfloat16)
    enc_sb, mh = _pack_enc_sb(enc_39), edit_scorer_all_k_multihead_vmem

    for pre_rms in (False, True):
        cfg = _tiny_cfg(W, enable_scorer_pre_rmsnorm=pre_rms, scorer_fp32_head=True)
        p = _init_rand(cfg, 101 + int(pre_rms), rng)
        p["scorer.b_out"] = jnp.asarray([0.625], dtype=jnp.float32)
        w_m1 = p["scorer.w_out"][None, :]
        w_m3 = jnp.concatenate([w_m1, jnp.asarray(rng.normal(0.0, 0.25, (2, W)), jnp.float32)])
        kw: dict[str, Any] = {"cand_feat_bf16": cf_bk, "use_pallas": True}
        lg_sb, best_sb = mh(p, cfg, enc_sb, desc_bk, lc, w_m1, **kw)
        lg_39, _ = mh(p, cfg, enc_39, desc_bk, lc, w_m1, **kw)
        fkw: dict[str, Any] = {"desc_bk": desc_bk, "cand_feat_bf16": cf_bk, "legal_counts": lc}
        ref = hm.edit_scorer_forward(p, cfg, enc_39, return_dense_bk=True, **fkw)[0]
        lg_np = np.asarray(lg_sb[:, :, 0])
        allclose(lg_np[valid_bk], np.asarray(ref)[valid_bk], atol=1e-5)
        allclose(lg_np, np.asarray(lg_39[:, :, 0]), atol=1e-6)
        assert np.all(lg_np[~valid_bk] == np.float32(-1e9))
        assert all(0 <= int(best_sb[i, 0]) < int(n) for i, n in enumerate(lc_np) if n > 0)

        nc_cfg = dataclasses.replace(cfg, logit_softcap=0.0)
        nc_m3 = np.asarray(mh(p, nc_cfg, enc_sb, desc_bk, lc, w_m3, **kw)[0])
        cap_m3 = np.asarray(mh(p, cfg, enc_sb, desc_bk, lc, w_m3, **kw)[0])
        b_sh = jnp.asarray([10.5, -7.25, 3.75], dtype=jnp.float32)
        shift_m3 = np.asarray(mh(p, cfg, enc_sb, desc_bk, lc, w_m3, b_sh, **kw)[0])
        for i, n in enumerate(lc_np):
            if n > 0:
                allclose(np.sum(nc_m3[i, :n, :], axis=0), 0.0, atol=1e-5)
        allclose(nc_m3[1, 0, :], 0.0, atol=1e-6)
        allclose(cap_m3[valid_bk], 18.0 * np.tanh(nc_m3[valid_bk] / 18.0), atol=1e-5)
        allclose(cap_m3, shift_m3, atol=1e-5)

        w_big = jnp.where(jnp.abs(w_m1) < 1.0, jnp.float32(1.5), w_m1)
        dw = jnp.full_like(w_big, jnp.float32(1.0e-5))
        assert bool(jnp.all(hm._bf16(w_big + dw) == hm._bf16(w_big)))
        lg0 = mh(p, cfg, enc_sb, desc_bk, lc, w_big, **kw)[0]
        lg1 = mh(p, cfg, enc_sb, desc_bk, lc, w_big + dw, **kw)[0]
        assert float(np.max(np.abs(np.asarray(lg1 - lg0)[valid_bk]))) > 1.0e-6

        cfg_bf = dataclasses.replace(cfg, scorer_fp32_head=False)
        kw_bf: dict[str, Any] = {"cand_feat_bf16": cf_bk, "use_pallas": False}
        bf0 = mh(p, cfg_bf, enc_sb, desc_bk, lc, w_big, **kw_bf)[0]
        bf1 = mh(p, cfg_bf, enc_sb, desc_bk, lc, w_big + dw, **kw_bf)[0]
        assert float(np.max(np.abs(np.asarray(bf1 - bf0)[valid_bk]))) == 0.0


def test_chosen_q_rank4_opp_ce_loss_pre_rmsnorm_and_privq_wiring() -> None:
    """P1-2: `_chosen_q_rank4_opp_ce_loss` + `privq.py` callers honor `enable_scorer_pre_rmsnorm`."""
    B, W, opp_ce = 6, 64, _chosen_q_rank4_opp_ce_loss
    pq_kw = {"is_priv_qcritic": True, "enable_dist_q_rank4": True, "enable_qboost_4seat": True}
    cfg_pre = _tiny_cfg(W, enable_scorer_pre_rmsnorm=True, **pq_kw)
    cfg_no = dataclasses.replace(cfg_pre, enable_scorer_pre_rmsnorm=False)
    rng = np.random.default_rng(209)
    p = _init_rand(cfg_pre, 31, rng)
    desc_bk, cf_bk = _make_desc_cf(B, 32, np.array([4, 3, 5, 2, 6, 3], np.int32), seed=88)
    ch_d, ch_cf = desc_bk[:, 0, :], cf_bk[:, 0, :]
    enc_39 = jnp.asarray(rng.normal(0.0, 2.5, (B, 39, W)).astype(np.float32), jnp.bfloat16)
    rk4 = np.eye(4, dtype=np.float32)[(np.arange(B)[:, None] + np.arange(4)[None, :]) % 4]
    rk4_j, opp_t = jnp.asarray(rk4), jnp.asarray(rk4[:, 1:4, :])
    act, n_act = jnp.asarray([True, True, False, True, True, True]), jnp.float32(5.0)

    mid = hm.extract_chosen_sc_mid_act(p, cfg_pre, enc_39, ch_d, ch_cf)
    assert mid.dtype == jnp.bfloat16
    q_opp = (
        hm._gemm_bf16_to_f32(mid, p["scorer.w_q_rank4_opp"]) + p["scorer.b_q_rank4_opp"][None, :]
    ).reshape(B, 3, 4)
    ce = -jnp.sum(opp_t * jax.nn.log_softmax(q_opp, axis=-1), axis=-1)
    ref = (jnp.sum(jnp.where(act[:, None], ce, 0.0)) / n_act) * jnp.float32(1.0 / 3.0)

    l_pre = opp_ce(p, enc_39, ch_d, opp_t, act, n_act, ch_cf, cfg=cfg_pre)
    l_sb = opp_ce(p, _pack_enc_sb(enc_39), ch_d, opp_t, act, n_act, ch_cf, cfg=cfg_pre)
    l_no = opp_ce(p, enc_39, ch_d, opp_t, act, n_act, ch_cf, cfg=cfg_no)
    l_def = opp_ce(p, enc_39, ch_d, opp_t, act, n_act, ch_cf)
    allclose(float(l_pre), float(ref), atol=1e-5)
    allclose(float(l_sb), float(ref), atol=1e-5)
    allclose(float(l_def), float(l_no), atol=1e-6)
    assert abs(float(l_pre) - float(l_no)) > 1e-3

    rl_cfg = V72RlConfig(q_rk4_weight=1.0, q_mse_weight=0.5, rank4_weight=1.0, hlgauss_weight=0.0)
    tok = jnp.asarray(rng.normal(0.0, 2.0, (B, 39, cfg_pre.wire_width)), jnp.bfloat16)
    ret = jnp.asarray(rng.normal(0.0, 0.5, (B,)), jnp.float32)
    ext = jnp.asarray(rng.normal(0.0, 1.0, (B, 39, cfg_pre.tok_ext_cols)), jnp.bfloat16)
    ev, el = jnp.zeros((B, cfg_pre.max_events), jnp.uint32), jnp.zeros((B,), jnp.int32)
    u4 = jnp.asarray([1.0, 0.6, 0.0, -1.2], jnp.float32)
    c1: dict[str, Any] = {"tokens_ext_bf16": ext, "events_u32": ev, "event_lens": el}
    comm = {**c1, "chosen_desc_i8": ch_d, "chosen_cand_feat_bf16": ch_cf, "u4": u4}
    enc_live = hm.forward_model(p, cfg_pre, tok, skip_belief_heads=True, **comm).encoded
    all_a = jnp.ones((B,), jnp.bool_)
    exp_opp = opp_ce(p, enc_live, ch_d, opp_t, all_a, jnp.float32(B), ch_cf, cfg=cfg_pre)
    bad_opp = opp_ce(p, enc_live, ch_d, opp_t, all_a, jnp.float32(B), ch_cf, cfg=cfg_no)
    mb_a = {"tokens_priv_bf16": tok, "returns": ret, "rank4_soft_tgt": rk4_j}
    mb_b = {"hlgauss_tgt": ret, "hlgauss_mask": jnp.ones((B,), jnp.float32)}
    _, mb_aux = privq_minibatch_loss(p, cfg_pre, rl_cfg, **comm, **mb_a, **mb_b)
    allclose(float(mb_aux["q_opp_rk4_ce"]), float(exp_opp), atol=1e-5)
    assert abs(float(mb_aux["q_opp_rk4_ce"]) - float(bad_opp)) > 1e-3

    tv_kw = {**comm, "tokens_priv_bf16": tok, "term_returns": ret, "term_rank4_onehot": rk4_j}
    tv_on, _ = privq_tv_loss(p, cfg_pre, rl_cfg, **tv_kw)
    cfg_no4 = dataclasses.replace(cfg_pre, enable_qboost_4seat=False)
    tv_off, _ = privq_tv_loss(p, cfg_no4, rl_cfg, **tv_kw)
    allclose(float(tv_on - tv_off), float(exp_opp), atol=1e-5)


def test_merge_wsm_ckpts_normalizes_scorer_bool_metadata() -> None:
    """P2: `merge_wsm_ckpts` normalizes boolean scorer keys and still fails closed on mismatches."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "merge_wsm_ckpts.py"
    spec = importlib.util.spec_from_file_location("merge_wsm_ckpts_hostile_test", path)
    assert spec is not None and spec.loader is not None
    wsm: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wsm)
    pr, fp = "enable_scorer_pre_rmsnorm", "scorer_fp32_head"
    m0 = [{pr: "1", fp: "YES"}, {pr: "true", fp: "true"}, {pr: "", fp: "0"}]
    metas = [*m0, {pr: "false", fp: "no"}, {}, {pr: "maybe", fp: "false"}]
    with tempfile.TemporaryDirectory() as td:
        ps = [Path(td) / f"c{i}_gen{i + 1:03d}.safetensors" for i in range(len(metas))]
        for i, (p, m) in enumerate(zip(ps, metas)):
            arr = {"scorer.w_out": np.array([1.0 + i, 2.0 + i], dtype=np.float64)}
            wsm.save_safetensors_atomic(p, arr, {"scorer.w_out": "F32"}, {"arch": "4m_nogru", **m})
        for i, j in ((0, 1), (2, 3), (3, 4)):
            res = wsm.merge_checkpoints([ps[i], ps[j]], mode="uniform", stats_only=True)
            assert res["num_ckpts"] == 2
        for i, j in ((1, 3), (0, 2), (1, 4), (3, 5)):
            try:
                wsm.merge_checkpoints([ps[i], ps[j]], mode="uniform", stats_only=True)
            except ValueError as exc:
                assert re.search(r"Metadata .* mismatch", str(exc)), str(exc)
            else:
                raise AssertionError(f"Expected metadata mismatch for pair ({i}, {j})")


def main() -> None:
    t0 = time.perf_counter()
    for fn in (
        test_multihead_vmem_fp32_head_and_pre_rmsnorm,
        test_chosen_q_rank4_opp_ce_loss_pre_rmsnorm_and_privq_wiring,
        test_merge_wsm_ckpts_normalizes_scorer_bool_metadata,
    ):
        ts = time.perf_counter()
        fn()
        print(f"[PASS] {fn.__name__} ({time.perf_counter() - ts:.2f}s)")
    print(f"ALL 3/3 tests PASSED in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
