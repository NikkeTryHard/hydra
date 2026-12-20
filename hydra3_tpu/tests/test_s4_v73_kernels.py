"""Gate G3 verification suite for Stage S4 (Zero-Init v7.3) Pallas Mosaic VMEM kernels.

Covers all 3 Track-2 kernels on CPU (`JAX_PLATFORMS=cpu`) under `interpret=True`
(`detect_races=True`) plus full production (`W=512, B=2048`) programmatic VMEM budget
and offline TPU v6e (`TPU v6 lite`) `jax.export` Mosaic MLIR verification:
1. EditScorer B1 (`edit_scorer_vmem.py`): `all_k_sb`, `all_k_7g`, `chosen_sb`, `chosen_7g`
   with `scorer.w_hero_seat`, `scorer.chi_geom_emb` (rows 35..37), and `scorer.w_cand_feat`.
2. Split-Stem B2 (`stem_pack_3g_vmem.py`): Actor (`128+16`) and PrivQ (`128+16+16`)
   with `stem.w_ext` and zero outer HBM concat.
3. Event-GRU B3 (`event_gru_vmem.py`): `T=72` & `T=96` (`384`-row 3-game scatter +
   2-half `(48, 128)` VREG-safe sub-tiling) across `ev_len in {0, 1, 72, 85, 96}`.
"""

from __future__ import annotations

import contextlib
import io
import math
import os
import re
import time
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", ".pixi/jax-cache-tpu-v1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import SEQ_LEN, V72ModelConfig
from hydra3_tpu.kernels import edit_scorer_vmem as esv
from hydra3_tpu.kernels import event_gru_vmem as egv
from hydra3_tpu.kernels import pl
from hydra3_tpu.kernels.edit_scorer_vmem import (
    edit_scorer_all_k_vmem,
    edit_scorer_chosen_vmem,
)
from hydra3_tpu.kernels.event_gru_vmem import (
    event_gru_fused_vmem,
    make_event_gru_fused_vmem_op,
)
from hydra3_tpu.kernels.stem_pack_3g_vmem import stem_pack_3g_vmem
from hydra3_tpu.model import _bf16, _decode_edit_desc, _f32
from jax import export, lax
from jax._src import mesh as jax_mesh


def _max_abs(a: jax.Array, b: jax.Array) -> float:
    return float(jnp.max(jnp.abs(_f32(a) - _f32(b))))


def _rel(a: jax.Array, b: jax.Array) -> float:
    af, bf = _f32(a), _f32(b)
    return float(jnp.linalg.norm(af - bf) / jnp.maximum(jnp.linalg.norm(af), 1.0e-8))


def _make_tiny_cfg(W: int = 128, *, is_priv: bool = False) -> V72ModelConfig:
    return V72ModelConfig(
        width=W,
        depth=2,
        heads=4,
        ff_dim=W * 2,
        is_priv_qcritic=is_priv,
        enable_dist_q_rank4=is_priv,
    )


def _pack_enc_3g_sb(enc: jax.Array, *, align_sb: int = 2) -> tuple[jax.Array, int]:
    """Pack `[B, 39, W]` into 3-game backbone superblocks `[n_sb, 128, W]`."""
    B, S, W = enc.shape
    assert S == SEQ_LEN
    n_sb_raw = (B + 2) // 3
    n_sb = ((n_sb_raw + align_sb - 1) // align_sb) * align_sb
    b_pad = n_sb * 3
    enc_p = (
        jnp.pad(enc, ((0, b_pad - B), (0, 0), (0, 0)), constant_values=jnp.asarray(0.0, enc.dtype))
        if b_pad > B
        else enc
    )
    sb = enc_p.reshape(n_sb, 3 * SEQ_LEN, W)
    sb = jnp.pad(
        sb, ((0, 0), (0, 128 - 3 * SEQ_LEN), (0, 0)), constant_values=jnp.asarray(0.0, enc.dtype)
    )
    return sb, n_sb


def _unpack_enc_3g_sb(enc_sb: jax.Array, B: int) -> jax.Array:
    n_sb, _, W = enc_sb.shape
    return enc_sb[:, : 3 * SEQ_LEN, :].reshape(n_sb * 3, SEQ_LEN, W)[:B]


def _make_v73_scorer_params(
    W: int, *, is_priv: bool, seed: int, zero_init_v73: bool = False
) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)

    def _rn(shape: tuple[int, ...], scale: float = 0.08) -> jax.Array:
        return jnp.asarray(rng.normal(0.0, scale, shape).astype(np.float32))

    p: dict[str, jax.Array] = {
        "scorer.w_tile_prim": _rn((W, W)),
        "scorer.w_tile_edit": _rn((W, W)),
        "scorer.w_seat": _rn((W, W)),
        "scorer.w_glob": _rn((W, W)),
        "scorer.w_mid": _rn((W, W)),
        "scorer.b_mid": _rn((W,), 0.1),
        "scorer.b": _rn((W,), 0.1),
        "scorer.null_prim": _rn((W,), 0.1),
        "scorer.null_seat": _rn((W,), 0.1),
        "scorer.kind_emb": _rn((13, W), 0.1),
        "scorer.scal_emb": _rn((14, W), 0.1),
        "scorer.edit_cnt_emb": _rn((4, W), 0.1),
        "scorer.edit_red_emb": _rn((W,), 0.1),
        "scorer.w_out": _rn((W,), 0.1),
        "scorer.b_out": _rn((1,), 0.05),
    }
    if is_priv:
        p["scorer.w_q_rank4"] = _rn((4, W), 0.1)
        p["scorer.b_q_rank4"] = _rn((4,), 0.05)
    if zero_init_v73:
        p["scorer.w_hero_seat"] = jnp.zeros((W, W), dtype=jnp.float32)
        p["scorer.chi_geom_emb"] = jnp.zeros((3, W), dtype=jnp.float32)
        p["scorer.w_cand_feat"] = jnp.zeros((W, 16), dtype=jnp.float32)
    else:
        p["scorer.w_hero_seat"] = _rn((W, W))
        p["scorer.chi_geom_emb"] = _rn((3, W), 0.12)
        p["scorer.w_cand_feat"] = _rn((W, 16), 0.12)
    return p


def _chi_geom_one_hot_ref(r: jax.Array) -> jax.Array:
    """Self-contained pure-JAX Chi-L/M/R `[..., 3]` indicator matching Blueprint Section 1.4."""
    raw_kind = r[..., 1]
    kind = jnp.where(raw_kind < 0, 0, jnp.minimum(raw_kind, 12))
    pri = r[..., 3]
    pri_ok = (pri >= 0) & (pri < 34)
    rf0 = r[..., 7]
    rf1 = r[..., 8]
    ro0 = (rf0 >= 0) & (rf0 < 34)
    ro1 = (rf1 >= 0) & (rf1 < 34)
    is_chi = (kind == 4) & pri_ok & ro0 & ro1
    lo_r = jnp.minimum(rf0, rf1)
    hi_r = jnp.maximum(rf0, rf1)
    chi_l = is_chi & (lo_r == pri + 1) & (hi_r == pri + 2)
    chi_m = is_chi & (lo_r == pri - 1) & (hi_r == pri + 1)
    chi_r = is_chi & (lo_r == pri - 2) & (hi_r == pri - 1)
    return jnp.stack([chi_l, chi_m, chi_r], axis=-1).astype(jnp.float32)


def _ref_edit_scorer_all_k_v73(
    params: dict[str, jax.Array],
    cfg: V72ModelConfig,
    encoded: jax.Array,
    desc_bk: jax.Array,
    legal_counts: jax.Array,
    cand_feat: jax.Array,
    *,
    fp32_matmul: bool,
    emit_regret_head: bool = False,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    """Self-contained pure-JAX reference for Stage S4 v7.3 All-K EditScorer."""
    mat = _f32 if fp32_matmul else _bf16
    dkw: dict[str, Any] = (
        {"precision": lax.Precision.HIGHEST}
        if fp32_matmul
        else {"preferred_element_type": jnp.float32}
    )

    def _proj(x: jax.Array, w: jax.Array) -> jax.Array:
        return mat(lax.dot_general(mat(x), mat(w), (((x.ndim - 1,), (1,)), ((), ())), **dkw))

    tiles = encoded[:, 0:34, :]
    seats = encoded[:, 34:38, :]
    hero = encoded[:, 34, :]
    glob = encoded[:, 38, :]

    tp = _proj(tiles, params["scorer.w_tile_prim"])
    te = _proj(tiles, params["scorer.w_tile_edit"])
    sp = _proj(seats, params["scorer.w_seat"])
    gp = _proj(glob, params["scorer.w_glob"])
    hp = _proj(hero, params["scorer.w_hero_seat"])

    slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
    valid_bk = slot_k < jnp.clip(legal_counts.astype(jnp.int32), 0, 32)[:, None]
    r_bk = desc_bk.astype(jnp.int32)
    w_sh35, pri_s, pri_ok, src_s, src_ok, rem_s, is_first, _ = _decode_edit_desc(r_bk)
    w_chi3 = _chi_geom_one_hot_ref(r_bk)
    w_sh38 = jnp.concatenate([w_sh35, w_chi3], axis=-1)

    sh_tbl = jnp.concatenate(
        [
            mat(params["scorer.b"])[None, :],
            mat(params["scorer.null_prim"])[None, :],
            mat(params["scorer.null_seat"])[None, :],
            mat(params["scorer.kind_emb"]),
            mat(params["scorer.scal_emb"]),
            mat(params["scorer.edit_cnt_emb"]),
            mat(params["scorer.edit_red_emb"])[None, :],
            mat(params["scorer.chi_geom_emb"]),
        ],
        axis=0,
    )

    m_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    vf = valid_bk[..., None].astype(m_dtype)
    m_pri = jax.nn.one_hot(pri_s, 34, dtype=m_dtype) * (valid_bk & pri_ok)[..., None].astype(
        m_dtype
    )
    m_ed = jnp.sum(
        jax.nn.one_hot(rem_s[:, :, :2], 34, dtype=m_dtype)
        * (valid_bk[:, :, None] & is_first[:, :, :2])[..., None].astype(m_dtype),
        axis=2,
    )
    m_src = jax.nn.one_hot(src_s, 4, dtype=m_dtype) * (valid_bk & src_ok)[..., None].astype(m_dtype)
    state_74 = jnp.concatenate([tp, te, sp, gp[:, None, :], hp[:, None, :]], axis=1)
    m_all = jnp.concatenate([m_pri, m_ed, m_src, vf, vf], axis=-1)
    s_state = lax.dot_general(m_all, state_74, (((2,), (1,)), ((0,), (0,))), **dkw)
    s_shared = lax.dot_general(mat(w_sh38) * vf, sh_tbl, (((2,), (0,)), ((), ())), **dkw)
    cf_m = mat(
        lax.bitcast_convert_type(cand_feat, jnp.bfloat16)
        if cand_feat.dtype == jnp.uint16
        else cand_feat
    )
    s_cf = lax.dot_general(
        cf_m * vf, mat(params["scorer.w_cand_feat"]), (((2,), (1,)), ((), ())), **dkw
    )

    a_bk = s_state + s_shared + s_cf
    h1 = mat(jax.nn.silu(a_bk))
    mid_mm = _proj(h1, params["scorer.w_mid"])
    bm = _f32(params["scorer.b_mid"]) if fp32_matmul else _f32(_bf16(params["scorer.b_mid"]))
    v_bk = _f32(mid_mm) + bm + _f32(h1)
    h2 = mat(jax.nn.silu(v_bk))

    vf32 = valid_bk.astype(jnp.float32)
    use_q4 = bool(
        cfg.is_priv_qcritic and cfg.enable_dist_q_rank4 and ("scorer.w_q_rank4" in params)
    )
    if use_q4:
        q4_raw = lax.dot_general(
            h2, mat(params["scorer.w_q_rank4"]), (((2,), (1,)), ((), ())), **dkw
        )
        q4 = (q4_raw + _f32(params["scorer.b_q_rank4"])[None, None, :]) * vf32[..., None]
        u4_vec = jnp.array([1.0, 0.6, 0.0, -1.2], dtype=jnp.float32)
        logits = jnp.sum(jax.nn.softmax(q4, axis=-1) * u4_vec[None, None, :], axis=-1) * vf32
        regret = None
        if emit_regret_head:
            r_raw = lax.dot_general(
                h2, mat(params["scorer.w_out"])[None, :], (((2,), (1,)), ((), ())), **dkw
            )[..., 0]
            regret = (r_raw + _f32(params["scorer.b_out"])[0]) * vf32
        return logits, q4, regret
    raw = lax.dot_general(
        h2, mat(params["scorer.w_out"])[None, :], (((2,), (1,)), ((), ())), **dkw
    )[..., 0]
    raw_b = raw + _f32(params["scorer.b_out"])[0]
    cap = 0.0 if cfg.is_priv_qcritic else cfg.logit_softcap
    logits = ((cap * jnp.tanh(raw_b / cap)) if cap > 0.0 else raw_b) * vf32
    return logits, None, None


def _ref_edit_scorer_chosen_v73(
    params: dict[str, jax.Array],
    cfg: V72ModelConfig,
    encoded: jax.Array,
    chosen_desc: jax.Array,
    chosen_cf: jax.Array,
    *,
    fp32_matmul: bool,
    emit_regret_head: bool = False,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    """Self-contained pure-JAX reference for Stage S4 v7.3 Chosen-Action EditScorer."""
    B = encoded.shape[0]
    desc_bk = jnp.pad(
        chosen_desc[:, None, :], ((0, 0), (0, 31), (0, 0)), constant_values=np.int8(-1)
    )
    cf_bk = jnp.pad(chosen_cf[:, None, :], ((0, 0), (0, 31), (0, 0)))
    lc = jnp.ones((B,), dtype=jnp.int32)
    l_bk, q4_bk, r_bk = _ref_edit_scorer_all_k_v73(
        params,
        cfg,
        encoded,
        desc_bk,
        lc,
        cf_bk,
        fp32_matmul=fp32_matmul,
        emit_regret_head=emit_regret_head,
    )
    return (
        l_bk[:, 0],
        q4_bk[:, 0, :] if q4_bk is not None else None,
        r_bk[:, 0] if r_bk is not None else None,
    )


def _ref_stem_pack_3g_v73(
    params: dict[str, jax.Array],
    cfg: V72ModelConfig,
    tok_bf16: jax.Array,
    eg_proj_40: jax.Array | None,
    *,
    priv_bf16: jax.Array | None = None,
    ext_bf16: jax.Array | None = None,
    align_sb: int = 4,
) -> jax.Array:
    """Self-contained pure-JAX reference for Split-Stem `[128]+[16]` and `[128]+[16]+[16]`."""
    B = tok_bf16.shape[0]
    tok = (
        lax.bitcast_convert_type(tok_bf16, jnp.bfloat16)
        if tok_bf16.dtype == jnp.uint16
        else _bf16(tok_bf16)
    )
    stem_w = params["stem.w"]
    if priv_bf16 is not None:
        priv = (
            lax.bitcast_convert_type(priv_bf16, jnp.bfloat16)
            if priv_bf16.dtype == jnp.uint16
            else _bf16(priv_bf16)
        )
        k_pub = stem_w.shape[1] - priv.shape[2]
        sp_f32 = lax.dot_general(
            tok[:, :, :k_pub],
            _bf16(stem_w[:, :k_pub]),
            (((2,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        ) + lax.dot_general(
            priv,
            _bf16(stem_w[:, k_pub:]),
            (((2,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
    else:
        k_pub = stem_w.shape[1]
        sp_f32 = lax.dot_general(
            tok[:, :, :k_pub],
            _bf16(stem_w),
            (((2,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
    if ext_bf16 is not None and ("stem.w_ext" in params):
        ext = (
            lax.bitcast_convert_type(ext_bf16, jnp.bfloat16)
            if ext_bf16.dtype == jnp.uint16
            else _bf16(ext_bf16)
        )
        sp_f32 = sp_f32 + lax.dot_general(
            ext,
            _bf16(params["stem.w_ext"]),
            (((2,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
    pre_f = _f32(_bf16(sp_f32)) + _f32(_bf16(params["stem.pos_emb"]))[None, :, :]
    if eg_proj_40 is not None:
        pre_f = pre_f + _f32(_bf16(eg_proj_40[:B, :SEQ_LEN, :]))
    pre_bf = _bf16(pre_f)
    xf = _f32(pre_bf)
    rstd = lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + float(cfg.rms_eps))
    out = _bf16(xf * rstd * _f32(_bf16(params["stem.gamma"]))[None, None, :])
    sb, _ = _pack_enc_3g_sb(out, align_sb=align_sb)
    return sb


def _ref_event_gru(
    params: dict[str, jax.Array],
    events_u32: jax.Array,
    event_lens: jax.Array,
    *,
    fp32_matmul: bool,
) -> jax.Array:
    """Self-contained pure-JAX Event-GRU reference supporting any `T` (72, 96, 112)."""
    B, T = events_u32.shape
    lens = jnp.clip(event_lens.astype(jnp.int32), 0, T)
    packed = events_u32.astype(jnp.uint32)
    rel_seat = (packed & jnp.uint32(3)).astype(jnp.int32)
    raw_kind = ((packed >> jnp.uint32(2)) & jnp.uint32(15)).astype(jnp.int32)
    kind = jnp.where(raw_kind > 9, 0, raw_kind)
    tile37 = jnp.minimum(((packed >> jnp.uint32(6)) & jnp.uint32(63)).astype(jnp.int32), 37)
    post_rii = ((packed >> jnp.uint32(12)) & jnp.uint32(1)).astype(jnp.int32)
    turn_b = ((packed >> jnp.uint32(13)) & jnp.uint32(7)).astype(jnp.int32)
    meld_lo = ((packed >> jnp.uint32(16)) & jnp.uint32(63)).astype(jnp.int32)

    face = jnp.where(
        tile37 < 34,
        tile37,
        jnp.where(tile37 == 34, 4, jnp.where(tile37 == 35, 13, jnp.where(tile37 == 36, 22, -1))),
    )
    diff = face - meld_lo
    chi_ok = (kind == 3) & (face >= 0) & (face < 27) & (meld_lo < 27) & (diff >= 0) & (diff <= 2)
    chi_geom = jnp.where(chi_ok, diff + 1, 0)

    ev_valid = (kind != 0).astype(jnp.float32)
    oh66 = (
        jnp.concatenate(
            [
                jax.nn.one_hot(rel_seat, 4, dtype=jnp.float32),
                jax.nn.one_hot(kind, 10, dtype=jnp.float32),
                jax.nn.one_hot(tile37, 38, dtype=jnp.float32),
                jax.nn.one_hot(turn_b, 8, dtype=jnp.float32),
                jax.nn.one_hot(post_rii, 2, dtype=jnp.float32),
                jax.nn.one_hot(chi_geom, 4, dtype=jnp.float32),
            ],
            axis=-1,
        )
        * ev_valid[..., None]
    )
    mat = _f32 if fp32_matmul else _bf16
    dkw: dict[str, Any] = (
        {"precision": lax.Precision.HIGHEST}
        if fp32_matmul
        else {"preferred_element_type": jnp.float32}
    )
    x0 = lax.dot_general(
        mat(oh66), mat(params["event_gru.emb_table"]), (((2,), (0,)), ((), ())), **dkw
    )

    dw1_w = _f32(params["event_gru.dw1_w"])
    dw1_b = _f32(params["event_gru.dw1_b"])
    dw2_w = _f32(params["event_gru.dw2_w"])
    dw2_b = _f32(params["event_gru.dw2_b"])
    x0_pad = jnp.pad(x0, ((0, 0), (4, 0), (0, 0)))
    p1 = dw1_b[None, None, :]
    for k in range(5):
        p1 = p1 + x0_pad[:, k : k + T, :] * dw1_w[k][None, None, :]
    c1 = jax.nn.silu(p1)

    c1_pad = jnp.pad(c1, ((0, 0), (4, 0), (0, 0)))
    p2 = dw2_b[None, None, :]
    for k in range(5):
        p2 = p2 + c1_pad[:, k : k + T, :] * dw2_w[k][None, None, :]
    t_idx = jnp.arange(T, dtype=jnp.int32)[None, :]
    t_active = t_idx < lens[:, None]
    c2 = jnp.where(t_active[..., None], jax.nn.silu(p2), 0.0)

    wx = mat(params["event_gru.gru_wx"])
    wh = mat(params["event_gru.gru_wh"])
    bx = _f32(params["event_gru.gru_bx"])
    bh = _f32(params["event_gru.gru_bh"])
    xg = lax.dot_general(mat(c2), wx, (((2,), (0,)), ((), ())), **dkw)

    bx_r, bx_z, bx_n = bx[0:128], bx[128:256], bx[256:384]
    bh_r, bh_z, bh_n = bh[0:128], bh[128:256], bh[256:384]

    def _step(h_prev: jax.Array, xs: tuple[jax.Array, jax.Array]):
        xg_t, act_t = xs
        u_t = lax.dot_general(mat(h_prev), wh, (((1,), (0,)), ((), ())), **dkw)
        r = jax.nn.sigmoid((xg_t[:, 0:128] + bx_r + bh_r) + u_t[:, 0:128])
        z = jax.nn.sigmoid((xg_t[:, 128:256] + bx_z + bh_z) + u_t[:, 128:256])
        n = jnp.tanh((xg_t[:, 256:384] + bx_n) + r * (u_t[:, 256:384] + bh_n))
        h_new = jnp.where(act_t[:, None], n + z * (h_prev - n), 0.0)
        return h_new, mat(h_new)

    _, h_tb = lax.scan(
        _step,
        jnp.zeros((B, 128), dtype=jnp.float32),
        (jnp.swapaxes(xg, 0, 1), jnp.swapaxes(t_active, 0, 1)),
    )
    h_bt = jnp.swapaxes(h_tb, 0, 1)

    sc_valid = t_active & (kind != 0)
    k_tiles = jnp.arange(34, dtype=jnp.int32)[None, :, None]
    k_seats = jnp.arange(4, dtype=jnp.int32)[None, :, None]
    a_tiles = sc_valid[:, None, :] & (face[:, None, :] == k_tiles)
    a_seats = (sc_valid & (kind <= 8))[:, None, :] & (rel_seat[:, None, :] == k_seats)
    a_glob = sc_valid[:, None, :]
    A = jnp.concatenate([a_tiles, a_seats, a_glob], axis=1)
    A_f = A.astype(jnp.float32)
    cnt = jnp.sum(A_f, axis=-1, keepdims=True)
    m_mean = A_f / jnp.maximum(cnt, 1.0)
    t_pos = jnp.arange(T, dtype=jnp.int32)[None, None, :]
    t_last = jnp.max(jnp.where(A, t_pos, -1), axis=-1, keepdims=True)
    m_last = (A & (t_pos == t_last)).astype(jnp.float32)

    m_both = mat(jnp.concatenate([m_mean, m_last], axis=1))  # [B, 78, T]
    tok_both = mat(lax.dot_general(m_both, h_bt, (((2,), (1,)), ((0,), (0,))), **dkw))
    eg_256 = jnp.concatenate([tok_both[:, :39, :], tok_both[:, 39:, :]], axis=-1)
    return mat(
        lax.dot_general(
            eg_256, mat(params["event_gru.w_out_proj"]), (((2,), (1,)), ((), ())), **dkw
        )
    )


def _make_v73_edit_batch(
    rng: np.random.Generator, B: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Generate descriptors covering Chi-L/M/R, synthetic src==0, Pon, Ankan, Pass, lc=0/1/32."""
    lcs = rng.integers(1, 18, size=B, dtype=np.int32)
    lcs[0] = 12
    if B > 1:
        lcs[1] = 0
    if B > 2:
        lcs[2] = 1
    if B > 3:
        lcs[3] = 32
    desc_bk = np.full((B, 32, 16), -1, dtype=np.int8)
    for b in range(B):
        for k in range(int(lcs[b])):
            row = np.full((16,), -1, dtype=np.int8)
            row[0] = np.int8(k)
            row[1] = np.int8(rng.integers(0, 13))
            row[2] = np.int8(rng.integers(-1, 4))
            row[3] = np.int8(rng.integers(-1, 34))
            row[4:7] = rng.integers(0, 2, size=3, dtype=np.int8)
            n_rem = int(rng.integers(0, 5))
            for r in range(n_rem):
                row[7 + r] = np.int8(rng.integers(0, 34)) if r < 2 else row[7]
                row[11 + r] = np.int8(rng.integers(0, 2))
            row[15] = np.int8(rng.integers(0, 2))
            desc_bk[b, k] = row

    edge_rows = [
        # Chi-L (pri=2, rf0=3, rf1=4)
        [0, 4, 3, 2, 0, 0, 0, 3, 4, -1, -1, 0, 0, 0, 0, 0],
        # Chi-L reversed (pri=2, rf0=4, rf1=3)
        [1, 4, 3, 2, 0, 0, 0, 4, 3, -1, -1, 0, 1, 0, 0, 0],
        # Chi-M (pri=5, rf0=4, rf1=6) + synthetic src==0 collision stress!
        [2, 4, 0, 5, 1, 0, 1, 4, 6, -1, -1, 1, 0, 0, 0, 1],
        # Chi-R (pri=8, rf0=6, rf1=7)
        [3, 4, 3, 8, 0, 1, 0, 6, 7, -1, -1, 0, 0, 0, 0, 0],
        # Non-Chi kind=5 with Chi-like rf0/rf1 (must NOT activate chi_geom!)
        [4, 5, 2, 5, 0, 0, 0, 4, 6, -1, -1, 0, 0, 0, 0, 0],
        # Pon with synthetic src==0 (tests d_seat[0] + d_hero exact sum!)
        [5, 5, 0, 13, 1, 0, 1, 13, 13, -1, -1, 0, 1, 0, 0, 1],
        # Ankan (4 identical removals)
        [6, 7, -1, 22, 0, 1, 0, 22, 22, 22, 22, 0, 0, 0, 1, 0],
        # Pass (null pri, null src)
        [7, 0, -1, -1, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0],
    ]
    for k, rv in enumerate(edge_rows):
        desc_bk[0, k] = np.asarray(rv, dtype=np.int8)
        if B > 3:
            desc_bk[3, k] = np.asarray(rv, dtype=np.int8)

    cand_feat = rng.normal(0.0, 0.7, (B, 32, 16)).astype(np.float32)
    return jnp.asarray(desc_bk), jnp.asarray(lcs), jnp.asarray(cand_feat)


def test_b1_edit_scorer_v73_all4_kernels_parity_and_zero_init() -> None:
    """Verify Fwd+Bwd parity under `interpret=True` (`detect_races=True`) for all 4 B1 kernels."""
    W, B = 128, 12
    rng = np.random.default_rng(7301)
    desc_bk, lcs, cf_f32 = _make_v73_edit_batch(rng, B)
    cf_bf16 = _bf16(cf_f32)
    cf_u16 = lax.bitcast_convert_type(cf_bf16, jnp.uint16)
    enc_f32 = jnp.asarray(rng.normal(0.0, 0.5, (B, SEQ_LEN, W)).astype(np.float32))
    enc_bf16 = _bf16(enc_f32)
    enc_sb_f32, _ = _pack_enc_3g_sb(enc_f32, align_sb=2)
    enc_sb_bf16, _ = _pack_enc_3g_sb(enc_bf16, align_sb=2)

    ch_idx = jnp.minimum(jnp.arange(B, dtype=jnp.int32) % 8, jnp.maximum(lcs - 1, 0))
    ch_desc = desc_bk[jnp.arange(B), ch_idx]
    ch_cf_f32 = cf_f32[jnp.arange(B), ch_idx]
    ch_cf_u16 = cf_u16[jnp.arange(B), ch_idx]

    w_l_bk = jnp.asarray(rng.normal(0.0, 1.0, (B, 32)).astype(np.float32))
    w_q4_bk = jnp.asarray(rng.normal(0.0, 1.0, (B, 32, 4)).astype(np.float32))
    w_r_bk = jnp.asarray(rng.normal(0.0, 1.0, (B, 32)).astype(np.float32))
    w_l_ch = w_l_bk[:, 0]
    w_q4_ch = w_q4_bk[:, 0, :]
    w_r_ch = w_r_bk[:, 0]

    def _loss_bk(l: jax.Array, q4: jax.Array | None, r: jax.Array | None) -> jax.Array:
        tot = jnp.sum(_f32(l) * w_l_bk)
        if q4 is not None:
            tot = tot + jnp.sum(_f32(q4) * w_q4_bk)
        if r is not None:
            tot = tot + jnp.sum(_f32(r) * w_r_bk)
        return tot

    def _loss_ch(l: jax.Array, q4: jax.Array | None, r: jax.Array | None) -> jax.Array:
        tot = jnp.sum(_f32(l) * w_l_ch)
        if q4 is not None:
            tot = tot + jnp.sum(_f32(q4) * w_q4_ch)
        if r is not None:
            tot = tot + jnp.sum(_f32(r) * w_r_ch)
        return tot

    def _run_b1_case(is_priv: bool, emit_reg: bool) -> None:
        cfg = _make_tiny_cfg(W, is_priv=is_priv)
        sc_p = _make_v73_scorer_params(W, is_priv=is_priv, seed=7310 + int(is_priv))
        active_keys = [
            k for k in sc_p if is_priv or (k not in ("scorer.w_q_rank4", "scorer.b_q_rank4"))
        ]

        # 1. FP32 exact parity (all_k_sb & all_k_7g)
        ref_ak_32 = _ref_edit_scorer_all_k_v73(
            sc_p, cfg, enc_f32, desc_bk, lcs, cf_f32, fp32_matmul=True, emit_regret_head=emit_reg
        )
        g_ref_ak_32 = jax.grad(
            lambda p, e: _loss_bk(
                *_ref_edit_scorer_all_k_v73(
                    p, cfg, e, desc_bk, lcs, cf_f32, fp32_matmul=True, emit_regret_head=emit_reg
                )
            ),
            argnums=(0, 1),
        )(sc_p, enc_f32)

        for mode, use_sb in (("all_k_sb", True), ("all_k_7g", False)):
            if use_sb:
                out_32 = edit_scorer_all_k_vmem(
                    sc_p,
                    cfg,
                    desc_bk=desc_bk,
                    cand_feat_bf16=cf_f32,
                    legal_counts=lcs,
                    return_dense_bk=True,
                    emit_regret_head=emit_reg,
                    fp32_matmul=True,
                    interpret=True,
                    enc_sb=enc_sb_f32,
                    orig_B=B,
                )
                g_32 = jax.grad(
                    lambda p, es: _loss_bk(
                        *edit_scorer_all_k_vmem(
                            p,
                            cfg,
                            desc_bk=desc_bk,
                            cand_feat_bf16=cf_f32,
                            legal_counts=lcs,
                            return_dense_bk=True,
                            emit_regret_head=emit_reg,
                            fp32_matmul=True,
                            interpret=True,
                            enc_sb=es,
                            orig_B=B,
                        )
                    ),
                    argnums=(0, 1),
                )(sc_p, enc_sb_f32)
                d_enc_32 = _unpack_enc_3g_sb(g_32[1], B)
            else:
                out_32 = edit_scorer_all_k_vmem(
                    sc_p,
                    cfg,
                    enc_f32,
                    desc_bk=desc_bk,
                    cand_feat_bf16=cf_f32,
                    legal_counts=lcs,
                    return_dense_bk=True,
                    emit_regret_head=emit_reg,
                    fp32_matmul=True,
                    interpret=True,
                )
                g_32 = jax.grad(
                    lambda p, e: _loss_bk(
                        *edit_scorer_all_k_vmem(
                            p,
                            cfg,
                            e,
                            desc_bk=desc_bk,
                            cand_feat_bf16=cf_f32,
                            legal_counts=lcs,
                            return_dense_bk=True,
                            emit_regret_head=emit_reg,
                            fp32_matmul=True,
                            interpret=True,
                        )
                    ),
                    argnums=(0, 1),
                )(sc_p, enc_f32)
                d_enc_32 = g_32[1]

            f_abs = max(_max_abs(a, b) for a, b in zip(ref_ak_32, out_32) if a is not None)
            gp_rel = max(_rel(g_ref_ak_32[0][k], g_32[0][k]) for k in active_keys)
            ge_rel = _rel(g_ref_ak_32[1], d_enc_32)
            assert f_abs < 1e-4, f"{mode} FP32 fwd max_abs={f_abs}"
            assert gp_rel < 1e-4 and ge_rel < 1e-4, f"{mode} FP32 bwd gp={gp_rel} ge={ge_rel}"
            # Verify all 3 new v7.3 params receive non-zero gradients
            for nk in ("scorer.w_hero_seat", "scorer.chi_geom_emb", "scorer.w_cand_feat"):
                assert float(jnp.linalg.norm(g_32[0][nk])) > 1e-5, f"{mode} zero grad on {nk}"

        # 2. BF16 parity (all_k_sb & all_k_7g, passing uint16 cand_feat!)
        ref_ak_bf = _ref_edit_scorer_all_k_v73(
            sc_p, cfg, enc_bf16, desc_bk, lcs, cf_u16, fp32_matmul=False, emit_regret_head=emit_reg
        )
        g_ref_ak_bf = jax.grad(
            lambda p, e: _loss_bk(
                *_ref_edit_scorer_all_k_v73(
                    p, cfg, e, desc_bk, lcs, cf_u16, fp32_matmul=False, emit_regret_head=emit_reg
                )
            ),
            argnums=(0, 1),
        )(sc_p, enc_bf16)

        for mode, use_sb in (("all_k_sb", True), ("all_k_7g", False)):
            if use_sb:
                out_bf = edit_scorer_all_k_vmem(
                    sc_p,
                    cfg,
                    desc_bk=desc_bk,
                    cand_feat_bf16=cf_u16,
                    legal_counts=lcs,
                    return_dense_bk=True,
                    emit_regret_head=emit_reg,
                    interpret=True,
                    enc_sb=enc_sb_bf16,
                    orig_B=B,
                )
                g_bf = jax.grad(
                    lambda p, es: _loss_bk(
                        *edit_scorer_all_k_vmem(
                            p,
                            cfg,
                            desc_bk=desc_bk,
                            cand_feat_bf16=cf_u16,
                            legal_counts=lcs,
                            return_dense_bk=True,
                            emit_regret_head=emit_reg,
                            interpret=True,
                            enc_sb=es,
                            orig_B=B,
                        )
                    ),
                    argnums=(0, 1),
                )(sc_p, enc_sb_bf16)
                d_enc_bf = _unpack_enc_3g_sb(g_bf[1], B)
            else:
                out_bf = edit_scorer_all_k_vmem(
                    sc_p,
                    cfg,
                    enc_bf16,
                    desc_bk=desc_bk,
                    cand_feat_bf16=cf_u16,
                    legal_counts=lcs,
                    return_dense_bk=True,
                    emit_regret_head=emit_reg,
                    interpret=True,
                )
                g_bf = jax.grad(
                    lambda p, e: _loss_bk(
                        *edit_scorer_all_k_vmem(
                            p,
                            cfg,
                            e,
                            desc_bk=desc_bk,
                            cand_feat_bf16=cf_u16,
                            legal_counts=lcs,
                            return_dense_bk=True,
                            emit_regret_head=emit_reg,
                            interpret=True,
                        )
                    ),
                    argnums=(0, 1),
                )(sc_p, enc_bf16)
                d_enc_bf = g_bf[1]

            f_rel = max(_rel(a, b) for a, b in zip(ref_ak_bf, out_bf) if a is not None)
            gp_rel = max(_rel(g_ref_ak_bf[0][k], g_bf[0][k]) for k in active_keys)
            ge_rel = _rel(g_ref_ak_bf[1], d_enc_bf)
            assert f_rel < 1.5e-2 and gp_rel < 1.5e-2 and ge_rel < 1.5e-2, (
                f"{mode} BF16 priv={is_priv} f_rel={f_rel} gp={gp_rel} ge={ge_rel}"
            )

        # 3. Chosen-Action FP32 & BF16 parity (chosen_sb & chosen_7g)
        ref_ch_32 = _ref_edit_scorer_chosen_v73(
            sc_p, cfg, enc_f32, ch_desc, ch_cf_f32, fp32_matmul=True, emit_regret_head=emit_reg
        )
        g_ref_ch_32 = jax.grad(
            lambda p, e: _loss_ch(
                *_ref_edit_scorer_chosen_v73(
                    p, cfg, e, ch_desc, ch_cf_f32, fp32_matmul=True, emit_regret_head=emit_reg
                )
            ),
            argnums=(0, 1),
        )(sc_p, enc_f32)
        ref_ch_bf = _ref_edit_scorer_chosen_v73(
            sc_p, cfg, enc_bf16, ch_desc, ch_cf_u16, fp32_matmul=False, emit_regret_head=emit_reg
        )
        g_ref_ch_bf = jax.grad(
            lambda p, e: _loss_ch(
                *_ref_edit_scorer_chosen_v73(
                    p, cfg, e, ch_desc, ch_cf_u16, fp32_matmul=False, emit_regret_head=emit_reg
                )
            ),
            argnums=(0, 1),
        )(sc_p, enc_bf16)

        for mode, use_sb in (("chosen_sb", True), ("chosen_7g", False)):
            if use_sb:
                out_c32 = edit_scorer_chosen_vmem(
                    sc_p,
                    cfg,
                    chosen_desc_i8=ch_desc,
                    chosen_cand_feat_bf16=ch_cf_f32,
                    emit_regret_head=emit_reg,
                    fp32_matmul=True,
                    interpret=True,
                    enc_sb=enc_sb_f32,
                    orig_B=B,
                )
                g_c32 = jax.grad(
                    lambda p, es: _loss_ch(
                        *edit_scorer_chosen_vmem(
                            p,
                            cfg,
                            chosen_desc_i8=ch_desc,
                            chosen_cand_feat_bf16=ch_cf_f32,
                            emit_regret_head=emit_reg,
                            fp32_matmul=True,
                            interpret=True,
                            enc_sb=es,
                            orig_B=B,
                        )
                    ),
                    argnums=(0, 1),
                )(sc_p, enc_sb_f32)
                d_enc_c32 = _unpack_enc_3g_sb(g_c32[1], B)

                out_cbf = edit_scorer_chosen_vmem(
                    sc_p,
                    cfg,
                    chosen_desc_i8=ch_desc,
                    chosen_cand_feat_bf16=ch_cf_u16,
                    emit_regret_head=emit_reg,
                    interpret=True,
                    enc_sb=enc_sb_bf16,
                    orig_B=B,
                )
                g_cbf = jax.grad(
                    lambda p, es: _loss_ch(
                        *edit_scorer_chosen_vmem(
                            p,
                            cfg,
                            chosen_desc_i8=ch_desc,
                            chosen_cand_feat_bf16=ch_cf_u16,
                            emit_regret_head=emit_reg,
                            interpret=True,
                            enc_sb=es,
                            orig_B=B,
                        )
                    ),
                    argnums=(0, 1),
                )(sc_p, enc_sb_bf16)
                d_enc_cbf = _unpack_enc_3g_sb(g_cbf[1], B)
            else:
                out_c32 = edit_scorer_chosen_vmem(
                    sc_p,
                    cfg,
                    enc_f32,
                    ch_desc,
                    chosen_cand_feat_bf16=ch_cf_f32,
                    emit_regret_head=emit_reg,
                    fp32_matmul=True,
                    interpret=True,
                )
                g_c32 = jax.grad(
                    lambda p, e: _loss_ch(
                        *edit_scorer_chosen_vmem(
                            p,
                            cfg,
                            e,
                            ch_desc,
                            chosen_cand_feat_bf16=ch_cf_f32,
                            emit_regret_head=emit_reg,
                            fp32_matmul=True,
                            interpret=True,
                        )
                    ),
                    argnums=(0, 1),
                )(sc_p, enc_f32)
                d_enc_c32 = g_c32[1]

                out_cbf = edit_scorer_chosen_vmem(
                    sc_p,
                    cfg,
                    enc_bf16,
                    ch_desc,
                    chosen_cand_feat_bf16=ch_cf_u16,
                    emit_regret_head=emit_reg,
                    interpret=True,
                )
                g_cbf = jax.grad(
                    lambda p, e: _loss_ch(
                        *edit_scorer_chosen_vmem(
                            p,
                            cfg,
                            e,
                            ch_desc,
                            chosen_cand_feat_bf16=ch_cf_u16,
                            emit_regret_head=emit_reg,
                            interpret=True,
                        )
                    ),
                    argnums=(0, 1),
                )(sc_p, enc_bf16)
                d_enc_cbf = g_cbf[1]

            assert (
                max(_max_abs(a, b) for a, b in zip(ref_ch_32, out_c32) if a is not None) < 1e-4
            ), f"{mode} FP32 fwd mismatch"
            assert max(_rel(g_ref_ch_32[0][k], g_c32[0][k]) for k in active_keys) < 1e-4, (
                f"{mode} FP32 param grad mismatch"
            )
            assert _rel(g_ref_ch_32[1], d_enc_c32) < 1e-4, f"{mode} FP32 d_enc mismatch"
            assert max(_rel(a, b) for a, b in zip(ref_ch_bf, out_cbf) if a is not None) < 1.5e-2, (
                f"{mode} BF16 fwd mismatch"
            )
            assert max(_rel(g_ref_ch_bf[0][k], g_cbf[0][k]) for k in active_keys) < 1.5e-2, (
                f"{mode} BF16 param grad mismatch"
            )
            assert _rel(g_ref_ch_bf[1], d_enc_cbf) < 1.5e-2, f"{mode} BF16 d_enc mismatch"

        # 4. Gen-0 Zero-Init Exactness: wild cand_feat (std=20) with zero-init v7.3 == wire_v6 bit-exact!
        p_v7_z = _make_v73_scorer_params(
            W, is_priv=is_priv, seed=7330 + int(is_priv), zero_init_v73=True
        )
        p_v6 = {
            k: v
            for k, v in p_v7_z.items()
            if k not in ("scorer.w_hero_seat", "scorer.chi_geom_emb", "scorer.w_cand_feat")
        }
        wild_cf = _bf16(jnp.asarray(rng.normal(0.0, 20.0, (B, 32, 16)).astype(np.float32)))
        wild_ch_cf = wild_cf[jnp.arange(B), ch_idx]

        v6_ak_sb = edit_scorer_all_k_vmem(
            p_v6,
            cfg,
            desc_bk=desc_bk,
            legal_counts=lcs,
            return_dense_bk=True,
            emit_regret_head=emit_reg,
            interpret=True,
            enc_sb=enc_sb_bf16,
            orig_B=B,
        )
        v7_ak_sb = edit_scorer_all_k_vmem(
            p_v7_z,
            cfg,
            desc_bk=desc_bk,
            cand_feat_bf16=wild_cf,
            legal_counts=lcs,
            return_dense_bk=True,
            emit_regret_head=emit_reg,
            interpret=True,
            enc_sb=enc_sb_bf16,
            orig_B=B,
        )
        assert max(_max_abs(a, b) for a, b in zip(v6_ak_sb, v7_ak_sb) if a is not None) == 0.0

        v6_ak_7g = edit_scorer_all_k_vmem(
            p_v6,
            cfg,
            enc_bf16,
            desc_bk=desc_bk,
            legal_counts=lcs,
            return_dense_bk=True,
            emit_regret_head=emit_reg,
            interpret=True,
        )
        v7_ak_7g = edit_scorer_all_k_vmem(
            p_v7_z,
            cfg,
            enc_bf16,
            desc_bk=desc_bk,
            cand_feat_bf16=wild_cf,
            legal_counts=lcs,
            return_dense_bk=True,
            emit_regret_head=emit_reg,
            interpret=True,
        )
        assert max(_max_abs(a, b) for a, b in zip(v6_ak_7g, v7_ak_7g) if a is not None) == 0.0

        v6_ch_sb = edit_scorer_chosen_vmem(
            p_v6,
            cfg,
            chosen_desc_i8=ch_desc,
            emit_regret_head=emit_reg,
            interpret=True,
            enc_sb=enc_sb_bf16,
            orig_B=B,
        )
        v7_ch_sb = edit_scorer_chosen_vmem(
            p_v7_z,
            cfg,
            chosen_desc_i8=ch_desc,
            chosen_cand_feat_bf16=wild_ch_cf,
            emit_regret_head=emit_reg,
            interpret=True,
            enc_sb=enc_sb_bf16,
            orig_B=B,
        )
        assert max(_max_abs(a, b) for a, b in zip(v6_ch_sb, v7_ch_sb) if a is not None) == 0.0

        v6_ch_7g = edit_scorer_chosen_vmem(
            p_v6, cfg, enc_bf16, ch_desc, emit_regret_head=emit_reg, interpret=True
        )
        v7_ch_7g = edit_scorer_chosen_vmem(
            p_v7_z,
            cfg,
            enc_bf16,
            ch_desc,
            chosen_cand_feat_bf16=wild_ch_cf,
            emit_regret_head=emit_reg,
            interpret=True,
        )
        assert max(_max_abs(a, b) for a, b in zip(v6_ch_7g, v7_ch_7g) if a is not None) == 0.0

    for is_priv, emit_reg in ((False, False), (True, True)):
        _run_b1_case(is_priv, emit_reg)

    print("[PASS] B1 EditScorer all 4 kernels (FP32/BF16 Fwd+Bwd parity + 0.0 zero-init delta)")


def test_b2_split_stem_v73_actor_and_privq_parity_and_zero_init() -> None:
    """Verify Split-Stem Actor (`128+16`) & PrivQ (`128+16+16`) Fwd+Bwd parity & 0.0 zero-init delta."""
    W, B = 128, 14  # Non-multiple of 3 & 12 -> exercises partial SB + tail tiles!
    rng = np.random.default_rng(7340)
    tok_bf = _bf16(jnp.asarray(rng.normal(0.0, 0.5, (B, SEQ_LEN, 128)).astype(np.float32)))
    priv_bf = _bf16(jnp.asarray(rng.normal(0.0, 0.5, (B, SEQ_LEN, 16)).astype(np.float32)))
    ext_bf = _bf16(jnp.asarray(rng.normal(0.0, 0.5, (B, SEQ_LEN, 16)).astype(np.float32)))
    tok_u16 = lax.bitcast_convert_type(tok_bf, jnp.uint16)
    priv_u16 = lax.bitcast_convert_type(priv_bf, jnp.uint16)
    ext_u16 = lax.bitcast_convert_type(ext_bf, jnp.uint16)
    eg_40 = _bf16(jnp.asarray(rng.normal(0.0, 0.4, (24, 40, W)).astype(np.float32)))

    def _run_b2_case(is_priv: bool) -> None:
        cfg = _make_tiny_cfg(W, is_priv=is_priv)
        k_in = 144 if is_priv else 128
        params: dict[str, jax.Array] = {
            "stem.w": jnp.asarray(rng.normal(0.0, 0.08, (W, k_in)).astype(np.float32)),
            "stem.w_ext": jnp.asarray(rng.normal(0.0, 0.08, (W, 16)).astype(np.float32)),
            "stem.pos_emb": jnp.asarray(rng.normal(0.0, 0.1, (SEQ_LEN, W)).astype(np.float32)),
            "stem.gamma": jnp.asarray(rng.normal(1.0, 0.1, (W,)).astype(np.float32)),
        }
        pr_arg = priv_u16 if is_priv else None
        out_v, n_sb, orig_B = stem_pack_3g_vmem(
            params,
            cfg,
            tok_u16,
            eg_40,
            tokens_priv_extra_bf16=pr_arg,
            tokens_ext_bf16=ext_u16,
            align_sb=4,
            interpret=True,
        )
        assert orig_B == B and out_v.shape == (n_sb, 128, W)
        out_r = _ref_stem_pack_3g_v73(
            params, cfg, tok_u16, eg_40, priv_bf16=pr_arg, ext_bf16=ext_u16, align_sb=4
        )
        assert _max_abs(out_v, out_r) == 0.0, (
            f"Split-Stem priv={is_priv} fwd max_abs={_max_abs(out_v, out_r)}"
        )

        dy = _bf16(jnp.asarray(rng.normal(0.0, 0.5, out_v.shape).astype(np.float32)))
        g_v = jax.grad(
            lambda p, e: jnp.sum(
                _f32(
                    stem_pack_3g_vmem(
                        p,
                        cfg,
                        tok_u16,
                        e,
                        tokens_priv_extra_bf16=pr_arg,
                        tokens_ext_bf16=ext_u16,
                        align_sb=4,
                        interpret=True,
                    )[0]
                )
                * _f32(dy)
            ),
            argnums=(0, 1),
        )(params, eg_40)
        g_r = jax.grad(
            lambda p, e: jnp.sum(
                _f32(
                    _ref_stem_pack_3g_v73(
                        p, cfg, tok_u16, e, priv_bf16=pr_arg, ext_bf16=ext_u16, align_sb=4
                    )
                )
                * _f32(dy)
            ),
            argnums=(0, 1),
        )(params, eg_40)

        for k in ("stem.w", "stem.w_ext", "stem.pos_emb", "stem.gamma"):
            rel = _rel(g_r[0][k], g_v[0][k])
            assert rel < 1.5e-2, f"Split-Stem priv={is_priv} grad {k} rel={rel}"
            assert float(jnp.linalg.norm(g_v[0][k])) > 1e-5
        assert _rel(g_r[1][:B, :SEQ_LEN, :], g_v[1][:B, :SEQ_LEN, :]) < 1.5e-2
        assert _max_abs(g_v[1][:, 39, :], jnp.zeros_like(g_v[1][:, 39, :])) == 0.0

        # Gen-0 Zero-Init Exactness: stem.w_ext == 0 with wild ext tokens (std=20) -> 0.0 delta vs wire_v6!
        wild_ext = _bf16(jnp.asarray(rng.normal(0.0, 20.0, (B, SEQ_LEN, 16)).astype(np.float32)))
        p_z = dict(params)
        p_z["stem.w_ext"] = jnp.zeros((W, 16), dtype=jnp.float32)
        out_v6, _, _ = stem_pack_3g_vmem(
            params, cfg, tok_u16, eg_40, tokens_priv_extra_bf16=pr_arg, align_sb=4, interpret=True
        )
        out_v7_z, _, _ = stem_pack_3g_vmem(
            p_z,
            cfg,
            tok_u16,
            eg_40,
            tokens_priv_extra_bf16=pr_arg,
            tokens_ext_bf16=wild_ext,
            align_sb=4,
            interpret=True,
        )
        assert _max_abs(out_v6, out_v7_z) == 0.0, (
            f"Split-Stem priv={is_priv} zero-init delta={_max_abs(out_v6, out_v7_z)}"
        )

    for is_priv in (False, True):
        _run_b2_case(is_priv)

    print("[PASS] B2 Split-Stem Actor (128+16) & PrivQ (128+16+16) Fwd+Bwd parity + 0.0 zero-init")


def _make_event_gru_params(W: int, seed: int) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)

    def _rn(shape: tuple[int, ...], scale: float = 0.08) -> jax.Array:
        return jnp.asarray(rng.normal(0.0, scale, shape).astype(np.float32))

    return {
        "event_gru.emb_table": _rn((66, 128)),
        "event_gru.dw1_w": _rn((5, 128), 0.12),
        "event_gru.dw1_b": _rn((128,), 0.05),
        "event_gru.dw2_w": _rn((5, 128), 0.12),
        "event_gru.dw2_b": _rn((128,), 0.05),
        "event_gru.gru_wx": _rn((128, 384)),
        "event_gru.gru_wh": _rn((128, 384)),
        "event_gru.gru_bx": _rn((384,), 0.05),
        "event_gru.gru_bh": _rn((384,), 0.05),
        "event_gru.w_out_proj": _rn((W, 256)),
    }


def _make_packed_events(
    rng: np.random.Generator, B: int, T: int, lens_arr: np.ndarray
) -> jax.Array:
    ev = np.zeros((B, T), dtype=np.uint32)
    for b in range(B):
        n = int(lens_arr[b])
        for t in range(n):
            seat = int(rng.integers(0, 4))
            kind = int(rng.integers(1, 10))  # 1..9 incl. Chi=3 and DoraReveal=9
            tile37 = int(rng.integers(0, 37))
            post_rii = int(rng.integers(0, 2))
            turn_b = int(rng.integers(0, 8))
            meld_lo = int(rng.integers(0, 25)) if kind == 3 else 0
            ev[b, t] = np.uint32(
                seat
                | (kind << 2)
                | (tile37 << 6)
                | (post_rii << 12)
                | (turn_b << 13)
                | (meld_lo << 16)
            )
    return jnp.asarray(ev)


def test_b3_event_gru_t96_parity_and_zero_pad_invariance() -> None:
    """Verify Event-GRU T=72 & T=96 (384-row scatter + 2-half sub-tiling) parity & 0.0 pad invariance."""
    W, B = 128, 12
    rng = np.random.default_rng(7360)
    eg_p = _make_event_gru_params(W, seed=7361)

    # Include edge lengths {0, 1, 72, 85, 96} to test empty, boundary, and T>72 trajectories!
    lens_96 = np.array([0, 1, 15, 47, 48, 49, 72, 73, 85, 95, 96, 60], dtype=np.int32)
    ev_96 = _make_packed_events(rng, B, 96, lens_96)
    lens_96_j = jnp.asarray(lens_96)
    w_out = jnp.asarray(rng.normal(0.0, 0.5, (B, SEQ_LEN, W)).astype(np.float32))

    # 1. Exact FP32 Fwd + Bwd parity at T=96 under interpret=True (detect_races=True)
    def _eg_loss(
        fn: Any, p: dict[str, jax.Array], ev: jax.Array, ln: jax.Array, fp32: bool
    ) -> tuple[jax.Array, jax.Array]:
        y = fn(p, ev, ln, fp32)
        return jnp.sum(_f32(y) * w_out), y

    (_, ref_32), g_ref_32 = jax.value_and_grad(
        lambda p: _eg_loss(
            lambda pp, e, l, f: _ref_event_gru(pp, e, l, fp32_matmul=f), p, ev_96, lens_96_j, True
        ),
        has_aux=True,
    )(eg_p)
    (_, vmem_32), g_vmem_32 = jax.value_and_grad(
        lambda p: _eg_loss(
            lambda pp, e, l, f: event_gru_fused_vmem(pp, e, l, fp32_matmul=f, interpret=True),
            p,
            ev_96,
            lens_96_j,
            True,
        ),
        has_aux=True,
    )(eg_p)
    assert _max_abs(ref_32, vmem_32) < 1e-4, (
        f"Event-GRU T=96 FP32 fwd max_abs={_max_abs(ref_32, vmem_32)}"
    )
    for k in eg_p:
        rel = _rel(g_ref_32[k], g_vmem_32[k])
        assert rel < 1e-4, f"Event-GRU T=96 FP32 grad {k} rel={rel}"
        assert float(jnp.linalg.norm(g_vmem_32[k])) > 1e-5

    # 2. Production BF16 Fwd + Bwd parity at T=96
    (_, ref_bf), g_ref_bf = jax.value_and_grad(
        lambda p: _eg_loss(
            lambda pp, e, l, f: _ref_event_gru(pp, e, l, fp32_matmul=f), p, ev_96, lens_96_j, False
        ),
        has_aux=True,
    )(eg_p)
    (_, vmem_bf), g_vmem_bf = jax.value_and_grad(
        lambda p: _eg_loss(
            lambda pp, e, l, f: event_gru_fused_vmem(pp, e, l, fp32_matmul=f, interpret=True),
            p,
            ev_96,
            lens_96_j,
            False,
        ),
        has_aux=True,
    )(eg_p)
    assert _rel(ref_bf, vmem_bf) < 1.5e-2, f"Event-GRU T=96 BF16 fwd rel={_rel(ref_bf, vmem_bf)}"
    for k in eg_p:
        rel = _rel(g_ref_bf[k], g_vmem_bf[k])
        assert rel < 1.5e-2, f"Event-GRU T=96 BF16 grad {k} rel={rel}"

    # 3. Exact 0.0 bit-identical invariance when ev_len <= 72 is zero-padded from T=72 to T=96!
    lens_72 = np.array([0, 1, 7, 24, 35, 48, 63, 71, 72, 12, 55, 72], dtype=np.int32)
    ev_72 = _make_packed_events(rng, B, 72, lens_72)
    ev_72_pad96 = jnp.pad(ev_72, ((0, 0), (0, 24)), constant_values=jnp.uint32(0))
    lens_72_j = jnp.asarray(lens_72)

    (_, out_72_ref), g_72_ref = jax.value_and_grad(
        lambda p: _eg_loss(
            lambda pp, e, l, f: _ref_event_gru(pp, e, l, fp32_matmul=f), p, ev_72, lens_72_j, False
        ),
        has_aux=True,
    )(eg_p)
    (_, out_72), g_72_vm = jax.value_and_grad(
        lambda p: _eg_loss(
            lambda pp, e, l, f: event_gru_fused_vmem(pp, e, l, fp32_matmul=f, interpret=True),
            p,
            ev_72,
            lens_72_j,
            False,
        ),
        has_aux=True,
    )(eg_p)
    assert _rel(out_72_ref, out_72) < 1.5e-2
    for k in eg_p:
        assert _rel(g_72_ref[k], g_72_vm[k]) < 1.5e-2

    out_96_from_72 = event_gru_fused_vmem(
        eg_p, ev_72_pad96, lens_72_j, fp32_matmul=False, interpret=True
    )
    assert _max_abs(out_72, out_96_from_72) == 0.0, (
        f"Event-GRU T=72 vs zero-padded T=96 delta={_max_abs(out_72, out_96_from_72)}"
    )

    print("[PASS] B3 Event-GRU T=72 & T=96 Fwd+Bwd parity + 0.0 zero-pad invariance")


def _walk_pallas_calls(closed_jaxpr: Any) -> list[Any]:
    out: list[Any] = []

    def _visit(jxr: Any) -> None:
        for e in jxr.eqns:
            if e.primitive.name == "pallas_call":
                out.append(e)
            for v in e.params.values():
                if hasattr(v, "eqns"):
                    _visit(v)
                elif hasattr(v, "jaxpr") and hasattr(v.jaxpr, "eqns"):
                    _visit(v.jaxpr)

    _visit(closed_jaxpr.jaxpr if hasattr(closed_jaxpr, "jaxpr") else closed_jaxpr)
    return out


def _compute_vmem_logical_and_physical(eqn: Any) -> dict[str, Any]:
    """Compute both logical AND physical `(8, 128)`-tiled VMEM bytes from a traced `pallas_call`."""
    gm = eqn.params["grid_mapping"]
    cp = eqn.params["compiler_params"]
    name = eqn.params.get("name") or "<unnamed>"
    n_grid = len(gm.grid)
    n_in = gm.num_inputs
    n_out = gm.num_outputs
    n_scratch = gm.num_scratch_operands

    def _bytes_pair(aval: Any) -> tuple[int, int]:
        if not hasattr(aval, "shape") or not hasattr(aval, "dtype"):
            return 0, 0
        try:
            bpe = int(np.dtype(aval.dtype).itemsize)
        except TypeError:
            return 0, 0
        shape = tuple(int(d) for d in aval.shape)
        logical = int(math.prod(shape)) * bpe
        if len(shape) >= 2:
            p_rows = ((shape[-2] + 7) // 8) * 8
            p_cols = ((shape[-1] + 127) // 128) * 128
            lead = int(math.prod(shape[:-2])) if len(shape) > 2 else 1
            physical = lead * p_rows * p_cols * bpe
        else:
            physical = logical
        return logical, physical

    def _is_grid_varying(bm: Any) -> bool:
        if n_grid == 0 or bm.index_map_jaxpr is None:
            return False
        ij = bm.index_map_jaxpr.jaxpr
        grid_ids = {id(v) for v in ij.invars[:n_grid]}
        used_ids = {id(v) for v in ij.outvars}
        for e in ij.eqns:
            used_ids.update(id(v) for v in e.invars)
        return bool(grid_ids & used_ids)

    def _is_hbm(aval: Any) -> bool:
        ms = getattr(aval, "memory_space", None)
        return ms is not None and "HBM" in str(ms).upper()

    n_pref = getattr(gm, "num_index_operands", 0)
    inner_invars = eqn.params["jaxpr"].invars
    in_avals = [v.aval for v in inner_invars[n_pref : n_pref + n_in]]
    out_avals = [v.aval for v in inner_invars[n_pref + n_in : n_pref + n_in + n_out]]
    scr_avals = [
        v.aval for v in inner_invars[n_pref + n_in + n_out : n_pref + n_in + n_out + n_scratch]
    ]

    log_tot = 0
    phy_tot = 0
    for idx, aval in enumerate(in_avals):
        if _is_hbm(aval):
            continue
        mult = 2 if _is_grid_varying(gm.block_mappings[idx]) else 1
        lb, pb = _bytes_pair(aval)
        log_tot += lb * mult
        phy_tot += pb * mult
    for idx, aval in enumerate(out_avals):
        if _is_hbm(aval):
            continue
        mult = 2 if _is_grid_varying(gm.block_mappings[n_in + idx]) else 1
        lb, pb = _bytes_pair(aval)
        log_tot += lb * mult
        phy_tot += pb * mult
    for aval in scr_avals:
        if _is_hbm(aval):
            continue
        lb, pb = _bytes_pair(aval)
        log_tot += lb
        phy_tot += pb

    mib = 1024.0 * 1024.0
    limit_b = getattr(cp, "vmem_limit_bytes", None)
    return {
        "name": name,
        "logical_mib": log_tot / mib,
        "physical_mib": phy_tot / mib,
        "limit_mib": (limit_b / mib) if limit_b is not None else None,
    }


def _export_and_audit_mosaic(fn: Any, *specs: Any) -> tuple[str, dict[str, str]]:
    """Lower via offline `jax.export(..., platforms=('tpu',))` on `TPU v6 lite` and capture Mosaic MLIR."""
    dev = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    mesh = jax.sharding.AbstractMesh(
        (1,), ("x",), axis_types=(jax.sharding.AxisType.Auto,), abstract_device=dev
    )
    orig_pc = pl.pallas_call
    buf = io.StringIO()
    try:

        def _dbg_pc(*args: Any, **kwargs: Any) -> Any:
            kwargs["debug"] = True
            return orig_pc(*args, **kwargs)

        pl.pallas_call = _dbg_pc
        esv._ALL_K_CORE_CACHE.clear()
        esv._ALL_K_SB_CORE_CACHE.clear()
        esv._CHOSEN_CORE_CACHE.clear()
        esv._CHOSEN_SB_CORE_CACHE.clear()
        egv._CACHED_FUSED_OPS.clear()
        with contextlib.redirect_stdout(buf), jax.sharding.use_abstract_mesh(mesh):
            exp = export.export(jax.jit(fn), platforms=("tpu",))(*specs)
            hlo_text = exp.mlir_module()
    finally:
        pl.pallas_call = orig_pc
        esv._ALL_K_CORE_CACHE.clear()
        esv._ALL_K_SB_CORE_CACHE.clear()
        esv._CHOSEN_CORE_CACHE.clear()
        esv._CHOSEN_SB_CORE_CACHE.clear()
        egv._CACHED_FUSED_OPS.clear()

    mods: dict[str, str] = {}
    parts = buf.getvalue().split("The Mosaic module for pallas_call ")
    for p in parts[1:]:
        hdr = p.splitlines()[0].split(" at ")[0].strip()
        mlines = []
        for ln in p.splitlines()[1:]:
            if ln.startswith("The kernel jaxpr"):
                break
            mlines.append(ln)
        mods[hdr] = "\n".join(mlines)
    return hlo_text, mods


def _assert_clean_mosaic_mlir(name: str, mlir_text: str, *, allow_scf_for: bool) -> None:
    mlines = mlir_text.splitlines()
    for ln in mlines:
        if "tpu.matmul" in ln:
            ts = re.findall(r"vector<[^>]+>", ln)
            assert ("f32>" not in ts[0]) and ("f32>" not in ts[1]), (
                f"{name}: mixed F32xBF16 matmul: {ln.strip()}"
            )
        m_op = re.search(r"=\s*([a-z0-9_]+\.[a-z0-9_]+)\b", ln)
        if m_op is not None:
            op = m_op.group(1)
            if "i1>" in ln and any(k in op for k in ("shape_cast", "extract", "concatenate")):
                raise AssertionError(f"{name}: illegal i1 op ({op}): {ln.strip()}")
            if (
                "i1>" in ln
                and op == "vector.broadcast"
                and ("x1xi1>" not in ln and "<1x" not in ln)
            ):
                raise AssertionError(f"{name}: illegal non-2D i1 broadcast: {ln.strip()}")
    if not allow_scf_for:
        assert not re.search(r"\bscf\.for\b", mlir_text), f"{name}: unexpected scf.for fence!"


def test_production_vmem_budgets_and_offline_mosaic_tpu_v6e_export() -> None:
    """Verify Section 0.1 logical & physical VMEM budgets (<= 78 MiB < 92 MiB) & TPU v6e Mosaic export."""
    W, B = 512, 2048
    n_sb_ak = 684  # 2048 -> 683 SBs -> padded to multiple of 18 (n_sub=9 -> 38 tiles)
    n_sb_ch = 684  # multiple of 36 (n_sub=18 -> 19 tiles)
    cfg_a = _make_tiny_cfg(W, is_priv=False)
    cfg_q = _make_tiny_cfg(W, is_priv=True)

    # 1. EditScorer B1 (All-K SB, All-K 7g, Chosen SB) at W=512, B=2048
    sc_q_specs = {
        "scorer.w_tile_prim": jax.ShapeDtypeStruct((W, W), jnp.float32),
        "scorer.w_tile_edit": jax.ShapeDtypeStruct((W, W), jnp.float32),
        "scorer.w_seat": jax.ShapeDtypeStruct((W, W), jnp.float32),
        "scorer.w_glob": jax.ShapeDtypeStruct((W, W), jnp.float32),
        "scorer.w_hero_seat": jax.ShapeDtypeStruct((W, W), jnp.float32),
        "scorer.chi_geom_emb": jax.ShapeDtypeStruct((3, W), jnp.float32),
        "scorer.w_cand_feat": jax.ShapeDtypeStruct((W, 16), jnp.float32),
        "scorer.w_mid": jax.ShapeDtypeStruct((W, W), jnp.float32),
        "scorer.b_mid": jax.ShapeDtypeStruct((W,), jnp.float32),
        "scorer.b": jax.ShapeDtypeStruct((W,), jnp.float32),
        "scorer.null_prim": jax.ShapeDtypeStruct((W,), jnp.float32),
        "scorer.null_seat": jax.ShapeDtypeStruct((W,), jnp.float32),
        "scorer.kind_emb": jax.ShapeDtypeStruct((13, W), jnp.float32),
        "scorer.scal_emb": jax.ShapeDtypeStruct((14, W), jnp.float32),
        "scorer.edit_cnt_emb": jax.ShapeDtypeStruct((4, W), jnp.float32),
        "scorer.edit_red_emb": jax.ShapeDtypeStruct((W,), jnp.float32),
        "scorer.w_out": jax.ShapeDtypeStruct((W,), jnp.float32),
        "scorer.b_out": jax.ShapeDtypeStruct((1,), jnp.float32),
        "scorer.w_q_rank4": jax.ShapeDtypeStruct((4, W), jnp.float32),
        "scorer.b_q_rank4": jax.ShapeDtypeStruct((4,), jnp.float32),
    }
    enc_sb_s = jax.ShapeDtypeStruct((n_sb_ak, 128, W), jnp.bfloat16)
    enc_s = jax.ShapeDtypeStruct((B, SEQ_LEN, W), jnp.bfloat16)
    dbk_s = jax.ShapeDtypeStruct((B, 32, 16), jnp.int8)
    cf_s = jax.ShapeDtypeStruct((B, 32, 16), jnp.bfloat16)
    lc_s = jax.ShapeDtypeStruct((B,), jnp.int32)
    ch_d_s = jax.ShapeDtypeStruct((B, 16), jnp.int8)
    ch_cf_s = jax.ShapeDtypeStruct((B, 16), jnp.bfloat16)

    def _fn_ak_sb(p: Any, es: Any, d: Any, cf: Any, lc: Any) -> Any:
        return jax.grad(
            lambda pp, e: jnp.sum(
                edit_scorer_all_k_vmem(
                    pp,
                    cfg_q,
                    desc_bk=d,
                    cand_feat_bf16=cf,
                    legal_counts=lc,
                    return_dense_bk=True,
                    emit_regret_head=True,
                    enc_sb=e,
                    orig_B=B,
                )[0]
            ),
            argnums=(0, 1),
        )(p, es)

    def _fn_ak_7g(p: Any, e: Any, d: Any, cf: Any, lc: Any) -> Any:
        return jax.grad(
            lambda pp, ee: jnp.sum(
                edit_scorer_all_k_vmem(
                    pp,
                    cfg_q,
                    ee,
                    desc_bk=d,
                    cand_feat_bf16=cf,
                    legal_counts=lc,
                    return_dense_bk=True,
                    emit_regret_head=True,
                )[0]
            ),
            argnums=(0, 1),
        )(p, e)

    def _fn_ch_sb(p: Any, es: Any, cd: Any, ccf: Any) -> Any:
        return jax.grad(
            lambda pp, e: jnp.sum(
                edit_scorer_chosen_vmem(
                    pp,
                    cfg_q,
                    chosen_desc_i8=cd,
                    chosen_cand_feat_bf16=ccf,
                    emit_regret_head=True,
                    enc_sb=e,
                    orig_B=B,
                )[0]
            ),
            argnums=(0, 1),
        )(p, es)

    # 2. Split-Stem B2 Actor (128+16) & PrivQ (128+16+16) at W=512, B=2048
    st_a_specs = {
        "stem.w": jax.ShapeDtypeStruct((W, 128), jnp.float32),
        "stem.w_ext": jax.ShapeDtypeStruct((W, 16), jnp.float32),
        "stem.pos_emb": jax.ShapeDtypeStruct((SEQ_LEN, W), jnp.float32),
        "stem.gamma": jax.ShapeDtypeStruct((W,), jnp.float32),
    }
    st_q_specs = dict(st_a_specs)
    st_q_specs["stem.w"] = jax.ShapeDtypeStruct((W, 144), jnp.float32)
    tok_s = jax.ShapeDtypeStruct((B, SEQ_LEN, 128), jnp.bfloat16)
    priv_s = jax.ShapeDtypeStruct((B, SEQ_LEN, 16), jnp.bfloat16)
    ext_s = jax.ShapeDtypeStruct((B, SEQ_LEN, 16), jnp.bfloat16)
    eg40_s = jax.ShapeDtypeStruct((B, 40, W), jnp.bfloat16)

    def _fn_stem_a(p: Any, t: Any, ex: Any, eg: Any) -> Any:
        return jax.grad(
            lambda pp, ee: jnp.sum(
                _f32(stem_pack_3g_vmem(pp, cfg_a, t, ee, tokens_ext_bf16=ex)[0])
            ),
            argnums=(0, 1),
        )(p, eg)

    def _fn_stem_q(p: Any, t: Any, pr: Any, ex: Any, eg: Any) -> Any:
        return jax.grad(
            lambda pp, ee: jnp.sum(
                _f32(
                    stem_pack_3g_vmem(
                        pp, cfg_q, t, ee, tokens_priv_extra_bf16=pr, tokens_ext_bf16=ex
                    )[0]
                )
            ),
            argnums=(0, 1),
        )(p, eg)

    # 3. Event-GRU B3 T=96 (rollout emit_h_all=False & train Fwd+Bwd) at W=512, B=2048
    eg_specs = {
        "event_gru.emb_table": jax.ShapeDtypeStruct((66, 128), jnp.float32),
        "event_gru.dw1_w": jax.ShapeDtypeStruct((5, 128), jnp.float32),
        "event_gru.dw1_b": jax.ShapeDtypeStruct((128,), jnp.float32),
        "event_gru.dw2_w": jax.ShapeDtypeStruct((5, 128), jnp.float32),
        "event_gru.dw2_b": jax.ShapeDtypeStruct((128,), jnp.float32),
        "event_gru.gru_wx": jax.ShapeDtypeStruct((128, 384), jnp.float32),
        "event_gru.gru_wh": jax.ShapeDtypeStruct((128, 384), jnp.float32),
        "event_gru.gru_bx": jax.ShapeDtypeStruct((384,), jnp.float32),
        "event_gru.gru_bh": jax.ShapeDtypeStruct((384,), jnp.float32),
        "event_gru.w_out_proj": jax.ShapeDtypeStruct((W, 256), jnp.float32),
    }
    ev96_s = jax.ShapeDtypeStruct((B, 96), jnp.uint32)
    el_s = jax.ShapeDtypeStruct((B,), jnp.int32)
    dy_eg_s = jax.ShapeDtypeStruct((B, SEQ_LEN, W), jnp.bfloat16)
    eg_op = make_event_gru_fused_vmem_op(interpret=False)

    def _fn_eg_rollout(p: Any, ev: Any, el: Any) -> Any:
        return event_gru_fused_vmem(p, ev, el, op=eg_op)

    def _fn_eg_train(p: Any, ev: Any, el: Any, dy: Any) -> Any:
        return jax.grad(
            lambda pp: jnp.sum(_f32(event_gru_fused_vmem(pp, ev, el, op=eg_op)) * _f32(dy))
        )(p)

    # Programmatic VMEM audit against Section 0.1 targets!
    # Expected (logical_mib, physical_mib) ceilings within +-0.05 MiB of Section 0.1 table
    expected_vmem: dict[str, tuple[float, float]] = {
        "edit_scorer_all_k_sb_vmem_fwd": (15.723, 16.461),
        "edit_scorer_all_k_sb_vmem_bwd": (42.113, 43.289),
        "edit_scorer_all_k_vmem_bwd": (50.883, 52.195),
        "edit_scorer_chosen_sb_vmem_bwd": (37.708, 38.207),
        "hydra_stem_pack_3g_bwd_actor": (5.093, 5.633),
        "hydra_stem_pack_3g_bwd_privq": (5.184, 6.258),
        "hydra_event_gru_fwd_rollout": (35.445, 35.445),
        "hydra_event_gru_fwd_train": (41.445, 41.445),
        "hydra_event_gru_bwd": (77.250, 77.250),
    }

    j_ak_sb = jax.make_jaxpr(jax.jit(_fn_ak_sb))(sc_q_specs, enc_sb_s, dbk_s, cf_s, lc_s)
    j_ak_7g = jax.make_jaxpr(jax.jit(_fn_ak_7g))(sc_q_specs, enc_s, dbk_s, cf_s, lc_s)
    j_ch_sb = jax.make_jaxpr(jax.jit(_fn_ch_sb))(
        sc_q_specs, jax.ShapeDtypeStruct((n_sb_ch, 128, W), jnp.bfloat16), ch_d_s, ch_cf_s
    )
    j_st_a = jax.make_jaxpr(jax.jit(_fn_stem_a))(st_a_specs, tok_s, ext_s, eg40_s)
    j_st_q = jax.make_jaxpr(jax.jit(_fn_stem_q))(st_q_specs, tok_s, priv_s, ext_s, eg40_s)
    j_eg_ro = jax.make_jaxpr(jax.jit(_fn_eg_rollout))(eg_specs, ev96_s, el_s)
    j_eg_tr = jax.make_jaxpr(jax.jit(_fn_eg_train))(eg_specs, ev96_s, el_s, dy_eg_s)

    observed: dict[str, dict[str, Any]] = {}
    for eqn in (
        _walk_pallas_calls(j_ak_sb) + _walk_pallas_calls(j_ak_7g) + _walk_pallas_calls(j_ch_sb)
    ):
        b = _compute_vmem_logical_and_physical(eqn)
        observed[b["name"]] = b
    for eqn in _walk_pallas_calls(j_st_a):
        b = _compute_vmem_logical_and_physical(eqn)
        if b["name"] == "hydra_stem_pack_3g_bwd":
            observed["hydra_stem_pack_3g_bwd_actor"] = b
    for eqn in _walk_pallas_calls(j_st_q):
        b = _compute_vmem_logical_and_physical(eqn)
        if b["name"] == "hydra_stem_pack_3g_bwd":
            observed["hydra_stem_pack_3g_bwd_privq"] = b
    for eqn in _walk_pallas_calls(j_eg_ro):
        b = _compute_vmem_logical_and_physical(eqn)
        if b["name"] == "hydra_event_gru_fwd":
            observed["hydra_event_gru_fwd_rollout"] = b
    for eqn in _walk_pallas_calls(j_eg_tr):
        b = _compute_vmem_logical_and_physical(eqn)
        if b["name"] == "hydra_event_gru_fwd":
            observed["hydra_event_gru_fwd_train"] = b
        else:
            observed[b["name"]] = b

    print("\n=== Stage S4 v7.3 Production VMEM Budgets (W=512, B=2048, BF16, limit=92 MiB) ===")
    for k, (exp_log, exp_phy) in expected_vmem.items():
        b = observed[k]
        assert b["limit_mib"] == 92.0, f"{k} limit={b['limit_mib']} != 92.0"
        assert b["logical_mib"] <= 78.0 and b["physical_mib"] <= 78.0, (
            f"{k} VMEM > 78 MiB: log={b['logical_mib']:.3f} phy={b['physical_mib']:.3f}"
        )
        assert abs(b["logical_mib"] - exp_log) < 0.05, (
            f"{k} logical {b['logical_mib']:.3f} MiB != expected {exp_log:.3f} MiB"
        )
        assert abs(b["physical_mib"] - exp_phy) < 0.05, (
            f"{k} physical {b['physical_mib']:.3f} MiB != expected {exp_phy:.3f} MiB"
        )
        print(
            f"  {k:<32s} | logical={b['logical_mib']:6.3f} MiB | phys={b['physical_mib']:6.3f} MiB "
            f"| headroom={92.0 - b['physical_mib']:5.2f} MiB"
        )

    # Offline Mosaic `jax.export(..., platforms=('tpu',))` on TPU v6 lite!
    hlo_ak, mods_ak = _export_and_audit_mosaic(_fn_ak_sb, sc_q_specs, enc_sb_s, dbk_s, cf_s, lc_s)
    assert "stablehlo.scatter" not in hlo_ak
    assert set(mods_ak) == {"edit_scorer_all_k_sb_vmem_fwd", "edit_scorer_all_k_sb_vmem_bwd"}
    for mname, mtxt in mods_ak.items():
        _assert_clean_mosaic_mlir(mname, mtxt, allow_scf_for=False)

    hlo_ch, mods_ch = _export_and_audit_mosaic(
        _fn_ch_sb,
        sc_q_specs,
        jax.ShapeDtypeStruct((n_sb_ch, 128, W), jnp.bfloat16),
        ch_d_s,
        ch_cf_s,
    )
    assert "stablehlo.scatter" not in hlo_ch
    assert set(mods_ch) == {"edit_scorer_chosen_sb_vmem_fwd", "edit_scorer_chosen_sb_vmem_bwd"}
    for mname, mtxt in mods_ch.items():
        _assert_clean_mosaic_mlir(mname, mtxt, allow_scf_for=False)

    hlo_st, mods_st = _export_and_audit_mosaic(_fn_stem_q, st_q_specs, tok_s, priv_s, ext_s, eg40_s)
    assert "stablehlo.scatter" not in hlo_st
    assert set(mods_st) == {"hydra_stem_pack_3g_fwd", "hydra_stem_pack_3g_bwd"}
    for mname, mtxt in mods_st.items():
        _assert_clean_mosaic_mlir(mname, mtxt, allow_scf_for=False)

    hlo_eg, mods_eg = _export_and_audit_mosaic(_fn_eg_train, eg_specs, ev96_s, el_s, dy_eg_s)
    assert "stablehlo.scatter" not in hlo_eg
    assert set(mods_eg) == {"hydra_event_gru_fwd", "hydra_event_gru_bwd"}
    for mname, mtxt in mods_eg.items():
        _assert_clean_mosaic_mlir(mname, mtxt, allow_scf_for=True)

    print("[PASS] Offline TPU v6e Mosaic export & MLIR audit (0 scatter, 0 mixed matmul, 0 bad i1)")


if __name__ == "__main__":
    t_all = time.perf_counter()
    for _fn in (
        test_b1_edit_scorer_v73_all4_kernels_parity_and_zero_init,
        test_b2_split_stem_v73_actor_and_privq_parity_and_zero_init,
        test_b3_event_gru_t96_parity_and_zero_pad_invariance,
        test_production_vmem_budgets_and_offline_mosaic_tpu_v6e_export,
    ):
        t0 = time.perf_counter()
        _fn()
        print(f"  -> {_fn.__name__} done in {time.perf_counter() - t0:.2f}s")
    print(
        f"\nALL STAGE S4 (v7.3) PALLAS VMEM KERNEL TESTS PASSED in {time.perf_counter() - t_all:.2f}s!"
    )
