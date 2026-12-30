from __future__ import annotations

try:
    from _s4_v73_kernels_common import (
        SEQ_LEN,
        Any,
        V72ModelConfig,
        _bf16,
        _chi_geom_one_hot_ref,
        _decode_edit_desc,
        _f32,
        _pack_enc_3g_sb,
        jax,
        jnp,
        lax,
        np,
    )
except ModuleNotFoundError:
    from tests._s4_v73_kernels_common import (
        SEQ_LEN,
        Any,
        V72ModelConfig,
        _bf16,
        _chi_geom_one_hot_ref,
        _decode_edit_desc,
        _f32,
        _pack_enc_3g_sb,
        jax,
        jnp,
        lax,
        np,
    )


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
