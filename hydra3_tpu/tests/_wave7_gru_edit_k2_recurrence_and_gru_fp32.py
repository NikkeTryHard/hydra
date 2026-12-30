from __future__ import annotations

from ._h3_w7_common import (
    _EG_KEYS,
    V72ModelConfig,
    _choose_bt,
    _decode_edit_desc,
    _f32,
    _tile37_to_face,
    event_gru_forward,
    event_gru_fused_vmem,
    export,
    init_model_params,
    jax,
    jnp,
    lax,
    make_event_gru_vmem_tb_op,
    np,
)


def _rel(a: jax.Array, b: jax.Array) -> float:
    af, bf = _f32(a), _f32(b)
    return float(jnp.linalg.norm(af - bf) / jnp.maximum(jnp.linalg.norm(af), 1.0e-8))


def _max_abs(a: jax.Array, b: jax.Array) -> float:
    return float(jnp.max(jnp.abs(_f32(a) - _f32(b))))


def _make_eg_params(seed: int = 7, *, nonzero_biases: bool = True) -> dict[str, jax.Array]:
    cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    params = init_model_params(cfg, seed=seed)
    eg_params = {k: params[k] for k in _EG_KEYS}
    if nonzero_biases:
        rng = np.random.default_rng(seed + 100)
        for bk in ("event_gru.dw1_b", "event_gru.dw2_b", "event_gru.gru_bx", "event_gru.gru_bh"):
            eg_params[bk] = jnp.asarray(
                rng.normal(0.0, 0.15, eg_params[bk].shape).astype(np.float32)
            )
    return eg_params


def _pack_event(
    rel_seat: int,
    kind: int,
    tile37: int,
    post_rii: int = 0,
    turn_b: int = 0,
    meld_lo: int = 0,
) -> np.uint32:
    val = (
        (rel_seat & 3)
        | ((kind & 15) << 2)
        | ((tile37 & 63) << 6)
        | ((post_rii & 1) << 12)
        | ((turn_b & 7) << 13)
        | ((meld_lo & 63) << 16)
    )
    return np.uint32(val)


def _make_rich_events(rng: np.random.Generator, B: int) -> jax.Array:
    """Create random event stream seeded with explicit Mahjong edge cases (chi, red5, dora, kind=0)."""
    ev = rng.integers(0, 1 << 22, size=(B, 72), dtype=np.uint32)
    if B >= 4:
        # Game 1: red fives (34, 35, 36), null tile (37), kind==0 mid-stream, kind==9 DoraReveal
        ev[1, 0] = _pack_event(0, 1, 34, 0, 1, 0)  # red 5m -> face 4
        ev[1, 1] = _pack_event(1, 2, 35, 1, 2, 0)  # red 5p -> face 13
        ev[1, 2] = _pack_event(2, 3, 36, 0, 3, 0)  # red 5s -> face 22
        ev[1, 3] = _pack_event(3, 9, 10, 0, 4, 0)  # DoraReveal (skips seat 34..37!)
        ev[1, 4] = _pack_event(1, 0, 5, 0, 1, 0)  # kind==0 invalid event mid-sequence
        ev[1, 5] = _pack_event(2, 12, 5, 0, 1, 0)  # raw_kind > 9 -> clamped to 0
        ev[1, 6] = _pack_event(
            0, 3, 34, 0, 2, 3
        )  # Chi (kPubEvChi=3) on red 5m (face=4, meld_lo=3 -> chi_geom=2)
        ev[1, 7] = _pack_event(1, 3, 28, 0, 2, 27)  # Honor tile Chi -> chi_geom=0
        ev[1, 8] = _pack_event(2, 5, 37, 0, 2, 0)  # tile37==37 -> face=-1 (no tile token hit)
    return jnp.asarray(ev)


def _ref_event_gru_pure_fp32(
    params: dict[str, jax.Array],
    events_u32: jax.Array,
    event_lens: jax.Array,
) -> jax.Array:
    """Exact pure-FP32 reference of `model.event_gru_forward` (for exact VJP verification)."""
    B, T = events_u32.shape
    lens = jnp.clip(event_lens.astype(jnp.int32), 0, T)
    pk = events_u32.astype(jnp.uint32)
    rel_seat = (pk & jnp.uint32(3)).astype(jnp.int32)
    raw_kind = ((pk >> jnp.uint32(2)) & jnp.uint32(15)).astype(jnp.int32)
    kind = jnp.where(raw_kind > 9, 0, raw_kind)
    tile37 = jnp.minimum(((pk >> jnp.uint32(6)) & jnp.uint32(63)).astype(jnp.int32), 37)
    post_rii = ((pk >> jnp.uint32(12)) & jnp.uint32(1)).astype(jnp.int32)
    turn_b = ((pk >> jnp.uint32(13)) & jnp.uint32(7)).astype(jnp.int32)
    meld_lo = ((pk >> jnp.uint32(16)) & jnp.uint32(63)).astype(jnp.int32)
    face = _tile37_to_face(tile37)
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
    x0 = lax.dot_general(
        oh66,
        _f32(params["event_gru.emb_table"]),
        (((2,), (0,)), ((), ())),
        precision=lax.Precision.HIGHEST,
    )
    x0_pad = jnp.pad(x0, ((0, 0), (4, 0), (0, 0)))
    p1 = _f32(params["event_gru.dw1_b"])[None, None, :]
    for k in range(5):
        p1 = p1 + x0_pad[:, k : k + T, :] * _f32(params["event_gru.dw1_w"])[k][None, None, :]
    c1 = jax.nn.silu(p1)

    c1_pad = jnp.pad(c1, ((0, 0), (4, 0), (0, 0)))
    p2 = _f32(params["event_gru.dw2_b"])[None, None, :]
    for k in range(5):
        p2 = p2 + c1_pad[:, k : k + T, :] * _f32(params["event_gru.dw2_w"])[k][None, None, :]
    t_act = jnp.arange(T, dtype=jnp.int32)[None, :] < lens[:, None]
    c2 = jnp.where(t_act[..., None], jax.nn.silu(p2), 0.0)

    xg = lax.dot_general(
        c2,
        _f32(params["event_gru.gru_wx"]),
        (((2,), (0,)), ((), ())),
        precision=lax.Precision.HIGHEST,
    )
    wh = _f32(params["event_gru.gru_wh"])
    bx = _f32(params["event_gru.gru_bx"])
    bh = _f32(params["event_gru.gru_bh"])

    def _step(h_prev, xs):
        xg_t, act_t = xs
        u_t = lax.dot_general(h_prev, wh, (((1,), (0,)), ((), ())), precision=lax.Precision.HIGHEST)
        r = jax.nn.sigmoid(bx[0:128] + bh[0:128] + xg_t[:, 0:128] + u_t[:, 0:128])
        z = jax.nn.sigmoid(bx[128:256] + bh[128:256] + xg_t[:, 128:256] + u_t[:, 128:256])
        n = jnp.tanh(bx[256:384] + xg_t[:, 256:384] + r * (bh[256:384] + u_t[:, 256:384]))
        h_new = jnp.where(act_t[:, None], (1.0 - z) * n + z * h_prev, 0.0)
        return h_new, h_new

    _, H_tb = lax.scan(
        _step,
        jnp.zeros((B, 128), dtype=jnp.float32),
        (jnp.swapaxes(xg, 0, 1), jnp.swapaxes(t_act, 0, 1)),
    )
    H = jnp.swapaxes(H_tb, 0, 1)
    sc_v = t_act & (kind != 0)
    A = jnp.concatenate(
        [
            sc_v[:, None, :] & (face[:, None, :] == jnp.arange(34)[None, :, None]),
            (sc_v & (kind <= 8))[:, None, :]
            & (rel_seat[:, None, :] == jnp.arange(4)[None, :, None]),
            sc_v[:, None, :],
        ],
        axis=1,
    )
    Af = A.astype(jnp.float32)
    Mm = Af / jnp.maximum(jnp.sum(Af, axis=-1, keepdims=True), 1.0)
    tp = jnp.arange(T)[None, None, :]
    Ml = (A & (tp == jnp.max(jnp.where(A, tp, -1), axis=-1, keepdims=True))).astype(jnp.float32)
    tm = jnp.einsum("bkt,btd->bkd", Mm, H, precision=lax.Precision.HIGHEST)
    tl = jnp.einsum("bkt,btd->bkd", Ml, H, precision=lax.Precision.HIGHEST)
    eg = jnp.concatenate([tm, tl], axis=-1)
    return lax.dot_general(
        eg,
        _f32(params["event_gru.w_out_proj"]),
        (((2,), (1,)), ((), ())),
        precision=lax.Precision.HIGHEST,
    )


def _ref_edit_scorer_pure_fp32(
    params: dict[str, jax.Array],
    cfg: V72ModelConfig,
    encoded: jax.Array,
    desc_i8: jax.Array,
    cand_offsets: jax.Array,
    legal_counts: jax.Array,
    *,
    return_dense_bk: bool = True,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    """Pure-FP32 reference of `model.edit_scorer_forward` matching exact CUDA equations."""
    _B, _, _W_dim = encoded.shape
    TC = desc_i8.shape[0]
    tiles = _f32(encoded[:, 0:34, :])
    seats = _f32(encoded[:, 34:38, :])
    glob = _f32(encoded[:, 38, :])
    tile_prim = lax.dot_general(
        tiles,
        _f32(params["scorer.w_tile_prim"]),
        (((2,), (1,)), ((), ())),
        precision=lax.Precision.HIGHEST,
    )
    tile_edit = lax.dot_general(
        tiles,
        _f32(params["scorer.w_tile_edit"]),
        (((2,), (1,)), ((), ())),
        precision=lax.Precision.HIGHEST,
    )
    seat_proj = lax.dot_general(
        seats,
        _f32(params["scorer.w_seat"]),
        (((2,), (1,)), ((), ())),
        precision=lax.Precision.HIGHEST,
    )
    glob_proj = lax.dot_general(
        glob,
        _f32(params["scorer.w_glob"]),
        (((1,), (1,)), ((), ())),
        precision=lax.Precision.HIGHEST,
    )

    slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
    lc = legal_counts.astype(jnp.int32)[:, None]
    offs = cand_offsets.astype(jnp.int32)[:, None]
    valid_bk = slot_k < lc
    flat_src = jnp.where(valid_bk, jnp.minimum(offs + slot_k, TC - 1), 0)
    flat_dst = jnp.where(valid_bk, offs + slot_k, TC)
    r_bk = desc_i8[flat_src].astype(jnp.int32)
    w_shared, pri_safe, pri_ok, src_safe, src_ok, rem_f_safe, is_first, _ = _decode_edit_desc(r_bk)
    shared_tbl = jnp.concatenate(
        [
            _f32(params["scorer.b"])[None, :],
            _f32(params["scorer.null_prim"])[None, :],
            _f32(params["scorer.null_seat"])[None, :],
            _f32(params["scorer.kind_emb"]),
            _f32(params["scorer.scal_emb"]),
            _f32(params["scorer.edit_cnt_emb"]),
            _f32(params["scorer.edit_red_emb"])[None, :],
        ],
        axis=0,
    )
    vf = valid_bk[..., None].astype(jnp.float32)
    m_pri = jax.nn.one_hot(pri_safe, 34, dtype=jnp.float32) * (valid_bk & pri_ok)[..., None].astype(
        jnp.float32
    )
    m_ed = jnp.sum(
        jax.nn.one_hot(rem_f_safe[:, :, :2], 34, dtype=jnp.float32)
        * (valid_bk[:, :, None] & is_first[:, :, :2])[..., None].astype(jnp.float32),
        axis=2,
    )
    m_src = jax.nn.one_hot(src_safe, 4, dtype=jnp.float32) * (valid_bk & src_ok)[..., None].astype(
        jnp.float32
    )
    state_73 = jnp.concatenate([tile_prim, tile_edit, seat_proj, glob_proj[:, None, :]], axis=1)
    M_all = jnp.concatenate([m_pri, m_ed, m_src, vf], axis=-1)
    s_state = lax.dot_general(
        M_all, state_73, (((2,), (1,)), ((0,), (0,))), precision=lax.Precision.HIGHEST
    )
    s_shared = lax.dot_general(
        w_shared * vf, shared_tbl, (((2,), (0,)), ((), ())), precision=lax.Precision.HIGHEST
    )
    a_bk = s_state + s_shared
    h1 = jax.nn.silu(a_bk)
    v = (
        lax.dot_general(
            h1,
            _f32(params["scorer.w_mid"]),
            (((2,), (1,)), ((), ())),
            precision=lax.Precision.HIGHEST,
        )
        + _f32(params["scorer.b_mid"])
        + h1
    )
    h2 = jax.nn.silu(v)
    if cfg.is_priv_qcritic and cfg.enable_dist_q_rank4 and ("scorer.w_q_rank4" in params):
        q_rk4 = lax.dot_general(
            h2,
            _f32(params["scorer.w_q_rank4"]),
            (((2,), (1,)), ((), ())),
            precision=lax.Precision.HIGHEST,
        ) + _f32(params["scorer.b_q_rank4"])
        u4_vec = jnp.array([1.0, 0.6, 0.0, -1.2], dtype=jnp.float32) if u4 is None else _f32(u4)
        logits = jnp.sum(jax.nn.softmax(q_rk4, axis=-1) * u4_vec, axis=-1)
        reg = None
        if emit_regret_head:
            reg = (
                lax.dot_general(
                    h2,
                    _f32(params["scorer.w_out"])[None, :],
                    (((2,), (1,)), ((), ())),
                    precision=lax.Precision.HIGHEST,
                )[..., 0]
                + _f32(params["scorer.b_out"])[0]
            )
    else:
        raw = (
            lax.dot_general(
                h2,
                _f32(params["scorer.w_out"])[None, :],
                (((2,), (1,)), ((), ())),
                precision=lax.Precision.HIGHEST,
            )[..., 0]
            + _f32(params["scorer.b_out"])[0]
        )
        cap = 0.0 if cfg.is_priv_qcritic else cfg.logit_softcap
        logits = cap * jnp.tanh(raw / cap) if cap > 0.0 else raw
        q_rk4, reg = None, None
    vf2 = valid_bk.astype(jnp.float32)
    if return_dense_bk:
        return (
            logits * vf2,
            (q_rk4 * vf2[..., None]) if q_rk4 is not None else None,
            (reg * vf2) if reg is not None else None,
        )
    a_tc = jnp.zeros((TC + 1,), dtype=jnp.float32).at[flat_dst].add(logits * vf2)[:TC]
    q_tc = (
        jnp.zeros((TC + 1, 4), dtype=jnp.float32).at[flat_dst].add(q_rk4 * vf2[..., None])[:TC]
        if q_rk4 is not None
        else None
    )
    r_tc = (
        jnp.zeros((TC + 1,), dtype=jnp.float32).at[flat_dst].add(reg * vf2)[:TC]
        if reg is not None
        else None
    )
    return a_tc, q_tc, r_tc


def _make_edit_batch(
    rng: np.random.Generator,
    B: int,
    lcs_arr: np.ndarray,
    *,
    non_contiguous: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    offs = np.zeros(B, dtype=np.int32)
    running = 0
    for b in range(B):
        if non_contiguous and (b % 3 == 1):
            running += 5  # deliberate gap in desc_i8 buffer
        offs[b] = running
        running += int(lcs_arr[b])
    TC = max(running + 19, 64)
    desc = np.full((TC, 16), -1, dtype=np.int8)
    gid = np.full((TC,), B + 7, dtype=np.int32)
    for b in range(B):
        for k in range(int(lcs_arr[b])):
            idx = offs[b] + k
            gid[idx] = b
            desc[idx, 0] = k
            desc[idx, 1] = int(rng.integers(0, 13))
            desc[idx, 2] = int(rng.integers(-1, 4))
            desc[idx, 3] = int(rng.integers(-1, 34))
            desc[idx, 4:7] = rng.integers(0, 2, size=3)
            n_rem = int(rng.integers(0, 5))
            for r in range(n_rem):
                # At most 2 distinct removed tile faces in Riichi Mahjong (Chi=2; Pon/Kan/Disc<=1)
                desc[idx, 7 + r] = int(rng.integers(0, 34)) if r < 2 else desc[idx, 7]
                desc[idx, 11 + r] = int(rng.integers(0, 2))
            desc[idx, 15] = int(rng.integers(0, 2))
    return (
        jnp.asarray(desc),
        jnp.asarray(gid),
        jnp.asarray(offs),
        jnp.asarray(lcs_arr, dtype=jnp.int32),
    )


def _make_scorer_params(
    is_priv: bool, seed: int
) -> tuple[V72ModelConfig, dict[str, jax.Array], list[str]]:
    cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=is_priv)
    params = init_model_params(cfg, seed=seed)
    sc_keys = [k for k in params if k.startswith("scorer.")]
    rng = np.random.default_rng(seed + 55)
    sc_params = {}
    for k in sc_keys:
        v = params[k]
        if float(jnp.linalg.norm(_f32(v))) == 0.0:
            v = jnp.asarray(rng.normal(0.0, 0.1, v.shape).astype(np.float32))
        sc_params[k] = v
    return cfg, sc_params, sc_keys


def test_k2_v3_recurrence_bt256_chunked_dwh_and_mlir() -> None:
    for b_sz in (1, 16, 128, 256, 512, 2048, 4096):
        bt, b_pad = _choose_bt(b_sz)
        assert bt <= 256 and bt % 8 == 0 and b_pad >= b_sz and b_pad % bt == 0

    eg_params = _make_eg_params(seed=13)
    gru_tb = make_event_gru_vmem_tb_op(interpret=True)
    rng = np.random.default_rng(301)

    for B in (1, 16):
        ev = _make_rich_events(rng, B)
        el = jnp.asarray(
            ([72] if B == 1 else [0, 1, 7, 8, 9, 15, 31, 32, 48, 63, 64, 71, 72, 0, 5, 19]),
            dtype=jnp.int32,
        )
        dy = jnp.asarray(rng.normal(0.0, 0.2, (B, 39, 384)).astype(np.float32), dtype=jnp.bfloat16)

        y_ref = event_gru_forward(eg_params, ev, el)
        y_k2 = event_gru_forward(eg_params, ev, el, custom_gru_tb_fn=gru_tb)
        assert _rel(y_ref, y_k2) < 5e-3, f"K2_v3 B={B} fwd rel={_rel(y_ref, y_k2)}"
        if B == 16:
            assert float(jnp.max(jnp.abs(_f32(y_k2[0])))) == 0.0

        gr = jax.grad(
            lambda p, _ev=ev, _el=el, _dy=dy: jnp.sum(
                _f32(event_gru_forward(p, _ev, _el)) * _f32(_dy)
            )
        )(eg_params)
        gk = jax.grad(
            lambda p, _ev=ev, _el=el, _dy=dy: jnp.sum(
                _f32(event_gru_forward(p, _ev, _el, custom_gru_tb_fn=gru_tb)) * _f32(_dy)
            )
        )(eg_params)
        g_rel = max(
            _rel(gr[k], gk[k]) for k in _EG_KEYS if float(jnp.linalg.norm(_f32(gr[k]))) > 1e-6
        )
        assert g_rel < 2e-2, f"K2_v3 B={B} grad rel={g_rel}"

    # Verify offline TPU Mosaic MLIR lowering (bt=256, chunked dwh, BF16 dH)
    gru_tb_tpu = make_event_gru_vmem_tb_op(interpret=False)
    B_tpu = 256
    exp = export.export(
        jax.jit(
            lambda xg, wh, bx, bh, el, dh: jax.grad(
                lambda *a: jnp.sum(_f32(gru_tb_tpu(*a)) * _f32(dh)), argnums=(0, 1, 2, 3)
            )(xg, wh, bx, bh, el)
        ),
        platforms=("tpu",),
    )(
        jax.ShapeDtypeStruct((72, B_tpu, 384), jnp.bfloat16),
        jax.ShapeDtypeStruct((128, 384), jnp.float32),
        jax.ShapeDtypeStruct((384,), jnp.float32),
        jax.ShapeDtypeStruct((384,), jnp.float32),
        jax.ShapeDtypeStruct((B_tpu,), jnp.int32),
        jax.ShapeDtypeStruct((72, B_tpu, 128), jnp.bfloat16),
    )
    assert len(exp.mlir_module()) > 1000
    print(
        "[PASS] K2_v3 Recurrence (bt<=256, chunked dwh, BF16 dH, B=1/16, detect_races + TPU MLIR)"
    )


def test_event_gru_fused_vmem_exact_fp32_all_grads() -> None:
    eg_params = _make_eg_params(seed=17)
    rng = np.random.default_rng(401)
    B = 16
    ev = _make_rich_events(rng, B)
    el = jnp.asarray([0, 10, 1, 2, 4, 5, 7, 8, 9, 15, 16, 31, 32, 47, 71, 72], dtype=jnp.int32)
    dy = jnp.asarray(rng.normal(0.0, 0.2, (B, 39, 384)).astype(np.float32))

    y_ref = _ref_event_gru_pure_fp32(eg_params, ev, el)
    y_fus = event_gru_fused_vmem(eg_params, ev, el, fp32_matmul=True, interpret=True)
    f_abs = _max_abs(y_ref, y_fus)
    f_rel = _rel(y_ref, y_fus)
    assert f_abs < 1e-5 and f_rel < 1e-5, f"FP32 fused fwd mismatch: abs={f_abs}, rel={f_rel}"
    assert float(jnp.max(jnp.abs(y_fus[0]))) == 0.0, "ev_len==0 must output exact 0"

    gr = jax.grad(lambda p: jnp.sum(_ref_event_gru_pure_fp32(p, ev, el) * dy))(eg_params)
    gf = jax.grad(
        lambda p: jnp.sum(event_gru_fused_vmem(p, ev, el, fp32_matmul=True, interpret=True) * dy)
    )(eg_params)
    worst_abs = 0.0
    worst_rel = 0.0
    for k in _EG_KEYS:
        ma = _max_abs(gr[k], gf[k])
        rl = _rel(gr[k], gf[k])
        worst_abs = max(worst_abs, ma)
        worst_rel = max(worst_rel, rl)
        assert ma < 1e-5 and rl < 1e-5, f"FP32 fused grad {k} mismatch: abs={ma}, rel={rl}"
    print(
        f"[PASS] event_gru_fused_vmem FP32 exact VJP (all 10 grads, detect_races=True: "
        f"fwd_abs={f_abs:.2e}, fwd_rel={f_rel:.2e}, grad_abs={worst_abs:.2e}, grad_rel={worst_rel:.2e})"
    )
