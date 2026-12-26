"""Wave-7 Rank 3 & Rank 4 unit & parity test suite (Event-GRU VMEM + Compact/SC EditScorer).

Run strictly with JAX_PLATFORMS=cpu so local RTX 5070 GPU is never touched:
    JAX_PLATFORMS=cpu PYTHONPATH=hydra3_tpu python3 hydra3_tpu/tests/test_wave7_gru_edit.py
    JAX_PLATFORMS=cpu pytest hydra3_tpu/tests/test_wave7_gru_edit.py hydra3_tpu/tests/test_tier2_pallas.py
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import V72ModelConfig
from hydra3_tpu.kernels.edit_scorer_sc import (
    _sc_gather_rows_impl,
    _sc_scatter_add_rows_impl,
    edit_scorer_all_k,
    edit_scorer_chosen,
    edit_scorer_compact,
    has_sparsecore,
    is_sparsecore_available,
    make_edit_scorer_ops,
)
from hydra3_tpu.kernels.event_gru_vmem import (
    _choose_bt,
    _choose_fused_bt,
    event_gru_fused_vmem,
    make_event_gru_fused_vmem_op,
    make_event_gru_vmem_tb_op,
)
from hydra3_tpu.kernels.stem_pack_3g_vmem import stem_pack_3g_vmem
from hydra3_tpu.model import (
    _bf16,
    _decode_edit_desc,
    _f32,
    _tile37_to_face,
    edit_scorer_chosen_forward,
    edit_scorer_forward,
    event_gru_forward,
)
from hydra3_tpu.safetensors_io import init_model_params
from jax import export, lax

_EG_KEYS = (
    "event_gru.emb_table",
    "event_gru.dw1_w",
    "event_gru.dw1_b",
    "event_gru.dw2_w",
    "event_gru.dw2_b",
    "event_gru.gru_wx",
    "event_gru.gru_wh",
    "event_gru.gru_bx",
    "event_gru.gru_bh",
    "event_gru.w_out_proj",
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


# Test 1: Upgraded K2_v3 Recurrence (bt <= 256, chunked dwh, BF16 dH, MLIR)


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


# Test 2: event_gru_fused_vmem Exact FP32 VJP Parity (All 10 Param Grads)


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


# Test 3: event_gru_fused_vmem Production BF16 (B=16 & B=256, save_cache, MLIR)


def test_event_gru_fused_vmem_bf16_b16_b256_and_mlir() -> None:
    eg_params = _make_eg_params(seed=23)
    rng = np.random.default_rng(501)

    for B in (16, 256):
        ev = _make_rich_events(rng, B)
        if B == 16:
            el = jnp.asarray(
                [0, 12, 1, 2, 4, 5, 7, 8, 9, 15, 16, 31, 32, 47, 71, 72], dtype=jnp.int32
            )
        else:
            el_np = rng.integers(0, 73, size=(B,), dtype=np.int32)
            el_np[0] = 0
            el_np[1] = 12
            el_np[2] = 72
            el = jnp.asarray(el_np)
        dy = jnp.asarray(rng.normal(0.0, 0.2, (B, 39, 384)).astype(np.float32), dtype=jnp.bfloat16)

        y_ref = event_gru_forward(eg_params, ev, el)
        y_fus = event_gru_fused_vmem(eg_params, ev, el, interpret=True)
        f_abs = _max_abs(y_ref, y_fus)
        f_rel = _rel(y_ref, y_fus)
        assert f_abs < 1e-3 and f_rel < 1e-3, (
            f"BF16 fused B={B} fwd mismatch: abs={f_abs}, rel={f_rel}"
        )
        assert float(jnp.max(jnp.abs(_f32(y_fus[0])))) == 0.0, (
            f"B={B} ev_len==0 must output exact 0"
        )

        # Verify save_cache=True returns identical output + [72, B, 128] bf16 h_all_tb
        if B == 16:
            y_sc, cache = event_gru_fused_vmem(eg_params, ev, el, save_cache=True, interpret=True)
            assert _max_abs(y_fus, y_sc) == 0.0
            assert (
                cache["h_all_tb"].shape == (72, B, 128) and cache["h_all_tb"].dtype == jnp.bfloat16
            )
            assert float(jnp.max(jnp.abs(_f32(cache["h_all_tb"][:, 0, :])))) == 0.0

        # Verify all 10 parameter gradients + d_out on mean loss
        gr_bf = jax.grad(
            lambda p, _ev=ev, _el=el, _dy=dy: jnp.mean(
                _f32(event_gru_forward(p, _ev, _el)) * _f32(_dy)
            )
        )(eg_params)
        gr_f32 = jax.grad(
            lambda p, _ev=ev, _el=el, _dy=dy: jnp.mean(
                _f32(event_gru_forward(p, _ev, _el, gru_fp32_matmul=True)) * _f32(_dy)
            )
        )(eg_params)
        gf = jax.grad(
            lambda p, _ev=ev, _el=el, _dy=dy: jnp.mean(
                _f32(event_gru_fused_vmem(p, _ev, _el, interpret=True)) * _f32(_dy)
            )
        )(eg_params)

        worst_abs_bf = max(_max_abs(gr_bf[k], gf[k]) for k in _EG_KEYS)
        worst_rel_f32 = max(_rel(gr_f32[k], gf[k]) for k in _EG_KEYS)
        worst_rel_bf = max(_rel(gr_bf[k], gf[k]) for k in _EG_KEYS)
        assert worst_abs_bf < 1e-3, f"B={B} grad max_abs={worst_abs_bf}"
        assert worst_rel_f32 < 5e-3, f"B={B} grad rel vs fp32 ref={worst_rel_f32}"
        assert worst_rel_bf < 1.5e-2, f"B={B} grad rel vs bf16 xla ref={worst_rel_bf}"
        print(
            f"[PASS] event_gru_fused_vmem BF16 B={B} (detect_races=True: "
            f"fwd_abs={f_abs:.2e}, fwd_rel={f_rel:.2e}, grad_abs={worst_abs_bf:.2e}, "
            f"grad_rel_vs_f32={worst_rel_f32:.2e}, grad_rel_vs_bf16={worst_rel_bf:.2e})"
        )

    # Verify offline TPU Mosaic MLIR lowering (inference + training fwd/bwd at B=256, bt=256)
    op_tpu = make_event_gru_fused_vmem_op(interpret=False)
    p_specs = {k: jax.ShapeDtypeStruct(v.shape, v.dtype) for k, v in eg_params.items()}
    ev_s = jax.ShapeDtypeStruct((256, 72), jnp.uint32)
    el_s = jax.ShapeDtypeStruct((256,), jnp.int32)
    dy_s = jax.ShapeDtypeStruct((256, 39, 384), jnp.bfloat16)
    exp_inf = export.export(
        jax.jit(lambda p, ev, el: event_gru_fused_vmem(p, ev, el, op=op_tpu)), platforms=("tpu",)
    )(p_specs, ev_s, el_s)
    exp_trn = export.export(
        jax.jit(
            lambda p, ev, el, dy: jax.grad(
                lambda pp: jnp.sum(_f32(event_gru_fused_vmem(pp, ev, el, op=op_tpu)) * _f32(dy))
            )(p)
        ),
        platforms=("tpu",),
    )(p_specs, ev_s, el_s, dy_s)
    assert len(exp_inf.mlir_module()) > 1000 and len(exp_trn.mlir_module()) > 1000
    print(
        f"[PASS] event_gru_fused_vmem TPU Mosaic MLIR lowering "
        f"(inf={len(exp_inf.mlir_module())}B, train_fwd_bwd={len(exp_trn.mlir_module())}B)"
    )


# Test 3B: event_gru_fused_vmem Small-Batch Tail Tiles (bt=32 / bt=64, retro, stem_pack_3g, MLIR)


def test_event_gru_fused_vmem_small_bt_32_64() -> None:
    # 1. Exact tile-size selection and b_pad idempotency across all search/train batch sizes
    expected_tiles = (
        (16, 384, False, (32, 32)),
        (24, 384, False, (32, 32)),
        (32, 384, False, (32, 32)),
        (48, 384, False, (64, 64)),
        (64, 384, False, (64, 64)),
        (96, 384, False, (128, 128)),
        (128, 384, False, (128, 128)),
        (192, 384, False, (256, 256)),
        (256, 384, False, (256, 256)),
        (256, 512, False, (256, 256)),
        (256, 640, False, (128, 256)),
        (24, 384, True, (32, 32)),
        (48, 384, True, (64, 64)),
        (96, 384, True, (128, 128)),
        (256, 384, True, (128, 256)),
    )
    for b_sz, w_dim, fp32_m, exp_bt_pad in expected_tiles:
        got = _choose_fused_bt(b_sz, w_dim, fp32_matmul=fp32_m)
        assert got == exp_bt_pad, f"B={b_sz} W={w_dim} fp32={fp32_m}: got {got} != {exp_bt_pad}"
        assert _choose_fused_bt(got[1], w_dim, fp32_matmul=fp32_m) == got, (
            f"_choose_fused_bt not idempotent on b_pad={got[1]}"
        )

    # 2. Fast CPU interpret=True Fwd+Bwd parity on B=24 (bt=32) & B=48 (bt=64), retro=False/True
    eg_params = _make_eg_params(seed=37)
    rng = np.random.default_rng(601)

    for B, exp_bt in ((24, 32), (48, 64)):
        ev = _make_rich_events(rng, B)
        el_np = rng.integers(0, 9, size=(B,), dtype=np.int32)
        el_np[0] = 0
        el_np[1] = 8
        el_np[2] = 12 if B == 24 else 8  # B=24 exercises 2 active chunks (t_base > 0 in Bwd)
        el = jnp.asarray(el_np)
        dy = jnp.asarray(rng.normal(0.0, 0.2, (B, 39, 384)).astype(np.float32), dtype=jnp.bfloat16)

        y_fus_std = None
        for retro in (False, True):

            def _ref_loss(p, _ev=ev, _el=el, _dy=dy, _r=retro):
                y = event_gru_forward(p, _ev, _el, gru_fp32_matmul=True, retro_event_pool=_r)
                return jnp.mean(_f32(y) * _f32(_dy)), y

            def _fus_loss(p, _ev=ev, _el=el, _dy=dy, _r=retro):
                y = event_gru_fused_vmem(p, _ev, _el, interpret=True, retro_event_pool=_r)
                return jnp.mean(_f32(y) * _f32(_dy)), y

            (_, y_ref), gr = jax.jit(jax.value_and_grad(_ref_loss, has_aux=True))(eg_params)
            (_, y_fus), gf = jax.jit(jax.value_and_grad(_fus_loss, has_aux=True))(eg_params)
            if not retro:
                y_fus_std = y_fus
            f_abs = _max_abs(y_ref, y_fus)
            f_rel = _rel(y_ref, y_fus)
            assert f_abs < 1.5e-2 and f_rel < 5e-3, (
                f"Small-bt B={B} bt={exp_bt} retro={retro} fwd: abs={f_abs}, rel={f_rel}"
            )
            assert float(jnp.max(jnp.abs(_f32(y_fus[0])))) == 0.0

            worst_rel = max(
                _rel(gr[k], gf[k]) for k in _EG_KEYS if float(jnp.linalg.norm(_f32(gr[k]))) > 1e-6
            )
            assert worst_rel < 1e-2, (
                f"Small-bt B={B} bt={exp_bt} retro={retro} grad rel={worst_rel}"
            )

        # Verify return_padded_40=True shape (bt, 40, 384) and bit-exact match with [B, 39, 384]
        y_p40 = jax.jit(
            lambda p, _ev=ev, _el=el: event_gru_fused_vmem(
                p, _ev, _el, interpret=True, return_padded_40=True, retro_event_pool=False
            )
        )(eg_params)
        assert y_p40.shape == (exp_bt, 40, 384), f"Expected ({exp_bt}, 40, 384), got {y_p40.shape}"
        assert y_fus_std is not None and _max_abs(y_p40[:B, :39, :], y_fus_std) == 0.0

    # 3. Offline TPU Mosaic MLIR lowering across B in (24, 48, 64, 96) + stem_pack_3g handoff
    cfg_14m = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    full_params = init_model_params(cfg_14m, seed=43)
    p_specs = {k: jax.ShapeDtypeStruct(v.shape, v.dtype) for k, v in eg_params.items()}
    stem_specs = {
        k: jax.ShapeDtypeStruct(full_params[k].shape, full_params[k].dtype)
        for k in ("stem.w", "stem.pos_emb", "stem.gamma")
    }
    full_specs = {**p_specs, **stem_specs}

    for retro in (False, True):
        op_tpu = make_event_gru_fused_vmem_op(interpret=False, retro_event_pool=retro)
        for b_tpu in (24, 48):
            ev_s = jax.ShapeDtypeStruct((b_tpu, 72), jnp.uint32)
            el_s = jax.ShapeDtypeStruct((b_tpu,), jnp.int32)
            dy_s = jax.ShapeDtypeStruct((b_tpu, 39, 384), jnp.bfloat16)
            if not retro:
                exp_i = export.export(
                    jax.jit(
                        lambda p, ev, el, _op=op_tpu: event_gru_fused_vmem(
                            p, ev, el, op=_op, retro_event_pool=False
                        )
                    ),
                    platforms=("tpu",),
                )(p_specs, ev_s, el_s)
                assert len(exp_i.mlir_module()) > 1000
            exp_g = export.export(
                jax.jit(
                    lambda p, ev, el, dy, _op=op_tpu, _r=retro: jax.grad(
                        lambda pp: jnp.sum(
                            _f32(event_gru_fused_vmem(pp, ev, el, op=_op, retro_event_pool=_r))
                            * _f32(dy)
                        )
                    )(p)
                ),
                platforms=("tpu",),
            )(p_specs, ev_s, el_s, dy_s)
            assert len(exp_g.mlir_module()) > 1000

    # Verify padded_40 -> stem_pack_3g_vmem Fwd+Bwd MLIR at B=24 (bt=32), B=64 (bt=64), B=96 (bt=128)
    op_p40 = make_event_gru_fused_vmem_op(interpret=False, return_padded_40=True)
    for b_tpu in (24, 64, 96):
        tok_s = jax.ShapeDtypeStruct((b_tpu, 39, 128), jnp.bfloat16)
        ev_s = jax.ShapeDtypeStruct((b_tpu, 72), jnp.uint32)
        el_s = jax.ShapeDtypeStruct((b_tpu,), jnp.int32)
        exp_chain = export.export(
            jax.jit(
                lambda p, tok, ev, el: jax.grad(
                    lambda pp: jnp.sum(
                        _f32(
                            stem_pack_3g_vmem(
                                pp,
                                cfg_14m,
                                tok,
                                event_gru_fused_vmem(pp, ev, el, op=op_p40, return_padded_40=True),
                            )[0]
                        )
                    )
                )(p)
            ),
            platforms=("tpu",),
        )(full_specs, tok_s, ev_s, el_s)
        assert len(exp_chain.mlir_module()) > 1000

    print(
        "[PASS] event_gru_fused_vmem small-batch bt=32/64 "
        "(B=24/48 retro=F/T interpret parity + B=24/48/64/96 & stem_pack_3g TPU MLIR)"
    )


# Test 4: edit_scorer_compact (FP32 & BF16, Actor & PrivQ, Overflow Fallback)


def test_edit_scorer_compact_fp32_bf16_and_overflow() -> None:
    assert has_sparsecore is False
    assert is_sparsecore_available() is False
    ops = make_edit_scorer_ops(compact_mult=16)
    assert "edit_scorer_all_k" in ops and "edit_scorer_chosen" in ops

    rng = np.random.default_rng(701)
    B = 24
    enc_f32 = jnp.asarray(rng.normal(0.0, 0.5, (B, 39, 384)).astype(np.float32))
    enc_bf16 = _bf16(enc_f32)

    for is_priv, emit_reg in ((False, False), (True, True)):
        cfg, sc_params, sc_keys = _make_scorer_params(is_priv=is_priv, seed=31 if is_priv else 19)

        # Case A: Compact regime (total_legal <= 16*B, with lc=0, lc=1, non-contiguous offsets)
        lcs_c = rng.integers(0, 18, size=(B,), dtype=np.int32)
        lcs_c[0] = 0
        lcs_c[7] = 0
        lcs_c[13] = 1
        assert int(np.sum(lcs_c)) <= 16 * B
        desc_c, gid_c, offs_c, lcs_c_j = _make_edit_batch(rng, B, lcs_c, non_contiguous=True)

        # Case B: Overflow fallback regime (total_legal > 16*B -> triggers lax.cond -> M_full=32*B!)
        lcs_o = rng.integers(24, 31, size=(B,), dtype=np.int32)
        assert int(np.sum(lcs_o)) > 16 * B
        desc_o, gid_o, offs_o, lcs_o_j = _make_edit_batch(rng, B, lcs_o, non_contiguous=False)

        for tag, (desc, gid, offs, lcs) in (
            ("compact", (desc_c, gid_c, offs_c, lcs_c_j)),
            ("overflow", (desc_o, gid_o, offs_o, lcs_o_j)),
        ):
            for ret_bk in (True, False):
                # 1. Pure FP32 Fwd + Bwd (all scorer param grads + d_h_tokens): max_abs < 1e-5
                r32 = _ref_edit_scorer_pure_fp32(
                    sc_params,
                    cfg,
                    enc_f32,
                    desc,
                    offs,
                    lcs,
                    return_dense_bk=ret_bk,
                    emit_regret_head=emit_reg,
                )
                c32 = edit_scorer_compact(
                    sc_params,
                    cfg,
                    enc_f32,
                    desc,
                    gid,
                    cand_offsets=offs,
                    legal_counts=lcs,
                    return_dense_bk=ret_bk,
                    emit_regret_head=emit_reg,
                    fp32_matmul=True,
                )
                f32_abs = max(_max_abs(a, b) for a, b in zip(r32, c32) if a is not None)
                assert f32_abs < 1e-5, f"FP32 {tag} priv={is_priv} bk={ret_bk} fwd_abs={f32_abs}"

                def _loss32(out):
                    a, q, rg = out
                    w_a = jnp.sin(jnp.arange(a.size, dtype=jnp.float32).reshape(a.shape))
                    s = jnp.mean(a * w_a)
                    if q is not None:
                        w_q = jnp.cos(jnp.arange(q.size, dtype=jnp.float32).reshape(q.shape))
                        s = s + jnp.mean(q * w_q)
                    if rg is not None:
                        s = s + 0.3 * jnp.mean(rg * w_a)
                    return s

                gr32 = jax.grad(
                    lambda p, e, _cfg=cfg, _desc=desc, _offs=offs, _lcs=lcs, _ret_bk=ret_bk, _emit_reg=emit_reg: (
                        _loss32(
                            _ref_edit_scorer_pure_fp32(
                                p,
                                _cfg,
                                e,
                                _desc,
                                _offs,
                                _lcs,
                                return_dense_bk=_ret_bk,
                                emit_regret_head=_emit_reg,
                            )
                        )
                    ),
                    argnums=(0, 1),
                )(sc_params, enc_f32)
                gc32 = jax.grad(
                    lambda p, e, _cfg=cfg, _desc=desc, _gid=gid, _offs=offs, _lcs=lcs, _ret_bk=ret_bk, _emit_reg=emit_reg: (
                        _loss32(
                            edit_scorer_compact(
                                p,
                                _cfg,
                                e,
                                _desc,
                                _gid,
                                cand_offsets=_offs,
                                legal_counts=_lcs,
                                return_dense_bk=_ret_bk,
                                emit_regret_head=_emit_reg,
                                fp32_matmul=True,
                            )
                        )
                    ),
                    argnums=(0, 1),
                )(sc_params, enc_f32)
                gp32 = max(_max_abs(gr32[0][k], gc32[0][k]) for k in sc_keys)
                ge32 = _max_abs(gr32[1], gc32[1])
                assert gp32 < 1e-5 and ge32 < 1e-5, (
                    f"FP32 {tag} priv={is_priv} bk={ret_bk} gp={gp32}, ge={ge32}"
                )

                # 2. Production BF16 Fwd + Bwd vs model.edit_scorer_forward: max_abs < 1e-3
                rbf = edit_scorer_forward(
                    sc_params,
                    cfg,
                    enc_bf16,
                    desc,
                    gid,
                    cand_offsets=offs,
                    legal_counts=lcs,
                    return_dense_bk=ret_bk,
                    emit_regret_head=emit_reg,
                )
                cbf = edit_scorer_all_k(
                    sc_params,
                    cfg,
                    enc_bf16,
                    desc,
                    gid,
                    cand_offsets=offs,
                    legal_counts=lcs,
                    return_dense_bk=ret_bk,
                    emit_regret_head=emit_reg,
                )
                fbf_abs = max(_max_abs(a, b) for a, b in zip(rbf, cbf) if a is not None)
                assert fbf_abs < 1e-5, f"BF16 {tag} priv={is_priv} bk={ret_bk} fwd_abs={fbf_abs}"

                grbf = jax.grad(
                    lambda p, e, _cfg=cfg, _desc=desc, _gid=gid, _offs=offs, _lcs=lcs, _ret_bk=ret_bk, _emit_reg=emit_reg: (
                        _loss32(
                            edit_scorer_forward(
                                p,
                                _cfg,
                                e,
                                _desc,
                                _gid,
                                cand_offsets=_offs,
                                legal_counts=_lcs,
                                return_dense_bk=_ret_bk,
                                emit_regret_head=_emit_reg,
                            )
                        )
                    ),
                    argnums=(0, 1),
                )(sc_params, enc_bf16)
                gcbf = jax.grad(
                    lambda p, e, _cfg=cfg, _desc=desc, _gid=gid, _offs=offs, _lcs=lcs, _ret_bk=ret_bk, _emit_reg=emit_reg: (
                        _loss32(
                            edit_scorer_all_k(
                                p,
                                _cfg,
                                e,
                                _desc,
                                _gid,
                                cand_offsets=_offs,
                                legal_counts=_lcs,
                                return_dense_bk=_ret_bk,
                                emit_regret_head=_emit_reg,
                            )
                        )
                    ),
                    argnums=(0, 1),
                )(sc_params, enc_bf16)
                gpbf = max(_max_abs(grbf[0][k], gcbf[0][k]) for k in sc_keys)
                gebf = _max_abs(grbf[1], gcbf[1])
                assert gpbf < 1e-3 and gebf < 1e-3, (
                    f"BF16 {tag} priv={is_priv} bk={ret_bk} gp={gpbf}, ge={gebf}"
                )

        # 3. Ragged fallback (cand_offsets=None, legal_counts=None)
        r_rag = edit_scorer_forward(
            sc_params, cfg, enc_bf16, desc_c, gid_c, emit_regret_head=emit_reg
        )
        c_rag = edit_scorer_all_k(
            sc_params, cfg, enc_bf16, desc_c, gid_c, emit_regret_head=emit_reg
        )
        rag_abs = max(_max_abs(a, b) for a, b in zip(r_rag, c_rag) if a is not None)
        assert rag_abs < 1e-5, f"Ragged fallback priv={is_priv} fwd_abs={rag_abs}"

        print(
            f"[PASS] edit_scorer_compact priv={is_priv} (compact + overflow>{16 * B} + ragged: "
            f"FP32 fwd={f32_abs:.2e} gp={gp32:.2e} ge={ge32:.2e}; "
            f"BF16 fwd={fbf_abs:.2e} gp={gpbf:.2e} ge={gebf:.2e})"
        )


# Test 5: edit_scorer_chosen (Actor & PrivQ) + TPU v6e SparseCore MLIR Lowering


def test_edit_scorer_chosen_and_sparsecore_mlir() -> None:
    rng = np.random.default_rng(901)
    B = 24
    enc_bf16 = jnp.asarray(
        rng.normal(0.0, 0.5, (B, 39, 384)).astype(np.float32), dtype=jnp.bfloat16
    )
    lcs = np.ones(B, dtype=np.int32)
    desc_tc, _, _, _ = _make_edit_batch(rng, B, lcs)
    ch_desc = desc_tc[:B]  # [B, 16]

    for is_priv, emit_reg in ((False, False), (True, True)):
        cfg, sc_params, sc_keys = _make_scorer_params(is_priv=is_priv, seed=41 if is_priv else 29)
        r_ch = edit_scorer_chosen_forward(
            sc_params, cfg, enc_bf16, ch_desc, emit_regret_head=emit_reg
        )
        c_ch = edit_scorer_chosen(sc_params, cfg, enc_bf16, ch_desc, emit_regret_head=emit_reg)
        c_ch_3d = edit_scorer_chosen(
            sc_params, cfg, enc_bf16, ch_desc[:, None, :], emit_regret_head=emit_reg
        )

        f_abs = max(_max_abs(a, b) for a, b in zip(r_ch, c_ch) if a is not None)
        assert f_abs < 1e-5, f"edit_scorer_chosen priv={is_priv} fwd_abs={f_abs}"
        assert c_ch_3d[0].shape == (B, 1) and _max_abs(c_ch[0], c_ch_3d[0][:, 0]) == 0.0

        def _loss_ch(fn, p, e, _cfg=cfg, _emit_reg=emit_reg):
            a, q, rg = fn(p, _cfg, e, ch_desc, emit_regret_head=_emit_reg)
            s = jnp.mean(a * jnp.sin(jnp.arange(B, dtype=jnp.float32)))
            if q is not None:
                s = s + jnp.mean(q * jnp.cos(jnp.arange(B * 4, dtype=jnp.float32).reshape(B, 4)))
            if rg is not None:
                s = s + 0.3 * jnp.mean(rg)
            return s

        gr = jax.grad(
            lambda p, e, _loss=_loss_ch: _loss(edit_scorer_chosen_forward, p, e), argnums=(0, 1)
        )(sc_params, enc_bf16)
        gc = jax.grad(lambda p, e, _loss=_loss_ch: _loss(edit_scorer_chosen, p, e), argnums=(0, 1))(
            sc_params, enc_bf16
        )
        gp = max(_max_abs(gr[0][k], gc[0][k]) for k in sc_keys)
        ge = _max_abs(gr[1], gc[1])
        assert gp < 2e-3 and ge < 1e-3, f"edit_scorer_chosen priv={is_priv} gp={gp}, ge={ge}"
        print(
            f"[PASS] edit_scorer_chosen priv={is_priv} (fwd_abs={f_abs:.2e}, gp={gp:.2e}, ge={ge:.2e})"
        )

    # Verify offline TPU v6e SparseCore MLIR lowering for both gather and atomic scatter-add!
    from jax._src import mesh as jax_mesh

    dev = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    mesh = jax.sharding.AbstractMesh(
        (1,), ("x",), axis_types=(jax.sharding.AxisType.Auto,), abstract_device=dev
    )
    with jax.sharding.use_abstract_mesh(mesh):
        eg = export.export(
            jax.jit(lambda t, i, m: _sc_gather_rows_impl(t, i, m, num_cores=2, num_subcores=16)),
            platforms=("tpu",),
        )(
            jax.ShapeDtypeStruct((2048 * 34, 384), jnp.bfloat16),
            jax.ShapeDtypeStruct((32768,), jnp.int32),
            jax.ShapeDtypeStruct((32768,), jnp.bool_),
        )
        es = export.export(
            jax.jit(
                lambda d, i, m: _sc_scatter_add_rows_impl(
                    d, i, m, 2048 * 34, num_cores=2, num_subcores=16
                )
            ),
            platforms=("tpu",),
        )(
            jax.ShapeDtypeStruct((32768, 384), jnp.float32),
            jax.ShapeDtypeStruct((32768,), jnp.int32),
            jax.ShapeDtypeStruct((32768,), jnp.bool_),
        )
    assert len(eg.mlir_module()) > 1000 and len(es.mlir_module()) > 1000
    print(
        f"[PASS] TPU v6e SparseCore MLIR lowering "
        f"(gather={len(eg.mlir_module())}B, atomic_scatter_add={len(es.mlir_module())}B)"
    )


if __name__ == "__main__":
    test_k2_v3_recurrence_bt256_chunked_dwh_and_mlir()
    test_event_gru_fused_vmem_exact_fp32_all_grads()
    test_event_gru_fused_vmem_bf16_b16_b256_and_mlir()
    test_event_gru_fused_vmem_small_bt_32_64()
    test_edit_scorer_compact_fp32_bf16_and_overflow()
    test_edit_scorer_chosen_and_sparsecore_mlir()
    print("ALL HYDRA3_TPU WAVE-7 EVENT-GRU & EDITSCORER TESTS PASSED!")
