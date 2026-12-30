from __future__ import annotations

import math
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..safetensors_io import ParamsDict
from ._core import (
    _FACE37_IS_RED_NP,
    _FACE37_TO_TOK34_NP,
    _SB_MEAN_ZONE_15X128_NP,
    BNET_BLOCKS,
    BNET_CTX_DIM,
    BNET_FACES37,
    BNET_NOT_TENPAI,
    BNET_WAIT_CLASSES,
    BNET_ZONES,
    BNetV73Config,
    BNetV73TrainState,
    _bf16,
    _f32,
    _linear_bf16,
    _linear_bf16_f32,
    _masked_log_softmax,
)


def expected_bnet_v73_specs(cfg: BNetV73Config) -> dict[str, tuple[int, ...]]:
    """Return ordered `{key: shape}` parameter specification for B-Net v7.3."""
    if cfg.n_blocks != BNET_BLOCKS:
        raise ValueError(f"B-Net v7.3 requires n_blocks={BNET_BLOCKS}, got {cfg.n_blocks}")
    D, E, F, R, WE = cfg.d_model, cfg.enc_dim, cfg.ffn_dim, cfg.wait_rank, cfg.wait_emb_dim
    specs: dict[str, tuple[int, ...]] = {
        "bnet.enc_proj": (D, E),
        "bnet.ctx_proj": (D, BNET_CTX_DIM),
        "bnet.blk_pos": (BNET_BLOCKS, D),
    }
    for l in range(cfg.n_layers):
        pre = f"bnet.l{l}."
        specs[pre + "ln1_g"] = (D,)
        specs[pre + "wqkv"] = (3 * D, D)
        specs[pre + "wo"] = (D, D)
        specs[pre + "ln2_g"] = (D,)
        specs[pre + "wup"] = (2 * F, D)
        specs[pre + "wdown"] = (D, F)
    specs.update({"bnet.lnf_g": (D,), "bnet.wout": (16, D), "bnet.bout": (16,)})
    if cfg.enable_seat_face_res:
        specs.update(
            {"bnet.sf_ws": (cfg.sf_rank, E), "bnet.sf_wt": (cfg.sf_rank, E), "bnet.sf_bred": (8,)}
        )
    specs.update(
        {
            "bnet.wait.w_tile": (R, E),
            "bnet.wait.w_zone": (R, E),
            "bnet.wait.w_not_tenpai": (3, E),
            "bnet.wait.b_not_tenpai": (3,),
            "bnet.wait.b_face": (3, 34),
            "bnet.wait.b2_alpha": (3,),
            "bnet.wait.prev_emb": (BNET_WAIT_CLASSES, WE),
            "bnet.wait.w_step1": (R, WE),
            "bnet.wait.w_step2": (R, 2 * WE),
            "bnet.wait.w_nt_cond": (2, WE),
            "bnet.wait.w_pair_face": (BNET_WAIT_CLASSES, BNET_WAIT_CLASSES),
        }
    )
    return specs


def init_bnet_v73_params(cfg: BNetV73Config, seed: int = 73000) -> ParamsDict:
    """Initialize FP32 master parameters for B-Net v7.3 matching `v72_bnet.cu` scaling."""
    rng = np.random.default_rng(int(seed))
    rs = 1.0 / math.sqrt(2.0 * float(cfg.n_layers))
    zero_keys = {
        "bnet.bout",
        "bnet.sf_bred",
        "bnet.wait.b_not_tenpai",
        "bnet.wait.b_face",
        "bnet.wait.w_pair_face",
    }
    out: ParamsDict = {}
    for key, shape in expected_bnet_v73_specs(cfg).items():
        if key.endswith((".ln1_g", ".ln2_g", ".lnf_g")) or key == "bnet.wait.b2_alpha":
            arr = np.ones(shape, dtype=np.float32)
        elif key in zero_keys:
            arr = np.zeros(shape, dtype=np.float32)
        elif key in ("bnet.blk_pos", "bnet.wait.prev_emb"):
            arr = rng.normal(0.0, 0.02, size=shape).astype(np.float32)
        elif key.endswith(".wo"):
            arr = rng.normal(0.0, rs / math.sqrt(float(cfg.d_model)), size=shape).astype(np.float32)
        elif key.endswith(".wdown"):
            arr = rng.normal(0.0, rs / math.sqrt(float(cfg.ffn_dim)), size=shape).astype(np.float32)
        elif key in ("bnet.sf_ws", "bnet.sf_wt"):
            arr = rng.normal(0.0, 0.5 / math.sqrt(float(cfg.enc_dim)), size=shape).astype(
                np.float32
            )
        else:
            arr = rng.normal(0.0, 1.0 / math.sqrt(float(shape[-1])), size=shape).astype(np.float32)
        out[key] = jnp.asarray(arr, dtype=jnp.float32)
    return out


def init_bnet_v73_train_state(cfg: BNetV73Config, seed: int = 73000) -> BNetV73TrainState:
    """Create initial AdamW + EMA state for B-Net v7.3."""
    params = init_bnet_v73_params(cfg, seed=seed)
    zeros = {k: jnp.zeros_like(v, dtype=jnp.float32) for k, v in params.items()}
    return BNetV73TrainState(
        params=params, ema_params=params, adam_m=zeros, adam_v=zeros, step=jnp.int32(0)
    )


def _apply_cond_dropout(
    enc_final: jax.Array, drop_p: float, rng_key: jax.Array | None, is_training: bool
) -> jax.Array:
    enc = lax.stop_gradient(_bf16(enc_final))
    if (not is_training) or drop_p <= 0.0 or rng_key is None:
        return enc
    keep_p = 1.0 - float(drop_p)
    if keep_p <= 0.0:
        return jnp.zeros_like(enc)
    # Use XLA hardware RBG u16 compare (single fused VPU op on TPU vs software threefry while loop).
    seed_u32 = jax.random.bits(rng_key, shape=(), dtype=jnp.uint32)
    rbg_key = jax.random.key(seed_u32, impl="rbg")
    thresh = min(65535, max(1, round(keep_p * 65536.0)))
    mask = jax.random.bits(rbg_key, shape=enc.shape, dtype=jnp.uint16) < jnp.uint16(thresh)
    return jnp.where(mask, enc * jnp.bfloat16(1.0 / keep_p), jnp.bfloat16(0.0))


@partial(jax.custom_vjp, nondiff_argnums=(2,))
def _project_tiles_sb_f32(enc_sb: jax.Array, w_t: jax.Array, batch_b: int) -> jax.Array:
    """Zero-unpack BF16 MXU tile projection `enc_sb [n_sb, 128, E] @ w_t^T -> [B, 34, C]` f32."""
    tiles_sb = lax.dot_general(
        _bf16(enc_sb),
        _bf16(w_t),
        dimension_numbers=(((2,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    t_3g = jnp.stack(
        [tiles_sb[:, 0:34, :], tiles_sb[:, 39:73, :], tiles_sb[:, 78:112, :]], axis=1
    ).reshape(enc_sb.shape[0] * 3, 34, w_t.shape[0])
    return t_3g if t_3g.shape[0] == batch_b else t_3g[:batch_b]


def _project_tiles_sb_f32_fwd(
    enc_sb: jax.Array, w_t: jax.Array, batch_b: int
) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
    enc_bf = _bf16(enc_sb)
    out = _project_tiles_sb_f32(enc_bf, w_t, batch_b)
    return out, (enc_bf, jnp.empty((0,), dtype=w_t.dtype))


def _project_tiles_sb_f32_bwd(
    batch_b: int, res: tuple[jax.Array, jax.Array], g_out: jax.Array
) -> tuple[jax.Array, jax.Array]:
    enc_bf, w_dt = res
    n_sb = enc_bf.shape[0]
    c_dim = g_out.shape[-1]
    g_bf = _bf16(g_out)
    pad_b = n_sb * 3 - batch_b
    if pad_b > 0:
        g_bf = jnp.concatenate([g_bf, jnp.zeros((pad_b, 34, c_dim), dtype=jnp.bfloat16)], axis=0)
    g_3g = g_bf.reshape(n_sb, 3, 34, c_dim)
    z5 = jnp.zeros((n_sb, 5, c_dim), dtype=jnp.bfloat16)
    z16 = jnp.zeros((n_sb, 16, c_dim), dtype=jnp.bfloat16)
    g_sb = jnp.concatenate(
        [g_3g[:, 0, :, :], z5, g_3g[:, 1, :, :], z5, g_3g[:, 2, :, :], z16], axis=1
    )
    dw = lax.dot_general(
        g_sb,
        enc_bf,
        dimension_numbers=(((0, 1), (0, 1)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    return jnp.zeros_like(enc_bf), dw.astype(w_dt.dtype)


_project_tiles_sb_f32.defvjp(_project_tiles_sb_f32_fwd, _project_tiles_sb_f32_bwd)


def _compute_sf_residual(params: ParamsDict, cfg: BNetV73Config, enc_bf16: jax.Array) -> jax.Array:
    """Seat x Tile-Face rank-16 bilinear residual `[B, 4, 37]` f32 (`v72_bnet.cu:175-194`)."""
    B = enc_bf16.shape[0]
    if not cfg.enable_seat_face_res:
        return jnp.zeros((B, BNET_ZONES, BNET_FACES37), dtype=jnp.float32)
    seat_p = _linear_bf16_f32(enc_bf16[:, 35:39, :], params["bnet.sf_ws"])
    tile_p = _linear_bf16_f32(enc_bf16[:, 0:34, :], params["bnet.sf_wt"])[:, _FACE37_TO_TOK34_NP, :]
    dot = jnp.einsum("bzr,bfr->bzf", seat_p, tile_p)
    bred37 = _f32(params["bnet.sf_bred"]).reshape(BNET_ZONES, 2)[:, _FACE37_IS_RED_NP]
    return dot * jnp.float32(0.25) + bred37[None, :, :]


def _encode_bnet_conditioning(
    params: ParamsDict,
    cfg: BNetV73Config,
    enc_final: jax.Array,
    batch_b: int,
    b2_wait_logits: jax.Array | None,
    rng_key: jax.Array | None,
    is_training: bool,
) -> tuple[jax.Array, jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
    """Compute `(cond [B,D], sf_res [B,4,37], wait_cond)` from `[B,39,E]` or 3-game `enc_sb [n_sb,128,E]`."""
    r_w = cfg.wait_rank
    is_sb = enc_final.shape[1] == 128
    if is_sb:
        n_sb_use = (batch_b + 2) // 3
        if enc_final.shape[0] < n_sb_use:
            raise ValueError(
                f"enc_sb has {enc_final.shape[0]} superblocks, need >= {n_sb_use} for B={batch_b}"
            )
        enc_src = enc_final[:n_sb_use]
        enc_sb = _apply_cond_dropout(enc_src, cfg.cond_dropout, rng_key, is_training)
        g15 = jnp.asarray(_SB_MEAN_ZONE_15X128_NP, dtype=jnp.bfloat16)
        mz_15 = lax.dot_general(
            g15,
            enc_sb,
            dimension_numbers=(((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        e_dim = enc_sb.shape[-1]
        enc_sum = jnp.swapaxes(mz_15[0:3], 0, 1).reshape(n_sb_use * 3, e_dim)
        enc_mean_bf = _bf16(
            (enc_sum if n_sb_use * 3 == batch_b else enc_sum[:batch_b]) * jnp.float32(1.0 / 39.0)
        )
        zones_all = _bf16(jnp.swapaxes(mz_15[3:15], 0, 1)).reshape(n_sb_use * 3, BNET_ZONES, e_dim)
        enc_zones = zones_all if n_sb_use * 3 == batch_b else zones_all[:batch_b]
    else:
        enc_bf = _apply_cond_dropout(enc_final, cfg.cond_dropout, rng_key, is_training)
        enc_mean_bf = _bf16(jnp.mean(enc_bf, axis=1, dtype=jnp.float32))
        enc_zones = enc_bf[:, 35:39, :]
        enc_sb = enc_bf

    cond = _linear_bf16(enc_mean_bf, params["bnet.enc_proj"])
    if cfg.enable_seat_face_res:
        w_tile_all = jnp.concatenate([params["bnet.wait.w_tile"], params["bnet.sf_wt"]], axis=0)
        t_all = (
            _project_tiles_sb_f32(enc_sb, w_tile_all, batch_b)
            if is_sb
            else _linear_bf16_f32(enc_sb[:, 0:34, :], w_tile_all)
        )
        tile_q = t_all[:, :, :r_w]
        tile_p = t_all[:, :, r_w:][:, _FACE37_TO_TOK34_NP, :]
        w_zone_all = jnp.concatenate([params["bnet.wait.w_zone"], params["bnet.sf_ws"]], axis=0)
        z_all = _linear_bf16_f32(enc_zones, w_zone_all)
        zone_q = z_all[:, 0:3, :r_w]
        seat_p = z_all[:, :, r_w:]
        dot = jnp.einsum("bzr,bfr->bzf", seat_p, tile_p)
        bred37 = _f32(params["bnet.sf_bred"]).reshape(BNET_ZONES, 2)[:, _FACE37_IS_RED_NP]
        sf_res = dot * jnp.float32(0.25) + bred37[None, :, :]
    else:
        tile_q = (
            _project_tiles_sb_f32(enc_sb, params["bnet.wait.w_tile"], batch_b)
            if is_sb
            else _linear_bf16_f32(enc_sb[:, 0:34, :], params["bnet.wait.w_tile"])
        )
        zone_q = _linear_bf16_f32(enc_zones[:, 0:3, :], params["bnet.wait.w_zone"])
        sf_res = jnp.zeros((batch_b, BNET_ZONES, BNET_FACES37), dtype=jnp.float32)

    nt_base = (
        jnp.einsum("bze,ze->bz", _f32(enc_zones[:, 0:3, :]), _f32(params["bnet.wait.w_not_tenpai"]))
        + _f32(params["bnet.wait.b_not_tenpai"])[None, :]
    )
    b2_term = (
        jnp.zeros((batch_b, 3, 34), dtype=jnp.float32)
        if b2_wait_logits is None
        else lax.stop_gradient(_f32(b2_wait_logits))
        * _f32(params["bnet.wait.b2_alpha"])[None, :, None]
    )
    return cond, sf_res, (tile_q, zone_q, nt_base, b2_term)


def _riichi_wait_valid_mask(
    opp_riichi_z: jax.Array, genbutsu_z: jax.Array | None, exhausted: jax.Array | None
) -> jax.Array:
    """Return `[B, 35]` bool mask: for Riichi seats, hard-forbids `34` + genbutsu only (P1-10: keep Jigoku Tanki)."""
    del exhausted
    B = opp_riichi_z.shape[0]
    gb_bm = (
        jnp.zeros((34, B), dtype=jnp.bool_)
        if genbutsu_z is None
        else jnp.transpose(jnp.asarray(genbutsu_z, dtype=jnp.bool_), (1, 0))
    )
    fb1 = ~gb_bm
    valid34_bm = jnp.where(
        jnp.any(fb1, axis=0, keepdims=True), fb1, jnp.ones((34, B), dtype=jnp.bool_)
    )
    riichi_35_bm = jnp.concatenate([valid34_bm, jnp.zeros((1, B), dtype=jnp.bool_)], axis=0)
    out_bm = jnp.where(
        opp_riichi_z[None, :], riichi_35_bm, jnp.ones((BNET_WAIT_CLASSES, B), dtype=jnp.bool_)
    )
    return jnp.transpose(out_bm, (1, 0))


def _riichi_wait_valid_mask_3_bminor(
    opp_riichi_bm: jax.Array, genbutsu_mask: jax.Array | None
) -> jax.Array:
    """Batched `B`-minor `[3, 35, B]` bool valid mask for all 3 opponent seats (128-lane VPU ops)."""
    B = opp_riichi_bm.shape[1]
    gb_bm = (
        jnp.zeros((3, 34, B), dtype=jnp.bool_)
        if genbutsu_mask is None
        else jnp.transpose(jnp.asarray(genbutsu_mask, dtype=jnp.bool_), (1, 2, 0))
    )
    fb1 = ~gb_bm
    valid34_bm = jnp.where(
        jnp.any(fb1, axis=1, keepdims=True), fb1, jnp.ones((3, 34, B), dtype=jnp.bool_)
    )
    riichi_35_bm = jnp.concatenate([valid34_bm, jnp.zeros((3, 1, B), dtype=jnp.bool_)], axis=1)
    return jnp.where(
        opp_riichi_bm[:, None, :],
        riichi_35_bm,
        jnp.ones((3, BNET_WAIT_CLASSES, B), dtype=jnp.bool_),
    )


def _prepare_wait_cond(
    params: ParamsDict, enc_bf16: jax.Array, b2_wait_logits: jax.Array | None
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    B = enc_bf16.shape[0]
    tile_q = _linear_bf16_f32(enc_bf16[:, 0:34, :], params["bnet.wait.w_tile"])
    zone_q = _linear_bf16_f32(enc_bf16[:, 35:38, :], params["bnet.wait.w_zone"])
    nt_base = (
        jnp.einsum(
            "bze,ze->bz", _f32(enc_bf16[:, 35:38, :]), _f32(params["bnet.wait.w_not_tenpai"])
        )
        + _f32(params["bnet.wait.b_not_tenpai"])[None, :]
    )
    b2_term = (
        jnp.zeros((B, 3, 34), dtype=jnp.float32)
        if b2_wait_logits is None
        else lax.stop_gradient(_f32(b2_wait_logits))
        * _f32(params["bnet.wait.b2_alpha"])[None, :, None]
    )
    return tile_q, zone_q, nt_base, b2_term


def _wait_seat_raw35(
    params: ParamsDict,
    cfg: BNetV73Config,
    seat_z: int,
    wait_cond: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    u0: jax.Array | None,
    u1: jax.Array | None,
    inv_temp: float = 1.0,
) -> jax.Array:
    tile_q, zone_q, nt_base, b2_term = wait_cond
    inv_sqrt_r = jnp.float32(1.0 / math.sqrt(float(cfg.wait_rank)))
    prev_emb = _f32(params["bnet.wait.prev_emb"])
    pair_face = _f32(params["bnet.wait.w_pair_face"])
    w_nt = _f32(params["bnet.wait.w_nt_cond"])

    if seat_z == 0:
        q, nt, pair_add = zone_q[:, 0, :], nt_base[:, 0:1], jnp.float32(0.0)
    elif seat_z == 1:
        assert u0 is not None
        e0 = prev_emb[u0]
        q = zone_q[:, 1, :] + _linear_bf16_f32(e0, params["bnet.wait.w_step1"])
        nt = nt_base[:, 1:2] + jnp.sum(e0 * w_nt[0][None, :], axis=-1, keepdims=True)
        pair_add = pair_face[u0]
    else:
        assert u0 is not None and u1 is not None
        e0, e1 = prev_emb[u0], prev_emb[u1]
        q = zone_q[:, 2, :] + _linear_bf16_f32(
            jnp.concatenate([e0, e1], axis=-1), params["bnet.wait.w_step2"]
        )
        nt = nt_base[:, 2:3] + jnp.sum((e0 + e1) * w_nt[1][None, :], axis=-1, keepdims=True)
        pair_add = jnp.float32(0.5) * (pair_face[u0] + pair_face[u1])

    face_l = (
        jnp.einsum("br,bfr->bf", q, tile_q) * inv_sqrt_r
        + _f32(params["bnet.wait.b_face"])[seat_z][None, :]
        + b2_term[:, seat_z, :]
    )
    return (jnp.concatenate([face_l, nt], axis=-1) + pair_add) * jnp.float32(inv_temp)


def _wait_seat_logits(
    params: ParamsDict,
    cfg: BNetV73Config,
    seat_z: int,
    wait_cond: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    u0: jax.Array | None,
    u1: jax.Array | None,
    opp_riichi: jax.Array,
    genbutsu_mask: jax.Array | None,
    exhausted_mask: jax.Array | None,
    inv_temp: float = 1.0,
    valid35_bm_z: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    raw35 = _wait_seat_raw35(params, cfg, seat_z, wait_cond, u0, u1, inv_temp)
    raw35_bm = jnp.transpose(raw35, (1, 0))
    if valid35_bm_z is None:
        gb_z = None if genbutsu_mask is None else genbutsu_mask[:, seat_z, :]
        valid35_bm = jnp.transpose(
            _riichi_wait_valid_mask(opp_riichi[:, seat_z], gb_z, exhausted_mask), (1, 0)
        )
    else:
        valid35_bm = valid35_bm_z
    lp_bm = _masked_log_softmax(raw35_bm, valid35_bm, axis=0)
    return jnp.transpose(lp_bm, (1, 0)), jnp.transpose(valid35_bm, (1, 0))


def _wait_log_probs_from_cond_bminor(
    params: ParamsDict,
    cfg: BNetV73Config,
    wcond: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    u_i: jax.Array,
    opp_riichi_bm: jax.Array,
    genbutsu_mask: jax.Array | None,
    inv_t: float = 1.0,
) -> tuple[jax.Array, jax.Array]:
    """Return `B`-minor `(lp35_bm [3, 35, B], valid35_bm [3, 35, B])` with 128-lane VPU reductions."""
    valid35_bm = _riichi_wait_valid_mask_3_bminor(opp_riichi_bm, genbutsu_mask)
    r0 = jnp.transpose(_wait_seat_raw35(params, cfg, 0, wcond, None, None, inv_t), (1, 0))
    r1 = jnp.transpose(_wait_seat_raw35(params, cfg, 1, wcond, u_i[:, 0], None, inv_t), (1, 0))
    r2 = jnp.transpose(_wait_seat_raw35(params, cfg, 2, wcond, u_i[:, 0], u_i[:, 1], inv_t), (1, 0))
    raw_bm = jnp.stack([r0, r1, r2], axis=0)
    lp35_bm = _masked_log_softmax(raw_bm, valid35_bm, axis=1)
    return lp35_bm, valid35_bm


def bnet_v73_wait_log_probs(
    params: ParamsDict,
    cfg: BNetV73Config,
    enc_bf16: jax.Array,
    wait_u: jax.Array,
    *,
    b2_wait_logits: jax.Array | None = None,
    opp_riichi: jax.Array | None = None,
    genbutsu_mask: jax.Array | None = None,
    exhausted_mask: jax.Array | None = None,
    temperature: float = 1.0,
) -> tuple[jax.Array, jax.Array]:
    """Teacher-forced Step-0 wait log-probs `[B, 3, 35]` and valid masks `[B, 3, 35]`."""
    del exhausted_mask
    B = enc_bf16.shape[0]
    rii_bm = (
        jnp.zeros((3, B), dtype=jnp.bool_)
        if opp_riichi is None
        else jnp.transpose(jnp.asarray(opp_riichi, dtype=jnp.bool_), (1, 0))
    )
    u = jnp.clip(jnp.asarray(wait_u, dtype=jnp.int32), 0, BNET_NOT_TENPAI)
    inv_t = 1.0 / max(float(temperature), 1.0e-4)
    wcond = _prepare_wait_cond(params, enc_bf16, b2_wait_logits)
    lp35_bm, valid35_bm = _wait_log_probs_from_cond_bminor(
        params, cfg, wcond, u, rii_bm, genbutsu_mask, inv_t
    )
    return jnp.transpose(lp35_bm, (2, 0, 1)), jnp.transpose(valid35_bm, (2, 0, 1))
