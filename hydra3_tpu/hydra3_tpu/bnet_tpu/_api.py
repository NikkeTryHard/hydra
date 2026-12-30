from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from safetensors.numpy import load_file as st_load_numpy

from ..safetensors_io import (
    ParamsDict,
    get_git_sha,
    load_safetensors_metadata,
    params_to_numpy_f32,
    save_safetensors_numpy,
)
from ._conditioning import (
    _compute_sf_residual,
    _encode_bnet_conditioning,
    _prepare_wait_cond,
    _riichi_wait_valid_mask_3_bminor,
    _wait_log_probs_from_cond_bminor,
    _wait_seat_logits,
    expected_bnet_v73_specs,
)
from ._core import (
    _BLK_FACE_IDS_NP,
    _BLK_SLOT_VALID_NP,
    _BLOCK_PREFIX_MASK_NP,
    _COMP175_K_T_NP,
    _FACE_TO_BLK_NP,
    _FACE_TO_SLOT_NP,
    BNET_BLOCKS,
    BNET_FACES37,
    BNET_INV_MAX_REM,
    BNET_MAX_COMPS,
    BNET_MAX_FACES_PER_BLOCK,
    BNET_NOT_TENPAI,
    BNET_WAIT_CLASSES,
    BNET_WAIT_OH_DIM,
    BNET_ZONES,
    BNetLogProbOutput,
    BNetSampleOutput,
    BNetV73Config,
    BNetV73TrainState,
    _bf16,
    _f32,
    _linear_bf16,
)
from ._scoring import (
    _compute_future_supply_14,
    _face_composition_log_probs,
    _face_target_log_probs_70,
    _transformer_parallel,
    _transformer_step_kv,
)


def _build_teacher_ctx_in(
    world_4x37: jax.Array, row_sums: jax.Array, wait_u: jax.Array
) -> jax.Array:
    B = world_4x37.shape[0]
    w_f = _f32(world_4x37)
    mask = jnp.asarray(_BLOCK_PREFIX_MASK_NP, dtype=jnp.bool_)[None, :, None, :]
    pref_flat = jnp.where(mask, w_f[:, None, :, :] * jnp.float32(0.25), 0.0).reshape(
        B, BNET_BLOCKS, 148
    )
    used_before = jnp.sum(jnp.where(mask, w_f[:, None, :, :], 0.0), axis=-1)
    rem_feat = jnp.maximum(0.0, _f32(row_sums)[:, None, :] - used_before) * jnp.float32(
        BNET_INV_MAX_REM
    )
    u_c = jnp.clip(jnp.asarray(wait_u, dtype=jnp.int32), 0, BNET_NOT_TENPAI)
    wait_oh = jax.nn.one_hot(u_c, BNET_WAIT_CLASSES, dtype=jnp.float32).reshape(
        B, 1, BNET_WAIT_OH_DIM
    )
    return _bf16(
        jnp.concatenate(
            [pref_flat, rem_feat, jnp.broadcast_to(wait_oh, (B, BNET_BLOCKS, BNET_WAIT_OH_DIM))],
            axis=-1,
        )
    )


def _block_logits_to_4x37(block_logits: jax.Array) -> jax.Array:
    bl = block_logits.reshape(
        block_logits.shape[0], BNET_BLOCKS, BNET_MAX_FACES_PER_BLOCK, BNET_ZONES
    )
    return jnp.swapaxes(bl[:, _FACE_TO_BLK_NP, _FACE_TO_SLOT_NP, :], 1, 2)


def sample_wait_targets_from_mask(
    rng_key: jax.Array, b2_wait_mask: jax.Array, *, col_sums_37: jax.Array | None = None
) -> jax.Array:
    """Sample a single primary wait target `u [B, 3]` in `0..34` (`34 = not_tenpai`) from multi-hot waits."""
    mask = jnp.asarray(b2_wait_mask, dtype=jnp.float32) > 0.5
    if col_sums_37 is not None:
        c34 = _f32(col_sums_37[:, :34])
        c34 = c34.at[:, 4].add(_f32(col_sums_37[:, 34]))
        c34 = c34.at[:, 13].add(_f32(col_sums_37[:, 35]))
        c34 = c34.at[:, 22].add(_f32(col_sums_37[:, 36]))
        weights = jnp.where(mask, jnp.maximum(c34[:, None, :], 0.25), 0.0)
    else:
        weights = mask.astype(jnp.float32)
    log_w = jnp.where(weights > 0.0, jnp.log(jnp.maximum(weights, 1.0e-6)), jnp.float32(-1.0e30))
    picked = jax.random.categorical(rng_key, log_w, axis=-1).astype(jnp.int32)
    return jnp.where(jnp.any(mask, axis=-1), picked, jnp.int32(BNET_NOT_TENPAI))


def bnet_v73_log_prob(
    params: ParamsDict,
    cfg: BNetV73Config,
    enc_final: jax.Array,
    world_4x37: jax.Array,
    wait_u: jax.Array,
    row_sums: jax.Array,
    col_sums: jax.Array,
    *,
    b2_wait_logits: jax.Array | None = None,
    opp_riichi: jax.Array | None = None,
    genbutsu_mask: jax.Array | None = None,
    exhausted_mask: jax.Array | None = None,
    forbid_4x37: jax.Array | None = None,
    temperature: float = 1.0,
    wait_temperature: float = 1.0,
) -> BNetLogProbOutput:
    """Compute exact normalized `log q_phi(w, u | enc)` matching `bnet_v73_sample_worlds` 1:1."""
    del exhausted_mask
    B = world_4x37.shape[0]
    w_i = jnp.asarray(world_4x37, dtype=jnp.int32)
    r_i = jnp.rint(_f32(row_sums)).astype(jnp.int32)
    c_i = jnp.rint(_f32(col_sums)).astype(jnp.int32)
    u_i = jnp.clip(jnp.asarray(wait_u, dtype=jnp.int32), 0, BNET_NOT_TENPAI)
    rii_bm = (
        jnp.zeros((3, B), dtype=jnp.bool_)
        if opp_riichi is None
        else jnp.transpose(jnp.asarray(opp_riichi, dtype=jnp.bool_), (1, 0))
    )

    cond, sf_res, wcond = _encode_bnet_conditioning(
        params, cfg, enc_final, B, b2_wait_logits, None, False
    )
    inv_wt = 1.0 / max(float(wait_temperature), 1.0e-4)
    wait_lp35_bm, _ = _wait_log_probs_from_cond_bminor(
        params, cfg, wcond, u_i, rii_bm, genbutsu_mask, inv_wt
    )
    u_oh_bm = jax.nn.one_hot(jnp.transpose(u_i, (1, 0)), BNET_WAIT_CLASSES, axis=1, dtype=jnp.bool_)
    lp_wait = jnp.sum(jnp.where(u_oh_bm, wait_lp35_bm, jnp.float32(0.0)), axis=(0, 1))

    block_logits = _transformer_parallel(params, cfg, cond, _build_teacher_ctx_in(w_i, r_i, u_i))
    inv_t = jnp.float32(1.0 / max(float(temperature), 1.0e-4))
    logits_4x37 = (_block_logits_to_4x37(block_logits) + sf_res) * inv_t

    rem_before_4x37 = r_i[:, :, None] - (jnp.cumsum(w_i, axis=-1) - w_i)
    forb_b = None if forbid_4x37 is None else jnp.asarray(forbid_4x37, dtype=jnp.bool_)
    fut_sup = None if forbid_4x37 is None else _compute_future_supply_14(c_i, forbid_4x37)
    targ_lp, targ_ok = _face_target_log_probs_70(
        logits_4x37, rem_before_4x37, c_i, w_i, forb_b, fut_sup
    )
    lp_tiles = jnp.sum(jnp.where(targ_ok, targ_lp, jnp.float32(-jnp.inf)), axis=-1)
    return BNetLogProbOutput(
        log_prob=lp_wait + lp_tiles, log_prob_wait=lp_wait, log_prob_tiles=lp_tiles
    )


def bnet_v73_sample_worlds(
    params: ParamsDict,
    cfg: BNetV73Config,
    rng_key: jax.Array,
    enc_final: jax.Array,
    row_sums: jax.Array,
    col_sums: jax.Array,
    *,
    num_worlds_per_state: int = 1,
    b2_wait_logits: jax.Array | None = None,
    opp_riichi: jax.Array | None = None,
    genbutsu_mask: jax.Array | None = None,
    exhausted_mask: jax.Array | None = None,
    forbid_4x37: jax.Array | None = None,
    temperature: float = 1.0,
    wait_temperature: float = 1.0,
) -> BNetSampleOutput:
    """Exact conserved 13-step AR sampler (`lax.scan`) returning worlds, waits, and exact log-probs."""
    enc_bf = lax.stop_gradient(_bf16(enc_final))
    K_per = int(num_worlds_per_state)
    K = enc_bf.shape[0] * K_per

    def _rep(arr: jax.Array) -> jax.Array:
        return arr if K_per == 1 else jnp.repeat(arr, K_per, axis=0)

    cond = _rep(
        _linear_bf16(_bf16(jnp.mean(enc_bf, axis=1, dtype=jnp.float32)), params["bnet.enc_proj"])
    )
    sf_res = _rep(_compute_sf_residual(params, cfg, enc_bf))
    wcond_in = _prepare_wait_cond(params, enc_bf, b2_wait_logits)
    wcond = (_rep(wcond_in[0]), _rep(wcond_in[1]), _rep(wcond_in[2]), _rep(wcond_in[3]))

    r_init = _rep(jnp.rint(_f32(row_sums)).astype(jnp.int32))
    c_all = _rep(jnp.rint(_f32(col_sums)).astype(jnp.int32))
    rii = (
        jnp.zeros((K, 3), dtype=jnp.bool_)
        if opp_riichi is None
        else _rep(jnp.asarray(opp_riichi, dtype=jnp.bool_))
    )
    gb = None if genbutsu_mask is None else _rep(jnp.asarray(genbutsu_mask, dtype=jnp.bool_))
    ex = None if exhausted_mask is None else _rep(jnp.asarray(exhausted_mask, dtype=jnp.bool_))
    forb = None if forbid_4x37 is None else _rep(jnp.asarray(forbid_4x37, dtype=jnp.bool_))
    fut_sup = None if forb is None else _compute_future_supply_14(c_all, forb)

    k_w0, k_w1, k_w2, k_blk = jax.random.split(rng_key, 4)
    inv_wt = 1.0 / max(float(wait_temperature), 1.0e-4)
    inv_t = jnp.float32(1.0 / max(float(temperature), 1.0e-4))

    valid35_bm = _riichi_wait_valid_mask_3_bminor(jnp.transpose(rii, (1, 0)), gb)
    lp0, _ = _wait_seat_logits(
        params, cfg, 0, wcond, None, None, rii, gb, ex, inv_wt, valid35_bm_z=valid35_bm[0]
    )
    u0 = jax.random.categorical(k_w0, lp0, axis=-1).astype(jnp.int32)
    lp1, _ = _wait_seat_logits(
        params, cfg, 1, wcond, u0, None, rii, gb, ex, inv_wt, valid35_bm_z=valid35_bm[1]
    )
    u1 = jax.random.categorical(k_w1, lp1, axis=-1).astype(jnp.int32)
    lp2, _ = _wait_seat_logits(
        params, cfg, 2, wcond, u0, u1, rii, gb, ex, inv_wt, valid35_bm_z=valid35_bm[2]
    )
    u2 = jax.random.categorical(k_w2, lp2, axis=-1).astype(jnp.int32)
    wait_u = jnp.stack([u0, u1, u2], axis=-1)
    lp_wait = (
        jnp.sum(
            jnp.where(
                jax.nn.one_hot(u0, BNET_WAIT_CLASSES, dtype=jnp.bool_), lp0, jnp.float32(0.0)
            ),
            axis=-1,
        )
        + jnp.sum(
            jnp.where(
                jax.nn.one_hot(u1, BNET_WAIT_CLASSES, dtype=jnp.bool_), lp1, jnp.float32(0.0)
            ),
            axis=-1,
        )
        + jnp.sum(
            jnp.where(
                jax.nn.one_hot(u2, BNET_WAIT_CLASSES, dtype=jnp.bool_), lp2, jnp.float32(0.0)
            ),
            axis=-1,
        )
    )

    wait_oh = jax.nn.one_hot(wait_u, BNET_WAIT_CLASSES, dtype=jnp.float32).reshape(
        K, BNET_WAIT_OH_DIM
    )
    blk_fids = jnp.asarray(_BLK_FACE_IDS_NP, dtype=jnp.int32)
    blk_sval = jnp.asarray(_BLK_SLOT_VALID_NP, dtype=jnp.bool_)
    comp175_k_bf16 = jnp.asarray(_COMP175_K_T_NP, dtype=jnp.bfloat16)

    kv0 = jnp.zeros((cfg.n_layers, cfg.n_heads, BNET_BLOCKS, cfg.head_dim, K), dtype=jnp.bfloat16)
    init_carry = (
        jnp.zeros((K, BNET_ZONES, BNET_FACES37), dtype=jnp.int32),
        jnp.zeros((K, BNET_ZONES, BNET_FACES37), dtype=jnp.float32),
        r_init,
        kv0,
        kv0,
        jnp.zeros((K,), dtype=jnp.float32),
    )

    def _scan_block(
        carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        xs: tuple[jax.Array, jax.Array],
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array], None]:
        worlds, pref, rem, kv_k, kv_v, lp_acc = carry
        step_s, key_s = xs
        ctx_s = _bf16(
            jnp.concatenate(
                [pref.reshape(K, 148), _f32(rem) * jnp.float32(BNET_INV_MAX_REM), wait_oh], axis=-1
            )
        )
        logits16, kv_k, kv_v = _transformer_step_kv(params, cfg, step_s, cond, ctx_s, kv_k, kv_v)
        logits_4x4 = logits16.reshape(K, BNET_MAX_FACES_PER_BLOCK, BNET_ZONES)
        slot_keys = jax.random.split(key_s, BNET_MAX_FACES_PER_BLOCK)
        for i in range(BNET_MAX_FACES_PER_BLOCK):
            f_idx = blk_fids[step_s, i]
            s_val = blk_sval[step_s, i]
            c_f = jnp.where(s_val, c_all[:, f_idx], jnp.int32(0))
            ell_f = (logits_4x4[:, i, :] + sf_res[:, :, f_idx]) * inv_t
            face_lp35, _ = _face_composition_log_probs(
                ell_f,
                rem,
                c_f,
                None if forb is None else forb[:, :, f_idx],
                None if fut_sup is None else fut_sup[:, f_idx, :],
            )
            pick_k = jax.random.categorical(slot_keys[i], face_lp35, axis=-1).astype(jnp.int32)
            flat_oh = jax.nn.one_hot(
                jnp.clip(c_f, 0, 4) * BNET_MAX_COMPS + pick_k,
                5 * BNET_MAX_COMPS,
                dtype=jnp.bfloat16,
            )
            picked_c = jnp.rint(
                lax.dot_general(
                    flat_oh,
                    comp175_k_bf16,
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
            ).astype(jnp.int32)
            pick_oh = jax.nn.one_hot(pick_k, BNET_MAX_COMPS, dtype=jnp.bool_)
            picked_lp = jnp.sum(jnp.where(pick_oh, face_lp35, jnp.float32(0.0)), axis=-1)
            worlds = jnp.where(s_val, worlds.at[:, :, f_idx].set(picked_c), worlds)
            pref = jnp.where(
                s_val, pref.at[:, :, f_idx].set(_f32(picked_c) * jnp.float32(0.25)), pref
            )
            rem = jnp.where(s_val, rem - picked_c, rem)
            lp_acc = jnp.where(s_val, lp_acc + picked_lp, lp_acc)
        return (worlds, pref, rem, kv_k, kv_v, lp_acc), None

    (worlds, _, _, _, _, lp_tiles), _ = lax.scan(
        _scan_block,
        init_carry,
        (jnp.arange(BNET_BLOCKS, dtype=jnp.int32), jax.random.split(k_blk, BNET_BLOCKS)),
    )
    return BNetSampleOutput(
        worlds=worlds,
        wait_u=wait_u,
        log_prob=lp_wait + lp_tiles,
        log_prob_wait=lp_wait,
        log_prob_tiles=lp_tiles,
    )


def bnet_v73_loss(
    params: ParamsDict,
    cfg: BNetV73Config,
    enc_final: jax.Array,
    target_counts_4x37: jax.Array,
    wait_targets: jax.Array,
    row_sums: jax.Array,
    col_sums: jax.Array,
    *,
    b2_wait_logits: jax.Array | None = None,
    opp_riichi: jax.Array | None = None,
    genbutsu_mask: jax.Array | None = None,
    exhausted_mask: jax.Array | None = None,
    rng_key: jax.Array | None = None,
    is_training: bool = True,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Exact copy-conserved tile NLL + `2x` Riichi state upweight + `lambda_wait * L_CE(u_{0:2})`."""
    del exhausted_mask
    B = target_counts_4x37.shape[0]
    tgt_i = jnp.rint(_f32(target_counts_4x37)).astype(jnp.int32)
    r_i = jnp.rint(_f32(row_sums)).astype(jnp.int32)
    c_i = jnp.rint(_f32(col_sums)).astype(jnp.int32)
    u_i = jnp.clip(jnp.asarray(wait_targets, dtype=jnp.int32), 0, BNET_NOT_TENPAI)
    rii_bm = (
        jnp.zeros((3, B), dtype=jnp.bool_)
        if opp_riichi is None
        else jnp.transpose(jnp.asarray(opp_riichi, dtype=jnp.bool_), (1, 0))
    )
    any_rii = jnp.any(rii_bm, axis=0)
    state_w = jnp.where(any_rii, jnp.float32(cfg.riichi_loss_weight), jnp.float32(1.0))

    cond, sf_res, wcond = _encode_bnet_conditioning(
        params, cfg, enc_final, B, b2_wait_logits, rng_key, is_training
    )
    wait_lp35_bm, wait_valid35_bm = _wait_log_probs_from_cond_bminor(
        params, cfg, wcond, u_i, rii_bm, genbutsu_mask, 1.0
    )
    safe_wlp_bm = jnp.where(wait_valid35_bm, wait_lp35_bm, jnp.float32(0.0))
    u_bm = jnp.transpose(u_i, (1, 0))
    u_oh_bm = jax.nn.one_hot(u_bm, BNET_WAIT_CLASSES, axis=1, dtype=jnp.bool_)
    u_valid_bm = jnp.any(wait_valid35_bm & u_oh_bm, axis=1)
    u_lp_bm = jnp.sum(jnp.where(u_oh_bm & wait_valid35_bm, safe_wlp_bm, jnp.float32(0.0)), axis=1)
    wait_w_bm = state_w[None, :] * u_valid_bm.astype(jnp.float32)
    loss_wait = -jnp.sum(u_lp_bm * wait_w_bm) / jnp.maximum(jnp.sum(wait_w_bm), jnp.float32(1.0))

    pred_u_bm = jnp.argmax(wait_lp35_bm, axis=1)
    wait_acc = jnp.sum(((pred_u_bm == u_bm) & u_valid_bm).astype(jnp.float32)) / jnp.maximum(
        jnp.sum(u_valid_bm.astype(jnp.float32)), 1.0
    )
    rii_u_val_bm = rii_bm & u_valid_bm
    wait_rii_acc = jnp.sum(((pred_u_bm == u_bm) & rii_u_val_bm).astype(jnp.float32)) / jnp.maximum(
        jnp.sum(rii_u_val_bm.astype(jnp.float32)), 1.0
    )

    block_logits = _transformer_parallel(params, cfg, cond, _build_teacher_ctx_in(tgt_i, r_i, u_i))
    logits_4x37 = _block_logits_to_4x37(block_logits) + sf_res
    rem_before_4x37 = r_i[:, :, None] - (jnp.cumsum(tgt_i, axis=-1) - tgt_i)
    targ_lp, targ_ok = _face_target_log_probs_70(
        logits_4x37, rem_before_4x37, c_i, tgt_i, None, None
    )
    f_ok = targ_ok & (c_i > 0)
    f_lp = jnp.where(f_ok, targ_lp, jnp.float32(0.0))
    nll_state = -jnp.sum(f_lp, axis=-1)
    tiles_state = jnp.sum(jnp.where(f_ok, c_i, 0), axis=-1).astype(jnp.float32)
    loss_tiles = jnp.sum(nll_state * state_w) / jnp.maximum(jnp.sum(tiles_state * state_w), 1.0)
    raw_nll = jnp.sum(nll_state) / jnp.maximum(jnp.sum(tiles_state), 1.0)
    total_loss = loss_tiles + jnp.float32(cfg.lambda_wait) * loss_wait
    return total_loss, {
        "loss": total_loss,
        "loss_tiles": loss_tiles,
        "bnet_nll_per_tile": raw_nll,
        "loss_wait": loss_wait,
        "riichi_frac": jnp.mean(any_rii.astype(jnp.float32)),
        "wait_acc": wait_acc,
        "wait_riichi_acc": wait_rii_acc,
    }


def _bnet_param_allows_wd(key: str) -> bool:
    return not key.endswith(
        (
            ".ln1_g",
            ".ln2_g",
            ".lnf_g",
            ".bout",
            ".sf_bred",
            ".blk_pos",
            ".prev_emb",
            ".b_not_tenpai",
            ".b_face",
            ".b2_alpha",
        )
    )


def bnet_v73_train_step(
    state: BNetV73TrainState,
    cfg: BNetV73Config,
    *,
    enc_final: jax.Array,
    target_counts_4x37: jax.Array,
    wait_targets: jax.Array,
    row_sums: jax.Array,
    col_sums: jax.Array,
    rng_key: jax.Array,
    b2_wait_logits: jax.Array | None = None,
    opp_riichi: jax.Array | None = None,
    genbutsu_mask: jax.Array | None = None,
    exhausted_mask: jax.Array | None = None,
    lr: jax.Array | float = 6.0e-4,
    weight_decay: float = 1.0e-2,
    beta1: float = 0.9,
    beta2: float = 0.95,
    eps: float = 1.0e-8,
    grad_clip: float = 1.0,
    ema_decay: float = 0.999,
) -> tuple[BNetV73TrainState, dict[str, jax.Array]]:
    """Pure-XLA AdamW + EMA optimization step for B-Net v7.3."""

    def _fn(p: ParamsDict) -> tuple[jax.Array, dict[str, jax.Array]]:
        return bnet_v73_loss(
            p,
            cfg,
            enc_final,
            target_counts_4x37,
            wait_targets,
            row_sums,
            col_sums,
            b2_wait_logits=b2_wait_logits,
            opp_riichi=opp_riichi,
            genbutsu_mask=genbutsu_mask,
            exhausted_mask=exhausted_mask,
            rng_key=rng_key,
            is_training=True,
        )

    (_, aux), grads = jax.value_and_grad(_fn, has_aux=True)(state.params)
    grad_norm = jnp.sqrt(
        jnp.maximum(sum((jnp.sum(g * g) for g in grads.values()), jnp.float32(0.0)), 0.0)
    )
    nonfinite = ~jnp.isfinite(grad_norm)
    clip = jnp.where(
        grad_norm > jnp.float32(grad_clip),
        jnp.float32(grad_clip) / jnp.maximum(grad_norm, 1.0e-12),
        1.0,
    )
    step_next = state.step + jnp.int32(1)
    step_f = step_next.astype(jnp.float32)
    bc1 = 1.0 - jnp.power(jnp.float32(beta1), step_f)
    bc2 = 1.0 - jnp.power(jnp.float32(beta2), step_f)
    lr_f = jnp.asarray(lr, dtype=jnp.float32)

    new_p, new_ema, new_m, new_v = {}, {}, {}, {}
    for k, w in state.params.items():
        g_c = grads[k] * clip
        m_n = jnp.float32(beta1) * state.adam_m[k] + jnp.float32(1.0 - beta1) * g_c
        v_n = jnp.float32(beta2) * state.adam_v[k] + jnp.float32(1.0 - beta2) * (g_c * g_c)
        wd = jnp.float32(weight_decay) if _bnet_param_allows_wd(k) else jnp.float32(0.0)
        w_n = w - lr_f * ((m_n / bc1) / (jnp.sqrt(v_n / bc2) + jnp.float32(eps)) + wd * w)
        w_out = jnp.where(nonfinite, w, w_n)
        new_p[k] = w_out
        new_m[k] = jnp.where(nonfinite, state.adam_m[k], m_n)
        new_v[k] = jnp.where(nonfinite, state.adam_v[k], v_n)
        new_ema[k] = jnp.where(
            nonfinite,
            state.ema_params[k],
            jnp.float32(ema_decay) * state.ema_params[k] + jnp.float32(1.0 - ema_decay) * w_out,
        )
    aux["grad_norm"] = grad_norm
    aux["nonfinite"] = nonfinite.astype(jnp.float32)
    return BNetV73TrainState(
        new_p, new_ema, new_m, new_v, jnp.where(nonfinite, state.step, step_next)
    ), aux


def save_bnet_v73_safetensors(
    path: str | Path,
    params: ParamsDict,
    cfg: BNetV73Config,
    *,
    wire_version: int = 6,
    raw_riichi_tenpai_rate: float | None = None,
    b2_wait_ece: float | None = None,
    opp_shanten_emd: float | None = None,
    bnet_nll_per_tile: float | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> None:
    """Atomically write B-Net v7.3 F32 safetensors with full P1-25 audit `__metadata__`."""

    def _fmt(val: float | None) -> str:
        return "nan" if (val is None or not math.isfinite(float(val))) else f"{float(val):.6f}"

    meta: dict[str, str] = {
        "wire_version": str(int(wire_version)),
        "bnet_version": "7.3",
        "enc_dim": str(cfg.enc_dim),
        "d_model": str(cfg.d_model),
        "n_layers": str(cfg.n_layers),
        "n_heads": str(cfg.n_heads),
        "ffn_dim": str(cfg.ffn_dim),
        "sf_rank": str(cfg.sf_rank),
        "n_blocks": str(cfg.n_blocks),
        "wait_rank": str(cfg.wait_rank),
        "wait_emb_dim": str(cfg.wait_emb_dim),
        "enable_seat_face_res": "true" if cfg.enable_seat_face_res else "false",
        "raw_riichi_tenpai_rate": _fmt(raw_riichi_tenpai_rate),
        "b2_wait_ece": _fmt(b2_wait_ece),
        "opp_shanten_emd": _fmt(opp_shanten_emd),
        "bnet_nll_per_tile": _fmt(bnet_nll_per_tile),
        "git_sha": get_git_sha(),
    }
    if extra_metadata:
        meta.update({str(k): str(v) for k, v in extra_metadata.items()})
    save_safetensors_numpy(path, params_to_numpy_f32(params), metadata=meta)


def load_bnet_v73_safetensors(
    path: str | Path, cfg: BNetV73Config | None = None, *, strict: bool = True
) -> tuple[ParamsDict, BNetV73Config, dict[str, str]]:
    """Load B-Net v7.3 parameters, reconstructed config, and `__metadata__`."""
    meta = load_safetensors_metadata(path)
    if "bnet_version" in meta and meta["bnet_version"] != "7.3":
        raise ValueError(f"Expected bnet_version='7.3', got {meta['bnet_version']!r} in {path}")
    resolved_cfg = cfg or BNetV73Config(
        enc_dim=int(meta.get("enc_dim", 384)),
        d_model=int(meta.get("d_model", 384)),
        n_layers=int(meta.get("n_layers", 3)),
        n_heads=int(meta.get("n_heads", 6)),
        ffn_dim=int(meta.get("ffn_dim", 768)),
        sf_rank=int(meta.get("sf_rank", 16)),
        n_blocks=int(meta.get("n_blocks", 12)),
        wait_rank=int(meta.get("wait_rank", 32)),
        wait_emb_dim=int(meta.get("wait_emb_dim", 64)),
        enable_seat_face_res=meta.get("enable_seat_face_res", "true").lower() == "true",
    )
    raw = st_load_numpy(str(path))
    specs = expected_bnet_v73_specs(resolved_cfg)
    missing = [k for k in specs if k not in raw]
    extra = [k for k in raw if k not in specs]
    if strict and (missing or extra):
        raise KeyError(
            f"B-Net v7.3 key mismatch in {path}: missing={missing[:6]}, extra={extra[:6]}"
        )
    params: ParamsDict = {}
    for k, shape in specs.items():
        if k not in raw:
            continue
        arr = raw[k]
        if arr.dtype != np.float32 or tuple(arr.shape) != shape:
            raise ValueError(f"B-Net {k!r} mismatch: ({arr.shape}, {arr.dtype}) != ({shape}, f32)")
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite value in B-Net tensor {k!r} ({path})")
        params[k] = jnp.asarray(np.ascontiguousarray(arr, dtype=np.float32), dtype=jnp.float32)
    return params, resolved_cfg, meta
