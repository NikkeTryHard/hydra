"""Gumbel sampling and action-descriptor helpers."""

from __future__ import annotations

from typing import Literal, overload

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..rl_loss import (
    sample_gumbel_actions_dense_bk,
)
from .raw_views import _extract_packed_col112_f32

_DESC_COL_KIND: int = 1
_DESC_COL_PRIMARY_FACE: int = 3
_DESC_COL_DECLARE_RIICHI: int = 6
_KIND_PASS: int = 0
_KIND_DISCARD: int = 1
_KIND_TSUMOGIRI: int = 2
_KIND_RIICHI_DISCARD: int = 3
_KIND_CHI: int = 4
_KIND_PON: int = 5
_KIND_DAIMINKAN: int = 6
_KIND_ANKAN: int = 7
_KIND_KAKAN: int = 8
_KIND_RON: int = 9
_KIND_TSUMO: int = 10


@overload
def _select_prism_bifurcation_slots(
    logits0: np.ndarray,
    lcs_root: np.ndarray,
    desc_bk_root: np.ndarray,
    base_k0: np.ndarray,
    base_k1: np.ndarray,
    tok_pub_root: np.ndarray | None = None,
    *,
    unif_mask: np.ndarray | None = None,
    return_dama_flags: Literal[False] = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...


@overload
def _select_prism_bifurcation_slots(
    logits0: np.ndarray,
    lcs_root: np.ndarray,
    desc_bk_root: np.ndarray,
    base_k0: np.ndarray,
    base_k1: np.ndarray,
    tok_pub_root: np.ndarray | None = None,
    *,
    unif_mask: np.ndarray | None = None,
    return_dama_flags: Literal[True],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]: ...


def _select_prism_bifurcation_slots(
    logits0: np.ndarray,  # [P, K] f32
    lcs_root: np.ndarray,  # [P] i32
    desc_bk_root: np.ndarray,  # [P, K, 16] i8
    base_k0: np.ndarray,  # [P] i32
    base_k1: np.ndarray,  # [P] i32
    tok_pub_root: np.ndarray | None = None,  # optional [P, 39, >=117] u16 (bf16) or f32
    *,
    unif_mask: np.ndarray | None = None,  # optional [P] bool: True => skip PRISM (Algo-BUG-3)
    return_dama_flags: bool = False,
) -> (
    tuple[np.ndarray, np.ndarray, np.ndarray]
    | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
):
    """Stage 2C PRISM 5-regime forced counterfactual bifurcation slot selector.

    Applies strict priority on each non-uniform fork root (`~unif_mask`) with `lc >= 2`:
    0. Suicide-Win vs NonWin: `tok[38, 114]` (`cert_bottom`) or `tok[38, 116]` (`still_4th_ends`)
       with legal RON/TSUMO and legal non-win -> compare best_win vs best_non_win.
    1. Call vs Pass: legal CHI/PON/DAIMINKAN and legal PASS -> compare best_call vs pass_slot.
    2. Riichi vs Yaku-Valid Tenpai-Dama: no legal TSUMO, legal Riichi (`kind==3 | decl_rii>0`),
       and legal tenpai-preserving non-Riichi discard (`kind in {1,2} & decl_rii==0` matching a
       legal RiichiDiscard primary tile face AND `dama_yaku_live_frac` `tok[:, face, 112] >= 0.5`
       when tokens are available) -> compare best_riichi vs best_dama.
    3. Kan vs NoKan: no legal TSUMO, legal ANKAN/KAKAN and legal non-Kan -> compare best_kan vs
       best_non_kan.
    4. Regular Discard: fall back cleanly to `(base_k0, base_k1)`.

    Roots with `unif_mask[i] == True` bypass PRISM completely so the 25% calibration holdout
    remains 100% uncontaminated (Algo-BUG-3). Preserves `base_k0` orientation whenever `base_k0`
    is one of the forced pair slots, and guarantees `k0_out != k1_out` on every forced root.
    """
    P = int(logits0.shape[0])
    if P == 0:
        z0_b = np.zeros((0,), dtype=np.bool_)
        if return_dama_flags:
            return (
                np.asarray(base_k0, dtype=np.int32).copy(),
                np.asarray(base_k1, dtype=np.int32).copy(),
                z0_b,
                z0_b.copy(),
                z0_b.copy(),
            )
        return (
            np.asarray(base_k0, dtype=np.int32).copy(),
            np.asarray(base_k1, dtype=np.int32).copy(),
            z0_b,
        )
    K = int(logits0.shape[1])
    p_ar = np.arange(P, dtype=np.int32)
    slot_k = np.arange(K, dtype=np.int32)[None, :]
    valid_bk = slot_k < lcs_root[:, None]
    allow_prism = (
        ~np.asarray(unif_mask, dtype=np.bool_).reshape(P)
        if unif_mask is not None
        else np.ones((P,), dtype=np.bool_)
    )
    ge2 = (lcs_root >= 2) & allow_prism

    kind = desc_bk_root[:, :, _DESC_COL_KIND].astype(np.int32)
    face = desc_bk_root[:, :, _DESC_COL_PRIMARY_FACE].astype(np.int32)
    decl_rii = desc_bk_root[:, :, _DESC_COL_DECLARE_RIICHI].astype(np.int32)

    if tok_pub_root is not None and tok_pub_root.ndim == 3 and tok_pub_root.shape[-1] >= 117:
        if tok_pub_root.dtype == np.uint16:
            m38 = (np.asarray(tok_pub_root[:, 38, 114:117], dtype=np.uint32) << np.uint32(16)).view(
                np.float32
            )
        else:
            m38 = np.asarray(tok_pub_root[:, 38, 114:117], dtype=np.float32)
        cb_or_still4th = (m38[:, 0] > 0.5) | (m38[:, 2] > 0.5)
    else:
        cb_or_still4th = np.zeros((P,), dtype=np.bool_)

    if tok_pub_root is not None and tok_pub_root.ndim == 3 and tok_pub_root.shape[-1] >= 113:
        if tok_pub_root.dtype == np.uint16:
            dama_yaku_34 = (
                np.asarray(tok_pub_root[:, :34, 112], dtype=np.uint32) << np.uint32(16)
            ).view(np.float32)
        else:
            dama_yaku_34 = np.asarray(tok_pub_root[:, :34, 112], dtype=np.float32)
        face_safe = np.clip(face, 0, 33)
        dama_yaku_ok_bk = (
            (face >= 0) & (face < 34) & (dama_yaku_34[p_ar[:, None], face_safe] >= 0.5)
        )
    else:
        dama_yaku_ok_bk = np.ones((P, K), dtype=np.bool_)

    # Regime 0 (P1-05: Win vs NonWin on cb / still_4th_ends guaranteed-4th suicide wins)
    is_win = valid_bk & ((kind == _KIND_RON) | (kind == _KIND_TSUMO))
    is_tsumo = valid_bk & (kind == _KIND_TSUMO)
    has_tsumo = np.any(is_tsumo, axis=1)
    is_non_win = valid_bk & (~is_win)
    r0 = ge2 & cb_or_still4th & np.any(is_win, axis=1) & np.any(is_non_win, axis=1)
    best_win = np.argmax(np.where(is_win, logits0, -np.inf), axis=1).astype(np.int32)
    best_non_win = np.argmax(np.where(is_non_win, logits0, -np.inf), axis=1).astype(np.int32)

    # Regime 1 (Call vs Pass)
    is_call = valid_bk & ((kind == _KIND_CHI) | (kind == _KIND_PON) | (kind == _KIND_DAIMINKAN))
    is_pass = valid_bk & (kind == _KIND_PASS)
    r1 = (~r0) & ge2 & np.any(is_call, axis=1) & np.any(is_pass, axis=1)
    best_call = np.argmax(np.where(is_call, logits0, -np.inf), axis=1).astype(np.int32)
    best_pass = np.argmax(np.where(is_pass, logits0, -np.inf), axis=1).astype(np.int32)

    # Regime 2 (Riichi vs Yaku-Valid Tenpai-Preserving Dama; Algo-BUG-3 gates on col 112 >= 0.5)
    is_riichi = valid_bk & ((kind == _KIND_RIICHI_DISCARD) | (decl_rii > 0))
    matches_riichi_face = np.any(
        is_riichi[:, None, :] & (face[:, None, :] >= 0) & (face[:, :, None] == face[:, None, :]),
        axis=2,
    )
    is_dama = (
        valid_bk
        & ((kind == _KIND_DISCARD) | (kind == _KIND_TSUMOGIRI))
        & (decl_rii == 0)
        & matches_riichi_face
        & dama_yaku_ok_bk
    )
    r2 = (~r0) & (~r1) & (~has_tsumo) & ge2 & np.any(is_riichi, axis=1) & np.any(is_dama, axis=1)
    best_riichi = np.argmax(np.where(is_riichi, logits0, -np.inf), axis=1).astype(np.int32)
    best_dama = np.argmax(np.where(is_dama, logits0, -np.inf), axis=1).astype(np.int32)

    # Regime 3 (Kan vs NoKan)
    is_kan = valid_bk & ((kind == _KIND_ANKAN) | (kind == _KIND_KAKAN))
    is_non_kan = valid_bk & (~is_kan)
    r3 = (
        (~r0)
        & (~r1)
        & (~r2)
        & (~has_tsumo)
        & ge2
        & np.any(is_kan, axis=1)
        & np.any(is_non_kan, axis=1)
    )
    best_kan = np.argmax(np.where(is_kan, logits0, -np.inf), axis=1).astype(np.int32)
    best_non_kan = np.argmax(np.where(is_non_kan, logits0, -np.inf), axis=1).astype(np.int32)

    forced = r0 | r1 | r2 | r3
    p_a = np.where(r0, best_win, np.where(r1, best_call, np.where(r2, best_riichi, best_kan)))
    p_b = np.where(r0, best_non_win, np.where(r1, best_pass, np.where(r2, best_dama, best_non_kan)))

    logit_a = logits0[p_ar, p_a]
    logit_b = logits0[p_ar, p_b]
    prefer_b_first = (base_k0 == p_b) | ((base_k0 != p_a) & (logit_b > logit_a))
    f_k0 = np.where(prefer_b_first, p_b, p_a)
    f_k1 = np.where(prefer_b_first, p_a, p_b)

    k0_out = np.where(forced, f_k0, base_k0).astype(np.int32)
    k1_out = np.where(forced, f_k1, base_k1).astype(np.int32)
    if return_dama_flags:
        dama_is_k0 = (r2 & prefer_b_first).astype(np.bool_)
        dama_is_k1 = (r2 & (~prefer_b_first)).astype(np.bool_)
        return k0_out, k1_out, forced, dama_is_k0, dama_is_k1
    return k0_out, k1_out, forced


def build_commitment_gate_q_beh_bk(
    old_logp_or_logits_bk: jax.Array,  # [B, 32] f32
    legal_counts: jax.Array,  # [B] i32
    desc_bk: jax.Array,  # [B, 32, 16] i8
    tok_pub: jax.Array | None,  # [B, 39, >=117] u16/bf16/f32 (None when tokens_packed is given)
    commit_floor: float,
    *,
    hero_mask: jax.Array | None = None,  # optional [B] bool (only gate Hero turns)
    tokens_packed: tuple[jax.Array, jax.Array] | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Build exact renormalized commitment-gate behavior distribution `q_beh_bk` and `p_old_bk`.

    When `commit_floor <= 0.0`, returns `(p_old_bk, p_old_bk)` with zero modification.
    When `commit_floor > 0.0`, identifies Hero commitment gates (`lc >= 2`) in priority order:
    1. CertBottom suicide-win turn (`tok[38, 114] > 0.5 | tok[38, 116] > 0.5`) with legal Win and
       NonWin -> lifts total NonWin/Pass probability to `>= commit_floor`.
    2. Claim/meld turn (no legal Win, legal CHI/PON/DAIMINKAN and non-call) -> lifts total Call
       probability to `>= commit_floor`.
    3. Yaku-valid Riichi/Dama tenpai (no legal Win, legal Riichi and matching non-Riichi discard
       with `tok[:, face, 112] >= 0.5`) -> lifts total yaku-valid Dama probability to `>= commit_floor`.

    Preserves exact conditional softmax preferences inside the lifted subset (immune to FP32 exp
    underflow), keeps `sum_k q_beh_bk == 1.0`, and bounds `p_old / q_beh <= 1 / (1 - commit_floor)`.
    """
    B, K_MAX = old_logp_or_logits_bk.shape
    slot_k = jnp.arange(K_MAX, dtype=jnp.int32)[None, :]
    lc_i32 = legal_counts.astype(jnp.int32)
    valid_bk = slot_k < lc_i32[:, None]
    masked_lp = jnp.where(valid_bk, old_logp_or_logits_bk.astype(jnp.float32), jnp.float32(-1.0e30))
    p_old_bk = jnp.where(valid_bk, jax.nn.softmax(masked_lp, axis=-1), jnp.float32(0.0))

    q_fl_py = float(commit_floor)
    if q_fl_py <= 0.0:
        return p_old_bk, p_old_bk
    q_fl = jnp.float32(min(max(q_fl_py, 0.0), 0.5))

    kind_bk = desc_bk[:, :, _DESC_COL_KIND].astype(jnp.int32)
    face_bk = desc_bk[:, :, _DESC_COL_PRIMARY_FACE].astype(jnp.int32)
    decl_rii_bk = desc_bk[:, :, _DESC_COL_DECLARE_RIICHI].astype(jnp.int32)

    if tokens_packed is not None:
        tok_tile_u32, tok_meta = tokens_packed
        dama_yaku_34 = _extract_packed_col112_f32(tok_tile_u32)
        if tok_meta.shape[-1] >= 117:
            m38_cb = (
                lax.bitcast_convert_type(tok_meta[:, 4, 114:117], jnp.bfloat16).astype(jnp.float32)
                if tok_meta.dtype == jnp.uint16
                else tok_meta[:, 4, 114:117].astype(jnp.float32)
            )
            cb_or_still4th = (m38_cb[:, 0] > 0.5) | (m38_cb[:, 2] > 0.5)
        else:
            cb_or_still4th = jnp.zeros((B,), dtype=jnp.bool_)
        b_ar = jnp.arange(B, dtype=jnp.int32)[:, None]
        face_safe = jnp.clip(face_bk, 0, 33)
        dama_yaku_ok = (face_bk >= 0) & (face_bk < 34) & (dama_yaku_34[b_ar, face_safe] >= 0.5)
    elif tok_pub is not None and tok_pub.shape[-1] >= 117:
        if tok_pub.dtype == jnp.uint16:
            dama_yaku_34 = lax.bitcast_convert_type(tok_pub[:, :34, 112], jnp.bfloat16).astype(
                jnp.float32
            )
            m38_cb = lax.bitcast_convert_type(tok_pub[:, 38, 114:117], jnp.bfloat16).astype(
                jnp.float32
            )
        else:
            dama_yaku_34 = tok_pub[:, :34, 112].astype(jnp.float32)
            m38_cb = tok_pub[:, 38, 114:117].astype(jnp.float32)
        cb_or_still4th = (m38_cb[:, 0] > 0.5) | (m38_cb[:, 2] > 0.5)
        b_ar = jnp.arange(B, dtype=jnp.int32)[:, None]
        face_safe = jnp.clip(face_bk, 0, 33)
        dama_yaku_ok = (face_bk >= 0) & (face_bk < 34) & (dama_yaku_34[b_ar, face_safe] >= 0.5)
    elif tok_pub is not None and tok_pub.shape[-1] >= 113:
        if tok_pub.dtype == jnp.uint16:
            dama_yaku_34 = lax.bitcast_convert_type(tok_pub[:, :34, 112], jnp.bfloat16).astype(
                jnp.float32
            )
        else:
            dama_yaku_34 = tok_pub[:, :34, 112].astype(jnp.float32)
        cb_or_still4th = jnp.zeros((B,), dtype=jnp.bool_)
        b_ar = jnp.arange(B, dtype=jnp.int32)[:, None]
        face_safe = jnp.clip(face_bk, 0, 33)
        dama_yaku_ok = (face_bk >= 0) & (face_bk < 34) & (dama_yaku_34[b_ar, face_safe] >= 0.5)
    else:
        cb_or_still4th = jnp.zeros((B,), dtype=jnp.bool_)
        dama_yaku_ok = jnp.zeros((B, K_MAX), dtype=jnp.bool_)

    hero_ok = (
        hero_mask.astype(jnp.bool_) if hero_mask is not None else jnp.ones((B,), dtype=jnp.bool_)
    )
    elig = (lc_i32 >= 2) & hero_ok

    is_win = valid_bk & ((kind_bk == _KIND_RON) | (kind_bk == _KIND_TSUMO))
    has_win = jnp.any(is_win, axis=-1)
    is_non_win = valid_bk & (~is_win)
    gate_cb = elig & cb_or_still4th & has_win & jnp.any(is_non_win, axis=-1)

    is_call = valid_bk & (
        (kind_bk == _KIND_CHI) | (kind_bk == _KIND_PON) | (kind_bk == _KIND_DAIMINKAN)
    )
    is_non_call = valid_bk & (~is_call)
    gate_meld = (
        elig & (~gate_cb) & (~has_win) & jnp.any(is_call, axis=-1) & jnp.any(is_non_call, axis=-1)
    )

    is_riichi = valid_bk & ((kind_bk == _KIND_RIICHI_DISCARD) | (decl_rii_bk > 0))
    matches_rii_face = jnp.any(
        is_riichi[:, None, :]
        & (face_bk[:, None, :] >= 0)
        & (face_bk[:, :, None] == face_bk[:, None, :]),
        axis=-1,
    )
    is_dama_yaku = (
        valid_bk
        & ((kind_bk == _KIND_DISCARD) | (kind_bk == _KIND_TSUMOGIRI))
        & (decl_rii_bk == 0)
        & matches_rii_face
        & dama_yaku_ok
    )
    gate_dama = (
        elig
        & (~gate_cb)
        & (~gate_meld)
        & (~has_win)
        & jnp.any(is_riichi, axis=-1)
        & jnp.any(is_dama_yaku, axis=-1)
    )

    has_gate = gate_cb | gate_meld | gate_dama
    gate_set_bk = jnp.where(
        gate_cb[:, None],
        is_non_win,
        jnp.where(gate_meld[:, None], is_call, jnp.where(gate_dama[:, None], is_dama_yaku, False)),
    )

    p_s = jnp.sum(jnp.where(gate_set_bk, p_old_bk, jnp.float32(0.0)), axis=-1)
    need_lift = has_gate & (p_s < q_fl) & ((jnp.float32(1.0) - p_s) > jnp.float32(1.0e-7))
    s_logits = jnp.where(gate_set_bk, masked_lp, jnp.float32(-1.0e30))
    p_s_cond = jnp.where(gate_set_bk, jax.nn.softmax(s_logits, axis=-1), jnp.float32(0.0))
    comp_scale = (jnp.float32(1.0) - q_fl) / jnp.maximum(
        jnp.float32(1.0) - p_s, jnp.float32(1.0e-7)
    )
    q_lifted = jnp.where(gate_set_bk, q_fl * p_s_cond, p_old_bk * comp_scale[:, None])
    q_lifted = jnp.where(valid_bk, q_lifted, jnp.float32(0.0))
    q_sum = jnp.sum(q_lifted, axis=-1, keepdims=True)
    q_lifted = jnp.where(
        valid_bk & (q_sum > jnp.float32(1.0e-30)),
        q_lifted / jnp.maximum(q_sum, jnp.float32(1.0e-30)),
        p_old_bk,
    )
    q_beh_bk = jnp.where(need_lift[:, None], q_lifted, p_old_bk)
    return q_beh_bk, p_old_bk


def sample_gumbel_with_commit_floor_dense_bk(
    rng_key: jax.Array,
    logits_bk: jax.Array,
    legal_counts: jax.Array,
    desc_bk: jax.Array,
    tok_pub: jax.Array | None,
    commit_floor: float,
    *,
    hero_mask: jax.Array | None = None,
    tokens_packed: tuple[jax.Array, jax.Array] | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Sample `a_t ~ q_beh_bk` while returning exact actor `old_logp_bk = log p_old`.

    Delegates directly to `sample_gumbel_actions_dense_bk` when `commit_floor <= 0.0` (0 overhead).
    """
    if float(commit_floor) <= 0.0:
        ch_local, _, old_logp_bk, _ = sample_gumbel_actions_dense_bk(
            rng_key, logits_bk, None, legal_counts, compute_chosen_logp=False
        )
        return ch_local, old_logp_bk

    B, K_MAX = logits_bk.shape
    slot_k = jnp.arange(K_MAX, dtype=jnp.int32)[None, :]
    lc_i32 = legal_counts.astype(jnp.int32)
    valid_bk = slot_k < lc_i32[:, None]
    masked = jnp.where(valid_bk, logits_bk.astype(jnp.float32), jnp.float32(-1.0e30))
    old_logp_bk = jnp.where(valid_bk, jax.nn.log_softmax(masked, axis=-1), jnp.float32(-1.0e30))
    q_beh_bk, _ = build_commitment_gate_q_beh_bk(
        old_logp_bk,
        lc_i32,
        desc_bk,
        tok_pub,
        commit_floor,
        hero_mask=hero_mask,
        tokens_packed=tokens_packed,
    )
    log_q_beh = jnp.where(
        valid_bk & (q_beh_bk > jnp.float32(0.0)),
        jnp.log(jnp.maximum(q_beh_bk, jnp.float32(1.0e-30))),
        jnp.float32(-1.0e30),
    )
    u = jax.random.uniform(
        rng_key, shape=(B, K_MAX), dtype=jnp.float32, minval=1.0e-7, maxval=1.0 - 1.0e-7
    )
    gumbel = -jnp.log(-jnp.log(u))
    noisy = jnp.where(valid_bk, log_q_beh + gumbel, jnp.float32(-1.0e30))
    chosen_local = jnp.argmax(noisy, axis=-1).astype(jnp.int32)
    chosen_local = jnp.clip(chosen_local, 0, jnp.maximum(lc_i32 - 1, 0))
    return chosen_local, old_logp_bk
