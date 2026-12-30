"""Sampling constants, intervention records, and helper utilities."""

from __future__ import annotations

import contextlib
import inspect
import logging
import math
import re
import weakref
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..config import (
    V72ModelConfig,
)
from ..model import ParamsDict
from ..single_interv import (
    SingleIntervConfig,
    TableExplorationState,
    reset_completed_tables,
    sample_single_intervention_dense_bk,
)

_LOG = logging.getLogger(__name__)
_EXPOSURE_SOLO_WARN_THRESHOLD: float = 0.15
_FN_KWARG_CACHE: weakref.WeakKeyDictionary[Any, dict[str, bool]] = weakref.WeakKeyDictionary()

ACTOR_QPUB_KEYS: tuple[str, ...] = ("scorer.w_q_pub_rank4", "scorer.b_q_pub_rank4")
DRAW_CV37_KEYS: tuple[str, ...] = (
    "draw_cv37.w_ctx",
    "draw_cv37.b_ctx",
    "draw_cv37.w_tile",
    "draw_cv37.w_red5",
    "draw_cv37.w_out",
    "draw_cv37.b_out",
)
_EDM2_STEP_SNAP_RE = re.compile(r"^actor\.edm2_[^.]+\.gen(\d+)\.safetensors$")

_V71_SEAT_61_63_MASK_NP = np.zeros((39, 64), dtype=np.bool_)
_V71_SEAT_61_63_MASK_NP[34:38, 61:64] = True
_V71_SEAT_61_63_MASK_NP.setflags(write=False)


class SingleIntervStepRec(NamedTuple):
    """Compact per-tick `[Bc]` TPU HBM record for single-intervention exploration."""

    log_d_after: jax.Array  # [Bc] f32 segment log D after step t
    log_alpha_seg_l: jax.Array  # [Bc] f32 log(alpha_seg * L_t) (-inf outside gate / pre-spent)
    w_prefix_before: jax.Array  # [Bc] f32 segment-conditional prefix weight W_seg_{t-1}
    gate_g01_u8: jax.Array  # [Bc, 32] u8 semantic gate map (0=OUT, 1=G0, 2=G1)
    cat_id_i8: jax.Array  # [Bc] i8 semantic gate category (-1 or 0..3)
    elig_mask: jax.Array  # [Bc] bool hero eligible turn
    trigger_now: jax.Array  # [Bc] bool intervention triggered on step t


class SingleIntervRawAll(NamedTuple):
    """Stacked `[N_steps, Bc, ...]` single-intervention rollout records + `[C, Bc]` spent init."""

    log_d_after: jax.Array  # [N_steps, Bc] f32
    log_alpha_seg_l: jax.Array  # [N_steps, Bc] f32
    w_prefix_before: jax.Array  # [N_steps, Bc] f32
    gate_g01_u8: jax.Array  # [N_steps, Bc, 32] u8
    cat_id_i8: jax.Array  # [N_steps, Bc] i8
    elig_mask: jax.Array  # [N_steps, Bc] bool
    trigger_now: jax.Array  # [N_steps, Bc] bool
    seg_spent_init: jax.Array  # [C, Bc] bool


def _sample_single_interv_hero_step(
    step_key: jax.Array,
    h_logits: jax.Array,  # [B_h, 32] f32 (scaled by inv_t if any)
    h_lc: jax.Array,  # [B_h] i32
    h_desc: jax.Array,  # [B_h, 32, 16] i8
    h_tok: jax.Array | None,  # [B_h, 39, 128] bf16/u16 (None when tokens_packed is given)
    si_state: TableExplorationState,  # [Bc]
    pending_td: jax.Array,  # [Bc] bool
    heldout_mask: jax.Array,  # [Bc] bool
    si_cfg: SingleIntervConfig,
    *,
    hero_gids: jax.Array | None = None,  # [B_h] i32 in 0..Bc-1 (Bc = padded slot)
    active_mask: jax.Array | None = None,  # [Bc] bool when hero_gids is None
    tokens_packed: tuple[jax.Array, jax.Array] | None = None,
) -> tuple[TableExplorationState, jax.Array, jax.Array, SingleIntervStepRec]:
    """Sample hero actions via Report #5 single-intervention and update `[Bc]` state in-place."""
    st_cur = reset_completed_tables(si_state, pending_td)
    Bc = int(st_cur.a_cum.shape[0])
    slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
    lc_i32 = h_lc.astype(jnp.int32)
    valid_bk = slot_k < lc_i32[:, None]
    pi0_lp_bk = jnp.where(
        valid_bk,
        jax.nn.log_softmax(jnp.where(valid_bk, h_logits.astype(jnp.float32), -1.0e30), axis=-1),
        -1.0e30,
    )
    if hero_gids is None:
        res = sample_single_intervention_dense_bk(
            step_key,
            pi0_lp_bk,
            valid_bk,
            h_desc,
            h_tok,
            st_cur,
            si_cfg,
            active_mask=active_mask,
            heldout_mask=heldout_mask,
            tokens_packed=tokens_packed,
        )
        ch_local = jnp.clip(res.chosen_local, 0, jnp.maximum(lc_i32 - 1, 0))
        rec = SingleIntervStepRec(
            log_d_after=res.log_d_after,
            log_alpha_seg_l=res.log_alpha_seg_l,
            w_prefix_before=res.w_seg_prefix_before,
            gate_g01_u8=res.gate_g01_u8,
            cat_id_i8=res.cat_id_i8,
            elig_mask=res.elig_mask,
            trigger_now=res.trigger_now,
        )
        return res.next_state, ch_local, pi0_lp_bk, rec

    gids_i32 = hero_gids.astype(jnp.int32)
    active_h = (gids_i32 >= 0) & (gids_i32 < Bc)
    safe_gids = jnp.where(active_h, gids_i32, jnp.int32(0))
    st_sub = jax.tree.map(lambda x: x[safe_gids], st_cur)
    ho_sub = heldout_mask[safe_gids]
    res = sample_single_intervention_dense_bk(
        step_key,
        pi0_lp_bk,
        valid_bk,
        h_desc,
        h_tok,
        st_sub,
        si_cfg,
        active_mask=active_h,
        heldout_mask=ho_sub,
        tokens_packed=tokens_packed,
    )
    ch_local = jnp.clip(res.chosen_local, 0, jnp.maximum(lc_i32 - 1, 0))
    dst_gids = jnp.where(active_h, gids_i32, jnp.int32(Bc))
    next_st = jax.tree.map(
        lambda full_arr, upd_arr: full_arr.at[dst_gids].set(upd_arr, mode="drop"),
        st_cur,
        res.next_state,
    )
    # Frozen opponent lanes carry forward exact segment log_d_seg from next_st so hanchan
    # completion or horizon end on an opponent tick preserves the table's exact segment W_T.
    l1m_cur = jnp.log1p(-jnp.minimum(next_st.a_cum, jnp.float32(1.0 - 1.0e-7)))
    l1m_st = jnp.log1p(-jnp.minimum(next_st.a_start, jnp.float32(1.0 - 1.0e-7)))
    a_rel = l1m_cur - l1m_st
    both_ni = jnp.isneginf(a_rel) & jnp.isneginf(next_st.log_b_seg)
    base_log_d_seg = jnp.where(
        next_st.seg_spent_at_start,
        jnp.float32(0.0),
        jnp.where(
            both_ni,
            jnp.float32(-jnp.inf),
            jnp.logaddexp(
                jnp.where(both_ni, jnp.float32(0.0), a_rel),
                jnp.where(both_ni, jnp.float32(0.0), next_st.log_b_seg),
            ),
        ),
    )
    rec = SingleIntervStepRec(
        log_d_after=base_log_d_seg.at[dst_gids].set(res.log_d_after, mode="drop"),
        log_alpha_seg_l=jnp.full((Bc,), -jnp.inf, dtype=jnp.float32)
        .at[dst_gids]
        .set(res.log_alpha_seg_l, mode="drop"),
        w_prefix_before=jnp.ones((Bc,), dtype=jnp.float32)
        .at[dst_gids]
        .set(res.w_seg_prefix_before, mode="drop"),
        gate_g01_u8=jnp.zeros((Bc, 32), dtype=jnp.uint8)
        .at[dst_gids]
        .set(res.gate_g01_u8, mode="drop"),
        cat_id_i8=jnp.full((Bc,), -1, dtype=jnp.int8).at[dst_gids].set(res.cat_id_i8, mode="drop"),
        elig_mask=jnp.zeros((Bc,), dtype=jnp.bool_).at[dst_gids].set(res.elig_mask, mode="drop"),
        trigger_now=jnp.zeros((Bc,), dtype=jnp.bool_)
        .at[dst_gids]
        .set(res.trigger_now, mode="drop"),
    )
    return next_st, ch_local, pi0_lp_bk, rec


def _si_f32_to_json(arr: jax.Array) -> list[float | None]:
    """Serialize FP32 1D array to strict JSON list (`-inf` encoded as `None`)."""
    vals = np.asarray(arr, dtype=np.float32).tolist()
    return [None if (math.isinf(x) and x < 0.0) else float(x) for x in vals]


def _si_json_to_f32(vals: list[Any], bc: int) -> np.ndarray:
    """Restore FP32 1D array from strict JSON list (`None` decoded as `-inf`)."""
    if len(vals) != bc:
        raise ValueError(f"Expected length {bc}, got {len(vals)}")
    return np.asarray(
        [-np.inf if (v is None) else float(v) for v in vals],
        dtype=np.float32,
    )


def _tok_pub_v73_to_v71_bf16(tok_pub_bf16: jax.Array) -> jax.Array:
    """Slice v7.2/v7.3 `[..., 39, >=64]` tokens to bit-exact v7.1 `[..., 39, 64]` BF16.

    `encode_actor_tokens_v72` copies `encode_actor_tokens_v71` into cols `0..63` and only writes
    cols `61..63` on seat rows `34..37` (tsumogiri / post-call / post-riichi streaks, always 0 in
    wire v4). Zeroing those 12 cells gives 100% bit-exact wire-v4 parity at 0 host CPU cost.
    """
    tok64 = tok_pub_bf16[..., :64]
    if tok64.dtype == jnp.uint16:
        tok64_bf16 = lax.bitcast_convert_type(tok64, jnp.bfloat16)
    elif tok64.dtype == jnp.bfloat16:
        tok64_bf16 = tok64
    else:
        tok64_bf16 = tok64.astype(jnp.bfloat16)
    mask = jnp.asarray(_V71_SEAT_61_63_MASK_NP)
    return jnp.where(mask, jnp.bfloat16(0.0), tok64_bf16)


def _fn_accepts_kwarg(fn: Any, kw: str) -> bool:
    """Cached signature probe so parallel Wave-4 ABI upgrades wire cleanly without breaking mocks."""
    per_fn: dict[str, bool] | None
    try:
        per_fn = _FN_KWARG_CACHE.get(fn)
    except TypeError:
        per_fn = None
    if per_fn is not None and kw in per_fn:
        return per_fn[kw]
    try:
        sig = inspect.signature(fn)
        param = sig.parameters.get(kw)
        ok = (
            param is not None
            and param.kind
            in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        ) or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    except (TypeError, ValueError):
        ok = False
    if per_fn is not None:
        per_fn[kw] = ok
    else:
        with contextlib.suppress(TypeError):
            _FN_KWARG_CACHE[fn] = {kw: ok}
    return ok


def ensure_actor_qpub_params(params: ParamsDict, cfg: V72ModelConfig) -> ParamsDict:
    """Zero-init missing ABC-1b Actor `scorer.{w,b}_q_pub_rank4` leaves cleanly."""
    if (
        cfg.is_priv_qcritic
        or cfg.uses_per_tile_readout
        or all(k in params for k in ACTOR_QPUB_KEYS)
    ):
        return params
    out = dict(params)
    if "scorer.w_q_pub_rank4" not in out:
        out["scorer.w_q_pub_rank4"] = jnp.zeros((4, cfg.width), dtype=jnp.float32)
    if "scorer.b_q_pub_rank4" not in out:
        out["scorer.b_q_pub_rank4"] = jnp.zeros((4,), dtype=jnp.float32)
    return out


def ensure_draw_cv37_params(
    params: ParamsDict,
    cfg: V72ModelConfig,
    *,
    seed: int = 202637,
) -> ParamsDict:
    """Initialize missing VR-3 A6c PrivQ `draw_cv37.*` leaves (zero-init output head)."""
    if (not cfg.is_priv_qcritic) or all(k in params for k in DRAW_CV37_KEYS):
        return params
    out = dict(params)
    W = int(cfg.width)
    rng = np.random.default_rng(int(seed))
    if "draw_cv37.w_ctx" not in out:
        out["draw_cv37.w_ctx"] = jnp.asarray(
            rng.normal(0.0, 1.0 / math.sqrt(float(2 * W)), size=(128, 2 * W)).astype(np.float32)
        )
    if "draw_cv37.b_ctx" not in out:
        out["draw_cv37.b_ctx"] = jnp.zeros((128,), dtype=jnp.float32)
    if "draw_cv37.w_tile" not in out:
        out["draw_cv37.w_tile"] = jnp.asarray(
            rng.normal(0.0, 1.0 / math.sqrt(float(W)), size=(128, W)).astype(np.float32)
        )
    if "draw_cv37.w_red5" not in out:
        out["draw_cv37.w_red5"] = jnp.zeros((128, 128), dtype=jnp.float32)
    if "draw_cv37.w_out" not in out:
        out["draw_cv37.w_out"] = jnp.zeros((4, 128), dtype=jnp.float32)
    if "draw_cv37.b_out" not in out:
        out["draw_cv37.b_out"] = jnp.zeros((4,), dtype=jnp.float32)
    return out


def prune_edm2_step_snapshots(out_dir: str | Path, max_snaps: int) -> list[Path]:
    """Prune oldest step-tagged `actor.edm2_*.genXXXXX.safetensors` timestamps beyond `max_snaps`.

    Groups snapshots by generation timestamp so paired sigma tracks (e.g. `edm2_0p05` and
    `edm2_0p10`) remain strictly aligned for post-hoc EDM2 synthesis.
    """
    cap = int(max_snaps)
    if cap <= 0:
        return []
    root = Path(out_dir)
    if not root.is_dir():
        return []
    by_gen: dict[int, list[Path]] = {}
    for p in root.glob("actor.edm2_*.gen*.safetensors"):
        m = _EDM2_STEP_SNAP_RE.match(p.name)
        if m is None:
            continue
        g = int(m.group(1))
        by_gen.setdefault(g, []).append(p)
    if len(by_gen) <= cap:
        return []
    ordered_gens = sorted(by_gen.keys())
    prune_gens = ordered_gens[: len(ordered_gens) - cap]
    removed: list[Path] = []
    for g in prune_gens:
        for p in sorted(by_gen[g]):
            try:
                p.unlink(missing_ok=True)
                removed.append(p)
            except OSError:
                pass
    return removed
