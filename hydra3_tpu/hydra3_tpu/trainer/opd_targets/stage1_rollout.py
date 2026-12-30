"""Stage-1 PrivQ rollout, padding, and reduction for OPD hybrid targets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import numpy as np

from ...config import CAND_FEAT_COLS_V73, PRIV_EXTRA_COLS, TOK_EXT_COLS_V73
from ..infer_params import _rollout_to_eval_infer
from ..league_metrics_helpers import _put_tuple
from ..raw_unpack_split import _prefetch_d2h
from ..raw_views import RolloutInferParams


@dataclass
class Stage1Result:
    old_p_d: jax.Array
    lc_p_d: jax.Array
    desc_p_d: jax.Array
    tok_p_d: jax.Array
    q0_p_d: jax.Array
    ll_p_d: jax.Array
    wv_p_d: jax.Array
    w_norm_d: jax.Array
    ess_ratio_d: jax.Array
    valid_frac_d: jax.Array
    cb_mask_d: jax.Array
    cert_top_d: jax.Array
    q0_pad: np.ndarray
    q_bar_h: Any
    cb_h: Any
    opp_rii_h: Any
    esc_mask: np.ndarray


def rollout_opd_stage1(
    self: Any,
    privq_ema_infer: RolloutInferParams,
    tok_k: np.ndarray,
    ev_k: np.ndarray,
    el_k: np.ndarray,
    desc_k: np.ndarray,
    lc_k: np.ndarray,
    priv_all: np.ndarray,
    tok_ext_k: np.ndarray | None,
    cand_feat_k: np.ndarray | None,
    old_k: np.ndarray,
    ll_delta_all: np.ndarray,
    wvalid_all: np.ndarray,
    wave_g: int,
    g_cnt: int,
    max_roots: int,
    k_worlds: int,
) -> Stage1Result:
    q_priv_0 = np.zeros((g_cnt, k_worlds, 32), dtype=np.float32)
    q_wave_futs: list[tuple[int, int, jax.Array]] = []
    max_ev_opd = self._max_events
    for off in range(0, g_cnt, wave_g):
        take = min(wave_g, g_cnt - off)
        if take == wave_g:
            t_w, e_w, el_w, d_w, lc_w, p_w = (
                tok_k[off : off + take],
                ev_k[off : off + take],
                el_k[off : off + take],
                desc_k[off : off + take],
                lc_k[off : off + take],
                priv_all[off : off + take],
            )
            ext_w = tok_ext_k[off : off + take] if tok_ext_k is not None else None
            cf_w = cand_feat_k[off : off + take] if cand_feat_k is not None else None
        else:
            t_w = np.zeros((wave_g, 39, 128), dtype=np.uint16)
            e_w = np.zeros((wave_g, max_ev_opd), dtype=np.uint32)
            el_w = np.zeros((wave_g,), dtype=np.int32)
            d_w = np.zeros((wave_g, 32, 16), dtype=np.int8)
            lc_w = np.ones((wave_g,), dtype=np.int32)
            p_w = np.zeros((wave_g, k_worlds, 39, PRIV_EXTRA_COLS), dtype=np.uint16)
            t_w[:take] = tok_k[off : off + take]
            e_w[:take] = ev_k[off : off + take]
            el_w[:take] = el_k[off : off + take]
            d_w[:take] = desc_k[off : off + take]
            lc_w[:take] = lc_k[off : off + take]
            p_w[:take] = priv_all[off : off + take]
            if tok_ext_k is not None:
                ext_w = np.zeros((wave_g, 39, TOK_EXT_COLS_V73), dtype=np.uint16)
                ext_w[:take] = tok_ext_k[off : off + take]
            else:
                ext_w = None
            if cand_feat_k is not None:
                cf_w = np.zeros((wave_g, 32, CAND_FEAT_COLS_V73), dtype=np.uint16)
                cf_w[:take] = cand_feat_k[off : off + take]
            else:
                cf_w = None
        s1_raw: tuple[Any, ...] = (t_w, e_w, el_w, d_w, lc_w, p_w)
        if self._has_tok_ext and ext_w is not None:
            s1_raw = s1_raw + (ext_w,)
            if self._has_cand_feat and cf_w is not None:
                s1_raw = s1_raw + (cf_w,)
        q_w_d = self._opd_stage1_fn(
            (
                _rollout_to_eval_infer(privq_ema_infer)
                if ((not self._has_tok_ext) and isinstance(privq_ema_infer, RolloutInferParams))
                else privq_ema_infer
            ),
            *_put_tuple(s1_raw, self._sharding),
        )
        _prefetch_d2h(q_w_d)
        q_wave_futs.append((off, take, q_w_d))
    if q_wave_futs:
        q_waves_h = jax.device_get([f[2] for f in q_wave_futs])
        for (off, take, _), q_w_h in zip(q_wave_futs, q_waves_h):
            q_priv_0[off : off + take] = np.asarray(q_w_h, dtype=np.float32)[:take]

    # P1-10 FIX: pad Stage-1 reduction to static [max_roots, ...] inside ONE @jax.jit.
    if g_cnt == max_roots:
        old_pad = old_k
        lc_pad = lc_k
        desc_pad = desc_k
        tok_pad = tok_k
        q0_pad = q_priv_0
        ll_pad = ll_delta_all
        wv_pad = wvalid_all
    else:
        old_pad = np.zeros((max_roots, 32), dtype=np.float32)
        lc_pad = np.zeros((max_roots,), dtype=np.int32)
        desc_pad = np.zeros((max_roots, 32, 16), dtype=np.int8)
        tok_pad = np.zeros((max_roots, 39, 128), dtype=np.uint16)
        q0_pad = np.zeros((max_roots, k_worlds, 32), dtype=np.float32)
        ll_pad = np.zeros((max_roots, k_worlds), dtype=np.float32)
        wv_pad = np.zeros((max_roots, k_worlds), dtype=np.uint8)
        old_pad[:g_cnt] = old_k
        lc_pad[:g_cnt] = lc_k
        desc_pad[:g_cnt] = desc_k
        tok_pad[:g_cnt] = tok_k
        q0_pad[:g_cnt] = q_priv_0
        ll_pad[:g_cnt] = ll_delta_all
        wv_pad[:g_cnt] = wvalid_all

    old_p_d, lc_p_d, desc_p_d, tok_p_d, q0_p_d, ll_p_d, wv_p_d = _put_tuple(
        (old_pad, lc_pad, desc_pad, tok_pad, q0_pad, ll_pad, wv_pad), self._sharding
    )
    (
        w_norm_d,
        ess_ratio_d,
        valid_frac_d,
        cb_mask_d,
        cert_top_d,
        opp_rii_d,
        q_bar_0_d,
        esc_mask_d,
    ) = self._opd_stage1_reduce_fn(old_p_d, lc_p_d, desc_p_d, tok_p_d, q0_p_d, ll_p_d, wv_p_d)
    q_bar_h, cb_h, opp_rii_h, esc_h = jax.device_get((q_bar_0_d, cb_mask_d, opp_rii_d, esc_mask_d))
    esc_mask = np.asarray(esc_h[:g_cnt], dtype=np.bool_)

    return Stage1Result(
        old_p_d=old_p_d,
        lc_p_d=lc_p_d,
        desc_p_d=desc_p_d,
        tok_p_d=tok_p_d,
        q0_p_d=q0_p_d,
        ll_p_d=ll_p_d,
        wv_p_d=wv_p_d,
        w_norm_d=w_norm_d,
        ess_ratio_d=ess_ratio_d,
        valid_frac_d=valid_frac_d,
        cb_mask_d=cb_mask_d,
        cert_top_d=cert_top_d,
        q0_pad=q0_pad,
        q_bar_h=q_bar_h,
        cb_h=cb_h,
        opp_rii_h=opp_rii_h,
        esc_mask=esc_mask,
    )
