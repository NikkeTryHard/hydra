"""Target reduction and output packing for OPD hybrid targets."""

from __future__ import annotations

from typing import Any

import jax
import numpy as np

from ..league_metrics_helpers import _put_one, _put_tuple
from ..packets import OpdTargetsAll


def finalize_opd_targets(
    self: Any,
    kept_roots: list[tuple[Any, ...]],
    g_cnt: int,
    max_roots: int,
    use_eq_anchor: bool,
    ema_k: np.ndarray | None,
    old_p_d: jax.Array,
    lc_p_d: jax.Array,
    desc_p_d: jax.Array,
    q0_p_d: jax.Array,
    w_norm_d: jax.Array,
    ess_ratio_d: jax.Array,
    valid_frac_d: jax.Array,
    cb_mask_d: jax.Array,
    cert_top_d: jax.Array,
    sh_mask_pad: np.ndarray,
    u_leaf_pad: np.ndarray | None,
    sigma_out: np.ndarray,
    hard_out: np.ndarray,
    surp_out: np.ndarray,
    jensen_out: np.ndarray,
    gamma_out: np.ndarray,
) -> OpdTargetsAll:
    if use_eq_anchor and ema_k is not None:
        if g_cnt == max_roots:
            ema_pad = ema_k
        else:
            ema_pad = np.zeros((max_roots, 32), dtype=np.float32)
            ema_pad[:g_cnt] = ema_k
        ema_p_d = _put_one(ema_pad, self._sharding)
    else:
        ema_p_d = old_p_d

    if u_leaf_pad is not None:
        sh_mask_d, u_leaf_d = _put_tuple((sh_mask_pad, u_leaf_pad), self._sharding)
    else:
        sh_mask_d = _put_one(sh_mask_pad, self._sharding)
        u_leaf_d = q0_p_d

    sig_d, surp_d, jen_d, gam_d = self._opd_target_reduce_fn(
        old_p_d,
        ema_p_d,
        lc_p_d,
        desc_p_d,
        q0_p_d,
        w_norm_d,
        ess_ratio_d,
        valid_frac_d,
        sh_mask_d,
        u_leaf_d,
        cb_mask_d,
        cert_top_d,
    )
    sig_np, surp_np, jen_np, gam_np = jax.device_get((sig_d, surp_d, jen_d, gam_d))
    for idx_k, root in enumerate(kept_roots):
        gi, ri = root[0], root[1]
        sigma_out[gi, ri] = sig_np[idx_k]
        hard_out[gi, ri] = True
        surp_out[gi, ri] = float(surp_np[idx_k])
        jensen_out[gi, ri] = float(jen_np[idx_k])
        gamma_out[gi, ri] = float(gam_np[idx_k])
    return OpdTargetsAll(
        *_put_tuple((sigma_out, hard_out, surp_out, jensen_out, gamma_out), self._sharding)
    )
