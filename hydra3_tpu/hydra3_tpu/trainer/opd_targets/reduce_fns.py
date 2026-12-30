"""Hard-mask and reduction JIT builders for OPD hybrid targets."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ...search_opd_tpu import (
    compute_ess_bayes_weights,
    compute_hard_turn_mask,
    compute_purified_search_target,
    extract_public_turn_flags,
    select_stage2_escalation,
)
from ..misc_helpers import _extract_cert_top_mask


def ensure_opd_hard_mask_fn(
    self: Any,
    rl_cfg: Any,
    n_grp_total: int,
    b_micro: int,
) -> None:
    if self._opd_hard_mask_fn is None:
        margin_thr_loc = float(rl_cfg.opd_hard_margin_thr)
        n_grp_hm = int(n_grp_total)
        b_micro_hm = int(b_micro)

        @jax.jit
        def _opd_hard_mask_jit(
            old_t: jax.Array,
            ema_t: jax.Array,
            g_idx: jax.Array,
            r_idx: jax.Array,
            lc_p: jax.Array,
            desc_p: jax.Array,
            tok_p: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            # Pure-MXU one-hot scan gather over groups (0 SparseCore gather, exact FP32).
            oh_all = jax.nn.one_hot(
                jnp.clip(r_idx.astype(jnp.int32), 0, b_micro_hm - 1),
                b_micro_hm,
                dtype=jnp.bfloat16,
            )
            pair_all = jnp.concatenate(
                [
                    jnp.where(jnp.isfinite(old_t), old_t.astype(jnp.float32), -1.0e30),
                    jnp.where(jnp.isfinite(ema_t), ema_t.astype(jnp.float32), -1.0e30),
                ],
                axis=-1,
            )
            g_ids_ar = jnp.arange(n_grp_hm, dtype=jnp.int32)
            g_idx_i32 = g_idx.astype(jnp.int32)

            def _gather_grp_body(
                acc: jax.Array, xs: tuple[jax.Array, jax.Array]
            ) -> tuple[jax.Array, None]:
                g_cur, pair_g = xs
                w_g = jnp.where((g_idx_i32 == g_cur)[:, None], oh_all, jnp.bfloat16(0.0)).astype(
                    jnp.float32
                )
                hit_g = lax.dot_general(
                    w_g,
                    pair_g,
                    (((1,), (0,)), ((), ())),
                    precision=lax.Precision.HIGHEST,
                    preferred_element_type=jnp.float32,
                )
                return acc + hit_g, None

            pair_g, _ = lax.scan(
                _gather_grp_body,
                jnp.zeros((g_idx.shape[0], 64), dtype=jnp.float32),
                (g_ids_ar, pair_all),
            )
            old_g = pair_g[:, :32]
            ema_g = pair_g[:, 32:]
            hard_m = compute_hard_turn_mask(old_g, lc_p, desc_p, tok_p, margin_thr=margin_thr_loc)
            return hard_m, old_g, ema_g

        self._opd_hard_mask_fn = _opd_hard_mask_jit


def ensure_opd_stage1_reduce_fn(self: Any, rl_cfg: Any) -> None:
    if self._opd_stage1_reduce_fn is None:
        tau_s1_loc = float(rl_cfg.opd_tau)

        @jax.jit
        def _opd_stage1_reduce_jit(
            old_p: jax.Array,
            lc_p: jax.Array,
            desc_p: jax.Array,
            tok_p: jax.Array,
            q0_p: jax.Array,
            ll_p: jax.Array,
            wv_p: jax.Array,
        ) -> tuple[
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
        ]:
            w_norm_r, ess_r, vfrac_r = compute_ess_bayes_weights(ll_p, wv_p)
            flags_r = extract_public_turn_flags(desc_p, lc_p, tok_p)
            cert_top_r = _extract_cert_top_mask(flags_r, desc_p, lc_p, tok_p)
            q_bar_r = jnp.einsum("gk,gka->ga", w_norm_r, q0_p)
            esc_r = select_stage2_escalation(
                old_p,
                q_bar_r,
                lc_p,
                flags_r.is_riichi_node,
                flags_r.is_oorasu,
                tau=tau_s1_loc,
                desc_bk=desc_p,
            )
            return (
                w_norm_r,
                ess_r,
                vfrac_r,
                flags_r.cert_bottom_mask,
                cert_top_r,
                flags_r.is_opp_riichi,
                q_bar_r,
                esc_r,
            )

        self._opd_stage1_reduce_fn = _opd_stage1_reduce_jit


def ensure_opd_target_reduce_fn(self: Any, rl_cfg: Any) -> None:
    if self._opd_target_reduce_fn is None:
        tau_t_loc = float(rl_cfg.opd_tau)
        beta_eq_loc = float(rl_cfg.opd_beta_eq)
        c_q_loc = float(rl_cfg.opd_c_q)
        z0_loc = float(rl_cfg.opd_purif_z0)

        @jax.jit
        def _opd_target_reduce_jit(
            old_p: jax.Array,
            ema_p: jax.Array,
            lc_p: jax.Array,
            desc_p: jax.Array,
            q0_p: jax.Array,
            w_norm_p: jax.Array,
            ess_p: jax.Array,
            vfrac_p: jax.Array,
            sh_mask_p: jax.Array,
            u_leaf_p: jax.Array,
            cb_mask_p: jax.Array,
            ct_mask_p: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            tgt_r = compute_purified_search_target(
                old_p,
                lc_p,
                q0_p,
                w_norm_p,
                ess_p,
                vfrac_p,
                shortlist_mask=sh_mask_p,
                u_leaf=u_leaf_p,
                eq_logits=ema_p,
                cert_bottom_mask=cb_mask_p,
                cert_top_mask=ct_mask_p,
                desc_bk=desc_p,
                tau_opd=tau_t_loc,
                beta_eq=beta_eq_loc,
                c_q=c_q_loc,
                welch_z0=z0_loc,
            )
            return tgt_r.sigma_star, tgt_r.w_surp, tgt_r.delta_jensen, tgt_r.gamma_purif

        self._opd_target_reduce_fn = _opd_target_reduce_jit
