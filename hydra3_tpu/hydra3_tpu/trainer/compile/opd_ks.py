from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ...config import PUBLIC_WIRE_WIDTH
from ...kernels.stem_pack_3g_packed_vmem import TOK_META_ROWS as _TOK_META_ROWS
from ...kernels.stem_pack_3g_packed_vmem import TOK_TILE_U32_COLS as _TOK_TILE_U32_COLS
from ...kernels.stem_pack_3g_packed_vmem import unpack_tok_pub_packed_jax
from ..constants_sampling import _tok_pub_v73_to_v71_bf16
from ..misc_helpers import _extract_cert_top_mask
from ..packets import OpdTargetsAll, PackedRolloutGroup
from .compiled_fns import CompileInputs


@dataclass
class OpdKsFns:
    compute_opd_1ply_targets: Any = None
    ks_teacher_full_fn: Any = None
    ks_teacher_compact_fn: Any = None
    ks_teacher_compact_sp_fn: Any = None


def build_opd_ks(
    inputs: CompileInputs, *, B_micro: Any, actor_cfg: Any, n_grp_total: Any, rl_cfg: Any
) -> OpdKsFns:
    compute_opd_1ply_targets: Any = None
    ks_teacher_full_fn: Any = None
    ks_teacher_compact_fn: Any = None
    ks_teacher_compact_sp_fn: Any = None
    if inputs._opd_mode == "1ply":
        from ...search_opd_tpu import (
            compute_hard_turn_mask,
            compute_purified_search_target,
            extract_public_turn_flags,
        )

        opd_use_eq_1ply = bool(rl_cfg.kl_ema_beta > 0.0 or rl_cfg.opd_beta_eq > 0.0)

        @jax.jit
        def compute_opd_1ply_targets_fn(
            pkts_all: PackedRolloutGroup,
            old_all: jax.Array,
            ema_all: jax.Array,
            q_all: jax.Array,
            hero_all: jax.Array,
        ) -> OpdTargetsAll:
            def _one_grp(args):
                tok_g, desc_g, lc_g, old_g, ema_g, q_g, hero_g = args
                flags = extract_public_turn_flags(desc_g, lc_g, tok_g)
                cert_top_g = _extract_cert_top_mask(flags, desc_g, lc_g, tok_g)
                hard_g = compute_hard_turn_mask(
                    old_g,
                    lc_g,
                    desc_g,
                    tok_g,
                    margin_thr=rl_cfg.opd_hard_margin_thr,
                ) & hero_g.astype(jnp.bool_)
                ones_g = jnp.ones((B_micro,), dtype=jnp.float32)
                tgt = compute_purified_search_target(
                    old_g,
                    lc_g,
                    q_g[:, None, :],
                    ones_g[:, None],
                    ones_g,
                    ones_g,
                    eq_logits=(ema_g if opd_use_eq_1ply else None),
                    cert_bottom_mask=flags.cert_bottom_mask,
                    cert_top_mask=cert_top_g,
                    tau_opd=rl_cfg.opd_tau,
                    beta_eq=rl_cfg.opd_beta_eq,
                    c_q=rl_cfg.opd_c_q,
                    welch_z0=0.0,
                )
                return OpdTargetsAll(
                    sigma_star=tgt.sigma_star,
                    hard_mask=hard_g,
                    surp_w=tgt.w_surp,
                    delta_jensen=tgt.delta_jensen,
                    gamma_purif=tgt.gamma_purif,
                )

            if pkts_all.tok_tile_u32 is not None and pkts_all.tok_meta_bf16 is not None:

                def _one_grp_packed(args):
                    tile_g, meta_g, desc_g, lc_g, old_g, ema_g, q_g, hero_g = args
                    tok_g = unpack_tok_pub_packed_jax(
                        tile_g,
                        meta_g,
                        s3_zero_suited_green=bool(actor_cfg.enable_s3_equiv),
                    )
                    return _one_grp((tok_g, desc_g, lc_g, old_g, ema_g, q_g, hero_g))

                return lax.map(
                    _one_grp_packed,
                    (
                        pkts_all.tok_tile_u32,
                        pkts_all.tok_meta_bf16,
                        pkts_all.desc_bk,
                        pkts_all.legal_counts,
                        old_all,
                        ema_all,
                        q_all,
                        hero_all,
                    ),
                )
            assert pkts_all.tok_pub_bf16 is not None
            return lax.map(
                _one_grp,
                (
                    pkts_all.tok_pub_bf16,
                    pkts_all.desc_bk,
                    pkts_all.legal_counts,
                    old_all,
                    ema_all,
                    q_all,
                    hero_all,
                ),
            )

        compute_opd_1ply_targets = compute_opd_1ply_targets_fn

    if inputs._has_kickstart:
        from ...ext.hydra711_net import hydra711_forward_batch

        assert inputs._ks_teacher_params is not None and inputs._ks_teacher_cfg is not None
        ks_params = inputs._ks_teacher_params
        ks_vmem_w = inputs._ks_vmem_weights
        ks_scorer_w = inputs._ks_scorer_weights
        ks_use_pallas = inputs._ks_use_pallas
        ks_softcap = float(inputs._ks_teacher_cfg.logit_softcap)
        ks_rms_eps = float(inputs._ks_teacher_cfg.rms_eps)
        ks_inv_temp = jnp.float32(1.0 / float(inputs._kickstart_temp))
        ks_slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
        n_tot_rows_ks = n_grp_total * B_micro

        def _ks_score_one_group(
            tok_m: jax.Array,
            desc_m: jax.Array,
            lc_m: jax.Array,
        ) -> jax.Array:
            tok_v71 = _tok_pub_v73_to_v71_bf16(tok_m)
            cands_40 = jnp.pad(desc_m, ((0, 0), (0, 8), (0, 0)), constant_values=jnp.int8(-1))
            n_leg_32 = jnp.clip(lc_m.astype(jnp.int32), 0, 32)
            logits_40, _ = hydra711_forward_batch(
                ks_params,
                tok_v71,
                cands_40,
                n_leg_32,
                precision="bf16",
                logit_softcap=ks_softcap,
                rms_eps=ks_rms_eps,
                factored_scorer=True,
                use_pallas=ks_use_pallas,
                packed_vmem_weights=ks_vmem_w,
                packed_scorer_weights=ks_scorer_w,
            )
            logits_32 = logits_40[:, :32].astype(jnp.float32)
            valid_bk = ks_slot_k < n_leg_32[:, None]
            masked = jnp.where(valid_bk, logits_32 * ks_inv_temp, jnp.float32(-1.0e30))
            lp = jax.nn.log_softmax(masked, axis=-1)
            return jnp.where(valid_bk, lp, jnp.float32(-1.0e30))

        @jax.jit
        def _ks_teacher_full_impl(pkts_all: PackedRolloutGroup) -> jax.Array:
            if pkts_all.tok_tile_u32 is not None and pkts_all.tok_meta_bf16 is not None:

                def _body_pk(_, xs):
                    tile_m, meta_m, desc_m, lc_m = xs
                    tok_m = unpack_tok_pub_packed_jax(
                        tile_m,
                        meta_m,
                        s3_zero_suited_green=bool(actor_cfg.enable_s3_equiv),
                    )
                    return None, _ks_score_one_group(tok_m, desc_m, lc_m)

                _, lp_all = lax.scan(
                    _body_pk,
                    None,
                    (
                        pkts_all.tok_tile_u32,
                        pkts_all.tok_meta_bf16,
                        pkts_all.desc_bk,
                        pkts_all.legal_counts,
                    ),
                )
                return lp_all

            def _body(_, xs):
                tok_m, desc_m, lc_m = xs
                return None, _ks_score_one_group(tok_m, desc_m, lc_m)

            assert pkts_all.tok_pub_bf16 is not None
            _, lp_all = lax.scan(
                _body,
                None,
                (pkts_all.tok_pub_bf16, pkts_all.desc_bk, pkts_all.legal_counts),
            )
            return lp_all

        def _make_ks_compact_fn(n_cmp_grp: int):
            k_cap_rows = n_cmp_grp * B_micro

            @jax.jit
            def _ks_teacher_compact_impl(
                pkts_all: PackedRolloutGroup,
                gather_idx: jax.Array,
                inv_idx: jax.Array,
            ) -> jax.Array:
                desc_flat = pkts_all.desc_bk.reshape(n_tot_rows_ks, 32, 16)
                lc_flat = pkts_all.legal_counts.reshape(n_tot_rows_ks)
                if pkts_all.tok_tile_u32 is not None and pkts_all.tok_meta_bf16 is not None:
                    tile_flat = pkts_all.tok_tile_u32.reshape(n_tot_rows_ks, _TOK_TILE_U32_COLS)
                    meta_flat = pkts_all.tok_meta_bf16.reshape(n_tot_rows_ks, _TOK_META_ROWS, 128)

                    def _body_pk(_, idx_m: jax.Array):
                        tok_m = unpack_tok_pub_packed_jax(
                            tile_flat[idx_m],
                            meta_flat[idx_m],
                            s3_zero_suited_green=bool(actor_cfg.enable_s3_equiv),
                        )
                        return None, _ks_score_one_group(tok_m, desc_flat[idx_m], lc_flat[idx_m])

                    _, lp_cmp_g = lax.scan(_body_pk, None, gather_idx)
                else:
                    assert pkts_all.tok_pub_bf16 is not None
                    tok_flat = pkts_all.tok_pub_bf16.reshape(n_tot_rows_ks, 39, PUBLIC_WIRE_WIDTH)

                    def _body(_, idx_m: jax.Array):
                        return None, _ks_score_one_group(
                            tok_flat[idx_m], desc_flat[idx_m], lc_flat[idx_m]
                        )

                    _, lp_cmp_g = lax.scan(_body, None, gather_idx)
                lp_with_pad = jnp.concatenate(
                    [
                        lp_cmp_g.reshape(k_cap_rows, 32),
                        jnp.full((1, 32), jnp.float32(-1.0e30), dtype=jnp.float32),
                    ],
                    axis=0,
                )
                return lp_with_pad[inv_idx]

            return _ks_teacher_compact_impl

        ks_teacher_full_fn = _ks_teacher_full_impl
        ks_teacher_compact_fn = (
            _make_ks_compact_fn(inputs._ema_compact_groups) if inputs._can_compact_ema else None
        )
        ks_teacher_compact_sp_fn = (
            ks_teacher_compact_fn
            if (
                inputs._can_compact_ema
                and inputs._ema_compact_groups_sp == inputs._ema_compact_groups
            )
            else (
                _make_ks_compact_fn(inputs._ema_compact_groups_sp)
                if inputs._ema_compact_groups_sp > 0
                else None
            )
        )
    return OpdKsFns(
        compute_opd_1ply_targets=compute_opd_1ply_targets,
        ks_teacher_full_fn=ks_teacher_full_fn,
        ks_teacher_compact_fn=ks_teacher_compact_fn,
        ks_teacher_compact_sp_fn=ks_teacher_compact_sp_fn,
    )
