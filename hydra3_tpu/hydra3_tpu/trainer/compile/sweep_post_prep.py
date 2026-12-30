from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ...config import CAND_FEAT_COLS_V73, PRIV_EXTRA_COLS, PUBLIC_WIRE_WIDTH, TOK_EXT_COLS_V73
from ...kernels.stem_pack_3g_packed_vmem import TOK_META_ROWS as _TOK_META_ROWS
from ...kernels.stem_pack_3g_packed_vmem import TOK_TILE_U32_COLS as _TOK_TILE_U32_COLS
from ...model import forward_model


@dataclass
class SweepPostPrep:
    B_tot: Any
    T: Any
    boot_rp_tot: Any
    boot_u4_seat_tot: Any
    boot_v_exp_abs: Any
    num_cohorts: Any


def build_sweep_post_prep(
    *,
    B_micro: Any,
    Bc: Any,
    max_ev: Any,
    mu_u4_tbl: Any,
    privq_cfg: Any,
    rkops: Any,
    rl_cfg: Any,
    u4: Any,
    use_mu: Any,
) -> Any:
    def _sweep_post_prep(*, boot_pkts: Any, outcomes_tb: Any, privq_ema: Any) -> Any:
        num_cohorts = rl_cfg.num_cohorts
        T = rl_cfg.horizon
        B_tot = num_cohorts * Bc

        st_flat = jnp.concatenate([b.actor_seat for b in boot_pkts], axis=0)

        is_boot_packed = all(
            (b.tok_tile_u32 is not None) and (b.tok_meta_u16 is not None) for b in boot_pkts
        )
        boot_priv_parts = [
            lax.bitcast_convert_type(b.priv_extra_u16, jnp.bfloat16) for b in boot_pkts
        ]
        has_boot_ext = all(b.tok_ext_u16 is not None for b in boot_pkts)
        boot_ext_parts = (
            [
                lax.bitcast_convert_type(b.tok_ext_u16, jnp.bfloat16)  # type: ignore[arg-type]
                for b in boot_pkts
            ]
            if has_boot_ext
            else []
        )
        boot_ev_parts = [b.events_u32 for b in boot_pkts]
        boot_el_parts = [b.event_lens for b in boot_pkts]
        boot_tok_in: jax.Array | None = None
        boot_tok_packed: tuple[jax.Array, jax.Array] | None = None
        if is_boot_packed:
            boot_tile_parts = [b.tok_tile_u32 for b in boot_pkts]  # type: ignore[misc]
            boot_meta_parts = [
                lax.bitcast_convert_type(b.tok_meta_u16, jnp.bfloat16)  # type: ignore[arg-type]
                for b in boot_pkts
            ]
            if B_tot < B_micro:
                pad_b = B_micro - B_tot
                boot_tile_parts.append(jnp.zeros((pad_b, _TOK_TILE_U32_COLS), dtype=jnp.uint32))
                boot_meta_parts.append(jnp.zeros((pad_b, _TOK_META_ROWS, 128), dtype=jnp.bfloat16))
                boot_priv_parts.append(jnp.zeros((pad_b, 39, PRIV_EXTRA_COLS), dtype=jnp.bfloat16))
                if has_boot_ext:
                    boot_ext_parts.append(
                        jnp.zeros((pad_b, 39, TOK_EXT_COLS_V73), dtype=jnp.bfloat16)
                    )
                boot_ev_parts.append(jnp.zeros((pad_b, max_ev), dtype=jnp.uint32))
                boot_el_parts.append(jnp.zeros((pad_b,), dtype=jnp.int32))
            boot_tok_packed = (
                jnp.concatenate(boot_tile_parts, axis=0),  # type: ignore[arg-type]
                jnp.concatenate(boot_meta_parts, axis=0),
            )
        else:
            boot_tok_parts = [
                lax.bitcast_convert_type(
                    b.tok_pub_pad128_u16[:, :, :PUBLIC_WIRE_WIDTH],  # type: ignore[index]
                    jnp.bfloat16,
                )
                for b in boot_pkts
            ]
            if B_tot < B_micro:
                pad_b = B_micro - B_tot
                boot_tok_parts.append(jnp.zeros((pad_b, 39, PUBLIC_WIRE_WIDTH), dtype=jnp.bfloat16))
                boot_priv_parts.append(jnp.zeros((pad_b, 39, PRIV_EXTRA_COLS), dtype=jnp.bfloat16))
                if has_boot_ext:
                    boot_ext_parts.append(
                        jnp.zeros((pad_b, 39, TOK_EXT_COLS_V73), dtype=jnp.bfloat16)
                    )
                boot_ev_parts.append(jnp.zeros((pad_b, max_ev), dtype=jnp.uint32))
                boot_el_parts.append(jnp.zeros((pad_b,), dtype=jnp.int32))
            boot_tok_in = jnp.concatenate(boot_tok_parts, axis=0)
        boot_priv_in = jnp.concatenate(boot_priv_parts, axis=0)
        boot_ext_in = jnp.concatenate(boot_ext_parts, axis=0) if has_boot_ext else None
        boot_ev_in = jnp.concatenate(boot_ev_parts, axis=0)
        boot_el_in = jnp.concatenate(boot_el_parts, axis=0)

        boot_u4_seat_tot: jax.Array | None = None
        boot_u4_act_in: jax.Array = u4
        if use_mu and (outcomes_tb.boot_u4_seat_prof_id is not None) and (mu_u4_tbl is not None):
            boot_prof_tot = outcomes_tb.boot_u4_seat_prof_id.reshape(B_tot, 4)
            boot_u4_seat_tot = mu_u4_tbl[boot_prof_tot]  # [B_tot, 4_abs, 4_rank]
            boot_u4_act_tot = boot_u4_seat_tot[
                jnp.arange(B_tot, dtype=jnp.int32), st_flat.astype(jnp.int32) & 3
            ]
            if B_tot < B_micro:
                pad_b_u4 = B_micro - B_tot
                boot_u4_act_in = jnp.concatenate(
                    [
                        boot_u4_act_tot,
                        jnp.broadcast_to(u4[None, :], (pad_b_u4, 4)),
                    ],
                    axis=0,
                )
            else:
                boot_u4_act_in = boot_u4_act_tot

        use_unify_trunc_boot = bool(rl_cfg.unify_trunc_head and rl_cfg.use_q_boost)
        if use_unify_trunc_boot:
            boot_desc_parts = [b.desc_bk for b in boot_pkts]
            boot_lc_parts = [b.legal_counts for b in boot_pkts]
            has_boot_cf = all(b.cand_feat_u16 is not None for b in boot_pkts)
            boot_cf_parts = (
                [
                    lax.bitcast_convert_type(b.cand_feat_u16, jnp.bfloat16)  # type: ignore[arg-type]
                    for b in boot_pkts
                ]
                if has_boot_cf
                else []
            )
            assert all(d is not None for d in boot_desc_parts)
            assert all(lc is not None for lc in boot_lc_parts)
            if B_tot < B_micro:
                pad_b = B_micro - B_tot
                boot_desc_parts.append(jnp.zeros((pad_b, 32, 16), dtype=jnp.int8))
                boot_lc_parts.append(jnp.zeros((pad_b,), dtype=jnp.int32))
                if has_boot_cf:
                    boot_cf_parts.append(
                        jnp.zeros((pad_b, 32, CAND_FEAT_COLS_V73), dtype=jnp.bfloat16)
                    )
            boot_desc_in = jnp.concatenate(boot_desc_parts, axis=0)  # type: ignore[arg-type]
            boot_lc_in = jnp.concatenate(boot_lc_parts, axis=0)  # type: ignore[arg-type]
            boot_cf_in = jnp.concatenate(boot_cf_parts, axis=0) if has_boot_cf else None
            out_b = forward_model(
                privq_ema,
                privq_cfg,
                boot_tok_in,
                tokens_packed=boot_tok_packed,
                tokens_priv_extra_bf16=boot_priv_in,
                tokens_ext_bf16=boot_ext_in,
                events_u32=boot_ev_in,
                event_lens=boot_el_in,
                desc_bk=boot_desc_in,
                cand_feat_bf16=boot_cf_in,
                legal_counts=boot_lc_in,
                return_dense_bk=True,
                u4=boot_u4_act_in,
                skip_value_head=False,
                skip_belief_heads=True,
                kernel_ops=rkops,
            )
        else:
            boot_lc_in = None
            out_b = forward_model(
                privq_ema,
                privq_cfg,
                boot_tok_in,
                tokens_packed=boot_tok_packed,
                tokens_priv_extra_bf16=boot_priv_in,
                tokens_ext_bf16=boot_ext_in,
                events_u32=boot_ev_in,
                event_lens=boot_el_in,
                skip_value_head=False,
                skip_belief_heads=True,
                skip_encoded_output=True,
                kernel_ops=rkops,
            )
        assert out_b.rank4_logits is not None
        rp_rel = jax.nn.softmax(out_b.rank4_logits[:B_tot], axis=-1)
        abs_seats = jnp.arange(4, dtype=jnp.int32)[None, :]
        rel_for_abs = (abs_seats - st_flat[:, None]) & 3
        rel_mask = (rel_for_abs[:, :, None] == abs_seats[:, None, :]).astype(jnp.float32)
        boot_rp_tot = jnp.einsum("bar,brc->bac", rel_mask, rp_rel)

        boot_v_exp_abs: jax.Array | None = None
        if use_unify_trunc_boot:
            assert out_b.action_logits is not None and boot_lc_in is not None
            boot_beh_parts = [b.boot_beh_lp for b in boot_pkts]
            assert all(lp is not None for lp in boot_beh_parts)
            boot_beh_lp = jnp.concatenate(boot_beh_parts, axis=0).astype(jnp.float32)  # type: ignore[arg-type]
            boot_q_priv = out_b.action_logits[:B_tot].astype(jnp.float32)
            boot_lc_tot = boot_lc_in[:B_tot].astype(jnp.int32)
            slot_k_b = jnp.arange(32, dtype=jnp.int32)[None, :]
            boot_valid_bk = slot_k_b < boot_lc_tot[:, None]
            boot_p = jnp.where(boot_valid_bk, jnp.exp(boot_beh_lp), 0.0)
            boot_z = jnp.sum(boot_p, axis=-1)
            boot_v_num = jnp.sum(boot_p * boot_q_priv, axis=-1)
            boot_v_act = jnp.where(
                boot_z > 1.0e-7, boot_v_num / jnp.maximum(boot_z, 1.0e-30), boot_v_num
            )
            if boot_u4_seat_tot is not None:
                boot_v_state = jnp.einsum("bjr,bjr->bj", boot_rp_tot, boot_u4_seat_tot)
            else:
                boot_v_state = jnp.einsum("bjr,r->bj", boot_rp_tot, u4.astype(jnp.float32))
            act_seat_oh = (st_flat[:, None] == abs_seats) & ((boot_lc_tot > 0) & (boot_z > 1.0e-7))[
                :, None
            ]
            boot_v_exp_abs = jnp.where(act_seat_oh, boot_v_act[:, None], boot_v_state)
        return SweepPostPrep(
            B_tot=B_tot,
            T=T,
            boot_rp_tot=boot_rp_tot,
            boot_u4_seat_tot=boot_u4_seat_tot,
            boot_v_exp_abs=boot_v_exp_abs,
            num_cohorts=num_cohorts,
        )

    return _sweep_post_prep
