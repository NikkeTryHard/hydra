from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ...config import CAND_FEAT_COLS_V73, PUBLIC_WIRE_WIDTH, TOK_EXT_COLS_V73
from ...kernels.stem_pack_3g_packed_vmem import TOK_META_ROWS as _TOK_META_ROWS
from ...kernels.stem_pack_3g_packed_vmem import TOK_TILE_U32_COLS as _TOK_TILE_U32_COLS
from ...model import ParamsDict, forward_model
from ..packets import PackedRolloutGroup, _pkt_tokens_args


@dataclass
class SweepScans:
    _run_ema_compact_scan: Any
    _run_ema_full_scan: Any


def build_sweep_scans(
    *, B_micro: Any, actor_cfg: Any, max_ev: Any, n_grp_total: Any, rkops: Any, skip_q_pub_kw: Any
) -> SweepScans:
    def _run_ema_compact_scan(
        actor_ema: ParamsDict,
        pkts_all: PackedRolloutGroup,
        ema_gather_idx: jax.Array,
        ema_inv_idx: jax.Array,
        k_groups: int,
    ) -> jax.Array:
        n_tot_rows = n_grp_total * B_micro
        k_cap_rows = int(k_groups) * B_micro
        is_pkts_packed = (pkts_all.tok_tile_u32 is not None) and (
            pkts_all.tok_meta_bf16 is not None
        )
        tok_flat = (
            None
            if is_pkts_packed
            else pkts_all.tok_pub_bf16.reshape(  # type: ignore[union-attr]
                n_tot_rows, 39, PUBLIC_WIRE_WIDTH
            )
        )
        tile_flat = (
            pkts_all.tok_tile_u32.reshape(n_tot_rows, _TOK_TILE_U32_COLS)
            if (is_pkts_packed and pkts_all.tok_tile_u32 is not None)
            else None
        )
        meta_flat = (
            pkts_all.tok_meta_bf16.reshape(n_tot_rows, _TOK_META_ROWS, 128)
            if (is_pkts_packed and pkts_all.tok_meta_bf16 is not None)
            else None
        )
        tok_ext_flat = (
            pkts_all.tok_ext_bf16.reshape(n_tot_rows, 39, TOK_EXT_COLS_V73)
            if pkts_all.tok_ext_bf16 is not None
            else None
        )
        cand_feat_flat = (
            pkts_all.cand_feat_bf16.reshape(n_tot_rows, 32, CAND_FEAT_COLS_V73)
            if pkts_all.cand_feat_bf16 is not None
            else None
        )
        ev_flat = pkts_all.events_u32.reshape(n_tot_rows, max_ev)
        el_flat = pkts_all.event_lens.reshape(n_tot_rows)
        desc_flat = pkts_all.desc_bk.reshape(n_tot_rows, 32, 16)
        lc_flat = pkts_all.legal_counts.reshape(n_tot_rows)
        slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]

        def _ema_scan_body(_, idx_m: jax.Array):
            lc_m = lc_flat[idx_m]
            a_out = forward_model(
                actor_ema,
                actor_cfg,
                tok_flat[idx_m] if tok_flat is not None else None,
                tokens_packed=(
                    (tile_flat[idx_m], meta_flat[idx_m])
                    if (tile_flat is not None and meta_flat is not None)
                    else None
                ),
                tokens_ext_bf16=(tok_ext_flat[idx_m] if tok_ext_flat is not None else None),
                events_u32=ev_flat[idx_m],
                event_lens=el_flat[idx_m],
                desc_bk=desc_flat[idx_m],
                cand_feat_bf16=(cand_feat_flat[idx_m] if cand_feat_flat is not None else None),
                legal_counts=lc_m,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
                **skip_q_pub_kw,
            )
            assert a_out.action_logits is not None
            valid_bk = slot_k < lc_m.astype(jnp.int32)[:, None]
            ema_masked = jnp.where(valid_bk, a_out.action_logits, -1.0e30)
            lp_m = jnp.where(valid_bk, jax.nn.log_softmax(ema_masked, axis=-1), -1.0e30)
            return None, lp_m

        _, ema_compact_g = lax.scan(_ema_scan_body, None, ema_gather_idx)
        ema_with_zero = jnp.concatenate(
            [
                ema_compact_g.reshape(k_cap_rows, 32),
                jnp.zeros((1, 32), dtype=jnp.float32),
            ],
            axis=0,
        )
        return ema_with_zero[ema_inv_idx]

    def _run_ema_full_scan(
        actor_ema: ParamsDict,
        pkts_all: PackedRolloutGroup,
        hero_all: jax.Array,
    ) -> jax.Array:
        slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]

        def _ema_full_body(_, xs):
            pkt_m, hero_m = xs
            lc_m = pkt_m.legal_counts.astype(jnp.int32)
            tok_bf_m, tok_pk_m = _pkt_tokens_args(pkt_m)
            a_out = forward_model(
                actor_ema,
                actor_cfg,
                tok_bf_m,
                tokens_packed=tok_pk_m,
                tokens_ext_bf16=pkt_m.tok_ext_bf16,
                events_u32=pkt_m.events_u32,
                event_lens=pkt_m.event_lens,
                desc_bk=pkt_m.desc_bk,
                cand_feat_bf16=pkt_m.cand_feat_bf16,
                legal_counts=lc_m,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
                **skip_q_pub_kw,
            )
            assert a_out.action_logits is not None
            valid_bk = slot_k < lc_m[:, None]
            active_b = (lc_m >= 2) & hero_m.astype(jnp.bool_)
            ema_masked = jnp.where(valid_bk, a_out.action_logits, -1.0e30)
            lp_m = jnp.where(valid_bk, jax.nn.log_softmax(ema_masked, axis=-1), -1.0e30)
            return None, jnp.where(active_b[:, None], lp_m, 0.0)

        _, ema_all = lax.scan(_ema_full_body, None, (pkts_all, hero_all))
        return ema_all

    return SweepScans(
        _run_ema_compact_scan=_run_ema_compact_scan,
        _run_ema_full_scan=_run_ema_full_scan,
    )
