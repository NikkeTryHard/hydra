from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ...config import CAND_FEAT_COLS_V73, PRIV_EXTRA_COLS, PUBLIC_WIRE_WIDTH, TOK_EXT_COLS_V73
from ..packets import PackedRolloutGroup, PartitionedLeagueStep, RolloutRawStep


@dataclass
class RolloutPackFns:
    part_to_raw_step_fn: Any
    stack_and_pack_part_rollout_fn: Any
    stack_and_pack_raw_groups_both_lp_fn: Any
    stack_and_pack_raw_groups_fn: Any
    stack_and_pack_raw_rollout_fn: Any


def build_rollout_pack(
    *,
    B_hero: Any,
    B_micro: Any,
    max_ev: Any,
    n_grp_total: Any,
    pack_out_s: Any,
    skip_belief_targets: Any,
) -> RolloutPackFns:
    @jax.jit(out_shardings=pack_out_s)
    def stack_and_pack_raw_groups_fn(
        flat_groups: tuple[RolloutRawStep, ...],
        flat_ch_local: tuple[jax.Array, ...],
        flat_old: tuple[jax.Array, ...],
        flat_hero: tuple[jax.Array, ...],
    ) -> tuple[PackedRolloutGroup, jax.Array, jax.Array, jax.Array]:
        """Wave-8.5 zero-gather packer over `n_grp_total` host-staged `[B_micro, ...]` slabs."""
        grp_ns = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *flat_groups)
        tok_bf = lax.bitcast_convert_type(
            grp_ns.tok_pub_pad128_u16[:, :, :, :PUBLIC_WIRE_WIDTH], jnp.bfloat16
        )
        priv_bf = lax.bitcast_convert_type(grp_ns.priv_extra_u16, jnp.bfloat16)
        tok_ext_bf = (
            lax.bitcast_convert_type(grp_ns.tok_ext_u16, jnp.bfloat16)
            if grp_ns.tok_ext_u16 is not None
            else None
        )
        cand_feat_bf = (
            lax.bitcast_convert_type(grp_ns.cand_feat_u16, jnp.bfloat16)
            if grp_ns.cand_feat_u16 is not None
            else None
        )
        b1_out = (
            jnp.zeros((n_grp_total, 1, 1, 1), dtype=jnp.uint8)
            if skip_belief_targets
            else grp_ns.b1_cd1_u8
        )
        b2w_out = (
            jnp.zeros((n_grp_total, 1, 1, 1), dtype=jnp.uint32)
            if skip_belief_targets
            else grp_ns.b2_wait_u32
        )
        b2d_out = (
            jnp.zeros((n_grp_total, 1, 1, 1), dtype=jnp.uint32)
            if skip_belief_targets
            else grp_ns.b2_danger_u32
        )
        pkts_all = PackedRolloutGroup(
            tok_pub_bf16=tok_bf,
            priv_extra_bf16=priv_bf,
            events_u32=grp_ns.events_u32,
            event_lens=grp_ns.event_lens,
            desc_bk=grp_ns.desc_bk,
            legal_counts=grp_ns.legal_counts,
            b1_cd1_u8=b1_out,
            b2_wait_u32=b2w_out,
            b2_danger_u32=b2d_out,
            actor_seat=grp_ns.actor_seat,
            tok_ext_bf16=tok_ext_bf,
            cand_feat_bf16=cand_feat_bf,
        )
        ch_ns = jnp.stack(flat_ch_local, axis=0).reshape(n_grp_total, B_micro).astype(jnp.int32)
        old_ns = jnp.stack(flat_old, axis=0).reshape(n_grp_total, B_micro, 32)
        hero_ns = jnp.stack(flat_hero, axis=0).reshape(n_grp_total, B_micro)
        return pkts_all, ch_ns, old_ns, hero_ns

    @jax.jit(out_shardings=pack_out_s)
    def stack_and_pack_raw_groups_both_lp_fn(
        flat_groups: tuple[RolloutRawStep, ...],
        ch_all_d: jax.Array,  # [n_grp_total, B_micro] i32
        flat_both_lp: tuple[jax.Array, ...],  # n_steps * [B_hero+B_opp, 32] f32
        comb_slot_all_d: jax.Array,  # [n_steps, Bc] i32
        hero_all_d: jax.Array,  # [n_grp_total, B_micro] bool
    ) -> tuple[PackedRolloutGroup, jax.Array, jax.Array, jax.Array]:
        """Hybrid zero-gather packer (Python raw-K slabs + flat-u32 partitioned behavior logp)."""
        grp_ns = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *flat_groups)
        tok_bf = lax.bitcast_convert_type(
            grp_ns.tok_pub_pad128_u16[:, :, :, :PUBLIC_WIRE_WIDTH], jnp.bfloat16
        )
        priv_bf = lax.bitcast_convert_type(grp_ns.priv_extra_u16, jnp.bfloat16)
        tok_ext_bf = (
            lax.bitcast_convert_type(grp_ns.tok_ext_u16, jnp.bfloat16)
            if grp_ns.tok_ext_u16 is not None
            else None
        )
        cand_feat_bf = (
            lax.bitcast_convert_type(grp_ns.cand_feat_u16, jnp.bfloat16)
            if grp_ns.cand_feat_u16 is not None
            else None
        )
        b1_out = (
            jnp.zeros((n_grp_total, 1, 1, 1), dtype=jnp.uint8)
            if skip_belief_targets
            else grp_ns.b1_cd1_u8
        )
        b2w_out = (
            jnp.zeros((n_grp_total, 1, 1, 1), dtype=jnp.uint32)
            if skip_belief_targets
            else grp_ns.b2_wait_u32
        )
        b2d_out = (
            jnp.zeros((n_grp_total, 1, 1, 1), dtype=jnp.uint32)
            if skip_belief_targets
            else grp_ns.b2_danger_u32
        )
        pkts_all = PackedRolloutGroup(
            tok_pub_bf16=tok_bf,
            priv_extra_bf16=priv_bf,
            events_u32=grp_ns.events_u32,
            event_lens=grp_ns.event_lens,
            desc_bk=grp_ns.desc_bk,
            legal_counts=grp_ns.legal_counts,
            b1_cd1_u8=b1_out,
            b2_wait_u32=b2w_out,
            b2_danger_u32=b2d_out,
            actor_seat=grp_ns.actor_seat,
            tok_ext_bf16=tok_ext_bf,
            cand_feat_bf16=cand_feat_bf,
        )
        both_lp_all = jnp.stack(flat_both_lp, axis=0)
        old_ns = jax.vmap(lambda lp, cs: lp[cs])(both_lp_all, comb_slot_all_d).reshape(
            n_grp_total, B_micro, 32
        )
        return pkts_all, ch_all_d.astype(jnp.int32), old_ns, hero_all_d

    @jax.jit(out_shardings=pack_out_s)
    def stack_and_pack_raw_rollout_fn(
        flat_pkts: tuple[RolloutRawStep, ...],
        flat_ch_local: tuple[jax.Array, ...],
        flat_old: tuple[jax.Array, ...],
        flat_hero: tuple[jax.Array, ...],
    ) -> tuple[PackedRolloutGroup, jax.Array, jax.Array, jax.Array]:
        """Stack all N_steps lean raw packets and bitcast ONCE in ONE fused JIT."""
        pkt_ns = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *flat_pkts)
        tok_bf = lax.bitcast_convert_type(
            pkt_ns.tok_pub_pad128_u16[:, :, :, :PUBLIC_WIRE_WIDTH], jnp.bfloat16
        )
        priv_bf = lax.bitcast_convert_type(pkt_ns.priv_extra_u16, jnp.bfloat16)
        tok_ext_bf = (
            lax.bitcast_convert_type(pkt_ns.tok_ext_u16, jnp.bfloat16).reshape(
                n_grp_total, B_micro, 39, TOK_EXT_COLS_V73
            )
            if pkt_ns.tok_ext_u16 is not None
            else None
        )
        cand_feat_bf = (
            lax.bitcast_convert_type(pkt_ns.cand_feat_u16, jnp.bfloat16).reshape(
                n_grp_total, B_micro, 32, CAND_FEAT_COLS_V73
            )
            if pkt_ns.cand_feat_u16 is not None
            else None
        )
        b1_out = (
            jnp.zeros((n_grp_total, 1, 1, 1), dtype=jnp.uint8)
            if skip_belief_targets
            else pkt_ns.b1_cd1_u8.reshape(n_grp_total, B_micro, 4, 37)
        )
        b2w_out = (
            jnp.zeros((n_grp_total, 1, 1, 1), dtype=jnp.uint32)
            if skip_belief_targets
            else pkt_ns.b2_wait_u32.reshape(n_grp_total, B_micro, 3, 2)
        )
        b2d_out = (
            jnp.zeros((n_grp_total, 1, 1, 1), dtype=jnp.uint32)
            if skip_belief_targets
            else pkt_ns.b2_danger_u32.reshape(n_grp_total, B_micro, 3, 2)
        )
        pkts_all = PackedRolloutGroup(
            tok_pub_bf16=tok_bf.reshape(n_grp_total, B_micro, 39, PUBLIC_WIRE_WIDTH),
            priv_extra_bf16=priv_bf.reshape(n_grp_total, B_micro, 39, PRIV_EXTRA_COLS),
            events_u32=pkt_ns.events_u32.reshape(n_grp_total, B_micro, max_ev),
            event_lens=pkt_ns.event_lens.reshape(n_grp_total, B_micro),
            desc_bk=pkt_ns.desc_bk.reshape(n_grp_total, B_micro, 32, 16),
            legal_counts=pkt_ns.legal_counts.reshape(n_grp_total, B_micro),
            b1_cd1_u8=b1_out,
            b2_wait_u32=b2w_out,
            b2_danger_u32=b2d_out,
            actor_seat=pkt_ns.actor_seat.reshape(n_grp_total, B_micro),
            tok_ext_bf16=tok_ext_bf,
            cand_feat_bf16=cand_feat_bf,
        )
        ch_ns = jnp.stack(flat_ch_local, axis=0).reshape(n_grp_total, B_micro).astype(jnp.int32)
        old_ns = jnp.stack(flat_old, axis=0).reshape(n_grp_total, B_micro, 32)
        hero_ns = jnp.stack(flat_hero, axis=0).reshape(n_grp_total, B_micro)
        return pkts_all, ch_ns, old_ns, hero_ns

    @jax.jit
    def part_to_raw_step_fn(p: PartitionedLeagueStep) -> RolloutRawStep:
        """Lazy single-tick unpartition helper (used ONLY if a gen has a <3e-7 overflow tick)."""
        comb = jnp.where(
            p.use_minor_u8 != 0,
            p.inv_slot.astype(jnp.int32) + jnp.int32(B_hero),
            p.inv_slot.astype(jnp.int32),
        )
        tok_both = jnp.concatenate([p.maj_tok_pad128_u16, p.min_tok_pad128_u16], axis=0)
        ev_both = jnp.concatenate([p.maj_events_u32, p.min_events_u32], axis=0)
        el_both = jnp.concatenate([p.maj_event_lens, p.min_event_lens], axis=0)
        dbk_both = jnp.concatenate([p.maj_desc_bk, p.min_desc_bk], axis=0)
        lc_both = jnp.concatenate([p.maj_legal_counts, p.min_legal_counts], axis=0)
        tok_ext_u = (
            jnp.concatenate([p.maj_tok_ext_u16, p.min_tok_ext_u16], axis=0)[comb]
            if (p.maj_tok_ext_u16 is not None and p.min_tok_ext_u16 is not None)
            else None
        )
        cf_u = (
            jnp.concatenate([p.maj_cand_feat_u16, p.min_cand_feat_u16], axis=0)[comb]
            if (p.maj_cand_feat_u16 is not None and p.min_cand_feat_u16 is not None)
            else None
        )
        return RolloutRawStep(
            tok_pub_pad128_u16=tok_both[comb],
            priv_extra_u16=p.priv_extra_u16,
            events_u32=ev_both[comb],
            event_lens=el_both[comb],
            desc_bk=dbk_both[comb],
            legal_counts=lc_both[comb],
            b1_cd1_u8=p.b1_cd1_u8,
            b2_wait_u32=p.b2_wait_u32,
            b2_danger_u32=p.b2_danger_u32,
            actor_seat=p.actor_seat,
            tok_ext_u16=tok_ext_u,
            cand_feat_u16=cf_u,
        )

    @jax.jit(out_shardings=pack_out_s)
    def stack_and_pack_part_rollout_fn(
        flat_pkts: tuple[PartitionedLeagueStep, ...],
        flat_ch_local: tuple[jax.Array, ...],
        flat_old: tuple[jax.Array, ...],
        flat_hero: tuple[jax.Array, ...],
    ) -> tuple[PackedRolloutGroup, jax.Array, jax.Array, jax.Array]:
        """Fused unpartition + bitcast + pack across all N_steps in ONE JIT!"""
        pkt_ns = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *flat_pkts)
        has_ext_p = (pkt_ns.maj_tok_ext_u16 is not None) and (pkt_ns.min_tok_ext_u16 is not None)
        has_cf_p = (pkt_ns.maj_cand_feat_u16 is not None) and (pkt_ns.min_cand_feat_u16 is not None)

        def _unpart_one(p: PartitionedLeagueStep):
            comb = jnp.where(
                p.use_minor_u8 != 0,
                p.inv_slot.astype(jnp.int32) + jnp.int32(B_hero),
                p.inv_slot.astype(jnp.int32),
            )
            tok_both = jnp.concatenate(
                [
                    p.maj_tok_pad128_u16[:, :, :PUBLIC_WIRE_WIDTH],
                    p.min_tok_pad128_u16[:, :, :PUBLIC_WIRE_WIDTH],
                ],
                axis=0,
            )
            ev_both = jnp.concatenate([p.maj_events_u32, p.min_events_u32], axis=0)
            el_both = jnp.concatenate([p.maj_event_lens, p.min_event_lens], axis=0)
            dbk_both = jnp.concatenate([p.maj_desc_bk, p.min_desc_bk], axis=0)
            lc_both = jnp.concatenate([p.maj_legal_counts, p.min_legal_counts], axis=0)
            base_u: tuple[Any, ...] = (
                lax.bitcast_convert_type(tok_both[comb], jnp.bfloat16),
                lax.bitcast_convert_type(p.priv_extra_u16, jnp.bfloat16),
                ev_both[comb],
                el_both[comb],
                dbk_both[comb],
                lc_both[comb],
                p.b1_cd1_u8,
                p.b2_wait_u32,
                p.b2_danger_u32,
                p.actor_seat,
            )
            if has_ext_p:
                assert p.maj_tok_ext_u16 is not None and p.min_tok_ext_u16 is not None
                ext_both = jnp.concatenate([p.maj_tok_ext_u16, p.min_tok_ext_u16], axis=0)
                base_u = base_u + (lax.bitcast_convert_type(ext_both[comb], jnp.bfloat16),)
            if has_cf_p:
                assert p.maj_cand_feat_u16 is not None and p.min_cand_feat_u16 is not None
                cf_both = jnp.concatenate([p.maj_cand_feat_u16, p.min_cand_feat_u16], axis=0)
                base_u = base_u + (lax.bitcast_convert_type(cf_both[comb], jnp.bfloat16),)
            return base_u

        unp = jax.vmap(_unpart_one)(pkt_ns)
        b1_part_out = (
            jnp.zeros((n_grp_total, 1, 1, 1), dtype=jnp.uint8)
            if skip_belief_targets
            else unp[6].reshape(n_grp_total, B_micro, 4, 37)
        )
        b2w_part_out = (
            jnp.zeros((n_grp_total, 1, 1, 1), dtype=jnp.uint32)
            if skip_belief_targets
            else unp[7].reshape(n_grp_total, B_micro, 3, 2)
        )
        b2d_part_out = (
            jnp.zeros((n_grp_total, 1, 1, 1), dtype=jnp.uint32)
            if skip_belief_targets
            else unp[8].reshape(n_grp_total, B_micro, 3, 2)
        )
        ext_idx = 10
        cf_idx = 10 + int(has_ext_p)
        pkts_all = PackedRolloutGroup(
            tok_pub_bf16=unp[0].reshape(n_grp_total, B_micro, 39, PUBLIC_WIRE_WIDTH),
            priv_extra_bf16=unp[1].reshape(n_grp_total, B_micro, 39, PRIV_EXTRA_COLS),
            events_u32=unp[2].reshape(n_grp_total, B_micro, max_ev),
            event_lens=unp[3].reshape(n_grp_total, B_micro),
            desc_bk=unp[4].reshape(n_grp_total, B_micro, 32, 16),
            legal_counts=unp[5].reshape(n_grp_total, B_micro),
            b1_cd1_u8=b1_part_out,
            b2_wait_u32=b2w_part_out,
            b2_danger_u32=b2d_part_out,
            actor_seat=unp[9].reshape(n_grp_total, B_micro),
            tok_ext_bf16=(
                unp[ext_idx].reshape(n_grp_total, B_micro, 39, TOK_EXT_COLS_V73)
                if has_ext_p
                else None
            ),
            cand_feat_bf16=(
                unp[cf_idx].reshape(n_grp_total, B_micro, 32, CAND_FEAT_COLS_V73)
                if has_cf_p
                else None
            ),
        )
        ch_ns = jnp.stack(flat_ch_local, axis=0).reshape(n_grp_total, B_micro).astype(jnp.int32)
        old_ns = jnp.stack(flat_old, axis=0).reshape(n_grp_total, B_micro, 32)
        hero_ns = jnp.stack(flat_hero, axis=0).reshape(n_grp_total, B_micro)
        return pkts_all, ch_ns, old_ns, hero_ns

    return RolloutPackFns(
        part_to_raw_step_fn=part_to_raw_step_fn,
        stack_and_pack_part_rollout_fn=stack_and_pack_part_rollout_fn,
        stack_and_pack_raw_groups_both_lp_fn=stack_and_pack_raw_groups_both_lp_fn,
        stack_and_pack_raw_groups_fn=stack_and_pack_raw_groups_fn,
        stack_and_pack_raw_rollout_fn=stack_and_pack_raw_rollout_fn,
    )
