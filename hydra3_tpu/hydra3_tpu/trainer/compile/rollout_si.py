from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from ...model import ParamsDict, forward_model
from ...rl_loss import sample_gumbel_actions_dense_bk
from ...single_interv import TableExplorationState
from ..constants_sampling import SingleIntervStepRec, _sample_single_interv_hero_step
from ..exposure_helpers import _split_rng_key_raw_compat
from ..packets import PartitionedLeagueStep, RolloutRawStep


@dataclass
class RolloutSiFns:
    rollout_step_league_full_w8_si_fn: Any
    rollout_step_league_part_compact_si_fn: Any
    rollout_step_w8_si_fn: Any


def build_rollout_si(
    *,
    B_hero: Any,
    Bc: Any,
    actor_cfg: Any,
    rkops: Any,
    si_cfg_jit: Any,
    skip_q_pub_kw: Any,
    use_single_interv: Any,
) -> RolloutSiFns:
    rollout_step_w8_si_fn: Any = None
    rollout_step_league_part_compact_si_fn: Any = None
    rollout_step_league_full_w8_si_fn: Any = None
    if use_single_interv:
        assert si_cfg_jit is not None

        @jax.jit
        def _rollout_step_w8_si_impl(
            actor_params: ParamsDict,
            pkt: RolloutRawStep,
            rng_key: jax.Array,
            si_state: TableExplorationState,
            pending_td: jax.Array,
            heldout_mask: jax.Array,
        ) -> tuple[
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            TableExplorationState,
            SingleIntervStepRec,
        ]:
            next_key, step_key = jax.random.split(rng_key)
            out = forward_model(
                actor_params,
                actor_cfg,
                pkt.tok_pub_pad128_u16,
                tokens_ext_bf16=pkt.tok_ext_u16,
                events_u32=pkt.events_u32,
                event_lens=pkt.event_lens,
                desc_bk=pkt.desc_bk,
                cand_feat_bf16=pkt.cand_feat_u16,
                legal_counts=pkt.legal_counts,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
                **skip_q_pub_kw,
            )
            assert out.action_logits is not None
            next_st, ch_local, pi0_lp_bk, si_rec = _sample_single_interv_hero_step(
                step_key,
                out.action_logits,
                pkt.legal_counts,
                pkt.desc_bk,
                pkt.tok_pub_pad128_u16,
                si_state,
                pending_td,
                heldout_mask,
                si_cfg_jit,
            )
            hero_all = jnp.ones((Bc,), dtype=jnp.bool_)
            return next_key, ch_local, pi0_lp_bk, hero_all, next_st, si_rec

        @jax.jit
        def _rollout_step_league_part_compact_si_impl(
            actor_params: ParamsDict,
            opp_params: ParamsDict,
            part: PartitionedLeagueStep,
            rng_key: jax.Array,
            si_state: TableExplorationState,
            hero_gids: jax.Array,
            pending_td: jax.Array,
            heldout_mask: jax.Array,
        ) -> tuple[
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            TableExplorationState,
            SingleIntervStepRec,
        ]:
            next_key, key_maj, key_min = jax.random.split(rng_key, 3)
            h_logits = forward_model(
                actor_params,
                actor_cfg,
                part.maj_tok_pad128_u16,
                tokens_ext_bf16=part.maj_tok_ext_u16,
                events_u32=part.maj_events_u32,
                event_lens=part.maj_event_lens,
                desc_bk=part.maj_desc_bk,
                cand_feat_bf16=part.maj_cand_feat_u16,
                legal_counts=part.maj_legal_counts,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
            ).action_logits
            o_logits = forward_model(
                opp_params,
                actor_cfg,
                part.min_tok_pad128_u16,
                tokens_ext_bf16=part.min_tok_ext_u16,
                events_u32=part.min_events_u32,
                event_lens=part.min_event_lens,
                desc_bk=part.min_desc_bk,
                cand_feat_bf16=part.min_cand_feat_u16,
                legal_counts=part.min_legal_counts,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
            ).action_logits
            assert h_logits is not None and o_logits is not None
            next_st, maj_ch, maj_lp, si_rec = _sample_single_interv_hero_step(
                key_maj,
                h_logits,
                part.maj_legal_counts,
                part.maj_desc_bk,
                part.maj_tok_pad128_u16,
                si_state,
                pending_td,
                heldout_mask,
                si_cfg_jit,
                hero_gids=hero_gids,
            )
            min_ch, _, min_lp, _ = sample_gumbel_actions_dense_bk(
                key_min, o_logits, None, part.min_legal_counts
            )
            is_minor = part.use_minor_u8 != 0
            comb_slot = jnp.where(
                is_minor,
                part.inv_slot.astype(jnp.int32) + jnp.int32(B_hero),
                part.inv_slot.astype(jnp.int32),
            )
            ch_local = jnp.concatenate([maj_ch, min_ch], axis=0)[comb_slot]
            beh_logp_bk = jnp.concatenate([maj_lp, min_lp], axis=0)[comb_slot]
            return next_key, ch_local, beh_logp_bk, ~is_minor, next_st, si_rec

        @jax.jit
        def _rollout_step_league_full_w8_si_impl(
            actor_params: ParamsDict,
            opp_params: ParamsDict,
            pkt: RolloutRawStep,
            rng_key: jax.Array,
            is_frozen_b: jax.Array,
            si_hero_mask_b: jax.Array,
            si_state: TableExplorationState,
            pending_td: jax.Array,
            heldout_mask: jax.Array,
        ) -> tuple[
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            TableExplorationState,
            SingleIntervStepRec,
        ]:
            next_key, (key_h, key_o) = _split_rng_key_raw_compat(rng_key, 3)
            act_o = forward_model(
                actor_params,
                actor_cfg,
                pkt.tok_pub_pad128_u16,
                tokens_ext_bf16=pkt.tok_ext_u16,
                events_u32=pkt.events_u32,
                event_lens=pkt.event_lens,
                desc_bk=pkt.desc_bk,
                cand_feat_bf16=pkt.cand_feat_u16,
                legal_counts=pkt.legal_counts,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
            )
            opp_o = forward_model(
                opp_params,
                actor_cfg,
                pkt.tok_pub_pad128_u16,
                tokens_ext_bf16=pkt.tok_ext_u16,
                events_u32=pkt.events_u32,
                event_lens=pkt.event_lens,
                desc_bk=pkt.desc_bk,
                cand_feat_bf16=pkt.cand_feat_u16,
                legal_counts=pkt.legal_counts,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
            )
            assert act_o.action_logits is not None and opp_o.action_logits is not None
            next_st, hero_ch, hero_pi0_lp, si_rec = _sample_single_interv_hero_step(
                key_h,
                act_o.action_logits,
                pkt.legal_counts,
                pkt.desc_bk,
                pkt.tok_pub_pad128_u16,
                si_state,
                pending_td,
                heldout_mask,
                si_cfg_jit,
                active_mask=si_hero_mask_b,
            )
            opp_ch, _, opp_lp, _ = sample_gumbel_actions_dense_bk(
                key_o, opp_o.action_logits, None, pkt.legal_counts
            )
            ch_local = jnp.where(is_frozen_b, opp_ch, hero_ch)
            beh_logp_bk = jnp.where(is_frozen_b[:, None], opp_lp, hero_pi0_lp)
            return next_key, ch_local, beh_logp_bk, ~is_frozen_b, next_st, si_rec

        rollout_step_w8_si_fn = _rollout_step_w8_si_impl
        rollout_step_league_part_compact_si_fn = _rollout_step_league_part_compact_si_impl
        rollout_step_league_full_w8_si_fn = _rollout_step_league_full_w8_si_impl
    return RolloutSiFns(
        rollout_step_league_full_w8_si_fn=rollout_step_league_full_w8_si_fn,
        rollout_step_league_part_compact_si_fn=rollout_step_league_part_compact_si_fn,
        rollout_step_w8_si_fn=rollout_step_w8_si_fn,
    )
