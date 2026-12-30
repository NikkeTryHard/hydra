from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ...model import ParamsDict, forward_model
from ...rl_loss import sample_gumbel_actions_dense_bk
from ..constants_sampling import _fn_accepts_kwarg
from ..exposure_helpers import _split_rng_key_raw_compat
from ..packets import CohortPacket, PartitionedLeagueStep, RolloutRawStep
from ..sampling_helpers import sample_gumbel_with_commit_floor_dense_bk
from .compiled_fns import CompileInputs


@dataclass
class RolloutStepsResult:
    ovf_merge_slot_fn: Any
    ovf_pad_lp_fn: Any
    q_beh_floor: float
    rollout_step_league_full_w8_fn: Any
    rollout_step_league_legacy_fn: Any
    rollout_step_league_part_compact_fn: Any
    rollout_step_w8_fn: Any
    si_cfg_jit: Any
    skip_q_pub_kw: dict[str, Any]
    use_q_beh: bool
    use_single_interv: bool


def build_rollout_steps(
    inputs: CompileInputs,
    *,
    B_hero: Any,
    B_opp: Any,
    Bc: Any,
    actor_cfg: Any,
    rkops: Any,
    use_compact_league: Any,
    flat_league_total_rows: int,
) -> RolloutStepsResult:
    q_beh_floor = inputs._q_beh_commit_floor
    use_q_beh = inputs._use_q_beh
    use_single_interv = inputs._use_single_interv
    si_cfg_jit = inputs._si_cfg

    skip_q_pub_kw: dict[str, Any] = (
        {"skip_q_pub_head": True} if _fn_accepts_kwarg(forward_model, "skip_q_pub_head") else {}
    )

    @jax.jit
    def rollout_step_w8_fn(
        actor_params: ParamsDict,
        pkt: RolloutRawStep,
        rng_key: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Self-play rollout step with fused PRNG split, 128-aligned u16, and dense desc_bk."""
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
        if use_q_beh:
            ch_local, old_logp_bk = sample_gumbel_with_commit_floor_dense_bk(
                step_key,
                out.action_logits,
                pkt.legal_counts,
                pkt.desc_bk,
                pkt.tok_pub_pad128_u16,
                q_beh_floor,
            )
        else:
            ch_local, _, old_logp_bk, _ = sample_gumbel_actions_dense_bk(
                step_key, out.action_logits, None, pkt.legal_counts, compute_chosen_logp=False
            )
        hero_all = jnp.ones((Bc,), dtype=jnp.bool_)
        return next_key, ch_local, old_logp_bk, hero_all

    @jax.jit
    def rollout_step_league_part_compact_fn(
        actor_params: ParamsDict,
        opp_params: ParamsDict,
        part: PartitionedLeagueStep,
        rng_key: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Wave-8 host-partitioned league step: ZERO lax.cond, ZERO argsort, ZERO gather_fusion!"""
        next_key, step_key = jax.random.split(rng_key)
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

        is_minor = part.use_minor_u8 != 0
        comb_slot = jnp.where(
            is_minor,
            part.inv_slot.astype(jnp.int32) + jnp.int32(B_hero),
            part.inv_slot.astype(jnp.int32),
        )
        if use_q_beh:
            key_maj, key_min = jax.random.split(step_key)
            maj_ch, maj_lp = sample_gumbel_with_commit_floor_dense_bk(
                key_maj,
                h_logits,
                part.maj_legal_counts,
                part.maj_desc_bk,
                part.maj_tok_pad128_u16,
                q_beh_floor,
            )
            min_ch, _, min_lp, _ = sample_gumbel_actions_dense_bk(
                key_min, o_logits, None, part.min_legal_counts
            )
            ch_local = jnp.concatenate([maj_ch, min_ch], axis=0)[comb_slot]
            beh_logp_bk = jnp.concatenate([maj_lp, min_lp], axis=0)[comb_slot]
        else:
            eff_logits_bk = jnp.concatenate([h_logits, o_logits], axis=0)[comb_slot]
            lcs_b = jnp.concatenate([part.maj_legal_counts, part.min_legal_counts], axis=0)[
                comb_slot
            ]
            ch_local, _, beh_logp_bk, _ = sample_gumbel_actions_dense_bk(
                step_key, eff_logits_bk, None, lcs_b
            )
        return next_key, ch_local, beh_logp_bk, ~is_minor

    @jax.jit
    def rollout_step_league_full_w8_fn(
        actor_params: ParamsDict,
        opp_params: ParamsDict,
        pkt: RolloutRawStep,
        rng_key: jax.Array,
        is_frozen_b: jax.Array,  # [Bc] bool
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Lazy full-batch league fallback (rare `<3e-7` host overflow or small `Bc < 64`)."""
        next_key, (step_key,) = _split_rng_key_raw_compat(rng_key, 2)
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
        eff_logits_bk = jnp.where(is_frozen_b[:, None], opp_o.action_logits, act_o.action_logits)
        if use_q_beh:
            ch_local, beh_logp_bk = sample_gumbel_with_commit_floor_dense_bk(
                step_key,
                eff_logits_bk,
                pkt.legal_counts,
                pkt.desc_bk,
                pkt.tok_pub_pad128_u16,
                q_beh_floor,
                hero_mask=~is_frozen_b,
            )
        else:
            ch_local, _, beh_logp_bk, _ = sample_gumbel_actions_dense_bk(
                step_key, eff_logits_bk, None, pkt.legal_counts
            )
        return next_key, ch_local, beh_logp_bk, ~is_frozen_b

    pad_rows_ovf = max(0, flat_league_total_rows - Bc)

    @jax.jit
    def ovf_merge_slot_fn(
        m_k: jax.Array,
        ch_k: jax.Array,
        lp_k: jax.Array,
        ch_acc: jax.Array,
        lp_acc: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Fused multi-slot overflow merge (`where` 1D + `broadcast_in_dim` + `where` 2D)."""
        return jnp.where(m_k, ch_k, ch_acc), jnp.where(m_k[:, None], lp_k, lp_acc)

    @jax.jit
    def ovf_pad_lp_fn(lp_d: jax.Array) -> jax.Array:
        """Pad `[Bc, 32]` overflow log-probs to `[flat_league_total_rows, 32]`."""
        if pad_rows_ovf > 0:
            return jnp.pad(lp_d, ((0, pad_rows_ovf), (0, 0)))
        return lp_d

    @jax.jit
    def rollout_step_league_legacy_fn(
        actor_params: ParamsDict,
        opp_params: ParamsDict,
        pkt: CohortPacket,
        rng_key: jax.Array,
        frozen_seat_mask: jax.Array,  # [Bc, 4] bool
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Backwards-compatible 5-arg compacted league entrypoint (tested by test_production_features)."""
        is_frozen_b = frozen_seat_mask[jnp.arange(Bc, dtype=jnp.int32), pkt.actor_seat]

        def _full_eval(_):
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
            return jnp.where(is_frozen_b[:, None], opp_o.action_logits, act_o.action_logits)

        if use_compact_league:
            n_opp = jnp.sum(is_frozen_b.astype(jnp.int32))
            n_hero = Bc - n_opp
            fits = (n_hero <= B_hero) & (n_opp <= B_opp)

            def _compact_eval(_):
                idx_h = jnp.argsort(is_frozen_b.astype(jnp.int32))[:B_hero]
                idx_o = jnp.argsort((~is_frozen_b).astype(jnp.int32))[:B_opp]
                h_sub = forward_model(
                    actor_params,
                    actor_cfg,
                    pkt.tok_pub_pad128_u16[idx_h],
                    tokens_ext_bf16=(
                        pkt.tok_ext_u16[idx_h] if pkt.tok_ext_u16 is not None else None
                    ),
                    events_u32=pkt.events_u32[idx_h],
                    event_lens=pkt.event_lens[idx_h],
                    desc_bk=pkt.desc_bk[idx_h],
                    cand_feat_bf16=(
                        pkt.cand_feat_u16[idx_h] if pkt.cand_feat_u16 is not None else None
                    ),
                    legal_counts=pkt.legal_counts[idx_h],
                    return_dense_bk=True,
                    skip_value_head=True,
                    skip_belief_heads=True,
                    kernel_ops=rkops,
                ).action_logits
                o_sub = forward_model(
                    opp_params,
                    actor_cfg,
                    pkt.tok_pub_pad128_u16[idx_o],
                    tokens_ext_bf16=(
                        pkt.tok_ext_u16[idx_o] if pkt.tok_ext_u16 is not None else None
                    ),
                    events_u32=pkt.events_u32[idx_o],
                    event_lens=pkt.event_lens[idx_o],
                    desc_bk=pkt.desc_bk[idx_o],
                    cand_feat_bf16=(
                        pkt.cand_feat_u16[idx_o] if pkt.cand_feat_u16 is not None else None
                    ),
                    legal_counts=pkt.legal_counts[idx_o],
                    return_dense_bk=True,
                    skip_value_head=True,
                    skip_belief_heads=True,
                    kernel_ops=rkops,
                ).action_logits
                l_h = jnp.zeros((Bc, 32), dtype=jnp.float32).at[idx_h].set(h_sub)
                l_o = jnp.zeros((Bc, 32), dtype=jnp.float32).at[idx_o].set(o_sub)
                return jnp.where(is_frozen_b[:, None], l_o, l_h)

            eff_logits_bk = lax.cond(fits, _compact_eval, _full_eval, None)
        else:
            eff_logits_bk = _full_eval(None)

        ch_local, ch_flat, beh_logp_bk, _ = sample_gumbel_actions_dense_bk(
            rng_key, eff_logits_bk, pkt.cand_offsets, pkt.legal_counts
        )
        return ch_local, ch_flat, beh_logp_bk, ~is_frozen_b

    return RolloutStepsResult(
        ovf_merge_slot_fn=ovf_merge_slot_fn,
        ovf_pad_lp_fn=ovf_pad_lp_fn,
        q_beh_floor=q_beh_floor,
        rollout_step_league_full_w8_fn=rollout_step_league_full_w8_fn,
        rollout_step_league_legacy_fn=rollout_step_league_legacy_fn,
        rollout_step_league_part_compact_fn=rollout_step_league_part_compact_fn,
        rollout_step_w8_fn=rollout_step_w8_fn,
        si_cfg_jit=si_cfg_jit,
        skip_q_pub_kw=skip_q_pub_kw,
        use_q_beh=use_q_beh,
        use_single_interv=use_single_interv,
    )
