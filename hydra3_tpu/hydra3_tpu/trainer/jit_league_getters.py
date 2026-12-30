"""JIT getters for league rollout kernels."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from ..eval_tpu import (
    _flat_slices_cache_key,
    unpack_flat_part_u32,
    unpack_flat_part_v73_u32,
)
from ..model import forward_model
from ..rl_loss import (
    sample_gumbel_actions_dense_bk,
)
from ..single_interv import (
    TableExplorationState,
)
from .constants_sampling import (
    SingleIntervStepRec,
    _sample_single_interv_hero_step,
)
from .exposure_helpers import (
    _split_rng_key_raw_compat,
)
from .raw_unpack_part import (
    _unpack_flat_part4_u32,
    _unpack_flat_part4_v73_u32,
)
from .raw_views import (
    RolloutInferParams,
    rollout_infer_params_to_dict,
)
from .sampling_helpers import (
    sample_gumbel_with_commit_floor_dense_bk,
)


class _JitLeagueGettersMixin:
    def _get_rollout_step_league_flat_u32_fn(
        self, slices: dict[str, Any], *, with_si: bool = False
    ) -> Any:
        """Wave-8.5C flat 1D uint32 + slim 34-leaf RolloutInferParams league step (1 H2D, 1 tiny D2H!)."""
        wire_v = self._wire_version
        use_si = bool(with_si and self._use_single_interv)
        s_key = (
            "flat_1opp_si" if use_si else "flat_1opp",
            wire_v,
            self._b_hero,
            self._b_opp,
            self._flat_league_total_rows,
            _flat_slices_cache_key(slices),
        )
        fn = self._flat_rollout_jit_cache.get(s_key)
        if fn is not None:
            return fn

        actor_cfg = self.actor_cfg
        rkops = self.rollout_kernel_ops
        B_hero = self._b_hero
        B_opp = self._b_opp
        pad_rows = max(0, self._flat_league_total_rows - (B_hero + B_opp))
        slices_frozen = dict(slices)
        has_tok_ext = self._has_tok_ext
        si_cfg = self._si_cfg

        def _eval_1opp_u32(
            actor_inf: RolloutInferParams,
            opp_inf: RolloutInferParams,
            flat_u32: jax.Array,
            temp_f32: jax.Array,
        ):
            (
                maj_tok,
                maj_ev,
                maj_el,
                maj_desc,
                maj_lc,
                min_tok,
                min_ev,
                min_el,
                min_desc,
                min_lc,
            ) = unpack_flat_part_u32(flat_u32, B_hero, B_opp, slices_frozen, wire_version=wire_v)
            if has_tok_ext:
                maj_ext, min_ext, maj_cf, min_cf = unpack_flat_part_v73_u32(
                    flat_u32, B_hero, B_opp, slices_frozen
                )
            else:
                maj_ext = min_ext = maj_cf = min_cf = None
            h_logits = forward_model(
                rollout_infer_params_to_dict(actor_inf),
                actor_cfg,
                maj_tok,
                tokens_ext_bf16=maj_ext,
                events_u32=maj_ev,
                event_lens=maj_el,
                desc_bk=maj_desc,
                cand_feat_bf16=maj_cf,
                legal_counts=maj_lc,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
            ).action_logits
            o_logits = forward_model(
                rollout_infer_params_to_dict(opp_inf),
                actor_cfg,
                min_tok,
                tokens_ext_bf16=min_ext,
                events_u32=min_ev,
                event_lens=min_el,
                desc_bk=min_desc,
                cand_feat_bf16=min_cf,
                legal_counts=min_lc,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
            ).action_logits
            assert h_logits is not None and o_logits is not None
            inv_t = jnp.float32(1.0) / jnp.maximum(
                temp_f32.astype(jnp.float32), jnp.float32(1.0e-6)
            )
            return h_logits * inv_t, o_logits * inv_t, maj_tok, maj_desc, maj_lc, min_lc

        if use_si:
            assert si_cfg is not None

            @jax.jit
            def rollout_step_league_flat_u32_si_fn(
                actor_inf: RolloutInferParams,
                opp_inf: RolloutInferParams,
                flat_u32: jax.Array,
                rng_key: jax.Array,
                temp_f32: jax.Array,
                si_state: TableExplorationState,
                hero_gids: jax.Array,
                pending_td: jax.Array,
                heldout_mask: jax.Array,
            ) -> tuple[jax.Array, jax.Array, jax.Array, TableExplorationState, SingleIntervStepRec]:
                next_key, (key_maj, key_min) = _split_rng_key_raw_compat(rng_key, 3)
                h_lg, o_lg, maj_tok, maj_desc, maj_lc, min_lc = _eval_1opp_u32(
                    actor_inf, opp_inf, flat_u32, temp_f32
                )
                next_st, maj_ch, maj_lp_bk, si_rec = _sample_single_interv_hero_step(
                    key_maj,
                    h_lg,
                    maj_lc,
                    maj_desc,
                    maj_tok,
                    si_state,
                    pending_td,
                    heldout_mask,
                    si_cfg,
                    hero_gids=hero_gids,
                )
                min_ch, _, min_lp_bk, _ = sample_gumbel_actions_dense_bk(
                    key_min, o_lg, None, min_lc
                )
                both_ch = jnp.concatenate([maj_ch, min_ch], axis=0)
                both_lp = jnp.concatenate([maj_lp_bk, min_lp_bk], axis=0)
                if pad_rows > 0:
                    both_ch = jnp.pad(both_ch, (0, pad_rows))
                    both_lp = jnp.pad(both_lp, ((0, pad_rows), (0, 0)))
                return next_key, both_ch, both_lp, next_st, si_rec

            self._flat_rollout_jit_cache[s_key] = rollout_step_league_flat_u32_si_fn
            return rollout_step_league_flat_u32_si_fn

        @jax.jit
        def rollout_step_league_flat_u32_fn(
            actor_inf: RolloutInferParams,
            opp_inf: RolloutInferParams,
            flat_u32: jax.Array,
            rng_key: jax.Array,
            temp_f32: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            """Flat 1D u32 rollout step: 1 H2D, 34-leaf params, returns (next_key, both_ch, both_lp)."""
            next_key, (key_maj, key_min) = _split_rng_key_raw_compat(rng_key, 3)
            h_lg, o_lg, maj_tok, maj_desc, maj_lc, min_lc = _eval_1opp_u32(
                actor_inf, opp_inf, flat_u32, temp_f32
            )
            if self._use_q_beh:
                maj_ch, maj_lp_bk = sample_gumbel_with_commit_floor_dense_bk(
                    key_maj, h_lg, maj_lc, maj_desc, maj_tok, self._q_beh_commit_floor
                )
            else:
                maj_ch, _, maj_lp_bk, _ = sample_gumbel_actions_dense_bk(
                    key_maj, h_lg, None, maj_lc, compute_chosen_logp=False
                )
            min_ch, _, min_lp_bk, _ = sample_gumbel_actions_dense_bk(
                key_min, o_lg, None, min_lc, compute_chosen_logp=False
            )
            both_ch = jnp.concatenate([maj_ch, min_ch], axis=0)
            both_lp = jnp.concatenate([maj_lp_bk, min_lp_bk], axis=0)
            if pad_rows > 0:
                both_ch = jnp.pad(both_ch, (0, pad_rows))
                both_lp = jnp.pad(both_lp, ((0, pad_rows), (0, 0)))
            return next_key, both_ch, both_lp

        self._flat_rollout_jit_cache[s_key] = rollout_step_league_flat_u32_fn
        return rollout_step_league_flat_u32_fn

    def _get_rollout_step_league_3opp_flat_u32_fn(
        self, slices: dict[str, Any], *, with_si: bool = False
    ) -> Any:
        """Fused 4-bucket (hero + 3 opp styles) flat 1D u32 rollout JIT (1 H2D, 1 launch!)."""
        wire_v = self._wire_version
        use_si = bool(with_si and self._use_single_interv)
        B_h = self._b_hero_3
        B_o0, B_o1, B_o2 = self._b_opp_3_caps
        s_key = (
            "flat_3opp_si" if use_si else "flat_3opp",
            wire_v,
            B_h,
            B_o0,
            B_o1,
            B_o2,
            self._flat_league_total_rows,
            _flat_slices_cache_key(slices),
        )
        fn = self._flat_rollout_jit_cache.get(s_key)
        if fn is not None:
            return fn

        actor_cfg = self.actor_cfg
        rkops = self.rollout_kernel_ops
        pad_rows = max(0, self._flat_league_total_rows - (B_h + B_o0 + B_o1 + B_o2))
        slices_frozen = dict(slices)
        has_tok_ext = self._has_tok_ext
        si_cfg = self._si_cfg

        def _eval_bucket_lg(
            p_inf: RolloutInferParams,
            bt: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
            v73_pair: tuple[jax.Array | None, jax.Array | None],
            inv_t: jax.Array,
        ) -> jax.Array:
            tok_k, ev_k, el_k, desc_k, lc_k = bt
            ext_k, cf_k = v73_pair
            lg = forward_model(
                rollout_infer_params_to_dict(p_inf),
                actor_cfg,
                tok_k,
                tokens_ext_bf16=ext_k,
                events_u32=ev_k,
                event_lens=el_k,
                desc_bk=desc_k,
                cand_feat_bf16=cf_k,
                legal_counts=lc_k,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
            ).action_logits
            assert lg is not None
            return lg * inv_t

        if use_si:
            assert si_cfg is not None

            @jax.jit
            def rollout_step_league_3opp_flat_u32_si_fn(
                actor_inf: RolloutInferParams,
                o0_inf: RolloutInferParams,
                o1_inf: RolloutInferParams,
                o2_inf: RolloutInferParams,
                flat_u32: jax.Array,
                rng_key: jax.Array,
                temp_f32: jax.Array,
                si_state: TableExplorationState,
                hero_gids: jax.Array,
                pending_td: jax.Array,
                heldout_mask: jax.Array,
            ) -> tuple[jax.Array, jax.Array, jax.Array, TableExplorationState, SingleIntervStepRec]:
                next_key, (key_h, key_o0, key_o1, key_o2) = _split_rng_key_raw_compat(rng_key, 5)
                b_h_t, b_o0_t, b_o1_t, b_o2_t = _unpack_flat_part4_u32(
                    flat_u32, B_h, B_o0, B_o1, B_o2, slices_frozen, wire_version=wire_v
                )
                if has_tok_ext:
                    v_h, v_o0, v_o1, v_o2 = _unpack_flat_part4_v73_u32(
                        flat_u32, B_h, B_o0, B_o1, B_o2, slices_frozen
                    )
                else:
                    v_h = v_o0 = v_o1 = v_o2 = (None, None)
                inv_t = jnp.float32(1.0) / jnp.maximum(
                    temp_f32.astype(jnp.float32), jnp.float32(1.0e-6)
                )
                h_lg = _eval_bucket_lg(actor_inf, b_h_t, v_h, inv_t)
                next_st, h_ch, h_lp, si_rec = _sample_single_interv_hero_step(
                    key_h,
                    h_lg,
                    b_h_t[4],
                    b_h_t[3],
                    b_h_t[0],
                    si_state,
                    pending_td,
                    heldout_mask,
                    si_cfg,
                    hero_gids=hero_gids,
                )
                o0_ch, _, o0_lp, _ = sample_gumbel_actions_dense_bk(
                    key_o0, _eval_bucket_lg(o0_inf, b_o0_t, v_o0, inv_t), None, b_o0_t[4]
                )
                o1_ch, _, o1_lp, _ = sample_gumbel_actions_dense_bk(
                    key_o1, _eval_bucket_lg(o1_inf, b_o1_t, v_o1, inv_t), None, b_o1_t[4]
                )
                o2_ch, _, o2_lp, _ = sample_gumbel_actions_dense_bk(
                    key_o2, _eval_bucket_lg(o2_inf, b_o2_t, v_o2, inv_t), None, b_o2_t[4]
                )
                all_ch = jnp.concatenate([h_ch, o0_ch, o1_ch, o2_ch], axis=0)
                all_lp = jnp.concatenate([h_lp, o0_lp, o1_lp, o2_lp], axis=0)
                if pad_rows > 0:
                    all_ch = jnp.pad(all_ch, (0, pad_rows))
                    all_lp = jnp.pad(all_lp, ((0, pad_rows), (0, 0)))
                return next_key, all_ch, all_lp, next_st, si_rec

            self._flat_rollout_jit_cache[s_key] = rollout_step_league_3opp_flat_u32_si_fn
            return rollout_step_league_3opp_flat_u32_si_fn

        @jax.jit
        def rollout_step_league_3opp_flat_u32_fn(
            actor_inf: RolloutInferParams,
            o0_inf: RolloutInferParams,
            o1_inf: RolloutInferParams,
            o2_inf: RolloutInferParams,
            flat_u32: jax.Array,
            rng_key: jax.Array,
            temp_f32: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            """Fused 1-H2D / 1-launch 4-policy rollout step padded to `total_cap` for stragglers."""
            next_key, (key_h, key_o0, key_o1, key_o2) = _split_rng_key_raw_compat(rng_key, 5)
            b_h_t, b_o0_t, b_o1_t, b_o2_t = _unpack_flat_part4_u32(
                flat_u32, B_h, B_o0, B_o1, B_o2, slices_frozen, wire_version=wire_v
            )
            if has_tok_ext:
                v_h, v_o0, v_o1, v_o2 = _unpack_flat_part4_v73_u32(
                    flat_u32, B_h, B_o0, B_o1, B_o2, slices_frozen
                )
            else:
                v_h = v_o0 = v_o1 = v_o2 = (None, None)
            inv_t = jnp.float32(1.0) / jnp.maximum(
                temp_f32.astype(jnp.float32), jnp.float32(1.0e-6)
            )

            def _run_bucket(
                p_inf: RolloutInferParams,
                bt: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
                v73_pair: tuple[jax.Array | None, jax.Array | None],
                b_key: jax.Array,
                *,
                is_hero_bucket: bool = False,
            ) -> tuple[jax.Array, jax.Array]:
                lg_s = _eval_bucket_lg(p_inf, bt, v73_pair, inv_t)
                if is_hero_bucket and self._use_q_beh:
                    ch_k, lp_k = sample_gumbel_with_commit_floor_dense_bk(
                        b_key, lg_s, bt[4], bt[3], bt[0], self._q_beh_commit_floor
                    )
                else:
                    ch_k, _, lp_k, _ = sample_gumbel_actions_dense_bk(
                        b_key, lg_s, None, bt[4], compute_chosen_logp=False
                    )
                return ch_k, lp_k

            h_ch, h_lp = _run_bucket(actor_inf, b_h_t, v_h, key_h, is_hero_bucket=True)
            o0_ch, o0_lp = _run_bucket(o0_inf, b_o0_t, v_o0, key_o0)
            o1_ch, o1_lp = _run_bucket(o1_inf, b_o1_t, v_o1, key_o1)
            o2_ch, o2_lp = _run_bucket(o2_inf, b_o2_t, v_o2, key_o2)
            all_ch = jnp.concatenate([h_ch, o0_ch, o1_ch, o2_ch], axis=0)
            all_lp = jnp.concatenate([h_lp, o0_lp, o1_lp, o2_lp], axis=0)
            if pad_rows > 0:
                all_ch = jnp.pad(all_ch, (0, pad_rows))
                all_lp = jnp.pad(all_lp, ((0, pad_rows), (0, 0)))
            return next_key, all_ch, all_lp

        self._flat_rollout_jit_cache[s_key] = rollout_step_league_3opp_flat_u32_fn
        return rollout_step_league_3opp_flat_u32_fn
