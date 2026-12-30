"""JIT getters for compact league rollout kernels."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from ..eval_tpu import (
    _flat_slices_cache_key,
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
    _unpack_flat_part_split_bf16,
    _unpack_flat_part_v73_split_bf16,
)
from .raw_unpack_split import (
    _unpack_flat_part4_split_bf16,
    _unpack_flat_part4_v73_split_bf16,
    _unpack_flat_slice_actor_u32,
    _unpack_flat_slice_actor_v73_u32,
)
from .raw_views import (
    RolloutInferParams,
    rollout_infer_params_to_dict,
)
from .sampling_helpers import (
    sample_gumbel_with_commit_floor_dense_bk,
)


class _JitLeagueRolloutGettersMixin:
    def _get_rollout_step_league_flat_split_bf16_fn(
        self, slices: dict[str, Any], *, with_si: bool = False
    ) -> Any:
        """Wave-53A zero-bitcast split `(bf16, tail_u32)` 1-opp flat league rollout JIT."""
        wire_v = self._wire_version
        use_si = bool(with_si and self._use_single_interv)
        s_key = (
            "flat_1opp_split_bf16_si" if use_si else "flat_1opp_split_bf16",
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

        def _eval_1opp_split(
            actor_inf: RolloutInferParams,
            opp_inf: RolloutInferParams,
            flat_bf16: jax.Array,
            flat_tail: jax.Array,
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
            ) = _unpack_flat_part_split_bf16(
                flat_bf16, flat_tail, B_hero, B_opp, slices_frozen, wire_version=wire_v
            )
            if has_tok_ext:
                maj_ext, min_ext, maj_cf, min_cf = _unpack_flat_part_v73_split_bf16(
                    flat_bf16, B_hero, B_opp, slices_frozen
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
            def rollout_step_league_flat_split_bf16_si_fn(
                actor_inf: RolloutInferParams,
                opp_inf: RolloutInferParams,
                flat_bf16: jax.Array,
                flat_tail: jax.Array,
                rng_key: jax.Array,
                temp_f32: jax.Array,
                si_state: TableExplorationState,
                hero_gids: jax.Array,
                pending_td: jax.Array,
                heldout_mask: jax.Array,
            ) -> tuple[jax.Array, jax.Array, jax.Array, TableExplorationState, SingleIntervStepRec]:
                next_key, (key_maj, key_min) = _split_rng_key_raw_compat(rng_key, 3)
                h_lg, o_lg, maj_tok, maj_desc, maj_lc, min_lc = _eval_1opp_split(
                    actor_inf, opp_inf, flat_bf16, flat_tail, temp_f32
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

            self._flat_rollout_jit_cache[s_key] = rollout_step_league_flat_split_bf16_si_fn
            return rollout_step_league_flat_split_bf16_si_fn

        @jax.jit
        def rollout_step_league_flat_split_bf16_fn(
            actor_inf: RolloutInferParams,
            opp_inf: RolloutInferParams,
            flat_bf16: jax.Array,
            flat_tail: jax.Array,
            rng_key: jax.Array,
            temp_f32: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            """Zero-bitcast split-BF16 rollout step: returns (next_key, both_ch, both_lp)."""
            next_key, (key_maj, key_min) = _split_rng_key_raw_compat(rng_key, 3)
            h_lg, o_lg, maj_tok, maj_desc, maj_lc, min_lc = _eval_1opp_split(
                actor_inf, opp_inf, flat_bf16, flat_tail, temp_f32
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

        self._flat_rollout_jit_cache[s_key] = rollout_step_league_flat_split_bf16_fn
        return rollout_step_league_flat_split_bf16_fn

    def _get_rollout_step_league_3opp_flat_split_bf16_fn(
        self, slices: dict[str, Any], *, with_si: bool = False
    ) -> Any:
        """Wave-53A zero-bitcast split `(bf16, tail_u32)` 4-bucket (3-opp) flat rollout JIT."""
        wire_v = self._wire_version
        use_si = bool(with_si and self._use_single_interv)
        B_h = self._b_hero_3
        B_o0, B_o1, B_o2 = self._b_opp_3_caps
        s_key = (
            "flat_3opp_split_bf16_si" if use_si else "flat_3opp_split_bf16",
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
            def rollout_step_league_3opp_flat_split_bf16_si_fn(
                actor_inf: RolloutInferParams,
                o0_inf: RolloutInferParams,
                o1_inf: RolloutInferParams,
                o2_inf: RolloutInferParams,
                flat_bf16: jax.Array,
                flat_tail: jax.Array,
                rng_key: jax.Array,
                temp_f32: jax.Array,
                si_state: TableExplorationState,
                hero_gids: jax.Array,
                pending_td: jax.Array,
                heldout_mask: jax.Array,
            ) -> tuple[jax.Array, jax.Array, jax.Array, TableExplorationState, SingleIntervStepRec]:
                next_key, (key_h, key_o0, key_o1, key_o2) = _split_rng_key_raw_compat(rng_key, 5)
                b_h_t, b_o0_t, b_o1_t, b_o2_t = _unpack_flat_part4_split_bf16(
                    flat_bf16, flat_tail, B_h, B_o0, B_o1, B_o2, slices_frozen, wire_version=wire_v
                )
                if has_tok_ext:
                    v_h, v_o0, v_o1, v_o2 = _unpack_flat_part4_v73_split_bf16(
                        flat_bf16, B_h, B_o0, B_o1, B_o2, slices_frozen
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

            self._flat_rollout_jit_cache[s_key] = rollout_step_league_3opp_flat_split_bf16_si_fn
            return rollout_step_league_3opp_flat_split_bf16_si_fn

        @jax.jit
        def rollout_step_league_3opp_flat_split_bf16_fn(
            actor_inf: RolloutInferParams,
            o0_inf: RolloutInferParams,
            o1_inf: RolloutInferParams,
            o2_inf: RolloutInferParams,
            flat_bf16: jax.Array,
            flat_tail: jax.Array,
            rng_key: jax.Array,
            temp_f32: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            """Zero-bitcast 4-policy rollout step padded to `total_cap` for stragglers."""
            next_key, (key_h, key_o0, key_o1, key_o2) = _split_rng_key_raw_compat(rng_key, 5)
            b_h_t, b_o0_t, b_o1_t, b_o2_t = _unpack_flat_part4_split_bf16(
                flat_bf16, flat_tail, B_h, B_o0, B_o1, B_o2, slices_frozen, wire_version=wire_v
            )
            if has_tok_ext:
                v_h, v_o0, v_o1, v_o2 = _unpack_flat_part4_v73_split_bf16(
                    flat_bf16, B_h, B_o0, B_o1, B_o2, slices_frozen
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

        self._flat_rollout_jit_cache[s_key] = rollout_step_league_3opp_flat_split_bf16_fn
        return rollout_step_league_3opp_flat_split_bf16_fn

    def _get_rollout_step_strag_scatter_u32_fn(self, B_strag: int, slices: dict[str, Any]) -> Any:
        """Fix #4 zero-clobber in-place straggler scatter JIT (`mode='drop'`, donated buffers)."""
        bs_len = int(B_strag)
        wire_v = self._wire_version
        s_key = ("strag_scatter", wire_v, bs_len, _flat_slices_cache_key(slices))
        fn = self._flat_rollout_jit_cache.get(s_key)
        if fn is not None:
            return fn

        actor_cfg = self.actor_cfg
        rkops = self.rollout_kernel_ops
        slices_frozen = dict(slices)
        has_tok_ext = self._has_tok_ext

        @jax.jit(donate_argnums=(2, 3))
        def rollout_step_strag_scatter_u32_fn(
            opp_inf: RolloutInferParams,
            flat_u32: jax.Array,
            both_ch: jax.Array,
            both_lp: jax.Array,
            write_off: jax.Array,
            n_strag: jax.Array,
            rng_key: jax.Array,
            temp_f32: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            """Evaluate straggler opp slot on `B_strag` rows and scatter in-place without clobber."""
            total_cap = int(both_ch.shape[0])
            next_key, (key_s,) = _split_rng_key_raw_compat(rng_key, 2)
            s_tok, s_ev, s_el, s_desc, s_lc = _unpack_flat_slice_actor_u32(
                flat_u32, bs_len, slices_frozen, wire_version=wire_v
            )
            s_ext, s_cf = (
                _unpack_flat_slice_actor_v73_u32(flat_u32, bs_len, slices_frozen)
                if has_tok_ext
                else (None, None)
            )
            opp_p = rollout_infer_params_to_dict(opp_inf)
            s_logits = forward_model(
                opp_p,
                actor_cfg,
                s_tok,
                tokens_ext_bf16=s_ext,
                events_u32=s_ev,
                event_lens=s_el,
                desc_bk=s_desc,
                cand_feat_bf16=s_cf,
                legal_counts=s_lc,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
            ).action_logits
            assert s_logits is not None
            inv_t = jnp.float32(1.0) / jnp.maximum(
                temp_f32.astype(jnp.float32), jnp.float32(1.0e-6)
            )
            s_ch, _, s_lp, _ = sample_gumbel_actions_dense_bk(
                key_s, s_logits * inv_t, None, s_lc, compute_chosen_logp=False
            )
            ar_s = jnp.arange(bs_len, dtype=jnp.int32)
            dst = jnp.where(
                ar_s < n_strag.astype(jnp.int32),
                write_off.astype(jnp.int32) + ar_s,
                jnp.int32(total_cap),
            )
            both_ch = both_ch.at[dst].set(s_ch, mode="drop")
            both_lp = both_lp.at[dst, :].set(s_lp, mode="drop")
            return next_key, both_ch, both_lp

        self._flat_rollout_jit_cache[s_key] = rollout_step_strag_scatter_u32_fn
        return rollout_step_strag_scatter_u32_fn
