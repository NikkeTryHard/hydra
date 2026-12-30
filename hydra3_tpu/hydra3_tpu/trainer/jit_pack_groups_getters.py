"""JIT getters for grouped rollout packing kernels."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from ..eval_tpu import (
    _flat_slices_cache_key,
)
from .packets import (
    PackedRolloutGroup,
)
from .raw_unpack_k import (
    _unpack_flat_raw_k_batch,
)
from .raw_unpack_k_views import (
    _flat_raw_k_split_bounds,
    _flat_raw_k_v73_bf16_bounds,
    _unpack_flat_raw_k_split_bf16,
)
from .raw_views import (
    _is_packed_raw_slices,
)


class _JitPackGroupsGettersMixin:
    def _get_stack_and_pack_raw_groups_flat_fn(
        self,
        raw_slices: dict[str, Any],
        *,
        use_both_lp: bool = True,
        split_bf16: bool | None = None,
        skip_belief_targets: bool | None = None,
        k_stage: int | None = None,
        pre_unpart_old_lp: bool = False,
        skip_priv_extra: bool = False,
    ) -> Any:
        """Zero-width-bitcast flat raw-K unpacker + optional partitioned behavior-logp unpartitioner."""
        Bc = self.rl_cfg.batch_per_cohort
        K = self.pack_steps
        K_st = K if k_stage is None else int(k_stage)
        B_micro = K * Bc
        B_st = K_st * Bc
        n_steps = self.rl_cfg.num_cohorts * self.rl_cfg.horizon
        n_grp_total = n_steps // K
        n_st_total = n_steps // K_st
        can_split = _flat_raw_k_split_bounds(raw_slices, B_st)[0]
        use_split = can_split if split_bf16 is None else (bool(split_bf16) and can_split)
        skip_bt = (
            self._skip_belief_targets if skip_belief_targets is None else bool(skip_belief_targets)
        )
        skip_priv = bool(skip_priv_extra)
        wire_v = self._wire_version
        key = (
            wire_v,
            _flat_slices_cache_key(raw_slices),
            bool(use_both_lp),
            bool(use_split),
            bool(skip_bt),
            K_st,
            bool(pre_unpart_old_lp),
            skip_priv,
        )
        fn = self._flat_pack_jit_cache.get(key)
        if fn is not None:
            return fn

        slices_frozen = dict(raw_slices)
        is_packed_rk = _is_packed_raw_slices(slices_frozen)
        if is_packed_rk:
            pack_out_s = self._pack_out_s_packed_nopriv if skip_priv else self._pack_out_s_packed
        else:
            pack_out_s = self._pack_out_s_nopriv if skip_priv else self._pack_out_s
        has_ext, _, _, has_cf, _, _ = _flat_raw_k_v73_bf16_bounds(slices_frozen, B_st)
        if pack_out_s is not None and pack_out_s[0] is not None:
            pkts_s = pack_out_s[0]
            if not has_ext and pkts_s.tok_ext_bf16 is not None:
                pkts_s = pkts_s._replace(tok_ext_bf16=None)
            if not has_cf and pkts_s.cand_feat_bf16 is not None:
                pkts_s = pkts_s._replace(cand_feat_bf16=None)
            if pkts_s is not pack_out_s[0]:
                pack_out_s = (pkts_s,) + pack_out_s[1:]

        if use_split:
            if use_both_lp and pre_unpart_old_lp:

                @jax.jit(out_shardings=pack_out_s)
                def stack_and_pack_raw_groups_flat_prelp_fn(
                    flat_bf16_groups: tuple[jax.Array, ...],  # n_st_total * [2 * s_tail] bf16
                    flat_tail_groups: tuple[
                        jax.Array, ...
                    ],  # n_st_total * [total_words - s_tail] u32
                    ch_all_d: jax.Array,  # [n_grp_total, B_micro] i32
                    flat_old_chunks: tuple[jax.Array, ...],  # n_st_total * [B_st, 32] f32
                    hero_all_d: jax.Array,  # [n_grp_total, B_micro] bool
                ) -> tuple[PackedRolloutGroup, jax.Array, jax.Array, jax.Array]:
                    pkts_all = _unpack_flat_raw_k_split_bf16(
                        flat_bf16_groups,
                        flat_tail_groups,
                        n_st_total,
                        B_st,
                        slices_frozen,
                        wire_version=wire_v,
                        skip_belief_targets=skip_bt,
                        skip_priv_extra=skip_priv,
                        out_groups=n_grp_total,
                        out_b_micro=B_micro,
                    )
                    old_ns = jnp.stack(flat_old_chunks, axis=0).reshape(n_grp_total, B_micro, 32)
                    return pkts_all, ch_all_d.astype(jnp.int32), old_ns, hero_all_d

                self._flat_pack_jit_cache[key] = stack_and_pack_raw_groups_flat_prelp_fn
                return stack_and_pack_raw_groups_flat_prelp_fn

            if use_both_lp:

                @jax.jit(out_shardings=pack_out_s)
                def stack_and_pack_raw_groups_flat_fn(
                    flat_bf16_groups: tuple[jax.Array, ...],  # n_st_total * [2 * s_tail] bf16
                    flat_tail_groups: tuple[
                        jax.Array, ...
                    ],  # n_st_total * [total_words - s_tail] u32
                    ch_all_d: jax.Array,  # [n_grp_total, B_micro] i32
                    flat_both_lp: tuple[jax.Array, ...],  # n_steps * [B_hero+B_opp, 32] f32
                    comb_slot_all_d: jax.Array,  # [n_steps, Bc] i32
                    hero_all_d: jax.Array,  # [n_grp_total, B_micro] bool
                ) -> tuple[PackedRolloutGroup, jax.Array, jax.Array, jax.Array]:
                    pkts_all = _unpack_flat_raw_k_split_bf16(
                        flat_bf16_groups,
                        flat_tail_groups,
                        n_st_total,
                        B_st,
                        slices_frozen,
                        wire_version=wire_v,
                        skip_belief_targets=skip_bt,
                        skip_priv_extra=skip_priv,
                        out_groups=n_grp_total,
                        out_b_micro=B_micro,
                    )
                    both_lp_all = jnp.stack(flat_both_lp, axis=0)
                    old_ns = jax.vmap(lambda lp, cs: lp[cs])(both_lp_all, comb_slot_all_d).reshape(
                        n_grp_total, B_micro, 32
                    )
                    return pkts_all, ch_all_d.astype(jnp.int32), old_ns, hero_all_d

                self._flat_pack_jit_cache[key] = stack_and_pack_raw_groups_flat_fn
                return stack_and_pack_raw_groups_flat_fn

            @jax.jit(out_shardings=pack_out_s)
            def stack_and_pack_raw_groups_flat_std_fn(
                flat_bf16_groups: tuple[jax.Array, ...],
                flat_tail_groups: tuple[jax.Array, ...],
                flat_ch_local: tuple[jax.Array, ...],
                flat_old: tuple[jax.Array, ...],
                flat_hero: tuple[jax.Array, ...],
            ) -> tuple[PackedRolloutGroup, jax.Array, jax.Array, jax.Array]:
                pkts_all = _unpack_flat_raw_k_split_bf16(
                    flat_bf16_groups,
                    flat_tail_groups,
                    n_st_total,
                    B_st,
                    slices_frozen,
                    wire_version=wire_v,
                    skip_belief_targets=skip_bt,
                    skip_priv_extra=skip_priv,
                    out_groups=n_grp_total,
                    out_b_micro=B_micro,
                )
                ch_ns = (
                    jnp.stack(flat_ch_local, axis=0).reshape(n_grp_total, B_micro).astype(jnp.int32)
                )
                old_ns = jnp.stack(flat_old, axis=0).reshape(n_grp_total, B_micro, 32)
                hero_ns = jnp.stack(flat_hero, axis=0).reshape(n_grp_total, B_micro)
                return pkts_all, ch_ns, old_ns, hero_ns

            self._flat_pack_jit_cache[key] = stack_and_pack_raw_groups_flat_std_fn
            return stack_and_pack_raw_groups_flat_std_fn

        if use_both_lp and pre_unpart_old_lp:

            @jax.jit(out_shardings=pack_out_s)
            def stack_and_pack_raw_groups_flat_u32_prelp_fn(
                flat_raw_groups: tuple[jax.Array, ...],  # n_st_total * [total_words] u32
                ch_all_d: jax.Array,  # [n_grp_total, B_micro] i32
                flat_old_chunks: tuple[jax.Array, ...],  # n_st_total * [B_st, 32] f32
                hero_all_d: jax.Array,  # [n_grp_total, B_micro] bool
            ) -> tuple[PackedRolloutGroup, jax.Array, jax.Array, jax.Array]:
                flat_all = jnp.stack(flat_raw_groups, axis=0)
                pkts_all = _unpack_flat_raw_k_batch(
                    flat_all,
                    n_st_total,
                    B_st,
                    slices_frozen,
                    wire_version=wire_v,
                    skip_belief_targets=skip_bt,
                    skip_priv_extra=skip_priv,
                    out_groups=n_grp_total,
                    out_b_micro=B_micro,
                )
                old_ns = jnp.stack(flat_old_chunks, axis=0).reshape(n_grp_total, B_micro, 32)
                return pkts_all, ch_all_d.astype(jnp.int32), old_ns, hero_all_d

            self._flat_pack_jit_cache[key] = stack_and_pack_raw_groups_flat_u32_prelp_fn
            return stack_and_pack_raw_groups_flat_u32_prelp_fn

        if use_both_lp:

            @jax.jit(out_shardings=pack_out_s)
            def stack_and_pack_raw_groups_flat_u32_fn(
                flat_raw_groups: tuple[jax.Array, ...],  # n_st_total * [total_words] u32
                ch_all_d: jax.Array,  # [n_grp_total, B_micro] i32
                flat_both_lp: tuple[jax.Array, ...],  # n_steps * [B_hero+B_opp, 32] f32
                comb_slot_all_d: jax.Array,  # [n_steps, Bc] i32
                hero_all_d: jax.Array,  # [n_grp_total, B_micro] bool
            ) -> tuple[PackedRolloutGroup, jax.Array, jax.Array, jax.Array]:
                flat_all = jnp.stack(flat_raw_groups, axis=0)
                pkts_all = _unpack_flat_raw_k_batch(
                    flat_all,
                    n_st_total,
                    B_st,
                    slices_frozen,
                    wire_version=wire_v,
                    skip_belief_targets=skip_bt,
                    skip_priv_extra=skip_priv,
                    out_groups=n_grp_total,
                    out_b_micro=B_micro,
                )
                both_lp_all = jnp.stack(flat_both_lp, axis=0)
                old_ns = jax.vmap(lambda lp, cs: lp[cs])(both_lp_all, comb_slot_all_d).reshape(
                    n_grp_total, B_micro, 32
                )
                return pkts_all, ch_all_d.astype(jnp.int32), old_ns, hero_all_d

            self._flat_pack_jit_cache[key] = stack_and_pack_raw_groups_flat_u32_fn
            return stack_and_pack_raw_groups_flat_u32_fn

        @jax.jit(out_shardings=pack_out_s)
        def stack_and_pack_raw_groups_flat_std_u32_fn(
            flat_raw_groups: tuple[jax.Array, ...],
            flat_ch_local: tuple[jax.Array, ...],
            flat_old: tuple[jax.Array, ...],
            flat_hero: tuple[jax.Array, ...],
        ) -> tuple[PackedRolloutGroup, jax.Array, jax.Array, jax.Array]:
            flat_all = jnp.stack(flat_raw_groups, axis=0)
            pkts_all = _unpack_flat_raw_k_batch(
                flat_all,
                n_st_total,
                B_st,
                slices_frozen,
                wire_version=wire_v,
                skip_belief_targets=skip_bt,
                skip_priv_extra=skip_priv,
                out_groups=n_grp_total,
                out_b_micro=B_micro,
            )
            ch_ns = jnp.stack(flat_ch_local, axis=0).reshape(n_grp_total, B_micro).astype(jnp.int32)
            old_ns = jnp.stack(flat_old, axis=0).reshape(n_grp_total, B_micro, 32)
            hero_ns = jnp.stack(flat_hero, axis=0).reshape(n_grp_total, B_micro)
            return pkts_all, ch_ns, old_ns, hero_ns

        self._flat_pack_jit_cache[key] = stack_and_pack_raw_groups_flat_std_u32_fn
        return stack_and_pack_raw_groups_flat_std_u32_fn
