"""JIT getters for raw1 self-play packing kernels."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ..config import (
    CAND_FEAT_COLS_V73,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    TOK_EXT_COLS_V73,
)
from ..eval_tpu import (
    _flat_slice_max_events,
    _flat_slice_start,
    _flat_slices_cache_key,
)
from ..kernels.stem_pack_3g_packed_vmem import (
    TOK_META_ROWS as _TOK_META_ROWS,
)
from ..kernels.stem_pack_3g_packed_vmem import (
    TOK_TILE_U32_COLS as _TOK_TILE_U32_COLS,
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
from .packets import (
    PackedRolloutGroup,
)
from .raw_unpack_k_views import (
    _flat_raw_k_split_bounds,
    _flat_raw_k_v73_bf16_bounds,
    _unpack_bf16_col16_steps,
    _unpack_desc_bk_from_u32_flat,
)
from .raw_unpack_split import (
    _unpack_flat_raw1_actor_packed_split_bf16,
    _unpack_flat_raw1_actor_split_bf16,
    _unpack_flat_raw1_actor_v73_split_bf16,
)
from .raw_views import (
    RolloutInferParams,
    _is_packed_raw_slices,
    rollout_infer_params_to_dict,
)
from .sampling_helpers import (
    sample_gumbel_with_commit_floor_dense_bk,
)


class _JitRaw1GettersMixin:
    def _get_rollout_step_selfplay_raw1_fn(
        self, raw1_slices: dict[str, Any], *, with_si: bool = False
    ) -> Any:
        """Single-upload split-BF16 raw-1 + slim 34-leaf RolloutInferParams self-play step."""
        wire_v = self._wire_version
        use_si = bool(with_si and self._use_single_interv)
        s_key = (
            "selfplay_raw1_si" if use_si else "selfplay_raw1",
            wire_v,
            _flat_slices_cache_key(raw1_slices),
        )
        fn = self._flat_rollout_jit_cache.get(s_key)
        if fn is not None:
            return fn

        actor_cfg = self.actor_cfg
        rkops = self.rollout_kernel_ops
        Bc = self.rl_cfg.batch_per_cohort
        slices_frozen = dict(raw1_slices)
        is_packed = _is_packed_raw_slices(slices_frozen)
        has_tok_ext = self._has_tok_ext
        si_cfg = self._si_cfg

        _, _, _, _, _, s_tail_r1 = _flat_raw_k_split_bounds(slices_frozen, Bc)
        dbk_key_r1 = "desc_bk" if "desc_bk" in slices_frozen else "desc_bk_i8"
        s_dbk_r1 = _flat_slice_start(slices_frozen, dbk_key_r1) - s_tail_r1

        def _eval_sp_raw1(
            actor_inf: RolloutInferParams,
            raw1_bf16: jax.Array,
            raw1_tail: jax.Array,
            temp_f32: jax.Array,
        ):
            tok_ext, cand_feat = (
                _unpack_flat_raw1_actor_v73_split_bf16(raw1_bf16, Bc, slices_frozen)
                if has_tok_ext
                else (None, None)
            )
            desc_u32 = raw1_tail[s_dbk_r1 : s_dbk_r1 + (Bc * 32 * 4)].reshape(Bc, 32, 4)
            if is_packed:
                tok_tile_u32, tok_meta_bf16, ev, el, _desc_unused, lcs = (
                    _unpack_flat_raw1_actor_packed_split_bf16(
                        raw1_bf16, raw1_tail, Bc, slices_frozen, wire_version=wire_v
                    )
                )
                tok_p128: jax.Array | None = None
                tok_pk: tuple[jax.Array, jax.Array] | None = (tok_tile_u32, tok_meta_bf16)
            else:
                tok_p128, ev, el, _desc_unused, lcs = _unpack_flat_raw1_actor_split_bf16(
                    raw1_bf16, raw1_tail, Bc, slices_frozen, wire_version=wire_v
                )
                tok_pk = None
            out = forward_model(
                rollout_infer_params_to_dict(actor_inf),
                actor_cfg,
                tok_p128,
                tokens_packed=tok_pk,
                tokens_ext_bf16=tok_ext,
                events_u32=ev,
                event_lens=el,
                desc_bk=None,
                desc_u32=desc_u32,
                cand_feat_bf16=cand_feat,
                legal_counts=lcs,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
            )
            assert out.action_logits is not None
            inv_t = jnp.float32(1.0) / jnp.maximum(
                temp_f32.astype(jnp.float32), jnp.float32(1.0e-6)
            )
            return out.action_logits * inv_t, tok_p128, tok_pk, desc_u32, lcs

        if use_si:
            assert si_cfg is not None

            @jax.jit
            def rollout_step_selfplay_raw1_si_fn(
                actor_inf: RolloutInferParams,
                raw1_bf16: jax.Array,
                raw1_tail: jax.Array,
                rng_key: jax.Array,
                temp_f32: jax.Array,
                si_state: TableExplorationState,
                pending_td: jax.Array,
                heldout_mask: jax.Array,
            ) -> tuple[jax.Array, jax.Array, jax.Array, TableExplorationState, SingleIntervStepRec]:
                next_key, (step_key,) = _split_rng_key_raw_compat(rng_key, 2)
                lg, tok_p128, tok_pk, desc_u32, lcs = _eval_sp_raw1(
                    actor_inf, raw1_bf16, raw1_tail, temp_f32
                )
                desc_bk = lax.bitcast_convert_type(desc_u32, jnp.int8).reshape(Bc, 32, 16)
                next_st, ch_local, old_logp_bk, si_rec = _sample_single_interv_hero_step(
                    step_key,
                    lg,
                    lcs,
                    desc_bk,
                    tok_p128,
                    si_state,
                    pending_td,
                    heldout_mask,
                    si_cfg,
                    tokens_packed=tok_pk,
                )
                return next_key, ch_local, old_logp_bk, next_st, si_rec

            self._flat_rollout_jit_cache[s_key] = rollout_step_selfplay_raw1_si_fn
            return rollout_step_selfplay_raw1_si_fn

        @jax.jit
        def rollout_step_selfplay_raw1_fn(
            actor_inf: RolloutInferParams,
            raw1_bf16: jax.Array,
            raw1_tail: jax.Array,
            rng_key: jax.Array,
            temp_f32: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            """Zero-bitcast raw-1 self-play rollout step: returns (next_key, ch_local, old_lp)."""
            next_key, (step_key,) = _split_rng_key_raw_compat(rng_key, 2)
            lg, tok_p128, tok_pk, desc_u32, lcs = _eval_sp_raw1(
                actor_inf, raw1_bf16, raw1_tail, temp_f32
            )
            if self._use_q_beh:
                desc_bk = lax.bitcast_convert_type(desc_u32, jnp.int8).reshape(Bc, 32, 16)
                ch_local, old_logp_bk = sample_gumbel_with_commit_floor_dense_bk(
                    step_key,
                    lg,
                    lcs,
                    desc_bk,
                    tok_p128,
                    self._q_beh_commit_floor,
                    tokens_packed=tok_pk,
                )
            else:
                ch_local, _, old_logp_bk, _ = sample_gumbel_actions_dense_bk(
                    step_key, lg, None, lcs, compute_chosen_logp=False
                )
            return next_key, ch_local, old_logp_bk

        self._flat_rollout_jit_cache[s_key] = rollout_step_selfplay_raw1_fn
        return rollout_step_selfplay_raw1_fn

    def _get_stack_and_pack_raw1_selfplay_fn(
        self, raw1_slices: dict[str, Any], *, skip_priv_extra: bool = False
    ) -> Any:
        """Single-upload raw-1 self-play unpacker (0 bg H2D, 0 u32->bf16 bitcast, {3,2,1,0} layout)."""
        Bc = self.rl_cfg.batch_per_cohort
        K = self.pack_steps
        B_micro = K * Bc
        n_steps = self.rl_cfg.num_cohorts * self.rl_cfg.horizon
        n_grp_total = n_steps // K
        wire_v = self._wire_version
        skip_belief_targets = self._skip_belief_targets
        skip_priv = bool(skip_priv_extra)
        key = (
            "raw1_selfplay",
            wire_v,
            _flat_slices_cache_key(raw1_slices),
            bool(skip_belief_targets),
            skip_priv,
        )
        fn = self._flat_pack_jit_cache.get(key)
        if fn is not None:
            return fn

        slices_frozen = dict(raw1_slices)
        is_packed = _is_packed_raw_slices(slices_frozen)
        max_ev = _flat_slice_max_events(slices_frozen, wire_v)
        if is_packed:
            pack_out_s = self._pack_out_s_packed_nopriv if skip_priv else self._pack_out_s_packed
        else:
            pack_out_s = self._pack_out_s_nopriv if skip_priv else self._pack_out_s
        _, s_tok, n_tok_bf, s_priv, n_priv_bf, s_tail = _flat_raw_k_split_bounds(slices_frozen, Bc)
        has_ext, s_ext, n_ext_bf, has_cf, s_cf, n_cf_bf = _flat_raw_k_v73_bf16_bounds(
            slices_frozen, Bc
        )
        pkts_s = pack_out_s[0]
        if not has_ext and pkts_s.tok_ext_bf16 is not None:
            pkts_s = pkts_s._replace(tok_ext_bf16=None)
        if not has_cf and pkts_s.cand_feat_bf16 is not None:
            pkts_s = pkts_s._replace(cand_feat_bf16=None)
        if pkts_s is not pack_out_s[0]:
            pack_out_s = (pkts_s,) + pack_out_s[1:]
        s_tok_bf = s_tok * 2
        s_priv_bf = s_priv * 2
        s_ext_bf = s_ext * 2
        s_cf_bf = s_cf * 2
        is_pad128 = (not is_packed) and (n_tok_bf == (Bc * 39 * 128))
        s_tile = (_flat_slice_start(slices_frozen, "tok_tile_u32") - s_tail) if is_packed else 0
        s_ev = _flat_slice_start(slices_frozen, "events_u32") - s_tail
        s_el = _flat_slice_start(slices_frozen, "event_lens") - s_tail
        dbk_key = "desc_bk" if "desc_bk" in slices_frozen else "desc_bk_i8"
        s_dbk = _flat_slice_start(slices_frozen, dbk_key) - s_tail
        s_lc = _flat_slice_start(slices_frozen, "legal_counts") - s_tail
        s_b1 = (
            0 if skip_belief_targets else (_flat_slice_start(slices_frozen, "b1_cd1_u8") - s_tail)
        )
        s_b2w = (
            0 if skip_belief_targets else (_flat_slice_start(slices_frozen, "b2_wait_u32") - s_tail)
        )
        s_b2d = (
            0
            if skip_belief_targets
            else (_flat_slice_start(slices_frozen, "b2_danger_u32") - s_tail)
        )
        s_seat = _flat_slice_start(slices_frozen, "actor_seat") - s_tail

        @jax.jit(out_shardings=pack_out_s)
        def stack_and_pack_raw1_selfplay_fn(
            flat_bf16_steps: tuple[jax.Array, ...],  # N_steps * [2 * s_tail] bf16
            flat_tail_steps: tuple[jax.Array, ...],  # N_steps * [total_words - s_tail] u32
            flat_ch_local: tuple[jax.Array, ...],  # N_steps * [Bc] i32
            flat_old: tuple[jax.Array, ...],  # N_steps * [Bc, 32] f32
        ) -> tuple[PackedRolloutGroup, jax.Array, jax.Array, jax.Array]:
            tok_bf: jax.Array | None
            tok_meta_bf: jax.Array | None = None
            if is_packed:
                tok_bf = None
                tok_meta_bf = jnp.stack(
                    [
                        g[s_tok_bf : s_tok_bf + n_tok_bf].reshape(Bc, _TOK_META_ROWS, 128)
                        for g in flat_bf16_steps
                    ],
                    axis=0,
                ).reshape(n_grp_total, B_micro, _TOK_META_ROWS, 128)
            elif is_pad128:
                tok_bf = jnp.stack(
                    [
                        g[s_tok_bf : s_tok_bf + n_tok_bf].reshape(Bc, 39, 128)[
                            :, :, :PUBLIC_WIRE_WIDTH
                        ]
                        for g in flat_bf16_steps
                    ],
                    axis=0,
                ).reshape(n_grp_total, B_micro, 39, PUBLIC_WIRE_WIDTH)
            else:
                tok_bf = jnp.stack(
                    [
                        g[s_tok_bf : s_tok_bf + n_tok_bf].reshape(Bc, 39, PUBLIC_WIRE_WIDTH)
                        for g in flat_bf16_steps
                    ],
                    axis=0,
                ).reshape(n_grp_total, B_micro, 39, PUBLIC_WIRE_WIDTH)
            priv_bf: jax.Array | None = (
                None
                if skip_priv
                else _unpack_bf16_col16_steps(
                    flat_bf16_steps,
                    s_priv_bf,
                    n_priv_bf,
                    n_grp_total,
                    B_micro,
                    39,
                    PRIV_EXTRA_COLS,
                )
            )
            tok_ext_bf: jax.Array | None = (
                _unpack_bf16_col16_steps(
                    flat_bf16_steps,
                    s_ext_bf,
                    n_ext_bf,
                    n_grp_total,
                    B_micro,
                    39,
                    TOK_EXT_COLS_V73,
                )
                if has_ext
                else None
            )
            cand_feat_bf: jax.Array | None = (
                _unpack_bf16_col16_steps(
                    flat_bf16_steps,
                    s_cf_bf,
                    n_cf_bf,
                    n_grp_total,
                    B_micro,
                    32,
                    CAND_FEAT_COLS_V73,
                )
                if has_cf
                else None
            )

            tail_all = jnp.stack(flat_tail_steps, axis=0)
            tok_tile_u32: jax.Array | None = (
                tail_all[:, s_tile : s_tile + Bc * _TOK_TILE_U32_COLS].reshape(
                    n_grp_total, B_micro, _TOK_TILE_U32_COLS
                )
                if is_packed
                else None
            )
            events_u32 = tail_all[:, s_ev : s_ev + Bc * max_ev].reshape(
                n_grp_total, B_micro, max_ev
            )
            event_lens = lax.bitcast_convert_type(tail_all[:, s_el : s_el + Bc], jnp.int32).reshape(
                n_grp_total, B_micro
            )
            desc_bk = _unpack_desc_bk_from_u32_flat(
                tail_all[:, s_dbk : s_dbk + (Bc * 32 * 16) // 4], n_grp_total, B_micro
            )
            legal_counts = lax.bitcast_convert_type(
                tail_all[:, s_lc : s_lc + Bc], jnp.int32
            ).reshape(n_grp_total, B_micro)
            if skip_belief_targets:
                b1_cd1_u8 = jnp.zeros((n_grp_total, 1, 1, 1), dtype=jnp.uint8)
                b2_wait_u32 = jnp.zeros((n_grp_total, 1, 1, 1), dtype=jnp.uint32)
                b2_danger_u32 = jnp.zeros((n_grp_total, 1, 1, 1), dtype=jnp.uint32)
            else:
                b1_cd1_u8 = lax.bitcast_convert_type(
                    tail_all[:, s_b1 : s_b1 + Bc * 37], jnp.uint8
                ).reshape(n_grp_total, B_micro, 4, 37)
                b2_wait_u32 = tail_all[:, s_b2w : s_b2w + Bc * 6].reshape(
                    n_grp_total, B_micro, 3, 2
                )
                b2_danger_u32 = tail_all[:, s_b2d : s_b2d + Bc * 6].reshape(
                    n_grp_total, B_micro, 3, 2
                )
            actor_seat = lax.bitcast_convert_type(
                tail_all[:, s_seat : s_seat + Bc], jnp.int32
            ).reshape(n_grp_total, B_micro)

            pkts_all = PackedRolloutGroup(
                tok_pub_bf16=tok_bf,
                priv_extra_bf16=priv_bf,
                events_u32=events_u32,
                event_lens=event_lens,
                desc_bk=desc_bk,
                legal_counts=legal_counts,
                b1_cd1_u8=b1_cd1_u8,
                b2_wait_u32=b2_wait_u32,
                b2_danger_u32=b2_danger_u32,
                actor_seat=actor_seat,
                tok_ext_bf16=tok_ext_bf,
                cand_feat_bf16=cand_feat_bf,
                tok_tile_u32=tok_tile_u32,
                tok_meta_bf16=tok_meta_bf,
            )
            ch_ns = jnp.stack(flat_ch_local, axis=0).reshape(n_grp_total, B_micro).astype(jnp.int32)
            old_ns = jnp.stack(flat_old, axis=0).reshape(n_grp_total, B_micro, 32)
            hero_ns = jnp.ones((n_grp_total, B_micro), dtype=jnp.bool_)
            return pkts_all, ch_ns, old_ns, hero_ns

        self._flat_pack_jit_cache[key] = stack_and_pack_raw1_selfplay_fn
        return stack_and_pack_raw1_selfplay_fn

    def _get_alloc_raw1_ring_fn(
        self,
        *,
        packed_tok_pub: bool,
        keep_priv_extra: bool,
        has_ext: bool | None = None,
        has_cf: bool | None = None,
        max_ev: int | None = None,
    ) -> Any:
        """Allocate pre-packed `[n_grp_total, B_micro, ...]` rollout ring in Win C TPU layouts."""
        Bc = self.rl_cfg.batch_per_cohort
        K = self.pack_steps
        B_micro = K * Bc
        n_grp_total = (self.rl_cfg.num_cohorts * self.rl_cfg.horizon) // K
        is_packed = bool(packed_tok_pub)
        keep_priv = bool(keep_priv_extra)
        eff_ext = self._has_tok_ext if has_ext is None else bool(has_ext)
        eff_cf = self._has_cand_feat if has_cf is None else bool(has_cf)
        eff_max_ev = self._max_events if max_ev is None else int(max_ev)
        skip_bt = self._skip_belief_targets
        key = (is_packed, keep_priv, eff_ext, eff_cf, eff_max_ev, bool(skip_bt))
        fn = self._raw1_ring_alloc_cache.get(key)
        if fn is not None:
            return fn

        base_pkts_s = self._pkts_all_packed_out_s if is_packed else self._pkts_all_out_s
        ring_pkts_s = base_pkts_s if keep_priv else base_pkts_s._replace(priv_extra_bf16=None)
        if not eff_ext and ring_pkts_s.tok_ext_bf16 is not None:
            ring_pkts_s = ring_pkts_s._replace(tok_ext_bf16=None)
        if not eff_cf and ring_pkts_s.cand_feat_bf16 is not None:
            ring_pkts_s = ring_pkts_s._replace(cand_feat_bf16=None)

        @jax.jit(out_shardings=(ring_pkts_s, None, None))
        def _alloc_raw1_ring_fn() -> tuple[PackedRolloutGroup, jax.Array, jax.Array]:
            b1_sh = (n_grp_total, 1, 1, 1) if skip_bt else (n_grp_total, B_micro, 4, 37)
            b2_sh = (n_grp_total, 1, 1, 1) if skip_bt else (n_grp_total, B_micro, 3, 2)
            pkts_ring = PackedRolloutGroup(
                tok_pub_bf16=(
                    None
                    if is_packed
                    else jnp.zeros(
                        (n_grp_total, B_micro, 39, PUBLIC_WIRE_WIDTH), dtype=jnp.bfloat16
                    )
                ),
                priv_extra_bf16=(
                    jnp.zeros((n_grp_total, B_micro, 39, PRIV_EXTRA_COLS), dtype=jnp.bfloat16)
                    if keep_priv
                    else None
                ),
                events_u32=jnp.zeros((n_grp_total, B_micro, eff_max_ev), dtype=jnp.uint32),
                event_lens=jnp.zeros((n_grp_total, B_micro), dtype=jnp.int32),
                desc_bk=jnp.zeros((n_grp_total, B_micro, 32, 16), dtype=jnp.int8),
                legal_counts=jnp.zeros((n_grp_total, B_micro), dtype=jnp.int32),
                b1_cd1_u8=jnp.zeros(b1_sh, dtype=jnp.uint8),
                b2_wait_u32=jnp.zeros(b2_sh, dtype=jnp.uint32),
                b2_danger_u32=jnp.zeros(b2_sh, dtype=jnp.uint32),
                actor_seat=jnp.zeros((n_grp_total, B_micro), dtype=jnp.int32),
                tok_ext_bf16=(
                    jnp.zeros((n_grp_total, B_micro, 39, TOK_EXT_COLS_V73), dtype=jnp.bfloat16)
                    if eff_ext
                    else None
                ),
                cand_feat_bf16=(
                    jnp.zeros((n_grp_total, B_micro, 32, CAND_FEAT_COLS_V73), dtype=jnp.bfloat16)
                    if eff_cf
                    else None
                ),
                tok_tile_u32=(
                    jnp.zeros((n_grp_total, B_micro, _TOK_TILE_U32_COLS), dtype=jnp.uint32)
                    if is_packed
                    else None
                ),
                tok_meta_bf16=(
                    jnp.zeros((n_grp_total, B_micro, _TOK_META_ROWS, 128), dtype=jnp.bfloat16)
                    if is_packed
                    else None
                ),
            )
            ch_ring = jnp.zeros((n_grp_total, B_micro), dtype=jnp.int32)
            old_ring = jnp.zeros((n_grp_total, B_micro, 32), dtype=jnp.float32)
            return pkts_ring, ch_ring, old_ring

        self._raw1_ring_alloc_cache[key] = _alloc_raw1_ring_fn
        return _alloc_raw1_ring_fn
