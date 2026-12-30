from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from ...eval_tpu import _flat_slice_max_events, _flat_total_words
from ..raw_unpack_k_views import _flat_raw_k_split_bounds, _flat_raw_k_v73_bf16_bounds
from ..raw_unpack_split import _make_lean_raw_k_slices
from ..raw_views import _call_raw_k_slices_fn
from .state import WarmupEnv


def _lower_pack(
    self: Any,
    env: WarmupEnv,
    lowered_jobs: list[tuple[str, Any]],
    *,
    has_raw_k_slot_views: bool,
) -> None:
    Bc = env.Bc
    K = env.K
    T = env.T
    _sds = env._sds
    can_pipe_wu = env.can_pipe_wu
    can_skip_priv_wu = env.can_skip_priv_wu
    ch_all_sds = env.ch_all_sds
    comb_slot_all_sds = env.comb_slot_all_sds
    flat_both_lp_sds = env.flat_both_lp_sds
    flat_ch_sds = env.flat_ch_sds
    flat_groups_sds = env.flat_groups_sds
    flat_hero_sds = env.flat_hero_sds
    flat_old_sds = env.flat_old_sds
    flat_raw_k_on = env.flat_raw_k_on
    flat_raw_sds = env.flat_raw_sds
    flat_rollout_on = env.flat_rollout_on
    flat_rollout_selfplay_on = env.flat_rollout_selfplay_on
    frk_fn = env.frk_fn
    hero_all_sds = env.hero_all_sds
    n_steps = env.n_steps
    old_all_sds = env.old_all_sds
    pkts_all_sds = env.pkts_all_sds
    pkts_all_sds_nopriv = env.pkts_all_sds_nopriv
    raw1_slices_wu = env.raw1_slices_wu
    raw_grp_sds = env.raw_grp_sds
    s_i32 = env.s_i32
    s_tail_r1_wu = env.s_tail_r1_wu
    skip_bt_wu = env.skip_bt_wu
    use_staged_groups = env.use_staged_groups
    wire_v = env.wire_v

    wu_pipe_mode = ""
    wu_pipe_slices: dict[str, Any] | None = None
    wu_pipe_in_sds: tuple[Any, ...] = ()
    wu_pipe_k = K
    if use_staged_groups:
        if flat_raw_k_on:
            assert frk_fn is not None
            K_stage_wu = self._resolve_pipe_k(can_pipeline=can_pipe_wu, pipe_mode="flat_split_bf16")
            B_stage_wu = K_stage_wu * Bc
            n_stage_wu = n_steps // K_stage_wu
            raw_k_slices = _call_raw_k_slices_fn(
                frk_fn, K_stage_wu, Bc, wire_version=wire_v, packed_tok_pub=self._packed_tok_pub
            )
            if skip_bt_wu and has_raw_k_slot_views:
                _, eff_rk_slices, _ = _make_lean_raw_k_slices(raw_k_slices, B_stage_wu)
            else:
                eff_rk_slices = raw_k_slices
            can_split_rk, _, _, _, _, s_tail_rk = _flat_raw_k_split_bounds(
                eff_rk_slices, B_stage_wu
            )
            pack_flat_fn = self._get_stack_and_pack_raw_groups_flat_fn(
                eff_rk_slices,
                use_both_lp=flat_rollout_on,
                split_bf16=can_split_rk,
                skip_belief_targets=skip_bt_wu,
                k_stage=K_stage_wu,
                pre_unpart_old_lp=flat_rollout_on,
            )
            pack_flat_nopriv_fn = (
                self._get_stack_and_pack_raw_groups_flat_fn(
                    eff_rk_slices,
                    use_both_lp=flat_rollout_on,
                    split_bf16=can_split_rk,
                    skip_belief_targets=skip_bt_wu,
                    k_stage=K_stage_wu,
                    pre_unpart_old_lp=flat_rollout_on,
                    skip_priv_extra=True,
                )
                if can_skip_priv_wu
                else None
            )
            flat_old_chunks_sds = (
                tuple(_sds((B_stage_wu, 32), jnp.float32) for _ in range(n_stage_wu))
                if flat_rollout_on
                else ()
            )
            if flat_rollout_on:
                unpart_lp_fn_wu = self._get_unpart_both_lp_chunk_fn(K_stage_wu)
                lowered_jobs.append(
                    (
                        "unpart_both_lp_chunk",
                        unpart_lp_fn_wu.lower(
                            tuple(
                                _sds((self._flat_league_total_rows, 32), jnp.float32)
                                for _ in range(K_stage_wu)
                            ),
                            _sds((K_stage_wu, Bc), jnp.int32),
                        ),
                    )
                )
            if can_split_rk:
                n_bf16_rk = s_tail_rk * 2
                n_tail_rk = _flat_total_words(eff_rk_slices) - s_tail_rk
                wu_pipe_mode = "flat_split_bf16"
                wu_pipe_slices = eff_rk_slices
                wu_pipe_k = K_stage_wu
                wu_pipe_in_sds = (
                    _sds((n_bf16_rk,), jnp.bfloat16),
                    _sds((n_tail_rk,), jnp.uint32),
                )
                flat_bf16_sds = tuple(_sds((n_bf16_rk,), jnp.bfloat16) for _ in range(n_stage_wu))
                flat_tail_sds = tuple(_sds((n_tail_rk,), jnp.uint32) for _ in range(n_stage_wu))
                pack_args_sp: tuple[Any, ...] = (
                    (
                        flat_bf16_sds,
                        flat_tail_sds,
                        ch_all_sds,
                        flat_old_chunks_sds,
                        hero_all_sds,
                    )
                    if flat_rollout_on
                    else (
                        flat_bf16_sds,
                        flat_tail_sds,
                        flat_ch_sds,
                        flat_old_sds,
                        flat_hero_sds,
                    )
                )
                lowered_jobs.append(
                    ("stack_and_pack_raw_groups", pack_flat_fn.lower(*pack_args_sp))
                )
                if pack_flat_nopriv_fn is not None:
                    lowered_jobs.append(
                        (
                            "stack_and_pack_raw_groups_nopriv",
                            pack_flat_nopriv_fn.lower(*pack_args_sp),
                        )
                    )
            else:
                n_raw_rk = _flat_total_words(eff_rk_slices)
                wu_pipe_mode = "flat_u32"
                wu_pipe_slices = eff_rk_slices
                wu_pipe_k = K_stage_wu
                wu_pipe_in_sds = (_sds((n_raw_rk,), jnp.uint32),)
                flat_raw_grps_sds = tuple(_sds((n_raw_rk,), jnp.uint32) for _ in range(n_stage_wu))
                pack_args_u32: tuple[Any, ...] = (
                    (flat_raw_grps_sds, ch_all_sds, flat_old_chunks_sds, hero_all_sds)
                    if flat_rollout_on
                    else (flat_raw_grps_sds, flat_ch_sds, flat_old_sds, flat_hero_sds)
                )
                lowered_jobs.append(
                    ("stack_and_pack_raw_groups", pack_flat_fn.lower(*pack_args_u32))
                )
                if pack_flat_nopriv_fn is not None:
                    lowered_jobs.append(
                        (
                            "stack_and_pack_raw_groups_nopriv",
                            pack_flat_nopriv_fn.lower(*pack_args_u32),
                        )
                    )
        elif flat_rollout_on:
            wu_pipe_mode = "raw_step_group"
            wu_pipe_in_sds = (raw_grp_sds,)
            lowered_jobs.append(
                (
                    "stack_and_pack_raw_groups",
                    self._stack_and_pack_raw_groups_both_lp.lower(
                        flat_groups_sds,
                        ch_all_sds,
                        flat_both_lp_sds,
                        comb_slot_all_sds,
                        hero_all_sds,
                    ),
                )
            )
        else:
            wu_pipe_mode = "raw_step_group"
            wu_pipe_in_sds = (raw_grp_sds,)
            lowered_jobs.append(
                (
                    "stack_and_pack_raw_groups",
                    self._stack_and_pack_raw_groups.lower(
                        flat_groups_sds, flat_ch_sds, flat_old_sds, flat_hero_sds
                    ),
                )
            )
    elif flat_rollout_selfplay_on:
        assert raw1_slices_wu is not None
        n_bf16_r1_wu = s_tail_r1_wu * 2
        n_tail_r1_wu = _flat_total_words(raw1_slices_wu) - s_tail_r1_wu
        if T % K == 0:
            wu_pipe_mode = "raw1_selfplay"
            wu_pipe_slices = raw1_slices_wu
            wu_pipe_k = self._resolve_pipe_k(can_pipeline=can_pipe_wu, pipe_mode="raw1_selfplay")
            wu_pipe_in_sds = (
                tuple(_sds((n_bf16_r1_wu,), jnp.bfloat16) for _ in range(wu_pipe_k)),
                tuple(_sds((n_tail_r1_wu,), jnp.uint32) for _ in range(wu_pipe_k)),
            )
        use_donated_ring_wu = bool(
            can_pipe_wu and wu_pipe_mode == "raw1_selfplay" and wu_pipe_k == K
        )
        if use_donated_ring_wu:
            r1_ext_wu, _, _, r1_cf_wu, _, _ = _flat_raw_k_v73_bf16_bounds(raw1_slices_wu, Bc)
            r1_ev_wu = _flat_slice_max_events(raw1_slices_wu, wire_v)
            alloc_r1_fn = self._get_alloc_raw1_ring_fn(
                packed_tok_pub=self._packed_tok_pub,
                keep_priv_extra=True,
                has_ext=r1_ext_wu,
                has_cf=r1_cf_wu,
                max_ev=r1_ev_wu,
            )
            lowered_jobs.append(("alloc_raw1_ring", alloc_r1_fn.lower()))
            pack_store_fn = self._get_pack_store_raw1_k_fn(raw1_slices_wu, keep_priv_extra=True)
            r1_k_bf16_sds = tuple(_sds((n_bf16_r1_wu,), jnp.bfloat16) for _ in range(K))
            r1_k_tail_sds = tuple(_sds((n_tail_r1_wu,), jnp.uint32) for _ in range(K))
            r1_k_ch_sds = tuple(_sds((Bc,), jnp.int32) for _ in range(K))
            r1_k_old_sds = tuple(_sds((Bc, 32), jnp.float32) for _ in range(K))
            lowered_jobs.append(
                (
                    "pack_store_raw1_k",
                    pack_store_fn.lower(
                        pkts_all_sds,
                        ch_all_sds,
                        old_all_sds,
                        r1_k_bf16_sds,
                        r1_k_tail_sds,
                        r1_k_ch_sds,
                        r1_k_old_sds,
                        s_i32,
                    ),
                )
            )
            if can_skip_priv_wu:
                alloc_r1_np_fn = self._get_alloc_raw1_ring_fn(
                    packed_tok_pub=self._packed_tok_pub,
                    keep_priv_extra=False,
                    has_ext=r1_ext_wu,
                    has_cf=r1_cf_wu,
                    max_ev=r1_ev_wu,
                )
                lowered_jobs.append(("alloc_raw1_ring_nopriv", alloc_r1_np_fn.lower()))
                pack_store_np_fn = self._get_pack_store_raw1_k_fn(
                    raw1_slices_wu, keep_priv_extra=False
                )
                lowered_jobs.append(
                    (
                        "pack_store_raw1_k_nopriv",
                        pack_store_np_fn.lower(
                            pkts_all_sds_nopriv,
                            ch_all_sds,
                            old_all_sds,
                            r1_k_bf16_sds,
                            r1_k_tail_sds,
                            r1_k_ch_sds,
                            r1_k_old_sds,
                            s_i32,
                        ),
                    )
                )
        else:
            pack_sp_r1_fn = self._get_stack_and_pack_raw1_selfplay_fn(raw1_slices_wu)
            r1_pack_args = (
                tuple(_sds((n_bf16_r1_wu,), jnp.bfloat16) for _ in range(n_steps)),
                tuple(_sds((n_tail_r1_wu,), jnp.uint32) for _ in range(n_steps)),
                flat_ch_sds,
                flat_old_sds,
            )
            lowered_jobs.append(
                ("stack_and_pack_raw1_selfplay", pack_sp_r1_fn.lower(*r1_pack_args))
            )
            if can_skip_priv_wu:
                pack_sp_r1_np_fn = self._get_stack_and_pack_raw1_selfplay_fn(
                    raw1_slices_wu, skip_priv_extra=True
                )
                lowered_jobs.append(
                    (
                        "stack_and_pack_raw1_selfplay_nopriv",
                        pack_sp_r1_np_fn.lower(*r1_pack_args),
                    )
                )
    else:
        lowered_jobs.append(
            (
                "stack_and_pack_raw_rollout",
                self._stack_and_pack_raw_rollout.lower(
                    flat_raw_sds, flat_ch_sds, flat_old_sds, flat_hero_sds
                ),
            )
        )

    env.wu_pipe_mode = wu_pipe_mode
    env.wu_pipe_slices = wu_pipe_slices
    env.wu_pipe_in_sds = wu_pipe_in_sds
    env.wu_pipe_k = wu_pipe_k
