from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from ...eval_tpu import _call_slices_fn, _flat_total_words
from ..raw_unpack_part import _flat4_total_words, _flat_part4_split_bounds, _flat_part_split_bounds
from .state import WarmupEnv


def _lower_rollout(
    self: Any,
    env: WarmupEnv,
    lowered_jobs: list[tuple[str, Any]],
    *,
    use_flat_rollout_split: bool,
    use_host_partition: bool,
) -> None:
    Bc = env.Bc
    _sds = env._sds
    a_inf_sds = env.a_inf_sds
    a_ro_sds = env.a_ro_sds
    bc_bool_sds = env.bc_bool_sds
    flat_rollout_on = env.flat_rollout_on
    flat_rollout_selfplay_on = env.flat_rollout_selfplay_on
    fp4_fn = env.fp4_fn
    fps_fn = env.fps_fn
    part_pkt_sds = env.part_pkt_sds
    raw1_slices_wu = env.raw1_slices_wu
    raw_pkt_sds = env.raw_pkt_sds
    rk_raw_sds = env.rk_raw_sds
    rk_sds = env.rk_sds
    rl_cfg = env.rl_cfg
    s_f32 = env.s_f32
    s_i32 = env.s_i32
    s_tail_r1_wu = env.s_tail_r1_wu
    si_st_sds = env.si_st_sds
    use_league = env.use_league
    use_si_wu = env.use_si_wu
    wire_v = env.wire_v

    if use_league:
        if flat_rollout_on:
            assert fps_fn is not None
            part_slices = _call_slices_fn(fps_fn, self._b_hero, self._b_opp, wire_version=wire_v)
            can_sp_1_wu, s_tail_1_wu = _flat_part_split_bounds(
                part_slices, self._b_hero, self._b_opp
            )
            if use_flat_rollout_split and can_sp_1_wu:
                ro_flat_sp_fn = self._get_rollout_step_league_flat_split_bf16_fn(
                    part_slices, with_si=use_si_wu
                )
                ro_1_si_tail = (
                    (si_st_sds, _sds((self._b_hero,), jnp.int32), bc_bool_sds, bc_bool_sds)
                    if use_si_wu
                    else ()
                )
                lowered_jobs.append(
                    (
                        "rollout_league_flat_split_bf16",
                        ro_flat_sp_fn.lower(
                            a_inf_sds,
                            a_inf_sds,
                            _sds((s_tail_1_wu * 2,), jnp.bfloat16),
                            _sds((_flat_total_words(part_slices) - s_tail_1_wu,), jnp.uint32),
                            rk_raw_sds,
                            s_f32,
                            *ro_1_si_tail,
                        ),
                    )
                )
                if use_si_wu and rl_cfg.unify_trunc_head:
                    ro_flat_sp_boot_fn = self._get_rollout_step_league_flat_split_bf16_fn(
                        part_slices, with_si=False
                    )
                    lowered_jobs.append(
                        (
                            "rollout_league_flat_split_bf16_boot",
                            ro_flat_sp_boot_fn.lower(
                                a_inf_sds,
                                a_inf_sds,
                                _sds((s_tail_1_wu * 2,), jnp.bfloat16),
                                _sds(
                                    (_flat_total_words(part_slices) - s_tail_1_wu,),
                                    jnp.uint32,
                                ),
                                rk_raw_sds,
                                s_f32,
                            ),
                        )
                    )
            else:
                ro_flat_fn = self._get_rollout_step_league_flat_u32_fn(
                    part_slices, with_si=use_si_wu
                )
                ro_1_si_tail = (
                    (si_st_sds, _sds((self._b_hero,), jnp.int32), bc_bool_sds, bc_bool_sds)
                    if use_si_wu
                    else ()
                )
                lowered_jobs.append(
                    (
                        "rollout_league_flat_u32",
                        ro_flat_fn.lower(
                            a_inf_sds,
                            a_inf_sds,
                            _sds((_flat_total_words(part_slices),), jnp.uint32),
                            rk_raw_sds,
                            s_f32,
                            *ro_1_si_tail,
                        ),
                    )
                )
                if use_si_wu and rl_cfg.unify_trunc_head:
                    ro_flat_boot_fn = self._get_rollout_step_league_flat_u32_fn(
                        part_slices, with_si=False
                    )
                    lowered_jobs.append(
                        (
                            "rollout_league_flat_u32_boot",
                            ro_flat_boot_fn.lower(
                                a_inf_sds,
                                a_inf_sds,
                                _sds((_flat_total_words(part_slices),), jnp.uint32),
                                rk_raw_sds,
                                s_f32,
                            ),
                        )
                    )
            if fp4_fn is not None:
                b_o0_wu, b_o1_wu, b_o2_wu = self._b_opp_3_caps
                part4_slices = _call_slices_fn(
                    fp4_fn,
                    self._b_hero_3,
                    b_o0_wu,
                    b_o1_wu,
                    b_o2_wu,
                    wire_version=wire_v,
                )
                can_sp_4_wu, s_tail_4_wu = _flat_part4_split_bounds(
                    part4_slices,
                    self._b_hero_3,
                    b_o0_wu,
                    b_o1_wu,
                    b_o2_wu,
                )
                ro_3_si_tail = (
                    (si_st_sds, _sds((self._b_hero_3,), jnp.int32), bc_bool_sds, bc_bool_sds)
                    if use_si_wu
                    else ()
                )
                if use_flat_rollout_split and can_sp_4_wu:
                    ro_3opp_sp_fn = self._get_rollout_step_league_3opp_flat_split_bf16_fn(
                        part4_slices, with_si=use_si_wu
                    )
                    lowered_jobs.append(
                        (
                            "rollout_league_3opp_flat_split_bf16",
                            ro_3opp_sp_fn.lower(
                                a_inf_sds,
                                a_inf_sds,
                                a_inf_sds,
                                a_inf_sds,
                                _sds((s_tail_4_wu * 2,), jnp.bfloat16),
                                _sds(
                                    (_flat4_total_words(part4_slices) - s_tail_4_wu,),
                                    jnp.uint32,
                                ),
                                rk_raw_sds,
                                s_f32,
                                *ro_3_si_tail,
                            ),
                        )
                    )
                    if use_si_wu and rl_cfg.unify_trunc_head:
                        ro_3opp_sp_boot_fn = self._get_rollout_step_league_3opp_flat_split_bf16_fn(
                            part4_slices, with_si=False
                        )
                        lowered_jobs.append(
                            (
                                "rollout_league_3opp_flat_split_bf16_boot",
                                ro_3opp_sp_boot_fn.lower(
                                    a_inf_sds,
                                    a_inf_sds,
                                    a_inf_sds,
                                    a_inf_sds,
                                    _sds((s_tail_4_wu * 2,), jnp.bfloat16),
                                    _sds(
                                        (_flat4_total_words(part4_slices) - s_tail_4_wu,),
                                        jnp.uint32,
                                    ),
                                    rk_raw_sds,
                                    s_f32,
                                ),
                            )
                        )
                else:
                    ro_3opp_fn = self._get_rollout_step_league_3opp_flat_u32_fn(
                        part4_slices, with_si=use_si_wu
                    )
                    lowered_jobs.append(
                        (
                            "rollout_league_3opp_flat_u32",
                            ro_3opp_fn.lower(
                                a_inf_sds,
                                a_inf_sds,
                                a_inf_sds,
                                a_inf_sds,
                                _sds((_flat4_total_words(part4_slices),), jnp.uint32),
                                rk_raw_sds,
                                s_f32,
                                *ro_3_si_tail,
                            ),
                        )
                    )
                    if use_si_wu and rl_cfg.unify_trunc_head:
                        ro_3opp_boot_fn = self._get_rollout_step_league_3opp_flat_u32_fn(
                            part4_slices, with_si=False
                        )
                        lowered_jobs.append(
                            (
                                "rollout_league_3opp_flat_u32_boot",
                                ro_3opp_boot_fn.lower(
                                    a_inf_sds,
                                    a_inf_sds,
                                    a_inf_sds,
                                    a_inf_sds,
                                    _sds((_flat4_total_words(part4_slices),), jnp.uint32),
                                    rk_raw_sds,
                                    s_f32,
                                ),
                            )
                        )
            if self._b_strag > 0:
                strag_slices = _call_slices_fn(fps_fn, self._b_strag, 0, wire_version=wire_v)
                ro_strag_fn = self._get_rollout_step_strag_scatter_u32_fn(
                    self._b_strag, strag_slices
                )
                lowered_jobs.append(
                    (
                        "rollout_league_strag_u32",
                        ro_strag_fn.lower(
                            a_inf_sds,
                            _sds((_flat_total_words(strag_slices),), jnp.uint32),
                            _sds((self._flat_league_total_rows,), jnp.int32),
                            _sds((self._flat_league_total_rows, 32), jnp.float32),
                            s_i32,
                            s_i32,
                            rk_raw_sds,
                            s_f32,
                        ),
                    )
                )
        elif use_host_partition and Bc >= 64:
            if use_si_wu and self._rollout_step_league_part_compact_si is not None:
                lowered_jobs.append(
                    (
                        "rollout_league_part",
                        self._rollout_step_league_part_compact_si.lower(
                            a_ro_sds,
                            a_ro_sds,
                            part_pkt_sds,
                            rk_sds,
                            si_st_sds,
                            _sds((self._b_hero,), jnp.int32),
                            bc_bool_sds,
                            bc_bool_sds,
                        ),
                    )
                )
                if rl_cfg.unify_trunc_head:
                    lowered_jobs.append(
                        (
                            "rollout_league_part_boot",
                            self._rollout_step_league_part_compact.lower(
                                a_ro_sds, a_ro_sds, part_pkt_sds, rk_sds
                            ),
                        )
                    )
            else:
                lowered_jobs.append(
                    (
                        "rollout_league_part",
                        self._rollout_step_league_part_compact.lower(
                            a_ro_sds, a_ro_sds, part_pkt_sds, rk_sds
                        ),
                    )
                )
        # Always pre-compile full league fallback + merge/pad helpers so multi-slot overflow never stalls mid-run
        ovf_rk_sds = rk_raw_sds if flat_rollout_on else rk_sds
        lowered_jobs.append(
            (
                "rollout_league_full",
                self._rollout_step_league_full_w8.lower(
                    a_ro_sds, a_ro_sds, raw_pkt_sds, ovf_rk_sds, bc_bool_sds
                ),
            )
        )
        if use_si_wu and self._rollout_step_league_full_w8_si is not None:
            lowered_jobs.append(
                (
                    "rollout_league_full_si",
                    self._rollout_step_league_full_w8_si.lower(
                        a_ro_sds,
                        a_ro_sds,
                        raw_pkt_sds,
                        ovf_rk_sds,
                        bc_bool_sds,
                        bc_bool_sds,
                        si_st_sds,
                        bc_bool_sds,
                        bc_bool_sds,
                    ),
                )
            )
        lowered_jobs.append(
            (
                "ovf_merge_slot",
                self._ovf_merge_slot.lower(
                    bc_bool_sds,
                    _sds((Bc,), jnp.int32),
                    _sds((Bc, 32), jnp.float32),
                    _sds((Bc,), jnp.int32),
                    _sds((Bc, 32), jnp.float32),
                ),
            )
        )
        if flat_rollout_on and (self._flat_league_total_rows > Bc):
            lowered_jobs.append(
                (
                    "ovf_pad_lp",
                    self._ovf_pad_lp.lower(_sds((Bc, 32), jnp.float32)),
                )
            )
    elif flat_rollout_selfplay_on:
        assert raw1_slices_wu is not None
        n_bf16_r1_wu = s_tail_r1_wu * 2
        n_tail_r1_wu = _flat_total_words(raw1_slices_wu) - s_tail_r1_wu
        ro_sp_raw1_fn = self._get_rollout_step_selfplay_raw1_fn(raw1_slices_wu, with_si=use_si_wu)
        ro_sp_si_tail = (si_st_sds, bc_bool_sds, bc_bool_sds) if use_si_wu else ()
        lowered_jobs.append(
            (
                "rollout_selfplay_raw1",
                ro_sp_raw1_fn.lower(
                    a_inf_sds,
                    _sds((n_bf16_r1_wu,), jnp.bfloat16),
                    _sds((n_tail_r1_wu,), jnp.uint32),
                    rk_raw_sds,
                    s_f32,
                    *ro_sp_si_tail,
                ),
            )
        )
        if use_si_wu and rl_cfg.unify_trunc_head:
            ro_sp_raw1_boot_fn = self._get_rollout_step_selfplay_raw1_fn(
                raw1_slices_wu, with_si=False
            )
            lowered_jobs.append(
                (
                    "rollout_selfplay_raw1_boot",
                    ro_sp_raw1_boot_fn.lower(
                        a_inf_sds,
                        _sds((n_bf16_r1_wu,), jnp.bfloat16),
                        _sds((n_tail_r1_wu,), jnp.uint32),
                        rk_raw_sds,
                        s_f32,
                    ),
                )
            )
    else:
        if use_si_wu and self._rollout_step_w8_si is not None:
            lowered_jobs.append(
                (
                    "rollout_selfplay",
                    self._rollout_step_w8_si.lower(
                        a_ro_sds, raw_pkt_sds, rk_sds, si_st_sds, bc_bool_sds, bc_bool_sds
                    ),
                )
            )
            if rl_cfg.unify_trunc_head:
                lowered_jobs.append(
                    (
                        "rollout_selfplay_boot",
                        self._rollout_step_w8.lower(a_ro_sds, raw_pkt_sds, rk_sds),
                    )
                )
        else:
            lowered_jobs.append(
                (
                    "rollout_selfplay",
                    self._rollout_step_w8.lower(a_ro_sds, raw_pkt_sds, rk_sds),
                )
            )
