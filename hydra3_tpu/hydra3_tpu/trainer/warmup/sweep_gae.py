from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from ...config import CAND_FEAT_COLS_V73, PRIV_EXTRA_COLS, PUBLIC_WIRE_WIDTH, TOK_EXT_COLS_V73
from ...kernels.stem_pack_3g_packed_vmem import TOK_META_ROWS as _TOK_META_ROWS
from ...kernels.stem_pack_3g_packed_vmem import TOK_TILE_U32_COLS as _TOK_TILE_U32_COLS
from ...tpu_buffers import get_slab_update_slot_jit
from ..misc_helpers import _needs_actor_ema_sweep
from ..packets import PackedRolloutGroup
from .state import WarmupEnv


def _lower_sweep(
    self: Any,
    env: WarmupEnv,
    lowered_jobs: list[tuple[str, Any]],
) -> None:
    B_micro = env.B_micro
    Bc = env.Bc
    K = env.K
    _sds = env._sds
    a_ro_sds = env.a_ro_sds
    boot_pkts_sds = env.boot_pkts_sds
    can_pipe_wu = env.can_pipe_wu
    can_skip_priv_wu = env.can_skip_priv_wu
    ch_all_sds = env.ch_all_sds
    crit_slab_sds = env.crit_slab_sds
    flat_rollout_on = env.flat_rollout_on
    flat_rollout_selfplay_on = env.flat_rollout_selfplay_on
    gen_crit_slab_sds = env.gen_crit_slab_sds
    has_cand_feat = env.has_cand_feat
    has_tok_ext = env.has_tok_ext
    hero_all_sds = env.hero_all_sds
    max_ev = env.max_ev
    n_grp_total = env.n_grp_total
    n_steps = env.n_steps
    old_all_sds = env.old_all_sds
    outcomes_sds = env.outcomes_sds
    pkts_all_sds = env.pkts_all_sds
    pkts_all_sds_nopriv = env.pkts_all_sds_nopriv
    q_ro_sds = env.q_ro_sds
    rl_cfg = env.rl_cfg
    s_bool = env.s_bool
    s_i32 = env.s_i32
    si_kw_sweep = env.si_kw_sweep
    use_league = env.use_league
    wu_pipe_in_sds = env.wu_pipe_in_sds
    wu_pipe_k = env.wu_pipe_k
    wu_pipe_mode = env.wu_pipe_mode
    wu_pipe_slices = env.wu_pipe_slices

    if rl_cfg.unify_trunc_head and flat_rollout_on:
        lowered_jobs.append(
            (
                "gather_boot_lp",
                self._gather_boot_lp.lower(
                    _sds((self._flat_league_total_rows, 32), jnp.float32),
                    _sds((Bc,), jnp.int32),
                ),
            )
        )

    needs_ema_ever = _needs_actor_ema_sweep(rl_cfg, has_opd=self._has_opd)
    if needs_ema_ever:
        lowered_jobs.append(
            (
                "sweep_and_gae_full",
                self._sweep_and_gae_full.lower(
                    a_ro_sds,
                    q_ro_sds,
                    pkts_all_sds,
                    ch_all_sds,
                    old_all_sds,
                    hero_all_sds,
                    outcomes_sds,
                    boot_pkts_sds,
                    s_bool,
                    **si_kw_sweep,
                ),
            )
        )
        use_sp_ema_bucket = (not use_league) or (self._league_eff_opp_frac < 0.15)
        if use_sp_ema_bucket and self._sweep_and_gae_ema_compact_sp is not None:
            lowered_jobs.append(
                (
                    "sweep_and_gae_ema_compact_sp",
                    self._sweep_and_gae_ema_compact_sp.lower(
                        a_ro_sds,
                        q_ro_sds,
                        pkts_all_sds,
                        ch_all_sds,
                        old_all_sds,
                        hero_all_sds,
                        outcomes_sds,
                        boot_pkts_sds,
                        _sds((self._ema_compact_groups_sp, B_micro), jnp.int32),
                        _sds((n_grp_total, B_micro), jnp.int32),
                        **si_kw_sweep,
                    ),
                )
            )
        elif (not use_sp_ema_bucket) and self._sweep_and_gae_ema_compact is not None:
            lowered_jobs.append(
                (
                    "sweep_and_gae_ema_compact",
                    self._sweep_and_gae_ema_compact.lower(
                        a_ro_sds,
                        q_ro_sds,
                        pkts_all_sds,
                        ch_all_sds,
                        old_all_sds,
                        hero_all_sds,
                        outcomes_sds,
                        boot_pkts_sds,
                        _sds((self._ema_compact_groups, B_micro), jnp.int32),
                        _sds((n_grp_total, B_micro), jnp.int32),
                        **si_kw_sweep,
                    ),
                )
            )
    if (rl_cfg.critic_warmup_gens > 0) or (not needs_ema_ever):
        lowered_jobs.append(
            (
                "sweep_and_gae_no_ema",
                self._sweep_and_gae_no_ema.lower(
                    a_ro_sds,
                    q_ro_sds,
                    pkts_all_sds,
                    ch_all_sds,
                    old_all_sds,
                    hero_all_sds,
                    outcomes_sds,
                    boot_pkts_sds,
                    s_bool,
                    **si_kw_sweep,
                ),
            )
        )
    if can_pipe_wu and bool(wu_pipe_mode):
        B_pipe_wu = wu_pipe_k * Bc
        n_pipe_wu = n_steps // wu_pipe_k
        pipe_prof_sds = _sds((B_pipe_wu, 4), jnp.int32) if self._use_multi_utility else None
        pipe_hero_sds = _sds((B_pipe_wu,), jnp.bool_)
        pipe_v_sds = tuple(_sds((B_pipe_wu,), jnp.float32) for _ in range(n_pipe_wu))
        pipe_ema_sds = tuple(_sds((B_pipe_wu, 32), jnp.float32) for _ in range(n_pipe_wu))
        pipe_pv_rk4_sds = (
            tuple(_sds((B_pipe_wu, 4, 4), jnp.bfloat16) for _ in range(n_pipe_wu))
            if self._use_actor_vh_priv
            else None
        )
        pipe_pv_hlg_sds = (
            tuple(_sds((B_pipe_wu, 21), jnp.bfloat16) for _ in range(n_pipe_wu))
            if self._use_actor_vh_priv
            else None
        )
        use_pkt_pipe_wu = bool(
            flat_rollout_selfplay_on and wu_pipe_mode == "raw1_selfplay" and wu_pipe_k == K
        )
        pkt_grp_nopriv_sds: PackedRolloutGroup | None = None
        if use_pkt_pipe_wu:
            pkt_grp_nopriv_sds = PackedRolloutGroup(
                tok_pub_bf16=(
                    None
                    if self._packed_tok_pub
                    else _sds((B_micro, 39, PUBLIC_WIRE_WIDTH), jnp.bfloat16)
                ),
                priv_extra_bf16=None,
                events_u32=_sds((B_micro, max_ev), jnp.uint32),
                event_lens=_sds((B_micro,), jnp.int32),
                desc_bk=_sds((B_micro, 32, 16), jnp.int8),
                legal_counts=_sds((B_micro,), jnp.int32),
                b1_cd1_u8=_sds((1, 1, 1), jnp.uint8),
                b2_wait_u32=_sds((1, 1, 1), jnp.uint32),
                b2_danger_u32=_sds((1, 1, 1), jnp.uint32),
                actor_seat=_sds((B_micro,), jnp.int32),
                tok_ext_bf16=(
                    _sds((B_micro, 39, TOK_EXT_COLS_V73), jnp.bfloat16) if has_tok_ext else None
                ),
                cand_feat_bf16=(
                    _sds((B_micro, 32, CAND_FEAT_COLS_V73), jnp.bfloat16) if has_cand_feat else None
                ),
                tok_tile_u32=(
                    _sds((B_micro, _TOK_TILE_U32_COLS), jnp.uint32)
                    if self._packed_tok_pub
                    else None
                ),
                tok_meta_bf16=(
                    _sds((B_micro, _TOK_META_ROWS, 128), jnp.bfloat16)
                    if self._packed_tok_pub
                    else None
                ),
            )
            priv_grp_sds = _sds((B_micro, 39, PRIV_EXTRA_COLS), jnp.bfloat16)
            wu_pipe_q_pkt_fn = self._get_pipe_privq_group_fn("pkt_group", k_pipe=K)
            lowered_jobs.append(
                (
                    "pipe_privq_pkt",
                    wu_pipe_q_pkt_fn.lower(
                        q_ro_sds, pkt_grp_nopriv_sds, priv_grp_sds, pipe_prof_sds
                    ),
                )
            )
        else:
            wu_pipe_q_fn = self._get_pipe_privq_group_fn(
                wu_pipe_mode, slices=wu_pipe_slices, k_pipe=wu_pipe_k
            )
            lowered_jobs.append(
                (
                    "pipe_privq_group",
                    wu_pipe_q_fn.lower(q_ro_sds, *wu_pipe_in_sds, pipe_prof_sds),
                )
            )
        if needs_ema_ever:
            defer_ema_wu = self._should_defer_actor_ema_compact(
                use_league=use_league, need_actor_ema=True
            )
            if defer_ema_wu:
                ema_g_wu = self._ema_compact_groups
                ema_gather_sds = _sds((ema_g_wu, B_micro), jnp.int32)
                ema_inv_sds = _sds((n_grp_total, B_micro), jnp.int32)
                lowered_jobs.append(
                    (
                        "sweep_post_gae_pipe_ema_compact",
                        self._get_sweep_post_gae_pipelined_fn(
                            True, False, post_actor_ema_groups=ema_g_wu
                        ).lower(
                            a_ro_sds,
                            q_ro_sds,
                            pkts_all_sds,
                            ch_all_sds,
                            hero_all_sds,
                            outcomes_sds,
                            boot_pkts_sds,
                            pipe_v_sds,
                            ema_gather_sds,
                            ema_inv_sds,
                            pipe_pv_rk4_sds,
                            pipe_pv_hlg_sds,
                            **si_kw_sweep,
                        ),
                    )
                )
                if self._can_skip_crit_slab_pure_tv:
                    lowered_jobs.append(
                        (
                            "sweep_post_gae_pipe_ema_compact_noslab",
                            self._get_sweep_post_gae_pipelined_fn(
                                True, True, post_actor_ema_groups=ema_g_wu
                            ).lower(
                                a_ro_sds,
                                q_ro_sds,
                                pkts_all_sds_nopriv if can_skip_priv_wu else pkts_all_sds,
                                ch_all_sds,
                                hero_all_sds,
                                outcomes_sds,
                                boot_pkts_sds,
                                pipe_v_sds,
                                ema_gather_sds,
                                ema_inv_sds,
                                pipe_pv_rk4_sds,
                                pipe_pv_hlg_sds,
                                **si_kw_sweep,
                            ),
                        )
                    )
            else:
                if use_pkt_pipe_wu:
                    assert pkt_grp_nopriv_sds is not None
                    wu_pipe_a_pkt_fn = self._get_pipe_actor_ema_group_fn("pkt_group", k_pipe=K)
                    lowered_jobs.append(
                        (
                            "pipe_actor_ema_pkt",
                            wu_pipe_a_pkt_fn.lower(a_ro_sds, pkt_grp_nopriv_sds, pipe_hero_sds),
                        )
                    )
                else:
                    wu_pipe_a_fn = self._get_pipe_actor_ema_group_fn(
                        wu_pipe_mode, slices=wu_pipe_slices, k_pipe=wu_pipe_k
                    )
                    lowered_jobs.append(
                        (
                            "pipe_actor_ema_group",
                            wu_pipe_a_fn.lower(a_ro_sds, *wu_pipe_in_sds, pipe_hero_sds),
                        )
                    )
                lowered_jobs.append(
                    (
                        "sweep_post_gae_pipe_ema",
                        self._get_sweep_post_gae_pipelined_fn(True, False).lower(
                            q_ro_sds,
                            pkts_all_sds,
                            ch_all_sds,
                            hero_all_sds,
                            outcomes_sds,
                            boot_pkts_sds,
                            pipe_v_sds,
                            pipe_ema_sds,
                            pipe_pv_rk4_sds,
                            pipe_pv_hlg_sds,
                            **si_kw_sweep,
                        ),
                    )
                )
                if self._can_skip_crit_slab_pure_tv:
                    lowered_jobs.append(
                        (
                            "sweep_post_gae_pipe_ema_noslab",
                            self._get_sweep_post_gae_pipelined_fn(True, True).lower(
                                q_ro_sds,
                                pkts_all_sds_nopriv if can_skip_priv_wu else pkts_all_sds,
                                ch_all_sds,
                                hero_all_sds,
                                outcomes_sds,
                                boot_pkts_sds,
                                pipe_v_sds,
                                pipe_ema_sds,
                                pipe_pv_rk4_sds,
                                pipe_pv_hlg_sds,
                                **si_kw_sweep,
                            ),
                        )
                    )
        if (rl_cfg.critic_warmup_gens > 0) or (not needs_ema_ever):
            lowered_jobs.append(
                (
                    "sweep_post_gae_pipe_no_ema",
                    self._get_sweep_post_gae_pipelined_fn(False, False).lower(
                        q_ro_sds,
                        pkts_all_sds,
                        ch_all_sds,
                        hero_all_sds,
                        outcomes_sds,
                        boot_pkts_sds,
                        pipe_v_sds,
                        None,
                        pipe_pv_rk4_sds,
                        pipe_pv_hlg_sds,
                        **si_kw_sweep,
                    ),
                )
            )
            if self._can_skip_crit_slab_pure_tv:
                lowered_jobs.append(
                    (
                        "sweep_post_gae_pipe_no_ema_noslab",
                        self._get_sweep_post_gae_pipelined_fn(False, True).lower(
                            q_ro_sds,
                            pkts_all_sds_nopriv if can_skip_priv_wu else pkts_all_sds,
                            ch_all_sds,
                            hero_all_sds,
                            outcomes_sds,
                            boot_pkts_sds,
                            pipe_v_sds,
                            None,
                            pipe_pv_rk4_sds,
                            pipe_pv_hlg_sds,
                            **si_kw_sweep,
                        ),
                    )
                )
    if rl_cfg.critic_replay_gens > 0:
        lowered_jobs.append(
            (
                "replay_slab_update",
                get_slab_update_slot_jit(
                    self.device,
                    has_v73_ext=has_tok_ext,
                    has_u4_act=self._use_multi_utility,
                    packed_tok_pub=self._packed_tok_pub,
                ).lower(crit_slab_sds, gen_crit_slab_sds, s_i32),
            )
        )
