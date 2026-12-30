from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from ...model import ParamsDict
from ..constants_sampling import SingleIntervRawAll
from ..packets import BootRawPacket, PackedRolloutGroup, StepOutcome


def build_sweep_pipelined(
    *,
    B_micro: Any,
    _run_ema_compact_scan: Any,
    _run_ema_full_scan: Any,
    _sweep_post_gae: Any,
    eff_sweep_out_s: Any,
    n_grp_total: Any,
    pipelined_inputs: Any,
    post_actor_ema_groups: Any,
    run_actor_ema: Any,
    use_actor_vh_priv: Any,
) -> Any:
    if pipelined_inputs:

        def _finish_pipelined_post_gae(
            privq_ema: ParamsDict,
            pkts_all: PackedRolloutGroup,
            ch_local_all: jax.Array,
            hero_all: jax.Array,
            outcomes_tb: StepOutcome,
            boot_pkts: tuple[BootRawPacket, ...],
            pipe_v_state_groups: tuple[jax.Array, ...],
            ema_all: jax.Array,
            pipe_pv_rk4_groups: tuple[jax.Array, ...] | None,
            pipe_pv_hlg_groups: tuple[jax.Array, ...] | None,
            si_raw: SingleIntervRawAll | None,
        ):
            v_state_g = jnp.stack(pipe_v_state_groups, axis=0).reshape(n_grp_total, B_micro)
            priv_v_rk4_probs_g = (
                jnp.stack(pipe_pv_rk4_groups, axis=0).reshape(n_grp_total, B_micro, 4, 4)
                if (use_actor_vh_priv and pipe_pv_rk4_groups is not None)
                else None
            )
            priv_v_hlg_probs_g = (
                jnp.stack(pipe_pv_hlg_groups, axis=0).reshape(n_grp_total, B_micro, 21)
                if (use_actor_vh_priv and pipe_pv_hlg_groups is not None)
                else None
            )
            cl_safe = jnp.clip(ch_local_all.astype(jnp.int32), 0, 31)
            chosen_desc_all = jnp.take_along_axis(
                pkts_all.desc_bk, cl_safe[:, :, None, None], axis=2
            )[:, :, 0, :]
            chosen_cf_all = (
                jnp.take_along_axis(pkts_all.cand_feat_bf16, cl_safe[:, :, None, None], axis=2)[
                    :, :, 0, :
                ]
                if pkts_all.cand_feat_bf16 is not None
                else None
            )
            q_all = jnp.zeros((n_grp_total, B_micro, 32), dtype=jnp.float32)
            v_exp_g = jnp.zeros((n_grp_total, B_micro), dtype=jnp.float32)
            q_ch_g = jnp.zeros((n_grp_total, B_micro), dtype=jnp.float32)
            return _sweep_post_gae(
                privq_ema,
                pkts_all,
                hero_all,
                outcomes_tb,
                boot_pkts,
                ema_all,
                q_all,
                v_exp_g,
                q_ch_g,
                chosen_desc_all,
                None,
                v_state_g,
                None,
                chosen_cf_all=chosen_cf_all,
                priv_v_rk4_probs_g=priv_v_rk4_probs_g,
                priv_v_hlg_probs_g=priv_v_hlg_probs_g,
                si_raw=si_raw,
            )

        if run_actor_ema and (post_actor_ema_groups > 0):
            post_g_eff = int(post_actor_ema_groups)

            @jax.jit(out_shardings=eff_sweep_out_s)
            def _sweep_post_gae_pipelined_ema_compact_impl(
                actor_ema: ParamsDict,
                privq_ema: ParamsDict,
                pkts_all: PackedRolloutGroup,  # [n_grp_total, B_micro, ...]
                ch_local_all: jax.Array,  # [n_grp_total, B_micro] i32
                hero_all: jax.Array,  # [n_grp_total, B_micro] bool
                outcomes_tb: StepOutcome,  # [n_steps, Bc, ...]
                boot_pkts: tuple[BootRawPacket, ...],
                pipe_v_state_groups: tuple[jax.Array, ...],  # n_pipe_total * [B_pipe] f32
                ema_gather_idx: jax.Array,  # [post_actor_ema_groups, B_micro] i32
                ema_inv_idx: jax.Array,  # [n_grp_total, B_micro] i32 (K_cap = zero row)
                pipe_pv_rk4_groups: tuple[jax.Array, ...] | None = None,
                pipe_pv_hlg_groups: tuple[jax.Array, ...] | None = None,
                si_raw: SingleIntervRawAll | None = None,
            ):
                ema_all = _run_ema_compact_scan(
                    actor_ema, pkts_all, ema_gather_idx, ema_inv_idx, post_g_eff
                )
                return _finish_pipelined_post_gae(
                    privq_ema,
                    pkts_all,
                    ch_local_all,
                    hero_all,
                    outcomes_tb,
                    boot_pkts,
                    pipe_v_state_groups,
                    ema_all,
                    pipe_pv_rk4_groups,
                    pipe_pv_hlg_groups,
                    si_raw,
                )

            return _sweep_post_gae_pipelined_ema_compact_impl

        if run_actor_ema and (post_actor_ema_groups < 0):

            @jax.jit(out_shardings=eff_sweep_out_s)
            def _sweep_post_gae_pipelined_ema_full_impl(
                actor_ema: ParamsDict,
                privq_ema: ParamsDict,
                pkts_all: PackedRolloutGroup,  # [n_grp_total, B_micro, ...]
                ch_local_all: jax.Array,  # [n_grp_total, B_micro] i32
                hero_all: jax.Array,  # [n_grp_total, B_micro] bool
                outcomes_tb: StepOutcome,  # [n_steps, Bc, ...]
                boot_pkts: tuple[BootRawPacket, ...],
                pipe_v_state_groups: tuple[jax.Array, ...],  # n_pipe_total * [B_pipe] f32
                pipe_pv_rk4_groups: tuple[jax.Array, ...] | None = None,
                pipe_pv_hlg_groups: tuple[jax.Array, ...] | None = None,
                si_raw: SingleIntervRawAll | None = None,
            ):
                ema_all = _run_ema_full_scan(actor_ema, pkts_all, hero_all)
                return _finish_pipelined_post_gae(
                    privq_ema,
                    pkts_all,
                    ch_local_all,
                    hero_all,
                    outcomes_tb,
                    boot_pkts,
                    pipe_v_state_groups,
                    ema_all,
                    pipe_pv_rk4_groups,
                    pipe_pv_hlg_groups,
                    si_raw,
                )

            return _sweep_post_gae_pipelined_ema_full_impl

        @jax.jit(out_shardings=eff_sweep_out_s)
        def _sweep_post_gae_pipelined_impl(
            privq_ema: ParamsDict,
            pkts_all: PackedRolloutGroup,  # [n_grp_total, B_micro, ...]
            ch_local_all: jax.Array,  # [n_grp_total, B_micro] i32
            hero_all: jax.Array,  # [n_grp_total, B_micro] bool
            outcomes_tb: StepOutcome,  # [n_steps, Bc, ...]
            boot_pkts: tuple[BootRawPacket, ...],
            pipe_v_state_groups: tuple[jax.Array, ...],  # n_pipe_total * [B_pipe] f32
            pipe_ema_groups: tuple[jax.Array, ...] | None = None,
            pipe_pv_rk4_groups: tuple[jax.Array, ...] | None = None,
            pipe_pv_hlg_groups: tuple[jax.Array, ...] | None = None,
            si_raw: SingleIntervRawAll | None = None,
        ):
            if run_actor_ema:
                assert pipe_ema_groups is not None
                ema_all = jnp.stack(pipe_ema_groups, axis=0).reshape(n_grp_total, B_micro, 32)
            else:
                ema_all = jnp.zeros((n_grp_total, B_micro, 32), dtype=jnp.float32)
            return _finish_pipelined_post_gae(
                privq_ema,
                pkts_all,
                ch_local_all,
                hero_all,
                outcomes_tb,
                boot_pkts,
                pipe_v_state_groups,
                ema_all,
                pipe_pv_rk4_groups,
                pipe_pv_hlg_groups,
                si_raw,
            )

        return _sweep_post_gae_pipelined_impl
