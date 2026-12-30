from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from ...rl_loss import SingleIntervActorBatch
from ...single_interv import TableExplorationState
from ..constants_sampling import SingleIntervRawAll, SingleIntervStepRec
from .state import WarmupEnv


def _lower_base_and_si(
    self: Any,
    env: WarmupEnv,
    lowered_jobs: list[tuple[str, Any]],
) -> None:
    B_micro = env.B_micro
    Bc = env.Bc
    C = env.C
    K = env.K
    T = env.T
    _sds = env._sds
    flat_raw_k_on = env.flat_raw_k_on
    flat_rollout_selfplay_on = env.flat_rollout_selfplay_on
    n_grp_total = env.n_grp_total
    n_steps = env.n_steps
    s_i32 = env.s_i32

    lowered_jobs.append(
        ("scale_ds4_pts", self._scale_ds4_pts.lower(_sds((n_steps, Bc, 4), jnp.float32)))
    )
    can_pipe_wu = bool(
        self._enable_pipelined_sweep
        and self._pure_v_sweep
        and (not self._use_q_beh)
        and (T % K == 0)
    )
    can_skip_priv_wu = bool(
        self._can_skip_crit_slab_pure_tv
        and (not self._use_reading_target)
        and can_pipe_wu
        and (flat_raw_k_on or flat_rollout_selfplay_on)
    )
    use_si_wu = self._use_single_interv
    si_st_sds: TableExplorationState | None = None
    si_raw_sds: SingleIntervRawAll | None = None
    si_batch_sds: SingleIntervActorBatch | None = None
    bc_bool_sds = _sds((Bc,), jnp.bool_)
    if use_si_wu:
        si_st_sds = TableExplorationState(
            a_cum=_sds((Bc,), jnp.float32),
            log_b_cum=_sds((Bc,), jnp.float32),
            a_start=_sds((Bc,), jnp.float32),
            log_b_seg=_sds((Bc,), jnp.float32),
            cat_k=_sds((Bc, 4), jnp.int32),
            intervened=bc_bool_sds,
            seg_spent_at_start=bc_bool_sds,
        )
        si_step_sds = SingleIntervStepRec(
            log_d_after=_sds((Bc,), jnp.float32),
            log_alpha_seg_l=_sds((Bc,), jnp.float32),
            w_prefix_before=_sds((Bc,), jnp.float32),
            gate_g01_u8=_sds((Bc, 32), jnp.uint8),
            cat_id_i8=_sds((Bc,), jnp.int8),
            elig_mask=bc_bool_sds,
            trigger_now=bc_bool_sds,
        )
        si_cohort_buf_sds = SingleIntervStepRec(
            log_d_after=_sds((T, Bc), jnp.float32),
            log_alpha_seg_l=_sds((T, Bc), jnp.float32),
            w_prefix_before=_sds((T, Bc), jnp.float32),
            gate_g01_u8=_sds((T, Bc, 32), jnp.uint8),
            cat_id_i8=_sds((T, Bc), jnp.int8),
            elig_mask=_sds((T, Bc), jnp.bool_),
            trigger_now=_sds((T, Bc), jnp.bool_),
        )
        si_raw_sds = SingleIntervRawAll(
            log_d_after=_sds((n_steps, Bc), jnp.float32),
            log_alpha_seg_l=_sds((n_steps, Bc), jnp.float32),
            w_prefix_before=_sds((n_steps, Bc), jnp.float32),
            gate_g01_u8=_sds((n_steps, Bc, 32), jnp.uint8),
            cat_id_i8=_sds((n_steps, Bc), jnp.int8),
            elig_mask=_sds((n_steps, Bc), jnp.bool_),
            trigger_now=_sds((n_steps, Bc), jnp.bool_),
            seg_spent_init=_sds((C, Bc), jnp.bool_),
        )
        si_batch_sds = SingleIntervActorBatch(
            w_traj=_sds((n_grp_total, B_micro), jnp.float32),
            w_prefix=_sds((n_grp_total, B_micro), jnp.float32),
            psi_rb=_sds((n_grp_total, B_micro), jnp.float32),
            gate_g01_u8=_sds((n_grp_total, B_micro, 32), jnp.uint8),
            ret_term=_sds((n_grp_total, B_micro), jnp.float32),
            v_state=_sds((n_grp_total, B_micro), jnp.float32),
            cat_id_i8=_sds((n_grp_total, B_micro), jnp.int8),
        )
        K_stage_si_wu = (
            self._resolve_pipe_k(can_pipeline=can_pipe_wu, pipe_mode="flat_split_bf16")
            if flat_raw_k_on
            else K
        )
        K_si_wu = self._resolve_si_chunk_k(K_stage_si_wu)
        lowered_jobs.append(("si_begin_segment", self._si_begin_segment_fn.lower(si_st_sds)))
        lowered_jobs.append(
            ("si_reset_tables", self._si_reset_tables_fn.lower(si_st_sds, bc_bool_sds))
        )
        lowered_jobs.append(
            (
                "si_update_chunk",
                self._get_si_update_chunk_fn(K_si_wu).lower(
                    si_cohort_buf_sds,
                    tuple(si_step_sds for _ in range(K_si_wu)),
                    s_i32,
                ),
            )
        )
        lowered_jobs.append(
            (
                "si_concat_cohorts",
                self._si_concat_cohorts_fn.lower(
                    tuple(si_cohort_buf_sds for _ in range(C)),
                    tuple(bc_bool_sds for _ in range(C)),
                ),
            )
        )
    si_kw_sweep: dict[str, Any] = {"si_raw": si_raw_sds} if use_si_wu else {}
    si_kw_actor: dict[str, Any] = {"si_batch_all": si_batch_sds} if use_si_wu else {}

    env.bc_bool_sds = bc_bool_sds
    env.can_pipe_wu = can_pipe_wu
    env.can_skip_priv_wu = can_skip_priv_wu
    env.si_kw_actor = si_kw_actor
    env.si_kw_sweep = si_kw_sweep
    env.si_st_sds = si_st_sds
    env.use_si_wu = use_si_wu
