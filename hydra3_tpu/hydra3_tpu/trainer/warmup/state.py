"""Typed state container shared across warmup compile stages."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import jax

from ...config.rl_cfg import V72RlConfig
from ...model import ParamsDict
from ...single_interv import TableExplorationState
from ...tpu_buffers import CriticReplayGroup
from ..infer_params import BootValInferParams
from ..packets import (
    BootRawPacket,
    PackedRolloutGroup,
    PartitionedLeagueStep,
    RolloutRawStep,
    StepOutcome,
)
from ..raw_views import RolloutInferParams


@dataclass(slots=True)
class WarmupEnv:
    """Shape/dtype specs and callables threaded through the warmup compile pipeline."""

    # Populated by `_build_warmup_setup`.
    B_micro: int
    Bc: int
    C: int
    K: int
    T: int
    _sds: Callable[..., jax.ShapeDtypeStruct]
    _tree_sds: Callable[[Any], Any]
    a_inf_sds: Any
    a_opt_sds: Any
    a_p_sds: Any
    a_ro_sds: Any
    actor_inf: RolloutInferParams
    actor_ro: ParamsDict
    b1_all_sh: tuple[int, ...]
    b1_grp_sh: tuple[int, ...]
    b1_step_sh: tuple[int, ...]
    b2_all_sh: tuple[int, ...]
    b2_grp_sh: tuple[int, ...]
    b2_step_sh: tuple[int, ...]
    can_split_r1_wu: bool
    desc_i8_fmt: Any
    flat_raw_k_on: bool
    flat_rollout_on: bool
    flat_rollout_selfplay_on: bool
    fp4_fn: Callable[..., Any] | None
    fps_fn: Callable[..., Any] | None
    frk_fn: Callable[..., Any] | None
    has_cand_feat: bool
    has_tok_ext: bool
    max_ev: int
    n_crit_grp_mb: int
    n_crit_grp_total: int
    n_grp_total: int
    n_steps: int
    privq_boot_inf: BootValInferParams
    privq_inf: RolloutInferParams
    privq_ro: ParamsDict
    q_boot_sds: Any
    q_inf_sds: Any
    q_opt_sds: Any
    q_p_sds: Any
    q_ro_sds: Any
    raw1_slices_wu: dict[str, Any] | None
    rk_raw_sds: Any
    rk_sds: Any
    rl_cfg: V72RlConfig
    s_bool: jax.ShapeDtypeStruct
    s_f32: jax.ShapeDtypeStruct
    s_i32: jax.ShapeDtypeStruct
    s_tail_r1_wu: int
    sh: jax.sharding.SingleDeviceSharding
    skip_bt_wu: bool
    tok_row4_fmt: Any
    u32_3d_fmt: Any
    use_league: bool
    use_staged_groups: bool
    wire_v: int

    # Populated by `_build_warmup_specs`.
    part_pkt_sds: PartitionedLeagueStep = field(init=False)
    raw_pkt_sds: RolloutRawStep = field(init=False)
    pkts_all_sds: PackedRolloutGroup = field(init=False)
    pkts_all_sds_nopriv: PackedRolloutGroup = field(init=False)
    ch_all_sds: jax.ShapeDtypeStruct = field(init=False)
    old_all_sds: jax.ShapeDtypeStruct = field(init=False)
    hero_all_sds: jax.ShapeDtypeStruct = field(init=False)
    outcomes_sds: StepOutcome = field(init=False)
    boot_pkts_sds: tuple[BootRawPacket, ...] = field(init=False)
    crit_slab_sds: CriticReplayGroup = field(init=False)
    tv_ring_sds: tuple[jax.ShapeDtypeStruct, ...] | None = field(init=False)
    raw_grp_sds: RolloutRawStep = field(init=False)
    flat_groups_sds: tuple[RolloutRawStep, ...] = field(init=False)
    flat_raw_sds: tuple[RolloutRawStep, ...] = field(init=False)
    flat_ch_sds: tuple[jax.ShapeDtypeStruct, ...] = field(init=False)
    flat_old_sds: tuple[jax.ShapeDtypeStruct, ...] = field(init=False)
    flat_hero_sds: tuple[jax.ShapeDtypeStruct, ...] = field(init=False)
    flat_both_lp_sds: tuple[jax.ShapeDtypeStruct, ...] = field(init=False)
    comb_slot_all_sds: jax.ShapeDtypeStruct = field(init=False)
    gen_crit_slab_sds: CriticReplayGroup = field(init=False)

    # Populated by `_lower_base_and_si`.
    bc_bool_sds: jax.ShapeDtypeStruct = field(init=False)
    can_pipe_wu: bool = field(init=False)
    can_skip_priv_wu: bool = field(init=False)
    si_kw_actor: dict[str, Any] = field(init=False)
    si_kw_sweep: dict[str, Any] = field(init=False)
    si_st_sds: TableExplorationState | None = field(init=False)
    use_si_wu: bool = field(init=False)

    # Populated by `_lower_pack`.
    wu_pipe_mode: str = field(init=False)
    wu_pipe_slices: dict[str, Any] | None = field(init=False)
    wu_pipe_in_sds: tuple[Any, ...] = field(init=False)
    wu_pipe_k: int = field(init=False)
