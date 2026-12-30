from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from ...eval_tpu import _get_flat_part_slices_fn
from ...model import ParamsDict
from ..packets import TrainState
from ..raw_unpack_k_views import _flat_raw_k_split_bounds, _get_flat_raw_k_slices_fn
from ..raw_unpack_part import _get_flat_part4_slices_fn
from ..raw_unpack_split import _make_lean_raw1_slices
from ..raw_views import _call_raw_k_slices_fn
from .state import WarmupEnv


def _build_warmup_setup(
    self: Any,
    state: TrainState,
    *,
    league_opp: ParamsDict | None,
    use_host_partition: bool,
    use_flat_rollout: bool | None,
    use_flat_raw_k: bool | None,
    flat_part_slices_fn: Any,
    flat_part4_slices_fn: Any,
    flat_raw_k_slices_fn: Any,
) -> WarmupEnv:
    rl_cfg = self.rl_cfg
    C = rl_cfg.num_cohorts
    T = rl_cfg.horizon
    Bc = rl_cfg.batch_per_cohort
    K = self.pack_steps
    B_micro = K * Bc
    n_steps = C * T
    n_grp_total = n_steps // K
    n_crit_grp_total = self._crit_n_grp_total
    n_crit_grp_mb = self._crit_n_grp_mb
    max_ev = self._max_events
    has_tok_ext = self._has_tok_ext
    has_cand_feat = self._has_cand_feat
    wire_v = self._wire_version
    sh = jax.sharding.SingleDeviceSharding(self.device)
    tok_row4_fmt = self._tok_row4_fmt
    u32_3d_fmt = self._u32_3d_fmt
    desc_i8_fmt = self._desc_i8_fmt

    def _sds(shape: tuple[int, ...], dtype: Any, *, fmt: Any = None) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct(
            shape, jnp.dtype(dtype), sharding=fmt if fmt is not None else sh
        )

    def _tree_sds(tree: Any) -> Any:
        return jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sh), tree)

    # Warm the tiny weight packers & populate caches so rare overflow ticks never lazily pack
    actor_ro = self._with_actor_ro(state.actor, cache_kind="actor")
    privq_ro = self._with_privq_ro(state.privq_ema)
    actor_inf = self._with_actor_infer(state.actor, cache_kind="actor")
    privq_inf = self._with_privq_infer(state.privq_ema)
    privq_boot_inf = self._with_privq_boot_infer(state.privq_ema)
    if (
        self._pack_actor_ro is not None
        and getattr(self._pack_actor_ro, "_cache_size", lambda: 1)() == 0
    ):
        jax.block_until_ready(
            self._pack_actor_ro(self._ensure_on_device(self._maybe_upgrade_v73_actor(state.actor)))
        )
    a_ro_sds = _tree_sds(actor_ro)
    q_ro_sds = _tree_sds(privq_ro)
    a_inf_sds = _tree_sds(actor_inf)
    q_inf_sds = _tree_sds(privq_inf)
    q_boot_sds = _tree_sds(privq_boot_inf)
    a_p_sds = _tree_sds(state.actor)
    a_opt_sds = _tree_sds(state.actor_opt)
    q_p_sds = _tree_sds(state.privq)
    q_opt_sds = _tree_sds(state.privq_opt)
    rk_sds = _tree_sds(state.rng_key)
    rk_raw_sds = (
        _tree_sds(jax.random.key_data(state.rng_key))
        if jnp.issubdtype(state.rng_key.dtype, jax.dtypes.prng_key)
        else rk_sds
    )

    s_f32 = _sds((), jnp.float32)
    s_i32 = _sds((), jnp.int32)
    s_bool = _sds((), jnp.bool_)

    use_league = (league_opp is not None) and (self._league_eff_opp_frac > 0.0)
    if self._packed_tok_pub and (use_league or (league_opp is not None)):
        raise ValueError(
            "warmup_compile with packed_tok_pub=True does not support league mode "
            "(league_opp must be None and frozen_league_frac must be 0.0)"
        )
    fps_fn = flat_part_slices_fn if flat_part_slices_fn is not None else _get_flat_part_slices_fn()
    fp4_fn = (
        flat_part4_slices_fn if flat_part4_slices_fn is not None else _get_flat_part4_slices_fn()
    )
    frk_fn = (
        flat_raw_k_slices_fn if flat_raw_k_slices_fn is not None else _get_flat_raw_k_slices_fn()
    )
    flat_rollout_on = bool(
        use_league
        and use_host_partition
        and (Bc >= 64)
        and (
            (fps_fn is not None)
            if use_flat_rollout is None
            else (use_flat_rollout and fps_fn is not None)
        )
    )
    flat_rollout_selfplay_on = bool(
        (not use_league)
        and use_host_partition
        and (Bc >= 64)
        and (
            (frk_fn is not None)
            if use_flat_rollout is None
            else (use_flat_rollout and frk_fn is not None)
        )
    )
    skip_bt_wu = self._skip_belief_targets
    raw1_slices_wu = (
        _call_raw_k_slices_fn(
            frk_fn, 1, Bc, wire_version=wire_v, packed_tok_pub=self._packed_tok_pub
        )
        if (flat_rollout_selfplay_on and frk_fn is not None)
        else None
    )
    if raw1_slices_wu is not None and skip_bt_wu:
        _, raw1_slices_wu, _, _, _, _ = _make_lean_raw1_slices(raw1_slices_wu, Bc)
    can_split_r1_wu, _, _, _, _, s_tail_r1_wu = (
        _flat_raw_k_split_bounds(raw1_slices_wu, Bc)
        if raw1_slices_wu is not None
        else (False, 0, 0, 0, 0, 0)
    )
    if not can_split_r1_wu:
        flat_rollout_selfplay_on = False
    use_staged_groups = use_league and use_host_partition and (Bc >= 64) and (T % K == 0)
    flat_raw_k_on = bool(
        use_staged_groups
        and (
            (frk_fn is not None)
            if use_flat_raw_k is None
            else (use_flat_raw_k and frk_fn is not None)
        )
    )

    b1_step_sh = (1, 1, 1) if skip_bt_wu else (Bc, 4, 37)
    b2_step_sh = (1, 1, 1) if skip_bt_wu else (Bc, 3, 2)
    b1_grp_sh = (1, 1, 1) if skip_bt_wu else (B_micro, 4, 37)
    b2_grp_sh = (1, 1, 1) if skip_bt_wu else (B_micro, 3, 2)
    b1_all_sh = (n_grp_total, 1, 1, 1) if skip_bt_wu else (n_grp_total, B_micro, 4, 37)
    b2_all_sh = (n_grp_total, 1, 1, 1) if skip_bt_wu else (n_grp_total, B_micro, 3, 2)

    return WarmupEnv(
        B_micro=B_micro,
        Bc=Bc,
        C=C,
        K=K,
        T=T,
        _sds=_sds,
        _tree_sds=_tree_sds,
        a_inf_sds=a_inf_sds,
        a_opt_sds=a_opt_sds,
        a_p_sds=a_p_sds,
        a_ro_sds=a_ro_sds,
        actor_inf=actor_inf,
        actor_ro=actor_ro,
        b1_all_sh=b1_all_sh,
        b1_grp_sh=b1_grp_sh,
        b1_step_sh=b1_step_sh,
        b2_all_sh=b2_all_sh,
        b2_grp_sh=b2_grp_sh,
        b2_step_sh=b2_step_sh,
        can_split_r1_wu=can_split_r1_wu,
        desc_i8_fmt=desc_i8_fmt,
        flat_raw_k_on=flat_raw_k_on,
        flat_rollout_on=flat_rollout_on,
        flat_rollout_selfplay_on=flat_rollout_selfplay_on,
        fp4_fn=fp4_fn,
        fps_fn=fps_fn,
        frk_fn=frk_fn,
        has_cand_feat=has_cand_feat,
        has_tok_ext=has_tok_ext,
        max_ev=max_ev,
        n_crit_grp_mb=n_crit_grp_mb,
        n_crit_grp_total=n_crit_grp_total,
        n_grp_total=n_grp_total,
        n_steps=n_steps,
        privq_boot_inf=privq_boot_inf,
        privq_inf=privq_inf,
        privq_ro=privq_ro,
        q_boot_sds=q_boot_sds,
        q_inf_sds=q_inf_sds,
        q_opt_sds=q_opt_sds,
        q_p_sds=q_p_sds,
        q_ro_sds=q_ro_sds,
        raw1_slices_wu=raw1_slices_wu,
        rk_raw_sds=rk_raw_sds,
        rk_sds=rk_sds,
        rl_cfg=rl_cfg,
        s_bool=s_bool,
        s_f32=s_f32,
        s_i32=s_i32,
        s_tail_r1_wu=s_tail_r1_wu,
        sh=sh,
        skip_bt_wu=skip_bt_wu,
        tok_row4_fmt=tok_row4_fmt,
        u32_3d_fmt=u32_3d_fmt,
        use_league=use_league,
        use_staged_groups=use_staged_groups,
        wire_v=wire_v,
    )
