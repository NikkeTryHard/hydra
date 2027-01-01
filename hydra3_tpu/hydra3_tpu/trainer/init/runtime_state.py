from __future__ import annotations

import os
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import jax
import numpy as np

from ...config import V72RlConfig
from ...credit_exposure_diag import theoretical_equal_rate_exposure
from ...model import ParamsDict
from ...rl_loss import H3GrpOracle
from ...tpu_buffers import (
    ContiguousCriticReplayRing,
    TerminalVerifiedRing,
    _FastSerialWorker,
)
from ..raw_unpack_split import _compute_ema_compact_groups
from ..raw_views import RolloutInferParams


def init_runtime_state(
    self: Any,
    rl_cfg: V72RlConfig,
    *,
    pack_steps: int,
) -> int:
    self._sync_phase_timers: bool = os.environ.get(
        "HYDRA3_SYNC_PHASE_TIMERS", "0"
    ).strip().lower() in ("1", "true", "yes")
    n_steps = rl_cfg.num_cohorts * rl_cfg.horizon
    steps_per_mb = n_steps // rl_cfg.num_minibatches
    assert steps_per_mb % pack_steps == 0
    n_grp_total = n_steps // pack_steps
    n_grp_mb_init = steps_per_mb // pack_steps
    self._actor_n_grp_mb: int = n_grp_mb_init
    self._mb_starts_d: list[jax.Array] = [
        jax.device_put(np.int32(mb * n_grp_mb_init), self._sharding)
        for mb in range(rl_cfg.num_minibatches)
    ]
    self._mb_grp_indices_ident_d: list[jax.Array] = [
        jax.device_put(
            np.arange(mb * n_grp_mb_init, (mb + 1) * n_grp_mb_init, dtype=np.int32),
            self._sharding,
        )
        for mb in range(rl_cfg.num_minibatches)
    ]
    B_micro_init = pack_steps * rl_cfg.batch_per_cohort
    bc_keep = (rl_cfg.batch_per_cohort * 7) // 8
    n_crit_rows = n_steps * bc_keep
    crit_lane_div = 32 if rl_cfg.crn_group == 4 else 8
    self._can_compact_crit_78: bool = (
        rl_cfg.tv_critic_slots > 0
        and (rl_cfg.num_cohorts * rl_cfg.batch_per_cohort) >= crit_lane_div
        and (rl_cfg.batch_per_cohort % crit_lane_div == 0)
        and (n_crit_rows % B_micro_init == 0)
        and ((n_crit_rows // B_micro_init) % rl_cfg.num_minibatches == 0)
    )
    self._crit_n_grp_total: int = (
        (n_crit_rows // B_micro_init) if self._can_compact_crit_78 else n_grp_total
    )
    self._crit_n_grp_mb: int = self._crit_n_grp_total // rl_cfg.num_minibatches
    n_replay_slots = max(1, int(rl_cfg.critic_replay_gens))
    self._onpol_mb_indices_by_slot: list[list[jax.Array]] = [
        [
            jax.device_put(
                np.arange(
                    sl * self._crit_n_grp_total + mb * self._crit_n_grp_mb,
                    sl * self._crit_n_grp_total + (mb + 1) * self._crit_n_grp_mb,
                    dtype=np.int32,
                ),
                self._sharding,
            )
            for mb in range(rl_cfg.num_minibatches)
        ]
        for sl in range(n_replay_slots)
    ]
    self._league_probs4, self._league_eff_opp_frac = self._compute_league_table_mix()
    self._league_theo_exposure4: np.ndarray = theoretical_equal_rate_exposure(self._league_probs4)
    self._league_theo_solo_share: float = float(self._league_theo_exposure4[3])
    self._solo_exposure_warned: bool = False
    if self._league_eff_opp_frac > 0.0:
        self._maybe_warn_solo_exposure_dilution(
            probs4=self._league_probs4,
            theo_solo_share=self._league_theo_solo_share,
            gen=0,
        )
    self._ema_compact_groups: int = _compute_ema_compact_groups(
        n_grp_total, self._league_eff_opp_frac
    )
    self._can_compact_ema: bool = (n_grp_total >= 4) and (
        0 < self._ema_compact_groups < n_grp_total
    )
    self._ema_compact_cap: int = self._ema_compact_groups * B_micro_init
    ema_sp_g = max(1, (n_grp_total * 15) // 16) if n_grp_total >= 4 else n_grp_total
    self._ema_compact_groups_sp: int = (
        ema_sp_g if (n_grp_total >= 4 and 0 < ema_sp_g < n_grp_total) else 0
    )
    self._ema_compact_cap_sp: int = self._ema_compact_groups_sp * B_micro_init
    self._skip_belief_targets: bool = (float(rl_cfg.b1_weight) <= 0.0) and (
        float(rl_cfg.b2_weight) <= 0.0
    )
    self._dummy_belief_dev: tuple[jax.Array, jax.Array, jax.Array] = (
        jax.device_put(np.zeros((1, 1, 1), dtype=np.uint8), self._sharding),
        jax.device_put(np.zeros((1, 1, 1), dtype=np.uint32), self._sharding),
        jax.device_put(np.zeros((1, 1, 1), dtype=np.uint32), self._sharding),
    )
    self._ones_bmicro_bool_d: jax.Array = jax.device_put(
        np.ones((B_micro_init,), dtype=np.bool_), self._sharding
    )
    self._ones_ngrp_bmicro_bool_d: jax.Array = jax.device_put(
        np.ones((n_grp_total, B_micro_init), dtype=np.bool_), self._sharding
    )
    self._ones_bool_d_cache: dict[int, jax.Array] = {B_micro_init: self._ones_bmicro_bool_d}
    self._grp_starts_d_cache: dict[int, list[jax.Array]] = {}
    self._raw1_ring_alloc_cache: dict[tuple[Any, ...], Any] = {}
    self._raw1_ring_store_cache: dict[tuple[Any, ...], Any] = {}
    self._enable_pipelined_sweep: bool = True
    self._pipe_sweep_jit_cache: dict[tuple[Any, ...], Any] = {}
    self._sweep_pipe_post_cache: dict[tuple[bool, bool, int], Any] = {}
    self._last_gen_used_pipelined_sweep: bool = False
    self._last_gen_used_donated_raw1_ring: bool = False
    self._last_gen_pipelined_groups: int = 0
    self._last_gen_pipelined_k: int = 0
    self._last_gen_skipped_belief_targets: bool = False
    self._last_gen_used_lean_raw1: bool = False
    self._last_gen_deferred_league_actor_ema: bool = False
    self._last_gen_used_cpp_fused_pack_stage: bool = False
    self._last_gen_used_split_flat_rollout: bool = False
    self._last_gen_used_cpp_tv_uniform_into: bool = False
    self._last_gen_used_1barrier_step_pack: bool = False
    self._last_gen_used_1barrier_3opp_step_pack: bool = False
    self._last_gen_skipped_priv_extra: bool = False
    self._raw_k_slots_per_cohort: int = 4
    self._league_table_ring: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, int]] = {}
    self._league_table_ring_rng: Any = None
    self._kd_scratch_shape: tuple[int, int, int] = (0, 0, 0)
    self._kd_ron_host: np.ndarray | None = None
    self._kd_open_host: np.ndarray | None = None
    self._kd_dama_host: np.ndarray | None = None
    self._kd_hm_host: np.ndarray | None = None
    if rl_cfg.actor_accum_gens > 1 and (rl_cfg.ppo_epochs != 1 or rl_cfg.num_minibatches != 1):
        raise ValueError(
            "actor_accum_gens > 1 requires ppo_epochs == 1 and num_minibatches == 1 (100% on-policy)"
        )

    self.actor_opt_steps = 0
    self.critic_opt_steps = 0
    self.tv_opt_steps = 0
    self.kl_rollback_count: int = 0
    self._consecutive_kl_rollbacks: int = 0
    self._actor_lr_rollback_mult: float = 1.0
    self._post_step_kl_probe_fn: Any = None
    self._kl_rb_snapshot_fn: Any = None
    self._last_pre_actor_audit: Any = None
    self._last_r12_audit_s: float = 0.0
    self.total_fork_pairs = 0
    self._last_fork_prism_forced_frac: float = 0.0
    self._last_critic_ev: float = 0.0
    self.total_decisions = 0
    self.hanchans_total = 0
    self.kyokus_total = 0
    self._actor_grad_accum: ParamsDict | None = None
    self._actor_accum_count: int = 0
    self._vgrp_oracle: H3GrpOracle | None = (
        H3GrpOracle(rl_cfg.vgrp_ckpt or None)
        if (rl_cfg.use_vgrp or rl_cfg.vgrp_for_forks)
        else None
    )
    # Persistent per-hanchan [Bc, 4] heterogeneous league seat assignment (NEVER scrambled mid-hanchan!)
    # _seat_opp_slot[c] in {-1: hero, >=0: live league slot, <=-2: evicted straggler sentinel}
    self._seat_hero_mask: list[np.ndarray] | None = None
    self._seat_opp_slot: list[np.ndarray] | None = None
    self._seat_repl_hero_mask: list[np.ndarray] | None = None
    self._seat_repl_opp_slot: list[np.ndarray] | None = None
    self._seat_repl_minor_u8: list[np.ndarray] | None = None
    self._seat_minor_u8: list[np.ndarray] | None = None
    self._seat_repl_sig: list[Any] = []
    self._seat_repl_rng: Any = None
    self._cohort_palette: list[tuple[int, int, int]] = [
        (0, 0, 0) for _ in range(rl_cfg.num_cohorts)
    ]
    self._cohort_palette_probs: list[tuple[float, float, float]] = [
        (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0) for _ in range(rl_cfg.num_cohorts)
    ]
    self._cohort_palette_probs_restored: bool = True
    self._cohort_cur_opp_slot: list[int] = [0] * rl_cfg.num_cohorts
    self._cohort_slot_restored: bool = False
    self._league_was_active: bool = False
    _rot_g = max(0, int(rl_cfg.league_rotate_gens))
    self._cohort_last_rot_gen: list[int] = [
        1 - (c * _rot_g) // max(1, rl_cfg.num_cohorts) for c in range(rl_cfg.num_cohorts)
    ]
    self.last_league_slot_stats: dict[int, tuple[float, float]] = {}
    self._crn_quad_pending_masks: dict[
        tuple[int, int, int], tuple[np.ndarray, np.ndarray, int]
    ] = {}
    self._evicted_straggler_pool: dict[int, tuple[ParamsDict, RolloutInferParams | None, Any]] = {}
    self._next_evict_sentinel: int = -2
    self._league_rng = np.random.default_rng(self.seed + 31337)
    self._league_mid_hanchan_scrambles: int = 0
    self._opp_infer_pool_cache: dict[int, tuple[ParamsDict, RolloutInferParams]] = {}
    self._opp_ro_pool_cache: dict[int, tuple[ParamsDict, Any, ParamsDict | None]] = {}
    self._win_gen_ms: deque[float] = deque(maxlen=20)
    self._win_agn: deque[float] = deque(maxlen=20)
    self._win_cgn: deque[float] = deque(maxlen=20)
    self._win_clip: deque[float] = deque(maxlen=20)
    self._replay_ring = ContiguousCriticReplayRing(
        rl_cfg.critic_replay_gens, self._crit_n_grp_total
    )
    self._tv_ring: TerminalVerifiedRing | None = (
        TerminalVerifiedRing(
            rl_cfg.num_cohorts,
            rl_cfg.batch_per_cohort,
            self.u4_np,
            slots_per_lane=rl_cfg.tv_critic_slots,
            capacity=rl_cfg.tv_critic_cap,
            unif_eval_cap=(8192 if int(rl_cfg.tv_critic_cap) >= 16384 else 2048),
            seed=self.seed + 77,
            p_calib=rl_cfg.tv_p_calib,
            c_tv=rl_cfg.tv_c_train,
            crn_group=rl_cfg.crn_group,
            wire_version=self._wire_version,
            multi_utility=self._use_multi_utility,
            uniform_train=bool(getattr(rl_cfg, "tv_uniform_train", False)),
            packed_tok_pub=self._packed_tok_pub,
        )
        if rl_cfg.tv_critic_slots > 0
        else None
    )
    self._tv_worker: _FastSerialWorker | None = (
        _FastSerialWorker(name="hydra_tv") if self._tv_ring is not None else None
    )
    self._h2d_exec: _FastSerialWorker | None = _FastSerialWorker(name="hydra_h2d")
    self._stage_worker: ThreadPoolExecutor | None = ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="hydra_stage"
    )
    self._raw_h2d_exec: _FastSerialWorker | None = _FastSerialWorker(name="hydra_rawh2d")
    self._roll_seq_lock: threading.Lock = threading.Lock()
    self._roll_seq_cond: threading.Condition = threading.Condition(self._roll_seq_lock)
    self._roll_submitted_seq: int = 0
    self._roll_launched_seq: int = 0
    self._roll_aborted: bool = False
    # Static TV & CRN fork shapes for unified zero-recompile critic_mb_step
    self._tv_bs = (
        min(self._tv_ring.cap, max(1, int(rl_cfg.tv_batch_size)))
        if self._tv_ring is not None
        else 0
    )
    self._tv_min_fill = (
        min(self._tv_ring.cap, max(self._tv_bs, int(rl_cfg.tv_min_fill)))
        if self._tv_ring is not None
        else 0
    )
    self._has_tv_feature = (
        (self._tv_ring is not None)
        and (rl_cfg.tv_critic_weight > 0.0)
        and (rl_cfg.tv_critic_passes > 0)
    )
    self._has_fork_feature = rl_cfg.fork_max_count > 0
    self._fork_n_waves = min(max(1, rl_cfg.fork_waves), n_steps) if self._has_fork_feature else 0
    self._asi_cand_cap = (
        min(int(rl_cfg.fork_asi_cand_cap), self._fork_n_waves * rl_cfg.batch_per_cohort)
        if (self._has_fork_feature and rl_cfg.fork_asi_ppi)
        else 0
    )
    return B_micro_init
