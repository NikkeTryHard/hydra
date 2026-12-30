"""Dataclass search engine composing the v8 search mixins."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hydra3_v8._runtime import FlatPubLayout
from hydra3_v8.search.accum import _AccumMixin
from hydra3_v8.search.common import V8SearchConfig, V8SearchTelemetry
from hydra3_v8.search.engine_core import _EngineCoreMixin
from hydra3_v8.search.final_select import _FinalSelectMixin
from hydra3_v8.search.hard_roots_rollouts import _HardRootsRolloutsMixin
from hydra3_v8.search.merged_cohort import _MergedCohortMixin
from hydra3_v8.search.merged_step import _MergedStepMixin
from hydra3_v8.search.partition import _HardRootsPartitionMixin
from hydra3_v8.search.root_gating import _RootGatingMixin
from hydra3_v8.search.wave_loop import _WaveLoopMixin
from hydra3_v8.search.wave_scheduler import _WaveSchedulerMixin


@dataclass
class V8SearchEngine(
    _EngineCoreMixin,
    _WaveSchedulerMixin,
    _WaveLoopMixin,
    _RootGatingMixin,
    _HardRootsPartitionMixin,
    _HardRootsRolloutsMixin,
    _FinalSelectMixin,
    _MergedCohortMixin,
    _AccumMixin,
    _MergedStepMixin,
):
    cfg: V8SearchConfig
    mext: Any
    eval_pool: Any
    sp: Any
    root_actor_fn: Callable[..., dict[str, Any]]
    portfolio_infer_params: tuple[Any, ...]
    portfolio_rollout_jits: tuple[dict[int, Callable[..., Any]], ...]
    pub_splits: dict[int, tuple[int, int]]
    rollout_buckets: tuple[int, ...]
    wave_cap: int
    u4_payoff: np.ndarray
    sharding: Any
    b2_logit_bias: float
    infonce_score_fn: Callable[..., Any] | None = None
    infonce_params: Any = None
    infonce_use_physics: bool = False
    is_cpu: bool = False
    num_slots: int = 6
    hero_buckets: tuple[int, ...] = ()
    telemetry: V8SearchTelemetry = field(default_factory=V8SearchTelemetry)
    sb_actor_fn: Callable[..., dict[str, Any]] | None = None
    infonce_indexed_fn: Callable[..., Any] | None = None
    infonce_meta: Mapping[str, str] | None = None
    merge_s4w_within_wave_cap: bool | None = None
    batch_merged_cohort_prep: bool | None = None
    portfolio_bound_jits: tuple[dict[int, Callable[[Any], Any]], ...] = ()
    fused_portfolio_jits: Mapping[int, Callable[..., Any]] = field(default_factory=dict)
    fuse_portfolio_waves: bool | None = None
    packed_tok_pub: bool | None = None
    telemetry_by_job: dict[int, V8SearchTelemetry] | None = None
    vc_to_job: Mapping[int, int] | None = None
    vc_to_cfg: Mapping[int, V8SearchConfig] | None = None
    vc_to_seed: Mapping[int, int] | None = None
    vc_to_local_c: Mapping[int, int] | None = None
    _cohort_call_seq: dict[int, int] = field(default_factory=dict)
    _h2d_exec: ThreadPoolExecutor | None = field(default=None, init=False)
    _phys_exec: ThreadPoolExecutor | None = field(default=None, init=False)
    _live_slots: int = field(default=0, init=False)
    _acts_bufs: list[np.ndarray] = field(default_factory=list, init=False)
    _has_fused_step_pack: bool = field(default=False, init=False)
    _has_fast_step_pack: bool = field(default=False, init=False)
    _fast_step_finalizer: Any = field(default=None, init=False)
    _compact_pub_views: dict[tuple[int, int], np.ndarray] = field(default_factory=dict, init=False)
    _load_accepts_auto_forced: bool = field(default=True, init=False)
    _load_accepts_min_bucket: bool = field(default=False, init=False)
    _flat_layouts: dict[int, FlatPubLayout | None] = field(default_factory=dict, init=False)
    _enable_tail_coalesce: bool = field(default=True, init=False)
    _tail_coalesced_launches: int = field(default=0, init=False)
    _tail_coalesced_slots_saved: int = field(default=0, init=False)
    _single_device_sharding: bool = field(default=True, init=False)
    _fused_portfolio_launches: int = field(default=0, init=False)
    _fused_portfolio_slots_saved: int = field(default=0, init=False)
    _fused_group_step_calls: int = field(default=0, init=False)
    _cpp_coalesce_calls: int = field(default=0, init=False)
    _cpp_coalesce_busy_fallbacks: int = field(default=0, init=False)
    _cpp_halving_batch_calls: int = field(default=0, init=False)
    _cpp_final_select_batch_calls: int = field(default=0, init=False)
    _lift_flat_calls: int = field(default=0, init=False)
    _fast_step_accepts_done_roots: bool = field(default=True, init=False)
    _mis_accepts_root_seeds: bool = field(default=True, init=False)
    _per_root_early_harvests: int = field(default=0, init=False)
    _mis_1call_merges: int = field(default=0, init=False)
    _accum_buf_e1: list[dict[str, Any]] = field(default_factory=list, init=False)
    _accum_buf_s4w: list[dict[str, Any]] = field(default_factory=list, init=False)
    _accum_age_e1: int = field(default=0, init=False)
    _accum_age_s4w: int = field(default=0, init=False)
    _accum_flushes: int = field(default=0, init=False)
    _accum_paused_roots: int = field(default=0, init=False)
