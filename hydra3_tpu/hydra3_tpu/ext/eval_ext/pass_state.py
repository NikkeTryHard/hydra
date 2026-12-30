"""Shared runtime session state for the external evaluator pass runner."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from hydra3_tpu.config import V72ModelConfig
from hydra3_tpu.ext.eval_ext.config import ExtEvalConfig


@dataclass
class _EvalSession:
    """Cross-pass configuration and warmup state shared by all checkpoint passes."""

    cfg: ExtEvalConfig
    opp_type: str
    is_cpu: bool
    sh: Any
    eval_pool: Any
    cohort_b: int
    n_cohorts: int
    buckets: tuple[int, ...]
    p2_buckets: tuple[int, ...]
    merged_hero_selector: Any
    has_merged_hero_selector: bool
    eps_unmerged_opp_lockstep: bool
    pool_opp_buckets: tuple[int, ...]
    merged_opp_buckets: tuple[int, ...]
    expected_games: int
    eff_max_ticks: int
    hero_cfg: V72ModelConfig
    opp_adapter: Any
    hero_action_selector: Callable[[int, dict[str, Any]], Any] | None
    replay_search_meta_fn: Callable[[], dict[str, Any] | None] | None
    opp_adapter_override: Any
    eps_force_max_bucket: bool
    reset_need_v73: bool
    tpu_info: Any
    hero_rkops: dict[str, Any]
    hero_ckpt_cfg: V72ModelConfig
    want_ktest_diag: bool
    hero_params_raw_for_diag: Any
    multi_ckpts: tuple[str, ...]
    first_ckpt: str
    pack_hero_weights_jit: Any
    pack_hero_infer_jit: Any
    dual_agari: bool
    first_pass_cert: bool
    eff_cand_wv: int
    eff_opp_wv: int
    opp_warmed: bool = False
    eps_warmed: bool = False
    warmed_hero_jits: set[int] = field(default_factory=set)
