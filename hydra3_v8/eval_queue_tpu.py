"""Multi-Eval Continuous Refill Queue (Option A2) for Hydra3 v8 TPU v6e-1 Search.

Runs heterogeneous multi-bot gauntlets (Mode A: Mortal -> Epsilon -> H711), multi-variant
search sweeps (Mode B: V2_ref / arm2 / arm3), or mixed A+B schedules inside ONE resident
`V8SearchEngine` + `BeliefSearchPool` with zero C++ changes and zero extra XLA compiles.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hydra3_v8._runtime import (
    create_belief_search_pool,
    load_ckpt_cfg,
    load_tpu_search_models,
)
from hydra3_v8.eval_queue import (
    _SHARED_MODEL_KEYS,
    _V8_CFG_FIELDS,
    _VALID_QUEUE_OPPS,
    DEFAULT_P2_BUCKETS,
    EPS_SEARCH_OPP_BUCKETS,
    MAX_MERGED_OPP_BATCH,
    UNIFIED_HERO_BUCKETS,
    UNIFIED_OPP_BUCKETS,
    VC_STRIDE,
    EvalJobSpec,
    _ActiveCohort,
    _chunk_indexed_dicts,
    _concat_pad_many_axis0,
    _create_job_ext_pool,
    _d2h_opp_out,
    _JobRuntime,
    _merge_dict_fields,
    _merge_mortal_p2_many,
    _merge_opp_preps_many,
    _MultiPoolRouter,
    _norm_ext_opp,
    _norm_v8_opp,
    _pick_bucket_ge,
    _reset_job_pool,
    _resolve_eps_buckets,
    _resolve_queue_buckets,
    _step_job_cohort,
    _warmup_epsilon_once,
    build_queue_arg_parser,
    load_jobs_json,
    main,
    run_eval_queue,
)

__all__ = [
    "DEFAULT_P2_BUCKETS",
    "EPS_SEARCH_OPP_BUCKETS",
    "MAX_MERGED_OPP_BATCH",
    "UNIFIED_HERO_BUCKETS",
    "UNIFIED_OPP_BUCKETS",
    "VC_STRIDE",
    "_SHARED_MODEL_KEYS",
    "_V8_CFG_FIELDS",
    "_VALID_QUEUE_OPPS",
    "EvalJobSpec",
    "_ActiveCohort",
    "_JobRuntime",
    "_MultiPoolRouter",
    "_chunk_indexed_dicts",
    "_concat_pad_many_axis0",
    "_create_job_ext_pool",
    "_d2h_opp_out",
    "_merge_dict_fields",
    "_merge_mortal_p2_many",
    "_merge_opp_preps_many",
    "_norm_ext_opp",
    "_norm_v8_opp",
    "_pick_bucket_ge",
    "_reset_job_pool",
    "_resolve_eps_buckets",
    "_resolve_queue_buckets",
    "_step_job_cohort",
    "_warmup_epsilon_once",
    "build_queue_arg_parser",
    "create_belief_search_pool",
    "load_ckpt_cfg",
    "load_jobs_json",
    "load_tpu_search_models",
    "main",
    "run_eval_queue",
]

if __name__ == "__main__":
    raise SystemExit(main())
