"""Stateful pass runner orchestrating warmup, execution loops, and harvest."""

from __future__ import annotations

import gc
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from hydra3_tpu.ext.eval_ext.combat_metrics import EvalCombatCounts
from hydra3_tpu.ext.eval_ext.config import AIVAT_CHANNELS, ExtEvalConfig
from hydra3_tpu.ext.eval_ext.json_summary import build_eval_json_summary
from hydra3_tpu.ext.eval_ext.pass_branches import _PassBranchesMixin
from hydra3_tpu.ext.eval_ext.pass_helpers import _PassHelpersMixin
from hydra3_tpu.ext.eval_ext.pass_loop import _PassLoopMixin
from hydra3_tpu.ext.eval_ext.pass_staging import _PassStagingMixin
from hydra3_tpu.ext.eval_ext.pass_state import _EvalSession
from hydra3_tpu.ext.eval_ext.pass_tail_helpers import _PassTailHelpersMixin
from hydra3_tpu.ext.eval_ext.pass_tail_merge import _PassTailMergeMixin
from hydra3_tpu.ext.eval_ext.pass_warmup import _PassWarmupMixin
from hydra3_tpu.ext.eval_ext.tail_merge import _StagedCohort


class _EvalPassRunner(
    _PassStagingMixin,
    _PassHelpersMixin,
    _PassWarmupMixin,
    _PassTailHelpersMixin,
    _PassTailMergeMixin,
    _PassLoopMixin,
    _PassBranchesMixin,
):
    """Two-cohort ping-pong pass runner for the canonical external evaluator."""

    def __init__(self, session: _EvalSession) -> None:
        self.session = session
        self.cfg = session.cfg
        self.opp_type = session.opp_type
        self.is_cpu = session.is_cpu
        self.sh = session.sh
        self.eval_pool = session.eval_pool
        self.cohort_b = session.cohort_b
        self.n_cohorts = session.n_cohorts
        self.buckets = session.buckets
        self.p2_buckets = session.p2_buckets
        self.merged_hero_selector = session.merged_hero_selector
        self.has_merged_hero_selector = session.has_merged_hero_selector
        self.eps_unmerged_opp_lockstep = session.eps_unmerged_opp_lockstep
        self.pool_opp_buckets = session.pool_opp_buckets
        self.merged_opp_buckets = session.merged_opp_buckets
        self.expected_games = session.expected_games
        self.eff_max_ticks = session.eff_max_ticks
        self.hero_cfg = session.hero_cfg
        self.opp_adapter = session.opp_adapter
        self.hero_action_selector = session.hero_action_selector
        self.replay_search_meta_fn = session.replay_search_meta_fn
        self.opp_adapter_override = session.opp_adapter_override
        self.eps_force_max_bucket = session.eps_force_max_bucket
        self.reset_need_v73 = session.reset_need_v73
        self.tpu_info = session.tpu_info
        self.hero_rkops = session.hero_rkops
        self.hero_ckpt_cfg = session.hero_ckpt_cfg
        self.want_ktest_diag = session.want_ktest_diag
        self.hero_params_raw_for_diag = session.hero_params_raw_for_diag
        self.multi_ckpts = session.multi_ckpts
        self.first_ckpt = session.first_ckpt
        self.pack_hero_weights_jit = session.pack_hero_weights_jit
        self.pack_hero_infer_jit = session.pack_hero_infer_jit
        self.dual_agari = session.dual_agari
        self.first_pass_cert = session.first_pass_cert
        self.eff_cand_wv = session.eff_cand_wv
        self.eff_opp_wv = session.eff_opp_wv
        self.warmed_hero_jits = session.warmed_hero_jits
        self.has_async_opp_stage = hasattr(self.opp_adapter, "stage_to_device") and hasattr(
            self.opp_adapter, "launch_staged"
        )
        self.has_async_mortal_p2 = hasattr(self.opp_adapter, "launch_mortal_p2_async")
        self._pool_step_mortal_p1 = (
            getattr(self.eval_pool, "step_mortal_phase1_nonp2", None)
            if self.opp_type == "mortal0308"
            else None
        )
        self._pool_step_mortal_p2 = (
            getattr(self.eval_pool, "step_mortal_phase2_finish", None)
            if self.opp_type == "mortal0308"
            else None
        )
        self._pool_find_mortal_p2 = (
            getattr(self.eval_pool, "find_mortal_pass2_lanes", None)
            if self.opp_type == "mortal0308"
            else None
        )
        self._pool_encode_mortal_p2 = (
            getattr(self.eval_pool, "encode_mortal_pass2_batch", None)
            if self.opp_type == "mortal0308"
            else None
        )
        self.has_mortal_split_step = (self._pool_step_mortal_p1 is not None) and (
            self._pool_step_mortal_p2 is not None
        )
        self.has_mortal_split_p2 = (
            (self._pool_find_mortal_p2 is not None)
            and (self._pool_encode_mortal_p2 is not None)
            and self.has_mortal_split_step
            and self.has_async_mortal_p2
        )
        self.defer_mortal_opp_h2d = False
        if self.opp_type == "mortal0308":
            self._pool_step_mortal = self.eval_pool.step_and_prepare_mortal
            self._pool_step_idx = None
        else:
            self._pool_step_mortal = None
            self._pool_step_idx = (
                self.eval_pool.step_and_prepare_epsilon
                if self.opp_type == "epsilon760"
                else (
                    self.eval_pool.step_and_prepare_v71
                    if self.opp_type == "v71"
                    else self.eval_pool.step_and_prepare_v72
                )
            )
        self.pass_hero_jit: Any = None
        self.pass_hero_inf: Any = None
        self.pass_cfg: Any = None
        self.pass_replay_logger: Any = None
        self.pass_xprof_dir: str = ""
        self.active_replay_prep: list[dict[str, Any] | None] = []
        self.ticks = 0
        self.xprof_active = False
        self.xprof_dir = ""
        self.xprof_start = 0
        self.xprof_end = 0
        self.eval_wall_s = 0.0
        self.gc_was_enabled = False
        self.t0 = 0.0
        self.ready: list[Any] = []
        self.cohort_done: list[bool] = []
        self.cohort_n_alive: list[int] = []
        self.tail_merge_disabled = False
        self.merge_alive_cap = 0
        self.can_tail_merge = False
        self.cur = 0
        self.tpu_pending: list[Any] = []
        self.host_future: list[Any] = []
        self.staged_handle: list[Any] = []
        self.use_2stage = False
        self._accum_step_fn: Any = None
        self._accum_flush_fn: Any = None
        self._pool_unpause_fn: Any = None
        self.use_hard_accum = False
        self.other = 0
        self.pend_other: Any = None
        self.host_exec: Any = None
        self.h2d_exec: Any = None

    def run_pass(
        self,
        pass_hero_jit: Callable[..., Any],
        pass_hero_inf: Any,
        pass_cfg: ExtEvalConfig,
        pass_replay_logger: Any,
        pass_xprof_dir: str,
    ) -> dict[str, Any]:
        self.pass_hero_jit = pass_hero_jit
        self.pass_hero_inf = pass_hero_inf
        self.pass_cfg = pass_cfg
        self.pass_replay_logger = pass_replay_logger
        self.pass_xprof_dir = pass_xprof_dir
        return self._run_eval_pass()

    def _run_eval_pass(self) -> dict[str, Any]:
        self._reset_pool_for_pass()
        self._warmup_hero_and_opp()
        self.active_replay_prep: list[dict[str, Any] | None] = [None] * self.n_cohorts
        initial_preps = [
            self.eval_pool.prepare_cohort_initial(c, self.buckets, self.pool_opp_buckets)
            for c in range(self.n_cohorts)
        ]
        self._warmup_eps_if_needed(initial_preps)
        self.ready: list[_StagedCohort | None] = [
            self._stage_prep_pass(p, cohort_idx=ci) for ci, p in enumerate(initial_preps)
        ]
        self.cohort_done: list[bool] = [
            r.cohort_done if r is not None else True for r in self.ready
        ]
        if self.pass_replay_logger is not None:
            for ci, p in enumerate(initial_preps):
                self.pass_replay_logger.on_cohort_prepared(
                    ci, self.eval_pool, None if self.cohort_done[ci] else p
                )

        self.xprof_active = False
        self.xprof_dir = str(self.pass_xprof_dir).strip()
        self.xprof_start = max(0, int(self.cfg.profile_xprof_start_tick))
        self.xprof_end = self.xprof_start + max(1, int(self.cfg.profile_xprof_ticks))

        self.gc_was_enabled = gc.isenabled()
        if self.gc_was_enabled:
            gc.collect()
            gc.disable()

        self.t0 = time.perf_counter()
        self.eval_wall_s = 0.0
        self.ticks = 0
        self._accum_step_fn: Any = (
            getattr(self.hero_action_selector, "step_or_accumulate_merged", None)
            if self.hero_action_selector is not None
            else None
        )
        self._accum_flush_fn: Any = (
            getattr(self.hero_action_selector, "flush_pending_hard_actions", None)
            if self.hero_action_selector is not None
            else None
        )
        self._pool_unpause_fn: Any = getattr(self.eval_pool, "unpause_lanes_with_actions", None)
        self.use_hard_accum = (
            (self.pass_replay_logger is None)
            and (self.replay_search_meta_fn is None)
            and (self.hero_action_selector is not None)
            and (self._pool_unpause_fn is not None)
            and (self._accum_step_fn is not None)
            and (self._accum_flush_fn is not None)
            and bool(getattr(self.hero_action_selector, "hard_root_accum_enabled", False))
        )
        self._execute_loops()
        return self._harvest_and_summarize()

    def _harvest_and_summarize(self) -> dict[str, Any]:
        harvest = self.eval_pool.get_finished_quad_aivat_and_combat()
        q1_p = np.asarray(harvest.get("quads_1v3_p", np.empty((0, 4))), dtype=np.float64)
        q1_sc = np.asarray(harvest.get("quads_1v3_score", np.empty((0,))), dtype=np.float64)
        q1_cv = np.asarray(
            harvest.get("quads_1v3_cv", np.zeros((q1_p.shape[0], AIVAT_CHANNELS))),
            dtype=np.float64,
        )
        q3_p = np.asarray(harvest.get("quads_3v1_p", np.empty((0, 4))), dtype=np.float64)
        q3_sc = np.asarray(harvest.get("quads_3v1_score", np.empty((0,))), dtype=np.float64)
        q3_cv = np.asarray(
            harvest.get("quads_3v1_cv", np.zeros((q3_p.shape[0], AIVAT_CHANNELS))),
            dtype=np.float64,
        )
        cc_1v3 = EvalCombatCounts.from_array(harvest.get("combat_1v3"))
        cc_3v1 = EvalCombatCounts.from_array(harvest.get("combat_3v1"))
        games_timed_out = int(harvest.get("games_timed_out", 0))
        n_q1 = int(q1_p.shape[0])
        n_q3 = int(q3_p.shape[0]) if self.cfg.bidirectional else 0
        quad_games_completed = (n_q1 + n_q3) * 4
        games_finished_raw = (
            int(harvest["games_finished"]) if "games_finished" in harvest else quad_games_completed
        )
        incomplete_cohorts = [i for i, done in enumerate(self.cohort_done) if not done]
        if (
            incomplete_cohorts
            or games_timed_out > 0
            or games_finished_raw != self.expected_games
            or quad_games_completed != self.expected_games
        ):
            if self.pass_replay_logger is not None and not self.pass_replay_logger.finalized:
                self.pass_replay_logger.finalize(harvest=harvest)
            raise RuntimeError(
                f"evaluate_ext_tpu incomplete/truncated eval after {self.ticks}/{self.eff_max_ticks} ticks: "
                f"incomplete_cohorts={incomplete_cohorts}, "
                f"games_finished={games_finished_raw}/{self.expected_games}, "
                f"quad_games_completed={quad_games_completed}/{self.expected_games}, "
                f"games_timed_out={games_timed_out}"
            )

        pass_summary = build_eval_json_summary(
            self.pass_cfg,
            quads_1v3_p=q1_p,
            quads_1v3_score=q1_sc,
            quads_1v3_cv=q1_cv,
            quads_3v1_p=q3_p,
            quads_3v1_score=q3_sc,
            quads_3v1_cv=q3_cv,
            combat_1v3=cc_1v3,
            combat_3v1=cc_3v1,
            eval_wall_s=self.eval_wall_s,
            games_timed_out=games_timed_out,
            eff_batch_games=self.cohort_b * self.n_cohorts,
            tpu_chip=self.tpu_info.chip_name,
            nn_buckets=self.buckets,
        )
        cand_ovf_fn = getattr(self.eval_pool, "cand_overflow_total", None)
        pass_summary["cand_overflow_total"] = int(cand_ovf_fn()) if callable(cand_ovf_fn) else 0
        if self.pass_replay_logger is not None:
            self.pass_replay_logger.finalize(harvest=harvest, summary=pass_summary)
        return pass_summary
