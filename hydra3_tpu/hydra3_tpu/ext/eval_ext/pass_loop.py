"""Dual-cohort and single-cohort execution loops for the pass runner."""

from __future__ import annotations

import gc
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import jax

from hydra3_tpu.ext.eval_ext.tail_merge import (
    _resolve_tail_merge_alive_cap,
    _StagedCohort,
    _TwoStageHandle,
)


class _PassLoopMixin:
    """Main execution loop methods for the pass runner."""

    def _handle_single_cohort_accum_transition(self) -> bool:
        if self.use_hard_accum and (self.cohort_done[0] != self.cohort_done[1]):
            for c_i in (0, 1):
                h_dr = self.staged_handle[c_i]
                if h_dr is not None:
                    self.staged_handle[c_i] = None
                    h_dr.hero_ev.wait()
                    if h_dr.step_fut is not None:
                        h_dr.step_fut.result()
                    if h_dr.opp_fut is not None:
                        h_dr.opp_fut.result()
                    self.cohort_done[c_i] = h_dr.cohort_done
                    self.cohort_n_alive[c_i] = 0 if self.cohort_done[c_i] else h_dr.n_alive
                    self.ready[c_i] = (
                        None
                        if self.cohort_done[c_i]
                        else _StagedCohort(
                            cohort_done=False,
                            hero_args=h_dr.hero_args,
                            opp_raw_prep=h_dr.opp_prep,
                            cohort_idx=c_i,
                            n_alive=h_dr.n_alive,
                            raw_prep=h_dr.raw_prep,
                        )
                    )
                fut_dr = self.host_future[c_i]
                if fut_dr is not None:
                    res_dr = fut_dr.result()
                    self.host_future[c_i] = None
                    self.cohort_done[c_i] = res_dr.cohort_done
                    self.cohort_n_alive[c_i] = 0 if self.cohort_done[c_i] else res_dr.n_alive
                    self.ready[c_i] = None if self.cohort_done[c_i] else res_dr
            for c_i in (0, 1):
                pend_dr = self.tpu_pending[c_i]
                if pend_dr is not None:
                    self.tpu_pending[c_i] = None
                    h_dr_np, o_dr_np, p2_dr_np = self._d2h_and_resolve_p2_pass(c_i, pend_dr)
                    prep_dr = self._submit_step(c_i, h_dr_np, o_dr_np, p2_dr_np)
                    done_dr = bool(prep_dr.get("cohort_done", False))
                    self.cohort_done[c_i] = done_dr
                    self.cohort_n_alive[c_i] = (
                        0 if done_dr else int(prep_dr.get("n_alive", self.cohort_b + 1))
                    )
                    self.ready[c_i] = (
                        None
                        if done_dr
                        else _StagedCohort(
                            cohort_done=False,
                            cohort_idx=c_i,
                            n_alive=self.cohort_n_alive[c_i],
                            raw_prep=prep_dr,
                        )
                    )
            if self.cohort_done[0] != self.cohort_done[1]:
                live_c = 0 if (not self.cohort_done[0]) else 1
                r_live = self.ready[live_c]
                if r_live is not None and r_live.raw_prep is not None:
                    self.ready[live_c] = None
                    rem_prep = self._run_single_cohort_accum_loop(
                        live_c, r_live.raw_prep, self.cohort_n_alive
                    )
                    if (not self.cohort_done[live_c]) and rem_prep is not None:
                        self.ready[live_c] = self._stage_prep_pass(
                            rem_prep,
                            defer_opp_stage=self.defer_mortal_opp_h2d,
                            cohort_idx=live_c,
                        )
                    return True
            elif self.cohort_done[0] and self.cohort_done[1]:
                return True
        return False

    def _execute_loops(self) -> None:
        try:
            if self.n_cohorts == 2:
                self.tpu_pending: list[tuple[Any, Any] | None] = [None, None]
                self.host_future: list[Future[_StagedCohort] | None] = [None, None]
                self.staged_handle: list[_TwoStageHandle | None] = [None, None]
                self.use_2stage = (
                    (self.hero_action_selector is None)
                    and (self.pass_replay_logger is None)
                    and (self.opp_type in ("mortal0308", "epsilon760"))
                    and self.has_async_opp_stage
                )

                with (
                    ThreadPoolExecutor(max_workers=1) as self.host_exec,
                    ThreadPoolExecutor(max_workers=1) as self.h2d_exec,
                ):
                    self.cohort_n_alive: list[int] = [
                        0
                        if self.cohort_done[ci]
                        else (
                            self.ready[ci].n_alive
                            if self.ready[ci] is not None
                            else self.cohort_b + 1
                        )
                        for ci in range(2)
                    ]
                    self.merge_alive_cap = _resolve_tail_merge_alive_cap(
                        self.buckets,
                        int(self.cfg.cohort_batch),
                        self.cohort_b,
                        has_merged_hero_selector=self.has_merged_hero_selector,
                    )
                    self.can_tail_merge = (
                        (self.opp_type in ("mortal0308", "v71", "v72"))
                        or self.eps_unmerged_opp_lockstep
                    ) and (self.replay_search_meta_fn is None)
                    self.tail_merge_disabled = False

                    if (
                        (not self._can_enter_tail_merge())
                        and (not self.cohort_done[0])
                        and self.ready[0] is not None
                    ):
                        if self.hero_action_selector is not None:
                            staged0_init = self.ready[0]
                            self.ready[0] = None
                            o0_d = self._launch_opp_staged(staged0_init)
                            h0_d = self._launch_hero_staged_pass(staged0_init)
                            self.tpu_pending[0] = (h0_d, o0_d)
                        else:
                            self.tpu_pending[0] = self._launch_staged_pass(self.ready[0])
                            self.ready[0] = None

                    self.cur = 1
                    while (
                        (not (self.cohort_done[0] and self.cohort_done[1]))
                        or (self.tpu_pending[0] is not None)
                        or (self.tpu_pending[1] is not None)
                        or (self.host_future[0] is not None)
                        or (self.host_future[1] is not None)
                        or (self.staged_handle[0] is not None)
                        or (self.staged_handle[1] is not None)
                    ) and self.ticks < self.eff_max_ticks:
                        if self._try_tail_merge():
                            continue

                        if self._handle_single_cohort_accum_transition():
                            continue

                        if (
                            self.xprof_dir
                            and (not self.xprof_active)
                            and self.ticks == self.xprof_start
                        ):
                            Path(self.xprof_dir).mkdir(parents=True, exist_ok=True)
                            jax.profiler.start_trace(self.xprof_dir)
                            self.xprof_active = True

                        self.other = 1 - self.cur
                        self.pend_other = self.tpu_pending[self.other]

                        if self.hero_action_selector is not None:
                            self._hero_selector_step()
                        elif self.opp_type == "mortal0308" and self.pend_other is not None:
                            self._mortal_2stage_step()
                        elif (
                            self.opp_type == "epsilon760"
                            and self.use_2stage
                            and self.pend_other is not None
                        ):
                            self._epsilon_2stage_step()
                        else:
                            self._standard_two_cohort_step()
                        self.ticks += 1
                        if self.xprof_active and self.ticks >= self.xprof_end:
                            jax.profiler.stop_trace()
                            self.xprof_active = False

                        self.cur = self.other
            else:
                if (
                    self.use_hard_accum
                    and (not self.cohort_done[0])
                    and self.ready[0] is not None
                    and self.ready[0].raw_prep is not None
                ):
                    r0_init = self.ready[0]
                    assert r0_init is not None and r0_init.raw_prep is not None
                    self.ready[0] = None
                    rem0 = self._run_single_cohort_accum_loop(0, r0_init.raw_prep, None)
                    if (not self.cohort_done[0]) and rem0 is not None:
                        self.ready[0] = self._stage_prep_pass(
                            rem0, defer_opp_stage=self.defer_mortal_opp_h2d, cohort_idx=0
                        )
                else:
                    while (not self.cohort_done[0]) and self.ticks < self.eff_max_ticks:
                        if (
                            self.xprof_dir
                            and (not self.xprof_active)
                            and self.ticks == self.xprof_start
                        ):
                            Path(self.xprof_dir).mkdir(parents=True, exist_ok=True)
                            jax.profiler.start_trace(self.xprof_dir)
                            self.xprof_active = True
                        staged0 = self.ready[0]
                        assert staged0 is not None
                        pend0 = self._launch_staged_pass(staged0)
                        h_np, o_np, p2_np = self._d2h_and_resolve_p2_pass(0, pend0)
                        nxt = self._step_and_stage_pass(0, h_np, o_np, p2_np)
                        self.cohort_done[0] = nxt.cohort_done
                        self.ready[0] = None if self.cohort_done[0] else nxt
                        if self.pass_replay_logger is not None:
                            self.pass_replay_logger.on_cohort_prepared(
                                0, self.eval_pool, None if self.cohort_done[0] else nxt.replay_prep
                            )
                        self.ticks += 1
                        if self.xprof_active and self.ticks >= self.xprof_end:
                            jax.profiler.stop_trace()
                            self.xprof_active = False
            self.eval_wall_s = time.perf_counter() - self.t0
        except BaseException:
            if (
                self.pass_replay_logger is not None
                and (not self.pass_replay_logger.finalized)
                and self.pass_replay_logger.num_tracked > 0
            ):
                self.pass_replay_logger.finalize()
            raise
        finally:
            if self.xprof_active:
                jax.profiler.stop_trace()
            if self.gc_was_enabled:
                gc.enable()
                gc.collect()
