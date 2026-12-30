"""Per-iteration two-cohort stepping branches for the pass runner."""

from __future__ import annotations

from concurrent.futures import Future
from typing import Any

import jax
import numpy as np

from hydra3_tpu.ext.eval_ext.tail_merge import _StagedCohort


class _PassBranchesMixin:
    """Per-tick stepping branch methods for the pass runner."""

    def _hero_selector_step(self):
        fut_cur = self.host_future[self.cur]
        if fut_cur is not None:
            res_cur = fut_cur.result()
            self.host_future[self.cur] = None
            self.cohort_done[self.cur] = res_cur.cohort_done
            self.cohort_n_alive[self.cur] = 0 if self.cohort_done[self.cur] else res_cur.n_alive
            self.ready[self.cur] = None if self.cohort_done[self.cur] else res_cur
            if self.pass_replay_logger is not None:
                self.pass_replay_logger.on_cohort_prepared(
                    self.cur,
                    self.eval_pool,
                    None if self.cohort_done[self.cur] else res_cur.replay_prep,
                )

        staged_cur_s: _StagedCohort | None = None
        if (
            (not self.cohort_done[self.cur])
            and self.ready[self.cur] is not None
            and self.tpu_pending[self.cur] is None
        ):
            staged_cur_s = self.ready[self.cur]
            self.ready[self.cur] = None

        cur_o_d_s: Any = None
        opp_cur_launched = False
        if self.pend_other is not None:
            self.tpu_pending[self.other] = None
            if self.opp_type == "mortal0308":
                h_np, o_np = self._d2h_pair(self.pend_other)
                p2_d_s: jax.Array | None = None
                p2_np_s: np.ndarray | None = None
                p1_fut_s: Future[None] | None = None
                if o_np is not None:
                    if self.has_mortal_split_p2:
                        assert self._pool_find_mortal_p2 is not None
                        assert self._pool_encode_mortal_p2 is not None
                        assert self._pool_step_mortal_p1 is not None
                        n_p2 = int(self._pool_find_mortal_p2(self.other, o_np))
                        if n_p2 > 0:
                            p1_fut_s = self.host_exec.submit(
                                self._pool_step_mortal_p1, self.other, h_np, o_np
                            )
                            p2 = self._pool_encode_mortal_p2(self.other, self.p2_buckets)
                            p2_d_s = self.opp_adapter.launch_mortal_p2_async(p2, self.is_cpu)
                    else:
                        p2 = self.eval_pool.check_mortal_pass2(self.other, o_np, self.p2_buckets)
                        if int(p2.get("n_pass2", 0)) > 0:
                            if self.has_async_mortal_p2:
                                if self.has_mortal_split_step:
                                    assert self._pool_step_mortal_p1 is not None
                                    p1_fut_s = self.host_exec.submit(
                                        self._pool_step_mortal_p1, self.other, h_np, o_np
                                    )
                                p2_d_s = self.opp_adapter.launch_mortal_p2_async(p2, self.is_cpu)
                            else:
                                p2_np_s = self.opp_adapter.launch_mortal_p2(p2, self.is_cpu)

                if p2_d_s is None and p1_fut_s is None:
                    self._submit_2stage_full(self.other, h_np, o_np, p2_np_s)

                if staged_cur_s is not None:
                    cur_o_d_s = self._launch_opp_staged(staged_cur_s)
                    opp_cur_launched = True

                if p2_d_s is not None:
                    p2_np_s = np.asarray(jax.device_get(p2_d_s), dtype=np.int32)
                    if p1_fut_s is not None:
                        self._submit_mortal_p2_finish(self.other, p1_fut_s, p2_np_s)
                    else:
                        self._submit_2stage_full(self.other, h_np, o_np, p2_np_s)
            else:
                h_np, o_np, p2_np_s = self._d2h_and_resolve_p2_pass(self.other, self.pend_other)
                self.host_future[self.other] = self.host_exec.submit(
                    self._step_and_stage_pass, self.other, h_np, o_np, p2_np_s
                )

        if staged_cur_s is not None:
            if not opp_cur_launched:
                cur_o_d_s = self._launch_opp_staged(staged_cur_s)
            cur_h_d_s = self._launch_hero_staged_pass(staged_cur_s)
            self.tpu_pending[self.cur] = (cur_h_d_s, cur_o_d_s)

    def _mortal_2stage_step(self):
        cur_handle = self.staged_handle[self.cur]
        if cur_handle is not None:
            self.staged_handle[self.cur] = None
            cur_handle.hero_ev.wait()
            if not cur_handle.ok:
                assert cur_handle.step_fut is not None
                cur_handle.step_fut.result()
            self.cohort_done[self.cur] = cur_handle.cohort_done
            self.cohort_n_alive[self.cur] = 0 if self.cohort_done[self.cur] else cur_handle.n_alive

        fut_cur = self.host_future[self.cur]
        if fut_cur is not None:
            res_cur = fut_cur.result()
            self.host_future[self.cur] = None
            self.cohort_done[self.cur] = res_cur.cohort_done
            self.cohort_n_alive[self.cur] = 0 if self.cohort_done[self.cur] else res_cur.n_alive
            self.ready[self.cur] = None if self.cohort_done[self.cur] else res_cur
            if self.pass_replay_logger is not None:
                self.pass_replay_logger.on_cohort_prepared(
                    self.cur,
                    self.eval_pool,
                    None if self.cohort_done[self.cur] else res_cur.replay_prep,
                )

        staged_cur: _StagedCohort | None = None
        cur_h_d: Any = None
        launch_cur_from_handle = False
        if (not self.cohort_done[self.cur]) and self.tpu_pending[self.cur] is None:
            if cur_handle is not None:
                launch_cur_from_handle = True
                cur_h_d = (
                    self.pass_hero_jit(self.pass_hero_inf, *cur_handle.hero_args)
                    if cur_handle.hero_args is not None
                    else None
                )
                if cur_handle.opp_prep is not None:
                    cur_handle.opp_fut = self.h2d_exec.submit(
                        self.opp_adapter.stage_to_device, cur_handle.opp_prep, self.is_cpu
                    )
                    cur_handle.opp_prep = None
            elif self.ready[self.cur] is not None:
                staged_cur = self.ready[self.cur]
                self.ready[self.cur] = None
                cur_h_d = self._launch_hero_staged_pass(staged_cur)

        self.tpu_pending[self.other] = None
        h_np, o_np = (
            self._d2h_with_replay_logits_pass(self.other, self.pend_other)
            if (self.pass_replay_logger is not None and self.hero_action_selector is None)
            else self._d2h_pair(self.pend_other)
        )
        p2_d: jax.Array | None = None
        p2_np: np.ndarray | None = None
        p1_fut: Future[None] | None = None
        if o_np is not None:
            if self.has_mortal_split_p2:
                assert self._pool_find_mortal_p2 is not None
                assert self._pool_encode_mortal_p2 is not None
                assert self._pool_step_mortal_p1 is not None
                n_p2 = int(self._pool_find_mortal_p2(self.other, o_np))
                if n_p2 > 0:
                    p1_fut = self.host_exec.submit(
                        self._pool_step_mortal_p1, self.other, h_np, o_np
                    )
                    p2 = self._pool_encode_mortal_p2(self.other, self.p2_buckets)
                    p2_d = self.opp_adapter.launch_mortal_p2_async(p2, self.is_cpu)
            else:
                p2 = self.eval_pool.check_mortal_pass2(self.other, o_np, self.p2_buckets)
                if int(p2.get("n_pass2", 0)) > 0:
                    if self.has_async_mortal_p2:
                        if self.has_mortal_split_step:
                            assert self._pool_step_mortal_p1 is not None
                            p1_fut = self.host_exec.submit(
                                self._pool_step_mortal_p1, self.other, h_np, o_np
                            )
                        p2_d = self.opp_adapter.launch_mortal_p2_async(p2, self.is_cpu)
                    else:
                        p2_np = self.opp_adapter.launch_mortal_p2(p2, self.is_cpu)

        if p2_d is None and p1_fut is None:
            self._submit_2stage_full(self.other, h_np, o_np, p2_np)

        if launch_cur_from_handle:
            assert cur_handle is not None
            cur_opp_staged = cur_handle.opp_fut.result() if cur_handle.opp_fut is not None else None
            cur_o_d = (
                self.opp_adapter.launch_staged(cur_opp_staged)
                if cur_opp_staged is not None
                else None
            )
            self.tpu_pending[self.cur] = (cur_h_d, cur_o_d)
        elif staged_cur is not None:
            cur_o_d = self._launch_opp_staged(staged_cur)
            self.tpu_pending[self.cur] = (cur_h_d, cur_o_d)

        if p2_d is not None:
            p2_np = np.asarray(jax.device_get(p2_d), dtype=np.int32)
            if p1_fut is not None:
                self._submit_mortal_p2_finish(self.other, p1_fut, p2_np)
            else:
                self._submit_2stage_full(self.other, h_np, o_np, p2_np)

    def _epsilon_2stage_step(self):
        cur_handle = self.staged_handle[self.cur]
        if cur_handle is not None:
            self.staged_handle[self.cur] = None
            cur_handle.hero_ev.wait()
            if not cur_handle.ok:
                assert cur_handle.step_fut is not None
                cur_handle.step_fut.result()
            self.cohort_done[self.cur] = cur_handle.cohort_done
            self.cohort_n_alive[self.cur] = 0 if self.cohort_done[self.cur] else cur_handle.n_alive

        fut_cur = self.host_future[self.cur]
        if fut_cur is not None:
            res_cur = fut_cur.result()
            self.host_future[self.cur] = None
            self.cohort_done[self.cur] = res_cur.cohort_done
            self.cohort_n_alive[self.cur] = 0 if self.cohort_done[self.cur] else res_cur.n_alive
            self.ready[self.cur] = None if self.cohort_done[self.cur] else res_cur

        cur_h_d_e: Any = None
        launch_cur_from_handle_e = False
        if (not self.cohort_done[self.cur]) and self.tpu_pending[self.cur] is None:
            if cur_handle is not None:
                launch_cur_from_handle_e = True
                cur_h_d_e = (
                    self.pass_hero_jit(self.pass_hero_inf, *cur_handle.hero_args)
                    if cur_handle.hero_args is not None
                    else None
                )
                if cur_handle.opp_prep is not None:
                    cur_handle.opp_fut = self.h2d_exec.submit(
                        self.opp_adapter.stage_to_device, cur_handle.opp_prep, self.is_cpu
                    )
                    cur_handle.opp_prep = None
            elif self.ready[self.cur] is not None:
                staged_cur_e = self.ready[self.cur]
                self.ready[self.cur] = None
                self.tpu_pending[self.cur] = self._launch_staged_pass(staged_cur_e)

        self.tpu_pending[self.other] = None
        h_np, o_np = self._d2h_pair(self.pend_other)
        self._submit_2stage_full(self.other, h_np, o_np, None)

        if launch_cur_from_handle_e:
            assert cur_handle is not None
            cur_opp_staged = cur_handle.opp_fut.result() if cur_handle.opp_fut is not None else None
            cur_o_d_e = (
                self.opp_adapter.launch_staged(cur_opp_staged)
                if cur_opp_staged is not None
                else None
            )
            self.tpu_pending[self.cur] = (cur_h_d_e, cur_o_d_e)

    def _standard_two_cohort_step(self):
        cur_handle = self.staged_handle[self.cur]
        if cur_handle is not None:
            self.staged_handle[self.cur] = None
            cur_handle.hero_ev.wait()
            if not cur_handle.ok:
                assert cur_handle.step_fut is not None
                cur_handle.step_fut.result()
            self.cohort_done[self.cur] = cur_handle.cohort_done
            self.cohort_n_alive[self.cur] = 0 if self.cohort_done[self.cur] else cur_handle.n_alive
            if self.cohort_done[self.cur]:
                self.ready[self.cur] = None
            elif self.tpu_pending[self.cur] is None:
                cur_h_d = (
                    self.pass_hero_jit(self.pass_hero_inf, *cur_handle.hero_args)
                    if cur_handle.hero_args is not None
                    else None
                )
                if cur_handle.opp_fut is not None:
                    cur_opp_staged = cur_handle.opp_fut.result()
                elif cur_handle.opp_prep is not None:
                    cur_opp_staged = self.opp_adapter.stage_to_device(
                        cur_handle.opp_prep, self.is_cpu
                    )
                    cur_handle.opp_prep = None
                else:
                    cur_opp_staged = None
                cur_o_d = (
                    self.opp_adapter.launch_staged(cur_opp_staged)
                    if cur_opp_staged is not None
                    else None
                )
                self.tpu_pending[self.cur] = (cur_h_d, cur_o_d)
            else:
                if cur_handle.opp_fut is not None:
                    cur_opp_staged = cur_handle.opp_fut.result()
                elif cur_handle.opp_prep is not None:
                    cur_opp_staged = self.opp_adapter.stage_to_device(
                        cur_handle.opp_prep, self.is_cpu
                    )
                    cur_handle.opp_prep = None
                else:
                    cur_opp_staged = None
                self.ready[self.cur] = _StagedCohort(
                    cohort_done=False,
                    hero_args=cur_handle.hero_args,
                    opp_staged=cur_opp_staged,
                    cohort_idx=self.cur,
                    n_alive=cur_handle.n_alive,
                    raw_prep=cur_handle.raw_prep,
                )

        fut_cur = self.host_future[self.cur]
        if fut_cur is not None:
            res_cur = fut_cur.result()
            self.host_future[self.cur] = None
            self.cohort_done[self.cur] = res_cur.cohort_done
            self.cohort_n_alive[self.cur] = 0 if self.cohort_done[self.cur] else res_cur.n_alive
            self.ready[self.cur] = None if self.cohort_done[self.cur] else res_cur
            if self.pass_replay_logger is not None:
                self.pass_replay_logger.on_cohort_prepared(
                    self.cur,
                    self.eval_pool,
                    None if self.cohort_done[self.cur] else res_cur.replay_prep,
                )

        if (
            (not self.cohort_done[self.cur])
            and self.ready[self.cur] is not None
            and self.tpu_pending[self.cur] is None
        ):
            self.tpu_pending[self.cur] = self._launch_staged_pass(self.ready[self.cur])
            self.ready[self.cur] = None

        if self.pend_other is not None:
            self.tpu_pending[self.other] = None
            h_np, o_np, p2_np = self._d2h_and_resolve_p2_pass(self.other, self.pend_other)
            self.host_future[self.other] = self.host_exec.submit(
                self._step_and_stage_pass, self.other, h_np, o_np, p2_np
            )
