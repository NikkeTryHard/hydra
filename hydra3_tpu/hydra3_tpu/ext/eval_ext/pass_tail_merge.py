"""Dual-cohort lockstep tail-merge step for the pass runner."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import jax
import numpy as np

from hydra3_tpu.ext.eval_ext.tail_merge import (
    _can_merge_hero_counts,
    _can_merge_opp_preps,
    _merge_mortal_p2_dicts,
    _merge_opp_preps,
    _opp_preps_structurally_mergeable,
    _StagedCohort,
)


class _PassTailMergeMixin:
    """Lockstep tail-merge step for dual-cohort evaluation."""

    def _try_tail_merge(self) -> bool:
        if not self._can_enter_tail_merge():
            return False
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
                if self.pass_replay_logger is not None:
                    self.pass_replay_logger.on_cohort_prepared(
                        c_i,
                        self.eval_pool,
                        None if self.cohort_done[c_i] else res_dr.replay_prep,
                    )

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
                        replay_prep=(prep_dr if self.pass_replay_logger is not None else None),
                        n_alive=self.cohort_n_alive[c_i],
                        raw_prep=prep_dr,
                    )
                )
                if self.pass_replay_logger is not None:
                    self.pass_replay_logger.on_cohort_prepared(
                        c_i, self.eval_pool, None if done_dr else prep_dr
                    )

        max_hero_bucket = int(self.buckets[-1])
        max_opp_bucket = int(self.merged_opp_buckets[-1])
        r0_dr = self.ready[0]
        r1_dr = self.ready[1]
        p0_dr = r0_dr.raw_prep if r0_dr is not None else None
        p1_dr = r1_dr.raw_prep if r1_dr is not None else None
        opp_struct_ok = (
            (not self.cohort_done[0])
            and (not self.cohort_done[1])
            and p0_dr is not None
            and p1_dr is not None
            and (
                self.eps_unmerged_opp_lockstep
                or _opp_preps_structurally_mergeable(p0_dr, p1_dr, self.opp_type)
            )
        )
        can_lockstep = (
            opp_struct_ok
            and p0_dr is not None
            and p1_dr is not None
            and (self.cohort_n_alive[0] + self.cohort_n_alive[1] <= self.merge_alive_cap)
            and _can_merge_hero_counts(p0_dr, p1_dr, max_hero_bucket)
            and (
                self.eps_unmerged_opp_lockstep
                or _can_merge_opp_preps(p0_dr, p1_dr, self.opp_type, max_opp_bucket)
            )
        )
        if can_lockstep:
            assert p0_dr is not None and p1_dr is not None
            prep0 = p0_dr
            prep1 = p1_dr
            self.ready[0] = None
            self.ready[1] = None
            while (
                (not self.cohort_done[0])
                and (not self.cohort_done[1])
                and (self.cohort_n_alive[0] + self.cohort_n_alive[1] <= self.merge_alive_cap)
                and self.ticks < self.eff_max_ticks
                and _can_merge_hero_counts(prep0, prep1, max_hero_bucket)
                and (
                    self.eps_unmerged_opp_lockstep
                    or _can_merge_opp_preps(prep0, prep1, self.opp_type, max_opp_bucket)
                )
            ):
                if self.xprof_dir and (not self.xprof_active) and self.ticks == self.xprof_start:
                    Path(self.xprof_dir).mkdir(parents=True, exist_ok=True)
                    jax.profiler.start_trace(self.xprof_dir)
                    self.xprof_active = True

                o_d_m: Any = None
                o_d_0: Any = None
                o_d_1: Any = None
                if self.eps_unmerged_opp_lockstep:
                    n_o0 = int(prep0.get("n_opp", 0))
                    n_o1 = int(prep1.get("n_opp", 0))
                    o_d_0 = self._launch_unmerged_opp(prep0) if n_o0 > 0 else None
                    o_d_1 = self._launch_unmerged_opp(prep1) if n_o1 > 0 else None
                else:
                    merged_opp, n_o0, n_o1 = _merge_opp_preps(
                        prep0, prep1, self.opp_type, self.merged_opp_buckets
                    )
                    if merged_opp is not None:
                        if hasattr(self.opp_adapter, "put_and_launch"):
                            o_d_m = self.opp_adapter.put_and_launch(merged_opp, self.is_cpu)
                        else:
                            o_d_m = self.opp_adapter.launch_staged(
                                self.opp_adapter.stage_to_device(merged_opp, self.is_cpu)
                            )

                n_h0 = int(prep0.get("n_hero", 0))
                n_h1 = int(prep1.get("n_hero", 0))
                h_np_0: np.ndarray | None = None
                h_np_1: np.ndarray | None = None
                o_np_m: np.ndarray | None = None
                o_np_0: np.ndarray | None = None
                o_np_1: np.ndarray | None = None
                unpause_m: Mapping[int, tuple[Any, Any]] | None = None
                if self.hero_action_selector is not None:
                    if self.use_hard_accum:
                        n_p0 = int(prep0.get("n_paused", 0))
                        n_p1 = int(prep1.get("n_paused", 0))
                        all_paused_m = (
                            (n_h0 == 0)
                            and (n_h1 == 0)
                            and (n_o0 == 0)
                            and (n_o1 == 0)
                            and ((n_p0 > 0) or (n_p1 > 0))
                        )
                        force_flush_m = (self.ticks + 1 >= self.eff_max_ticks) or all_paused_m
                        if n_h0 > 0 or n_h1 > 0 or force_flush_m:
                            res_h_m, unpause_m = self._accum_step_fn(
                                [(0, prep0), (1, prep1)],
                                force_flush=force_flush_m,
                                allow_pause=(not force_flush_m),
                            )
                            h_np_0 = (
                                np.ascontiguousarray(res_h_m[0], dtype=np.int32)
                                if n_h0 > 0
                                else None
                            )
                            h_np_1 = (
                                np.ascontiguousarray(res_h_m[1], dtype=np.int32)
                                if n_h1 > 0
                                else None
                            )
                    elif n_h0 > 0 or n_h1 > 0:
                        if self.merged_hero_selector is not None:
                            res_h_m = self.merged_hero_selector([(0, prep0), (1, prep1)])
                            h_np_0 = (
                                np.ascontiguousarray(res_h_m[0], dtype=np.int32)
                                if n_h0 > 0
                                else None
                            )
                            h_np_1 = (
                                np.ascontiguousarray(res_h_m[1], dtype=np.int32)
                                if n_h1 > 0
                                else None
                            )
                        else:
                            if n_h0 > 0:
                                h_np_0 = np.ascontiguousarray(
                                    self.hero_action_selector(0, prep0),
                                    dtype=np.int32,
                                )
                            if n_h1 > 0:
                                h_np_1 = np.ascontiguousarray(
                                    self.hero_action_selector(1, prep1),
                                    dtype=np.int32,
                                )
                    if self.pass_replay_logger is not None:
                        for c_i, p_c, h_c in (
                            (0, prep0, h_np_0),
                            (1, prep1, h_np_1),
                        ):
                            if h_c is not None:
                                self.pass_replay_logger.on_hero_actions(
                                    c_i, p_c, h_c, search_meta=None
                                )
                            else:
                                self.pass_replay_logger.clear_pending_hero_slots(c_i)
                    if self.eps_unmerged_opp_lockstep:
                        o_np_0, o_np_1 = self._d2h_unmerged_opp_pair(o_d_0, n_o0, o_d_1, n_o1)
                    elif o_d_m is not None:
                        o_np_m = np.asarray(jax.device_get(o_d_m), dtype=np.int32)
                else:
                    h_d_m: Any = None
                    if n_h0 > 0 and n_h1 > 0 and (n_h0 + n_h1 <= self.buckets[-1]):
                        h_args_m = self._stage_merged_hero_only(prep0, prep1, n_h0, n_h1)
                        h_d_m = self.pass_hero_jit(self.pass_hero_inf, *h_args_m)
                    elif n_h0 > 0 and n_h1 == 0:
                        h_args_0 = self._stage_hero_only(prep0)
                        assert h_args_0 is not None
                        h_d_m = self.pass_hero_jit(self.pass_hero_inf, *h_args_0)
                    elif n_h1 > 0 and n_h0 == 0:
                        h_args_1 = self._stage_hero_only(prep1)
                        assert h_args_1 is not None
                        h_d_m = self.pass_hero_jit(self.pass_hero_inf, *h_args_1)
                    elif n_h0 > 0 and n_h1 > 0:
                        h_args_0 = self._stage_hero_only(prep0)
                        h_args_1 = self._stage_hero_only(prep1)
                        assert h_args_0 is not None and h_args_1 is not None
                        h_d_0 = self.pass_hero_jit(self.pass_hero_inf, *h_args_0)
                        h_d_1 = self.pass_hero_jit(self.pass_hero_inf, *h_args_1)
                        h_d_m = ("sep", h_d_0, h_d_1)

                    if isinstance(h_d_m, tuple) and len(h_d_m) == 3 and h_d_m[0] == "sep":
                        _, h_d_0, h_d_1 = h_d_m
                        if self.pass_replay_logger is not None:
                            self.active_replay_prep[0] = prep0
                            self.active_replay_prep[1] = prep1
                            h_np_0, _ = self._d2h_with_replay_logits_pass(0, (h_d_0, None))
                            h_np_1, o_np_m = self._d2h_with_replay_logits_pass(1, (h_d_1, o_d_m))
                        else:
                            h_np_0, _ = self._d2h_pair((h_d_0, None))
                            h_np_1, o_np_m = self._d2h_pair((h_d_1, o_d_m))
                    elif self.pass_replay_logger is not None:
                        if h_d_m is None:
                            self.pass_replay_logger.clear_pending_hero_slots(0)
                            self.pass_replay_logger.clear_pending_hero_slots(1)
                            if o_d_m is not None:
                                o_np_m = np.asarray(jax.device_get(o_d_m), dtype=np.int32)
                        else:
                            best_d_m, lg_d_m = h_d_m
                            if o_d_m is not None:
                                h_raw_m, lg_raw_m, o_raw_m = jax.device_get(
                                    (best_d_m, lg_d_m, o_d_m)
                                )
                                o_np_m = np.asarray(o_raw_m, dtype=np.int32)
                            else:
                                h_raw_m, lg_raw_m = jax.device_get((best_d_m, lg_d_m))
                            h_all_m = np.asarray(h_raw_m, dtype=np.int32)
                            lg_all_m = np.asarray(lg_raw_m, dtype=np.float32)
                            if n_h0 > 0:
                                h_np_0 = np.ascontiguousarray(h_all_m[:n_h0], dtype=np.int32)
                                self.pass_replay_logger.on_hero_actions(
                                    0, prep0, h_np_0, logits_np=lg_all_m[:n_h0]
                                )
                            else:
                                self.pass_replay_logger.clear_pending_hero_slots(0)
                            if n_h1 > 0:
                                h_np_1 = np.ascontiguousarray(
                                    h_all_m[n_h0 : n_h0 + n_h1], dtype=np.int32
                                )
                                self.pass_replay_logger.on_hero_actions(
                                    1,
                                    prep1,
                                    h_np_1,
                                    logits_np=lg_all_m[n_h0 : n_h0 + n_h1],
                                )
                            else:
                                self.pass_replay_logger.clear_pending_hero_slots(1)
                    else:
                        h_all_np, o_np_m = self._d2h_pair((h_d_m, o_d_m))
                        if h_all_np is not None:
                            if n_h0 > 0:
                                h_np_0 = np.ascontiguousarray(h_all_np[:n_h0], dtype=np.int32)
                            if n_h1 > 0:
                                h_np_1 = np.ascontiguousarray(
                                    h_all_np[n_h0 : n_h0 + n_h1], dtype=np.int32
                                )

                if (not self.eps_unmerged_opp_lockstep) and (o_np_m is not None):
                    if n_o0 > 0:
                        o_np_0 = np.ascontiguousarray(o_np_m[:n_o0], dtype=np.int32)
                    if n_o1 > 0:
                        o_np_1 = np.ascontiguousarray(o_np_m[n_o0 : n_o0 + n_o1], dtype=np.int32)

                p2_np_0: np.ndarray | None = None
                p2_np_1: np.ndarray | None = None
                if self.opp_type == "mortal0308":
                    p2_0 = (
                        self.eval_pool.check_mortal_pass2(0, o_np_0, self.p2_buckets)
                        if o_np_0 is not None
                        else {"n_pass2": 0}
                    )
                    p2_1 = (
                        self.eval_pool.check_mortal_pass2(1, o_np_1, self.p2_buckets)
                        if o_np_1 is not None
                        else {"n_pass2": 0}
                    )
                    n_p2_0 = int(p2_0.get("n_pass2", 0))
                    n_p2_1 = int(p2_1.get("n_pass2", 0))
                    n_p2_tot = n_p2_0 + n_p2_1
                    if n_p2_tot > 0:
                        if n_p2_0 > 0 and n_p2_1 == 0:
                            p2_np_0 = np.ascontiguousarray(
                                self.opp_adapter.launch_mortal_p2(p2_0, self.is_cpu)[:n_p2_0],
                                dtype=np.int32,
                            )
                        elif n_p2_1 > 0 and n_p2_0 == 0:
                            p2_np_1 = np.ascontiguousarray(
                                self.opp_adapter.launch_mortal_p2(p2_1, self.is_cpu)[:n_p2_1],
                                dtype=np.int32,
                            )
                        elif n_p2_tot <= self.p2_buckets[-1]:
                            merged_p2 = _merge_mortal_p2_dicts(p2_0, p2_1, self.p2_buckets)
                            p2_all = self.opp_adapter.launch_mortal_p2(merged_p2, self.is_cpu)
                            p2_np_0 = np.ascontiguousarray(p2_all[:n_p2_0], dtype=np.int32)
                            p2_np_1 = np.ascontiguousarray(p2_all[n_p2_0:n_p2_tot], dtype=np.int32)
                        else:
                            p2_np_0 = np.ascontiguousarray(
                                self.opp_adapter.launch_mortal_p2(p2_0, self.is_cpu)[:n_p2_0],
                                dtype=np.int32,
                            )
                            p2_np_1 = np.ascontiguousarray(
                                self.opp_adapter.launch_mortal_p2(p2_1, self.is_cpu)[:n_p2_1],
                                dtype=np.int32,
                            )

                if self.use_hard_accum:
                    self._apply_unpause_map(unpause_m)

                # Keep cohort 0 and cohort 1 stepping strictly sequential here:
                # C++ `ExtEvalPool::step_and_prepare_{mortal,indexed}` locks a
                # single pool-wide `exec_mu_` (sharing the non-reentrant
                # `ExtWorkPool` that already fans out across `num_threads_`
                # plus pool-wide scratch buffers). Overlapping them on
                # `host_exec` yields zero C++ concurrency and introduces
                # non-deterministic refill queue ordering.
                prep0 = self._submit_step(
                    0,
                    h_np_0,
                    o_np_0,
                    p2_np_0,
                    allow_pause_neg1=self.use_hard_accum,
                )
                self.cohort_done[0] = bool(prep0.get("cohort_done", False))
                self.cohort_n_alive[0] = (
                    0 if self.cohort_done[0] else int(prep0.get("n_alive", self.cohort_b + 1))
                )
                if self.pass_replay_logger is not None:
                    self.pass_replay_logger.on_cohort_prepared(
                        0, self.eval_pool, None if self.cohort_done[0] else prep0
                    )

                prep1 = self._submit_step(
                    1,
                    h_np_1,
                    o_np_1,
                    p2_np_1,
                    allow_pause_neg1=self.use_hard_accum,
                )
                self.cohort_done[1] = bool(prep1.get("cohort_done", False))
                self.cohort_n_alive[1] = (
                    0 if self.cohort_done[1] else int(prep1.get("n_alive", self.cohort_b + 1))
                )
                if self.pass_replay_logger is not None:
                    self.pass_replay_logger.on_cohort_prepared(
                        1, self.eval_pool, None if self.cohort_done[1] else prep1
                    )

                self.ticks += 1
                if self.xprof_active and self.ticks >= self.xprof_end:
                    jax.profiler.stop_trace()
                    self.xprof_active = False

            if self.use_hard_accum:
                exit_preps: list[dict[str, Any] | None] = [prep0, prep1]
                self._flush_pending_hard_into_cohorts(exit_preps, self.cohort_n_alive)
                if exit_preps[0] is not None:
                    prep0 = exit_preps[0]
                if exit_preps[1] is not None:
                    prep1 = exit_preps[1]

            if not self.cohort_done[0]:
                self.ready[0] = self._stage_prep_pass(
                    prep0, defer_opp_stage=self.defer_mortal_opp_h2d, cohort_idx=0
                )
            if not self.cohort_done[1]:
                self.ready[1] = self._stage_prep_pass(
                    prep1, defer_opp_stage=self.defer_mortal_opp_h2d, cohort_idx=1
                )
            if (not self.cohort_done[0]) and self.cohort_done[1]:
                self.cur = 0
            elif (not self.cohort_done[1]) and self.cohort_done[0]:
                self.cur = 1
            return True
        # Only latch `tail_merge_disabled` on structural prep incompatibility
        # (missing raw_prep or required opponent keys / packed mismatch).
        # Transient `n_opp` or `n_hero` capacity spikes fall back to unmerged
        # stepping for this tick and automatically resume lockstep next tick.
        if (
            (not self.cohort_done[0])
            and (not self.cohort_done[1])
            and (self.cohort_n_alive[0] + self.cohort_n_alive[1] <= self.merge_alive_cap)
            and (not opp_struct_ok)
        ):
            self.tail_merge_disabled = True
        for c_i in (0, 1):
            rc = self.ready[c_i]
            if (
                (not self.cohort_done[c_i])
                and rc is not None
                and rc.hero_args is None
                and rc.hero_prep_raw is None
                and rc.opp_staged is None
                and rc.opp_raw_prep is None
                and rc.raw_prep is not None
            ):
                self.ready[c_i] = self._stage_prep_pass(
                    rc.raw_prep,
                    defer_opp_stage=self.defer_mortal_opp_h2d,
                    cohort_idx=c_i,
                )
        if (not self.cohort_done[0]) and self.cohort_done[1]:
            self.cur = 0
        elif (not self.cohort_done[1]) and self.cohort_done[0]:
            self.cur = 1
        return False
