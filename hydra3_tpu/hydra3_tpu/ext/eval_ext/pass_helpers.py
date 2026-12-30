"""Pass execution helpers: unmerged opponent launch, d2h, unpause, and accum loops."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import jax
import numpy as np


class _PassHelpersMixin:
    """Execution helper methods for the pass runner."""

    def _launch_unmerged_opp(self, prep: dict[str, Any]) -> Any:
        if int(prep.get("n_opp", 0)) <= 0:
            return None
        if hasattr(self.opp_adapter, "put_and_launch"):
            if not self.has_async_opp_stage:
                raw_strag = prep.get("opp_batch_strag")
                n_strag = int(prep.get("n_opp_strag", 0))
                if raw_strag is not None and n_strag > 0:
                    n_main = int(prep.get("n_opp_main", prep.get("n_opp", 0)))
                    act0 = self.opp_adapter.put_and_launch(prep, self.is_cpu)
                    act1 = self.opp_adapter.put_and_launch(
                        {"n_opp": n_strag, "opp_batch": raw_strag}, self.is_cpu
                    )
                    return ("split", act0, n_main, act1, n_strag)
            return self.opp_adapter.put_and_launch(prep, self.is_cpu)
        return self.opp_adapter.launch_staged(self.opp_adapter.stage_to_device(prep, self.is_cpu))

    def _d2h_opp_single(self, o_d: Any, n_o: int) -> np.ndarray | None:
        if o_d is None or n_o <= 0:
            return None
        if isinstance(o_d, tuple) and len(o_d) == 5 and o_d[0] == "split":
            _, act0_d, n0_s, act1_d, n1_s = o_d
            a0_raw, a1_raw = jax.device_get((act0_d, act1_d))
            out_s = np.concatenate(
                (
                    np.asarray(a0_raw, dtype=np.int32)[: int(n0_s)],
                    np.asarray(a1_raw, dtype=np.int32)[: int(n1_s)],
                ),
                axis=0,
            )
            return np.ascontiguousarray(out_s[:n_o], dtype=np.int32)
        return np.ascontiguousarray(
            np.asarray(jax.device_get(o_d), dtype=np.int32)[:n_o], dtype=np.int32
        )

    def _d2h_unmerged_opp_pair(
        self,
        o_d_0: Any,
        n_o0: int,
        o_d_1: Any,
        n_o1: int,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        is_split_0 = isinstance(o_d_0, tuple) and len(o_d_0) == 5 and o_d_0[0] == "split"
        is_split_1 = isinstance(o_d_1, tuple) and len(o_d_1) == 5 and o_d_1[0] == "split"
        if (
            (o_d_0 is not None)
            and (o_d_1 is not None)
            and n_o0 > 0
            and n_o1 > 0
            and (not is_split_0)
            and (not is_split_1)
        ):
            r0_raw, r1_raw = jax.device_get((o_d_0, o_d_1))
            return (
                np.ascontiguousarray(np.asarray(r0_raw, dtype=np.int32)[:n_o0], dtype=np.int32),
                np.ascontiguousarray(np.asarray(r1_raw, dtype=np.int32)[:n_o1], dtype=np.int32),
            )
        return self._d2h_opp_single(o_d_0, n_o0), self._d2h_opp_single(o_d_1, n_o1)

    def _apply_unpause_map(self, unpause_map: Mapping[int, tuple[Any, Any]] | None) -> None:
        if not unpause_map:
            return
        for u_c_raw, (u_lanes_raw, u_acts_raw) in unpause_map.items():
            u_lanes = np.ascontiguousarray(u_lanes_raw, dtype=np.int32)
            if u_lanes.size <= 0:
                continue
            self._pool_unpause_fn(
                int(u_c_raw),
                u_lanes,
                np.ascontiguousarray(u_acts_raw, dtype=np.int32),
            )

    def _flush_pending_hard_into_cohorts(
        self,
        cohort_preps: list[dict[str, Any] | None],
        cohort_n_alive_ref: list[int] | None,
    ) -> None:
        """Deadlock guard #2: flush paused hard roots and step each cohort to `n_paused==0`."""
        if (not self.use_hard_accum) or (self._accum_flush_fn is None):
            return
        unpause_exit = self._accum_flush_fn()
        if not unpause_exit:
            return
        for c_idx_raw, (lanes_raw, acts_raw) in unpause_exit.items():
            c_idx = int(c_idx_raw)
            lanes_arr = np.ascontiguousarray(lanes_raw, dtype=np.int32)
            if lanes_arr.size <= 0:
                continue
            if c_idx < 0 or c_idx >= len(self.cohort_done) or self.cohort_done[c_idx]:
                continue
            prep_c = cohort_preps[c_idx]
            h_fl: np.ndarray | None = None
            o_fl: np.ndarray | None = None
            p2_fl: np.ndarray | None = None
            if prep_c is not None:
                n_h_fl = int(prep_c.get("n_hero", 0))
                n_o_fl = int(prep_c.get("n_opp", 0))
                o_d_fl = self._launch_unmerged_opp(prep_c) if n_o_fl > 0 else None
                if n_h_fl > 0:
                    assert self.hero_action_selector is not None
                    h_fl = np.ascontiguousarray(
                        self.hero_action_selector(c_idx, prep_c), dtype=np.int32
                    )
                if o_d_fl is not None:
                    o_fl = self._d2h_opp_single(o_d_fl, n_o_fl)
                if self.opp_type == "mortal0308" and o_fl is not None:
                    p2_dict_fl = self.eval_pool.check_mortal_pass2(c_idx, o_fl, self.p2_buckets)
                    n_p2_fl = int(p2_dict_fl.get("n_pass2", 0))
                    if n_p2_fl > 0:
                        p2_fl = np.ascontiguousarray(
                            self.opp_adapter.launch_mortal_p2(p2_dict_fl, self.is_cpu)[:n_p2_fl],
                            dtype=np.int32,
                        )
            self._pool_unpause_fn(c_idx, lanes_arr, np.ascontiguousarray(acts_raw, dtype=np.int32))
            next_prep = self._submit_step(c_idx, h_fl, o_fl, p2_fl)
            cohort_preps[c_idx] = next_prep
            self.cohort_done[c_idx] = bool(next_prep.get("cohort_done", False))
            if cohort_n_alive_ref is not None:
                cohort_n_alive_ref[c_idx] = (
                    0
                    if self.cohort_done[c_idx]
                    else int(next_prep.get("n_alive", self.cohort_b + 1))
                )
            self.ticks += 1
            if self.xprof_active and self.ticks >= self.xprof_end:
                jax.profiler.stop_trace()
                self.xprof_active = False

    def _run_single_cohort_accum_loop(
        self,
        live_c: int,
        init_prep: dict[str, Any],
        cohort_n_alive_ref: list[int] | None,
    ) -> dict[str, Any] | None:
        """Drain one active cohort with Hard-Root Accumulation + mandatory exit flush."""
        prep_c: dict[str, Any] | None = init_prep
        while (
            (not self.cohort_done[live_c])
            and self.ticks < self.eff_max_ticks
            and prep_c is not None
        ):
            if self.xprof_dir and (not self.xprof_active) and self.ticks == self.xprof_start:
                Path(self.xprof_dir).mkdir(parents=True, exist_ok=True)
                jax.profiler.start_trace(self.xprof_dir)
                self.xprof_active = True

            n_o_c = int(prep_c.get("n_opp", 0))
            o_d_c = self._launch_unmerged_opp(prep_c) if n_o_c > 0 else None

            n_h_c = int(prep_c.get("n_hero", 0))
            n_p_c = int(prep_c.get("n_paused", 0))
            all_paused_1c = (n_h_c == 0) and (n_o_c == 0) and (n_p_c > 0)
            force_flush_1c = (self.ticks + 1 >= self.eff_max_ticks) or all_paused_1c
            h_np_c: np.ndarray | None = None
            unpause_1c: Mapping[int, tuple[Any, Any]] | None = None
            if n_h_c > 0 or force_flush_1c:
                res_h_1c, unpause_1c = self._accum_step_fn(
                    [(live_c, prep_c)],
                    force_flush=force_flush_1c,
                    allow_pause=(not force_flush_1c),
                )
                if n_h_c > 0:
                    h_np_c = np.ascontiguousarray(res_h_1c[0], dtype=np.int32)

            o_np_c = self._d2h_opp_single(o_d_c, n_o_c) if o_d_c is not None else None
            p2_np_c: np.ndarray | None = None
            if self.opp_type == "mortal0308" and o_np_c is not None:
                p2_c = self.eval_pool.check_mortal_pass2(live_c, o_np_c, self.p2_buckets)
                n_p2_c = int(p2_c.get("n_pass2", 0))
                if n_p2_c > 0:
                    p2_np_c = np.ascontiguousarray(
                        self.opp_adapter.launch_mortal_p2(p2_c, self.is_cpu)[:n_p2_c],
                        dtype=np.int32,
                    )

            self._apply_unpause_map(unpause_1c)
            prep_c = self._submit_step(live_c, h_np_c, o_np_c, p2_np_c, allow_pause_neg1=True)
            self.cohort_done[live_c] = bool(prep_c.get("cohort_done", False))
            if cohort_n_alive_ref is not None:
                cohort_n_alive_ref[live_c] = (
                    0 if self.cohort_done[live_c] else int(prep_c.get("n_alive", self.cohort_b + 1))
                )
            self.ticks += 1
            if self.xprof_active and self.ticks >= self.xprof_end:
                jax.profiler.stop_trace()
                self.xprof_active = False

        if not self.cohort_done[live_c]:
            tail_preps: list[dict[str, Any] | None] = [None] * self.n_cohorts
            tail_preps[live_c] = prep_c
            self._flush_pending_hard_into_cohorts(tail_preps, cohort_n_alive_ref)
            prep_c = tail_preps[live_c]
        elif self._accum_flush_fn is not None:
            self._accum_flush_fn()
        return None if self.cohort_done[live_c] else prep_c
