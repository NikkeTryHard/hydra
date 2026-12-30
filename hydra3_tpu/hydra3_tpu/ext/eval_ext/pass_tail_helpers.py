"""Tail-merge staging, two-stage handle, and H2D publishing helpers."""

from __future__ import annotations

from concurrent.futures import Future
from typing import Any

import jax
import numpy as np

from hydra3_tpu.ext.eval_ext.tail_merge import (
    _concat_pad_axis0,
    _pick_bucket_ext,
    _TwoStageHandle,
)


class _PassTailHelpersMixin:
    """Tail-merge handle and staging helper methods."""

    def _can_enter_tail_merge(self) -> bool:
        return (
            self.can_tail_merge
            and (not self.tail_merge_disabled)
            and (not self.cohort_done[0])
            and (not self.cohort_done[1])
            and (self.cohort_n_alive[0] + self.cohort_n_alive[1] <= self.merge_alive_cap)
        )

    def _stage_merged_hero_only(
        self, p0: dict[str, Any], p1: dict[str, Any], n0: int, n1: int
    ) -> tuple[jax.Array, ...]:
        b_h = _pick_bucket_ext(n0 + n1, self.buckets)
        hero_host: tuple[np.ndarray, ...] = (
            _concat_pad_axis0(
                p0["hero_tok_pad128_u16"], n0, p1["hero_tok_pad128_u16"], n1, b_h, 0
            ).reshape(-1),
            _concat_pad_axis0(p0["hero_events_u32"], n0, p1["hero_events_u32"], n1, b_h, 0),
            _concat_pad_axis0(p0["hero_event_lens"], n0, p1["hero_event_lens"], n1, b_h, 0),
            _concat_pad_axis0(p0["hero_desc_bk"], n0, p1["hero_desc_bk"], n1, b_h, -1),
            _concat_pad_axis0(p0["hero_legal_counts"], n0, p1["hero_legal_counts"], n1, b_h, 1),
        )
        if self.hero_cfg.has_tok_ext and ("hero_tok_ext_u16" in p0) and ("hero_tok_ext_u16" in p1):
            hero_host = hero_host + (
                _concat_pad_axis0(
                    p0["hero_tok_ext_u16"], n0, p1["hero_tok_ext_u16"], n1, b_h, 0
                ).reshape(-1),
            )
            if (
                self.hero_cfg.has_cand_feat
                and ("hero_cand_feat_u16" in p0)
                and ("hero_cand_feat_u16" in p1)
            ):
                hero_host = hero_host + (
                    _concat_pad_axis0(
                        p0["hero_cand_feat_u16"],
                        n0,
                        p1["hero_cand_feat_u16"],
                        n1,
                        b_h,
                        0,
                    ).reshape(-1),
                )
        return jax.device_put(hero_host, self.sh)

    def _publish_2stage(self, prep: dict[str, Any], handle: _TwoStageHandle) -> None:
        if bool(prep.get("cohort_done", False)):
            handle.cohort_done = True
            handle.n_alive = 0
            return
        handle.n_alive = int(prep.get("n_alive", self.cohort_b + 1))
        handle.raw_prep = prep
        handle.hero_args = self._stage_hero_only(prep)
        if int(prep.get("n_opp", 0)) > 0:
            handle.opp_prep = prep

    def _step_and_stage_2stage(
        self,
        cohort: int,
        hero_idx: np.ndarray | None,
        opp_act: np.ndarray | None,
        opp_p2: np.ndarray | None,
        handle: _TwoStageHandle,
    ) -> None:
        try:
            prep = self._submit_step(cohort, hero_idx, opp_act, opp_p2)
            self._publish_2stage(prep, handle)
            handle.ok = True
        finally:
            handle.hero_ev.set()

    def _finish_mortal_p2_and_stage_2stage(
        self,
        cohort: int,
        p1_fut: Future[None],
        opp_p2: np.ndarray,
        handle: _TwoStageHandle,
    ) -> None:
        try:
            p1_fut.result()
            assert self._pool_step_mortal_p2 is not None
            prep = self._pool_step_mortal_p2(cohort, opp_p2, self.buckets, self.buckets)
            self._publish_2stage(prep, handle)
            handle.ok = True
        finally:
            handle.hero_ev.set()

    def _submit_2stage_full(
        self,
        cohort: int,
        hero_idx: np.ndarray | None,
        opp_act: np.ndarray | None,
        opp_p2: np.ndarray | None,
    ) -> None:
        if self.use_2stage:
            h = _TwoStageHandle()
            self.staged_handle[cohort] = h
            h.step_fut = self.host_exec.submit(
                self._step_and_stage_2stage, cohort, hero_idx, opp_act, opp_p2, h
            )
        else:
            self.host_future[cohort] = self.host_exec.submit(
                self._step_and_stage_pass, cohort, hero_idx, opp_act, opp_p2
            )

    def _submit_mortal_p2_finish(
        self,
        cohort: int,
        p1_fut: Future[None],
        opp_p2: np.ndarray,
    ) -> None:
        if self.use_2stage:
            h = _TwoStageHandle()
            self.staged_handle[cohort] = h
            h.step_fut = self.host_exec.submit(
                self._finish_mortal_p2_and_stage_2stage, cohort, p1_fut, opp_p2, h
            )
        else:
            self.host_future[cohort] = self.host_exec.submit(
                self._finish_mortal_p2_and_stage_pass, cohort, p1_fut, opp_p2
            )
