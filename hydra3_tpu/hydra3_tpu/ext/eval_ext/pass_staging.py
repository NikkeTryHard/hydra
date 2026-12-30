"""Pass staging helpers: device staging, launches, d2h, and submit dispatch."""

from __future__ import annotations

from concurrent.futures import Future
from typing import Any

import jax
import numpy as np

from hydra3_tpu.ext.eval_ext.tail_merge import _StagedCohort


class _PassStagingMixin:
    """Device staging, launch, d2h, and submit methods for the pass runner."""

    def _reset_pool_for_pass(self) -> None:
        if self.reset_need_v73:
            try:
                self.eval_pool.reset_ext_eval(
                    seed=int(self.cfg.seed),
                    total_games=int(self.cfg.games),
                    bidirectional=bool(self.cfg.bidirectional),
                    indep_dir_seeds=bool(self.cfg.indep_dir_seeds),
                    use_aivat=bool(self.cfg.use_aivat),
                    opp_type=self.opp_type,
                    hero_wire_version=self.eff_cand_wv,
                    opp_wire_version=self.eff_opp_wv,
                )
            except TypeError:
                self.eval_pool.reset_ext_eval(
                    seed=int(self.cfg.seed),
                    total_games=int(self.cfg.games),
                    bidirectional=bool(self.cfg.bidirectional),
                    indep_dir_seeds=bool(self.cfg.indep_dir_seeds),
                    use_aivat=bool(self.cfg.use_aivat),
                    opp_type=self.opp_type,
                )
        else:
            self.eval_pool.reset_ext_eval(
                seed=int(self.cfg.seed),
                total_games=int(self.cfg.games),
                bidirectional=bool(self.cfg.bidirectional),
                indep_dir_seeds=bool(self.cfg.indep_dir_seeds),
                use_aivat=bool(self.cfg.use_aivat),
                opp_type=self.opp_type,
            )

    def _stage_prep_pass(
        self, prep: dict[str, Any], *, defer_opp_stage: bool = False, cohort_idx: int = 0
    ) -> _StagedCohort:
        if bool(prep.get("cohort_done", False)):
            return _StagedCohort(cohort_done=True, cohort_idx=cohort_idx, n_alive=0)

        hero_args = None if self.hero_action_selector is not None else self._stage_hero_only(prep)
        hero_prep_raw = (
            prep
            if (self.hero_action_selector is not None and int(prep.get("n_hero", 0)) > 0)
            else None
        )

        opp_staged: Any = None
        opp_raw_prep: dict[str, Any] | None = None
        if int(prep.get("n_opp", 0)) > 0:
            if self.has_async_opp_stage and (not defer_opp_stage):
                opp_staged = self.opp_adapter.stage_to_device(prep, self.is_cpu)
            else:
                opp_raw_prep = prep
        n_alive_v = int(prep.get("n_alive", self.cohort_b + 1))
        return _StagedCohort(
            cohort_done=False,
            hero_args=hero_args,
            opp_staged=opp_staged,
            opp_raw_prep=opp_raw_prep,
            hero_prep_raw=hero_prep_raw,
            cohort_idx=cohort_idx,
            replay_prep=prep if self.pass_replay_logger is not None else None,
            n_alive=n_alive_v,
            raw_prep=prep,
        )

    def _launch_hero_staged_pass(self, staged: _StagedCohort) -> Any:
        if self.pass_replay_logger is not None:
            self.active_replay_prep[staged.cohort_idx] = staged.replay_prep
        if self.hero_action_selector is not None:
            if staged.hero_prep_raw is None:
                return None
            h_out = np.asarray(
                self.hero_action_selector(staged.cohort_idx, staged.hero_prep_raw), dtype=np.int32
            )
            if self.pass_replay_logger is not None:
                s_meta = (
                    self.replay_search_meta_fn() if self.replay_search_meta_fn is not None else None
                )
                self.pass_replay_logger.on_hero_actions(
                    staged.cohort_idx, staged.replay_prep, h_out, search_meta=s_meta
                )
            return h_out
        return (
            self.pass_hero_jit(self.pass_hero_inf, *staged.hero_args)
            if staged.hero_args is not None
            else None
        )

    def _launch_staged_pass(self, staged: _StagedCohort) -> tuple[Any, Any]:
        return self._launch_hero_staged_pass(staged), self._launch_opp_staged(staged)

    def _step_and_stage_pass(
        self,
        cohort: int,
        hero_idx: np.ndarray | None,
        opp_act: np.ndarray | None,
        opp_p2: np.ndarray | None,
    ) -> _StagedCohort:
        prep = self._submit_step(cohort, hero_idx, opp_act, opp_p2)
        return self._stage_prep_pass(
            prep, defer_opp_stage=self.defer_mortal_opp_h2d, cohort_idx=cohort
        )

    def _finish_mortal_p2_and_stage_pass(
        self,
        cohort: int,
        p1_fut: Future[None],
        opp_p2: np.ndarray,
    ) -> _StagedCohort:
        p1_fut.result()
        assert self._pool_step_mortal_p2 is not None
        prep = self._pool_step_mortal_p2(cohort, opp_p2, self.buckets, self.buckets)
        return self._stage_prep_pass(
            prep, defer_opp_stage=self.defer_mortal_opp_h2d, cohort_idx=cohort
        )

    def _d2h_with_replay_logits_pass(
        self,
        cohort: int,
        pend: tuple[Any, Any],
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        assert self.pass_replay_logger is not None
        h_d, o_d = pend
        if h_d is None:
            self.pass_replay_logger.clear_pending_hero_slots(cohort)
            return self._d2h_pair((None, o_d))
        best_d, lg_d = h_d
        if not self.pass_replay_logger.has_pending_hero_slots(cohort):
            return self._d2h_pair((best_d, o_d))
        if isinstance(o_d, tuple) and len(o_d) == 5 and o_d[0] == "split":
            _, act0_d, n0, act1_d, n1 = o_d
            h_raw, lg_raw, a0_raw, a1_raw = jax.device_get((best_d, lg_d, act0_d, act1_d))
            h_np = np.asarray(h_raw, dtype=np.int32)
            lg_np = np.asarray(lg_raw, dtype=np.float32)
            o_np: np.ndarray | None = np.concatenate(
                (
                    np.asarray(a0_raw, dtype=np.int32)[: int(n0)],
                    np.asarray(a1_raw, dtype=np.int32)[: int(n1)],
                ),
                axis=0,
            )
        elif o_d is not None:
            h_raw, lg_raw, o_raw = jax.device_get((best_d, lg_d, o_d))
            h_np = np.asarray(h_raw, dtype=np.int32)
            lg_np = np.asarray(lg_raw, dtype=np.float32)
            o_np = np.asarray(o_raw, dtype=np.int32)
        else:
            h_raw, lg_raw = jax.device_get((best_d, lg_d))
            h_np = np.asarray(h_raw, dtype=np.int32)
            lg_np = np.asarray(lg_raw, dtype=np.float32)
            o_np = None
        self.pass_replay_logger.on_hero_actions(
            cohort, self.active_replay_prep[cohort], h_np, logits_np=lg_np
        )
        return h_np, o_np

    def _d2h_and_resolve_p2_pass(
        self,
        cohort: int,
        pend: tuple[Any, Any],
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        h_np, o_np = (
            self._d2h_with_replay_logits_pass(cohort, pend)
            if (self.pass_replay_logger is not None and self.hero_action_selector is None)
            else self._d2h_pair(pend)
        )
        p2_np: np.ndarray | None = None
        if self.opp_type == "mortal0308" and o_np is not None:
            p2 = self.eval_pool.check_mortal_pass2(cohort, o_np, self.p2_buckets)
            if int(p2.get("n_pass2", 0)) > 0:
                p2_np = self.opp_adapter.launch_mortal_p2(p2, self.is_cpu)
        return h_np, o_np, p2_np

    def _copy_if_cpu(self, arr: np.ndarray, *, flatten: bool = False) -> np.ndarray:
        src = np.array(arr, copy=True) if self.is_cpu else arr
        return src.reshape(-1) if flatten else src

    def _stage_hero_only(self, prep: dict[str, Any]) -> tuple[jax.Array, ...] | None:
        if int(prep.get("n_hero", 0)) <= 0:
            return None
        hero_host: tuple[np.ndarray, ...] = (
            self._copy_if_cpu(prep["hero_tok_pad128_u16"], flatten=True),
            self._copy_if_cpu(prep["hero_events_u32"]),
            self._copy_if_cpu(prep["hero_event_lens"]),
            self._copy_if_cpu(prep["hero_desc_bk"]),
            self._copy_if_cpu(prep["hero_legal_counts"]),
        )
        if self.hero_cfg.has_tok_ext and ("hero_tok_ext_u16" in prep):
            hero_host = hero_host + (self._copy_if_cpu(prep["hero_tok_ext_u16"], flatten=True),)
            if self.hero_cfg.has_cand_feat and ("hero_cand_feat_u16" in prep):
                hero_host = hero_host + (
                    self._copy_if_cpu(prep["hero_cand_feat_u16"], flatten=True),
                )
        return jax.device_put(hero_host, self.sh)

    def _launch_opp_staged(self, staged: _StagedCohort) -> Any:
        if self.has_async_opp_stage:
            if staged.opp_staged is not None:
                return self.opp_adapter.launch_staged(staged.opp_staged)
            if staged.opp_raw_prep is not None:
                return self.opp_adapter.launch_staged(
                    self.opp_adapter.stage_to_device(staged.opp_raw_prep, self.is_cpu)
                )
            return None
        if staged.opp_raw_prep is not None:
            raw_strag = staged.opp_raw_prep.get("opp_batch_strag")
            n_strag = int(staged.opp_raw_prep.get("n_opp_strag", 0))
            if raw_strag is not None and n_strag > 0:
                n_main = int(
                    staged.opp_raw_prep.get("n_opp_main", staged.opp_raw_prep.get("n_opp", 0))
                )
                act0 = self.opp_adapter.put_and_launch(staged.opp_raw_prep, self.is_cpu)
                act1 = self.opp_adapter.put_and_launch(
                    {"n_opp": n_strag, "opp_batch": raw_strag}, self.is_cpu
                )
                return ("split", act0, n_main, act1, n_strag)
            return self.opp_adapter.put_and_launch(staged.opp_raw_prep, self.is_cpu)
        return None

    def _d2h_pair(
        self,
        pend: tuple[Any, Any],
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        h_d, o_d = pend
        h_is_np = isinstance(h_d, np.ndarray)
        if isinstance(o_d, tuple) and len(o_d) == 5 and o_d[0] == "split":
            _, act0_d, n0, act1_d, n1 = o_d
            if h_d is not None and (not h_is_np):
                h_raw, a0_raw, a1_raw = jax.device_get((h_d, act0_d, act1_d))
                h_np: np.ndarray | None = np.asarray(h_raw, dtype=np.int32)
            else:
                a0_raw, a1_raw = jax.device_get((act0_d, act1_d))
                h_np = h_d if h_is_np else None
            a0_np = np.asarray(a0_raw, dtype=np.int32)[: int(n0)]
            a1_np = np.asarray(a1_raw, dtype=np.int32)[: int(n1)]
            return h_np, np.concatenate((a0_np, a1_np), axis=0)
        if h_is_np:
            o_np = np.asarray(jax.device_get(o_d), dtype=np.int32) if o_d is not None else None
            return h_d, o_np
        if h_d is not None and o_d is not None:
            h_raw, o_raw = jax.device_get((h_d, o_d))
            return np.asarray(h_raw, dtype=np.int32), np.asarray(o_raw, dtype=np.int32)
        if h_d is not None:
            return np.asarray(jax.device_get(h_d), dtype=np.int32), None
        if o_d is not None:
            return None, np.asarray(jax.device_get(o_d), dtype=np.int32)
        return None, None

    def _submit_step(
        self,
        cohort: int,
        hero_idx: np.ndarray | None,
        opp_act: np.ndarray | None,
        opp_p2: np.ndarray | None,
        *,
        allow_pause_neg1: bool = False,
    ) -> dict[str, Any]:
        if self.opp_type == "mortal0308":
            if allow_pause_neg1:
                return self._pool_step_mortal(
                    cohort,
                    hero_idx,
                    opp_act,
                    opp_p2,
                    self.buckets,
                    self.buckets,
                    allow_pause_neg1=True,
                )
            return self._pool_step_mortal(
                cohort, hero_idx, opp_act, opp_p2, self.buckets, self.buckets
            )
        del opp_p2
        if allow_pause_neg1:
            return self._pool_step_idx(
                cohort,
                hero_idx,
                opp_act,
                self.buckets,
                self.pool_opp_buckets,
                allow_pause_neg1=True,
            )
        return self._pool_step_idx(cohort, hero_idx, opp_act, self.buckets, self.pool_opp_buckets)
