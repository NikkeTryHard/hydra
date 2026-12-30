"""Partitioning of mixed rollout-schedule hard roots."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from hydra3_v8.search.common import V8SearchConfig


class _HardRootsPartitionMixin:
    def _run_partitioned_hard_roots(
        self,
        *,
        sb_list: list[bytes],
        aids: np.ndarray,
        h_cands: list[np.ndarray],
        h_lps: list[np.ndarray],
        worlds: np.ndarray,
        wv: np.ndarray,
        weights: np.ndarray,
        is_s4w_hard: np.ndarray,
        root_copy_ids: np.ndarray,
        desc_hard: np.ndarray | None,
        rank_cube_stage2_slices: Sequence[tuple[int, int, dict[str, Any]]] | None,
        cv_bank_mean: Sequence[np.ndarray | None] | None,
        cv_sel: Sequence[np.ndarray | None] | None,
        hero_seats: np.ndarray | None,
        root_steps: np.ndarray | None,
        eff_job_ids: list[int],
        eff_cfgs: list[V8SearchConfig],
        eff_seeds: list[int],
        r_keys: list[tuple[int, int, bool, bool, int, int]],
        uniq_r_keys: list[tuple[int, int, bool, bool, int, int]],
        n_hard: int,
    ) -> list[int | None]:
        selected_all: list[int | None] = [None] * n_hard
        for rk in uniq_r_keys:
            idxs = [g for g in range(n_hard) if r_keys[g] == rk]
            idx_arr = np.asarray(idxs, dtype=np.intp)
            sub_s2: list[tuple[int, int, dict[str, Any]]] | None = None
            if rank_cube_stage2_slices:
                idx_pos = {g: p for p, g in enumerate(idxs)}
                sub_s2_l: list[tuple[int, int, dict[str, Any]]] = []
                for s_off, s_end, s_ctx in rank_cube_stage2_slices:
                    if all(g in idx_pos for g in range(s_off, s_end)):
                        new_off = idx_pos[s_off]
                        if all(idx_pos[s_off + k] == new_off + k for k in range(s_end - s_off)):
                            sub_s2_l.append((new_off, new_off + (s_end - s_off), s_ctx))
                if sub_s2_l:
                    sub_s2 = sub_s2_l
            sub_sel = self._run_hard_roots_rollouts_and_select(
                [sb_list[g] for g in idxs],
                aids[idx_arr],
                [h_cands[g] for g in idxs],
                [h_lps[g] for g in idxs],
                worlds[idx_arr],
                wv[idx_arr],
                weights[idx_arr],
                is_s4w_hard[idx_arr],
                root_copy_ids[idx_arr],
                desc_hard=None if desc_hard is None else desc_hard[idx_arr],
                rank_cube_stage2_slices=sub_s2,
                cv_bank_mean=(None if cv_bank_mean is None else [cv_bank_mean[g] for g in idxs]),
                cv_sel=None if cv_sel is None else [cv_sel[g] for g in idxs],
                hero_seats=None if hero_seats is None else hero_seats[idx_arr],
                root_steps=None if root_steps is None else root_steps[idx_arr],
                root_job_ids=[eff_job_ids[g] for g in idxs],
                root_cfgs=[eff_cfgs[g] for g in idxs],
                root_seeds=[eff_seeds[g] for g in idxs],
            )
            for g, val in zip(idxs, sub_sel):
                selected_all[g] = val
        return selected_all
