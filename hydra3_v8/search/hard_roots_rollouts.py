"""Hard-root rollout waves, halving, and recompression orchestration."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from hydra3_v8._runtime import (
    PlannedWave,
    asympcs_prune_survivors,
    complete_deferred_rank_cube_stage1_np,
    plan_adaptive_k_stages,
    plan_model_grouped_crn_waves,
    recompress_rank_cube_stage2_survivors_np,
)
from hydra3_v8.search.common import _MASK64, V8SearchConfig, _select_halving_survivors_np
from hydra3_v8.search.halving import (
    _cfg_anti_gridlock_active,
    _cfg_rollout_key,
    _cfg_want_q_opps,
    _pack_search_select_batch,
    plan_seq_halving_stages,
)
from hydra3_v8.search.selection import _cpp_search_select_enabled, select_v8_search_action


class _HardRootsRolloutsMixin:
    def _run_hard_roots_rollouts_and_select(
        self,
        sb_list: list[bytes],
        aids: np.ndarray,
        h_cands: list[np.ndarray],
        h_lps: list[np.ndarray],
        worlds: np.ndarray,
        wv: np.ndarray,
        weights: np.ndarray,
        is_s4w_hard: np.ndarray,
        root_copy_ids: np.ndarray,
        *,
        desc_hard: np.ndarray | None = None,
        rank_cube_stage2_slices: Sequence[tuple[int, int, dict[str, Any]]] | None = None,
        cv_bank_mean: Sequence[np.ndarray | None] | None = None,
        cv_sel: Sequence[np.ndarray | None] | None = None,
        hero_seats: np.ndarray | None = None,
        root_steps: np.ndarray | None = None,
        root_job_ids: Sequence[int] | None = None,
        root_cfgs: Sequence[V8SearchConfig] | None = None,
        root_seeds: Sequence[int] | None = None,
    ) -> list[int | None]:
        n_hard = len(h_cands)
        if n_hard == 0:
            return []
        eff_job_ids = [0] * n_hard if root_job_ids is None else [int(x) for x in root_job_ids]
        eff_cfgs = [self.cfg] * n_hard if root_cfgs is None else list(root_cfgs)
        eff_seeds = (
            [int(c.seed) for c in eff_cfgs] if root_seeds is None else [int(x) for x in root_seeds]
        )

        # Partition only if roots carry different rollout seeds or rollout schedules; all jobs
        # sharing one `(job_seed, k_worlds, seq_halving, adaptive_k, adaptive_k_min, max_ply)`
        # run together in ONE shared wave scheduler pass with per-root `cfg_g` and telemetry.
        r_keys = [_cfg_rollout_key(eff_cfgs[g], eff_seeds[g]) for g in range(n_hard)]
        uniq_r_keys = list(dict.fromkeys(r_keys))
        if len(uniq_r_keys) > 1:
            return self._run_partitioned_hard_roots(
                sb_list=sb_list,
                aids=aids,
                h_cands=h_cands,
                h_lps=h_lps,
                worlds=worlds,
                wv=wv,
                weights=weights,
                is_s4w_hard=is_s4w_hard,
                root_copy_ids=root_copy_ids,
                desc_hard=desc_hard,
                rank_cube_stage2_slices=rank_cube_stage2_slices,
                cv_bank_mean=cv_bank_mean,
                cv_sel=cv_sel,
                hero_seats=hero_seats,
                root_steps=root_steps,
                eff_job_ids=eff_job_ids,
                eff_cfgs=eff_cfgs,
                eff_seeds=eff_seeds,
                r_keys=r_keys,
                uniq_r_keys=uniq_r_keys,
                n_hard=n_hard,
            )

        sched_cfg = eff_cfgs[0]
        k_tot = int(sched_cfg.k_worlds)
        want_q_opps = any(_cfg_want_q_opps(c) for c in eff_cfgs)
        anti_gridlock_any = any(_cfg_anti_gridlock_active(c) for c in eff_cfgs)
        surv = [np.arange(int(c.size), dtype=np.int32) for c in h_cands]
        eval_surv = [s.copy() for s in surv]
        k_used = [0] * n_hard
        q_acc = [np.full((int(c.size), k_tot), np.nan, dtype=np.float64) for c in h_cands]
        q_opps_acc = (
            [np.full((3, int(c.size), k_tot), np.nan, dtype=np.float64) for c in h_cands]
            if want_q_opps
            else None
        )
        resolved_seats = (
            (
                np.array(hero_seats, dtype=np.int32, copy=True)
                if hero_seats is not None
                else np.zeros((n_hard,), dtype=np.int32)
            )
            if anti_gridlock_any
            else None
        )
        resolved_steps = (
            (
                np.asarray(root_steps, dtype=np.int32)
                if root_steps is not None
                else np.zeros((n_hard,), dtype=np.int32)
            )
            if anti_gridlock_any
            else None
        )
        w_seed = (int(eff_seeds[0]) ^ 0x517CC1B727220A95) & _MASK64
        sched_adaptive_k = bool(sched_cfg.adaptive_k)
        sched_seq_halving = bool(sched_cfg.seq_halving)
        sched_max_ply = int(sched_cfg.max_rollout_ply)
        if sched_adaptive_k:
            stages = plan_adaptive_k_stages(sched_cfg.adaptive_k_min, k_tot)
        else:
            max_m = max(int(c.size) for c in h_cands)
            sh_st = plan_seq_halving_stages(max_m, k_tot, seq_halving=sched_seq_halving)
            stages = tuple((ws, we) for ws, we, _ in sh_st)

        # If Stage-1 compression was deferred for `rank_cube` + `seq_halving` but this batch
        # has only 1 flat stage (`max_m < 4`), materialize Stage 1 before rollouts start.
        if rank_cube_stage2_slices and (len(stages) == 1 or sched_adaptive_k):
            for s_off, s_end, s_ctx in rank_cube_stage2_slices:
                if not bool(s_ctx.get("stage1_deferred", False)):
                    continue
                cd_flat_kw: dict[str, Any] = {
                    "global_roots": list(range(s_off, s_end)),
                    "local_roots": list(range(s_end - s_off)),
                    "h_cands": h_cands,
                    "desc_hard": desc_hard,
                }
                if cv_sel is not None and all(cv_sel[g] is not None for g in range(s_off, s_end)):
                    cd_flat_kw["cv_sel_list"] = cv_sel
                complete_deferred_rank_cube_stage1_np(s_ctx, worlds, wv, weights, **cd_flat_kw)

        def _maybe_recompress_stage2(target_roots: Sequence[int], w_e: int, r_i: int) -> None:
            if (
                (not rank_cube_stage2_slices)
                or desc_hard is None
                or sched_adaptive_k
                or (r_i + 1) >= len(stages)
            ):
                return
            nxt_ws, nxt_we = stages[r_i + 1]
            if nxt_ws != w_e or nxt_we != k_tot:
                return
            for s_off, s_end, s_ctx in rank_cube_stage2_slices:
                if int(s_ctx.get("k0", -1)) != nxt_ws or int(s_ctx.get("k1", -1)) != (
                    nxt_we - nxt_ws
                ):
                    continue
                g_sel = [g for g in target_roots if s_off <= g < s_end and int(surv[g].size) == 2]
                if g_sel:
                    l_sel = [g - s_off for g in g_sel]
                    rc_kw: dict[str, Any] = {
                        "global_roots": g_sel,
                        "local_roots": l_sel,
                        "surv": surv,
                        "h_cands": h_cands,
                        "desc_hard": desc_hard,
                    }
                    if cv_sel is not None and all(cv_sel[g] is not None for g in g_sel):
                        rc_kw["cv_sel_list"] = cv_sel
                    recompress_rank_cube_stage2_survivors_np(s_ctx, worlds, wv, weights, **rc_kw)
                if bool(s_ctx.get("stage1_deferred", False)):
                    g_def = [
                        g for g in target_roots if s_off <= g < s_end and int(surv[g].size) != 2
                    ]
                    if g_def:
                        l_def = [g - s_off for g in g_def]
                        cd_kw: dict[str, Any] = {
                            "global_roots": g_def,
                            "local_roots": l_def,
                            "h_cands": h_cands,
                            "desc_hard": desc_hard,
                        }
                        if cv_sel is not None and all(cv_sel[g] is not None for g in g_def):
                            cd_kw["cv_sel_list"] = cv_sel
                        complete_deferred_rank_cube_stage1_np(s_ctx, worlds, wv, weights, **cd_kw)

        empty_i32 = np.zeros((0,), dtype=np.int32)
        has_s4w = bool(np.any(is_s4w_hard))
        has_custom_stage_runner = "_run_stage_rollouts" in self.__dict__
        has_done_roots = bool(
            getattr(sched_cfg, "per_root_s1_s2_overlap", True)
            and hasattr(self.sp, "pop_finished_roots")
        )
        pass_job_ids = eff_job_ids if self.telemetry_by_job is not None else None

        def _halve_root_with_cfg(g: int, r_i: int, w_e: int) -> None:
            r0_of_3 = len(stages) == 3 and r_i == 0
            m0 = int(h_cands[g].size)
            keep = math.ceil(m0 / 2) if r0_of_3 else 2
            if (r0_of_3 and m0 < 5) or ((not r0_of_3) and m0 < 4) or surv[g].size <= keep:
                return
            cfg_g = eff_cfgs[g]
            s, wc = surv[g], weights[g, :w_e]
            if float(np.sum(wc)) <= 0.0:
                wc = np.ones(w_e, dtype=np.float64)
            cvm_g = None if cv_bank_mean is None else cv_bank_mean[g]
            cvs_g = None if cv_sel is None else cv_sel[g]
            if cvm_g is not None and cvs_g is not None:
                ds = select_v8_search_action(
                    h_lps[g][s],
                    q_acc[g][s, :w_e],
                    wc,
                    cfg_g.tau,
                    ctrl_bank_mean=cvm_g[s],
                    ctrl_worlds=cvs_g[s, :w_e],
                )
            else:
                ds = select_v8_search_action(h_lps[g][s], q_acc[g][s, :w_e], wc, cfg_g.tau)
            want_q_g = _cfg_want_q_opps(cfg_g)
            surv[g] = _select_halving_survivors_np(
                s,
                ds.scores,
                keep,
                pin_incumbent=want_q_g,
                q_opps_w=(
                    None if (not want_q_g or q_opps_acc is None) else q_opps_acc[g][:, s, :w_e]
                ),
                w_c=wc if want_q_g else None,
                mp_pikl_leak_weight=float(getattr(cfg_g, "mp_pikl_leak_weight", 0.0)),
                margin_gate_tau_m=float(getattr(cfg_g, "margin_gate_tau_m", -1.0)),
            )

        def _halve_roots_batch(root_indices: Sequence[int], r_i: int, w_e: int) -> None:
            r0_of_3 = len(stages) == 3 and r_i == 0
            elig: list[tuple[int, int]] = []
            for g in root_indices:
                m0 = int(h_cands[g].size)
                keep = math.ceil(m0 / 2) if r0_of_3 else 2
                if (r0_of_3 and m0 < 5) or ((not r0_of_3) and m0 < 4) or surv[g].size <= keep:
                    continue
                elig.append((int(g), keep))
            if not elig:
                return
            if not _cpp_search_select_enabled(self.mext, "select_halving_survivors_batch_f64"):
                for g, _ in elig:
                    _halve_root_with_cfg(g, r_i, w_e)
                return
            groups: dict[tuple[float, float, float, int, bool, bool, bool], list[int]] = {}
            for g, keep in elig:
                cfg_g = eff_cfgs[g]
                want_q_g = _cfg_want_q_opps(cfg_g)
                has_opps = want_q_g and (q_opps_acc is not None)
                mg_tau_g = float(getattr(cfg_g, "margin_gate_tau_m", -1.0)) if has_opps else -1.0
                mp_leak_g = (
                    0.0
                    if (not has_opps or mg_tau_g >= 0.0)
                    else max(0.0, float(getattr(cfg_g, "mp_pikl_leak_weight", 0.0)))
                )
                need_q_g = has_opps and (mp_leak_g > 0.0 or mg_tau_g >= 0.0)
                has_cv = (
                    cv_bank_mean is not None
                    and cv_sel is not None
                    and cv_bank_mean[g] is not None
                    and cv_sel[g] is not None
                )
                key = (
                    float(cfg_g.tau),
                    mp_leak_g,
                    mg_tau_g,
                    int(keep),
                    bool(want_q_g),
                    bool(need_q_g),
                    bool(has_cv),
                )
                groups.setdefault(key, []).append(g)
            cfg_nt = max(0, int(getattr(self.cfg, "num_threads", 0)))
            for (
                tau_k,
                mp_leak_k,
                mg_tau_k,
                keep_k,
                pin_k,
                need_q_k,
                has_cv_k,
            ), g_list in groups.items():
                log_pi_b, q_b, w_b, surv_b, cnt_b, ku_b, qo_b, cvm_b, cvw_b = (
                    _pack_search_select_batch(
                        g_list,
                        h_lps,
                        q_acc,
                        weights,
                        surv,
                        [w_e] * len(g_list),
                        w_e,
                        q_opps_acc=q_opps_acc if need_q_k else None,
                        cv_bank_mean=cv_bank_mean if has_cv_k else None,
                        cv_sel=cv_sel if has_cv_k else None,
                        check_q_opps_finite=need_q_k,
                    )
                )
                eff_nt = 1 if len(g_list) <= 256 else cfg_nt
                surv_out, surv_out_cnt = self.mext.select_halving_survivors_batch_f64(
                    log_pi_b,
                    q_b,
                    w_b,
                    surv_b,
                    cnt_b,
                    ku_b,
                    q_opps_acc=qo_b,
                    cv_mean=cvm_b,
                    cv_worlds=cvw_b,
                    tau=tau_k,
                    prior_kl_floor=0.0,
                    mp_pikl_leak_weight=mp_leak_k,
                    margin_gate_tau_m=mg_tau_k,
                    keep_k=keep_k,
                    pin_incumbent=pin_k,
                    num_threads=eff_nt,
                )
                self._cpp_halving_batch_calls += 1
                s_out_np = np.asarray(surv_out, dtype=np.int32)
                c_out_np = np.asarray(surv_out_cnt, dtype=np.int32)
                for i, g in enumerate(g_list):
                    surv[g] = np.ascontiguousarray(s_out_np[i, : int(c_out_np[i])], dtype=np.int32)

        if (
            sched_seq_halving
            and (not sched_adaptive_k)
            and len(stages) >= 2
            and (not has_custom_stage_runner)
        ):
            grp_roots = (
                [g for g in range(n_hard) if not bool(is_s4w_hard[g])],
                [g for g in range(n_hard) if bool(is_s4w_hard[g])],
            )
            s2_min_by_grp = (
                max(1, int(getattr(sched_cfg, "s2_overlap_min_roots_e1", 32))),
                max(1, int(getattr(sched_cfg, "s2_overlap_min_roots_s4w", 16))),
            )
            wave_meta: dict[int, tuple[int, int]] = {}
            root_stage_waves_rem = [0] * n_hard
            stage_roots_rem: dict[tuple[int, int], int] = {
                (grp, r_i): len(grp_roots[grp])
                for grp in (0, 1)
                if grp_roots[grp]
                for r_i in range(len(stages))
            }
            ready_next: dict[tuple[int, int], list[int]] = {}

            def _plan_roots_for_stage(
                grp: int, r_i: int, roots: Sequence[int]
            ) -> list[PlannedWave]:
                if not roots:
                    return []
                w_s, w_e = stages[r_i]
                r_set = {int(g) for g in roots}
                s_cpos = [surv[g] if g in r_set else empty_i32 for g in range(n_hard)]
                s_cact = [
                    aids[g, h_cands[g][surv[g]]] if g in r_set else empty_i32 for g in range(n_hard)
                ]
                for g in r_set:
                    eval_surv[g] = surv[g].copy()
                    k_used[g] = w_e
                w_grp = plan_model_grouped_crn_waves(
                    s_cpos,
                    s_cact,
                    w_s,
                    w_e,
                    len(self.portfolio_infer_params),
                    self.wave_cap,
                    self.rollout_buckets,
                    is_s4w_hard=is_s4w_hard,
                )
                for w_item in w_grp:
                    wave_meta[id(w_item)] = (grp, r_i)
                    for rg in w_item.root_ids.tolist():
                        root_stage_waves_rem[int(rg)] += 1
                return w_grp

            def _maybe_flush_ready(
                grp: int, next_r_i: int, n_in_flight: int, *, force: bool = False
            ) -> list[PlannedWave]:
                q_roots = ready_next.get((grp, next_r_i))
                if not q_roots:
                    return []
                prev_r_i = next_r_i - 1
                prev_all_done = stage_roots_rem.get((grp, prev_r_i), 0) <= 0
                should_flush = force or prev_all_done
                if (not should_flush) and has_done_roots:
                    should_flush = (len(q_roots) >= s2_min_by_grp[grp]) or (
                        n_in_flight <= 1 and len(q_roots) >= 4
                    )
                if not should_flush:
                    return []
                batch_roots = sorted(q_roots)
                ready_next[(grp, next_r_i)] = []
                _, prev_we = stages[prev_r_i]
                _halve_roots_batch(batch_roots, prev_r_i, prev_we)
                _maybe_recompress_stage2(batch_roots, prev_we, prev_r_i)
                return _plan_roots_for_stage(grp, next_r_i, batch_roots)

            def _on_roots_done(
                w: PlannedWave, done_global: Sequence[int], n_in_flight: int
            ) -> list[PlannedWave]:
                meta = wave_meta.get(id(w))
                if meta is None:
                    return []
                grp, r_i = meta
                _, w_e = stages[r_i]
                has_next = (w_e < k_tot) and ((r_i + 1) < len(stages))
                newly_ready = False
                for rg in done_global:
                    root_stage_waves_rem[rg] -= 1
                    if root_stage_waves_rem[rg] == 0:
                        stage_roots_rem[(grp, r_i)] = stage_roots_rem.get((grp, r_i), 1) - 1
                        if has_next:
                            ready_next.setdefault((grp, r_i + 1), []).append(rg)
                            newly_ready = True
                if has_next and (newly_ready or stage_roots_rem.get((grp, r_i), 0) <= 0):
                    return _maybe_flush_ready(grp, r_i + 1, n_in_flight)
                return []

            def _on_wave_done_n(w: PlannedWave, n_in_flight: int) -> list[PlannedWave]:
                wave_meta.pop(id(w), None)
                if (not has_done_roots) or n_in_flight > 1:
                    return []
                out_w: list[PlannedWave] = []
                for g_k, nr_k in list(ready_next.keys()):
                    out_w.extend(_maybe_flush_ready(g_k, nr_k, n_in_flight))
                return out_w

            init_waves = _plan_roots_for_stage(1, 0, grp_roots[1]) + _plan_roots_for_stage(
                0, 0, grp_roots[0]
            )
            sched_kw: dict[str, Any] = {
                "root_copy_ids": root_copy_ids,
                "on_roots_done": _on_roots_done,
                "on_wave_done_n": _on_wave_done_n,
                "max_rollout_ply_override": sched_max_ply,
            }
            if pass_job_ids is not None:
                sched_kw["root_job_ids"] = pass_job_ids
            if q_opps_acc is not None:
                sched_kw["q_opps_acc"] = q_opps_acc
            if resolved_seats is not None:
                sched_kw["root_seats_out"] = resolved_seats
            self._run_wave_scheduler(
                sb_list,
                worlds,
                wv,
                0,
                init_waves,
                w_seed,
                q_acc,
                **sched_kw,
            )
        else:
            stage_s4w = is_s4w_hard if (has_s4w and (not has_custom_stage_runner)) else None
            for r_i, (w_s, w_e) in enumerate(stages):
                active_g = [g for g in range(n_hard) if (not sched_adaptive_k) or surv[g].size >= 2]
                if not active_g:
                    break
                act_set = set(active_g)
                s_cpos = [surv[g] if g in act_set else empty_i32 for g in range(n_hard)]
                s_cact = [
                    aids[g, h_cands[g][surv[g]]] if g in act_set else empty_i32
                    for g in range(n_hard)
                ]
                for g in active_g:
                    eval_surv[g] = surv[g].copy()
                    k_used[g] = w_e
                if has_custom_stage_runner:
                    self._run_stage_rollouts(
                        sb_list,
                        worlds[:, w_s:w_e],
                        wv[:, w_s:w_e],
                        s_cpos,
                        s_cact,
                        w_s,
                        w_e,
                        w_seed,
                        q_acc,
                    )
                else:
                    stage_kw: dict[str, Any] = {
                        "root_copy_ids": root_copy_ids,
                        "max_rollout_ply_override": sched_max_ply,
                    }
                    if pass_job_ids is not None:
                        stage_kw["root_job_ids"] = pass_job_ids
                    if stage_s4w is not None:
                        stage_kw["is_s4w_hard"] = stage_s4w
                    if q_opps_acc is not None:
                        stage_kw["q_opps_acc"] = q_opps_acc
                    if resolved_seats is not None:
                        stage_kw["root_seats_out"] = resolved_seats
                    self._run_stage_rollouts(
                        sb_list,
                        worlds[:, w_s:w_e],
                        wv[:, w_s:w_e],
                        s_cpos,
                        s_cact,
                        w_s,
                        w_e,
                        w_seed,
                        q_acc,
                        **stage_kw,
                    )
                if w_e == k_tot:
                    break
                if sched_adaptive_k:
                    for g in active_g:
                        cfg_g = eff_cfgs[g]
                        wc = weights[g, :w_e]
                        if float(np.sum(wc)) > 0.0:
                            cvm_g = None if cv_bank_mean is None else cv_bank_mean[g]
                            cvs_g = None if cv_sel is None else cv_sel[g]
                            if cvm_g is not None and cvs_g is not None:
                                kl = asympcs_prune_survivors(
                                    h_lps[g][surv[g]],
                                    q_acc[g][surv[g], :w_e],
                                    wc,
                                    cfg_g.tau,
                                    cfg_g.adaptive_alpha,
                                    m_init=int(h_cands[g].size),
                                    ctrl_bank_mean=cvm_g[surv[g]],
                                    ctrl_worlds=cvs_g[surv[g], :w_e],
                                )
                            else:
                                kl = asympcs_prune_survivors(
                                    h_lps[g][surv[g]],
                                    q_acc[g][surv[g], :w_e],
                                    wc,
                                    cfg_g.tau,
                                    cfg_g.adaptive_alpha,
                                    m_init=int(h_cands[g].size),
                                )
                            next_s = surv[g][kl]
                            if (
                                _cfg_want_q_opps(cfg_g)
                                and next_s.size >= 2
                                and (0 in surv[g])
                                and (0 not in next_s)
                            ):
                                next_s = np.sort(np.append(next_s, np.int32(0))).astype(np.int32)
                            surv[g] = next_s
                else:
                    _halve_roots_batch(range(n_hard), r_i, w_e)
                    _maybe_recompress_stage2(range(n_hard), w_e, r_i)

        return self._select_hard_roots_final(
            n_hard=n_hard,
            h_cands=h_cands,
            h_lps=h_lps,
            q_acc=q_acc,
            weights=weights,
            q_opps_acc=q_opps_acc,
            eff_cfgs=eff_cfgs,
            eff_job_ids=eff_job_ids,
            eff_seeds=eff_seeds,
            root_copy_ids=root_copy_ids,
            resolved_seats=resolved_seats,
            resolved_steps=resolved_steps,
            cv_bank_mean=cv_bank_mean,
            cv_sel=cv_sel,
            eval_surv=eval_surv,
            surv=surv,
            k_used=k_used,
            sched_adaptive_k=sched_adaptive_k,
        )
